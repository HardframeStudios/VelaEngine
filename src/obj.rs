//! Decode Wavefront OBJ from host-supplied bytes. No implicit filesystem access.
use crate::geometry::{Geometry, GeometryError, Vertex, VertexAttributes};
use glam::Vec3;
use std::fmt;

#[derive(Debug)]
pub enum ObjError {
    Parse(tobj::LoadError),
    Geometry(GeometryError),
    PartialNormals,
}
impl fmt::Display for ObjError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(e) => write!(f, "OBJ: {e}"),
            Self::Geometry(e) => write!(f, "OBJ: {e}"),
            Self::PartialNormals => f.write_str("OBJ: inconsistent normal indices"),
        }
    }
}
impl std::error::Error for ObjError {}

/// Decoded per-model vertex, optional UV, and triangle index streams.
pub struct DecodedMesh {
    pub vertices: Vec<Vertex>,
    pub uvs: Option<Vec<[f32; 2]>>,
    pub indices: Vec<u32>,
}

/// One decoded OBJ model/group preserving its name, optional `usemtl` material index,
/// and per-vertex attributes (including `vt` texture coordinates when present).
#[derive(Clone)]
pub struct ObjGroup {
    pub name: String,
    pub material_id: Option<usize>,
    pub geometry: Geometry,
}

/// Decode all triangle groups separately, preserving group names, material indices, and UVs.
pub fn decode_groups(mut bytes: &[u8]) -> Result<Vec<ObjGroup>, ObjError> {
    let (models, _) = tobj::load_obj_buf(&mut bytes, &tobj::GPU_LOAD_OPTIONS, |_| {
        Ok(Default::default())
    })
    .map_err(ObjError::Parse)?;
    let mut out = Vec::with_capacity(models.len());
    for model in models {
        let name = model.name;
        let material_id = model.mesh.material_id;
        let DecodedMesh {
            vertices: verts,
            uvs,
            indices: faces,
        } = decode_model_mesh(model.mesh)?;
        if faces.is_empty() {
            continue;
        }
        let attrs = VertexAttributes {
            uvs: uvs.map(Into::into),
            ..Default::default()
        };
        let geometry =
            Geometry::new_with_attributes(verts, faces, attrs).map_err(ObjError::Geometry)?;
        out.push(ObjGroup {
            name,
            material_id,
            geometry,
        });
    }
    if out.is_empty() {
        return Err(ObjError::Geometry(GeometryError::Empty));
    }
    Ok(out)
}

/// Merge triangle groups into one shareable geometry, preserving `vt` UVs when supplied.
/// Missing or zero explicit normals are repaired using area-weighted face normals;
/// degenerate zero-area faces that cannot orient a missing normal are dropped.
pub fn decode(mut bytes: &[u8]) -> Result<Geometry, ObjError> {
    let (models, _) = tobj::load_obj_buf(&mut bytes, &tobj::GPU_LOAD_OPTIONS, |_| {
        Ok(Default::default())
    })
    .map_err(ObjError::Parse)?;
    let total_verts: usize = models.iter().map(|m| m.mesh.positions.len() / 3).sum();
    let total_indices: usize = models.iter().map(|m| m.mesh.indices.len()).sum();
    let mut vertices = Vec::with_capacity(total_verts);
    let mut indices = Vec::with_capacity(total_indices);
    let mut merged_uvs: Option<Vec<[f32; 2]>> = None;
    for model in models {
        let DecodedMesh {
            vertices: mut group,
            uvs: group_uvs,
            indices: faces,
        } = decode_model_mesh(model.mesh)?;
        let start = vertices.len();
        if start.saturating_add(group.len()) > u32::MAX as usize
            || indices.len().saturating_add(faces.len()) > u32::MAX as usize
        {
            return Err(ObjError::Geometry(GeometryError::TooLarge));
        }
        match (&mut merged_uvs, group_uvs) {
            (Some(dst), Some(src)) => dst.extend(src),
            (Some(dst), None) => dst.resize(start + group.len(), [0.0, 0.0]),
            (None, Some(src)) => {
                let mut dst = Vec::with_capacity(start + src.len());
                dst.resize(start, [0.0, 0.0]);
                dst.extend(src);
                merged_uvs = Some(dst);
            }
            (None, None) => {}
        }
        vertices.append(&mut group);
        indices.extend(faces.into_iter().map(|i| start as u32 + i));
    }
    let attrs = VertexAttributes {
        uvs: merged_uvs.map(Into::into),
        ..Default::default()
    };
    Geometry::new_with_attributes(vertices, indices, attrs).map_err(ObjError::Geometry)
}

/// Decode one `tobj::Mesh`, computing or repairing normals and keeping optional UVs aligned.
pub fn decode_model_mesh(m: tobj::Mesh) -> Result<DecodedMesh, ObjError> {
    let positions = m.positions.as_chunks::<3>().0;
    let normals = m.normals.as_chunks::<3>().0;
    let texcoords = m.texcoords.as_chunks::<2>().0;
    if !normals.is_empty() && normals.len() != positions.len() {
        return Err(ObjError::PartialNormals);
    }
    let mut uvs =
        (!texcoords.is_empty() && texcoords.len() == positions.len()).then(|| texcoords.to_vec());
    let mut group: Vec<Vertex> = positions
        .iter()
        .enumerate()
        .map(|(i, &position)| Vertex {
            position,
            normal: normals.get(i).copied().unwrap_or_default(),
        })
        .collect();
    let mut faces = m.indices;
    if normals.is_empty() {
        smooth_with_uvs(&mut group, uvs.as_mut(), &mut faces);
    } else {
        repair_explicit_normals(&mut group, uvs.as_mut(), &mut faces);
    }
    for v in &mut group {
        v.normal = Vec3::from(v.normal).normalize_or_zero().to_array();
    }
    Ok(DecodedMesh {
        vertices: group,
        uvs,
        indices: faces,
    })
}

/// Accumulate area-weighted face normals into `group`, keep only faces with a
/// usable normal in `faces`, and compact away vertices no kept face references.
pub fn smooth(group: &mut Vec<Vertex>, faces: &mut Vec<u32>) {
    smooth_with_uvs(group, None, faces);
}

/// Like [`smooth`], also compacting an optional parallel UV array in lockstep.
pub fn smooth_with_uvs(
    group: &mut Vec<Vertex>,
    uvs: Option<&mut Vec<[f32; 2]>>,
    faces: &mut Vec<u32>,
) {
    let normal = |group: &[Vertex], face: [u32; 3]| {
        let [a, b, c] = face.map(|i| Vec3::from(group[i as usize].position));
        (b - a).cross(c - a)
    };
    let mut kept = Vec::with_capacity(faces.len());
    for &face in faces.as_chunks::<3>().0 {
        let n = normal(group, face);
        if n.try_normalize().is_none() {
            continue;
        }
        for i in face {
            let v = &mut group[i as usize];
            v.normal = (Vec3::from(v.normal) + n).to_array();
        }
        kept.extend(face);
    }
    // Opposed faces can cancel at a shared vertex: fall back to one face's normal.
    for &face in kept.as_chunks::<3>().0 {
        let n = normal(group, face);
        for i in face {
            let v = &mut group[i as usize];
            if Vec3::from(v.normal).try_normalize().is_none() {
                v.normal = n.to_array();
            }
        }
    }
    compact_vertices(group, uvs, &mut kept);
    *faces = kept;
}

/// Repair zero or non-unit explicit `vn` normals via adjacent area-weighted face normals
/// without disturbing valid hard-edge normals.
pub fn repair_explicit_normals(
    group: &mut Vec<Vertex>,
    uvs: Option<&mut Vec<[f32; 2]>>,
    faces: &mut Vec<u32>,
) {
    let valid_explicit: Vec<bool> = group
        .iter()
        .map(|v| Vec3::from(v.normal).try_normalize().is_some())
        .collect();
    if valid_explicit.iter().all(|&ok| ok) {
        return;
    }
    let normal = |group: &[Vertex], face: [u32; 3]| {
        let [a, b, c] = face.map(|i| Vec3::from(group[i as usize].position));
        (b - a).cross(c - a)
    };
    let mut kept = Vec::with_capacity(faces.len());
    for &face in faces.as_chunks::<3>().0 {
        let needs_repair = face.iter().any(|&i| !valid_explicit[i as usize]);
        if !needs_repair {
            kept.extend(face);
            continue;
        }
        let n = normal(group, face);
        if n.try_normalize().is_none() {
            continue;
        }
        for i in face {
            if !valid_explicit[i as usize] {
                let v = &mut group[i as usize];
                v.normal = (Vec3::from(v.normal) + n).to_array();
            }
        }
        kept.extend(face);
    }
    for &face in kept.as_chunks::<3>().0 {
        let n = normal(group, face);
        for i in face {
            if !valid_explicit[i as usize] {
                let v = &mut group[i as usize];
                if Vec3::from(v.normal).try_normalize().is_none() {
                    v.normal = n.to_array();
                }
            }
        }
    }
    compact_vertices(group, uvs, &mut kept);
    *faces = kept;
}

/// Remove unreferenced vertices from `group` (and optional `uvs`) and remap `faces`.
pub fn compact_vertices(
    group: &mut Vec<Vertex>,
    mut uvs: Option<&mut Vec<[f32; 2]>>,
    faces: &mut [u32],
) {
    let mut remap = vec![u32::MAX; group.len()];
    for &i in faces.iter() {
        remap[i as usize] = 0;
    }
    let mut next = 0usize;
    for i in 0..group.len() {
        if remap[i] == 0 {
            remap[i] = next as u32;
            group[next] = group[i];
            if let Some(uv) = uvs.as_deref_mut() {
                uv[next] = uv[i];
            }
            next += 1;
        }
    }
    group.truncate(next);
    if let Some(uv) = uvs {
        uv.truncate(next);
    }
    for i in faces.iter_mut() {
        *i = remap[*i as usize];
    }
}
