//! Decode Wavefront OBJ from host-supplied bytes. No implicit filesystem access.
use crate::geometry::{Geometry, GeometryError, Vertex};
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

/// Merge triangle groups into one shareable geometry, ignoring material libraries,
/// points and lines. Use convex faces. Missing normals are area-weighted per
/// indexed vertex; supply explicit normals for hard edges. Zero-area faces cannot
/// orient a generated normal: they are dropped, with the vertices only they used.
pub fn decode(mut bytes: &[u8]) -> Result<Geometry, ObjError> {
    let (models, _) = tobj::load_obj_buf(&mut bytes, &tobj::GPU_LOAD_OPTIONS, |_| {
        Ok(Default::default())
    })
    .map_err(ObjError::Parse)?;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for model in models {
        let m = model.mesh;
        let positions = m.positions.as_chunks::<3>().0;
        let normals = m.normals.as_chunks::<3>().0;
        if !normals.is_empty() && normals.len() != positions.len() {
            return Err(ObjError::PartialNormals);
        }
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
            smooth(&mut group, &mut faces);
        }
        for v in &mut group {
            v.normal = Vec3::from(v.normal).normalize_or_zero().to_array();
        }
        let start = vertices.len();
        if start.saturating_add(group.len()) > u32::MAX as usize
            || indices.len().saturating_add(faces.len()) > u32::MAX as usize
        {
            return Err(ObjError::Geometry(GeometryError::TooLarge));
        }
        vertices.append(&mut group);
        indices.extend(faces.into_iter().map(|i| start as u32 + i));
    }
    Geometry::new(vertices, indices).map_err(ObjError::Geometry)
}

/// Accumulate area-weighted face normals into `group`, keep only faces with a
/// usable normal in `faces`, and compact away vertices no kept face references.
pub fn smooth(group: &mut Vec<Vertex>, faces: &mut Vec<u32>) {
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
    let mut remap = vec![u32::MAX; group.len()];
    for &i in &kept {
        remap[i as usize] = 0;
    }
    let mut next = 0;
    for i in 0..group.len() {
        if remap[i] == 0 {
            remap[i] = next as u32;
            group[next] = group[i];
            next += 1;
        }
    }
    group.truncate(next);
    for i in &mut kept {
        *i = remap[*i as usize];
    }
    *faces = kept;
}
