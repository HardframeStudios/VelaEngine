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
/// indexed vertex; supply explicit normals for hard edges.
pub fn decode(mut bytes: &[u8]) -> Result<Geometry, ObjError> {
    let (models, _) = tobj::load_obj_buf(&mut bytes, &tobj::GPU_LOAD_OPTIONS, |_| {
        Ok(Default::default())
    })
    .map_err(ObjError::Parse)?;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for model in models {
        let m = model.mesh;
        let start = vertices.len();
        let positions = m.positions.as_chunks::<3>().0;
        if start.saturating_add(positions.len()) > u32::MAX as usize
            || indices.len().saturating_add(m.indices.len()) > u32::MAX as usize
        {
            return Err(ObjError::Geometry(GeometryError::TooLarge));
        }
        let normals = m.normals.as_chunks::<3>().0;
        if !normals.is_empty() && normals.len() != positions.len() {
            return Err(ObjError::PartialNormals);
        }
        vertices.extend(positions.iter().enumerate().map(|(i, &position)| Vertex {
            position,
            normal: normals.get(i).copied().unwrap_or_default(),
        }));
        if normals.is_empty() {
            let group = &mut vertices[start..];
            for &face in m.indices.as_chunks::<3>().0 {
                let [a, b, c] = face.map(|i| Vec3::from(group[i as usize].position));
                let n = (b - a).cross(c - a);
                for i in face {
                    let v = &mut group[i as usize];
                    v.normal = (Vec3::from(v.normal) + n).to_array();
                }
            }
        }
        for v in &mut vertices[start..] {
            v.normal = Vec3::from(v.normal).normalize_or_zero().to_array();
        }
        indices.extend(m.indices.into_iter().map(|i| start as u32 + i));
    }
    Geometry::new(vertices, indices).map_err(ObjError::Geometry)
}
