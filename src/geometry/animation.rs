//! Bind geometry and material conversions for animation assets.
use super::{Bounds, Geometry, GeometryError, Material, Vertex};
use glam::Vec3;
use std::sync::Arc;

/// Create indexed bind geometry once at load time. Morph deltas and skin
/// influences stay in the primitive and use this same vertex order.
impl From<&crate::animation::archive::PrimitiveMaterial> for Material {
    fn from(m: &crate::animation::archive::PrimitiveMaterial) -> Self {
        Self {
            color: Vec3::new(m.base_color[0], m.base_color[1], m.base_color[2]),
            roughness: m.roughness,
            metalness: m.metalness,
            emissive: Vec3::from_array(m.emissive),
        }
    }
}

impl TryFrom<&crate::animation::archive::Primitive> for Geometry {
    type Error = GeometryError;
    fn try_from(mesh: &crate::animation::archive::Primitive) -> Result<Self, Self::Error> {
        let mut geometry = Self::new(
            mesh.vertices
                .iter()
                .map(|p| Vertex::new(p.position, p.normal))
                .collect(),
            mesh.indices.clone(),
        )?;
        if !mesh.uvs.is_empty() && mesh.uvs.len() == mesh.vertices.len() {
            geometry = geometry.with_uvs(mesh.uvs.clone())?;
        }
        if let Some([min, max]) = mesh.envelope {
            let data = Arc::get_mut(&mut geometry.0).ok_or(GeometryError::InvalidVertex)?;
            data.bounds = data.bounds.union(Bounds::from_min_max(min, max));
        }
        Ok(geometry)
    }
}
