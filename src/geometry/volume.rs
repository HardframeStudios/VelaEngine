//! Conforming tetrahedral volume payload sharing mesh vertex positions.
//!
//! Indices `< mesh.vertices().len()` reference positions directly from the surface mesh's
//! `Vertex` buffer (sharing positions without welding UV seams or material splits).
//! Indices `mesh.vertices().len()..` reference optional interior Steiner points in
//! [`TetraVolume::extra_positions`]. Every tetrahedron is strictly positively oriented
//! (`orient3d_f64(a, b, c, d) > 0.0`).

use super::{GeometryError, Vertex};

/// Signed `6 * volume` determinant `(b - a) . ((c - a) x (d - a))` in `f64`.
/// Strictly positive for a right-handed positive-volume tetrahedron `(a, b, c, d)`.
#[inline]
pub fn orient3d_f64(a: [f32; 3], b: [f32; 3], c: [f32; 3], d: [f32; 3]) -> f64 {
    let abx = f64::from(b[0]) - f64::from(a[0]);
    let aby = f64::from(b[1]) - f64::from(a[1]);
    let abz = f64::from(b[2]) - f64::from(a[2]);
    let acx = f64::from(c[0]) - f64::from(a[0]);
    let acy = f64::from(c[1]) - f64::from(a[1]);
    let acz = f64::from(c[2]) - f64::from(a[2]);
    let adx = f64::from(d[0]) - f64::from(a[0]);
    let ady = f64::from(d[1]) - f64::from(a[1]);
    let adz = f64::from(d[2]) - f64::from(a[2]);
    let cx = acy * adz - acz * ady;
    let cy = acz * adx - acx * adz;
    let cz = acx * ady - acy * adx;
    abx * cx + aby * cy + abz * cz
}

/// Conforming tetrahedral volume attached to a closed surface mesh.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TetraVolume {
    /// Optional interior Steiner vertex positions indexed at `mesh_vertices.len() + k`.
    pub extra_positions: Vec<[f32; 3]>,
    /// Positively oriented tetrahedra `[i0, i1, i2, i3]` (`orient3d_f64 > 0.0`).
    pub tetrahedra: Vec<[u32; 4]>,
}

impl TetraVolume {
    pub fn new(extra_positions: Vec<[f32; 3]>, tetrahedra: Vec<[u32; 4]>) -> Self {
        Self {
            extra_positions,
            tetrahedra,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.tetrahedra.is_empty()
    }

    pub fn len(&self) -> usize {
        self.tetrahedra.len()
    }

    /// Resolve a volume vertex index against `mesh_vertices` and `self.extra_positions`.
    #[inline]
    pub fn position(&self, mesh_vertices: &[Vertex], index: u32) -> Option<[f32; 3]> {
        let i = index as usize;
        if i < mesh_vertices.len() {
            Some(mesh_vertices[i].position)
        } else {
            self.extra_positions.get(i - mesh_vertices.len()).copied()
        }
    }

    /// Validate finiteness, index bounds, and strictly positive tetrahedral orientation.
    pub fn validate(&self, mesh_vertices: &[Vertex]) -> Result<(), GeometryError> {
        if self.tetrahedra.is_empty() {
            return Err(GeometryError::Empty);
        }
        for &p in &self.extra_positions {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return Err(GeometryError::InvalidVertex);
            }
        }
        let total = mesh_vertices
            .len()
            .checked_add(self.extra_positions.len())
            .ok_or(GeometryError::TooLarge)?;
        if total > u32::MAX as usize {
            return Err(GeometryError::TooLarge);
        }
        for &tet in &self.tetrahedra {
            let Some(p0) = self.position(mesh_vertices, tet[0]) else {
                return Err(GeometryError::IndexOutOfRange);
            };
            let Some(p1) = self.position(mesh_vertices, tet[1]) else {
                return Err(GeometryError::IndexOutOfRange);
            };
            let Some(p2) = self.position(mesh_vertices, tet[2]) else {
                return Err(GeometryError::IndexOutOfRange);
            };
            let Some(p3) = self.position(mesh_vertices, tet[3]) else {
                return Err(GeometryError::IndexOutOfRange);
            };
            let det = orient3d_f64(p0, p1, p2, p3);
            if !det.is_finite() || det <= 0.0 {
                return Err(GeometryError::InvalidVertex);
            }
        }
        Ok(())
    }

    /// Total positive volume enclosed by all tetrahedra.
    pub fn total_volume(&self, mesh_vertices: &[Vertex]) -> f64 {
        let mut sum = 0.0f64;
        for &tet in &self.tetrahedra {
            if let (Some(p0), Some(p1), Some(p2), Some(p3)) = (
                self.position(mesh_vertices, tet[0]),
                self.position(mesh_vertices, tet[1]),
                self.position(mesh_vertices, tet[2]),
                self.position(mesh_vertices, tet[3]),
            ) {
                sum += orient3d_f64(p0, p1, p2, p3) / 6.0;
            }
        }
        sum
    }
}
