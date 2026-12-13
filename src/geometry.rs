//! Immutable, shared triangle data. Positions and normals are interleaved for
//! direct use as a vertex buffer. Colors, lighting and emission are linear RGB.
use glam::{Affine3A, Vec3};
use std::{fmt, sync::Arc};

#[repr(C)]
#[derive(Copy, Clone, Debug)]
#[cfg_attr(feature = "gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
}
impl Vertex {
    pub fn new(position: Vec3, normal: Vec3) -> Self {
        Self {
            position: position.to_array(),
            normal: normal.to_array(),
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Bounds {
    pub center: Vec3,
    pub half_size: Vec3,
}
impl Bounds {
    fn from_min_max(min: Vec3, max: Vec3) -> Self {
        Self {
            center: min * 0.5 + max * 0.5,
            half_size: max * 0.5 - min * 0.5,
        }
    }
    fn union(self, other: Self) -> Self {
        Self::from_min_max(
            (self.center - self.half_size).min(other.center - other.half_size),
            (self.center + self.half_size).max(other.center + other.half_size),
        )
    }
    /// Exact world AABB of a transformed box, including reflection and shear.
    pub fn transformed(self, world: Affine3A) -> Self {
        let m = world.matrix3;
        Self {
            center: world.transform_point3(self.center),
            half_size: (m.x_axis.abs() * self.half_size.x
                + m.y_axis.abs() * self.half_size.y
                + m.z_axis.abs() * self.half_size.z)
                .into(),
        }
    }
}
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum GeometryError {
    Empty,
    InvalidVertex,
    IncompleteTriangle,
    IndexOutOfRange,
    TooLarge,
}
impl fmt::Display for GeometryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid geometry: {self:?}")
    }
}
impl std::error::Error for GeometryError {}

pub(crate) struct Data {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    bounds: Bounds,
}
#[derive(Clone)]
pub struct Geometry(pub(crate) Arc<Data>);
impl Geometry {
    pub fn new(vertices: Vec<Vertex>, indices: Vec<u32>) -> Result<Self, GeometryError> {
        if vertices.is_empty() || indices.is_empty() {
            return Err(GeometryError::Empty);
        }
        if vertices.len() > u32::MAX as usize || indices.len() > u32::MAX as usize {
            return Err(GeometryError::TooLarge);
        }
        if !indices.len().is_multiple_of(3) {
            return Err(GeometryError::IncompleteTriangle);
        }
        if indices.iter().any(|&i| i as usize >= vertices.len()) {
            return Err(GeometryError::IndexOutOfRange);
        }
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = -min;
        for v in &vertices {
            let p = Vec3::from(v.position);
            if !p.is_finite() || Vec3::from(v.normal).try_normalize().is_none() {
                return Err(GeometryError::InvalidVertex);
            }
            min = min.min(p);
            max = max.max(p);
        }
        Ok(Self(Arc::new(Data {
            vertices,
            indices,
            bounds: Bounds::from_min_max(min, max),
        })))
    }
    pub fn vertices(&self) -> &[Vertex] {
        &self.0.vertices
    }
    pub fn indices(&self) -> &[u32] {
        &self.0.indices
    }
    pub fn bounds(&self) -> Bounds {
        self.0.bounds
    }
    /// Only meaningful while this allocation is alive. Caches must hold an Arc or Weak.
    pub(crate) fn key(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }
    pub fn cube(size: f32) -> Self {
        assert!(size.is_finite() && size > 0.0);
        let mut v = Vec::with_capacity(24);
        let mut i = Vec::with_capacity(36);
        for n in [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z] {
            let a = if n.y == 0. { Vec3::Y } else { Vec3::X };
            let b = n.cross(a);
            let k = v.len() as u32;
            for p in [n - a - b, n + a - b, n + a + b, n - a + b] {
                v.push(Vertex::new(p * (size * 0.5), n))
            }
            i.extend([k, k + 1, k + 2, k, k + 2, k + 3]);
        }
        Self::new(v, i).unwrap()
    }
    /// A regular grid on [0,1]². `du × dv` is the outward winding.
    pub fn surface(
        u: u32,
        v: u32,
        mut sample: impl FnMut(f32, f32) -> Vertex,
    ) -> Result<Self, GeometryError> {
        if u == 0 || v == 0 {
            return Err(GeometryError::Empty);
        }
        if u as u64 * v as u64 > u32::MAX as u64 / 6 {
            return Err(GeometryError::TooLarge);
        }
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        vertices
            .try_reserve_exact(((u + 1) * (v + 1)) as usize)
            .map_err(|_| GeometryError::TooLarge)?;
        indices
            .try_reserve_exact((u * v * 6) as usize)
            .map_err(|_| GeometryError::TooLarge)?;
        for y in 0..=v {
            for x in 0..=u {
                vertices.push(sample(x as f32 / u as f32, y as f32 / v as f32));
                if x < u && y < v {
                    let a = y * (u + 1) + x;
                    let b = a + u + 1;
                    indices.extend([a, a + 1, b, b, a + 1, b + 1]);
                }
            }
        }
        Self::new(vertices, indices)
    }
    /// Radius and longitudinal subdivisions (at least three).
    pub fn sphere(radius: f32, segments: u32) -> Self {
        assert!(radius.is_finite() && radius > 0. && segments >= 3);
        Self::surface(segments, segments.div_ceil(2), |u, v| {
            let (s, c) = (u * std::f32::consts::TAU).sin_cos();
            let (r, y) = (v * std::f32::consts::PI).sin_cos();
            let n = Vec3::new(r * c, y, r * s);
            Vertex::new(n * radius, n)
        })
        .expect("invalid sphere")
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Material {
    pub color: Vec3,
    pub roughness: f32,
    pub metallic: f32,
    pub emission: Vec3,
}
impl Default for Material {
    fn default() -> Self {
        Self {
            color: Vec3::ONE,
            roughness: 0.55,
            metallic: 0.,
            emission: Vec3::ZERO,
        }
    }
}
impl From<Vec3> for Material {
    fn from(color: Vec3) -> Self {
        Self {
            color,
            ..Default::default()
        }
    }
}
impl Material {
    pub fn metal(color: Vec3, roughness: f32) -> Self {
        Self {
            color,
            roughness,
            metallic: 1.,
            ..Default::default()
        }
    }
    pub fn glow(emission: Vec3) -> Self {
        Self {
            color: Vec3::ZERO,
            emission,
            ..Default::default()
        }
    }
}
#[derive(Clone)]
struct Level {
    geometry: Geometry,
    error: f32,
}
#[derive(Clone)]
pub struct Mesh {
    pub material: Material,
    pub layers: u32,
    geometry: Geometry,
    bounds: Bounds,
    levels: Option<Arc<Vec<Level>>>,
}
impl Mesh {
    pub fn new(geometry: Geometry, material: impl Into<Material>) -> Self {
        Self {
            bounds: geometry.bounds(),
            geometry,
            material: material.into(),
            layers: 1,
            levels: None,
        }
    }
    pub fn geometry(&self) -> &Geometry {
        &self.geometry
    }
    pub fn bounds(&self) -> Bounds {
        self.bounds
    }
    /// Add an alternative with a positive object-space geometric error. Order is irrelevant.
    pub fn with_lod(mut self, geometry: Geometry, error: f32) -> Self {
        assert!(error.is_finite() && error > 0.);
        self.bounds = self.bounds.union(geometry.bounds());
        let levels = Arc::make_mut(self.levels.get_or_insert_with(Default::default));
        let i = levels.partition_point(|l| l.error < error);
        levels.insert(i, Level { geometry, error });
        self
    }
    #[cfg(feature = "devtools")]
    pub fn lods(&self) -> impl Iterator<Item = (f32, &Geometry)> {
        self.levels
            .iter()
            .flat_map(|levels| levels.iter())
            .map(|l| (l.error, &l.geometry))
    }
    pub(crate) fn select(&self, max_error: f32) -> &Geometry {
        self.levels
            .iter()
            .flat_map(|levels| levels.iter())
            .rev()
            .find(|l| l.error <= max_error)
            .map_or(&self.geometry, |l| &l.geometry)
    }
    pub(crate) fn has_lod(&self) -> bool {
        self.levels.is_some()
    }
}
