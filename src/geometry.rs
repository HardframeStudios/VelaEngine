//! Immutable, shared triangle data. Positions and normals are interleaved for
//! direct use as a vertex buffer. Colors, lighting and emission are linear RGB.
use glam::{Affine3A, Vec3};
use std::{fmt, sync::Arc};

pub use crate::surface::SurfaceDetail;

pub mod beveled;
#[cfg(feature = "shell-clip")]
pub mod clip;
pub mod grid;
#[cfg(any(feature = "shell-clip", feature = "asset-volume"))]
pub mod volume;
pub use beveled::{BeveledBoxOptions, BoxFace};
#[cfg(feature = "shell-clip")]
pub use clip::{
    ClipPlane, CutCapContext, CutCapMaterial, IndexedSurface, IndexedSurfaceClipper, SurfaceSubmesh,
};
#[cfg(feature = "packed-vertices")]
pub mod packed;
#[cfg(any(feature = "shell-clip", feature = "asset-volume"))]
pub use volume::{TetraVolume, orient3d_f64};

#[repr(C)]
#[derive(Copy, Clone, Debug)]
#[cfg_attr(
    any(feature = "gpu", feature = "asset"),
    derive(bytemuck::Pod, bytemuck::Zeroable)
)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
}
/// Create indexed bind geometry once at load time. Morph deltas and skin
/// influences stay in the primitive and use this same vertex order.
#[cfg(feature = "animation-asset")]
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

#[cfg(feature = "animation-asset")]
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
/// The nearest `f32` that is not below `x`.
#[inline]
pub fn round_up(x: f64) -> f32 {
    let near = x as f32;
    if f64::from(near) < x {
        near.next_up()
    } else {
        near
    }
}
impl Bounds {
    /// The box of two corners. Far from the origin the centre is rounded, and `half_size` is
    /// then large enough to hold both corners all the same.
    pub fn from_min_max(min: Vec3, max: Vec3) -> Self {
        let center = min * 0.5 + max * 0.5;
        let half = max * 0.5 - min * 0.5;
        let reach = |axis: usize| {
            let middle = f64::from(center[axis]);
            let exact = (f64::from(max[axis]) - middle).max(middle - f64::from(min[axis]));
            // Of an empty box the reach is NaN, and `half` stays.
            half[axis].max(round_up(exact))
        };
        Self {
            center,
            half_size: Vec3::new(reach(0), reach(1), reach(2)),
        }
    }
    pub fn union(self, other: Self) -> Self {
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
    /// Finish mesh preprocessing before binding a live GPU skin.
    Deformable,
    InvalidVertex,
    IncompleteTriangle,
    IndexOutOfRange,
    TooLarge,
    /// A size, radius or subdivision count outside the documented range.
    InvalidDimension,
    /// A level-of-detail error that is not positive and finite.
    InvalidLodError,
}
impl fmt::Display for GeometryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid geometry: {self:?}")
    }
}
impl std::error::Error for GeometryError {}

/// Optional SoA vertex attributes stored alongside [`Data::vertices`] so the GPU
/// `Vertex` buffer stays 24 bytes/vertex while three.js `BufferGeometry` UV/color/tangent
/// streams remain available for tools, importers, and custom shaders.
#[derive(Clone, Debug, Default)]
pub struct VertexAttributes {
    pub uvs: Option<Arc<[[f32; 2]]>>,
    pub colors: Option<Arc<[[f32; 4]]>>,
    pub tangents: Option<Arc<[[f32; 4]]>>,
    /// Second UV set for light maps, `0..1` as unorm16.
    #[cfg(feature = "asset-light")]
    pub light_uvs: Option<Arc<[[u16; 2]]>>,
    /// Optional conforming tetrahedral volume sharing mesh vertex positions.
    #[cfg(any(feature = "shell-clip", feature = "asset-volume"))]
    pub volume: Option<Arc<volume::TetraVolume>>,
}

/// Shared payload of a [`Geometry`]. Build it through [`Geometry::new`]: the
/// renderers index `vertices` with `indices` and cull with `bounds` unchecked.
pub struct Data {
    /// Vertex positions and normals may change without a transform edit.
    #[cfg(feature = "gpu-skinning")]
    pub pose_bounds: Option<Box<std::sync::RwLock<Bounds>>>,
    pub vertices: Arc<[Vertex]>,
    pub indices: Arc<[u32]>,
    pub bounds: Bounds,
    /// Optional SoA UV / vertex-color / tangent streams matching `vertices.len()`.
    pub attributes: VertexAttributes,
    /// Runs of `indices` that are culled one by one when an instance is only
    /// partly in view. Set by [`Geometry::clustered`].
    #[cfg(feature = "virtual-geometry")]
    pub clusters: Option<crate::clusters::Clusters>,
}
#[derive(Clone)]
pub struct Geometry(pub Arc<Data>);
impl Geometry {
    pub fn deformable(&self) -> bool {
        #[cfg(feature = "gpu-skinning")]
        {
            self.0.pose_bounds.is_some()
        }
        #[cfg(not(feature = "gpu-skinning"))]
        {
            false
        }
    }
    pub fn new(vertices: Vec<Vertex>, indices: Vec<u32>) -> Result<Self, GeometryError> {
        Self::new_with_attributes(vertices, indices, VertexAttributes::default())
    }
    /// `bounds` covers every given vertex, used by a triangle or not, and all of
    /// them are uploaded. Pass only the vertices the indices refer to.
    pub fn new_with_attributes(
        vertices: Vec<Vertex>,
        indices: Vec<u32>,
        attributes: VertexAttributes,
    ) -> Result<Self, GeometryError> {
        if vertices.is_empty() || indices.is_empty() {
            return Err(GeometryError::Empty);
        }
        if vertices.len() > u32::MAX as usize || indices.len() > u32::MAX as usize {
            return Err(GeometryError::TooLarge);
        }
        if !indices.len().is_multiple_of(3) {
            return Err(GeometryError::IncompleteTriangle);
        }
        if grid::max_index_simd(&indices) as usize >= vertices.len() {
            return Err(GeometryError::IndexOutOfRange);
        }
        let n = vertices.len();
        if let Some(uvs) = &attributes.uvs
            && (uvs.len() != n || !grid::all_finite_f32_simd(uvs.as_flattened()))
        {
            return Err(GeometryError::InvalidVertex);
        }
        if let Some(colors) = &attributes.colors
            && (colors.len() != n || !grid::all_finite_f32_simd(colors.as_flattened()))
        {
            return Err(GeometryError::InvalidVertex);
        }
        if let Some(tangents) = &attributes.tangents
            && (tangents.len() != n || !grid::all_finite_f32_simd(tangents.as_flattened()))
        {
            return Err(GeometryError::InvalidVertex);
        }
        #[cfg(feature = "asset-light")]
        if attributes.light_uvs.as_ref().is_some_and(|v| v.len() != n) {
            return Err(GeometryError::InvalidVertex);
        }
        let bounds = grid::validate_vertices_and_bounds_simd(&vertices)
            .ok_or(GeometryError::InvalidVertex)?;
        Ok(Self(Arc::new(Data {
            #[cfg(feature = "gpu-skinning")]
            pose_bounds: None,
            vertices: Arc::from(vertices),
            indices: Arc::from(indices),
            bounds,
            attributes,
            #[cfg(feature = "virtual-geometry")]
            clusters: None,
        })))
    }
    /// The same mesh with other attributes. Their lengths and values are not checked.
    pub fn replace_attributes(&self, attributes: VertexAttributes) -> Self {
        Self(Arc::new(Data {
            #[cfg(feature = "gpu-skinning")]
            pose_bounds: None,
            vertices: Arc::clone(&self.0.vertices),
            indices: Arc::clone(&self.0.indices),
            bounds: self.0.bounds,
            attributes,
            #[cfg(feature = "virtual-geometry")]
            clusters: self.0.clusters.clone(),
        }))
    }
    pub fn with_uvs(&self, uvs: Vec<[f32; 2]>) -> Result<Self, GeometryError> {
        if self.deformable() {
            return Err(GeometryError::Deformable);
        }
        if uvs.len() != self.0.vertices.len()
            || uvs.iter().any(|u| !u[0].is_finite() || !u[1].is_finite())
        {
            return Err(GeometryError::InvalidVertex);
        }
        let mut attrs = self.0.attributes.clone();
        attrs.uvs = Some(Arc::from(uvs));
        Ok(self.replace_attributes(attrs))
    }
    pub fn with_colors(&self, colors: Vec<[f32; 4]>) -> Result<Self, GeometryError> {
        if self.deformable() {
            return Err(GeometryError::Deformable);
        }
        if colors.len() != self.0.vertices.len()
            || colors.iter().any(|c| c.iter().any(|x| !x.is_finite()))
        {
            return Err(GeometryError::InvalidVertex);
        }
        let mut attrs = self.0.attributes.clone();
        attrs.colors = Some(Arc::from(colors));
        Ok(self.replace_attributes(attrs))
    }
    pub fn with_tangents(&self, tangents: Vec<[f32; 4]>) -> Result<Self, GeometryError> {
        if self.deformable() {
            return Err(GeometryError::Deformable);
        }
        if tangents.len() != self.0.vertices.len()
            || tangents.iter().any(|t| t.iter().any(|x| !x.is_finite()))
        {
            return Err(GeometryError::InvalidVertex);
        }
        let mut attrs = self.0.attributes.clone();
        attrs.tangents = Some(Arc::from(tangents));
        Ok(self.replace_attributes(attrs))
    }
    /// Second UV set for light maps, `0..1` as unorm16.
    #[cfg(feature = "asset-light")]
    pub fn with_light_uvs(&self, uvs: Vec<[u16; 2]>) -> Result<Self, GeometryError> {
        if self.deformable() {
            return Err(GeometryError::Deformable);
        }
        if uvs.len() != self.0.vertices.len() {
            return Err(GeometryError::InvalidVertex);
        }
        let mut attrs = self.0.attributes.clone();
        attrs.light_uvs = Some(Arc::from(uvs));
        Ok(self.replace_attributes(attrs))
    }
    #[cfg(feature = "asset-light")]
    pub fn light_uvs(&self) -> Option<&[[u16; 2]]> {
        self.0.attributes.light_uvs.as_deref()
    }
    pub fn uvs(&self) -> Option<&[[f32; 2]]> {
        self.0.attributes.uvs.as_deref()
    }
    /// Optional conforming tetrahedral volume attached to this geometry.
    #[cfg(any(feature = "shell-clip", feature = "asset-volume"))]
    pub fn volume(&self) -> Option<&volume::TetraVolume> {
        self.0.attributes.volume.as_deref()
    }
    /// Validate and attach a conforming tetrahedral [`TetraVolume`] to this geometry.
    #[cfg(any(feature = "shell-clip", feature = "asset-volume"))]
    pub fn with_volume(self, volume: volume::TetraVolume) -> Result<Self, GeometryError> {
        volume.validate(&self.0.vertices)?;
        let mut attrs = self.0.attributes.clone();
        attrs.volume = Some(Arc::new(volume));
        Ok(self.replace_attributes(attrs))
    }
    pub fn colors(&self) -> Option<&[[f32; 4]]> {
        self.0.attributes.colors.as_deref()
    }
    pub fn tangents(&self) -> Option<&[[f32; 4]]> {
        self.0.attributes.tangents.as_deref()
    }
    pub fn attributes(&self) -> &VertexAttributes {
        &self.0.attributes
    }
    pub fn vertices(&self) -> &[Vertex] {
        &self.0.vertices
    }
    pub fn indices(&self) -> &[u32] {
        &self.0.indices
    }
    pub fn bounds(&self) -> Bounds {
        #[cfg(feature = "gpu-skinning")]
        if let Some(b) = &self.0.pose_bounds {
            return *b.read().unwrap_or_else(|e| e.into_inner());
        }
        self.0.bounds
    }
    /// True when this geometry carries CPU/GPU cluster or virtual-geometry DAG metadata.
    pub fn has_clusters(&self) -> bool {
        #[cfg(feature = "virtual-geometry")]
        {
            self.0.clusters.is_some()
        }
        #[cfg(not(feature = "virtual-geometry"))]
        {
            false
        }
    }
    /// The clusters of a geometry built by [`Geometry::clustered`] or [`Geometry::virtualized`].
    #[cfg(feature = "virtual-geometry")]
    pub fn clusters(&self) -> Option<&crate::clusters::Clusters> {
        self.0.clusters.as_ref()
    }
    /// The multi-level watertight cluster DAG built by [`Geometry::virtualized`].
    #[cfg(feature = "virtual-geometry")]
    pub fn dag(&self) -> Option<&crate::dag::ClusterDag> {
        self.0.clusters.as_ref().and_then(|c| c.dag.as_deref())
    }
    /// Tight EPOS-14 + Ritter object-space bounding sphere of this geometry.
    pub fn bounding_sphere(&self) -> crate::simd::BoundingSphere {
        if self.deformable() {
            let b = self.bounds();
            return crate::simd::BoundingSphere::new(b.center, b.half_size.length());
        }
        let mut pts = Vec::with_capacity(self.0.vertices.len().min(4096));
        let stride = (self.0.vertices.len() / 4096).max(1);
        for v in self.0.vertices.iter().step_by(stride) {
            pts.push(v.position);
        }
        if stride > 1 {
            let mut s = crate::simd::compute_sphere_epos14(&pts);
            let mut r2 = s.radius * s.radius;
            let c = Vec3::from(s.center);
            for v in self.0.vertices.iter() {
                let d2 = (Vec3::from(v.position) - c).length_squared();
                if d2 > r2 {
                    r2 = d2;
                }
            }
            s.radius = r2.sqrt() * (1.0 + 4.0 * f32::EPSILON);
            s
        } else {
            crate::simd::compute_sphere_epos14(&pts)
        }
    }
    /// Only meaningful while this allocation is alive. Caches must hold an Arc or Weak.
    pub fn key(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }
    /// A box centered on the origin, like three.js `BoxGeometry(width, height, depth)`.
    /// Every size must be positive and finite.
    pub fn box_geometry(width: f32, height: f32, depth: f32) -> Result<Self, GeometryError> {
        let half = Vec3::new(width, height, depth) * 0.5;
        if !(half.is_finite() && half.min_element() > 0.0) {
            return Err(GeometryError::InvalidDimension);
        }
        let mut v = Vec::with_capacity(24);
        let mut uvs = Vec::with_capacity(24);
        let mut i = Vec::with_capacity(36);
        for n in [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z] {
            let a = if n.x != 0. {
                -n.x * Vec3::Z
            } else if n.z < 0. {
                -Vec3::X
            } else {
                Vec3::X
            };
            let b = n.cross(a);
            let k = v.len() as u32;
            for (p, uv) in [
                (n - a - b, [0., 0.]),
                (n + a - b, [1., 0.]),
                (n + a + b, [1., 1.]),
                (n - a + b, [0., 1.]),
            ] {
                v.push(Vertex::new(p * half, n));
                uvs.push(uv);
            }
            i.extend([k, k + 1, k + 2, k, k + 2, k + 3]);
        }
        Self::new_with_attributes(
            v,
            i,
            VertexAttributes {
                uvs: Some(Arc::from(uvs)),
                ..Default::default()
            },
        )
    }
    /// A rectangle in the XY plane facing +Z, like three.js `PlaneGeometry(width, height)`.
    pub fn plane_geometry(width: f32, height: f32) -> Result<Self, GeometryError> {
        let half = Vec3::new(width, height, 0.) * 0.5;
        if !(half.is_finite() && width > 0. && height > 0.) {
            return Err(GeometryError::InvalidDimension);
        }
        let corner = |x: f32, y: f32| Vertex::new(Vec3::new(x, y, 0.) * half, Vec3::Z);
        Self::new_with_attributes(
            vec![
                corner(-1., -1.),
                corner(1., -1.),
                corner(1., 1.),
                corner(-1., 1.),
            ],
            vec![0, 1, 2, 0, 2, 3],
            VertexAttributes {
                uvs: Some(Arc::from([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])),
                ..Default::default()
            },
        )
    }
    /// A capped cylinder or cone around the Y axis, centered on the origin, like
    /// three.js `CylinderGeometry(radiusTop, radiusBottom, height, radialSegments)`.
    /// One radius may be zero; `radial_segments` is at least three.
    pub fn cylinder_geometry(
        radius_top: f32,
        radius_bottom: f32,
        height: f32,
        radial_segments: u32,
    ) -> Result<Self, GeometryError> {
        let radii = [radius_top, radius_bottom];
        if !(radii.iter().all(|r| r.is_finite() && *r >= 0.)
            && radius_top + radius_bottom > 0.
            && height.is_finite()
            && height > 0.
            && (3..=1 << 20).contains(&radial_segments))
        {
            return Err(GeometryError::InvalidDimension);
        }
        let n = radial_segments;
        let slope = (radius_bottom - radius_top) / height;
        let caps = usize::from(radius_top > 0.) + usize::from(radius_bottom > 0.);
        let v_cap = 2 * (n as usize + 1) + caps * (n as usize + 2);
        let i_cap = 6 * n as usize + caps * 3 * n as usize;
        let mut vertices = Vec::with_capacity(v_cap);
        let mut uvs = Vec::with_capacity(v_cap);
        let mut indices = Vec::with_capacity(i_cap);
        // Side: a top and a bottom ring with a duplicated seam column.
        for column in 0..=n {
            let u = column as f32 / n as f32;
            let (sin, cos) = if column == n {
                (0., 1.)
            } else {
                (u * std::f32::consts::TAU).sin_cos()
            };
            let normal = Vec3::new(sin, slope, cos).normalize();
            for (radius, y, v_coord) in [(radius_top, 0.5, 1.0), (radius_bottom, -0.5, 0.0)] {
                vertices.push(Vertex::new(
                    Vec3::new(sin * radius, y * height, cos * radius),
                    normal,
                ));
                uvs.push([u, v_coord]);
            }
            if column < n {
                let (top, bottom) = (column * 2, column * 2 + 1);
                // A zero radius collapses one triangle of the quad: emit only the other.
                if radius_bottom > 0. {
                    indices.extend([top, bottom, bottom + 2]);
                }
                if radius_top > 0. {
                    indices.extend([top, bottom + 2, top + 2]);
                }
            }
        }
        // Caps: a center and one vertex per column, with flat normals.
        for (radius, y, normal) in [(radius_top, 0.5, Vec3::Y), (radius_bottom, -0.5, -Vec3::Y)] {
            if radius == 0. {
                continue;
            }
            let center = vertices.len() as u32;
            vertices.push(Vertex::new(Vec3::Y * (y * height), normal));
            uvs.push([0.5, 0.5]);
            for column in 0..n {
                let (sin, cos) = (column as f32 / n as f32 * std::f32::consts::TAU).sin_cos();
                vertices.push(Vertex::new(
                    Vec3::new(sin * radius, y * height, cos * radius),
                    normal,
                ));
                uvs.push([0.5 + 0.5 * cos, 0.5 + 0.5 * sin * normal.y]);
                let (a, b) = (center + 1 + column, center + 1 + (column + 1) % n);
                indices.extend(if y > 0. {
                    [center, a, b]
                } else {
                    [center, b, a]
                });
            }
        }
        Self::new_with_attributes(
            vertices,
            indices,
            VertexAttributes {
                uvs: Some(Arc::from(uvs)),
                ..Default::default()
            },
        )
    }
    /// A regular grid on [0,1]². `du × dv` is the outward winding.
    pub fn surface(
        u: u32,
        v: u32,
        mut sample: impl FnMut(f32, f32) -> Vertex,
    ) -> Result<Self, GeometryError> {
        Self::surface_with_uvs(u, v, |uf, vf| (sample(uf, vf), [uf, vf]))
    }
    /// A sphere centered on the origin, like three.js
    /// `SphereGeometry(radius, widthSegments, heightSegments)`. Positive finite
    /// radius, at least three segments around and two from pole to pole. The
    /// seam and both poles are closed exactly and no zero-area triangle is emitted.
    pub fn sphere_geometry(
        radius: f32,
        width_segments: u32,
        height_segments: u32,
    ) -> Result<Self, GeometryError> {
        let (segments, rings) = (width_segments, height_segments);
        if !(radius.is_finite() && radius > 0. && segments >= 3 && rings >= 2) {
            return Err(GeometryError::InvalidDimension);
        }
        let mut grid = Self::surface(segments, rings, |u, v| {
            // sin(TAU) and sin(PI) are not zero in f32: pin the last column and row.
            let (s, c) = if u == 1. {
                (0., 1.)
            } else {
                (u * std::f32::consts::TAU).sin_cos()
            };
            let (r, y) = if v == 1. {
                (0., -1.)
            } else {
                (v * std::f32::consts::PI).sin_cos()
            };
            let n = Vec3::new(-r * c, y, r * s);
            Vertex::new(n * radius, n)
        })?;
        let Some(data) = Arc::get_mut(&mut grid.0) else {
            return Err(GeometryError::InvalidVertex);
        };
        if let Some(uvs) = &mut data.attributes.uvs {
            for [u, v] in Arc::make_mut(uvs) {
                if *v == 0. {
                    *u += 0.5 / segments as f32;
                }
                if *v == 1. {
                    *u -= 0.5 / segments as f32;
                }
                *v = 1. - *v;
            }
        }
        let mut indices = Vec::with_capacity(6 * segments as usize * (rings - 1) as usize);
        for y in 0..rings {
            for x in 0..segments {
                let b = y * (segments + 1) + x;
                let c = b + segments + 1;
                if y != 0 {
                    indices.extend([b + 1, b, c + 1]);
                }
                if y + 1 != rings {
                    indices.extend([b, c, c + 1]);
                }
            }
        }
        data.indices = indices.into();
        Ok(grid)
    }
}

#[derive(Clone, Copy, Debug)]
/// The fields of three.js `MeshStandardMaterial`, in linear RGB.
pub struct Material {
    pub color: Vec3,
    pub roughness: f32,
    pub metalness: f32,
    pub emissive: Vec3,
}
impl Default for Material {
    fn default() -> Self {
        Self {
            color: Vec3::ONE,
            roughness: 0.55,
            metalness: 0.,
            emissive: Vec3::ZERO,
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
/// `Mesh::new(geometry, 0xff8800)`: an sRGB hex color, as in three.js.
impl From<u32> for Material {
    fn from(hex: u32) -> Self {
        Color::hex(hex).into()
    }
}
/// Linear RGB. `Color::hex(0xff8800)` converts an sRGB hex triplet like three.js `Color`.
pub type Color = Vec3;
pub trait ColorHex {
    /// `0xRRGGBB` in sRGB to linear RGB.
    fn hex(rgb: u32) -> Self;
}
impl ColorHex for Vec3 {
    fn hex(rgb: u32) -> Self {
        let channel = |shift: u32| {
            let c = ((rgb >> shift) & 0xFF) as f32 / 255.;
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        };
        Vec3::new(channel(16), channel(8), channel(0))
    }
}
impl Material {
    pub fn metal(color: Vec3, roughness: f32) -> Self {
        Self {
            color,
            roughness,
            metalness: 1.,
            ..Default::default()
        }
    }
    pub fn glow(emissive: Vec3) -> Self {
        Self {
            color: Vec3::ZERO,
            emissive,
            ..Default::default()
        }
    }
}
#[derive(Clone)]
pub struct Level {
    pub geometry: Geometry,
    /// Object-space geometric error, positive and finite.
    pub error: f32,
    /// Tight object-space bounding sphere for sphere-based LOD evaluation.
    pub sphere: crate::simd::BoundingSphere,
}
/// `bounds` and `radius` cover every level and `levels` is sorted by ascending
/// error. Use [`Mesh::new`] and [`Mesh::with_lod`] to keep that true.
#[derive(Clone)]
pub struct Mesh {
    pub material: Material,
    /// Zero-based layer in the textured renderer's base color array.
    #[cfg(feature = "textures")]
    pub base_map: Option<u32>,
    /// Zero-based entry in the forward PBR material table. Takes precedence
    /// over `base_map` in that renderer only. Invalid IDs use scalar shading.
    #[cfg(feature = "pbr")]
    pub material_id: Option<u32>,
    pub surface_detail: SurfaceDetail,
    /// Which environment of `LightingPipeline` lights this mesh and shows in it, below
    /// [`MAX_ENVIRONMENTS`](crate::surface::MAX_ENVIRONMENTS). One that is not installed
    /// leaves the light to the hemisphere. Other renderers know no environments.
    pub environment: u8,
    pub layers: u32,
    pub geometry: Geometry,
    pub bounds: Bounds,
    pub radius: f32,
    /// Tight object-space bounding sphere enclosing `geometry` and all LOD levels.
    pub sphere: crate::simd::BoundingSphere,
    pub levels: Option<Arc<Vec<Level>>>,
    /// Whether this mesh casts directional shadows.
    pub cast_shadows: bool,
    /// Whether this mesh contributes full strength to screen-space contact shadows.
    pub cast_contact_shadows: bool,
    /// Marks this mesh as a static shadow caster eligible for Stage 2 shadow caching.
    pub static_caster: bool,
    /// Whether clustered culling is active when the geometry carries cluster metadata.
    pub use_clusters: bool,
    /// Whether back faces are drawn. `false` drops them, from shadows too, only where the mesh is
    /// drawn by clusters or by a hierarchy. A mesh drawn whole always shows both sides.
    pub double_sided: bool,
    /// Maximum view distance from bounding-sphere surface before culling (`0.0` = infinite).
    pub max_distance: f32,
    /// Minimum projected bounding-sphere diameter in screen pixels (`0.0` = disabled).
    pub min_screen_pixels: f32,
    /// Per-mesh LOD error budget multiplier (`1.0` = default, `< 1.0` = finer, `> 1.0` = coarser).
    pub lod_bias: f32,
}
impl Mesh {
    pub fn deformable(&self) -> bool {
        self.geometry.deformable()
            || self
                .levels
                .as_ref()
                .is_some_and(|levels| levels.iter().any(|level| level.geometry.deformable()))
    }
    pub fn new(geometry: Geometry, material: impl Into<Material>) -> Self {
        let bounds = geometry.bounds();
        let radius = bounds.half_size.length();
        Self {
            bounds,
            radius,
            sphere: crate::simd::BoundingSphere::new(bounds.center, radius),
            geometry,
            material: material.into(),
            surface_detail: SurfaceDetail::Standard,
            environment: 0,
            #[cfg(feature = "textures")]
            base_map: None,
            #[cfg(feature = "pbr")]
            material_id: None,
            layers: 1,
            levels: None,
            cast_shadows: true,
            cast_contact_shadows: true,
            static_caster: false,
            use_clusters: true,
            double_sided: true,
            max_distance: 0.0,
            min_screen_pixels: 0.0,
            lod_bias: 1.0,
        }
    }
    /// Multiply base RGB by the selected layer. UVs are passed through without
    /// flipping. Missing UVs sample (0,0); missing layers leave the tint intact.
    #[cfg(feature = "textures")]
    pub fn with_base_map(mut self, layer: u32) -> Self {
        self.base_map = Some(layer);
        self
    }
    #[cfg(feature = "pbr")]
    pub fn with_material_id(mut self, id: u32) -> Self {
        self.material_id = Some(id);
        self
    }
    /// Mark this mesh as a static shadow caster for cached static shadow maps.
    pub fn as_static(mut self) -> Self {
        self.static_caster = true;
        self
    }
    /// Replace the geometry by its clustered form (see [`Geometry::clustered`]):
    /// a view that sees only part of the mesh then draws only the clusters in
    /// its frustum. Worth it for meshes far larger than a cluster.
    #[cfg(feature = "virtual-geometry")]
    pub fn with_clusters(mut self, max_triangles: u32) -> Result<Self, GeometryError> {
        self.geometry = self.geometry.clustered(max_triangles)?;
        Ok(self)
    }
    /// Replace the geometry by its Stage 3 watertight virtual-geometry DAG form.
    #[cfg(feature = "virtual-geometry")]
    pub fn with_virtual_geometry(mut self, max_triangles: u32) -> Result<Self, GeometryError> {
        self.geometry = self.geometry.virtualized(max_triangles)?;
        Ok(self)
    }
    /// Replace the geometry by a fast QEM-only Stage 3 virtual-geometry DAG form.
    #[cfg(feature = "virtual-geometry")]
    pub fn with_virtual_geometry_fast(mut self, max_triangles: u32) -> Result<Self, GeometryError> {
        self.geometry = self.geometry.virtualized_fast(max_triangles)?;
        Ok(self)
    }
    /// Cull this mesh once its bounding sphere lies farther than `max_distance` (`0.0` = infinite).
    pub fn with_max_distance(mut self, max_distance: f32) -> Self {
        self.max_distance = if max_distance.is_finite() && max_distance > 0.0 {
            max_distance
        } else {
            0.0
        };
        self
    }
    /// Cull this mesh once its projected bounding-sphere diameter drops below `pixels` (`0.0` = off).
    pub fn with_min_screen_pixels(mut self, pixels: f32) -> Self {
        self.min_screen_pixels = if pixels.is_finite() && pixels > 0.0 {
            pixels
        } else {
            0.0
        };
        self
    }
    /// Scale the camera LOD error budget for this mesh (`< 1.0` keeps finer LODs farther, `> 1.0` switches sooner).
    pub fn with_lod_bias(mut self, lod_bias: f32) -> Self {
        self.lod_bias = if lod_bias.is_finite() && lod_bias > 0.0 {
            lod_bias.max(1e-3)
        } else {
            1.0
        };
        self
    }
    /// Toggle cluster culling for a clustered geometry without swapping geometry buffers.
    pub fn with_clusters_enabled(mut self, enabled: bool) -> Self {
        self.use_clusters = enabled;
        self
    }
    /// Keep (`true`) or drop (`false`) the back faces of clusters and hierarchies. A mesh drawn
    /// whole shows both sides either way, see [`Mesh::double_sided`].
    pub fn with_double_sided(mut self, double_sided: bool) -> Self {
        self.double_sided = double_sided;
        self
    }
    /// Replace `geometry` and recompute `bounds`, `radius`, and `sphere` across `geometry` and all LODs.
    pub fn set_geometry(&mut self, geometry: Geometry) {
        let mut bounds = geometry.bounds();
        let mut sphere = crate::simd::BoundingSphere::new(bounds.center, bounds.half_size.length());
        if let Some(levels) = &self.levels {
            for level in levels.iter() {
                bounds = bounds.union(level.geometry.bounds());
                sphere = crate::simd::merge_spheres(sphere, level.sphere);
            }
        }
        self.geometry = geometry;
        self.bounds = bounds;
        self.radius = bounds.half_size.length();
        self.sphere = sphere;
    }
    pub fn with_surface_detail(mut self, detail: SurfaceDetail) -> Self {
        self.surface_detail = detail;
        self
    }
    pub fn with_environment(mut self, environment: u8) -> Self {
        self.environment = environment;
        self
    }
    pub fn with_shadows(mut self, cast: bool) -> Self {
        self.cast_shadows = cast;
        self
    }
    pub fn with_contact_shadows(mut self, cast: bool) -> Self {
        self.cast_contact_shadows = cast;
        self
    }
    pub fn geometry(&self) -> &Geometry {
        &self.geometry
    }
    pub fn bounds(&self) -> Bounds {
        self.bounds
    }
    /// Mutable three.js-style `LOD.addLevel(geometry, error)` helper on [`Mesh`].
    pub fn add_level(
        &mut self,
        geometry: Geometry,
        error: f32,
    ) -> Result<&mut Self, GeometryError> {
        if !(error.is_finite() && error > 0.) {
            return Err(GeometryError::InvalidLodError);
        }
        let sphere = geometry.bounding_sphere();
        self.bounds = self.bounds.union(geometry.bounds());
        self.radius = self.bounds.half_size.length();
        self.sphere = crate::simd::merge_spheres(self.sphere, sphere);
        let levels = Arc::make_mut(self.levels.get_or_insert_with(Default::default));
        let i = levels.partition_point(|l| l.error < error);
        levels.insert(
            i,
            Level {
                geometry,
                error,
                sphere,
            },
        );
        Ok(self)
    }
    /// Add multiple detail levels in `O(k log k + m)` time, matching repeated [`Self::add_level`]
    /// calls in exact equal-error order (newer levels first) and bounding volumes.
    pub fn add_levels(
        &mut self,
        levels: impl IntoIterator<Item = (Geometry, f32)>,
    ) -> Result<&mut Self, GeometryError> {
        let iter = levels.into_iter();
        let mut incoming = Vec::with_capacity(iter.size_hint().0);
        let (mut bounds, mut sphere) = (self.bounds, self.sphere);
        for (geometry, error) in iter {
            if !(error.is_finite() && error > 0.) {
                return Err(GeometryError::InvalidLodError);
            }
            let level_sphere = geometry.bounding_sphere();
            bounds = bounds.union(geometry.bounds());
            sphere = crate::simd::merge_spheres(sphere, level_sphere);
            incoming.push(Level {
                geometry,
                error,
                sphere: level_sphere,
            });
        }
        if incoming.is_empty() {
            return Ok(self);
        }
        self.bounds = bounds;
        self.radius = bounds.half_size.length();
        self.sphere = sphere;
        incoming.reverse();
        incoming.sort_by(|a, b| a.error.total_cmp(&b.error));
        match &mut self.levels {
            None => self.levels = Some(Arc::new(incoming)),
            Some(arc) => {
                let existing = Arc::make_mut(arc);
                let mut merged = Vec::with_capacity(existing.len() + incoming.len());
                {
                    let mut inc = incoming.into_iter().peekable();
                    let mut ext = existing.drain(..).peekable();
                    while let (Some(a), Some(b)) = (inc.peek(), ext.peek()) {
                        let take_inc = a.error <= b.error;
                        if let Some(item) = if take_inc { inc.next() } else { ext.next() } {
                            merged.push(item);
                        }
                    }
                    merged.extend(inc);
                    merged.extend(ext);
                }
                *existing = merged;
            }
        }
        Ok(self)
    }
    /// Add an alternative with a positive object-space geometric error. Order is irrelevant.
    pub fn with_lod(mut self, geometry: Geometry, error: f32) -> Result<Self, GeometryError> {
        self.add_level(geometry, error)?;
        Ok(self)
    }
    pub fn lods(&self) -> impl Iterator<Item = (f32, &Geometry)> {
        self.levels
            .iter()
            .flat_map(|levels| levels.iter())
            .map(|l| (l.error, &l.geometry))
    }
    /// The coarsest level whose error fits, or the original geometry.
    pub fn select(&self, max_error: f32) -> &Geometry {
        self.levels
            .iter()
            .flat_map(|levels| levels.iter())
            .rev()
            .find(|l| l.error <= max_error)
            .map_or(&self.geometry, |l| &l.geometry)
    }
    /// Object-space radius of the box around all levels.
    pub fn radius(&self) -> f32 {
        self.radius
    }
    pub fn has_lod(&self) -> bool {
        self.levels.is_some()
    }
}

/// Closest point on triangle `(a, b, c)` to `p` and its barycentric weights `[u, v, w]`.
#[inline]
pub fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, [f32; 3]) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-20);
        return (a + ab * v, [1.0 - v, v, 0.0]);
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-20);
        return (a + ac * w, [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-20);
        return (b + (c - b) * w, [0.0, 1.0 - w, w]);
    }
    let denom = 1.0 / (va + vb + vc).max(1e-20);
    let v = vb * denom;
    let w = vc * denom;
    (a + ab * v + ac * w, [1.0 - v - w, v, w])
}
