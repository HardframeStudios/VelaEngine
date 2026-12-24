//! Baked light of an asset: layers that add up with weights, and what lights each node.
//!
//! A layer holds the light a white matte surface sends out, in linear RGB, never negative.
//! Light by vertex is kept beside the geometry: nodes that differ only in light share one mesh.
//! References are one-based as everywhere in the asset, zero means absent.
use super::AssetError;
use std::sync::Arc;

/// Most layers of an asset: the texture array layers every WebGPU device has.
pub const MAX_LAYERS: usize = 256;
/// Most layers one group adds up at a time.
pub const MAX_ACTIVE_LAYERS: usize = 4;
/// Largest value a channel of RGB9E5 holds.
pub const RGB9E5_MAX: f32 = 65408.;
/// How far rounding may put a [`BakedSurface::Maps`] rectangle outside its map.
pub const RECT_TOLERANCE: f32 = 1e-5;

/// What is baked into a layer, as a set of bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct LightContent(pub u32);
impl LightContent {
    pub const NONE: Self = Self(0);
    /// Diffuse light of the sun. Replaces that of the live sun, the highlight stays live.
    pub const SUN: Self = Self(1);
    /// Diffuse light of the sky. Replaces the live sky and diffuse IBL.
    pub const SKY: Self = Self(2);
    /// Any other light. Adds to the live light and replaces nothing.
    pub const LOCAL: Self = Self(4);
    pub const ALL: Self = Self(7);

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
    /// The live light a layer with this content stands in for.
    pub const fn replaced(self) -> Self {
        Self(self.0 & (Self::SUN.0 | Self::SKY.0))
    }
}
impl std::ops::BitOr for LightContent {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// How the texels of a map become linear light.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum LightEncoding {
    #[default]
    Linear,
    /// `light = range * texel²`, for formats that end at one. Square after filtering. The
    /// range only scales the light, so it can go into the weight of the layer.
    SquareRoot { range: f32 },
}
impl LightEncoding {
    /// Factor of the weight that leaves the shader with `texel` or `texel²`.
    pub const fn range(self) -> f32 {
        match self {
            Self::Linear => 1.,
            Self::SquareRoot { range } => range,
        }
    }
    pub const fn is_square_root(self) -> bool {
        matches!(self, Self::SquareRoot { .. })
    }
}

/// A square light map in a file of its own. The pixel format depends on the device, so the
/// asset names the file and the application decides how to load it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LightMap {
    pub file: String,
    /// Side in texels. All maps of an asset are layers of one array and have the same.
    pub size: u32,
    /// Either all maps of an asset are linear or none is. Ranges may differ.
    pub encoding: LightEncoding,
}

/// Light that is switched and weighted as a whole.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LightLayer {
    pub name: String,
    pub contains: LightContent,
    /// Needed by the groups of surfaces lit by map.
    pub map: Option<LightMap>,
}

/// Surfaces whose light changes together: `Σ weight * layer`. What it stands for is up to
/// the application.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LightGroup {
    /// Layer and its weight, at least zero. Layer zero is a free place.
    pub active: [(u32, f32); MAX_ACTIVE_LAYERS],
}
impl LightGroup {
    /// `None` when there are more layers than [`MAX_ACTIVE_LAYERS`].
    pub fn new(layers: &[(u32, f32)]) -> Option<Self> {
        let mut active = [(0, 0.); MAX_ACTIVE_LAYERS];
        active.get_mut(..layers.len())?.copy_from_slice(layers);
        Some(Self { active })
    }
    /// Occupied places. A layer with weight zero is one of them.
    pub fn layers(&self) -> impl Iterator<Item = (u32, f32)> + '_ {
        self.active.iter().copied().filter(|(layer, _)| *layer != 0)
    }
    /// The live light the group replaces, whatever the weights. An error when a layer is
    /// missing, a weight is negative or not finite, or two layers replace different light.
    pub fn replaced(&self, layers: &[LightLayer]) -> Result<LightContent, AssetError> {
        let mut replaced = LightContent::NONE;
        for (id, weight) in self.layers() {
            let layer = layers.get(id as usize - 1).ok_or(AssetError::Light)?;
            let own = layer.contains.replaced();
            let differs = replaced != LightContent::NONE && own != replaced;
            if !(weight.is_finite() && weight >= 0.) || own != LightContent::NONE && differs {
                return Err(AssetError::Light);
            }
            replaced = replaced | own;
        }
        Ok(replaced)
    }
}

/// Where the light of a surface comes from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BakedSurface {
    /// From the maps of the active layers, at `rect.xy + light_uv * rect.zw`. The geometry
    /// has [`crate::geometry::VertexAttributes::light_uvs`].
    Maps {
        /// Offset and scale, inside the map.
        rect: [f32; 4],
        /// Density of the map on the surface in the world, to choose a mip by distance.
        texels_per_metre: f32,
    },
    /// From the vertices: [`AssetLight::streams`], one-based.
    Vertices { stream: u32 },
}

/// Light of one node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightSurface {
    /// One-based, as [`super::Node::parent`].
    pub node: u32,
    /// [`AssetLight::groups`], one-based.
    pub group: u32,
    pub light: BakedSurface,
}

/// Light by vertex of one or more nodes with the same geometry.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LightStream {
    /// One-based.
    pub geometry: u32,
    /// For each layer of the asset RGB9E5 of every vertex, see [`unpack_rgb9e5`]. `None` is
    /// a layer without light here.
    pub planes: Vec<Option<Arc<[u32]>>>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AssetLight {
    pub layers: Vec<LightLayer>,
    pub groups: Vec<LightGroup>,
    /// In the order of their nodes, at most one for each.
    pub surfaces: Vec<LightSurface>,
    pub streams: Vec<LightStream>,
}

/// What [`AssetLight::check`] needs to know of a geometry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LitGeometry {
    pub vertices: u32,
    pub light_uvs: bool,
}

impl AssetLight {
    pub fn is_empty(&self) -> bool {
        self == &Self::default()
    }

    /// Whether every reference, length and weight fits. `nodes` holds the one-based geometry
    /// of every node.
    pub fn check(&self, nodes: &[u32], geometries: &[LitGeometry]) -> Result<(), AssetError> {
        let fail = |bad| if bad { Err(AssetError::Light) } else { Ok(()) };
        fail(self.layers.len() > MAX_LAYERS)?;
        let mut first: Option<&LightMap> = None;
        for layer in &self.layers {
            fail(!LightContent::ALL.contains(layer.contains))?;
            let Some(map) = &layer.map else { continue };
            let range = map.encoding.range();
            let like = first.get_or_insert(map);
            fail(
                map.file.is_empty()
                    || map.size == 0
                    || !(range.is_finite() && range > 0.)
                    || like.size != map.size
                    || like.encoding.is_square_root() != map.encoding.is_square_root(),
            )?;
        }
        for group in &self.groups {
            group.replaced(&self.layers)?;
        }
        for stream in &self.streams {
            let vertices = item(geometries, stream.geometry)?.vertices as usize;
            let planes = &stream.planes;
            fail(
                planes.len() != self.layers.len()
                    || planes.iter().flatten().any(|p| p.len() != vertices),
            )?;
        }
        let mut last = 0;
        for surface in &self.surfaces {
            fail(surface.node <= last)?;
            last = surface.node;
            let group = item(&self.groups, surface.group)?;
            let geometry = *item(nodes, surface.node)?;
            let lit = item(geometries, geometry)?;
            match surface.light {
                BakedSurface::Vertices { stream } => {
                    fail(item(&self.streams, stream)?.geometry != geometry)?;
                }
                BakedSurface::Maps {
                    rect: [x, y, w, h],
                    texels_per_metre,
                } => {
                    let inside = -RECT_TOLERANCE..=1. + RECT_TOLERANCE;
                    fail(
                        !lit.light_uvs
                            || ![x, y, x + w, y + h].iter().all(|v| inside.contains(v))
                            || !(texels_per_metre.is_finite() && texels_per_metre > 0.),
                    )?;
                    for (layer, _) in group.layers() {
                        fail(item(&self.layers, layer)?.map.is_none())?;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Element of a one-based reference.
pub fn item<T>(all: &[T], id: u32) -> Result<&T, AssetError> {
    id.checked_sub(1)
        .and_then(|i| all.get(i as usize))
        .ok_or(AssetError::Light)
}

/// Linear RGB with a shared exponent, rounded to the nearest: red in the low nine bits, then
/// green, blue and five bits of exponent. Negative and NaN become zero.
pub fn pack_rgb9e5(light: [f32; 3]) -> u32 {
    let c = light.map(|x| if x > 0. { x.min(RGB9E5_MAX) } else { 0. });
    let top = c[0].max(c[1]).max(c[2]);
    let quantum = |e: i32| 2f64.powi(e - 9);
    let mut e = ((top.to_bits() >> 23) as i32 - 127).max(-16) + 1;
    if (f64::from(top) / quantum(e)).round() >= 512. {
        e += 1;
    }
    let [r, g, b] = c.map(|x| (f64::from(x) / quantum(e)).round() as u32);
    r | g << 9 | b << 18 | ((e + 15) as u32) << 27
}

pub fn unpack_rgb9e5(word: u32) -> [f32; 3] {
    let quantum = 2f32.powi((word >> 27) as i32 - 24);
    [0, 9, 18].map(|shift| (word >> shift & 511) as f32 * quantum)
}
