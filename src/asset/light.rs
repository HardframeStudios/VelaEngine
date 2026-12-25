//! Baked light of an asset: layers that add up with weights, and what lights each node.
//!
//! A layer holds the light a white matte surface sends out, in linear RGB, never negative.
//! Light by vertex is kept beside the geometry: nodes that differ only in light share one mesh.
//! References are one-based as everywhere in the asset, zero means absent.
use super::{AssetError, read::Reader};
use crate::geometry::Geometry;
use bytemuck::{Pod, Zeroable};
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
    /// For each layer of the asset RGB9E5 of every vertex, see [`unpack_rgb9e5`], then of
    /// every vertex of the clusters if the geometry has a hierarchy, from coarse to fine:
    /// the light of cluster `c` starts [`crate::dag::ClusterDag::light_start`] values after
    /// the last vertex. `None` is a layer without light here.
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
    /// [`crate::dag::ClusterDag::light_vertices`] when the geometry has a hierarchy.
    pub cluster_vertices: u32,
    pub light_uvs: bool,
}
impl LitGeometry {
    /// Values in every plane of its streams.
    pub fn plane(&self) -> Result<u32, AssetError> {
        let all = self.vertices.checked_add(self.cluster_vertices);
        all.ok_or(AssetError::Size)
    }
}
impl From<&Geometry> for LitGeometry {
    fn from(g: &Geometry) -> Self {
        Self {
            vertices: g.vertices().len() as u32,
            cluster_vertices: g.dag().map_or(0, |dag| dag.light_vertices() as u32),
            light_uvs: g.light_uvs().is_some(),
        }
    }
}

/// Start of the light section. Then come the layers, each with its name and the name of its
/// map, the groups, the surfaces, the streams and the planes, layer by layer. `ranges::Index`
/// reads the same records: change both.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct LightHeader {
    pub layers: u32,
    pub groups: u32,
    pub surfaces: u32,
    pub streams: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct LayerRecord {
    pub contains: u32,
    pub name_len: u32,
    /// Zero without a map. Then the other fields are zero too.
    pub file_len: u32,
    pub size: u32,
    /// Zero for a linear map, else the range of a square-root one.
    pub range: f32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GroupRecord {
    pub layers: [u32; MAX_ACTIVE_LAYERS],
    pub weights: [f32; MAX_ACTIVE_LAYERS],
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct SurfaceRecord {
    pub node: u32,
    pub group: u32,
    /// Zero when lit by map. The fields below belong to the map.
    pub stream: u32,
    pub texels_per_metre: f32,
    pub rect: [f32; 4],
}
/// Words of a stream record: its geometry, then a bit for each layer whose plane is stored.
pub const fn stream_words(layers: usize) -> usize {
    1 + layers.div_ceil(32)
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
            let length = item(geometries, stream.geometry)?.plane()? as usize;
            let planes = &stream.planes;
            fail(
                planes.len() != self.layers.len()
                    || planes.iter().flatten().any(|p| p.len() != length),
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

impl AssetLight {
    /// Append the light section, once [`Self::check`] has passed.
    pub fn write(
        &self,
        out: &mut Vec<u8>,
        nodes: &[u32],
        geometries: &[LitGeometry],
    ) -> Result<(), AssetError> {
        self.check(nodes, geometries)?;
        let words = stream_words(self.layers.len());
        let planes = self.streams.iter().flat_map(|s| s.planes.iter().flatten());
        out.reserve(
            size_of::<LightHeader>()
                + self.layers.len() * size_of::<LayerRecord>()
                + self.groups.len() * size_of::<GroupRecord>()
                + self.surfaces.len() * size_of::<SurfaceRecord>()
                + self.streams.len() * words * 4
                + planes.map(|p| size_of_val(&**p)).sum::<usize>(),
        );
        out.extend_from_slice(bytemuck::bytes_of(&LightHeader {
            layers: self.layers.len() as u32,
            groups: self.groups.len() as u32,
            surfaces: self.surfaces.len() as u32,
            streams: self.streams.len() as u32,
        }));
        for layer in &self.layers {
            let map = layer.map.as_ref();
            let file = map.map_or("", |m| &m.file);
            out.extend_from_slice(bytemuck::bytes_of(&LayerRecord {
                contains: layer.contains.0,
                name_len: layer.name.len() as u32,
                file_len: file.len() as u32,
                size: map.map_or(0, |m| m.size),
                range: match map.map(|m| m.encoding) {
                    Some(LightEncoding::SquareRoot { range }) => range,
                    _ => 0.,
                },
            }));
            out.extend_from_slice(layer.name.as_bytes());
            out.extend_from_slice(file.as_bytes());
        }
        for group in &self.groups {
            out.extend_from_slice(bytemuck::bytes_of(&GroupRecord {
                layers: group.active.map(|(layer, _)| layer),
                weights: group.active.map(|(_, weight)| weight),
            }));
        }
        for &LightSurface { node, group, light } in &self.surfaces {
            let record = match light {
                BakedSurface::Vertices { stream } => SurfaceRecord {
                    stream,
                    ..SurfaceRecord::default()
                },
                BakedSurface::Maps {
                    rect,
                    texels_per_metre,
                } => SurfaceRecord {
                    rect,
                    texels_per_metre,
                    ..SurfaceRecord::default()
                },
            };
            out.extend_from_slice(bytemuck::bytes_of(&SurfaceRecord {
                node,
                group,
                ..record
            }));
        }
        let mut record = vec![0u32; words];
        for stream in &self.streams {
            record.fill(0);
            record[0] = stream.geometry;
            for (layer, _) in (stream.planes.iter().enumerate()).filter(|(_, p)| p.is_some()) {
                record[1 + layer / 32] |= 1 << (layer % 32);
            }
            out.extend_from_slice(bytemuck::cast_slice(&record));
        }
        // One layer of the whole asset is one range of the file.
        for layer in 0..self.layers.len() {
            for plane in (self.streams.iter()).filter_map(|s| s.planes[layer].as_ref()) {
                out.extend_from_slice(bytemuck::cast_slice(plane));
            }
        }
        Ok(())
    }

    /// Read what [`Self::write`] wrote. [`Self::check`] is up to the caller.
    pub fn read(r: &mut Reader<'_>, geometries: &[LitGeometry]) -> Result<Self, AssetError> {
        let h: LightHeader = r.pod()?;
        let count = h.layers as usize;
        if count > MAX_LAYERS {
            return Err(AssetError::Light);
        }
        let text = |bytes| std::str::from_utf8(bytes).map_err(|_| AssetError::Light);
        let mut layers = Vec::with_capacity(count);
        for _ in 0..count {
            let l: LayerRecord = r.pod()?;
            let name = text(r.take(l.name_len as usize)?)?.into();
            let file: String = text(r.take(l.file_len as usize)?)?.into();
            if file.is_empty() && (l.size != 0 || l.range != 0.) {
                return Err(AssetError::Light);
            }
            layers.push(LightLayer {
                name,
                contains: LightContent(l.contains),
                map: (!file.is_empty()).then_some(LightMap {
                    file,
                    size: l.size,
                    encoding: if l.range == 0. {
                        LightEncoding::Linear
                    } else {
                        LightEncoding::SquareRoot { range: l.range }
                    },
                }),
            });
        }
        let groups = r.array::<GroupRecord>(h.groups)?;
        let surfaces = r.array::<SurfaceRecord>(h.surfaces)?;
        let words = stream_words(count);
        let records = r.array::<u32>(
            h.streams
                .checked_mul(words as u32)
                .ok_or(AssetError::Size)?,
        )?;
        let mut streams = Vec::with_capacity(h.streams as usize);
        for record in records.chunks_exact(words) {
            // Bits past the last layer.
            let unknown = !count.is_multiple_of(32) && record[words - 1] >> (count % 32) != 0;
            if unknown {
                return Err(AssetError::Light);
            }
            streams.push(LightStream {
                geometry: record[0],
                planes: vec![None; count],
            });
        }
        for layer in 0..count {
            for (stream, record) in streams.iter_mut().zip(records.chunks_exact(words)) {
                if record[1 + layer / 32] >> (layer % 32) & 1 != 0 {
                    let length = item(geometries, stream.geometry)?.plane()?;
                    stream.planes[layer] = Some(r.shared(length)?);
                }
            }
        }
        Ok(Self {
            layers,
            groups: (groups.into_iter())
                .map(|g| LightGroup {
                    active: std::array::from_fn(|i| (g.layers[i], g.weights[i])),
                })
                .collect(),
            surfaces: (surfaces.into_iter())
                .map(|s| LightSurface {
                    node: s.node,
                    group: s.group,
                    light: if s.stream == 0 {
                        BakedSurface::Maps {
                            rect: s.rect,
                            texels_per_metre: s.texels_per_metre,
                        }
                    } else {
                        BakedSurface::Vertices { stream: s.stream }
                    },
                })
                .collect(),
            streams,
        })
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
