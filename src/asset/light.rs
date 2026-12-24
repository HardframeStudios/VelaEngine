//! Baked light of an asset (V6): layers that add up, light by vertex, and what lights a node.
//! Light by vertex is kept beside the geometry, so meshes that differ only in light share it.
use super::{AssetError, read::Reader};
use bytemuck::{Pod, Zeroable};
use std::sync::Arc;

/// Files with baked light. All other files keep their version and their bytes.
pub const LIGHT_VERSION: u32 = 6;
/// Bit of [`super::MeshHeader::attributes`]: a second UV set, unorm16x2.
pub const LIGHT_UV: u32 = 16;
/// Layers of a texture array every WebGPU device has.
pub const MAX_LAYERS: usize = 256;
/// Layers one group adds up at a time.
pub const MAX_ACTIVE_LAYERS: usize = 4;
/// What a layer holds. The first two replace the live light of the same source.
pub const CONTAINS_SUN: u32 = 1;
pub const CONTAINS_SKY: u32 = 2;
pub const CONTAINS_LOCAL: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct LightHeader {
    pub layers: u32,
    pub streams: u32,
    pub groups: u32,
    pub surfaces: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct LayerRecord {
    pub contains: u32,
    pub name_len: u32,
}
/// One-based layers, zero is a free place.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct LightGroup {
    pub layers: [u32; MAX_ACTIVE_LAYERS],
    pub weights: [f32; MAX_ACTIVE_LAYERS],
}
/// Light of a node: by vertex with a stream, by map without one.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct LightSurface {
    pub node: u32,
    pub group: u32,
    pub stream: u32,
    pub texels_per_metre: f32,
    /// Place of the second UV set in the map: offset, then scale.
    pub rect: [f32; 4],
}
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LightLayer {
    pub name: String,
    pub contains: u32,
}
/// RGB9E5 of every vertex of a geometry, one plane per layer.
#[derive(Clone, Debug, PartialEq)]
pub struct LightStream {
    pub geometry: u32,
    pub planes: Vec<Arc<[u32]>>,
}
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AssetLight {
    pub layers: Vec<LightLayer>,
    pub streams: Vec<LightStream>,
    pub groups: Vec<LightGroup>,
    pub surfaces: Vec<LightSurface>,
}

impl AssetLight {
    pub fn check(&self, nodes: &[u32], geometries: &[(u32, bool)]) -> Result<(), AssetError> {
        let layers = self.layers.len();
        let known = CONTAINS_SUN | CONTAINS_SKY | CONTAINS_LOCAL;
        let live = CONTAINS_SUN | CONTAINS_SKY;
        let fail = |bad| if bad { Err(AssetError::Light) } else { Ok(()) };
        fail(layers > MAX_LAYERS || self.layers.iter().any(|l| l.contains & !known != 0))?;
        for s in &self.streams {
            let vertices = geometry(geometries, s.geometry)?.0 as usize;
            fail(s.planes.len() != layers || s.planes.iter().any(|p| p.len() != vertices))?;
        }
        for g in &self.groups {
            fail(!g.weights.iter().all(|w| w.is_finite() && *w >= 0.))?;
            // One group answers once whether the live sun and sky are replaced.
            let mut replaced = None;
            for &id in g.layers.iter().filter(|id| **id != 0) {
                let layer = self.layers.get(id as usize - 1).ok_or(AssetError::Light)?;
                if layer.contains & live != 0 {
                    let now = layer.contains & live;
                    fail(replaced.replace(now).is_some_and(|before| before != now))?;
                }
            }
        }
        let mut last = 0;
        for s in &self.surfaces {
            fail(s.node <= last || s.group == 0 || s.group as usize > self.groups.len())?;
            last = s.node;
            let of = *nodes.get(s.node as usize - 1).ok_or(AssetError::Light)?;
            let mapped = geometry(geometries, of)?.1;
            match s.stream.checked_sub(1) {
                Some(i) => {
                    let stream = self.streams.get(i as usize).ok_or(AssetError::Light)?;
                    fail(stream.geometry != of)?;
                }
                None => fail(
                    !mapped
                        || !s.rect.iter().all(|x| x.is_finite())
                        || !(s.texels_per_metre.is_finite() && s.texels_per_metre > 0.),
                )?,
            }
        }
        Ok(())
    }

    pub fn write(&self, out: &mut Vec<u8>) {
        let h = LightHeader {
            layers: self.layers.len() as u32,
            streams: self.streams.len() as u32,
            groups: self.groups.len() as u32,
            surfaces: self.surfaces.len() as u32,
        };
        out.extend_from_slice(bytemuck::bytes_of(&h));
        for l in &self.layers {
            let (contains, name_len) = (l.contains, l.name.len() as u32);
            out.extend_from_slice(bytemuck::bytes_of(&LayerRecord { contains, name_len }));
            out.extend_from_slice(l.name.as_bytes());
        }
        out.extend_from_slice(bytemuck::cast_slice(&self.groups));
        out.extend_from_slice(bytemuck::cast_slice(&self.surfaces));
        for s in &self.streams {
            out.extend_from_slice(&s.geometry.to_le_bytes());
        }
        // Layer by layer, so one layer of the whole asset is one range of the file.
        for layer in 0..self.layers.len() {
            for s in &self.streams {
                out.extend_from_slice(bytemuck::cast_slice(&s.planes[layer]));
            }
        }
    }

    pub fn read(r: &mut Reader<'_>, geometries: &[(u32, bool)]) -> Result<Self, AssetError> {
        let h: LightHeader = r.pod()?;
        if h.layers as usize > MAX_LAYERS {
            return Err(AssetError::Light);
        }
        let mut layers = Vec::with_capacity(h.layers as usize);
        for _ in 0..h.layers {
            let l: LayerRecord = r.pod()?;
            let name = std::str::from_utf8(r.take(l.name_len as usize)?);
            layers.push(LightLayer {
                name: name.map_err(|_| AssetError::Light)?.into(),
                contains: l.contains,
            });
        }
        let groups = r.array(h.groups)?;
        let surfaces = r.array(h.surfaces)?;
        let ids = r.array::<u32>(h.streams)?;
        let mut streams = Vec::with_capacity(ids.len());
        streams.extend(ids.into_iter().map(|geometry| LightStream {
            geometry,
            planes: Vec::with_capacity(layers.len()),
        }));
        for _ in 0..h.layers {
            for s in &mut streams {
                s.planes
                    .push(r.shared(geometry(geometries, s.geometry)?.0)?);
            }
        }
        Ok(Self {
            layers,
            streams,
            groups,
            surfaces,
        })
    }
}

/// Vertices of a one-based geometry, and whether it has the second UV set.
fn geometry(all: &[(u32, bool)], id: u32) -> Result<(u32, bool), AssetError> {
    let at = id.checked_sub(1).ok_or(AssetError::Light)?;
    all.get(at as usize).copied().ok_or(AssetError::Light)
}
