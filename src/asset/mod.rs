//! VELA: little-endian POD records and tightly packed mips. V1/V2 use BC; V3 tags the codec.
//! All references are one-based (zero means absent). Nodes are parent-first.
//! Meshlets carry the topology once; the indexed draw fallback is expanded on read.
use crate::{
    geometry::{Geometry, Material, Mesh},
    scene::{Object, Scene, SceneError},
};
use bytemuck::{Pod, Zeroable};
use glam::{Quat, Vec3};

#[cfg(feature = "asset-cache")]
pub mod cache;
#[cfg(feature = "asset-scene")]
pub mod components;
#[cfg(feature = "range-streaming")]
pub mod instances;
#[cfg(feature = "async-asset")]
pub mod loader;
#[cfg(feature = "range-streaming")]
pub mod ranges;
pub mod read;
#[cfg(feature = "texture-streaming")]
pub mod residency;
#[cfg(feature = "textures")]
pub mod upload;
#[cfg(feature = "visibility-streaming")]
pub mod visibility;

pub const MAGIC: [u8; 4] = *b"VELA";
pub const VERSION: u32 = 1;
/// V3 packs the profile above the low eight slot bits; legacy files imply BC.
pub const PROFILE_VERSION: u32 = 3;
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum Profile {
    #[default]
    Bc,
    Astc,
    Etc2,
}

/// V2 adds a second independent resolution array per material semantic.
/// Slots 5..9 correspond to slots 0..4. Bit 29 selects that array in a map ID.
pub const BUCKET_VERSION: u32 = 2;
pub const BUCKET: u32 = 1 << 29;
pub const IMAGE_SLOTS: usize = if cfg!(feature = "texture-buckets") {
    9
} else {
    5
};
pub const UV: u32 = 1;
pub const COLOR: u32 = 2;
pub const TANGENT: u32 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssetError {
    Header,
    UnsupportedVersion(u32),
    Truncated,
    Size,
    Geometry,
    Material,
    Node,
    Texture,
}
impl std::fmt::Display for AssetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "invalid VELA asset: {self:?}")
    }
}
impl std::error::Error for AssetError {}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Header {
    pub magic: [u8; 4],
    pub version: u32,
    pub materials: u32,
    pub geometries: u32,
    pub nodes: u32,
    pub textures: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct MeshHeader {
    pub vertices: u32,
    pub attributes: u32,
    pub clusters: u32,
    pub local_vertices: u32,
    pub triangles: u32,
    pub center: [f32; 3],
    pub half: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Surface {
    pub base: [f32; 4],
    pub emissive: [f32; 3],
    pub roughness: f32,
    pub metallic: f32,
    pub normal_scale: f32,
    pub occlusion_strength: f32,
    /// Base, normal, ORM, emissive array layers.
    pub maps: [u32; 4],
    /// 0 opaque, 1 mask, 2 blend.
    pub alpha: u32,
    pub cutoff: f32,
    pub double_sided: u32,
}
impl Default for Surface {
    fn default() -> Self {
        Self {
            base: [1.; 4],
            roughness: 0.55,
            normal_scale: 1.,
            occlusion_strength: 1.,
            cutoff: 0.5,
            ..Self::zeroed()
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Node {
    pub parent: u32,
    pub geometry: u32,
    pub material: u32,
    pub name_len: u32,
    pub translation: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
}
impl Default for Node {
    fn default() -> Self {
        Self {
            rotation: Quat::IDENTITY.to_array(),
            scale: [1.; 3],
            ..Self::zeroed()
        }
    }
}

/// The semantic also specifies the codec and color space in version 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Slot {
    Base,
    Normal,
    Orm,
    Emissive,
    Environment,
}
impl Slot {
    pub const ALL: [Self; 5] = [
        Self::Base,
        Self::Normal,
        Self::Orm,
        Self::Emissive,
        Self::Environment,
    ];
    pub fn semantic(index: usize) -> Option<Self> {
        (index < IMAGE_SLOTS).then(|| Self::ALL[index % 5])
    }
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ImageHeader {
    pub slot: u32,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
}
impl ImageHeader {
    pub fn binding(self) -> usize {
        (self.slot & 255) as usize
    }
    pub fn profile(self) -> Option<Profile> {
        match self.slot >> 8 {
            0 => Some(Profile::Bc),
            1 => Some(Profile::Astc),
            2 => Some(Profile::Etc2),
            _ => None,
        }
    }
    /// Mobile profiles store HDR cubes as RGBA16F; all material codecs are 16 B per 4×4 block.
    pub fn block(self) -> (u32, usize) {
        if self.binding() == Slot::Environment as usize && self.profile() != Some(Profile::Bc) {
            (1, 8)
        } else {
            (4, 16)
        }
    }
    pub fn mip_count(self) -> u32 {
        self.width
            .max(self.height)
            .checked_ilog2()
            .map_or(0, |n| n + 1)
    }
    pub fn level_bytes(self, mip: u32) -> Option<usize> {
        let (side, bytes) = self.block();
        let blocks = |n: u32| Some(n.checked_shr(mip)?.max(1).div_ceil(side) as usize);
        blocks(self.width)?
            .checked_mul(blocks(self.height)?)?
            .checked_mul(self.layers as usize)?
            .checked_mul(bytes)
    }
}

#[derive(Debug)]
pub struct Image<'a> {
    pub header: ImageHeader,
    /// Largest first, all layers together. Cube order +X -X +Y -Y +Z -Z.
    pub levels: Vec<&'a [u8]>,
}
pub type Asset<'a> = AssetData<&'a str, Image<'a>>;
pub struct AssetData<N, I> {
    pub materials: Vec<Surface>,
    pub geometries: Vec<Geometry>,
    pub nodes: Vec<(Node, N)>,
    #[cfg(feature = "asset-scene")]
    pub components: Vec<components::Component>,
    pub images: [Option<I>; IMAGE_SLOTS],
    /// Preconvolved SH, present with the environment only.
    pub diffuse: Option<[[f32; 4]; 9]>,
}
impl<N: AsRef<str>, I> AssetData<N, I> {
    /// Each call shares immutable geometry, including baked culling streams.
    pub fn instantiate(&self, scene: &mut Scene) -> Result<Vec<Object>, SceneError> {
        scene.reserve(self.nodes.len());
        let mut objects = Vec::with_capacity(self.nodes.len());
        for (n, name) in &self.nodes {
            let name = name.as_ref();
            let builder = match n.parent.checked_sub(1) {
                Some(i) => scene.child(objects[i as usize], name)?,
                None => scene.add(name),
            };
            let [x, y, z] = n.translation;
            let builder = builder
                .at(x, y, z)
                .rotate(Quat::from_array(n.rotation).normalize())
                .scale(n.scale.into());
            let id = if n.geometry == 0 {
                builder.id()
            } else {
                let s = self.materials[(n.material - 1) as usize];
                let mesh = Mesh::new(
                    self.geometries[(n.geometry - 1) as usize].clone(),
                    Material {
                        color: Vec3::from_slice(&s.base),
                        emissive: s.emissive.into(),
                        roughness: s.roughness,
                        metalness: s.metallic,
                    },
                )
                .with_double_sided(s.double_sided != 0);
                #[cfg(feature = "textures")]
                let mesh = Mesh {
                    base_map: s.maps[0].checked_sub(1),
                    ..mesh
                };
                #[cfg(feature = "pbr")]
                let mesh = mesh.with_material_id(n.material - 1);
                builder.with(mesh).id()
            };
            if !scene.contains(id) {
                return Err(SceneError::Full);
            }
            objects.push(id);
        }
        #[cfg(feature = "asset-scene")]
        for c in &self.components {
            let i = (c.node - 1) as usize;
            c.attach(scene, objects[i], &self.nodes[i].0)?;
        }
        Ok(objects)
    }

    #[cfg(feature = "asset-scene")]
    pub fn color_management(&self) -> Option<components::ColorManagement> {
        self.components
            .iter()
            .find_map(components::Component::color_management)
    }
}
