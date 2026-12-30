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
#[cfg(feature = "asset-compress")]
pub mod compress;
#[cfg(feature = "range-streaming")]
pub mod instances;
#[cfg(feature = "asset-light")]
pub mod light;
#[cfg(feature = "async-asset")]
pub mod loader;
pub mod lod;
pub use lod::{
    LodInstantiateOptions, LodInstantiation, LodPlan, LodTierThreshold, parse_lod_carrier_name,
};
#[cfg(feature = "range-streaming")]
pub mod ranges;
pub mod read;
#[cfg(feature = "texture-streaming")]
pub mod residency;
#[cfg(feature = "textures")]
pub mod upload;
#[cfg(feature = "pbr")]
pub use upload::ExtraLayer;
#[cfg(feature = "textures")]
pub use upload::MaterialUploadOptions;
#[cfg(all(feature = "pbr", feature = "texture-encode-bc"))]
pub use upload::OwnedExtraLayer;
#[cfg(feature = "visibility-streaming")]
pub mod visibility;

pub const MAGIC: [u8; 4] = *b"VELA";
pub const VERSION: u32 = 1;
/// V3 packs the profile above the low eight slot bits; legacy files imply BC.
pub const PROFILE_VERSION: u32 = 3;
/// V5 allows optional per-mesh serialized Stage 3/4 [`crate::dag::ClusterDag`] payloads
/// (bit 3 of [`MeshHeader::attributes`]) alongside V4 scene components.
pub const DAG_VERSION: u32 = 5;
/// V6 is V5 with baked light between the scene components and the images, see `light`.
/// Only files that hold baked light have this version.
pub const LIGHT_VERSION: u32 = 6;
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum Profile {
    #[default]
    Bc,
    Astc,
    Etc2,
    /// RGBA8, for devices without any block compression.
    Plain,
}

/// Optional codec override packed in bits `16..23` of [`ImageHeader::slot`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum ImageCodec {
    /// Default 16 B/block profile codec (BC7/BC5/BC6H/ASTC/ETC2/RGBA16F).
    #[default]
    Default = 0,
    /// 8 B/block BC1 RGBA (4 bpp for opaque sRGB Base / Emissive layers).
    Bc1 = 1,
    /// 8 B/block BC4 R (4 bpp single-channel linear data).
    Bc4 = 2,
}

/// V2 adds a second independent resolution array per material semantic.
/// Slots 5..9 correspond to slots 0..4. Bit 29 selects that array in a map ID.
pub const BUCKET_VERSION: u32 = 2;
pub const BUCKET: u32 = 1 << 29;
pub const BUCKET_LIMIT: u32 = 1 << 28;
/// Bucket flag per tier (`0..4`): tier 0 = `0`, tier 1 = `BUCKET` (`1<<29`),
/// tier 2 = `1<<28`, tier 3 = `3<<28` (backwards-compatible with 2-bucket files).
pub const BUCKET_FLAGS: [u32; 4] = [0, 1 << 29, 1 << 28, 3 << 28];
pub const BUCKET_MASK: u32 = if cfg!(feature = "texture-buckets-4") {
    3 << 28
} else {
    BUCKET
};

#[inline]
pub fn bucket_tier(id: u32) -> usize {
    #[cfg(feature = "texture-buckets-4")]
    {
        match (id >> 28) & 3 {
            0 => 0,
            2 => 1,
            1 => 2,
            _ => 3,
        }
    }
    #[cfg(all(feature = "texture-buckets", not(feature = "texture-buckets-4")))]
    {
        usize::from(id & BUCKET != 0)
    }
    #[cfg(not(feature = "texture-buckets"))]
    {
        let _ = id;
        0
    }
}

#[inline]
pub fn slot_bindings(base_slot: usize) -> impl IntoIterator<Item = usize> + Copy {
    #[cfg(feature = "texture-buckets-4")]
    {
        [base_slot, base_slot + 5, base_slot + 10, base_slot + 15]
    }
    #[cfg(all(feature = "texture-buckets", not(feature = "texture-buckets-4")))]
    {
        [base_slot, base_slot + 5]
    }
    #[cfg(not(feature = "texture-buckets"))]
    {
        [base_slot]
    }
}

#[inline]
pub fn encode_binding_layer(binding: usize, layer_index: u32) -> u32 {
    let tier = (binding / 5).min(3);
    layer_index | BUCKET_FLAGS[tier]
}

pub const IMAGE_SLOTS: usize = if cfg!(feature = "texture-buckets-4") {
    19
} else if cfg!(feature = "texture-buckets") {
    9
} else {
    5
};
pub const UV: u32 = 1;
pub const COLOR: u32 = 2;
pub const TANGENT: u32 = 4;
/// Serialized Stage 3/4 [`crate::dag::ClusterDag`] immediately follows the flat meshlet streams.
pub const DAG: u32 = 8;
/// Second UV set for light maps, unorm16x2 after the tangents. V6 only.
pub const LIGHT_UV: u32 = 16;
/// Compressed geometry payload immediately follows [`MeshHeader`] via [`CompressedMeshHeader`].
pub const COMPRESSED: u32 = 32;
/// Conforming positive-tetrahedra volume payload follows optional `DAG` via [`VolumeHeader`].
pub const VOLUME: u32 = 64;
/// [`CompressedMeshHeader::codec`] tag: 4-byte SIMD byte-shuffle + raw DEFLATE.
pub const COMPRESS_SHUFFLE4_DEFLATE: u32 = 1;
/// Default upper bound on a single compressed mesh's decoded byte length checked before allocation.
pub const MAX_DECODED_MESH_BYTES: u32 = 256 << 20;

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
    /// Baked light that refers to nothing, has the wrong length or a value out of range.
    Light,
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

/// POD header placed right after [`MeshHeader`] when `attributes & COMPRESSED != 0`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct CompressedMeshHeader {
    pub codec: u32,
    pub decoded_bytes: u32,
    pub packed_bytes: u32,
    pub flags: u32,
}

/// POD header placed after optional `DAG` when `attributes & VOLUME != 0`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct VolumeHeader {
    pub extra_positions: u32,
    pub tetrahedra: u32,
}

impl VolumeHeader {
    pub fn payload_bytes(self) -> Option<u64> {
        let pos = u64::from(self.extra_positions).checked_mul(12)?;
        let tets = u64::from(self.tetrahedra).checked_mul(16)?;
        pos.checked_add(tets)
    }
}

/// Exact uncompressed byte length of the meshlet streams following [`MeshHeader`]
/// (excluding any optional trailing [`crate::dag::ClusterDag`] when `attributes & DAG != 0`).
pub fn expected_mesh_payload_bytes(h: MeshHeader) -> Option<usize> {
    let n = usize::try_from(h.vertices).ok()?;
    let mut bytes = n.checked_mul(size_of::<crate::geometry::Vertex>())?;
    if h.attributes & UV != 0 {
        bytes = bytes.checked_add(n.checked_mul(size_of::<[f32; 2]>())?)?;
    }
    if h.attributes & COLOR != 0 {
        bytes = bytes.checked_add(n.checked_mul(size_of::<[f32; 4]>())?)?;
    }
    if h.attributes & TANGENT != 0 {
        bytes = bytes.checked_add(n.checked_mul(size_of::<[f32; 4]>())?)?;
    }
    if h.attributes & LIGHT_UV != 0 {
        bytes = bytes.checked_add(n.checked_mul(size_of::<[u16; 2]>())?)?;
    }
    let clusters = usize::try_from(h.clusters)
        .ok()?
        .checked_mul(size_of::<crate::clusters::GpuClusterDesc>())?;
    let local_verts = usize::try_from(h.local_vertices).ok()?.checked_mul(4)?;
    let tris = usize::try_from(h.triangles).ok()?.checked_mul(8)?;
    bytes
        .checked_add(clusters)?
        .checked_add(local_verts)?
        .checked_add(tris)
}

/// POD header for an offline-baked [`crate::dag::ClusterDag`] chunk (VELA V5).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct DagHeader {
    pub origin: [f32; 3],
    pub exp: i32,
    pub max_child_error: f32,
    pub max_lod: u32,
    pub leaf_clusters: u32,
    pub leaf_triangles: u32,
    pub clusters: u32,
    pub groups: u32,
    pub vert_words: u32,
    pub local_tris: u32,
}

impl DagHeader {
    pub fn payload_bytes(self) -> Option<u64> {
        let c = u64::from(self.clusters).checked_mul(size_of::<DagClusterRecord>() as u64)?;
        let g = u64::from(self.groups).checked_mul(size_of::<DagGroupRecord>() as u64)?;
        let v = u64::from(self.vert_words).checked_mul(4)?;
        let t = u64::from(self.local_tris).checked_mul(4)?;
        c.checked_add(g)?.checked_add(v)?.checked_add(t)
    }
}

/// POD wire record for [`crate::dag::DagCluster`] (68 bytes, zero padding).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct DagClusterRecord {
    pub center: [f32; 3],
    pub radius: f32,
    pub half: [f32; 3],
    pub sphere_center: [f32; 3],
    pub sphere_radius: f32,
    pub cone: u32,
    pub storage_group: u32,
    pub generating_group: u32,
    pub lod_level: u16,
    pub tri_count: u16,
    pub vert_count: u16,
    pub quantized: u16,
    pub vert_word_offset: u32,
    pub vert_word_count: u32,
    pub tri_offset: u32,
}

/// POD wire record for [`crate::dag::DagGroup`] (112 bytes, zero padding).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct DagGroupRecord {
    pub sphere_center: [f32; 3],
    pub sphere_radius: f32,
    pub error: f32,
    pub lod_level: u16,
    pub cluster_count: u16,
    pub first_cluster: u32,
    pub vert_word_offset: u32,
    pub vert_word_count: u32,
    pub tri_offset: u32,
    pub tri_count: u32,
    pub parents: [u32; 16],
    pub parent_count: u32,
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
    /// 0 opaque, 1 mask, 2 blend, 3 glass: the modes of `AlphaMode` in their order.
    pub alpha: u32,
    pub cutoff: f32,
    pub double_sided: u16,
    /// Along U and V: 0 repeat, 1 mirror, 2 clamp, the codes of `Wrap`. Older files hold
    /// zeros here, and older readers refuse a file with anything else.
    pub wrap: [u8; 2],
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
        if index < 5 {
            Some(Self::ALL[index])
        } else if index < IMAGE_SLOTS && index % 5 < 4 {
            Some(Self::ALL[index % 5])
        } else {
            None
        }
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
        match (self.slot >> 8) & 0xFF {
            0 => Some(Profile::Bc),
            1 => Some(Profile::Astc),
            2 => Some(Profile::Etc2),
            3 => Some(Profile::Plain),
            _ => None,
        }
    }
    pub fn codec(self) -> Option<ImageCodec> {
        if self.slot >> 24 != 0 {
            return None;
        }
        match (self.slot >> 16) & 0xFF {
            0 => Some(ImageCodec::Default),
            1 => Some(ImageCodec::Bc1),
            2 => Some(ImageCodec::Bc4),
            _ => None,
        }
    }
    /// Block side and byte size: 8 B/px RGBA16F cubes outside BC, 4 B/px RGBA8 of
    /// [`Profile::Plain`], 8 B/block BC1/BC4, else 16 B/block.
    pub fn block(self) -> (u32, usize) {
        if self.binding() == Slot::Environment as usize && self.profile() != Some(Profile::Bc) {
            (1, 8)
        } else if self.profile() == Some(Profile::Plain) {
            (1, 4)
        } else if matches!(self.codec(), Some(ImageCodec::Bc1 | ImageCodec::Bc4)) {
            (4, 8)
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
    /// Optional conforming positive-tetrahedra volume per geometry (1-to-1 with `geometries`).
    #[cfg(feature = "asset-volume")]
    pub volumes: Vec<Option<crate::geometry::volume::VolumeMesh>>,
    pub nodes: Vec<(Node, N)>,
    #[cfg(feature = "asset-scene")]
    pub components: Vec<components::Component>,
    pub images: [Option<I>; IMAGE_SLOTS],
    #[cfg(feature = "asset-light")]
    pub light: light::AssetLight,
    /// Preconvolved SH, present with the environment only.
    pub diffuse: Option<[[f32; 4]; 9]>,
}

impl<N, I> AssetData<N, I> {
    /// Conforming positive-tetrahedra volume for `geometry_index`, when baked with `--volume`.
    #[cfg(feature = "asset-volume")]
    pub fn volume(&self, geometry_index: usize) -> Option<&crate::geometry::volume::VolumeMesh> {
        self.volumes.get(geometry_index).and_then(Option::as_ref)
    }
    /// 1-based node index of the V4 `CAMERA` component marked with [`components::FLAG_ACTIVE`].
    #[cfg(feature = "asset-scene")]
    pub fn active_camera_node(&self) -> Option<u32> {
        self.components
            .iter()
            .find(|c| c.is_active())
            .map(|c| c.node)
    }

    /// 0-based index into [`Self::nodes`] of the V4 `CAMERA` component marked with [`components::FLAG_ACTIVE`].
    #[cfg(feature = "asset-scene")]
    pub fn active_camera_index(&self) -> Option<usize> {
        self.active_camera_node()
            .and_then(|n| n.checked_sub(1))
            .map(|n| n as usize)
    }
}
impl<N: AsRef<str>, I> AssetData<N, I> {
    /// Instantiate baked asset nodes into `scene` with `static_caster = true` so
    /// baked environment geometry participates in CSM and local shadow caching.
    /// Each call shares immutable geometry, including baked culling streams.
    pub fn instantiate(&self, scene: &mut Scene) -> Result<Vec<Object>, SceneError> {
        self.instantiate_with_static(scene, true)
    }

    /// Instantiate baked asset nodes with `static_caster = false` for movable props.
    pub fn instantiate_dynamic(&self, scene: &mut Scene) -> Result<Vec<Object>, SceneError> {
        self.instantiate_with_static(scene, false)
    }

    pub fn instantiate_with_static(
        &self,
        scene: &mut Scene,
        static_caster: bool,
    ) -> Result<Vec<Object>, SceneError> {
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
                let mut mesh = mesh;
                mesh.static_caster = static_caster;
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

    /// Compute exact geometry pool capacities needed to upload every mesh in this
    /// asset without frame-1 power-of-two buffer reallocations.
    #[cfg(feature = "gpu")]
    pub fn pool_reserve_hint(&self) -> crate::gpu::PoolReserve {
        let mut hint = crate::gpu::PoolReserve::default();
        for g in &self.geometries {
            hint.vertices += g.vertices().len() as u64;
            hint.indices += g.indices().len() as u64;
            if let Some(c) = g.clusters() {
                hint.clusters += c.len() as u64;
                hint.cluster_verts += c.local_verts.len() as u64;
                hint.cluster_tris += c.local_tris.len() as u64;
                if let Some(dag) = &c.dag {
                    hint.clusters += dag.clusters.len() as u64;
                    hint.cluster_verts += dag.vert_words.len() as u64;
                    hint.cluster_tris += dag.local_tris.len() as u64;
                }
            }
        }
        hint
    }
}
