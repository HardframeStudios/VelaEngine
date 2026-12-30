//! Offline compiler. Only `vela`'s `asset` feature is needed to read the result.
use anyhow::{Context, Result, bail, ensure};
use std::path::{Path, PathBuf};
use vela::{asset::*, geometry::Geometry};

#[cfg(feature = "animation")]
pub mod animation;
#[cfg(feature = "basis")]
pub mod basis;
#[cfg(feature = "hdr")]
pub mod environment;
#[cfg(feature = "gltf")]
pub mod gltf;
#[cfg(feature = "scene")]
pub mod gltf_scene;
#[cfg(feature = "ktx2")]
pub mod ktx2;
#[cfg(feature = "baked-light")]
pub mod light;
#[cfg(feature = "ktx2")]
pub mod light_map;
#[cfg(feature = "png")]
pub mod map_filter;
#[cfg(feature = "png")]
pub mod maps;
pub mod mesh;
#[cfg(feature = "meshopt")]
pub mod meshopt;
#[cfg(any(feature = "profile-astc", feature = "profile-etc2"))]
pub mod mobile;
#[cfg(feature = "vanim")]
pub mod vanim;
#[cfg(feature = "volume")]
pub mod volume;
pub mod warning;
#[cfg(feature = "gltf")]
pub mod weld;

pub use warning::{Warning, WarningKind};

/// Layers of one texture array that every WebGPU device takes.
pub const PORTABLE_LAYERS: u32 = 256;
/// The most that `vela::gpu::device_limits` asks a device for.
pub const MAX_LAYERS: u32 = 2048;

/// Compression effort level for BC/mobile encoders.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BakeEffort {
    #[default]
    Fast,
    Default,
    Slow,
}

impl BakeEffort {
    #[cfg(any(feature = "png", feature = "hdr"))]
    pub fn to_compressor(self) -> texture_compressor::Effort {
        match self {
            Self::Fast => texture_compressor::Effort::Fast,
            Self::Default => texture_compressor::Effort::Balanced,
            Self::Slow => texture_compressor::Effort::Quality,
        }
    }
}

/// How `KHR_lights_punctual` intensities are interpreted during glTF import.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LightUnits {
    /// Legacy 1:1 radiometric passthrough (default for backwards compatibility).
    #[default]
    Compat,
    /// Convert glTF photometric candela/lux (`lm/W = 683`) into radiometric watts.
    Photometric,
}

/// Complete offline baking configuration.
#[derive(Clone, Debug)]
pub struct BakeOptions {
    pub profile: Profile,
    pub env_size: u32,
    pub env_samples: u32,
    pub effort: BakeEffort,
    /// Global maximum texture dimension (`0` = unlimited).
    pub max_texture_size: u32,
    /// Optional per-slot maximum dimensions `[Base, Normal, Orm, Emissive]` (`0` = use global).
    pub max_slot_size: [u32; 4],
    pub light_units: LightUnits,
    /// Drop vertex `TANGENT` streams during glTF import (Vela derives cotangent frames on GPU).
    pub strip_tangents: bool,
    /// Fold constant/flat material textures into `Surface` scalar factors to save VRAM.
    pub fold_constant_maps: bool,
    /// Preserve the metallic-roughness alpha channel as parallax height in packed ORMH textures (`Slot::Orm`).
    pub preserve_orm_height: bool,
    /// Strength of vMF Toksvig normal-length variance folding into ORM roughness mips (`0.0` disables).
    pub toksvig_strength: f32,
    /// Optional JSON sidecar file supplying `AREA`, `WORLD`, and `VIEW_COLOR` scene components.
    pub scene_sidecar: Option<PathBuf>,
    /// Standalone image slot override (`None` defaults to `Slot::Base`, or `Slot::Orm` when `linear = true`).
    pub slot: Option<Slot>,
    /// Treat standalone PNG input as linear data (`Slot::Orm` unless `--slot` overrides).
    pub linear: bool,
    /// Build and serialize Stage 3/4 [`vela::dag::ClusterDag`] into `.vela` V5.
    pub build_dag: bool,
    /// Use full-quality FEM + Hausdorff DAG builder (default `false` uses fast QEM-only).
    pub dag_quality: bool,
    /// Encode opaque Base/Emissive arrays as 4 bpp BC1 instead of 8 bpp BC7.
    pub compress_bc1: bool,
    /// Compress mesh geometry payloads with 4-byte SIMD byte-shuffle + raw DEFLATE (requires `asset-compress` to read).
    pub compress_geometry: bool,
    /// Maximum resolution buckets per material slot (`1..=4`, default `4` with `texture-buckets-4`, else `2`).
    pub max_buckets: u8,
    /// Far distance of glTF cameras without `zfar`. The camera and the file need a
    /// finite one; reverse-Z depth loses nothing by a large value.
    pub open_far: f32,
    /// Fail when the source holds data the bake cannot keep, instead of listing it
    /// in [`Bake::warnings`].
    pub strict: bool,
    /// Turn Y of a standalone normal map around. Vela wants it along +V, glTF along -V;
    /// maps inside a glTF are always turned.
    pub flip_normal_y: bool,
    /// Baked light that comes beside the glTF.
    #[cfg(feature = "baked-light")]
    pub light: Option<std::sync::Arc<light::LightInput>>,
    /// The `TEXCOORD` set that places surfaces in their light map. Only geometries lit by
    /// map keep it.
    #[cfg(feature = "baked-light")]
    pub light_uv: Option<u32>,
    /// [`vela::dag::DagBuildConfig::light_metres_per_unit`] of the hierarchies, `None` for its
    /// default.
    #[cfg(feature = "baked-light")]
    pub light_metres_per_unit: Option<f32>,
    /// Largest total size in bytes of the compressed buffer views of a glTF, or of a KTX2
    /// texture, decoded. Checked before any memory is allocated for them.
    pub max_decompressed_size: usize,
}

impl Default for BakeOptions {
    fn default() -> Self {
        Self {
            profile: Profile::Bc,
            env_size: 128,
            env_samples: 128,
            effort: BakeEffort::Fast,
            max_texture_size: 0,
            max_slot_size: [0; 4],
            light_units: LightUnits::Compat,
            strip_tangents: false,
            fold_constant_maps: false,
            preserve_orm_height: false,
            toksvig_strength: 1.0,
            scene_sidecar: None,
            slot: None,
            linear: false,
            build_dag: false,
            dag_quality: false,
            compress_bc1: false,
            compress_geometry: false,
            max_buckets: if cfg!(feature = "texture-buckets-4") {
                4
            } else {
                2
            },
            // The value three.js uses for such cameras.
            open_far: 2e6,
            strict: false,
            flip_normal_y: false,
            #[cfg(feature = "baked-light")]
            light: None,
            #[cfg(feature = "baked-light")]
            light_uv: None,
            #[cfg(feature = "baked-light")]
            light_metres_per_unit: None,
            // Around the largest amount of vertex data one file can hold.
            max_decompressed_size: 2 << 30,
        }
    }
}

impl BakeOptions {
    pub fn effective_max_size(&self, slot: Slot) -> u32 {
        let idx = slot as usize;
        let per = if idx < 4 { self.max_slot_size[idx] } else { 0 };
        match (self.max_texture_size, per) {
            (0, p) => p,
            (g, 0) => g,
            (g, p) => g.min(p),
        }
    }
}

pub struct TextureData {
    pub header: ImageHeader,
    pub diffuse: Option<[[f32; 4]; 9]>,
    pub bytes: Vec<u8>,
    pub upscale_waste_bytes: usize,
    /// Material/layer labels that prevented BC1 compression when `--compress-bc1` was requested.
    pub bc1_blocked_by: Vec<String>,
}

pub fn chain_size(h: ImageHeader) -> Result<usize> {
    (0..h.mip_count())
        .try_fold(0usize, |n, mip| n.checked_add(h.level_bytes(mip)?))
        .context("texture too large")
}

#[derive(Default)]
pub struct Bake {
    pub profile: Profile,
    /// When `true`, [`Bake::write`] serializes Stage 3/4 [`vela::dag::ClusterDag`]s in V5.
    pub build_dag: bool,
    /// Use full FEM + Hausdorff DAG quality when `build_dag` is `true`.
    pub dag_quality: bool,
    /// When `true`, [`Bake::write`] compresses mesh payloads using 4-byte SIMD shuffle + DEFLATE.
    pub compress_geometry: bool,
    pub materials: Vec<Surface>,
    pub material_names: Vec<String>,
    pub geometries: Vec<Geometry>,
    pub nodes: Vec<(Node, String)>,
    #[cfg(feature = "scene")]
    pub components: Vec<components::Component>,
    /// Further glTF names of component nodes, as `(node, name)`: a camera or light
    /// can be addressed by the name of its node and by its own.
    #[cfg(feature = "scene")]
    pub component_names: Vec<(u32, String)>,
    pub textures: [Option<TextureData>; IMAGE_SLOTS],
    /// Streams in the vertex order of [`Self::geometries`].
    #[cfg(feature = "baked-light")]
    pub light: vela::asset::light::AssetLight,
    /// [`BakeOptions::light_metres_per_unit`].
    #[cfg(feature = "baked-light")]
    pub light_metres_per_unit: Option<f32>,
    /// Data of the source that is missing here or is not drawn. Not written to the file.
    pub warnings: Vec<Warning>,
}

impl Bake {
    /// One warning for each texture array with more than [`PORTABLE_LAYERS`] layers, which some
    /// devices refuse. An import of glTF adds them to [`Self::warnings`]. Call it for arrays of
    /// your own: [`Self::encode`] refuses only more than [`MAX_LAYERS`].
    pub fn layer_warnings(&self) -> impl Iterator<Item = Warning> {
        let headers = self.textures.iter().flatten().map(|t| t.header);
        headers
            .filter(|header| header.layers > PORTABLE_LAYERS)
            .map(|header| {
                Warning::new(
                    WarningKind::Material,
                    format!("texture array {}", header.binding()),
                    format!(
                        "{} maps, but a device may take only {PORTABLE_LAYERS} in one array and \
                         then shows none of them",
                        header.layers
                    ),
                )
            })
    }

    pub fn open(path: &Path, size: u32, samples: u32) -> Result<Self> {
        Self::open_profile(path, size, samples, Profile::Bc)
    }

    pub fn open_profile(path: &Path, size: u32, samples: u32, profile: Profile) -> Result<Self> {
        let opts = BakeOptions {
            profile,
            env_size: size,
            env_samples: samples,
            ..BakeOptions::default()
        };
        Self::open_with_options(path, &opts)
    }

    pub fn open_with_options(path: &Path, opts: &BakeOptions) -> Result<Self> {
        let profile = opts.profile;
        ensure!(
            match profile {
                Profile::Bc => cfg!(any(
                    feature = "profile-bc",
                    feature = "png",
                    feature = "hdr"
                )),
                Profile::Astc => cfg!(feature = "profile-astc"),
                Profile::Etc2 => cfg!(feature = "profile-etc2"),
                Profile::Plain => cfg!(feature = "png"),
            },
            "baking profile not enabled: {profile:?}"
        );
        let extension = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        let finish = |mut bake: Self| -> Result<Self> {
            bake.build_dag = opts.build_dag;
            bake.dag_quality = opts.dag_quality;
            bake.compress_geometry = opts.compress_geometry;
            #[cfg(feature = "baked-light")]
            {
                bake.light_metres_per_unit = opts.light_metres_per_unit;
            }
            Ok(bake)
        };
        match extension.as_str() {
            #[cfg(feature = "obj")]
            "obj" => {
                let bake = Self::obj(&std::fs::read(path)?)?;
                if opts.strict {
                    warning::deny(&bake.warnings)?;
                }
                finish(Self { profile, ..bake })
            }
            #[cfg(feature = "gltf")]
            "gltf" | "glb" => finish(gltf::import_with_options(
                &std::fs::read(path)?,
                path.parent(),
                opts,
            )?),
            #[cfg(feature = "png")]
            "png" | "jpg" | "jpeg" | "ktx2" => {
                let mut result = Self {
                    profile,
                    ..Self::default()
                };
                let slot = opts
                    .slot
                    .unwrap_or(if opts.linear { Slot::Orm } else { Slot::Base });
                result.set_slot_map(slot, path, opts)?;
                finish(result)
            }
            #[cfg(feature = "hdr")]
            "hdr" => {
                let mut result = Self {
                    profile,
                    ..Self::default()
                };
                result.environment_with_effort(
                    path,
                    opts.env_size,
                    opts.env_samples,
                    opts.effort,
                )?;
                finish(result)
            }
            _ => {
                let _ = finish;
                bail!("unsupported or disabled source format: {extension}")
            }
        }
    }

    #[cfg(feature = "obj")]
    pub fn obj(bytes: &[u8]) -> Result<Self> {
        let groups = vela::obj::decode_groups(bytes)?;
        let mut bake = Self {
            materials: vec![Surface::default()],
            geometries: Vec::with_capacity(groups.len()),
            nodes: Vec::with_capacity(groups.len()),
            ..Self::default()
        };
        for group in groups {
            bake.geometries.push(group.geometry);
            bake.nodes.push((
                Node {
                    geometry: bake.geometries.len().try_into()?,
                    material: 1,
                    ..Node::default()
                },
                group.name,
            ));
        }
        if bytes
            .split(|&b| b == b'\n')
            .any(|line| line.trim_ascii_start().starts_with(b"usemtl"))
        {
            bake.warnings.push(Warning::new(
                WarningKind::Material,
                "OBJ",
                "materials are not imported, every group uses the default one",
            ));
        }
        Ok(bake)
    }

    #[cfg(feature = "png")]
    pub fn base_map(&mut self, path: &Path) -> Result<()> {
        let opts = BakeOptions {
            profile: self.profile,
            ..BakeOptions::default()
        };
        self.set_slot_map(Slot::Base, path, &opts)
    }

    #[cfg(feature = "png")]
    pub fn set_slot_map(&mut self, slot: Slot, path: &Path, opts: &BakeOptions) -> Result<()> {
        ensure!(
            slot != Slot::Environment,
            "use environment() for HDR cubemaps"
        );
        #[cfg(feature = "ktx2")]
        if (path.extension()).is_some_and(|e| e.eq_ignore_ascii_case("ktx2")) {
            let texture = ktx2::open_slot(slot, &std::fs::read(path)?, opts)?;
            return self.set_slot_texture(slot, texture);
        }
        let mut image = image::open(path)?.into_rgba8();
        if slot == Slot::Normal && opts.flip_normal_y {
            map_filter::flip_green(&mut image);
        }
        // The map goes to every material, so their alpha modes decide together.
        let alpha = self
            .materials
            .iter()
            .map(maps::surface_alpha)
            .fold(vela_texture::AlphaMode::Opaque, maps::shared_alpha);
        let layer = maps::cap_layer(
            &image,
            opts.effective_max_size(slot),
            maps::map_kind(slot, alpha, false),
        )
        .unwrap_or_else(|| image.into());
        let texture = maps::compress_sources(
            slot,
            &[layer.source(alpha)],
            &maps::CompressOptions {
                profile: self.profile,
                effort: opts.effort.to_compressor(),
                masks: &[],
                toksvig_in: None,
                toksvig_strength: 0.0,
                compress_bc1: opts.compress_bc1,
            },
            None,
        )?;
        self.set_slot_texture(slot, texture)
    }

    /// Give every material the first layer of `texture`.
    #[cfg(feature = "png")]
    pub fn set_slot_texture(&mut self, slot: Slot, texture: TextureData) -> Result<()> {
        ensure!(
            texture.header.binding() == slot as usize
                && texture.header.profile() == Some(self.profile),
            "texture of another slot or profile"
        );
        let idx = slot as usize;
        self.textures[idx] = Some(texture);
        for tier in 1..4 {
            if let Some(extra) = self.textures.get_mut(idx + tier * 5) {
                *extra = None;
            }
        }
        if self.materials.is_empty() {
            self.materials = vec![Surface::default()];
        }
        for s in &mut self.materials {
            s.maps[idx] = 1;
        }
        Ok(())
    }

    #[cfg(feature = "hdr")]
    pub fn environment(&mut self, path: &Path, size: u32, samples: u32) -> Result<()> {
        self.environment_with_effort(path, size, samples, BakeEffort::Fast)
    }

    #[cfg(feature = "hdr")]
    pub fn environment_with_effort(
        &mut self,
        path: &Path,
        size: u32,
        samples: u32,
        effort: BakeEffort,
    ) -> Result<()> {
        let rgb = image::open(path)?.into_rgb32f();
        let pixels = rgb.as_raw().as_chunks::<3>().0;
        self.textures[Slot::Environment as usize] = Some(environment::compress_with_effort(
            self.profile,
            pixels,
            [rgb.width(), rgb.height()],
            size,
            samples,
            effort.to_compressor(),
        )?);
        Ok(())
    }

    /// Add a warning for every mesh that is named like a level of detail but
    /// cannot be one, see [`lod::plan`].
    pub fn report_levels(&mut self) {
        let plan = lod::plan(&self.nodes, &self.materials);
        let recolored = plan.folds.iter().filter(|f| !f.same_material);
        let found = (plan.hidden.iter())
            .map(|f| {
                (
                    f.node,
                    "no part of the base has its material and place, the finer mesh is drawn instead",
                )
            })
            .chain(plan.stray.iter().map(|&node| {
                (
                    node,
                    "another node has this level already, both are drawn",
                )
            }))
            .chain(recolored.map(|f| (f.node, "is drawn with the material of its base")));
        for (node, detail) in found {
            let (n, name) = &self.nodes[node];
            let (parent, material) = (n.parent as usize, n.material as usize);
            // Parts of a mesh with several materials have no name of their own.
            let name = match self.nodes.get(parent.wrapping_sub(1)) {
                Some((_, above)) if name.is_empty() => above,
                _ => name,
            };
            let place = match self.material_names.get(material.wrapping_sub(1)) {
                Some(material) => format!("node {name:?}, material {material:?}"),
                None => format!("node {name:?}"),
            };
            self.warnings
                .push(Warning::new(WarningKind::Lod, place, detail));
        }
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut out =
            Vec::with_capacity(size_of::<Header>() + size_of_val(self.materials.as_slice()));
        self.write(&mut out)?;
        Ok(out)
    }

    /// How [`Self::write`] builds hierarchies.
    pub fn dag_config(&self) -> vela::dag::DagBuildConfig {
        let config = if self.dag_quality {
            vela::dag::DagBuildConfig::default()
        } else {
            vela::dag::DagBuildConfig::fast(128)
        };
        #[cfg(feature = "baked-light")]
        let config = vela::dag::DagBuildConfig {
            light_metres_per_unit: (self.light_metres_per_unit)
                .unwrap_or(config.light_metres_per_unit),
            ..config
        };
        config
    }

    /// Reuse the destination allocation and return a validated view for inspection.
    pub fn write<'a>(&self, out: &'a mut Vec<u8>) -> Result<Asset<'a>> {
        self.write_with_stats(out).map(|(asset, _)| asset)
    }

    /// Like [`Self::write`], also returning packed and decoded geometry payload byte counts.
    pub fn write_with_stats<'a>(
        &self,
        out: &'a mut Vec<u8>,
    ) -> Result<(Asset<'a>, BakeGeometryStats)> {
        ensure!(
            cfg!(target_endian = "little"),
            "VELA v1 requires little-endian storage"
        );
        for header in self.textures.iter().flatten().map(|t| t.header) {
            ensure!(
                header.layers <= MAX_LAYERS,
                "texture array {} has {} layers, the engine loads at most {MAX_LAYERS}",
                header.binding(),
                header.layers
            );
        }
        let has_dag = self.build_dag || self.geometries.iter().any(|g| g.dag().is_some());
        let mut version = if self.textures.iter().flatten().any(|t| t.header.slot >= 256) {
            PROFILE_VERSION
        } else if self.textures[5..].iter().any(Option::is_some) {
            BUCKET_VERSION
        } else {
            VERSION
        };
        #[cfg(feature = "scene")]
        if !self.components.is_empty() {
            version = components::SCENE_VERSION;
        }
        if has_dag {
            version = DAG_VERSION;
        }
        #[cfg(feature = "baked-light")]
        let lit = !self.light.is_empty() || self.geometries.iter().any(|g| g.light_uvs().is_some());
        #[cfg(not(feature = "baked-light"))]
        let lit = false;
        if lit {
            version = LIGHT_VERSION;
        }
        let header = Header {
            magic: MAGIC,
            version,
            materials: self.materials.len().try_into()?,
            geometries: self.geometries.len().try_into()?,
            nodes: self.nodes.len().try_into()?,
            textures: self.textures.iter().flatten().count().try_into()?,
        };
        out.clear();
        out.reserve(size_of::<Header>() + size_of_val(self.materials.as_slice()));
        out.extend_from_slice(bytemuck::bytes_of(&header));
        out.extend_from_slice(bytemuck::cast_slice(&self.materials));
        let mut written = Vec::with_capacity(self.geometries.len());
        let config = self.dag_config();
        for (_i, g) in (1u32..).zip(&self.geometries) {
            #[cfg(feature = "baked-light")]
            let light = light::planes_of(self, _i);
            #[cfg(not(feature = "baked-light"))]
            let light = Vec::new();
            let input = mesh::DagInput {
                config,
                light: &light,
            };
            written.push(mesh::write_with_options(
                out,
                g,
                self.build_dag.then_some(input),
                self.compress_geometry,
            )?);
        }
        for (node, name) in &self.nodes {
            let n = Node {
                name_len: name.len().try_into()?,
                ..*node
            };
            out.reserve(size_of::<Node>() + name.len());
            out.extend_from_slice(bytemuck::bytes_of(&n));
            out.extend_from_slice(name.as_bytes());
        }
        #[cfg(feature = "scene")]
        if !self.components.is_empty() || has_dag || lit {
            out.extend_from_slice(&u32::try_from(self.components.len())?.to_le_bytes());
            out.extend_from_slice(bytemuck::cast_slice(&self.components));
        }
        #[cfg(not(feature = "scene"))]
        if has_dag || lit {
            out.extend_from_slice(&0u32.to_le_bytes());
        }
        #[cfg(feature = "baked-light")]
        if lit {
            light::write(self, &written, out).context("baked light")?;
        }
        for texture in self.textures.iter().flatten() {
            out.reserve(
                size_of::<ImageHeader>()
                    + texture.bytes.len()
                    + texture.diffuse.as_ref().map_or(0, size_of_val),
            );
            out.extend_from_slice(bytemuck::bytes_of(&texture.header));
            if let Some(sh) = &texture.diffuse {
                out.extend_from_slice(bytemuck::bytes_of(sh));
            }
            out.extend_from_slice(&texture.bytes);
        }
        let stats = BakeGeometryStats {
            packed_bytes: written.iter().map(|w| w.packed_bytes).sum(),
            decoded_bytes: written.iter().map(|w| w.decoded_bytes).sum(),
        };
        let asset = Asset::read(out).context("checking compiled asset")?;
        Ok((asset, stats))
    }
}

/// Packed vs decoded geometry payload totals produced by [`Bake::write_with_stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BakeGeometryStats {
    pub packed_bytes: usize,
    pub decoded_bytes: usize,
}
