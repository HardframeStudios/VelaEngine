//! Textures as KTX2 files in the formats devices read, one file per profile. The source
//! is a KTX2 file, Basis or RGBA8, or an HDR image for light.
use crate::{BakeEffort, TextureData, light_map::LightOptions, map_filter::flip_green, maps};
use anyhow::{Context, Result, bail, ensure};
use image::RgbaImage;
use texture_compressor::{Format, Settings};
use vela::{
    asset::{ImageCodec, ImageHeader, Profile, Slot, light::LightEncoding},
    workers::{cpu_count, parallel_map},
};
use vela_texture::{
    AlphaMode, Extent3d, Ktx2, TextureFormat, TextureLayout, container, write_ktx2,
};
pub use vela_texture::{LevelCompression, TextureProfile, TextureRole};

#[derive(Clone, Copy, Debug)]
pub struct Ktx2Options {
    pub profile: TextureProfile,
    /// `None`: light for HDR sources, colour for sRGB, data for the rest. Normal maps look
    /// like data, so they have to be named.
    pub role: Option<TextureRole>,
    pub effort: BakeEffort,
    /// BC1 instead of BC7 for textures without alpha: half the memory.
    pub bc1: bool,
    /// Turn Y of a normal map around. Vela wants it along +V, glTF along -V.
    pub flip_y: bool,
    /// See [`LightOptions::range`].
    pub light_range: Option<f32>,
    /// Largest size in bytes of all levels and layers as RGBA8, or RGB16F for light.
    /// Checked before memory is allocated for them.
    pub max_decompressed_size: usize,
}

impl Default for Ktx2Options {
    fn default() -> Self {
        Self {
            profile: TextureProfile::Bc,
            role: None,
            effort: BakeEffort::Fast,
            bc1: false,
            flip_y: false,
            light_range: None,
            max_decompressed_size: crate::BakeOptions::default().max_decompressed_size,
        }
    }
}

impl Ktx2Options {
    /// The settings `opts` has for all textures; role and light range stay.
    pub fn with(self, opts: &crate::BakeOptions) -> Self {
        Self {
            profile: file_profile(opts.profile),
            effort: opts.effort,
            bc1: opts.compress_bc1,
            flip_y: opts.flip_normal_y,
            max_decompressed_size: opts.max_decompressed_size,
            ..self
        }
    }
}

/// A texture in the format of a device.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeTexture {
    pub layout: TextureLayout,
    /// All levels, the largest first, each with all layers.
    pub bytes: Vec<u8>,
    /// `Some(range)` when `light = range * texel²`.
    pub light_range: Option<f32>,
}

impl NativeTexture {
    /// For the [`vela::asset::light::LightMap`] that names the file.
    pub fn encoding(&self) -> LightEncoding {
        self.light_range
            .map_or(LightEncoding::Linear, |range| LightEncoding::SquareRoot {
                range,
            })
    }

    pub fn levels(&self) -> Result<Vec<&[u8]>> {
        let mut rest = self.bytes.as_slice();
        (0..self.layout.mip_count)
            .map(|mip| {
                let (level, tail) = rest
                    .split_at_checked(self.layout.level(mip)?.bytes)
                    .context("texture is too short")?;
                rest = tail;
                Ok(level)
            })
            .collect()
    }

    pub fn write(&self, compression: LevelCompression) -> Result<Vec<u8>> {
        Ok(write_ktx2(
            self.layout,
            &self.levels()?,
            self.light_range,
            compression,
        )?)
    }

    /// Without the `first` largest levels.
    pub fn skip_levels(mut self, first: u32) -> Result<Self> {
        ensure!(first < self.layout.mip_count, "no levels left");
        let skipped: usize = self.levels()?[..first as usize]
            .iter()
            .map(|level| level.len())
            .sum();
        self.bytes.drain(..skipped);
        self.layout.size.width = (self.layout.size.width >> first).max(1);
        self.layout.size.height = (self.layout.size.height >> first).max(1);
        self.layout.mip_count -= first;
        self.layout.level(0)?;
        Ok(self)
    }

    /// The same texture for a material slot of a `.vela`, which needs every mip. `None`
    /// when some are missing.
    pub fn into_slot(self, slot: Slot, profile: Profile) -> Result<Option<TextureData>> {
        let bc1 = matches!(
            self.layout.format,
            TextureFormat::Bc1RgbaUnorm | TextureFormat::Bc1RgbaUnormSrgb
        );
        let codec = if bc1 {
            ImageCodec::Bc1
        } else {
            ImageCodec::Default
        };
        let header = ImageHeader {
            slot: slot as u32 | ((profile as u32) << 8) | ((codec as u32) << 16),
            width: self.layout.size.width,
            height: self.layout.size.height,
            layers: self.layout.size.depth_or_array_layers,
        };
        if header.mip_count() != self.layout.mip_count {
            return Ok(None);
        }
        ensure!(
            crate::chain_size(header)? == self.bytes.len(),
            "texture does not fit its slot"
        );
        Ok(Some(TextureData {
            header,
            diffuse: None,
            bytes: self.bytes,
            upscale_waste_bytes: 0,
            bc1_blocked_by: Vec::new(),
        }))
    }
}

/// Fail when all levels and layers with `texel` bytes per texel need more than `limit`.
pub fn check_size(size: Extent3d, mip_count: u32, texel: u64, limit: usize) -> Result<()> {
    let longest = size.width.max(size.height);
    ensure!(
        size.width > 0 && size.height > 0 && size.depth_or_array_layers > 0,
        "texture without texels"
    );
    ensure!(
        (1..=longest.ilog2() + 1).contains(&mip_count),
        "{mip_count} levels for a texture of {}x{}",
        size.width,
        size.height
    );
    let bytes = (0..mip_count).try_fold(0u64, |sum, mip| {
        let side = |n: u32| u64::from((n >> mip).max(1));
        side(size.width)
            .checked_mul(side(size.height))?
            .checked_mul(u64::from(size.depth_or_array_layers))?
            .checked_mul(texel)?
            .checked_add(sum)
    });
    ensure!(
        bytes.is_some_and(|bytes| bytes <= limit as u64),
        "texture of {}x{}x{} is larger than the limit of {limit} bytes",
        size.width,
        size.height,
        size.depth_or_array_layers
    );
    Ok(())
}

/// Every level and layer of a KTX2 file as RGBA8.
#[derive(Clone, Debug, PartialEq)]
pub struct RgbaLevels {
    pub size: Extent3d,
    pub srgb: bool,
    pub levels: Vec<Vec<u8>>,
}

impl RgbaLevels {
    pub fn mip_size(&self, mip: usize) -> [u32; 2] {
        [self.size.width, self.size.height].map(|n| (n >> mip).max(1))
    }

    /// The largest level of each layer.
    pub fn images(&self) -> Result<Vec<RgbaImage>> {
        let [w, h] = self.mip_size(0);
        let level = self.levels.first().context("texture without levels")?;
        level
            .chunks_exact(w as usize * h as usize * 4)
            .map(|rgba| RgbaImage::from_raw(w, h, rgba.to_vec()).context("invalid layer"))
            .collect()
    }

    pub fn normals(&mut self, red_alpha: bool, flip_y: bool) {
        for level in &mut self.levels {
            if red_alpha {
                for p in level.as_chunks_mut::<4>().0 {
                    let unit = |c: u8| f32::from(c) / 127.5 - 1.;
                    let (x, y) = (unit(p[0]), unit(p[3]));
                    let z = (1. - x * x - y * y).max(0.).sqrt();
                    *p = [p[0], p[3], ((z + 1.) * 127.5).round() as u8, 255];
                }
            }
            if flip_y {
                flip_green(level);
            }
        }
    }

    /// Encode the levels as they are.
    pub fn encode(&self, role: TextureRole, opts: &Ktx2Options) -> Result<NativeTexture> {
        let opaque = |rgba: &Vec<u8>| rgba.as_chunks::<4>().0.iter().all(|p| p[3] == 255);
        let bc1 = opts.bc1
            && opts.profile == TextureProfile::Bc
            && role != TextureRole::Normal
            && self.levels.iter().all(opaque);
        let layout = TextureLayout {
            size: self.size,
            format: format(opts.profile, role, bc1),
            mip_count: self.levels.len().try_into()?,
        };
        let bc = Settings::new(
            if role == TextureRole::Normal {
                Format::Bc5
            } else {
                Format::Bc7
            },
            opts.effort.to_compressor(),
        );
        let layers = self.size.depth_or_array_layers as usize;
        let profile = slot_profile(opts.profile);
        let levels = parallel_map(self.levels.len(), cpu_count(), |mip| -> Result<Vec<u8>> {
            let [w, h] = self.mip_size(mip);
            let mut out = vec![0; layout.level(mip as u32)?.bytes];
            let stride = out.len() / layers;
            let images = self.levels[mip].chunks_exact(w as usize * h as usize * 4);
            for (rgba, out) in images.zip(out.chunks_exact_mut(stride)) {
                maps::encode_level(profile, bc1, &bc, rgba, [w, h], out)?;
            }
            Ok(out)
        });
        let mut bytes = Vec::with_capacity(
            (0..layout.mip_count)
                .map(|mip| layout.level(mip).map_or(0, |l| l.bytes))
                .sum(),
        );
        for level in levels {
            bytes.extend_from_slice(&level?);
        }
        Ok(NativeTexture {
            layout,
            bytes,
            light_range: None,
        })
    }
}

/// The profile of a `.vela` that belongs to the one of a file.
pub const fn slot_profile(profile: TextureProfile) -> Profile {
    match profile {
        TextureProfile::Bc => Profile::Bc,
        TextureProfile::Astc => Profile::Astc,
        TextureProfile::Etc2 => Profile::Etc2,
        TextureProfile::Plain => Profile::Plain,
    }
}

pub const fn file_profile(profile: Profile) -> TextureProfile {
    match profile {
        Profile::Bc => TextureProfile::Bc,
        Profile::Astc => TextureProfile::Astc,
        Profile::Etc2 => TextureProfile::Etc2,
        Profile::Plain => TextureProfile::Plain,
    }
}

pub const fn format(profile: TextureProfile, role: TextureRole, bc1: bool) -> TextureFormat {
    match (bc1, role) {
        (true, TextureRole::Color) => TextureFormat::Bc1RgbaUnormSrgb,
        (true, TextureRole::Data) => TextureFormat::Bc1RgbaUnorm,
        _ => profile.format(role),
    }
}

/// Read an RGBA8 file, with or without Zstd.
pub fn read_rgba(bytes: &[u8], limit: usize) -> Result<RgbaLevels> {
    let header = container::open(bytes)?.header();
    let file = Ktx2::parse(bytes)
        .with_context(|| format!("a KTX2 source is Basis or RGBA8, not {:?}", header.format))?;
    let srgb = match file.layout.format {
        TextureFormat::Rgba8UnormSrgb => true,
        TextureFormat::Rgba8Unorm => false,
        other => bail!("a KTX2 source is Basis or RGBA8, not {other:?}"),
    };
    check_size(file.layout.size, file.layout.mip_count, 4, limit)?;
    let mut levels = Vec::with_capacity(file.layout.mip_count as usize);
    file.visit(limit, |_, level| levels.push(level.to_vec()))?;
    Ok(RgbaLevels {
        size: file.layout.size,
        srgb,
        levels,
    })
}

/// Whether the file has no format of its own, as Basis has, or ASTC HDR 4×4.
pub fn is_basis(bytes: &[u8]) -> Result<bool> {
    let format = container::open(bytes)?.header().format;
    Ok(format.is_none() || format == Some(container::ktx2::Format::ASTC_4x4_SFLOAT_BLOCK))
}

/// The role `opts` asks for, or the one the file suggests.
pub fn role(opts: &Ktx2Options, srgb: bool, hdr: bool) -> Result<TextureRole> {
    let role = opts.role.unwrap_or(match (hdr, srgb) {
        (true, _) => TextureRole::Light,
        (_, true) => TextureRole::Color,
        _ => TextureRole::Data,
    });
    ensure!(
        hdr == (role == TextureRole::Light),
        "{role:?} from a texture {} light",
        if hdr { "of" } else { "without HDR" }
    );
    ensure!(
        hdr || srgb == (role == TextureRole::Color),
        "{role:?} from a texture marked as {}",
        if srgb { "sRGB" } else { "linear" }
    );
    Ok(role)
}

/// Turn a KTX2 file into the formats of one profile. Its mips are kept.
pub fn convert(bytes: &[u8], opts: &Ktx2Options) -> Result<NativeTexture> {
    if is_basis(bytes)? {
        #[cfg(feature = "basis")]
        return convert_basis(bytes, opts);
        #[cfg(not(feature = "basis"))]
        bail!("Basis textures need vela-bake with `--features basis`");
    }
    let mut source = read_rgba(bytes, opts.max_decompressed_size)?;
    let role = role(opts, source.srgb, false)?;
    if role == TextureRole::Normal {
        source.normals(false, opts.flip_y);
    }
    let blocks = opts.profile != TextureProfile::Plain;
    if blocks
        && ![source.size.width, source.size.height]
            .iter()
            .all(|n| n.is_multiple_of(4))
    {
        return enlarge(&source, role, opts);
    }
    source.encode(role, opts)
}

/// Blocks need sides that are multiples of four. Stretch to the next ones and build the
/// mips again.
pub fn enlarge(
    source: &RgbaLevels,
    role: TextureRole,
    opts: &Ktx2Options,
) -> Result<NativeTexture> {
    let slot = match role {
        TextureRole::Color => Slot::Base,
        TextureRole::Data => Slot::Orm,
        TextureRole::Normal => Slot::Normal,
        TextureRole::Light => bail!("light has no material slot"),
    };
    let images = source.images()?;
    let layers: Vec<_> = images
        .iter()
        .map(|image| maps::LayerSource {
            image,
            alpha: AlphaMode::Blend,
            normal_length: &[],
        })
        .collect();
    let data = maps::compress_sources(
        slot,
        &layers,
        &maps::CompressOptions {
            profile: slot_profile(opts.profile),
            effort: opts.effort.to_compressor(),
            masks: &[],
            toksvig_in: None,
            toksvig_strength: 0.,
            compress_bc1: opts.bc1,
        },
        None,
    )?;
    let bc1 = data.header.codec() == Some(ImageCodec::Bc1);
    Ok(NativeTexture {
        layout: TextureLayout {
            size: Extent3d {
                width: data.header.width,
                height: data.header.height,
                depth_or_array_layers: data.header.layers,
            },
            format: format(opts.profile, role, bc1),
            mip_count: data.header.mip_count(),
        },
        bytes: data.bytes,
        light_range: None,
    })
}

#[cfg(feature = "basis")]
pub fn convert_basis(bytes: &[u8], opts: &Ktx2Options) -> Result<NativeTexture> {
    use crate::basis::{BasisTexture, NormalChannels, target};
    let source = BasisTexture::open(bytes, opts.max_decompressed_size)?;
    let role = role(opts, source.srgb, source.hdr)?;
    let two = source.channels == NormalChannels::RedAlpha;
    let direct = match role {
        TextureRole::Color | TextureRole::Data => true,
        TextureRole::Normal => opts.profile != TextureProfile::Bc && !opts.flip_y && !two,
        TextureRole::Light => matches!(opts.profile, TextureProfile::Etc2 | TextureProfile::Plain),
    };
    if direct {
        let bc1 = opts.bc1
            && opts.profile == TextureProfile::Bc
            && role != TextureRole::Normal
            && !source.transcoder.has_alpha();
        let layout = TextureLayout {
            size: source.size,
            format: format(opts.profile, role, bc1),
            mip_count: source.mip_count,
        };
        layout.level(0)?;
        return Ok(NativeTexture {
            layout,
            bytes: source.levels(target(layout.format)?)?.concat(),
            light_range: None,
        });
    }
    if role == TextureRole::Light {
        return source.light()?.encode(&light_options(opts));
    }
    let mut levels = RgbaLevels {
        size: source.size,
        srgb: source.srgb,
        levels: source.levels(basisu::TargetFormat::Rgba32)?,
    };
    levels.normals(two, opts.flip_y);
    levels.encode(role, opts)
}

/// A KTX2 file as the texture of a material slot, with its own blocks and mips. The size
/// limit leaves out the largest levels.
pub fn open_slot(slot: Slot, bytes: &[u8], opts: &crate::BakeOptions) -> Result<TextureData> {
    let role = match slot {
        Slot::Base | Slot::Emissive => TextureRole::Color,
        Slot::Orm => TextureRole::Data,
        Slot::Normal => TextureRole::Normal,
        Slot::Environment => bail!("an environment is made from a .hdr panorama"),
    };
    let options = Ktx2Options {
        role: Some(role),
        ..Ktx2Options::default()
    };
    let texture = convert(bytes, &options.with(opts))?;
    let Extent3d { width, height, .. } = texture.layout.size;
    let limit = opts.effective_max_size(slot);
    let first = (0..texture.layout.mip_count)
        .find(|mip| limit == 0 || width.max(height) >> mip <= limit)
        .context("no level is within the size limit")?;
    let aligned = [width, height]
        .iter()
        .all(|n| (n >> first).is_multiple_of(4) && n >> first > 0);
    ensure!(
        aligned,
        "level {first} of a texture of {width}x{height} has sides that are not multiples of 4"
    );
    texture
        .skip_levels(first)?
        .into_slot(slot, opts.profile)?
        .context("a texture of a material needs all its mips")
}

pub fn light_options(opts: &Ktx2Options) -> LightOptions {
    LightOptions {
        profile: opts.profile,
        effort: opts.effort,
        range: opts.light_range,
    }
}

/// Turn a `.ktx2` or, for light, a `.hdr` file into the formats of one profile.
pub fn open(path: &std::path::Path, opts: &Ktx2Options) -> Result<NativeTexture> {
    let extension = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default();
    match extension.to_ascii_lowercase().as_str() {
        "ktx2" => convert(&std::fs::read(path)?, opts),
        #[cfg(feature = "hdr")]
        "hdr" => {
            role(opts, false, true)?;
            crate::light_map::LightLevels::open(path)?.encode(&light_options(opts))
        }
        _ => bail!("a .ktx2 texture is made from .ktx2 or .hdr, not {extension:?}"),
    }
}
