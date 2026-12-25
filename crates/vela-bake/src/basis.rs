//! Basis Universal in KTX2: ETC1S, UASTC and UASTC HDR. Blocks go straight to the blocks
//! of the device where the codecs allow it, without a second lossy encoder.
use anyhow::{Context, Result, anyhow, bail, ensure};
use basisu::{DecodeFlags, SourceFormat, TargetFormat, Transcoder};
use vela::workers::{cpu_count, parallel_map};
use vela_texture::{Extent3d, TextureFormat, container};

/// Where the two channels of a normal map without Z are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NormalChannels {
    /// All of XYZ, or X and Y in red and green.
    #[default]
    RedGreen,
    /// X in all colours and Y in alpha.
    RedAlpha,
}

pub struct BasisTexture<'a> {
    pub transcoder: Transcoder<'a>,
    pub size: Extent3d,
    pub mip_count: u32,
    pub srgb: bool,
    pub hdr: bool,
    pub channels: NormalChannels,
}

impl<'a> BasisTexture<'a> {
    /// Check the container and that the texture, decoded to RGBA8 or RGB16F, fits into
    /// `limit` bytes. Decoding needs memory for no more than that.
    pub fn open(bytes: &'a [u8], limit: usize) -> Result<Self> {
        let reader = container::open(bytes)?;
        let header = reader.header();
        let size = Extent3d {
            width: header.pixel_width,
            height: header.pixel_height,
            depth_or_array_layers: header.layer_count.max(1),
        };
        let mip_count = header.level_count.max(1);
        let transcoder = guarded(|| Transcoder::new(bytes)).context("Basis texture")?;
        ensure!(!transcoder.is_video(), "Basis video is not a texture");
        let hdr = matches!(
            transcoder.source_format(),
            SourceFormat::UastcHdr4x4 | SourceFormat::AstcHdr6x6 | SourceFormat::UastcHdr6x6
        );
        crate::ktx2::check_size(size, mip_count, if hdr { 6 } else { 4 }, limit)?;
        let samples = reader
            .basic_dfd()
            .map_or(&[][..], |dfd| &dfd.sample_information);
        let channel = |i: usize| samples.get(i).map(|s| s.channel_type & 15);
        let channels = match (transcoder.source_format(), channel(0), channel(1)) {
            // RRR and GGG as two slices, RRRG in one block.
            (SourceFormat::Etc1s, Some(3), Some(4)) | (SourceFormat::UastcLdr, Some(5), _) => {
                NormalChannels::RedAlpha
            }
            _ => NormalChannels::RedGreen,
        };
        Ok(Self {
            transcoder,
            size,
            mip_count,
            srgb: reader.transfer_function() == Some(container::ktx2::TransferFunction::SRGB),
            hdr,
            channels,
        })
    }

    /// The whole chain in `target`, all layers of a level together, the largest first.
    pub fn levels(&self, target: TargetFormat) -> Result<Vec<Vec<u8>>> {
        ensure!(
            self.transcoder.supports(target),
            "{:?} does not turn into {target:?}",
            self.transcoder.source_format()
        );
        let layers = self.size.depth_or_array_layers;
        let flags = DecodeFlags::HIGH_QUALITY | DecodeFlags::BC1_FORBID_THREE_COLOR_BLOCKS;
        let images = parallel_map((self.mip_count * layers) as usize, cpu_count(), |i| {
            let (mip, layer) = (i as u32 / layers, i as u32 % layers);
            guarded(|| {
                self.transcoder
                    .transcode_image(mip, layer, 0, target, flags)
            })
            .with_context(|| format!("Basis level {mip}, layer {layer}"))
        });
        let mut levels = Vec::with_capacity(self.mip_count as usize);
        let mut images = images.into_iter();
        for _ in 0..self.mip_count {
            let mut level = images.next().context("no layers")??;
            level.reserve_exact(level.len() * (layers as usize - 1));
            for image in images.by_ref().take(layers as usize - 1) {
                level.extend_from_slice(&image?);
            }
            levels.push(level);
        }
        Ok(levels)
    }

    /// Light of an HDR texture. Values that are not finite become zero.
    pub fn light(&self) -> Result<crate::light_map::LightLevels> {
        ensure!(self.hdr, "the texture holds no light above one");
        let levels = self.levels(TargetFormat::RgbHalf)?;
        let texels = |level: Vec<u8>| {
            let texels = level.as_chunks::<6>().0.iter();
            texels
                .map(|t| [0, 2, 4].map(|i| from_half(u16::from_le_bytes([t[i], t[i + 1]]))))
                .collect()
        };
        Ok(crate::light_map::LightLevels {
            size: self.size,
            levels: levels.into_iter().map(texels).collect(),
        })
    }
}

/// Run the decoder. It checks its input, but a panic in it over a broken file would still
/// end the bake, so that becomes an error too. The decoder keeps no state of a failed call.
///
/// `basisu` 0.1.1 counts on wrapping sums in UASTC HDR 6x6, so a build with overflow checks
/// refuses valid light maps. A workspace that bakes in the `dev` profile needs
/// `[profile.dev.package.basisu] overflow-checks = false`, as this one has.
pub fn guarded<T>(decode: impl FnOnce() -> Result<T, basisu::Error>) -> Result<T> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(decode)) {
        Ok(result) => result.map_err(|e| anyhow!("{e:?}")),
        Err(_) => Err(anyhow!(
            "the decoder panicked: the file is broken, or basisu is built with overflow checks"
        )),
    }
}

/// The codec that yields `format` directly, if there is one.
pub fn target(format: TextureFormat) -> Result<TargetFormat> {
    use TextureFormat as F;
    Ok(match format {
        F::Bc1RgbaUnorm | F::Bc1RgbaUnormSrgb => TargetFormat::Bc1Rgb,
        F::Bc7RgbaUnorm | F::Bc7RgbaUnormSrgb => TargetFormat::Bc7Rgba,
        F::Etc2Rgba8Unorm | F::Etc2Rgba8UnormSrgb => TargetFormat::Etc2Rgba,
        F::Astc { .. } => TargetFormat::Astc4x4Rgba,
        F::Rgba8Unorm | F::Rgba8UnormSrgb => TargetFormat::Rgba32,
        F::Rgb9e5Ufloat => TargetFormat::Rgb9e5,
        F::Bc6hRgbUfloat => TargetFormat::Bc6h,
        other => bail!("Basis has no way to {other:?}"),
    })
}

/// A half float that is a light: negative, infinite and undefined ones are zero.
pub fn from_half(half: u16) -> f32 {
    let (exponent, mantissa) = (half >> 10, f32::from(half & 1023));
    match exponent {
        0 => mantissa * 2f32.powi(-24),
        1..31 => (1024. + mantissa) * 2f32.powi(i32::from(exponent) - 25),
        _ => 0.,
    }
}
