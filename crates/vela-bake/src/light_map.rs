//! Light maps in the format of each profile. A map is a file of its own beside the
//! `.vela`: BC6H or RGB9E5 hold light as it is, ASTC LDR holds its square root.
use crate::{BakeEffort, ktx2::NativeTexture};
use anyhow::{Context, Result, bail, ensure};
use texture_compressor::{Format, HdrImageView, Settings, encode_hdr_into};
use vela::workers::{cpu_count, parallel_map};
use vela_texture::{Extent3d, TextureLayout, TextureProfile, TextureRole};

/// Largest value a channel of RGB9E5 holds.
pub const RGB9E5_MAX: f32 = 65408.;
/// Rows of blocks one worker encodes at a time.
pub const STRIP_BLOCKS: usize = 16;

/// Linear RGB light with its mips, the largest first. A level holds all layers.
#[derive(Clone, Debug, PartialEq)]
pub struct LightLevels {
    pub size: Extent3d,
    pub levels: Vec<Vec<[f32; 3]>>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LightOptions {
    pub profile: TextureProfile,
    pub effort: BakeEffort,
    /// Light of a full texel where the format ends at one. The brightest texel when
    /// `None`; a smaller value cuts off what is above and keeps dark places smoother.
    pub range: Option<f32>,
}

impl LightLevels {
    /// Average every four texels down to one. Unlike colour maps a light map does not
    /// repeat, so nothing comes in from the other side.
    pub fn with_mips(width: u32, height: u32, texels: Vec<[f32; 3]>) -> Result<Self> {
        ensure!(
            width > 0 && height > 0 && texels.len() == width as usize * height as usize,
            "light map of {width}x{height} has {} texels",
            texels.len()
        );
        let mips = width.max(height).ilog2() + 1;
        let mut levels = Vec::with_capacity(mips as usize);
        levels.push(texels);
        for mip in 1..mips {
            let side = |n: u32, mip: u32| (n >> mip).max(1) as usize;
            let (w, h) = (side(width, mip - 1), side(height, mip - 1));
            let (half_w, half_h) = (side(width, mip), side(height, mip));
            let above = &levels[mip as usize - 1];
            let half = (0..half_w * half_h)
                .map(|i| {
                    let [x, y] = [i % half_w * 2, i / half_w * 2];
                    let corners = [(0, 0), (1, 0), (0, 1), (1, 1)];
                    let texel = |(dx, dy): (usize, usize)| {
                        above[(y + dy).min(h - 1) * w + (x + dx).min(w - 1)]
                    };
                    let [a, b, c, d] = corners.map(texel);
                    std::array::from_fn(|k| (a[k] + b[k] + c[k] + d[k]) * 0.25)
                })
                .collect();
            levels.push(half);
        }
        Ok(Self {
            size: Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            levels,
        })
    }

    #[cfg(feature = "hdr")]
    pub fn open(path: &std::path::Path) -> Result<Self> {
        let image = image::open(path)?.into_rgb32f();
        let texels = image.as_raw().as_chunks::<3>().0.to_vec();
        Self::with_mips(image.width(), image.height(), texels)
    }

    pub fn brightest(&self) -> f32 {
        self.levels
            .iter()
            .flat_map(|level| level.as_flattened())
            .filter(|x| x.is_finite())
            .fold(0., |a, &b| a.max(b))
    }

    pub fn encode(&self, opts: &LightOptions) -> Result<NativeTexture> {
        let layout = TextureLayout {
            size: self.size,
            format: opts.profile.format(TextureRole::Light),
            mip_count: self.levels.len().try_into()?,
        };
        let range = opts.range.unwrap_or_else(|| self.brightest());
        ensure!(
            range.is_finite() && (range > 0. || opts.range.is_none()),
            "the light range must be above zero"
        );
        // A map without light has no brightest texel.
        let range = if range > 0. { range } else { 1. };
        let opts = LightOptions {
            range: Some(range),
            ..*opts
        };
        let layers = self.size.depth_or_array_layers as usize;
        let total = (0..layout.mip_count).try_fold(0usize, |sum, mip| {
            Ok::<_, anyhow::Error>(sum + layout.level(mip)?.bytes)
        })?;
        let mut bytes = Vec::with_capacity(total);
        for (mip, level) in (0..layout.mip_count).zip(&self.levels) {
            let w = (self.size.width >> mip).max(1) as usize;
            let h = (self.size.height >> mip).max(1) as usize;
            ensure!(
                level.len() == w * h * layers,
                "light level {mip} has a wrong size"
            );
            for layer in level.chunks_exact(w * h) {
                encode_layer(layer, w, &opts, &mut bytes)?;
            }
        }
        Ok(NativeTexture {
            layout,
            bytes,
            light_range: opts
                .profile
                .is_square_root(TextureRole::Light)
                .then_some(range),
        })
    }
}

/// Append one image, `w` texels wide, in the light format of the profile. Without a range
/// the light of a full texel is one.
pub fn encode_layer(
    texels: &[[f32; 3]],
    w: usize,
    opts: &LightOptions,
    out: &mut Vec<u8>,
) -> Result<()> {
    if matches!(opts.profile, TextureProfile::Etc2 | TextureProfile::Plain) {
        out.extend(texels.iter().flat_map(|&c| pack_rgb9e5(c).to_le_bytes()));
        return Ok(());
    }
    let settings = Settings::new(Format::Bc6hUf16, opts.effort.to_compressor());
    let strips: Vec<_> = texels.chunks(w * 4 * STRIP_BLOCKS).collect();
    let encoded = parallel_map(strips.len(), cpu_count(), |i| -> Result<Vec<u8>> {
        let strip = strips[i];
        let h = strip.len() / w;
        let mut blocks = vec![0; w.div_ceil(4) * h.div_ceil(4) * 16];
        match opts.profile {
            TextureProfile::Bc => {
                let texels = strip.as_flattened();
                let image = HdrImageView::rgb_f32(texels, w as u32, h as u32, w * 3)?;
                encode_hdr_into(image, &settings, &mut blocks)?;
            }
            #[cfg(feature = "profile-astc")]
            TextureProfile::Astc => {
                let range = opts.range.unwrap_or(1.);
                for (i, block) in blocks.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                    let (x, y) = (i % w.div_ceil(4) * 4, i / w.div_ceil(4) * 4);
                    *block = crate::mobile::astc_rgb(&std::array::from_fn(|k| {
                        let c = strip[(y + k / 4).min(h - 1) * w + (x + k % 4).min(w - 1)];
                        // `max` turns NaN into zero.
                        c.map(|x| (x.max(0.) / range).min(1.).sqrt() * 255.)
                    }));
                }
            }
            profile => bail!("{} light needs profile-{0}", profile.name()),
        }
        Ok(blocks)
    });
    for strip in encoded {
        out.extend_from_slice(&strip.context("light map")?);
    }
    Ok(())
}

/// Nine bits per channel and a shared exponent, rounded to the nearest. What is not
/// above zero becomes zero.
pub fn pack_rgb9e5(light: [f32; 3]) -> u32 {
    let c = light.map(|x| if x > 0. { x.min(RGB9E5_MAX) } else { 0. });
    let top = c[0].max(c[1]).max(c[2]);
    // Exponent of a value in f32 form, with the bias of 15 and one bit before the point.
    let exponent = |x: f32| ((x.to_bits() >> 23) as i32 - 127).max(-16) + 16;
    let scale = |e: i32| 2f32.powi(24 - e);
    let mut e = exponent(top);
    if (top * scale(e)).round() >= 512. {
        e += 1;
    }
    let [r, g, b] = c.map(|x| (x * scale(e)).round() as u32);
    r | g << 9 | b << 18 | (e as u32) << 27
}

pub fn unpack_rgb9e5(word: u32) -> [f32; 3] {
    let scale = 2f32.powi((word >> 27) as i32 - 24);
    [0, 9, 18].map(|shift| (word >> shift & 511) as f32 * scale)
}
