//! Exact image quality metrics (RGB PSNR, 8x8 windowed luminance SSIM, channel diffs,
//! edge error), reusable GPU RGBA8 readback, and latency percentile statistics.

use anyhow::{Context, Result, ensure};
use std::io::Write;
use vela::{devtools::readback::swizzle_bgra_to_rgba, gpu::wgpu as w};

/// Luminance edge gradient threshold (0..255 scale) used to isolate silhouette/detail pixels.
pub const EDGE_GRADIENT_THRESHOLD: f64 = 24.0;
/// Maximum PSNR value reported for bit-identical frames.
pub const MAX_PSNR_DB: f64 = 100.0;
/// SSIM stability constants for 8-bit dynamic range `L = 255`.
pub const SSIM_C1: f64 = (0.01 * 255.0) * (0.01 * 255.0);
pub const SSIM_C2: f64 = (0.03 * 255.0) * (0.03 * 255.0);

/// Percentile and summary statistics over timing samples (milliseconds).
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub p50: f64,
    pub p95: f64,
    pub mean: f64,
    pub min: f64,
    pub max: f64,
}

impl Stats {
    /// Sort `samples` in place and compute exact `p50`, `p95`, `mean`, `min`, and `max`.
    pub fn compute(samples: &mut [f64]) -> Self {
        if samples.is_empty() {
            return Self::default();
        }
        samples.sort_by(f64::total_cmp);
        let len = samples.len();
        let sum: f64 = samples.iter().copied().sum();
        let idx95 = (len * 95).div_ceil(100) - 1;
        Self {
            p50: samples[len / 2],
            p95: samples[idx95],
            mean: sum / len as f64,
            min: samples[0],
            max: samples[len - 1],
        }
    }
}

/// Compute the median of `samples` if non-empty.
pub fn median_opt(samples: &mut [f64]) -> Option<f64> {
    if samples.is_empty() {
        return None;
    }
    Some(Stats::compute(samples).p50)
}

/// Full-reference image parity metrics against the `Hybrid (Fragment Ref)` baseline frame.
#[derive(Clone, Copy, Debug)]
pub struct ImageQuality {
    /// Peak Signal-to-Noise Ratio across RGB channels in decibels (`100.0` = identical).
    pub psnr_db: f64,
    /// Mean 8x8 windowed BT.709 luminance SSIM in `[-1.0, 1.0]` (`1.0` = identical).
    pub ssim: f64,
    /// Mean absolute per-channel RGB difference on `[0, 255]`.
    pub mean_abs_diff: f64,
    /// Maximum absolute RGB channel difference across all pixels on `[0, 255]`.
    pub max_channel_diff: u8,
    /// Percentage (`0..=100`) of pixels where `max(|dR|, |dG|, |dB|) > 2`.
    pub pct_over_2: f64,
    /// Mean absolute RGB channel difference restricted to high-gradient edge pixels.
    pub edge_mean_abs_diff: f64,
}

impl ImageQuality {
    /// Metrics for an exact self-comparison reference frame.
    pub const fn identical() -> Self {
        Self {
            psnr_db: MAX_PSNR_DB,
            ssim: 1.0,
            mean_abs_diff: 0.0,
            max_channel_diff: 0,
            pct_over_2: 0.0,
            edge_mean_abs_diff: 0.0,
        }
    }
}

/// BT.709 luminance of an sRGB pixel on `[0, 255]`.
#[inline]
pub fn luma_rgb(rgb: &[u8]) -> f64 {
    0.2126 * f64::from(rgb[0]) + 0.7152 * f64::from(rgb[1]) + 0.0722 * f64::from(rgb[2])
}

/// Compute RGB PSNR, 8x8 windowed luminance SSIM, channel diffs, `>2/255` pixel percentage,
/// and high-gradient edge error between two tightly packed RGBA8 images.
pub fn compute_image_quality(
    reference: &[u8],
    candidate: &[u8],
    width: u32,
    height: u32,
) -> Result<ImageQuality> {
    let w = width as usize;
    let h = height as usize;
    let expected = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(4))
        .context("image dimensions overflow")?;
    ensure!(
        reference.len() == expected && candidate.len() == expected,
        "image buffer size mismatch: ref={}, cand={}, expected={expected}",
        reference.len(),
        candidate.len()
    );
    if w == 0 || h == 0 {
        return Ok(ImageQuality::identical());
    }

    let mut sq_sum = 0.0_f64;
    let mut abs_sum = 0.0_f64;
    let mut max_diff = 0_u8;
    let mut over_2 = 0_u64;
    let pixels = (w * h) as u64;

    for (pa, pb) in reference
        .as_chunks::<4>()
        .0
        .iter()
        .zip(candidate.as_chunks::<4>().0.iter())
    {
        let dr = pa[0].abs_diff(pb[0]);
        let dg = pa[1].abs_diff(pb[1]);
        let db = pa[2].abs_diff(pb[2]);
        let px_max = dr.max(dg).max(db);
        if px_max > max_diff {
            max_diff = px_max;
        }
        if px_max > 2 {
            over_2 += 1;
        }
        let (fr, fg, fb) = (f64::from(dr), f64::from(dg), f64::from(db));
        sq_sum += fr * fr + fg * fg + fb * fb;
        abs_sum += fr + fg + fb;
    }

    let channels = (pixels * 3) as f64;
    let mse = sq_sum / channels;
    let psnr_db = if mse <= 1e-12 {
        MAX_PSNR_DB
    } else {
        (10.0 * (255.0_f64 * 255.0 / mse).log10()).min(MAX_PSNR_DB)
    };
    let mean_abs_diff = abs_sum / channels;
    let pct_over_2 = (over_2 as f64 * 100.0) / pixels as f64;
    let ssim = compute_windowed_ssim(reference, candidate, w, h);
    let edge_mean_abs_diff = compute_edge_error(reference, candidate, w, h);

    Ok(ImageQuality {
        psnr_db,
        ssim,
        mean_abs_diff,
        max_channel_diff: max_diff,
        pct_over_2,
        edge_mean_abs_diff,
    })
}

/// Windowed BT.709 luminance SSIM averaged over non-overlapping `8x8` pixel blocks.
pub fn compute_windowed_ssim(reference: &[u8], candidate: &[u8], w: usize, h: usize) -> f64 {
    let bw = w.min(8);
    let bh = h.min(8);
    let blocks_x = (w / bw).max(1);
    let blocks_y = (h / bh).max(1);
    let inv_n = 1.0 / (bw * bh) as f64;
    let mut ssim_sum = 0.0_f64;

    for by in 0..blocks_y {
        let y0 = by * bh;
        for bx in 0..blocks_x {
            let x0 = bx * bw;
            let mut sum_a = 0.0_f64;
            let mut sum_b = 0.0_f64;
            for dy in 0..bh {
                let row = (y0 + dy) * w + x0;
                for dx in 0..bw {
                    let off = (row + dx) * 4;
                    sum_a += luma_rgb(&reference[off..off + 3]);
                    sum_b += luma_rgb(&candidate[off..off + 3]);
                }
            }
            let mu_a = sum_a * inv_n;
            let mu_b = sum_b * inv_n;
            let mut var_a = 0.0_f64;
            let mut var_b = 0.0_f64;
            let mut cov_ab = 0.0_f64;
            for dy in 0..bh {
                let row = (y0 + dy) * w + x0;
                for dx in 0..bw {
                    let off = (row + dx) * 4;
                    let da = luma_rgb(&reference[off..off + 3]) - mu_a;
                    let db = luma_rgb(&candidate[off..off + 3]) - mu_b;
                    var_a += da * da;
                    var_b += db * db;
                    cov_ab += da * db;
                }
            }
            var_a *= inv_n;
            var_b *= inv_n;
            cov_ab *= inv_n;
            let num = (2.0 * mu_a * mu_b + SSIM_C1) * (2.0 * cov_ab + SSIM_C2);
            let den = (mu_a * mu_a + mu_b * mu_b + SSIM_C1) * (var_a + var_b + SSIM_C2);
            ssim_sum += (num / den).clamp(-1.0, 1.0);
        }
    }

    ssim_sum / (blocks_x * blocks_y) as f64
}

/// Mean absolute RGB channel difference restricted to strong reference luminance edges.
pub fn compute_edge_error(reference: &[u8], candidate: &[u8], w: usize, h: usize) -> f64 {
    if w < 3 || h < 3 {
        return 0.0;
    }
    let mut edge_abs = 0.0_f64;
    let mut edge_count = 0_u64;
    for y in 1..(h - 1) {
        let row = y * w;
        for x in 1..(w - 1) {
            let idx = row + x;
            let left = (idx - 1) * 4;
            let right = (idx + 1) * 4;
            let up = (idx - w) * 4;
            let down = (idx + w) * 4;
            let gx = (luma_rgb(&reference[right..right + 3])
                - luma_rgb(&reference[left..left + 3]))
            .abs();
            let gy =
                (luma_rgb(&reference[down..down + 3]) - luma_rgb(&reference[up..up + 3])).abs();
            if gx + gy >= EDGE_GRADIENT_THRESHOLD {
                let off = idx * 4;
                let dr = f64::from(reference[off].abs_diff(candidate[off]));
                let dg = f64::from(reference[off + 1].abs_diff(candidate[off + 1]));
                let db = f64::from(reference[off + 2].abs_diff(candidate[off + 2]));
                edge_abs += (dr + dg + db) / 3.0;
                edge_count += 1;
            }
        }
    }
    if edge_count == 0 {
        0.0
    } else {
        edge_abs / edge_count as f64
    }
}

/// Reusable GPU staging buffer for blocking RGBA8 texture readback across methods/resolutions.
#[derive(Default)]
pub struct ReadbackScratch {
    pub buffer: Option<w::Buffer>,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
}

impl ReadbackScratch {
    /// Copy `texture` (`COPY_SRC`, RGBA8 or BGRA8) into tightly packed RGBA8 bytes in `out`.
    pub fn read_rgba8(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        texture: &w::Texture,
        out: &mut Vec<u8>,
    ) -> Result<(u32, u32)> {
        let size = texture.size();
        let (width, height) = (size.width, size.height);
        ensure!(width > 0 && height > 0, "cannot read back empty texture");
        let bgra = matches!(
            texture.format(),
            w::TextureFormat::Bgra8Unorm | w::TextureFormat::Bgra8UnormSrgb
        );
        let stride = (width * 4).next_multiple_of(w::COPY_BYTES_PER_ROW_ALIGNMENT);
        let bytes = u64::from(stride) * u64::from(height);
        if self.buffer.as_ref().is_none_or(|b| b.size() < bytes) {
            self.buffer = Some(device.create_buffer(&w::BufferDescriptor {
                label: Some("render_methods rgba8 readback"),
                size: bytes,
                usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
        }
        self.width = width;
        self.height = height;
        self.stride = stride;
        let buffer = self
            .buffer
            .as_ref()
            .context("readback buffer missing after allocation")?;

        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            w::TexelCopyBufferInfo {
                buffer,
                layout: w::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: None,
                },
            },
            size,
        );
        queue.submit([encoder.finish()]);

        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        buffer
            .slice(0..bytes)
            .map_async(w::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        device.poll(w::PollType::wait_indefinitely())?;
        rx.recv().context("readback map channel closed")??;

        let mapped = buffer.slice(0..bytes).get_mapped_range()?;
        let row_bytes = width as usize * 4;
        out.resize(row_bytes * height as usize, 0);
        for (src_row, dst_row) in mapped
            .chunks_exact(stride as usize)
            .take(height as usize)
            .zip(out.chunks_exact_mut(row_bytes))
        {
            if bgra {
                swizzle_bgra_to_rgba(&src_row[..row_bytes], dst_row);
            } else {
                dst_row.copy_from_slice(&src_row[..row_bytes]);
            }
        }
        drop(mapped);
        buffer.unmap();
        Ok((width, height))
    }
}

/// Write tightly packed RGBA8 bytes as a binary P6 PPM image.
pub fn save_ppm_rgba(path: &str, width: u32, height: u32, rgba: &[u8]) -> Result<()> {
    let expected = (width as usize) * (height as usize) * 4;
    ensure!(
        rgba.len() == expected,
        "PPM write size mismatch: got {}, expected {expected}",
        rgba.len()
    );
    let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
    for px in rgba.as_chunks::<4>().0 {
        rgb.extend_from_slice(&px[..3]);
    }
    let mut out = std::io::BufWriter::new(
        std::fs::File::create(path).with_context(|| format!("create {path}"))?,
    );
    write!(out, "P6\n{width} {height}\n255\n")?;
    out.write_all(&rgb)?;
    out.flush()?;
    Ok(())
}
