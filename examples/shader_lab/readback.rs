//! GLSL-vs-TSL PSNR visual parity analysis, delegating GPU readback & image export to `vela::devtools::readback`.

use anyhow::Result;
use vela::{devtools::readback, gpu::wgpu as w};

/// Pixel-level visual parity statistics comparing full-frame GLSL and TSL outputs.
#[derive(Clone, Copy, Debug, Default)]
pub struct ParityReport {
    pub psnr_db: f64,
    pub mean_abs_diff: f64,
    pub max_channel_diff: u8,
    pub non_black_pct: f64,
    pub pixels: usize,
}

pub struct Psnr(pub f64);

impl std::fmt::Display for Psnr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.0.is_infinite() {
            f.write_str("INF dB")
        } else {
            write!(f, "{:.2} dB", self.0)
        }
    }
}

impl ParityReport {
    pub fn psnr(&self) -> Psnr {
        Psnr(self.psnr_db)
    }
}

pub fn read_texture_rgba(
    device: &w::Device,
    queue: &w::Queue,
    texture: &w::Texture,
    out_rgba: &mut Vec<u8>,
) -> Result<(u32, u32)> {
    Ok(readback::read_rgba(device, queue, texture, out_rgba)?)
}

/// Compute exact PSNR (dB), mean abs diff, max channel diff, and non-black coverage across RGBA8 buffers.
pub fn compute_parity(rgba_a: &[u8], rgba_b: &[u8]) -> ParityReport {
    let px_a = rgba_a.as_chunks::<4>().0;
    let px_b = rgba_b.as_chunks::<4>().0;
    let pixels = px_a.len().min(px_b.len());
    if pixels == 0 {
        return ParityReport::default();
    }
    let mut sum_sq = 0.0_f64;
    let mut sum_abs = 0_u64;
    let mut max_channel_diff = 0_u8;
    let mut non_black = 0_usize;
    for (a, b) in px_a.iter().zip(px_b.iter()) {
        if a[0] > 8 || a[1] > 8 || a[2] > 8 {
            non_black += 1;
        }
        for c in 0..3 {
            let diff = a[c].abs_diff(b[c]);
            max_channel_diff = max_channel_diff.max(diff);
            sum_abs += u64::from(diff);
            let df = f64::from(diff);
            sum_sq += df * df;
        }
    }
    let channels = pixels as f64 * 3.0;
    let mse = sum_sq / channels;
    let psnr_db = if mse <= 0.0 {
        f64::INFINITY
    } else {
        10.0 * ((255.0 * 255.0) / mse).log10()
    };
    ParityReport {
        psnr_db,
        mean_abs_diff: sum_abs as f64 / channels,
        max_channel_diff,
        non_black_pct: non_black as f64 * 100.0 / pixels as f64,
        pixels,
    }
}

pub fn save_ppm(path: &str, width: u32, height: u32, rgba: &[u8]) -> Result<()> {
    let mut rgb = vec![0u8; width as usize * height as usize * 3];
    readback::unpack(rgba, &mut rgb, false);
    readback::save_rgb_image(width, height, &rgb, path)?;
    println!("wrote {path}");
    Ok(())
}

pub fn save_texture_ppm(
    device: &w::Device,
    queue: &w::Queue,
    texture: &w::Texture,
    path: &str,
) -> Result<()> {
    readback::save_image(device, queue, texture, path)?;
    println!("wrote {path}");
    Ok(())
}
