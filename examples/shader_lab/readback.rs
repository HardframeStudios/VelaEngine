//! GPU texture readback, GLSL-vs-TSL PSNR visual parity analysis, and PPM image export.

use anyhow::Result;
use std::io::Write;
use vela::gpu::wgpu as w;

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

/// Read an RGBA8 or BGRA8 texture into tightly packed RGBA8 bytes in `out_rgba`.
pub fn read_texture_rgba(
    device: &w::Device,
    queue: &w::Queue,
    texture: &w::Texture,
    out_rgba: &mut Vec<u8>,
) -> Result<(u32, u32)> {
    let size = texture.size();
    let (width, height) = (size.width, size.height);
    let align = w::COPY_BYTES_PER_ROW_ALIGNMENT;
    let stride = (width * 4).next_multiple_of(align);
    let readback = device.create_buffer(&w::BufferDescriptor {
        label: Some("shader lab readback"),
        size: u64::from(stride) * u64::from(height),
        usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        w::TexelCopyBufferInfo {
            buffer: &readback,
            layout: w::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        size,
    );
    queue.submit([encoder.finish()]);

    let (send, recv) = std::sync::mpsc::channel();
    readback.slice(..).map_async(w::MapMode::Read, move |r| {
        let _ = send.send(r);
    });
    device.poll(w::PollType::wait_indefinitely())?;
    recv.recv()??;

    let bytes = readback.slice(..).get_mapped_range()?;
    let is_bgra = matches!(
        texture.format(),
        w::TextureFormat::Bgra8Unorm | w::TextureFormat::Bgra8UnormSrgb
    );
    let total = (width as usize) * (height as usize) * 4;
    out_rgba.clear();
    if out_rgba.capacity() < total {
        out_rgba.reserve(total - out_rgba.capacity());
    }
    let row_bytes = width as usize * 4;
    for row in bytes.chunks_exact(stride as usize) {
        if is_bgra {
            for px in row[..row_bytes].as_chunks::<4>().0 {
                out_rgba.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
            }
        } else {
            out_rgba.extend_from_slice(&row[..row_bytes]);
        }
    }
    drop(bytes);
    readback.unmap();
    Ok((width, height))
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

/// Write a tightly packed RGBA8 buffer as binary P6 PPM (matching `examples/atom_sim/readback.rs`).
pub fn save_ppm(path: &str, width: u32, height: u32, rgba: &[u8]) -> Result<()> {
    let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
    write!(out, "P6\n{width} {height}\n255\n")?;
    for px in rgba.as_chunks::<4>().0 {
        out.write_all(&px[..3])?;
    }
    out.flush()?;
    println!("wrote {path}");
    Ok(())
}

/// Read back a COPY_SRC render target texture and save it as a binary P6 PPM image.
pub fn save_texture_ppm(
    device: &w::Device,
    queue: &w::Queue,
    texture: &w::Texture,
    path: &str,
) -> Result<()> {
    let size = texture.size();
    let mut rgba = Vec::with_capacity((size.width as usize) * (size.height as usize) * 4);
    let (width, height) = read_texture_rgba(device, queue, texture, &mut rgba)?;
    save_ppm(path, width, height, &rgba)
}
