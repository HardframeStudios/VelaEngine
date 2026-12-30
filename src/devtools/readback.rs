//! On-demand native surface readback, SIMD RGBA/BGRA->RGB24 unpacking, and PPM/PNG image export.
use std::io::Write;
use wgpu as w;
#[cfg(feature = "devtools-capture")]
use {
    super::{Frame, Image, Inspector, media},
    media::anyhow::{self, Result, ensure},
    std::sync::{Arc, Mutex, mpsc},
    std::time::{Duration, Instant},
};

#[cfg(feature = "devtools-capture")]
pub type Pool = Arc<Mutex<Vec<w::Buffer>>>;

#[cfg(feature = "devtools-capture")]
impl Inspector {
    /// Some compositors stop providing drawables when the dashboard covers the
    /// window. Render offscreen only during a request, at most 60 times/s.
    pub fn occluded_target(
        &mut self,
        device: &w::Device,
        config: &w::SurfaceConfiguration,
    ) -> Option<w::TextureView> {
        if config.width == 0 || config.height == 0 {
            return None;
        }
        let seed_frame_zero = self.recorder.sequence == 0 && !self.occluded_seeded;
        let has_cmd = self
            .recorder
            .hub
            .pending_commands
            .load(std::sync::atomic::Ordering::Acquire)
            > 0;
        let has_media = self
            .recorder
            .hub
            .media
            .active
            .load(std::sync::atomic::Ordering::Acquire);
        if !seed_frame_zero && !has_cmd && !has_media && !self.recorder.hub.watch.watched() {
            self.fallback = None;
            return None;
        }
        if seed_frame_zero {
            self.occluded_seeded = true;
        }
        let now = Instant::now();
        if let Some((last, view)) = &mut self.fallback {
            if !has_cmd
                && !has_media
                && now.duration_since(*last) < Duration::from_secs_f64(1. / 60.)
            {
                return None;
            }
            let texture = view.texture();
            if texture.width() == config.width
                && texture.height() == config.height
                && texture.format() == config.format
            {
                *last = now;
                return Some(view.clone());
            }
        }
        let target = device
            .create_texture(&w::TextureDescriptor {
                label: Some("DevTools occluded frame"),
                size: w::Extent3d {
                    width: config.width,
                    height: config.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: w::TextureDimension::D2,
                format: config.format,
                usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
            .create_view(&Default::default());
        self.fallback = Some((now, target.clone()));
        Some(target)
    }

    pub fn capture_surface(&self, device: &w::Device, queue: &w::Queue, texture: &w::Texture) {
        self.recorder
            .hub
            .media
            .present(|| match self.readback(device, queue, texture) {
                Ok(read) => read,
                Err(error) => Box::new(move || Err(error)),
            });
    }

    pub fn readback(
        &self,
        device: &w::Device,
        queue: &w::Queue,
        texture: &w::Texture,
    ) -> Result<media::Readback> {
        use w::TextureFormat::*;
        let bgra = match texture.format() {
            Rgba8Unorm | Rgba8UnormSrgb => false,
            Bgra8Unorm | Bgra8UnormSrgb => true,
            format => anyhow::bail!("unsupported capture format {format:?}"),
        };
        let size = texture.size();
        let (width, height) = (size.width, size.height);
        ensure!(
            texture.usage().contains(w::TextureUsages::COPY_SRC)
                && texture.sample_count() == 1
                && size.depth_or_array_layers == 1,
            "capture needs a single-sampled COPY_SRC surface"
        );
        let max_px = self
            .recorder
            .hub
            .media
            .max_pixels
            .load(std::sync::atomic::Ordering::Relaxed)
            .max(1) as u64;
        let mut downscale = 1u32;
        while u64::from((width / downscale).max(1)) * u64::from((height / downscale).max(1))
            > max_px
            && downscale < 16
        {
            downscale += 1;
        }
        let stride = (width * 4).next_multiple_of(w::COPY_BYTES_PER_ROW_ALIGNMENT);
        let bytes = u64::from(stride) * u64::from(height);
        ensure!(
            bytes <= device.limits().max_buffer_size,
            "readback buffer too large"
        );
        let pool = self.staging.clone();
        let recycled = pool.lock().unwrap_or_else(|e| e.into_inner()).pop();
        let buffer = recycled.filter(|b| b.size() == bytes).unwrap_or_else(|| {
            device.create_buffer(&w::BufferDescriptor {
                label: Some("DevTools capture"),
                size: bytes,
                usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            w::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: w::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: None,
                },
            },
            size,
        );
        let submission = queue.submit([encoder.finish()]);
        let (tx, rx) = mpsc::sync_channel(1);
        buffer.slice(..).map_async(w::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let device = device.clone();
        Ok(Box::new(move || {
            let timeout = Duration::from_secs(3);
            device.poll(w::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(timeout),
            })?;
            rx.recv_timeout(timeout)??;
            let mapped = buffer.slice(..).get_mapped_range()?;
            let mut rgb = vec![0; width as usize * height as usize * 3];
            for (src, dst) in mapped
                .chunks_exact(stride as usize)
                .zip(rgb.chunks_exact_mut(width as usize * 3))
            {
                unpack(&src[..width as usize * 4], dst, bgra);
            }
            drop(mapped);
            buffer.unmap();
            let mut buffers = pool.lock().unwrap_or_else(|e| e.into_inner());
            if buffers.capacity() == 0 {
                buffers.reserve_exact(media::QUEUE + 1);
            }
            if buffers.len() < media::QUEUE + 1 {
                buffers.push(buffer);
            }
            drop(buffers);
            let (out_w, out_h, out_rgb) = if downscale > 1 {
                downscale_rgb_simd(&rgb, width, height, downscale)
            } else {
                (width, height, rgb)
            };
            let mut frame = Frame::default();
            frame.pixels(Image::new(out_w, out_h, out_rgb)?);
            Ok(Arc::new(frame))
        }))
    }
}

/// Drop alpha, optionally exchanging red and blue. No row padding in either slice.
/// Uses NEON `vld4q_u8` + `vst3q_u8` (16 pixels = 64B -> 48B in two structure ops),
/// x86_64 SSSE3 `_mm_shuffle_epi8`, and portable scalar fallback.
pub fn unpack(src: &[u8], dst: &mut [u8], bgra: bool) {
    assert_eq!(src.len() % 4, 0);
    assert_eq!(src.len() / 4 * 3, dst.len());
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let (src, dst) = {
        use std::arch::aarch64::*;
        let (input, tail) = src.as_chunks::<64>();
        let (output, rest) = dst.as_chunks_mut::<48>();
        if bgra {
            for (pixels, rgb) in input.iter().zip(output) {
                // SAFETY: NEON enabled; `pixels` is 64 bytes (16 BGRA pixels), `rgb` is 48 bytes.
                unsafe {
                    let c = vld4q_u8(pixels.as_ptr());
                    vst3q_u8(rgb.as_mut_ptr(), uint8x16x3_t(c.2, c.1, c.0));
                }
            }
        } else {
            for (pixels, rgb) in input.iter().zip(output) {
                // SAFETY: NEON enabled; `pixels` is 64 bytes (16 RGBA pixels), `rgb` is 48 bytes.
                unsafe {
                    let c = vld4q_u8(pixels.as_ptr());
                    vst3q_u8(rgb.as_mut_ptr(), uint8x16x3_t(c.0, c.1, c.2));
                }
            }
        }
        (tail, rest)
    };
    #[cfg(all(target_arch = "x86_64", target_feature = "ssse3"))]
    let (src, dst) = {
        use std::arch::x86_64::*;
        let (input, _) = src.as_chunks::<16>();
        let (output, _) = dst.as_chunks_mut::<12>();
        if input.len() >= 2 {
            // SAFETY: SSSE3 enabled; every iteration writes 16 bytes for 12-byte output except the
            // last chunk (safe because `output[..n-1]` always has >= 4 trailing bytes inside `dst`).
            unsafe {
                let shuf = if bgra {
                    _mm_setr_epi8(2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1)
                } else {
                    _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1)
                };
                let n = input.len() - 1;
                for idx in 0..n {
                    let v = _mm_loadu_si128(input[idx].as_ptr().cast());
                    let packed = _mm_shuffle_epi8(v, shuf);
                    _mm_storeu_si128(output[idx].as_mut_ptr().cast(), packed);
                }
                (&src[n * 16..], &mut dst[n * 12..])
            }
        } else {
            (src, dst)
        }
    };
    for (&[r, g, b, _], pixel) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<3>().0)
    {
        *pixel = if bgra { [b, g, r] } else { [r, g, b] };
    }
}

/// Fast integer box-downscale for oversized 4K/5K/6K Retina captures (NEON 2x fast path + scalar fallback).
pub fn downscale_rgb_simd(rgb: &[u8], width: u32, height: u32, scale: u32) -> (u32, u32, Vec<u8>) {
    if scale <= 1 {
        return (width, height, rgb.to_vec());
    }
    let sw = width as usize;
    let sh = height as usize;
    if scale == 2 && sw >= 2 && sh >= 2 {
        let dw = sw / 2;
        let dh = sh / 2;
        let mut out = vec![0u8; dw * dh * 3];
        let row_bytes = sw * 3;
        for y in 0..dh {
            let r0 = &rgb[(y * 2) * row_bytes..(y * 2 + 1) * row_bytes];
            let r1 = &rgb[(y * 2 + 1) * row_bytes..(y * 2 + 2) * row_bytes];
            let dst = &mut out[y * dw * 3..(y + 1) * dw * 3];
            let mut x = 0usize;
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            {
                use core::arch::aarch64::*;
                while x + 8 <= dw {
                    // SAFETY: NEON enabled; (x+8)*6 <= dw*6 <= sw*3 = row_bytes and (x+8)*3 <= dw*3 = dst.len().
                    unsafe {
                        let a0 = vld3_u8(r0.as_ptr().add(x * 6));
                        let a1 = vld3_u8(r0.as_ptr().add(x * 6 + 24));
                        let b0 = vld3_u8(r1.as_ptr().add(x * 6));
                        let b1 = vld3_u8(r1.as_ptr().add(x * 6 + 24));
                        let avg = |u0: uint8x8_t, u1: uint8x8_t, v0: uint8x8_t, v1: uint8x8_t| {
                            let s0 = vpaddlq_u16(vaddl_u8(u0, v0));
                            let s1 = vpaddlq_u16(vaddl_u8(u1, v1));
                            let p0 = vrshrn_n_u32::<2>(s0);
                            let p1 = vrshrn_n_u32::<2>(s1);
                            vmovn_u16(vcombine_u16(p0, p1))
                        };
                        let r = avg(a0.0, a1.0, b0.0, b1.0);
                        let g = avg(a0.1, a1.1, b0.1, b1.1);
                        let b = avg(a0.2, a1.2, b0.2, b1.2);
                        vst3_u8(dst.as_mut_ptr().add(x * 3), uint8x8x3_t(r, g, b));
                    }
                    x += 8;
                }
            }
            while x < dw {
                let s0 = x * 6;
                let s1 = s0 + 3;
                let d = x * 3;
                for c in 0..3 {
                    let sum = u32::from(r0[s0 + c])
                        + u32::from(r0[s1 + c])
                        + u32::from(r1[s0 + c])
                        + u32::from(r1[s1 + c]);
                    dst[d + c] = ((sum + 2) >> 2) as u8;
                }
                x += 1;
            }
        }
        return (dw as u32, dh as u32, out);
    }
    #[cfg(feature = "devtools-capture")]
    {
        media::downscale_rgb_box(rgb, width, height, scale)
    }
    #[cfg(not(feature = "devtools-capture"))]
    {
        (width, height, rgb.to_vec())
    }
}

/// Returns true for BGRA texture formats whose R and B channels must be swapped to RGB.
#[inline]
pub const fn is_bgra(format: w::TextureFormat) -> bool {
    matches!(
        format,
        w::TextureFormat::Bgra8Unorm | w::TextureFormat::Bgra8UnormSrgb
    )
}

/// Copy a `COPY_SRC` 8-bit color texture into a reusable `rgb` buffer (`width * height * 3` bytes)
/// using a caller-owned `MAP_READ` staging buffer, SIMD `unpack`, and automatic BGRA swizzle.
pub fn read_rgb_with(
    readback: &w::Buffer,
    rgb: &mut Vec<u8>,
    device: &w::Device,
    queue: &w::Queue,
    color: &w::Texture,
) -> std::io::Result<(u32, u32)> {
    let size = color.size();
    let (width, height) = (size.width, size.height);
    let stride = (width * 4).next_multiple_of(w::COPY_BYTES_PER_ROW_ALIGNMENT);
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        color.as_image_copy(),
        w::TexelCopyBufferInfo {
            buffer: readback,
            layout: w::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        size,
    );
    queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    readback.slice(..).map_async(w::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device
        .poll(w::PollType::wait_indefinitely())
        .map_err(std::io::Error::other)?;
    rx.recv()
        .map_err(std::io::Error::other)?
        .map_err(std::io::Error::other)?;
    let bytes = readback
        .slice(..)
        .get_mapped_range()
        .map_err(std::io::Error::other)?;
    let row_rgb = width as usize * 3;
    rgb.resize(row_rgb * height as usize, 0);
    let bgra = is_bgra(color.format());
    for (src, dst) in bytes
        .chunks_exact(stride as usize)
        .zip(rgb.chunks_exact_mut(row_rgb))
    {
        unpack(&src[..width as usize * 4], dst, bgra);
    }
    drop(bytes);
    readback.unmap();
    Ok((width, height))
}

/// Copy a `COPY_SRC` 8-bit color texture into a reusable `rgb` buffer (`width * height * 3` bytes).
pub fn read_rgb(
    device: &w::Device,
    queue: &w::Queue,
    color: &w::Texture,
    rgb: &mut Vec<u8>,
) -> std::io::Result<(u32, u32)> {
    let size = color.size();
    let stride = (size.width * 4).next_multiple_of(w::COPY_BYTES_PER_ROW_ALIGNMENT);
    let readback = device.create_buffer(&w::BufferDescriptor {
        label: Some("vela readback"),
        size: u64::from(stride) * u64::from(size.height),
        usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    read_rgb_with(&readback, rgb, device, queue, color)
}

/// Write packed RGB24 bytes as a binary P6 PPM image in one buffered syscall.
pub fn save_ppm_rgb(width: u32, height: u32, rgb: &[u8], path: &str) -> std::io::Result<()> {
    let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
    write!(out, "P6\n{width} {height}\n255\n")?;
    out.write_all(rgb)?;
    out.flush()
}

/// Save packed RGB24 bytes to `path` (`.png` when `devtools-capture` is enabled, otherwise binary PPM).
/// Streams PNG directly to a buffered file writer with zero RGB copies and zero intermediate PNG buffer.
pub fn save_rgb_image(width: u32, height: u32, rgb: &[u8], path: &str) -> std::io::Result<()> {
    #[cfg(feature = "devtools-capture")]
    if path.ends_with(".png") {
        let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
        write_png_rgb(&mut out, width, height, rgb)?;
        return out.flush();
    }
    save_ppm_rgb(width, height, rgb, path)
}

/// Blocking texture capture saving `.png` (with `devtools-capture`) or `.ppm` via SIMD unpack.
pub fn save_image(
    device: &w::Device,
    queue: &w::Queue,
    color: &w::Texture,
    path: &str,
) -> std::io::Result<()> {
    let mut rgb = Vec::new();
    let (w, h) = read_rgb(device, queue, color, &mut rgb)?;
    save_rgb_image(w, h, &rgb, path)
}

/// Pooled variant of [`save_image`] reusing both the GPU staging buffer and CPU `rgb` buffer.
pub fn save_image_with(
    readback: &w::Buffer,
    rgb: &mut Vec<u8>,
    device: &w::Device,
    queue: &w::Queue,
    color: &w::Texture,
    path: &str,
) -> std::io::Result<()> {
    let (w, h) = read_rgb_with(readback, rgb, device, queue, color)?;
    save_rgb_image(w, h, rgb, path)
}

/// Read an RGBA8 or BGRA8 `COPY_SRC` texture into tightly packed RGBA8 bytes (auto-swizzling BGRA).
pub fn read_rgba(
    device: &w::Device,
    queue: &w::Queue,
    color: &w::Texture,
    out_rgba: &mut Vec<u8>,
) -> std::io::Result<(u32, u32)> {
    let size = color.size();
    let (width, height) = (size.width, size.height);
    let stride = (width * 4).next_multiple_of(w::COPY_BYTES_PER_ROW_ALIGNMENT);
    let readback = device.create_buffer(&w::BufferDescriptor {
        label: Some("vela readback rgba"),
        size: u64::from(stride) * u64::from(height),
        usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        color.as_image_copy(),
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
    let (tx, rx) = std::sync::mpsc::channel();
    readback.slice(..).map_async(w::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device
        .poll(w::PollType::wait_indefinitely())
        .map_err(std::io::Error::other)?;
    rx.recv()
        .map_err(std::io::Error::other)?
        .map_err(std::io::Error::other)?;
    let bytes = readback
        .slice(..)
        .get_mapped_range()
        .map_err(std::io::Error::other)?;
    let bgra = is_bgra(color.format());
    let total = (width as usize) * (height as usize) * 4;
    out_rgba.resize(total, 0);
    let row_bytes = width as usize * 4;
    for (src_row, dst_row) in bytes
        .chunks_exact(stride as usize)
        .zip(out_rgba.chunks_exact_mut(row_bytes))
    {
        if bgra {
            swizzle_bgra_to_rgba(&src_row[..row_bytes], dst_row);
        } else {
            dst_row.copy_from_slice(&src_row[..row_bytes]);
        }
    }
    drop(bytes);
    readback.unmap();
    Ok((width, height))
}

/// SIMD BGRA8 -> RGBA8 row swizzle (NEON `vqtbl1q_u8` 64 B/iter, SSSE3 `_mm_shuffle_epi8`, scalar tail).
#[inline]
pub fn swizzle_bgra_to_rgba(src: &[u8], dst: &mut [u8]) {
    let n = src.len().min(dst.len()) & !3;
    #[cfg(target_arch = "aarch64")]
    let done = {
        use core::arch::aarch64::*;
        let mut i = 0usize;
        // SAFETY: NEON is mandatory on aarch64; `i + 64 <= n` and `i + 16 <= n` keep all loads/stores in bounds.
        unsafe {
            let shuf = vld1q_u8([2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15].as_ptr());
            let sp = src.as_ptr();
            let dp = dst.as_mut_ptr();
            while i + 64 <= n {
                vst1q_u8(dp.add(i), vqtbl1q_u8(vld1q_u8(sp.add(i)), shuf));
                vst1q_u8(dp.add(i + 16), vqtbl1q_u8(vld1q_u8(sp.add(i + 16)), shuf));
                vst1q_u8(dp.add(i + 32), vqtbl1q_u8(vld1q_u8(sp.add(i + 32)), shuf));
                vst1q_u8(dp.add(i + 48), vqtbl1q_u8(vld1q_u8(sp.add(i + 48)), shuf));
                i += 64;
            }
            while i + 16 <= n {
                vst1q_u8(dp.add(i), vqtbl1q_u8(vld1q_u8(sp.add(i)), shuf));
                i += 16;
            }
        }
        i
    };
    #[cfg(all(target_arch = "x86_64", target_feature = "ssse3"))]
    let done = {
        use core::arch::x86_64::*;
        let mut i = 0usize;
        // SAFETY: SSSE3 enabled via cfg; `i + 16 <= n` keeps all unaligned loads/stores in bounds.
        unsafe {
            let shuf = _mm_setr_epi8(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
            let sp = src.as_ptr();
            let dp = dst.as_mut_ptr();
            while i + 16 <= n {
                let v = _mm_loadu_si128(sp.add(i).cast());
                _mm_storeu_si128(dp.add(i).cast(), _mm_shuffle_epi8(v, shuf));
                i += 16;
            }
        }
        i
    };
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", target_feature = "ssse3")
    )))]
    let done = 0usize;
    for (s, d) in src[done..n]
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst[done..n].as_chunks_mut::<4>().0.iter_mut())
    {
        d[0] = s[2];
        d[1] = s[1];
        d[2] = s[0];
        d[3] = s[3];
    }
}

/// Stream packed RGB8 bytes as a PNG directly into any `Write` sink without copying `rgb`
/// or allocating an intermediate PNG buffer.
#[cfg(feature = "devtools-capture")]
pub use vela_devtools::write_png_rgb;

/// Standalone PNG encoder for packed RGB8 bytes without requiring an [`Inspector`].
/// Encodes directly from the borrowed slice into a preallocated `Vec<u8>` (zero RGB copies).
#[cfg(feature = "devtools-capture")]
pub fn encode_png_rgb(width: u32, height: u32, rgb: &[u8]) -> std::io::Result<Vec<u8>> {
    let mut out = Vec::with_capacity((rgb.len() / 2).max(1024));
    write_png_rgb(&mut out, width, height, rgb)?;
    Ok(out)
}

/// Convert packed RGBA8 pixels into Grayscale+Alpha (`[luma, alpha]`, 2 bytes/pixel) using
/// BT.601 integer weights `(77*R + 150*G + 29*B + 128) >> 8` accelerated with NEON SIMD.
pub fn rgba8_to_gray_alpha_simd(rgba: &[u8], dst: &mut Vec<u8>) {
    let pixels = rgba.len() / 4;
    dst.clear();
    dst.resize(pixels * 2, 0);
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{
            uint8x16x2_t, vaddq_u16, vcombine_u8, vdup_n_u8, vdupq_n_u16, vget_high_u8,
            vget_low_u8, vld4q_u8, vmlal_u8, vmull_u8, vshrn_n_u16, vst2q_u8,
        };
        // SAFETY: NEON is mandatory on `aarch64`; `i + 16 <= pixels` bounds 64-byte reads & 32-byte writes.
        unsafe {
            let wr = vdup_n_u8(77);
            let wg = vdup_n_u8(150);
            let wb = vdup_n_u8(29);
            let bias = vdupq_n_u16(128);
            let sp = rgba.as_ptr();
            let dp = dst.as_mut_ptr();
            while i + 16 <= pixels {
                let p = vld4q_u8(sp.add(i * 4));
                let lo = vaddq_u16(
                    vmlal_u8(
                        vmlal_u8(vmull_u8(vget_low_u8(p.0), wr), vget_low_u8(p.1), wg),
                        vget_low_u8(p.2),
                        wb,
                    ),
                    bias,
                );
                let hi = vaddq_u16(
                    vmlal_u8(
                        vmlal_u8(vmull_u8(vget_high_u8(p.0), wr), vget_high_u8(p.1), wg),
                        vget_high_u8(p.2),
                        wb,
                    ),
                    bias,
                );
                let gray = vcombine_u8(vshrn_n_u16::<8>(lo), vshrn_n_u16::<8>(hi));
                vst2q_u8(dp.add(i * 2), uint8x16x2_t(gray, p.3));
                i += 16;
            }
        }
    }
    while i < pixels {
        let base = i * 4;
        let r = u32::from(rgba[base]);
        let g = u32::from(rgba[base + 1]);
        let b = u32::from(rgba[base + 2]);
        dst[i * 2] = ((r * 77 + g * 150 + b * 29 + 128) >> 8) as u8;
        dst[i * 2 + 1] = rgba[base + 3];
        i += 1;
    }
}

/// Stream packed RGBA8 bytes as a PNG (`ColorType::Rgba`) without intermediate copies.
#[cfg(feature = "devtools-capture")]
pub use vela_devtools::write_png_rgba8;

/// Stream packed Grayscale+Alpha bytes as a PNG (`ColorType::GrayscaleAlpha`) preserving both
/// luminance and alpha channels (e.g. for Blender OBJ `map_d` mask interoperability).
#[cfg(feature = "devtools-capture")]
pub use vela_devtools::write_png_gray_alpha;

/// Standalone PNG encoder for packed RGBA8 bytes.
#[cfg(feature = "devtools-capture")]
pub fn encode_png_rgba8(width: u32, height: u32, rgba: &[u8]) -> std::io::Result<Vec<u8>> {
    let mut out = Vec::with_capacity((rgba.len() / 2).max(1024));
    write_png_rgba8(&mut out, width, height, rgba)?;
    Ok(out)
}

/// Standalone PNG encoder for packed Grayscale+Alpha (`[gray, alpha]`) bytes.
#[cfg(feature = "devtools-capture")]
pub fn encode_png_gray_alpha(
    width: u32,
    height: u32,
    gray_alpha: &[u8],
) -> std::io::Result<Vec<u8>> {
    let mut out = Vec::with_capacity((gray_alpha.len() / 2).max(1024));
    write_png_gray_alpha(&mut out, width, height, gray_alpha)?;
    Ok(out)
}
