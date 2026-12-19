//! On-demand native surface readback. Queue the copy before presentation; map,
//! unpack padded rows and recycle staging buffers on the requesting thread.
use super::{Frame, Image, Inspector, media};
use media::anyhow::{self, Result, ensure};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};
use wgpu as w;

pub type Pool = Arc<Mutex<Vec<w::Buffer>>>;

impl Inspector {
    /// Some compositors stop providing drawables when the dashboard covers the
    /// window. Render offscreen only during a request, at most 60 times/s.
    pub fn occluded_target(
        &mut self,
        device: &w::Device,
        config: &w::SurfaceConfiguration,
    ) -> Option<w::TextureView> {
        if !self
            .recorder
            .hub
            .media
            .active
            .load(std::sync::atomic::Ordering::Acquire)
        {
            self.fallback = None;
            return None;
        }
        let now = Instant::now();
        if let Some((last, view)) = &mut self.fallback {
            if now.duration_since(*last) < Duration::from_secs_f64(1. / 60.) {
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
        ensure!(
            u64::from(width) * u64::from(height) <= media::MAX_PIXELS as u64,
            "capture exceeds 9 megapixels"
        );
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
            let mut frame = Frame::default();
            frame.pixels(Image::new(width, height, rgb)?);
            Ok(Arc::new(frame))
        }))
    }
}

/// Drop alpha, optionally exchanging red and blue. No row padding in either slice.
pub fn unpack(src: &[u8], dst: &mut [u8], bgra: bool) {
    assert_eq!(src.len() % 4, 0);
    assert_eq!(src.len() / 4 * 3, dst.len());
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let (src, dst) = {
        use std::arch::aarch64::*;
        let (input, tail) = src.as_chunks::<64>();
        let (output, rest) = dst.as_chunks_mut::<48>();
        // Each 16-byte output spans two neighboring input vectors. Index
        // channel n at 4*(n/3) + channel - 16*block, reversing RGB for BGRA.
        for (pixels, rgb) in input.iter().zip(output) {
            // SAFETY: NEON is enabled at compile time. The 64-byte input holds
            // four full vectors, and all three unaligned stores fit in 48 bytes.
            unsafe {
                let p = pixels.as_ptr();
                let q = rgb.as_mut_ptr();
                let a = vld1q_u8(p);
                let b = vld1q_u8(p.add(16));
                let c = vld1q_u8(p.add(32));
                let d = vld1q_u8(p.add(48));
                let indices = if bgra {
                    [2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, 18, 17, 16, 22]
                } else {
                    [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20]
                };
                let i = vld1q_u8(indices.as_ptr());
                let indices = if bgra {
                    [5, 4, 10, 9, 8, 14, 13, 12, 18, 17, 16, 22, 21, 20, 26, 25]
                } else {
                    [5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25]
                };
                let j = vld1q_u8(indices.as_ptr());
                let indices = if bgra {
                    [
                        8, 14, 13, 12, 18, 17, 16, 22, 21, 20, 26, 25, 24, 30, 29, 28,
                    ]
                } else {
                    [
                        10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30,
                    ]
                };
                let k = vld1q_u8(indices.as_ptr());
                vst1q_u8(q, vqtbl2q_u8(uint8x16x2_t(a, b), i));
                vst1q_u8(q.add(16), vqtbl2q_u8(uint8x16x2_t(b, c), j));
                vst1q_u8(q.add(32), vqtbl2q_u8(uint8x16x2_t(c, d), k));
            }
        }
        (tail, rest)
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
