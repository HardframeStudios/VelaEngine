//! One-time GPU setup shared by the outdoor scenes. No external assets.
use anyhow::Result;
use vela::{gpu::wgpu as w, lighting::LightingPipeline, prelude::Vec3};

#[cfg(feature = "ibl")]
pub fn skylight(
    pipe: &mut LightingPipeline,
    queue: &w::Queue,
    sun: Vec3,
    sky: Vec3,
    earth: Vec3,
) -> Result<()> {
    use std::f32::consts::{PI, TAU};
    use vela::lighting::ibl::Probe;
    // Broad aureole only: the directional light already accounts for the disk.
    let sun = sun.normalize();
    let mut panorama = Vec::with_capacity(128 * 64);
    for row in 0..64 {
        let (radius, y) = (PI * (row as f32 + 0.5) / 64.).sin_cos();
        for col in 0..128 {
            let az = TAU * ((col as f32 + 0.5) / 128. - 0.5);
            let (x, z) = az.sin_cos();
            let ray = Vec3::new(radius * x, y, -radius * z);
            let ridge = 0.06 + 0.05 * (az * 9.).sin() + 0.025 * (az * 23.).cos();
            let color = if y < ridge {
                earth * (1. - 0.5 * (y * 8.).exp().min(1.))
            } else {
                let glow = ray.dot(sun).max(0.).powi(64);
                sky * (1.15 - 0.35 * y)
                    + Vec3::new(1., 0.55, 0.21) * (glow * 3. + 0.23 * (1. - y).powi(6))
            };
            panorama.push(color.to_array());
        }
    }
    let probe = Probe::bake(&panorama, [128, 64], 64, 256)
        .ok_or_else(|| anyhow::anyhow!("invalid sky panorama"))?;
    anyhow::ensure!(
        pipe.renderer.set_environment(queue, Some(&probe)),
        "invalid sky probe"
    );
    Ok(())
}

#[cfg(all(feature = "textured-geometry", feature = "texture-rgba8"))]
pub mod relief {
    use super::*;
    use vela::texture::{MaterialTable, PbrMaterial, Texture, TextureLayout};

    pub struct Sample {
        pub color: Vec3,
        pub height: f32,
        pub roughness: f32,
    }

    /// Smooth, periodic value noise. Integer frequencies keep the wrap seamless.
    pub fn noise(u: f32, v: f32, frequency: i32) -> f32 {
        let x = u * frequency as f32;
        let y = v * frequency as f32;
        let cell = |dx: i32, dy: i32| {
            let i = (x.floor() as i32 + dx).rem_euclid(frequency) as u32;
            let j = (y.floor() as i32 + dy).rem_euclid(frequency) as u32;
            let h = i.wrapping_mul(0x9e3779b9) ^ j.wrapping_mul(0x85ebca6b);
            let h = (h ^ (h >> 16)).wrapping_mul(0x7feb352d);
            (h ^ (h >> 15)) as f32 / u32::MAX as f32
        };
        let mix = |a: f32, b: f32, t: f32| a + (b - a) * t * t * (3. - 2. * t);
        let fx = x - x.floor();
        mix(
            mix(cell(0, 0), cell(1, 0), fx),
            mix(cell(0, 1), cell(1, 1), fx),
            y - y.floor(),
        )
    }

    /// One array, three linear layers. Filter in linear space and let the
    /// renderer renormalize the interpolated tangent normals after sampling.
    pub fn install(
        pipe: &mut LightingPipeline,
        queue: &w::Queue,
        size: usize,
        sample: impl Fn(f32, f32) -> Sample,
    ) -> Result<()> {
        let table = material(pipe, queue, size, sample, |_| 1.)?;
        pipe.set_materials(table)?;
        Ok(())
    }

    /// Combine local cavities and longer range sky visibility in the same
    /// ORM channel, before mip generation. No extra texture read at draw time.
    pub fn material(
        pipe: &LightingPipeline,
        queue: &w::Queue,
        size: usize,
        sample: impl Fn(f32, f32) -> Sample,
        visibility: impl Fn(usize) -> f32,
    ) -> Result<MaterialTable> {
        anyhow::ensure!(size.is_power_of_two());
        let area = size * size;
        let mut field = Vec::with_capacity(area);
        for y in 0..size {
            for x in 0..size {
                field.push(sample(
                    (x as f32 + 0.5) / size as f32,
                    (y as f32 + 0.5) / size as f32,
                ));
            }
        }
        let mut pixels = vec![Vec3::ZERO; area * 3];
        for (i, texel) in field.iter().enumerate() {
            let (x, y) = (i % size, i / size);
            let h = |a: usize, b: usize| field[(b % size) * size + a % size].height;
            let (l, r) = (h(x + size - 1, y), h(x + 1, y));
            let (t, b) = (h(x, y + size - 1), h(x, y + 1));
            let normal = Vec3::new(l - r, t - b, 2.).normalize();
            let cavity = ((l + r + t + b) * 0.25 - texel.height).clamp(0., 0.55);
            pixels[i] = texel.color;
            pixels[i + area] = normal * 0.5 + Vec3::splat(0.5);
            pixels[i + area * 2] = Vec3::new((1. - cavity) * visibility(i), texel.roughness, 1.);
        }
        drop(field);
        let mip_count = size.ilog2() + 1;
        let mut levels = Vec::with_capacity(mip_count as usize);
        for mip in 0..mip_count {
            let side = size >> mip;
            let mut bytes = Vec::with_capacity(pixels.len() * 4);
            for rgb in &pixels {
                let [r, g, b] = rgb.to_array().map(|c| (c * 255.).round() as u8);
                bytes.extend_from_slice(&[r, g, b, 255]);
            }
            levels.push(bytes);
            for y in 0..3 * (side / 2) {
                for x in 0..side / 2 {
                    let i = 2 * (y * side + x);
                    pixels[y * (side / 2) + x] =
                        (pixels[i] + pixels[i + 1] + pixels[i + side] + pixels[i + side + 1])
                            * 0.25;
                }
            }
            pixels.truncate(pixels.len() / 4);
        }
        let maps = Texture::upload(
            &pipe.renderer.device,
            queue,
            TextureLayout {
                size: w::Extent3d {
                    width: size as u32,
                    height: size as u32,
                    depth_or_array_layers: 3,
                },
                format: w::TextureFormat::Rgba8Unorm,
                mip_count,
            },
            &levels,
        )?;
        let mut table = MaterialTable::new(
            maps.clone(),
            [PbrMaterial {
                base_map: Some(0),
                normal_map: Some(1),
                orm_map: Some(2),
                ..Default::default()
            }],
        );
        table.normal = Some(maps.clone());
        table.orm = Some(maps);
        Ok(table)
    }
}
