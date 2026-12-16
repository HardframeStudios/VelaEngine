//! Tileable atmospheric, mineral and dust maps. Generate and filter once in linear light.
use crate::{GalleryScene, materials};
use anyhow::Result;
use vela::{gpu::wgpu as w, prelude::Mesh, shader, texture::Texture};

pub fn compile_atmosphere() -> Result<shader::CompiledShader> {
    Ok(shader::compile_glsl_str(
        "#version 450\n#define ATMOSPHERE 1\n#include \"orbital.glsl\"\n",
        &[
            ("orbital.glsl", materials::CUSTOM_GLSL_SHADER),
            ("lighting.glsl", materials::LIGHTING_GLSL),
        ],
        shader::scene_textured_contract(),
    )?)
}

pub fn gallery_maps(
    device: &w::Device,
    queue: &w::Queue,
    gallery: &mut GalleryScene,
    file: Option<&str>,
) -> Result<Option<Texture>> {
    let maps = match file {
        #[cfg(feature = "ktx2")]
        Some(path) => {
            vela::texture::Ktx2::parse(&std::fs::read(path)?)?.upload(device, queue, 128 << 20)?
        }
        #[cfg(not(feature = "ktx2"))]
        Some(_) => anyhow::bail!("--ktx2 requires --features ktx2"),
        #[cfg(feature = "texture-rgba8")]
        None => generated::maps(device, queue)?,
        #[cfg(not(feature = "texture-rgba8"))]
        None => return Ok(None),
    };
    let targets = [(gallery.planet, 0), (gallery.sky, 2)]
        .into_iter()
        .chain(gallery.rings.iter().map(|&id| (id, 1)))
        .chain(gallery.moons.iter().map(|moon| (moon.id, 1)));
    for (id, layer) in targets {
        if let Some(mesh) = gallery.scene.get_mut::<Mesh>(id) {
            mesh.base_map = Some(layer % maps.texture.depth_or_array_layers());
        }
    }
    Ok(Some(maps))
}

#[cfg(feature = "texture-rgba8")]
pub mod generated {
    use super::*;
    use std::f32::consts::TAU;
    use vela::{prelude::Vec3, texture::TextureLayout};

    pub const SIDE: usize = 512;
    pub const LAYERS: usize = 5;

    // Periodic lattice in both directions so the longitudinal seam survives domain warping.
    pub fn noise(x: f32, y: f32, period: i32) -> f32 {
        let sample = |i: i32, j: i32| {
            let mut h = ((i & (period - 1)) as u32).wrapping_mul(0x9e3779b9)
                ^ ((j & (period - 1)) as u32).wrapping_mul(0x85ebca6b);
            h = (h ^ (h >> 16)).wrapping_mul(0x7feb352d);
            (h ^ (h >> 15)) as f32 / u32::MAX as f32
        };
        let smooth = |t: f32| t * t * (3.0 - 2.0 * t);
        let (a, b) = (x.floor(), y.floor());
        let (u, v) = (smooth(x - a), smooth(y - b));
        let row = |j| sample(a as i32, j) * (1.0 - u) + sample(a as i32 + 1, j) * u;
        row(b as i32) * (1.0 - v) + row(b as i32 + 1) * v
    }

    pub fn turbulence(x: f32, y: f32) -> f32 {
        let mut value = 0.0;
        let mut weight = 0.46;
        for i in 0..7 {
            let period = 8 << i;
            value += weight * (noise(x * period as f32, y * period as f32, period) - 0.5);
            weight *= 0.57;
        }
        value
    }

    pub fn clouds(u: f32, v: f32, eddy: f32) -> Vec3 {
        // An anticyclone winds the surrounding zonal jets around its central eye.
        let x = ((u - 0.315 + 0.5).rem_euclid(1.0) - 0.5) * 13.0;
        let y = (v - 0.415) * 19.0;
        let r2 = x * x + y * y;
        let (s, c) = (6.0 * (-r2 * 0.82).exp()).sin_cos();
        let lat = v + (s * x + (c - 1.0) * y) / 19.0 + eddy * 0.065;
        let grain = turbulence(u * 2.0 + eddy * 0.15, lat * 4.0);
        let p = TAU * (lat + grain * 0.016);
        let belt = (p * 8.0).sin() * 0.32
            + (p * 17.0).sin() * 0.13
            + (p * 47.0).cos() * 0.07
            + grain * 0.52;
        let cool = Vec3::new(0.015, 0.075, 0.16).lerp(
            Vec3::new(0.12, 0.56, 0.64),
            (belt * 3.0 + 1.13).clamp(0.0, 1.0),
        );
        let warm = Vec3::new(0.88, 0.25, 0.045).lerp(
            Vec3::new(1.0, 0.92, 0.76),
            (belt * 4.0 - 0.32).clamp(0.0, 1.0),
        );
        cool.lerp(warm, (belt * 6.0 + 0.53).clamp(0.0, 1.0))
            .lerp(Vec3::new(1.0, 0.21, 0.035), (-r2 * 5.5).exp())
            * (0.85 + grain)
    }

    /// Volcanic crust, glowing fissures, cutout dust and translucent ice rings.
    #[cfg(feature = "pbr")]
    pub fn pbr(
        device: &w::Device,
        queue: &w::Queue,
        gallery: &mut GalleryScene,
    ) -> Result<vela::texture::MaterialTable> {
        use vela::texture::{AlphaMode, MaterialTable, PbrMaterial, pack_orm};
        let area = SIDE * SIDE;
        let mut color = vec![[0u8; 4]; 4 * area];
        let mut data = vec![[0u8; 4]; 2 * area];
        let mut ao = Vec::with_capacity(area);
        let mut rough = Vec::with_capacity(area);
        let mut metal = Vec::with_capacity(area);
        for i in 0..area {
            let u = (i % SIDE) as f32 / SIDE as f32;
            let v = (i / SIDE) as f32 / SIDE as f32;
            let height = turbulence(u * 2., v);
            let lava = (1. - height.abs() * 22.).max(0.);
            let grain = (height * 220. + 95.) as u8;
            color[i] = [
                grain,
                grain.saturating_add(28),
                grain.saturating_add(72),
                255,
            ];
            color[area + i] = [
                255,
                233,
                205,
                (140. + 108. * (TAU * 9. * v).cos() + height * 120.) as u8,
            ];
            color[2 * area + i] = [
                (lava * 255.) as u8,
                (lava * 138.) as u8,
                (lava * 58.) as u8,
                255,
            ];
            // The dark side of the sky sphere is lit by emission, not the sun.
            let ribbon = v - 0.51 + (u * TAU).sin() * 0.105 + height * 0.24;
            let dust = (-ribbon.abs() * 12.).exp() * (0.48 + height).max(0.);
            let star = noise(u * SIDE as f32, v * SIDE as f32, SIDE as i32);
            let sparkle = ((star - 0.998) * 110000.).max(0.);
            color[3 * area + i] = [
                (8. + dust * 64. + sparkle) as u8,
                (12. + dust * 43. + sparkle) as u8,
                (28. + dust * 118. + sparkle) as u8,
                255,
            ];
            let slope = |h: f32| (128. + (height - h) * 850.) as u8;
            let step = 1. / SIDE as f32;
            data[i] = [
                slope(turbulence((u + step) * 2., v)),
                slope(turbulence(u * 2., v + step)),
                255,
                255,
            ];
            ao.push((240. - lava * 140.) as u8);
            rough.push((250. - grain as f32 * 0.9) as u8);
            metal.push(grain);
        }
        pack_orm(&mut data[area..], &ao, &rough, &metal)?;
        let upload = |pixels: &[[u8; 4]], format| {
            Texture::upload(
                device,
                queue,
                TextureLayout {
                    size: w::Extent3d {
                        width: SIDE as u32,
                        height: SIDE as u32,
                        depth_or_array_layers: (pixels.len() / area) as u32,
                    },
                    format,
                    mip_count: 1,
                },
                &[pixels.as_flattened()],
            )
        };
        let maps = upload(&color, w::TextureFormat::Rgba8UnormSrgb)?;
        let linear = upload(&data, w::TextureFormat::Rgba8Unorm)?;
        let ring = PbrMaterial {
            base_map: Some(1),
            alpha: AlphaMode::Mask(0.4),
            ..Default::default()
        };
        let mut table = MaterialTable::new(
            maps.clone(),
            [
                PbrMaterial {
                    base_map: Some(0),
                    normal_map: Some(0),
                    orm_map: Some(1),
                    emissive_map: Some(2),
                    ..Default::default()
                },
                ring,
                PbrMaterial {
                    alpha: AlphaMode::Blend,
                    opacity: 0.75,
                    ..ring
                },
                PbrMaterial {
                    emissive_map: Some(3),
                    ..Default::default()
                },
                PbrMaterial {
                    base_map: Some(0),
                    normal_map: Some(0),
                    ..Default::default()
                },
            ],
        );
        table.normal = Some(linear.clone());
        table.orm = Some(linear);
        table.emissive = Some(maps);
        if let Some(mesh) = gallery.scene.get_mut::<Mesh>(gallery.planet) {
            mesh.material_id = Some(0);
        }
        if let Some(mesh) = gallery.scene.get_mut::<Mesh>(gallery.sky) {
            mesh.material_id = Some(3);
        }
        for moon in &gallery.moons {
            if let Some(mesh) = gallery.scene.get_mut::<Mesh>(moon.id) {
                mesh.material_id = Some(4);
            }
        }
        for (i, &id) in gallery.rings.iter().enumerate() {
            if let Some(mesh) = gallery.scene.get_mut::<Mesh>(id) {
                mesh.material_id = Some(1 + (i % 2) as u32);
            }
        }
        Ok(table)
    }

    pub fn maps(device: &w::Device, queue: &w::Queue) -> Result<Texture> {
        let layout = TextureLayout {
            format: w::TextureFormat::Rgba8UnormSrgb,
            size: w::Extent3d {
                width: SIDE as u32,
                height: SIDE as u32,
                depth_or_array_layers: LAYERS as u32,
            },
            mip_count: SIDE.ilog2() + 1,
        };
        let area = SIDE * SIDE;
        let mut pixels = vec![Vec3::ZERO; area * LAYERS];
        for y in 0..SIDE {
            for x in 0..SIDE {
                let (u, v) = (
                    (x as f32 + 0.5) / SIDE as f32,
                    (y as f32 + 0.5) / SIDE as f32,
                );
                let i = y * SIDE + x;
                let eddy = turbulence(u * 2.0, v);
                let dust = turbulence(u + eddy * 0.18, v + eddy * 0.12);
                let cloud = clouds(u, v, eddy);
                pixels[i] = cloud;
                // Two alternate atmospheres share the flow field. Switching only
                // updates the planet's map ID, never the texture allocation.
                let frost = Vec3::new(0.022, 0.04, 0.25).lerp(Vec3::new(0.08, 0.84, 0.95), cloud.z);
                pixels[i + area * 3] = frost.lerp(Vec3::new(0.76, 0.87, 1.0), cloud.x * cloud.x);
                let ember =
                    Vec3::new(0.065, 0.008, 0.055).lerp(Vec3::new(0.94, 0.092, 0.014), cloud.x);
                pixels[i + area * 4] = ember.lerp(Vec3::new(1.0, 0.64, 0.18), cloud.y * cloud.y);
                pixels[i + area] = Vec3::splat((0.5 + dust * 1.7 + eddy * 0.8).clamp(0.05, 1.0));
                pixels[i + area * 2] = Vec3::new(0.5 + eddy, 0.5 + dust, 0.5 + eddy - dust);
            }
        }
        let mut levels = Vec::with_capacity(layout.mip_count as usize);
        for mip in 0..layout.mip_count {
            let side = SIDE >> mip;
            let mut bytes = Vec::with_capacity(pixels.len() * 4);
            for pixel in &pixels {
                let rgb = pixel.to_array().map(|c| {
                    let s = if c <= 0.0031308 {
                        c * 12.92
                    } else {
                        1.055 * c.powf(1.0 / 2.4) - 0.055
                    };
                    (s * 255.0).round() as u8
                });
                bytes.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
            }
            levels.push(bytes);
            for y in 0..LAYERS * (side / 2) {
                for x in 0..side / 2 {
                    let i = 2 * (y * side + x);
                    pixels[y * (side / 2) + x] =
                        (pixels[i] + pixels[i + 1] + pixels[i + side] + pixels[i + side + 1])
                            * 0.25;
                }
            }
            pixels.truncate(pixels.len() / 4);
        }
        Ok(Texture::upload(device, queue, layout, &levels)?)
    }
}
