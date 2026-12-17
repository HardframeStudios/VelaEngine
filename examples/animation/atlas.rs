//! Deterministic mission art: Earth, regolith and the visor, generated once.
use anyhow::Result;
use std::f32::consts::{PI, TAU};
use vela::{
    gpu::wgpu as w,
    prelude::*,
    texture::{MaterialTable, PbrMaterial, Texture, TextureLayout},
};

pub fn hash(mut n: u32) -> f32 {
    n = (n ^ (n >> 16)).wrapping_mul(0x7feb352d);
    n = (n ^ (n >> 15)).wrapping_mul(0x846ca68b);
    (n ^ (n >> 16)) as f32 / u32::MAX as f32
}
pub fn noise(x: f32, y: f32, period: i32) -> f32 {
    let smooth = |v: f32| v * v * (3. - 2. * v);
    let (a, b) = (x.floor(), y.floor());
    let (u, v) = (smooth(x - a), smooth(y - b));
    let sample =
        |i: i32, j: i32| hash(((i & (period - 1)) as u32) << 16 | (j & (period - 1)) as u32);
    let row = |j| sample(a as i32, j) * (1. - u) + sample(a as i32 + 1, j) * u;
    row(b as i32) * (1. - v) + row(b as i32 + 1) * v - 0.5
}
fn fractal(x: f32, y: f32) -> f32 {
    let mut value = 0.;
    let mut weight = 0.5;
    for i in 0..6 {
        let p = 8 << i;
        value += weight * noise(x * p as f32, y * p as f32, p);
        weight *= 0.58;
    }
    value
}
fn earth(u: f32, v: f32) -> Vec3 {
    // Match sphere_geometry's longitude and polar angle. The terminator and
    // Rayleigh limb are baked for the tracking camera, not a second scene sun.
    let (s, c) = (TAU * u).sin_cos();
    let (r, y) = (PI * v).sin_cos();
    let n = Vec3::new(-r * c, y, r * s);
    let (x, y) = (n.x, n.y);
    let f = fractal(x * 0.61, y * 0.7);
    let (a, b) = (x + f * 0.35, y + 0.22 * f);
    let continent =
        |cx: f32, cy: f32, rx: f32, ry: f32| ((a - cx) / rx).powi(2) + ((b - cy) / ry).powi(2) < 1.;
    let land = continent(-0.26, 0.19, 0.42, 0.27)
        || continent(-0.11, -0.12, 0.23, 0.52)
        || continent(0.5, 0.58, 0.87, 0.26)
        || continent(0.31, 0.29, 0.22, 0.18)
        || continent(0.66, 0.2, 0.13, 0.28);
    let ground = if land {
        Vec3::new(0.33, 0.43, 0.42) + Vec3::splat(f * 0.4)
    } else {
        Vec3::new(0.025, 0.24, 0.57) + Vec3::splat(f * 0.18)
    };
    let angle = 4.6 * (-6. * ((x - 0.46).powi(2) + (y + 0.41).powi(2))).exp();
    let (sin, cos) = angle.sin_cos();
    let wx = (x - 0.46) * cos - (y + 0.41) * sin;
    let wy = (x - 0.46) * sin + (y + 0.41) * cos;
    let cloud = (fractal(wx * 1.3 + f * 0.17, wy * 2.7 + f * 0.32) * 3.6
        + 0.19
        + ((y.abs() - 0.76) * 6.).max(0.))
    .clamp(0., 1.);
    let light = (n.dot(Vec3::new(0.79, 0.55, 0.26)) * 1.6 + 0.11)
        .clamp(0., 1.)
        .sqrt();
    let rim = (1. - n.z.max(0.)).powi(4);
    ground.lerp(Vec3::new(0.91, 0.97, 1.), cloud) * light
        + Vec3::new(0.21, 0.69, 1.) * rim * (0.35 + light)
        + Vec3::new(0.014, 0.044, 0.105)
}
pub fn maps(device: &w::Device, queue: &w::Queue) -> Result<MaterialTable> {
    const N: usize = 512;
    let area = N * N;
    let mut pixels = vec![[0_u8; 4]; 3 * area];
    let rgba = |color: Vec3| (color * 255.).extend(255.).to_array().map(|c| c as u8);
    for y in 0..N {
        for x in 0..N {
            let i = y * N + x;
            let u = (x as f32 + 0.5) / N as f32;
            let v = (y as f32 + 0.5) / N as f32;
            pixels[i] = rgba(earth(u, v));
            let grit = hash(i as u32) - 0.5;
            let t = 0.67 + fractal(u, v) * 0.77 + grit * 0.36;
            pixels[area + i] = rgba(Vec3::new(0.94, 0.95, 1.) * t);
            // Reflected ground, ridgeline and black sky on the gold sunshade.
            let horizon = 0.49 + 0.04 * (u * TAU * 2.).sin() + 0.05 * fractal(u * 2., 0.5);
            let copper = Vec3::new(1., 0.53, 0.094);
            let tint = if v > horizon {
                copper * (0.96 - (v - horizon) * 1.75)
            } else {
                Vec3::new(0.21, 0.065, 0.018) + copper * (0.5 - v).powi(2) * 2.
            };
            pixels[2 * area + i] =
                rgba(tint + Vec3::new(1., 0.86, 0.45) * (-100. * (v - horizon).abs()).exp());
        }
    }
    let mut levels = Vec::with_capacity(N.ilog2() as usize + 1);
    levels.push(pixels);
    for level in 1..=N.ilog2() {
        let side = N >> level;
        let src = &levels[level as usize - 1];
        let mut dst = Vec::with_capacity(side * side * 3);
        for y in 0..side * 3 {
            for x in 0..side {
                let i = 2 * (2 * y * side + x);
                dst.push(std::array::from_fn(|k| {
                    ([i, i + 1, i + 2 * side, i + 2 * side + 1]
                        .iter()
                        .map(|&j| u16::from(src[j][k]))
                        .sum::<u16>()
                        / 4) as u8
                }));
            }
        }
        levels.push(dst);
    }
    let data: Vec<_> = levels.iter().map(|l| l.as_flattened()).collect();
    let maps = Texture::upload(
        device,
        queue,
        TextureLayout {
            size: w::Extent3d {
                width: N as u32,
                height: N as u32,
                depth_or_array_layers: 3,
            },
            format: w::TextureFormat::Rgba8UnormSrgb,
            mip_count: data.len() as u32,
        },
        &data,
    )?;
    let mut table = MaterialTable::new(
        maps.clone(),
        [
            PbrMaterial {
                emissive_map: Some(0),
                ..Default::default()
            },
            PbrMaterial {
                base_map: Some(1),
                ..Default::default()
            },
            PbrMaterial {
                base_map: Some(2),
                emissive_map: Some(2),
                ..Default::default()
            },
        ],
    );
    table.emissive = Some(maps);
    Ok(table)
}
