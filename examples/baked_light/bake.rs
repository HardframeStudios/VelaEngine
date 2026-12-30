//! A bake small enough for start-up: a courtyard of boxes, the sky and the sun with one
//! bounce, traced from every vertex and every texel of the floor.
use anyhow::{Context, Result};
use std::sync::Arc;
use vela::{
    asset::light::{
        AssetLight, BakedSurface, LightContent, LightEncoding, LightLayer, LightMap, LightStream,
        pack_rgb9e5,
    },
    prelude::*,
    workers,
};

/// Texels along a side of the floor, and its metres.
pub const MAP: u32 = 256;
pub const FLOOR: f32 = 14.;
/// Side of a cell in metres and rays from each vertex, for the courtyard.
pub const COURTYARD: Detail = Detail {
    cell: 0.25,
    rays: 96,
};

/// How finely a scene is baked.
#[derive(Clone, Copy)]
pub struct Detail {
    pub cell: f32,
    pub rays: u32,
}

pub struct Block {
    pub center: Vec3,
    pub half: Vec3,
    pub color: Vec3,
    pub metal: bool,
}

/// What lights a layer. The live sun and sky of the example take the same numbers.
#[derive(Clone, Copy, Default)]
pub struct Sky {
    pub sun_from: Vec3,
    pub sun: Vec3,
    pub sky: Vec3,
    /// Lamps under the roof.
    pub lamps: Vec3,
}

pub const LAMPS: [Vec3; 3] = [
    Vec3::new(-4., 2.6, -3.6),
    Vec3::new(0., 2.6, -3.6),
    Vec3::new(4., 2.6, -3.6),
];
pub const DAY: Sky = Sky {
    sun_from: Vec3::new(3., 7., 4.),
    sun: Vec3::new(4.6, 4.2, 3.6),
    sky: Vec3::new(0.32, 0.46, 0.72),
    lamps: Vec3::ZERO,
};
pub const DUSK: Sky = Sky {
    sun_from: Vec3::new(-7., 2.2, 4.),
    sun: Vec3::new(3.6, 1.35, 0.42),
    sky: Vec3::new(0.12, 0.1, 0.2),
    lamps: Vec3::ZERO,
};
pub const NIGHT_LAMPS: Sky = Sky {
    sun_from: Vec3::Y,
    sun: Vec3::ZERO,
    sky: Vec3::ZERO,
    lamps: Vec3::new(9., 5.4, 2.2),
};

pub fn courtyard() -> Vec<Block> {
    let block = |center: [f32; 3], size: [f32; 3], color: [f32; 3]| Block {
        center: center.into(),
        half: Vec3::from(size) / 2.,
        color: color.into(),
        metal: false,
    };
    let mut blocks = Vec::with_capacity(16);
    let (stone, brick) = ([0.72, 0.68, 0.6], [0.55, 0.22, 0.14]);
    blocks.extend([
        block([0., 1.8, -5.6], [14., 3.6, 0.4], brick),
        block([-6.8, 1.8, -1.], [0.4, 3.6, 9.6], stone),
        block([0., 3.4, -4.], [13.2, 0.3, 3.2], stone),
        block([1.6, 0.5, 0.9], [1.2, 1., 1.2], [0.2, 0.42, 0.5]),
        block([-2.6, 0.3, 2.], [2.4, 0.6, 0.8], [0.5, 0.36, 0.2]),
    ]);
    blocks.extend((0..5).map(|i| {
        let x = i as f32 * 3.2 - 6.4;
        block([x, 1.62, -2.7], [0.42, 3.24, 0.42], stone)
    }));
    blocks.push(Block {
        metal: true,
        ..block([4.6, 0.9, 0.4], [0.9, 1.8, 0.9], [0.95, 0.72, 0.4])
    });
    blocks
}

/// A box of cells about `cell` wide, around its center.
pub fn cells(half: Vec3, cell: f32) -> Result<Geometry> {
    let faces = [Vec3::X, Vec3::Y, Vec3::Z].map(|n| [n, -n]);
    let count = |length: f32| ((2. * length / cell).ceil() as u32).max(1);
    let mut vertices = Vec::with_capacity(4096);
    let mut indices = Vec::with_capacity(16384);
    for n in faces.into_iter().flatten() {
        let u = Vec3::new(n.y.abs(), n.z.abs(), n.x.abs());
        let v = n.cross(u);
        let (nu, nv) = (count(u.dot(half)), count(v.abs().dot(half)));
        let first = vertices.len() as u32;
        for j in 0..=nv {
            for i in 0..=nu {
                let at = |i: u32, n: u32| 2. * i as f32 / n as f32 - 1.;
                let p = (n + u * at(i, nu) + v * at(j, nv)) * half;
                vertices.push(Vertex::new(p, n));
            }
        }
        for j in 0..nv {
            for i in 0..nu {
                let a = first + j * (nu + 1) + i;
                let b = a + nu + 1;
                indices.extend([a, a + 1, b + 1, a, b + 1, b]);
            }
        }
    }
    Ok(Geometry::new(vertices, indices)?)
}

/// The floor: two triangles, their light in a map.
pub fn floor() -> Result<Geometry> {
    let h = FLOOR / 2.;
    let corners = [[0u16, 0u16], [1, 0], [1, 1], [0, 1]];
    let mut vertices = Vec::with_capacity(4);
    vertices.extend(corners.map(|[u, v]| {
        let at = |c: u16| (2. * f32::from(c) - 1.) * h;
        Vertex::new(Vec3::new(at(u), 0., at(v)), Vec3::Y)
    }));
    let uvs = corners.map(|uv| uv.map(|c| c * u16::MAX)).to_vec();
    Ok(Geometry::new(vertices, vec![0, 2, 1, 0, 3, 2])?.with_light_uvs(uvs)?)
}

/// Distance to the nearest block and its number, the floor being one more.
pub fn hit(blocks: &[Block], from: Vec3, to: Vec3, max: f32) -> Option<(f32, usize)> {
    let inverse = to.recip();
    let mut nearest = None;
    let mut best = max;
    let ground = -from.y * inverse.y;
    if ground > 1e-3 && ground < best {
        let p = from + to * ground;
        if p.x.abs().max(p.z.abs()) < FLOOR / 2. {
            (best, nearest) = (ground, Some(blocks.len()));
        }
    }
    for (i, block) in blocks.iter().enumerate() {
        let (a, b) = (
            (block.center - block.half - from) * inverse,
            (block.center + block.half - from) * inverse,
        );
        let (near, far) = (a.min(b).max_element(), a.max(b).min_element());
        if near > 1e-3 && near <= far && near < best {
            (best, nearest) = (near, Some(i));
        }
    }
    nearest.map(|i| (best, i))
}

/// What a white matte surface sends out under the sun and the lamps alone.
pub fn direct(blocks: &[Block], p: Vec3, n: Vec3, sky: &Sky) -> Vec3 {
    let mut light = Vec3::ZERO;
    let sun = sky.sun_from.normalize();
    if n.dot(sun) > 0. && sky.sun != Vec3::ZERO && hit(blocks, p, sun, f32::MAX).is_none() {
        light += sky.sun * n.dot(sun);
    }
    if sky.lamps != Vec3::ZERO {
        for lamp in LAMPS {
            let (to, d) = (lamp - p).normalize_and_length();
            if n.dot(to) > 0. && hit(blocks, p, to, d).is_none() {
                light += sky.lamps * n.dot(to) / (d * d + 0.01);
            }
        }
    }
    light / std::f32::consts::PI
}

/// The light at `p`, with that of the sky and one bounce.
pub fn gather(blocks: &[Block], p: Vec3, n: Vec3, sky: &Sky, rays: u32) -> Vec3 {
    let p = p + n * 2e-3;
    let (a, b) = n.any_orthonormal_pair();
    let mut around = Vec3::ZERO;
    for i in 0..rays {
        // Cosine-weighted, on a spiral.
        let share = (i as f32 + 0.5) / rays as f32;
        let (sin, cos) = (i as f32 * 2.399_963).sin_cos();
        let ray = (a * cos + b * sin) * share.sqrt() + n * (1. - share).sqrt();
        around += match hit(blocks, p, ray, f32::MAX) {
            None => sky.sky,
            Some((d, i)) => {
                let q = p + ray * d;
                let (color, m) = blocks.get(i).map_or((GROUND, Vec3::Y), |block| {
                    let local = (q - block.center) / block.half;
                    let axis = local.abs().cmpge(Vec3::splat(local.abs().max_element()));
                    let m = Vec3::select(axis, local.signum(), Vec3::ZERO).normalize();
                    (block.color, m)
                });
                color * direct(blocks, q + m * 2e-3, m, sky)
            }
        };
    }
    direct(blocks, p, n, sky) + around / rays as f32
}

pub const GROUND: Vec3 = Vec3::new(0.46, 0.44, 0.4);

pub struct Bake {
    pub light: Arc<AssetLight>,
    /// Texels of the floor by layer, as `Rgba16Float`.
    pub maps: Vec<Vec<u8>>,
}

pub fn bake(blocks: &[Block], geometries: &[Geometry], rays: u32) -> Result<Bake> {
    let layers = [
        (
            "day",
            LightContent(LightContent::SUN.0 | LightContent::SKY.0),
            DAY,
        ),
        (
            "dusk",
            LightContent(LightContent::SUN.0 | LightContent::SKY.0),
            DUSK,
        ),
        ("lamps", LightContent::LOCAL, NIGHT_LAMPS),
    ];
    let mut light = AssetLight::default();
    light
        .layers
        .extend(layers.iter().map(|&(name, contains, _)| LightLayer {
            name: name.into(),
            contains,
            map: Some(LightMap {
                file: format!("floor-{name}"),
                size: MAP,
                encoding: LightEncoding::Linear,
            }),
        }));
    let trace = |count: usize, sky: Sky, at: &(dyn Fn(usize) -> (Vec3, Vec3) + Sync)| {
        workers::parallel_map(count, workers::cpu_count(), |i| {
            let (p, n) = at(i);
            gather(blocks, p, n, &sky, rays)
        })
    };
    for (block, geometry) in blocks.iter().zip(geometries) {
        let vertices = geometry.vertices();
        let mut planes = Vec::with_capacity(layers.len());
        for (.., sky) in layers {
            let light = trace(vertices.len(), sky, &|i| {
                let v = &vertices[i];
                (block.center + Vec3::from(v.position), v.normal.into())
            });
            let words: Vec<u32> = light.iter().map(|l| pack_rgb9e5(l.to_array())).collect();
            planes.push(Some(words.into()));
        }
        light.streams.push(LightStream {
            geometry: light.streams.len() as u32 + 1,
            planes,
        });
    }
    let mut maps = Vec::with_capacity(layers.len());
    for (.., sky) in layers {
        let light = trace((MAP * MAP) as usize, sky, &|i| {
            let at = |t: u32| ((t as f32 + 0.5) / MAP as f32 - 0.5) * FLOOR;
            let i = i as u32;
            (Vec3::new(at(i % MAP), 0., at(i / MAP)), Vec3::Y)
        });
        let mut texels = Vec::with_capacity(light.len() * 8);
        for l in light {
            let rgba = l.extend(1.).to_array().map(vela::simd::f32_to_f16);
            texels.extend(rgba.iter().flat_map(|half| half.to_le_bytes()));
        }
        maps.push(texels);
    }
    let light = Arc::new(light);
    Ok(Bake { light, maps })
}

/// The light of block `i`, and of the floor behind the last.
pub fn surface(blocks: usize, i: usize) -> Result<BakedSurface> {
    Ok(if i < blocks {
        let stream = u32::try_from(i + 1).context("too many blocks")?;
        BakedSurface::Vertices { stream }
    } else {
        BakedSurface::Maps {
            rect: [0., 0., 1., 1.],
            texels_per_metre: MAP as f32 / FLOOR,
        }
    })
}
