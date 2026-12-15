//! Two alternating 12 m sections follow the periodic valley. Bake the small
//! plants and stones into material batches rather than one instance per stalk.
use super::{
    flora::{Cards, Layer, Shape, radial},
    world::{Rng, SIZE, height, trail_center},
};
use anyhow::Result;
use std::f32::consts::TAU;
use vela::prelude::*;

pub fn anchor(z0: f32, z: f32, offset: f32) -> Vec3 {
    let x = trail_center(z0 + z) + offset;
    Vec3::new(x, height(x, z0 + z), z)
}

/// Different lengths and elevations around one crown. The leaflets follow
/// an arched rachis and fold up as they narrow towards its tip.
pub fn bracken(rng: &mut Rng, root: Vec3, size: f32, fronds: &mut Shape, ribs: &mut Shape) {
    let phase = rng.f32() * TAU;
    for i in 0..10 {
        let d = radial(phase + 2.4 * i as f32);
        let side = d.cross(Vec3::Y);
        let length = size * rng.range(0.55, 1.05);
        let lift = rng.range(0.34, 0.94);
        let along = |t: f32| {
            root + (d * (0.25 * t + 0.75 * t * t)
                + Vec3::Y * (t * lift + 1.46 * t * (1. - t) - 0.04))
                * length
        };
        for k in 0..8 {
            let t = k as f32 / 8.;
            ribs.tube(
                along(t),
                along(t + 0.125),
                0.007 - t * 0.005,
                0.006 - t * 0.005,
                3,
            );
        }
        for k in 0..30 {
            let t = 0.20 + k as f32 * 0.026;
            let sign = if k % 2 == 0 { 1. } else { -1. };
            let span = (0.035 + 0.125 * (3.4 * t - 0.28).sin()) * length;
            let dir = side * sign + d * (0.19 + t * 0.56) + Vec3::Y * (0.54 - t * 0.83);
            fronds.blade(along(t), dir * span, 0.025 * length * (1.2 - t * 0.64));
        }
    }
}

/// Squared-off, fractured cobbles. Keep an irregular perimeter, including
/// below the surface so the stones sit in the bank even on steep slopes.
pub fn cobble(rock: &mut Shape, center: Vec3, radius: Vec3, phase: f32, sides: u32) {
    let first = rock.vertices.len() as u32;
    for (band, (h, width)) in [(-1.6, 0.76), (0.26, 1.), (0.82, 0.61)]
        .into_iter()
        .enumerate()
    {
        for i in 0..sides {
            let a = phase + TAU * i as f32 / sides as f32;
            let dir = radial(a);
            let rough = 0.115 * (a * 3. + phase + h).sin();
            let p = dir * (width + rough) + Vec3::Y * (h + 0.21 * dir.x + rough);
            let normal = (dir * width + Vec3::Y * h).normalize();
            rock.vertices.push(Vertex::new(center + p * radius, normal));
            if band != 0 {
                let a = first + (band as u32 - 1) * sides + i;
                let b = first + (band as u32 - 1) * sides + (i + 1) % sides;
                rock.indices
                    .extend([a, a + sides, b, b, a + sides, b + sides]);
            }
        }
    }
    let top = first + 3 * sides;
    rock.vertices
        .push(Vertex::new(center + Vec3::Y * radius.y, Vec3::Y));
    for i in 0..sides {
        rock.indices.extend([
            top,
            first + 2 * sides + (i + 1) % sides,
            first + 2 * sides + i,
        ]);
    }
}

pub fn section(index: u32) -> Result<[Mesh; 6]> {
    let z0 = index as f32 * SIZE;
    let mut rng = Rng(0xd0c73 + u64::from(index));
    let mut rock = Shape::new(54 * 45);
    let mut distant = Shape::new(54 * 20);
    let mut grit = Shape::new(510 * 20);
    let mut scree = Shape::new(102 * 12);
    let mut fronds = Shape::new(17 * 1800);
    let mut ribs = Shape::new(17 * 480);
    let mut coarse_ribs = Shape::new(17 * 60);
    let mut grass = Shape::new(125 * 72);
    let mut coarse_grass = Shape::new(125 * 12);
    let mut seeds = Shape::new(125 * 24);
    for i in 0..18 {
        let z = rng.range(0.4, SIZE - 0.4);
        let sign = if i % 2 == 0 { 1. } else { -1. };
        let width = rng.range(0.82, 2.43);
        let scale = rng.range(0.14, 0.51) * width.min(1.6) * if sign > 0. { 0.62 } else { 1. };
        for k in 0..3 {
            let size = scale * [1., 0.54, 0.29][k];
            let p = anchor(
                z0,
                z + rng.range(-0.49, 0.49),
                sign * width + rng.range(-0.2, 0.2),
            );
            let radius = Vec3::new(1.12, rng.range(0.44, 1.08), 0.96) * size;
            let phase = rng.f32() * TAU;
            cobble(&mut rock, p, radius, phase, 9);
            cobble(&mut distant, p, radius, phase, 4);
        }
    }
    for i in 0..510 {
        let z = rng.f32() * SIZE;
        let x = rng.range(-1.04, 1.04);
        let p = anchor(z0, z, x);
        let r = rng.range(0.013, 0.066) * (0.76 + x.abs());
        let radii = Vec3::new(1.2, rng.range(0.41, 0.76), 1.) * r;
        grit.dome(p, radii, 5, 3);
        if i % 5 == 0 {
            scree.dome(p, radii, 3, 3);
        }
    }
    for i in 0..17 {
        let sign = if i % 2 == 0 { 1. } else { -1. };
        let root = anchor(z0, rng.f32() * SIZE, sign * rng.range(1.12, 2.25));
        let size = rng.range(0.47, 0.97);
        bracken(&mut rng, root, size, &mut fronds, &mut ribs);
        for j in 0..10 {
            coarse_ribs.tube(
                root,
                root + (radial(j as f32 * 2.4) + Vec3::Y) * size * 0.53,
                0.012,
                0.003,
                3,
            );
        }
    }
    // Little colonies of seed heads on the sunny margin, not a continuous border.
    for i in 0..25 {
        let sign = if i % 2 == 0 { 1. } else { -1. };
        let z = rng.f32() * SIZE;
        let x = sign * rng.range(0.84, 1.84);
        for j in 0..5 {
            let p = anchor(z0, z + rng.range(-0.18, 0.18), x + rng.range(-0.14, 0.14));
            let d = radial(j as f32 * 2.4);
            let lean = d * rng.range(0.06, 0.26);
            let h = rng.range(0.35, 0.91);
            let a = p - Vec3::Y * 0.054;
            let b = p + Vec3::Y * h + lean;
            grass.tube(a, b, 0.0045, 0.002, 3);
            coarse_grass.tube(a, b, 0.005, 0.002, 3);
            for k in 0..12 {
                let t = k as f32 / 12.;
                let tip = Vec3::Y * 0.047 + radial(k as f32 * 2.4) * (0.027 - t * 0.023);
                seeds.leaf(b + (Vec3::Y + lean) * t * 0.12, tip, 0.009);
                grass.grass_blade(
                    a,
                    radial(k as f32 * 2.4) * rng.range(0.12, 0.34),
                    h * rng.range(0.18, 0.71),
                    0.008,
                );
            }
        }
    }
    let tier = |shape: Shape, far: Shape, color, detail| -> Result<Mesh> {
        Ok(shape
            .mesh(color, None)?
            .with_surface_detail(detail)
            .with_lod(Geometry::new(far.vertices, far.indices)?, 0.027)?
            .as_static())
    };
    let leaf = SurfaceDetail::Foliage;
    Ok([
        tier(
            rock,
            distant,
            [0.26, 0.221, 0.161],
            SurfaceDetail::WeatheredStone,
        )?,
        tier(grit, scree, [0.28, 0.212, 0.137], SurfaceDetail::Soil)?.with_shadows(false),
        fronds
            .card_mesh([0.128, 0.254, 0.036], Cards::Blade, Layer::Ground)?
            .with_surface_detail(leaf)
            .as_static(),
        tier(ribs, coarse_ribs, [0.184, 0.273, 0.044], leaf)?.with_shadows(false),
        tier(grass, coarse_grass, [0.19, 0.216, 0.039], leaf)?,
        seeds
            .card_mesh([0.66, 0.48, 0.185], Cards::Leaf, Layer::Ground)?
            .with_surface_detail(leaf)
            .with_shadows(false)
            .as_static(),
    ])
}
