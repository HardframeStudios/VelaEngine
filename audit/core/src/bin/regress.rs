//! Status of the prior core items, plus graph limits.
use audit_core::{Res, Rng, quantiles, us};
use std::time::Instant;
use vela::{
    prelude::*,
    simd::{self, Boxes, Level},
};

fn main() -> Res {
    println!("load {}", audit_core::load());
    let mut r = Rng(1);
    let planes = [
        Vec4::new(1., 0., 0., 20.),
        Vec4::new(-1., 0., 0., 20.),
        Vec4::new(0., 1., 0., 20.),
        Vec4::new(0., -1., 0., 20.),
        Vec4::new(0., 0., 1., 20.),
        Vec4::new(0., 0., -1., 20.),
    ];
    println!("-- S-1: fixed cost of the kernels, ns per call");
    for n in [0usize, 8, 64, 512] {
        let s: Vec<Vec<f32>> = (0..6)
            .map(|k| {
                (0..n)
                    .map(|_| if k < 3 { r.range(-50., 50.) } else { r.unit() })
                    .collect()
            })
            .collect();
        let b = Boxes {
            cx: &s[0],
            cy: &s[1],
            cz: &s[2],
            hx: &s[3],
            hy: &s[4],
            hz: &s[5],
        };
        let mut bits = Vec::with_capacity(16);
        let mut out = Vec::with_capacity(3);
        for l in [Level::Scalar, Level::Sse2, Level::Avx2] {
            let mut t = Vec::with_capacity(61);
            for _ in 0..61 {
                let at = Instant::now();
                for _ in 0..2000 {
                    std::hint::black_box(simd::cull_boxes_with(
                        l,
                        std::hint::black_box(&planes),
                        b,
                        &mut bits,
                    ));
                }
                t.push(us(at) / 2.);
            }
            out.push(quantiles(&mut t)[1]);
        }
        println!(
            "n {n:>4}: scalar {:.1} | SSE2 {:.1} | AVX2 {:.1}",
            out[0], out[1], out[2]
        );
    }
    println!("-- S-2: pool split against one thread, paired");
    for n in [131_071usize, 131_072, 262_144, 1_048_576] {
        let s: Vec<Vec<f32>> = (0..6)
            .map(|k| {
                (0..n)
                    .map(|_| if k < 3 { r.range(-50., 50.) } else { r.unit() })
                    .collect()
            })
            .collect();
        let b = Boxes {
            cx: &s[0],
            cy: &s[1],
            cz: &s[2],
            hx: &s[3],
            hy: &s[4],
            hz: &s[5],
        };
        let (mut x, mut y) = (Vec::with_capacity(16384), Vec::with_capacity(16384));
        let (mut pool, mut one) = (Vec::with_capacity(101), Vec::with_capacity(101));
        for _ in 0..101 {
            let t = Instant::now();
            simd::cull_boxes(&planes, b, &mut x);
            pool.push(us(t));
            let t = Instant::now();
            simd::cull_boxes_with(simd::level(), &planes, b, &mut y);
            one.push(us(t));
        }
        let (p, o) = (quantiles(&mut pool), quantiles(&mut one));
        println!(
            "n {n:>8}: cull_boxes {:.1} us ({:.1}-{:.1}) | one thread {:.1} ({:.1}-{:.1}) | {:.2}x, same bits {}",
            p[1],
            p[0],
            p[2],
            o[1],
            o[0],
            o[2],
            o[1] / p[1],
            x == y
        );
    }
    let mut lost = 0;
    let n = 2_000_000;
    let mut worst = 0f64;
    for _ in 0..n {
        let c = Vec3::new(
            r.range(-4000., 4000.),
            r.range(-200., 200.),
            r.range(-4000., 4000.),
        );
        let d = Vec3::new(r.range(-3., 3.), r.range(-3., 3.), r.range(-3., 3.));
        let (a, b) = (
            simd::BoundingSphere::new(c, r.range(0.1, 3.)),
            simd::BoundingSphere::new(c + d, r.range(0.1, 3.)),
        );
        let m = simd::merge_spheres(a, b);
        for s in [a, b] {
            let dist = (glam::DVec3::from(s.center.map(f64::from))
                - glam::DVec3::from(m.center.map(f64::from)))
            .length();
            let out = dist + f64::from(s.radius) - f64::from(m.radius);
            if out > 0. {
                lost += 1;
                worst = worst.max(out);
            }
        }
    }
    println!(
        "-- S-5: merge_spheres unions that miss an input: {lost} of {n} (worst {worst:.1e} m)"
    );
    println!(
        "-- S-6: f32_to_f16_ceil(65505.0) = {:#x} (decodes to 65504)",
        simd::f32_to_f16_ceil(65505.)
    );

    println!("-- graph limits");
    let mut scene = Scene::new();
    let t = Instant::now();
    let root = scene.add("root").id();
    let mut tail = root;
    for _ in 0..1_000_000 {
        tail = scene.child(tail, "")?.at(0., 0., 1e-3).id();
    }
    println!("chain of 1e6 children built in {:.0} ms", us(t) / 1e3);
    scene.update_world();
    scene.transform_mut(root)?.position.x = 1.;
    let t = Instant::now();
    let n = scene.update_world();
    println!(
        "moving its root: {n} nodes in {:.1} ms, leaf at {:?}",
        us(t) / 1e3,
        scene.world_matrix(tail).map(|m| m.translation)
    );
    let other = scene.add("x").id();
    let t = Instant::now();
    scene.set_parent(other, Some(tail))?;
    println!(
        "set_parent under the leaf: {:.2} ms (walks every ancestor)",
        us(t) / 1e3
    );
    println!("cycle refused: {:?}", scene.set_parent(root, Some(tail)));
    let t = Instant::now();
    let gone = scene.remove(root)?;
    println!(
        "remove(root): {gone} nodes in {:.1} ms, {} left",
        us(t) / 1e3,
        scene.len()
    );

    let mut scene = Scene::new();
    let first = scene.add("a").id();
    scene.graph.nodes[first.index()].generation = u32::MAX - 1;
    let last = Object {
        generation: u32::MAX - 1,
        ..first
    };
    scene.remove(last)?;
    let reused = scene.add("b").id();
    println!("slot {} generation {}", reused.slot, reused.generation);
    scene.remove(reused)?;
    let fresh = scene.add("c").id();
    println!(
        "after generation u32::MAX the slot retires: new slot {}, old handles alive: {} {}",
        fresh.slot,
        scene.contains(reused),
        scene.contains(last)
    );
    println!("load {}", audit_core::load());
    Ok(())
}
