//! Cull/transform kernels per dispatch level at garden-sized inputs, and the
//! scoped-thread split of `cull_boxes` / `cull_boxes_slabs` against one thread.
use crate::parity::frustum;
use crate::{Rng, bench};
use glam::{Affine3A, Quat, Vec3};
use std::error::Error;
use vela::simd::{self, BoxesMut, Level, Slabs4};

/// Garden-like layout: boxes scattered over 800 m × 800 m, 0.2–6 m in size.
pub fn scene(rng: &mut Rng, n: usize) -> crate::parity::Soa {
    let mut s = crate::parity::Soa {
        c: [(); 3].map(|_| Vec::with_capacity(n)),
        h: [(); 3].map(|_| Vec::with_capacity(n)),
    };
    for _ in 0..n {
        s.c[0].push(rng.range(-400.0, 400.0));
        s.c[1].push(rng.range(0.0, 20.0));
        s.c[2].push(rng.range(-400.0, 400.0));
        for h in &mut s.h {
            h.push(rng.range(0.1, 3.0));
        }
    }
    s
}

pub fn slabs() -> Slabs4 {
    let rows = [Vec3::X, Vec3::Y, Vec3::Z]
        .map(|r| Quat::from_rotation_x(-0.9) * Quat::from_rotation_y(0.6) * r);
    Slabs4 {
        rows,
        abs: rows.map(Vec3::abs),
        min: [
            [-8.0, -30.0, -90.0, -260.0],
            [-8.0, -30.0, -90.0, -260.0],
            [-400.0; 4],
        ],
        max: [
            [8.0, 30.0, 90.0, 260.0],
            [8.0, 30.0, 90.0, 260.0],
            [400.0; 4],
        ],
        active: 0b1111,
    }
}

pub fn run() -> Result<(), Box<dyn Error>> {
    println!("\n== kernels per level (ns per call; garden scene 56,518 meshes) ==");
    let mut rng = Rng(0xABCD);
    let planes = frustum(Vec3::new(0.0, 6.0, 0.0), Vec3::new(30.0, 2.0, 40.0));
    let sl = slabs();
    let world = Affine3A::from_scale_rotation_translation(
        Vec3::splat(1.3),
        Quat::from_rotation_y(0.7),
        Vec3::new(12.0, 0.0, -5.0),
    );
    let mut bits = Vec::with_capacity(1 << 15);
    let mut sb: [Vec<u64>; 4] = [(); 4].map(|_| Vec::with_capacity(1 << 15));
    for n in [64usize, 1_024, 16_384, 56_518] {
        let soa = scene(&mut rng, n);
        let b = soa.boxes();
        let mut out = crate::parity::Soa {
            c: [(); 3].map(|_| vec![0.0; n]),
            h: [(); 3].map(|_| vec![0.0; n]),
        };
        let reps = (1 << 16) / n.max(1) + 1;
        for lvl in [Level::Scalar, Level::Sse2, Level::Avx2] {
            if !lvl.available() {
                continue;
            }
            let bx = bench(50, 41, reps, || {
                simd::cull_boxes_with(lvl, &planes, b, &mut bits)
            });
            let sp = bench(50, 41, reps, || {
                simd::cull_spheres_with(
                    lvl,
                    &planes,
                    (&soa.c[0], &soa.c[1], &soa.c[2], &soa.h[0]),
                    &mut bits,
                )
            });
            let sl_t = bench(50, 41, reps, || {
                simd::cull_boxes_slabs_with(lvl, &sl, b, &mut sb)
            });
            let tf = bench(50, 41, reps, || {
                let [ocx, ocy, ocz] = &mut out.c;
                let [ohx, ohy, ohz] = &mut out.h;
                simd::transform_boxes_with(
                    lvl,
                    &world,
                    b,
                    BoxesMut {
                        cx: ocx,
                        cy: ocy,
                        cz: ocz,
                        hx: ohx,
                        hy: ohy,
                        hz: ohz,
                    },
                )
            });
            println!(
                "  n {n:>6} {:>8}: boxes {:>9.1} ({:.3}/box)  spheres {:>9.1}  slabs×4 {:>9.1}  transform {:>9.1}",
                lvl.name(),
                bx.med,
                bx.med / n as f64,
                sp.med,
                sl_t.med,
                tf.med
            );
        }
    }
    // Fixed cost per call: ClusterCull::run_bounded calls simd::cull_boxes once per visible clustered instance.
    for n in [0usize, 8, 16, 64, 128, 256, 512] {
        let soa = scene(&mut rng, n);
        let b = soa.boxes();
        let t = bench(2000, 61, 2000, || simd::cull_boxes(&planes, b, &mut bits));
        let local = bench(2000, 61, 2000, || {
            simd::transform_planes_to_local(&planes, &world)
        });
        println!(
            "  simd::cull_boxes n {n:>4}: {t}   (+ transform_planes_to_local {:.1} ns)",
            local.med
        );
    }
    for n in [0usize, 8, 64] {
        let soa = scene(&mut rng, n);
        let b = soa.boxes();
        for lvl in [Level::Scalar, Level::Sse2, Level::Avx2] {
            let t = bench(2000, 61, 2000, || {
                simd::cull_boxes_with(lvl, &planes, b, &mut bits)
            });
            let sl_t = bench(2000, 61, 2000, || {
                simd::cull_boxes_slabs_with(lvl, &sl, b, &mut sb)
            });
            let sp = bench(2000, 61, 2000, || {
                simd::cull_spheres_with(
                    lvl,
                    &planes,
                    (&soa.c[0], &soa.c[1], &soa.c[2], &soa.h[0]),
                    &mut bits,
                )
            });
            println!(
                "  fixed cost n {n:>3} {:>8}: boxes {:>7.1} ns  slabs {:>7.1} ns  spheres {:>7.1} ns",
                lvl.name(),
                t.med,
                sl_t.med,
                sp.med
            );
        }
    }
    // Load alignment: the table streams are plain Vec<f32> (16-byte aligned from malloc).
    for n in [16_384usize, 56_518] {
        let src = scene(&mut rng, n);
        let mut store: [Vec<f32>; 6] = [(); 6].map(|_| Vec::with_capacity(n + 32));
        for (a, st) in store.iter_mut().enumerate() {
            let from = if a < 3 { &src.c[a] } else { &src.h[a - 3] };
            st.resize(n + 32, 0.0);
            let base = st.as_ptr() as usize;
            let k = ((64 - base % 64) % 64) / 4;
            st[k..k + n].copy_from_slice(from);
            st[k + 16..k + 16 + n].copy_from_slice(from);
            let _ = k;
        }
        for (label, shift) in [("64B-aligned", 0usize), ("+16B", 4), ("+4B", 1)] {
            let views: Vec<&[f32]> = store
                .iter()
                .map(|st| {
                    let k = ((64 - st.as_ptr() as usize % 64) % 64) / 4 + shift;
                    &st[k..k + n]
                })
                .collect();
            let b = simd::Boxes {
                cx: views[0],
                cy: views[1],
                cz: views[2],
                hx: views[3],
                hy: views[4],
                hz: views[5],
            };
            let t = bench(50, 61, 8, || {
                simd::cull_boxes_with(Level::Avx2, &planes, b, &mut bits)
            });
            println!("  n {n:>6} AVX2 boxes, streams {label:>11}: {t}");
        }
    }
    let lv = bench(1000, 41, 10_000, simd::level);
    let ap = bench(10, 41, 100, || {
        std::thread::available_parallelism().map_or(1, |p| p.get())
    });
    println!("  simd::level(): {lv}\n  available_parallelism(): {ap}");
    Ok(())
}

pub fn run_thread() -> Result<(), Box<dyn Error>> {
    println!("\n== cull_boxes / cull_boxes_slabs: scoped threads (n >= 65,536) vs one thread ==");
    let mut rng = Rng(0x5EED);
    let planes = frustum(Vec3::new(0.0, 6.0, 0.0), Vec3::new(30.0, 2.0, 40.0));
    let sl = slabs();
    let lvl = simd::level();
    let mut bits = Vec::with_capacity(1 << 16);
    let mut one = Vec::with_capacity(1 << 16);
    let mut sb: [Vec<u64>; 4] = [(); 4].map(|_| Vec::with_capacity(1 << 16));
    let mut sb1: [Vec<u64>; 4] = [(); 4].map(|_| Vec::with_capacity(1 << 16));
    for n in [65_536usize, 131_072, 262_144, 524_288, 1_048_576, 4_194_304] {
        let soa = scene(&mut rng, n);
        let b = soa.boxes();
        let reps = (1 << 20) / n + 1;
        let t = bench(10, 41, reps, || simd::cull_boxes(&planes, b, &mut bits));
        let s = bench(10, 41, reps, || {
            simd::cull_boxes_with(lvl, &planes, b, &mut one)
        });
        let ts = bench(10, 41, reps, || simd::cull_boxes_slabs(&sl, b, &mut sb));
        let ss = bench(10, 41, reps, || {
            simd::cull_boxes_slabs_with(lvl, &sl, b, &mut sb1)
        });
        println!(
            "  n {n:>8}: boxes threaded {:>10.0} ns (p10 {:>9.0} p90 {:>9.0}) | 1 thread {:>10.0} (p10 {:>9.0} p90 {:>9.0}) | x{:.2}",
            t.med,
            t.p10,
            t.p90,
            s.med,
            s.p10,
            s.p90,
            s.med / t.med
        );
        println!(
            "            slabs threaded {:>10.0} ns (p10 {:>9.0} p90 {:>9.0}) | 1 thread {:>10.0} (p10 {:>9.0} p90 {:>9.0}) | x{:.2}",
            ts.med,
            ts.p10,
            ts.p90,
            ss.med,
            ss.p10,
            ss.p90,
            ss.med / ts.med
        );
        if bits != one || sb != sb1 {
            println!("  !! threaded output differs from single-thread output at n {n}");
        }
    }
    // Cost of one empty scoped spawn of 8 threads (the fixed overhead of the split).
    let spawn = bench(10, 41, 20, || {
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| 0u32);
            }
        })
    });
    println!("  empty scope + 8 spawns: {spawn}");
    Ok(())
}
