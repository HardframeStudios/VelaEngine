//! `rcp_nr_f32`: accuracy, special values, and cost against a plain IEEE division.
use crate::{Rng, bench};
use glam::Vec3;
use std::error::Error;
use std::hint::black_box;
use vela::simd::{self, BoundingSphere, rcp_nr_f32};

fn ulps(a: f32, b: f32) -> u32 {
    (a.to_bits() as i64 - b.to_bits() as i64).unsigned_abs() as u32
}

/// `merge_spheres` with `1.0 / l` in place of `rcp_nr_f32(l)` (proposed fix).
pub fn merge_div(a: BoundingSphere, b: BoundingSphere) -> BoundingSphere {
    let (big, small) = if a.radius >= b.radius { (a, b) } else { (b, a) };
    let c1 = big.center_vec();
    let d = small.center_vec() - c1;
    let l2 = d.length_squared();
    let dr = big.radius - small.radius;
    if l2 <= dr * dr {
        return big;
    }
    let l = l2.sqrt();
    let new_r = 0.5 * (l + big.radius + small.radius) * (1.0 + 4.0 * f32::EPSILON);
    let t = (l + small.radius - big.radius) * (0.5 / l);
    BoundingSphere::new(c1 + d * t, new_r)
}

pub fn run() -> Result<(), Box<dyn Error>> {
    println!("\n== rcp_nr_f32 ==");
    for d in [
        0.0f32,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        1.0e-40,
        -1.0e-40,
        f32::MIN_POSITIVE,
        3.0e38,
        f32::MAX,
        1.0,
        3.0,
    ] {
        println!(
            "  d = {d:>12e}: rcp_nr {:>14e}   1/d {:>14e}",
            rcp_nr_f32(d),
            1.0 / d
        );
    }
    let (mut worst, mut sum, mut exact) = (0u32, 0u64, 0u64);
    let mut hist = [0u64; 8];
    let lo = 1.0f32.to_bits();
    let hi = 2.0f32.to_bits();
    for b in lo..hi {
        let d = f32::from_bits(b);
        let u = ulps(rcp_nr_f32(d), 1.0 / d);
        worst = worst.max(u);
        sum += u64::from(u);
        exact += u64::from(u == 0);
        hist[(u as usize).min(7)] += 1;
    }
    let n = u64::from(hi - lo);
    println!(
        "  all 2^23 mantissas in [1,2): max {worst} ulp, mean {:.3} ulp, correctly rounded {:.1}%; histogram 0..7+ {:?}",
        sum as f64 / n as f64,
        100.0 * exact as f64 / n as f64,
        hist
    );

    // Latency: a dependent chain (each reciprocal feeds the next).
    let lat_rcp = bench(1_000, 41, 100_000, || {
        let mut x = black_box(1.25f32);
        for _ in 0..16 {
            x = rcp_nr_f32(x + 0.75);
        }
        x
    });
    let lat_div = bench(1_000, 41, 100_000, || {
        let mut x = black_box(1.25f32);
        for _ in 0..16 {
            x = 1.0 / (x + 0.75);
        }
        x
    });
    println!(
        "  latency, 16-deep chain: rcp_nr {lat_rcp}\n                          1/d    {lat_div}"
    );
    // Throughput: independent values in a loop (what callers that map arrays get).
    let mut rng = Rng(11);
    let mut src = Vec::with_capacity(4096);
    for _ in 0..4096 {
        src.push(rng.range(0.01, 100.0));
    }
    let mut dst = vec![0f32; 4096];
    let thr_rcp = bench(200, 41, 20, || {
        for (o, &d) in dst.iter_mut().zip(&src) {
            *o = rcp_nr_f32(d);
        }
        dst[black_box(17)]
    });
    let thr_div = bench(200, 41, 20, || {
        for (o, &d) in dst.iter_mut().zip(&src) {
            *o = 1.0 / d;
        }
        dst[black_box(17)]
    });
    println!(
        "  throughput, 4096 values: rcp_nr {thr_rcp}\n                           1/d    {thr_div}"
    );

    // merge_spheres as used by the DAG/cluster builders, rcp vs division.
    let mut sph = Vec::with_capacity(4096);
    for _ in 0..4096 {
        sph.push(BoundingSphere {
            center: [
                rng.range(-10.0, 10.0),
                rng.range(-10.0, 10.0),
                rng.range(-10.0, 10.0),
            ],
            radius: rng.range(0.1, 3.0),
        });
    }
    let m_rcp = bench(200, 41, 10, || {
        let mut acc = sph[0];
        for &s in &sph[1..] {
            acc = simd::merge_spheres(
                BoundingSphere {
                    radius: acc.radius * 0.5,
                    ..acc
                },
                s,
            );
        }
        acc.radius
    });
    let m_div = bench(200, 41, 10, || {
        let mut acc = sph[0];
        for &s in &sph[1..] {
            acc = merge_div(
                BoundingSphere {
                    radius: acc.radius * 0.5,
                    ..acc
                },
                s,
            );
        }
        acc.radius
    });
    println!("  merge_spheres chain ×4095: rcp {m_rcp}\n                             div {m_div}");
    let nrm: Vec<Vec3> = (0..4096)
        .map(|_| {
            Vec3::new(
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
            )
            .normalize_or(Vec3::Y)
        })
        .collect();
    let enc = bench(200, 41, 10, || {
        let mut acc = 0u32;
        for &n in &nrm {
            acc ^= simd::oct_encode_snorm16x2(n);
        }
        acc
    });
    println!("  oct_encode_snorm16x2 ×4096: {enc}");
    Ok(())
}
