//! `epos14_extremals` / `compute_sphere_epos14`: the SSE2 "SIMD" loops against the
//! same algorithm written as the plain scalar tail loop (bit parity + time).
use crate::{Rng, bench};
use glam::Vec3;
use std::error::Error;
use vela::simd::{self, BoundingSphere, rcp_nr_f32};

/// The tail loop of `epos14_extremals`, run over every point.
pub fn epos14_scalar(points: &[[f32; 3]]) -> [usize; 14] {
    let mut min_v = [f32::INFINITY; 7];
    let mut max_v = [f32::NEG_INFINITY; 7];
    let mut min_i = [0usize; 7];
    let mut max_i = [0usize; 7];
    for (i, &[x, y, z]) in points.iter().enumerate() {
        let vals = [x, y, z, x + y + z, x + y - z, x - y + z, -x + y + z];
        for a in 0..7 {
            if vals[a] < min_v[a] {
                min_v[a] = vals[a];
                min_i[a] = i;
            }
            if vals[a] > max_v[a] {
                max_v[a] = vals[a];
                max_i[a] = i;
            }
        }
    }
    let mut out = [0usize; 14];
    for a in 0..7 {
        out[a * 2] = min_i[a];
        out[a * 2 + 1] = max_i[a];
    }
    out
}

/// `compute_sphere_epos14` with the scalar Ritter loop only.
pub fn sphere_scalar(points: &[[f32; 3]]) -> BoundingSphere {
    if points.is_empty() {
        return BoundingSphere::default();
    }
    if points.len() == 1 {
        return BoundingSphere {
            center: points[0],
            radius: 0.0,
        };
    }
    let ext = epos14_scalar(points);
    let mut best_a = Vec3::from(points[ext[0]]);
    let mut best_b = Vec3::from(points[ext[1]]);
    let mut best_d2 = best_a.distance_squared(best_b);
    for ia in 0..14 {
        let pa = Vec3::from(points[ext[ia]]);
        for ib in (ia + 1)..14 {
            let pb = Vec3::from(points[ext[ib]]);
            let d2 = pa.distance_squared(pb);
            if d2 > best_d2 {
                best_d2 = d2;
                best_a = pa;
                best_b = pb;
            }
        }
    }
    let mut center = best_a * 0.5 + best_b * 0.5;
    let mut radius = best_d2.sqrt() * 0.5;
    let mut radius_sq = radius * radius;
    for p in points {
        let delta = Vec3::from(*p) - center;
        let dist_sq = delta.length_squared();
        if dist_sq > radius_sq {
            let dist = dist_sq.sqrt();
            let new_r = (radius + dist) * 0.5;
            let step = (new_r - radius) * rcp_nr_f32(dist);
            center += delta * step;
            radius = new_r;
            radius_sq = new_r * new_r;
        }
    }
    let mut max_d2 = radius * radius;
    for p in points {
        let d2 = (Vec3::from(*p) - center).length_squared();
        if d2 > max_d2 {
            max_d2 = d2;
        }
    }
    BoundingSphere::new(center, max_d2.sqrt() * (1.0 + 4.0 * f32::EPSILON))
}

pub fn run() -> Result<(), Box<dyn Error>> {
    println!("\n== EPOS-14 + Ritter: SSE2 path vs plain scalar ==");
    let mut rng = Rng(0xE905);
    let mut mism = 0u64;
    let mut pts = Vec::with_capacity(1 << 17);
    for round in 0..2_000 {
        pts.clear();
        let n = round % 37 + if round % 3 == 0 { 1000 } else { 0 };
        for _ in 0..n {
            pts.push([
                rng.range(-3.0, 3.0),
                rng.range(-1.0, 1.0),
                rng.range(-2.0, 2.0),
            ]);
        }
        if round % 7 == 0 && !pts.is_empty() {
            let k = rng.below(pts.len());
            pts[k][1] = f32::NAN;
        }
        let a = simd::epos14_extremals(&pts);
        let b = epos14_scalar(&pts);
        let sa = simd::compute_sphere_epos14(&pts);
        let sb = sphere_scalar(&pts);
        let same_sphere = sa.center.map(f32::to_bits) == sb.center.map(f32::to_bits)
            && sa.radius.to_bits() == sb.radius.to_bits();
        mism += u64::from(a != b || !same_sphere);
    }
    println!(
        "  parity over 2000 point sets (0..36 and 1000..1036 points, some NaN): {mism} mismatches"
    );
    for n in [126usize, 384, 4_096, 65_536] {
        pts.clear();
        for _ in 0..n {
            pts.push([
                rng.range(-3.0, 3.0),
                rng.range(-1.0, 1.0),
                rng.range(-2.0, 2.0),
            ]);
        }
        let reps = (1 << 16) / n + 1;
        let e_simd = bench(100, 41, reps, || simd::epos14_extremals(&pts));
        let e_sc = bench(100, 41, reps, || epos14_scalar(&pts));
        let s_simd = bench(100, 41, reps, || simd::compute_sphere_epos14(&pts));
        let s_sc = bench(100, 41, reps, || sphere_scalar(&pts));
        println!(
            "  n {n:>6}: extremals SSE2 {:>10.1} ns  scalar {:>10.1} ns (x{:.2}) | sphere SSE2 {:>10.1}  scalar {:>10.1} (x{:.2})",
            e_simd.med,
            e_sc.med,
            e_simd.med / e_sc.med,
            s_simd.med,
            s_sc.med,
            s_simd.med / s_sc.med
        );
        println!(
            "           p10/p90: ext SSE2 {:.1}/{:.1} scalar {:.1}/{:.1}; sphere SSE2 {:.1}/{:.1} scalar {:.1}/{:.1}",
            e_simd.p10, e_simd.p90, e_sc.p10, e_sc.p90, s_simd.p10, s_simd.p90, s_sc.p10, s_sc.p90
        );
    }
    Ok(())
}
