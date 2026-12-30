//! Conservativeness in exact arithmetic: every f32 result is re-checked in f64 from the
//! same f32 inputs (products of two f32 are exact in f64; sums of a few are within 2^-50).
use crate::Rng;
use crate::parity::frustum;
use glam::{Affine3A, DVec3, Quat, Vec3, Vec4};
use std::error::Error;
use vela::simd::{self, BoundingSphere};

fn d64(p: Vec4, c: [f32; 3], ext: f64) -> f64 {
    f64::from(p.x) * f64::from(c[0])
        + f64::from(p.y) * f64::from(c[1])
        + f64::from(p.z) * f64::from(c[2])
        + f64::from(p.w)
        + ext
}

fn box_ext(p: Vec4, h: [f32; 3]) -> f64 {
    f64::from(p.x.abs()) * f64::from(h[0])
        + f64::from(p.y.abs()) * f64::from(h[1])
        + f64::from(p.z.abs()) * f64::from(h[2])
}

/// Boxes and spheres placed so that one plane's exact distance is within ±`band` of zero.
fn frustum_tests(rng: &mut Rng, eye_far: f32, band: f32) -> (u64, u64, f64, u64, u64) {
    let (mut n_box, mut false_box, mut worst_m) = (0u64, 0u64, 0f64);
    let (mut n_sph, mut false_sph) = (0u64, 0u64);
    for _ in 0..2_000 {
        let eye = Vec3::new(
            eye_far + rng.range(-5.0, 5.0),
            3.0,
            eye_far + rng.range(-5.0, 5.0),
        );
        let planes = frustum(
            eye,
            eye + Vec3::new(rng.range(-1.0, 1.0), -0.2, rng.range(-1.0, 1.0)),
        );
        let norm = planes.map(|p| {
            let l = p.truncate().length();
            if l > 0.0 { p / l } else { p }
        });
        for _ in 0..500 {
            let k = rng.below(4);
            let dir = Vec3::new(
                rng.range(-1.0, 1.0),
                rng.range(-0.5, 0.5),
                rng.range(-1.0, 1.0),
            );
            let mut c = eye + dir * rng.range(1.0, 400.0);
            let h = [
                rng.range(0.01, 2.0),
                rng.range(0.01, 2.0),
                rng.range(0.01, 2.0),
            ];
            // Move the center along plane k so the box touches it within `band` metres.
            let p = planes[k];
            let n = p.truncate();
            let nl = f64::from(n.length());
            let target = -box_ext(p, h) / nl + f64::from(rng.range(-band, band));
            let cur = d64(p, c.to_array(), 0.0) / nl;
            c += n / n.length() * (target - cur) as f32;
            let ca = c.to_array();
            let exact_in = planes.iter().all(|&q| d64(q, ca, box_ext(q, h)) >= 0.0);
            let got = simd::box_in_planes(&planes, ca, h);
            n_box += 1;
            if exact_in && !got {
                false_box += 1;
                let m = planes
                    .iter()
                    .map(|&q| d64(q, ca, box_ext(q, h)) / f64::from(q.truncate().length()))
                    .fold(f64::INFINITY, f64::min);
                worst_m = worst_m.max(m);
            }
            // Sphere through the same plane, normalized planes as lighting/cloud culling use.
            let r = h[0];
            let q = norm[k];
            let cur = d64(q, ca, f64::from(r));
            let cs = c - q.truncate() * (cur as f32 - rng.range(-band, band));
            let cs = cs.to_array();
            let exact_in = norm.iter().all(|&q| d64(q, cs, f64::from(r)) >= 0.0);
            n_sph += 1;
            if exact_in && !simd::sphere_in_planes(&norm, cs, r) {
                false_sph += 1;
            }
        }
    }
    (n_box, false_box, worst_m, n_sph, false_sph)
}

fn contains(outer: BoundingSphere, c: [f32; 3], r: f32) -> f64 {
    let oc = DVec3::from(outer.center.map(f64::from));
    let d = (DVec3::from(c.map(f64::from)) - oc).length();
    d + f64::from(r) - f64::from(outer.radius)
}

pub fn run() -> Result<(), Box<dyn Error>> {
    println!("\n== conservativeness (f64 re-check of f32 results) ==");
    let mut rng = Rng(0xC0FF_EE00_1234_5678);
    for (eye_far, band) in [(0.0, 1e-3), (5_000.0, 1e-2), (5_000.0, 1e-3)] {
        let (nb, fb, wm, ns, fs) = frustum_tests(&mut rng, eye_far, band);
        println!(
            "  frustum eye~{eye_far} m, band ±{band} m: boxes {fb}/{nb} false culls (deepest overlap {:.2e} m); spheres {fs}/{ns} false culls",
            if fb > 0 { wm } else { 0.0 }
        );
    }

    // transform_box: does the f32 world box contain the exact transform of the f32 local box?
    let (mut viol, mut worst, mut total) = (0u64, 0f64, 0u64);
    let (mut worst_ulp, mut viol_small_t, mut worst_small_t) = (0f64, 0u64, 0f64);
    let mut worst_abs_tf = 0f64;
    for i in 0..200_000 {
        let world = Affine3A::from_scale_rotation_translation(
            Vec3::new(
                rng.range(0.1, 4.0),
                rng.range(0.1, 4.0),
                rng.range(0.1, 4.0),
            ),
            Quat::from_euler(
                glam::EulerRot::XYZ,
                rng.range(-3.0, 3.0),
                rng.range(-3.0, 3.0),
                rng.range(-3.0, 3.0),
            ),
            Vec3::new(
                rng.range(-6000.0, 6000.0),
                rng.range(-50.0, 50.0),
                rng.range(-6000.0, 6000.0),
            ) * if i % 2 == 0 { 1.0 } else { 0.001 },
        );
        let c = [
            rng.range(-2.0, 2.0),
            rng.range(-2.0, 2.0),
            rng.range(-2.0, 2.0),
        ];
        let h = [
            rng.range(0.01, 2.0),
            rng.range(0.01, 2.0),
            rng.range(0.01, 2.0),
        ];
        let (wc, wh) = simd::transform_box(&world, c, h);
        let m = world.matrix3;
        let cols = [m.x_axis, m.y_axis, m.z_axis].map(|v| [v.x, v.y, v.z].map(f64::from));
        let t = [
            world.translation.x,
            world.translation.y,
            world.translation.z,
        ]
        .map(f64::from);
        for a in 0..3 {
            let ec: f64 = t[a] + (0..3).map(|j| cols[j][a] * f64::from(c[j])).sum::<f64>();
            let eh: f64 = (0..3).map(|j| cols[j][a].abs() * f64::from(h[j])).sum();
            let lo = f64::from(wc[a]) - f64::from(wh[a]);
            let hi = f64::from(wc[a]) + f64::from(wh[a]);
            // The f32 box itself is c ± h evaluated in f32 by the consumer; use exact c ± h here.
            let v = ((ec - eh) - lo).min(hi - (ec + eh));
            total += 1;
            if v < 0.0 {
                viol += 1;
                worst = worst.max(-v / eh);
                worst_abs_tf = worst_abs_tf.max(-v);
                let base = ((ec.abs() + eh) as f32).to_bits();
                let ulp = f64::from(f32::from_bits(base + 1)) - f64::from(f32::from_bits(base));
                worst_ulp = worst_ulp.max(-v / ulp.abs().max(f64::MIN_POSITIVE));
                if i % 2 == 1 {
                    viol_small_t += 1;
                    worst_small_t = worst_small_t.max(-v / eh);
                }
            }
        }
    }
    println!(
        "  transform_box: {viol}/{total} axis intervals miss the exact box; worst shortfall {worst:.2e} × half-size, {worst_ulp:.2} ulp(|c|+h), {worst_abs_tf:.2e} m absolute"
    );
    println!(
        "    translations <= 6 m: {viol_small_t}/{} miss; worst {worst_small_t:.2e} × half-size",
        total / 2
    );

    // merge_spheres: both inputs inside the union?
    let (mut viol, mut worst, mut total) = (0u64, 0f64, 0u64);
    let (mut viol_div, mut worst_div) = (0u64, 0f64);
    let mut by_case = [[0u64; 2]; 2];
    let mut worst_case = (
        BoundingSphere::default(),
        BoundingSphere::default(),
        BoundingSphere::default(),
        0usize,
    );
    for i in 0..1_000_000 {
        let scale = [1e-3f32, 1.0, 1e3, 1e5][i % 4];
        let a = BoundingSphere {
            center: [
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
            ]
            .map(|v| v * scale),
            radius: rng.range(0.0, 1.0) * scale,
        };
        let mut b = BoundingSphere {
            center: [
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
            ]
            .map(|v| v * scale),
            radius: rng.range(0.0, 1.0) * scale,
        };
        if i % 3 == 0 {
            // Nearly equal radii, nearly coincident centers: l barely above |dr|.
            b.radius = a.radius * (1.0 + rng.range(-1e-6, 1e-6));
            b.center = a.center.map(|v| v + rng.range(-1e-5, 1e-5) * scale);
        }
        let u = simd::merge_spheres(a, b);
        let ud = crate::rcp::merge_div(a, b);
        for s in [a, b] {
            let v = contains(u, s.center, s.radius);
            total += 1;
            if v > 0.0 {
                viol += 1;
                by_case[usize::from(i % 3 == 0)][usize::from(i % 4 == 3)] += 1;
                if v / f64::from(u.radius) > worst {
                    worst = v / f64::from(u.radius);
                    worst_case = (a, b, u, i);
                }
            }
            let vd = contains(ud, s.center, s.radius);
            if vd > 0.0 {
                viol_div += 1;
                worst_div = worst_div.max(vd / f64::from(ud.radius));
            }
        }
    }
    println!(
        "  merge_spheres: {viol}/{total} inputs stick out of the union; worst {worst:.2e} × radius"
    );
    println!("    by case [generic|near-equal][scale<1e5|1e5]: {by_case:?}");
    println!(
        "    worst case i {}: a {:?} b {:?} -> {:?}",
        worst_case.3, worst_case.0, worst_case.1, worst_case.2
    );
    println!(
        "    same with 1.0/l instead of rcp_nr_f32(l): {viol_div}/{total}; worst {worst_div:.2e} × radius"
    );

    // Terrain-like cluster spheres: centers within ±200 m, radii 0.2-4 m, overlapping neighbours.
    let (mut viol, mut total, mut worst_abs) = (0u64, 0u64, 0f64);
    for _ in 0..1_000_000 {
        let c = [
            rng.range(-200.0, 200.0),
            rng.range(-20.0, 20.0),
            rng.range(-200.0, 200.0),
        ];
        let a = BoundingSphere {
            center: c,
            radius: rng.range(0.2, 4.0),
        };
        let b = BoundingSphere {
            center: [
                c[0] + rng.range(-3.0, 3.0),
                c[1] + rng.range(-3.0, 3.0),
                c[2] + rng.range(-3.0, 3.0),
            ],
            radius: rng.range(0.2, 4.0),
        };
        let u = simd::merge_spheres(a, b);
        for s in [a, b] {
            let v = contains(u, s.center, s.radius);
            total += 1;
            if v > 0.0 {
                viol += 1;
                worst_abs = worst_abs.max(v);
            }
        }
    }
    println!(
        "  merge_spheres, terrain-like (|c| <= 200 m, r 0.2-4 m): {viol}/{total} inputs stick out; worst {worst_abs:.2e} m"
    );

    // compute_sphere_epos14 encloses every point?
    let (mut viol, mut total) = (0u64, 0u64);
    let mut pts = Vec::with_capacity(4096);
    for i in 0..3_000 {
        pts.clear();
        let n = 1 + rng.below(4000);
        let off = [0.0, 5_000.0, 1e6][i % 3];
        for _ in 0..n {
            pts.push([
                rng.range(-1.0, 1.0) + off,
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0) * 0.01,
            ]);
        }
        let s = simd::compute_sphere_epos14(&pts);
        for p in &pts {
            total += 1;
            if contains(s, *p, 0.0) > 0.0 {
                viol += 1;
            }
        }
    }
    println!("  compute_sphere_epos14: {viol}/{total} points outside");

    // lod_splits_perspective vs its documented formula, f64.
    let (mut mis, mut total) = (0u64, 0u64);
    for _ in 0..2_000_000 {
        let s = BoundingSphere {
            center: [
                rng.range(-100.0, 100.0),
                rng.range(-100.0, 100.0),
                rng.range(-100.0, 100.0),
            ],
            radius: rng.range(0.0, 20.0),
        };
        let e = rng.range(0.0, 60.0);
        let zn = 0.1;
        let got = simd::lod_splits_perspective(s, Vec3::ZERO, e, zn);
        let d = DVec3::from(s.center.map(f64::from)).length();
        let want = f64::from(e) / (d - f64::from(s.radius)).max(f64::from(zn)) > 1.0;
        total += 1;
        mis += u64::from(got != want);
    }
    println!("  lod_splits_perspective vs e/max(d-r,near)>1: {mis}/{total} mismatches");
    Ok(())
}
