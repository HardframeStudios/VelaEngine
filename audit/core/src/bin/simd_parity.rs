//! Bit parity of every CPU SIMD path with its scalar reference, on random and adversarial input.
use audit_core::{Res, Rng};
use vela::{
    glam::{Affine3A, Mat3, Vec3, Vec4},
    simd::{self, Boxes, BoxesMut, Level, Slabs4},
    software::cloud::{ray_sphere_ortho_x4, ray_sphere_perspective_x4},
    software::raster_depth_x4,
    view::pick::{intersects_inv, ray_boxes_x4},
};

const ODD: [f32; 16] = [
    0.,
    -0.,
    1.,
    -1.,
    f32::NAN,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::MIN_POSITIVE,
    1e-45,
    -1e-45,
    f32::MAX,
    f32::MIN,
    f32::EPSILON,
    1e-38,
    1e30,
    -1e-40,
];
fn value(r: &mut Rng, odd: usize) -> f32 {
    match r.below(100) {
        n if n < odd => ODD[r.below(ODD.len())],
        n if n < odd + 5 => f32::from_bits(r.bits() as u32),
        _ => r.range(-100., 100.),
    }
}
fn stream(r: &mut Rng, n: usize, odd: usize) -> Vec<f32> {
    (0..n).map(|_| value(r, odd)).collect()
}

fn main() -> Res {
    let rounds: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(200_000);
    let mut r = Rng(0xA0D17);
    let mut bad = [0u64; 9];
    let mut tested = [0u64; 9];
    let levels: Vec<Level> = Level::ALL.into_iter().filter(|l| l.available()).collect();
    println!("levels {levels:?}, rounds {rounds}");
    for round in 0..rounds {
        let odd = [0, 5, 40][round % 3];
        let n = r.below(if round % 50 == 0 { 2100 } else { 80 });
        // Offset by 0..8 floats: unaligned loads.
        let off = r.below(8);
        let s: Vec<Vec<f32>> = (0..6).map(|_| stream(&mut r, n + off, odd)).collect();
        let boxes = Boxes {
            cx: &s[0][off..],
            cy: &s[1][off..],
            cz: &s[2][off..],
            hx: &s[3][off..],
            hy: &s[4][off..],
            hz: &s[5][off..],
        };
        let mut planes = [Vec4::ZERO; 6];
        for p in &mut planes {
            *p = Vec4::new(
                value(&mut r, odd / 4),
                value(&mut r, odd / 4),
                value(&mut r, odd / 4),
                value(&mut r, odd / 4) * 50.,
            );
        }
        let m = Mat3::from_cols_array(&std::array::from_fn(|_| value(&mut r, odd / 4)));
        let rows = [m.x_axis, m.y_axis, m.z_axis];
        let mut slabs = Slabs4 {
            rows,
            abs: rows.map(Vec3::abs),
            min: [[0.; 4]; 3],
            max: [[0.; 4]; 3],
            active: r.below(16) as u8,
        };
        for a in 0..3 {
            for k in 0..4 {
                slabs.min[a][k] = value(&mut r, odd / 4) * 20.;
                slabs.max[a][k] = slabs.min[a][k] + r.range(0., 3000.);
            }
        }
        let world = Affine3A::from_cols_array(&std::array::from_fn(|_| value(&mut r, odd / 4)));
        for &l in &levels {
            let mut bits = vec![u64::MAX; 3];
            let count = simd::cull_boxes_with(l, &planes, boxes, &mut bits);
            let want: Vec<bool> = (0..n)
                .map(|i| simd::box_in_planes(&planes, boxes.center(i), boxes.half(i)))
                .collect();
            let got: Vec<bool> = (0..n).map(|i| bits[i / 64] >> (i % 64) & 1 != 0).collect();
            tested[0] += n as u64;
            bad[0] += u64::from(
                want != got
                    || count != Some(want.iter().filter(|&&b| b).count())
                    || bits.len() != n.div_ceil(64),
            );

            let count = simd::cull_spheres_with(
                l,
                &planes,
                (boxes.cx, boxes.cy, boxes.cz, boxes.hx),
                &mut bits,
            );
            let want: Vec<bool> = (0..n)
                .map(|i| simd::sphere_in_planes(&planes, boxes.center(i), boxes.hx[i]))
                .collect();
            let got: Vec<bool> = (0..n).map(|i| bits[i / 64] >> (i % 64) & 1 != 0).collect();
            tested[1] += n as u64;
            bad[1] += u64::from(want != got || count != Some(want.iter().filter(|&&b| b).count()));

            let mut four: [Vec<u64>; 4] = Default::default();
            simd::cull_boxes_slabs_with(l, &slabs, boxes, &mut four);
            tested[2] += n as u64;
            for i in 0..n {
                let want = simd::box_in_slabs(&slabs, boxes.center(i), boxes.half(i));
                let got = (0..4).fold(0u8, |m, k| {
                    m | ((four[k][i / 64] >> (i % 64) & 1) as u8) << k
                });
                bad[2] += u64::from(want != got);
            }

            let mut d: Vec<Vec<f32>> = vec![vec![0.; n]; 6];
            if let [cx, cy, cz, hx, hy, hz] = &mut d[..] {
                simd::transform_boxes_with(
                    l,
                    &world,
                    boxes,
                    BoxesMut {
                        cx,
                        cy,
                        cz,
                        hx,
                        hy,
                        hz,
                    },
                );
            }
            tested[3] += n as u64;
            for i in 0..n {
                let (c, h) = simd::transform_box(&world, boxes.center(i), boxes.half(i));
                for (stream, want) in d.iter().zip(c.into_iter().chain(h)) {
                    let got = stream[i];
                    bad[3] += u64::from(
                        got.to_bits() != want.to_bits() && !(got.is_nan() && want.is_nan()),
                    );
                }
            }
        }
        // Four-wide helpers against their scalar definition.
        let q: [[f32; 4]; 4] = std::array::from_fn(|_| std::array::from_fn(|_| value(&mut r, odd)));
        let z = Vec3::new(r.unit(), r.unit(), r.unit());
        let ia = value(&mut r, odd);
        let (w0, w1, w2, d4, mask) = raster_depth_x4(q[0], q[1], q[2], ia, z, &q[3]);
        for i in 0..4 {
            let w = [q[0][i] * ia, q[1][i] * ia, q[2][i] * ia];
            let d = z.x * w[0] + z.y * w[1] + z.z * w[2];
            let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
            tested[4] += 1;
            bad[4] += u64::from(
                !(same(w0[i], w[0]) && same(w1[i], w[1]) && same(w2[i], w[2]) && same(d4[i], d))
                    || (mask >> i & 1 != 0) != (d > q[3][i]),
            );
        }
        let c = Vec3::new(value(&mut r, odd), value(&mut r, odd), value(&mut r, odd));
        let r2 = value(&mut r, odd).abs();
        let (_, disc, mask) = ray_sphere_perspective_x4(&q[0], &q[1], &q[2], c, r2);
        let (disc2, mask2) = ray_sphere_ortho_x4(&q[0], &q[1], c, r2);
        for i in 0..4 {
            let d = Vec3::new(q[0][i], q[1][i], q[2][i]);
            let b = c.x * d.x + c.y * d.y + c.z * d.z;
            let o = [c.x - b * d.x, c.y - b * d.y, c.z - b * d.z];
            let want = r2 - (o[0] * o[0] + o[1] * o[1] + o[2] * o[2]);
            tested[5] += 1;
            bad[5] += u64::from(
                (want.to_bits() != disc[i].to_bits() && !want.is_nan())
                    || (mask >> i & 1 != 0) != (want >= 0.),
            );
            let (dx, dy) = (d.x - c.x, d.y - c.y);
            let want = r2 - (dx * dx + dy * dy);
            bad[5] += u64::from(
                (want.to_bits() != disc2[i].to_bits() && !want.is_nan())
                    || (mask2 >> i & 1 != 0) != (want >= 0.),
            );
        }
        // Cluster box slab test: SIMD body against the scalar tail of the same loop.
        let o = Vec3::new(
            r.range(-200., 200.),
            r.range(-200., 200.),
            r.range(-200., 200.),
        );
        let s: [[f32; 4]; 6] = std::array::from_fn(|k| {
            std::array::from_fn(|_| {
                if k < 3 {
                    r.range(-100., 100.)
                } else {
                    r.range(0., 5.)
                }
            })
        });
        let j = r.below(4);
        let target = Vec3::new(s[0][j], s[1][j], s[2][j]);
        let sign = |r: &mut Rng| if r.below(2) == 0 { -1. } else { 1. };
        // Aim at a point of the box surface: a corner or an edge.
        let aim = target
            + Vec3::new(
                s[3][j] * sign(&mut r),
                s[4][j] * sign(&mut r),
                s[5][j]
                    * if r.below(2) == 0 {
                        r.range(-1., 1.)
                    } else {
                        1.
                    },
            );
        let dir = aim - o;
        let inv = [1. / dir.x, 1. / dir.y, 1. / dir.z];
        let b = Boxes {
            cx: &s[0],
            cy: &s[1],
            cz: &s[2],
            hx: &s[3],
            hy: &s[4],
            hz: &s[5],
        };
        let mask = ray_boxes_x4(o, inv, 2., b, 0);
        for i in 0..4 {
            let want = intersects_inv(o - Vec3::from(b.center(i)), inv, Vec3::from(b.half(i)), 2.);
            tested[6] += 1;
            bad[6] += u64::from(want != (mask >> i & 1 != 0));
        }
        tested[7] += 1;
        bad[7] += u64::from(mask >> j & 1 == 0);
        bad[8] += u64::from(!intersects_inv(o - target, inv, Vec3::from(b.half(j)), 2.));
        tested[8] += 1;
    }
    // Exhaustive f16 ceiling.
    let (mut wrong, mut v) = (0u64, 0u32);
    while std::env::args().nth(2).is_none() {
        let q = [v, v.wrapping_add(1), v.wrapping_add(2), v.wrapping_add(3)].map(f32::from_bits);
        wrong += u64::from(simd::f32_to_f16_ceil_x4(q) != q.map(simd::f32_to_f16_ceil));
        v = v.wrapping_add(4);
        if v == 0 {
            break;
        }
    }
    for (name, i) in [
        ("cull_boxes", 0),
        ("cull_spheres", 1),
        ("cull_boxes_slabs", 2),
        ("transform_boxes", 3),
        ("raster_depth_x4", 4),
        ("ray_sphere x4", 5),
        ("ray_boxes_x4 vs scalar tail", 6),
        ("ray at box edge rejected by SIMD body", 7),
        ("ray at box edge rejected by scalar tail", 8),
    ] {
        println!("{name:42} mismatches {:>8} of {}", bad[i], tested[i]);
    }
    println!("f32_to_f16_ceil_x4 vs scalar, all 2^32 inputs: {wrong} groups differ");
    Ok(())
}
