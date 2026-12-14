//! Bit parity of every dispatch level against the scalar reference functions on
//! adversarial inputs (lengths 0..=17 plus odd large sizes; NaN, ±inf, ±0, denormals, MAX).
use crate::Rng;
use glam::{Affine3A, Mat4, Quat, Vec3, Vec4};
use std::error::Error;
use vela::simd::{self, Boxes, BoxesMut, Level, Slabs4};

pub const SPECIAL: [f32; 14] = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    f32::NAN,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::MAX,
    -f32::MAX,
    f32::MIN_POSITIVE,
    1.0e-45,
    1.0e30,
    -1.0e30,
    1.0e-30,
];

pub fn value(rng: &mut Rng, adversarial: bool) -> f32 {
    if adversarial && rng.below(3) == 0 {
        SPECIAL[rng.below(SPECIAL.len())]
    } else {
        rng.range(-50.0, 50.0)
    }
}

/// Frustum planes of a 60° camera at `eye`, as `view.rs` builds them (`[w+x, w-x, w+y, w-y, z, w-z]`).
pub fn frustum(eye: Vec3, target: Vec3) -> [Vec4; 6] {
    let proj = vela::view::Camera::perspective(60.0, 0.1, 1000.0)
        .projection_matrix(16.0 / 9.0)
        .unwrap_or(Mat4::IDENTITY);
    // Right-handed look-at, camera looks down -Z.
    let f = (target - eye).normalize_or(Vec3::NEG_Z);
    let r = f.cross(Vec3::Y).normalize_or(Vec3::X);
    let u = r.cross(f);
    let view = Mat4::from_cols(
        Vec4::new(r.x, u.x, -f.x, 0.0),
        Vec4::new(r.y, u.y, -f.y, 0.0),
        Vec4::new(r.z, u.z, -f.z, 0.0),
        Vec4::new(-r.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
    );
    let clip = proj * view;
    let [x, y, z, w] = clip.transpose().to_cols_array_2d().map(Vec4::from);
    [w + x, w - x, w + y, w - y, z, w - z]
}

pub struct Soa {
    pub c: [Vec<f32>; 3],
    pub h: [Vec<f32>; 3],
}
impl Soa {
    pub fn random(rng: &mut Rng, n: usize, adversarial: bool) -> Self {
        let mut s = Soa {
            c: [(); 3].map(|_| Vec::with_capacity(n)),
            h: [(); 3].map(|_| Vec::with_capacity(n)),
        };
        for _ in 0..n {
            for a in 0..3 {
                s.c[a].push(value(rng, adversarial));
                let h = value(rng, adversarial);
                s.h[a].push(if adversarial { h } else { h.abs() * 0.05 });
            }
        }
        s
    }
    pub fn boxes(&self) -> Boxes<'_> {
        Boxes {
            cx: &self.c[0],
            cy: &self.c[1],
            cz: &self.c[2],
            hx: &self.h[0],
            hy: &self.h[1],
            hz: &self.h[2],
        }
    }
}

fn levels() -> Vec<Level> {
    let mut v = Vec::with_capacity(Level::ALL.len());
    v.extend(Level::ALL.into_iter().filter(|l| l.available()));
    v
}

pub fn run() -> Result<(), Box<dyn Error>> {
    println!("\n== parity: every level vs scalar reference ==");
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut lens: Vec<usize> = (0..=17).collect();
    lens.extend([63, 64, 65, 127, 129, 1023, 4099]);
    let mut checked = 0u64;
    let mut mismatches = 0u64;
    let mut nan_payload = 0u64;
    let mut bits = Vec::with_capacity(1024);
    let mut slab_bits: [Vec<u64>; 4] = [(); 4].map(|_| Vec::with_capacity(1024));
    for round in 0..400 {
        let adversarial = round % 2 == 1;
        let planes = if round % 5 == 4 {
            [(); 6].map(|_| {
                Vec4::new(
                    value(&mut rng, true),
                    value(&mut rng, true),
                    value(&mut rng, true),
                    value(&mut rng, true),
                )
            })
        } else {
            frustum(
                Vec3::new(rng.range(-20.0, 20.0), 2.0, rng.range(-20.0, 20.0)),
                Vec3::ZERO,
            )
        };
        let slabs = Slabs4 {
            rows: [Vec3::X, Vec3::Y, Vec3::Z].map(|r| {
                (Quat::from_rotation_y(0.4 * round as f32) * r)
                    * if adversarial { -1.0 } else { 1.0 }
            }),
            abs: [Vec3::ZERO; 3],
            min: [[-10.0, -20.0, -40.0, value(&mut rng, adversarial)]; 3],
            max: [[10.0, 20.0, 40.0, value(&mut rng, adversarial)]; 3],
            active: (round % 16) as u8,
        };
        let slabs = Slabs4 {
            abs: slabs.rows.map(Vec3::abs),
            ..slabs
        };
        let world = Affine3A::from_scale_rotation_translation(
            Vec3::new(1.5, -0.5, 2.0),
            Quat::from_rotation_z(0.3 * round as f32),
            Vec3::new(value(&mut rng, adversarial), 3.0, -7.0),
        );
        for &n in &lens {
            let soa = Soa::random(&mut rng, n, adversarial);
            let b = soa.boxes();
            let radius = &soa.h[0];
            // Reference bits.
            let ref_box: Vec<bool> = (0..n)
                .map(|i| simd::box_in_planes(&planes, b.center(i), b.half(i)))
                .collect();
            let ref_sph: Vec<bool> = (0..n)
                .map(|i| simd::sphere_in_planes(&planes, b.center(i), radius[i]))
                .collect();
            let ref_slab: Vec<u8> = (0..n)
                .map(|i| simd::box_in_slabs(&slabs, b.center(i), b.half(i)))
                .collect();
            let ref_tf: Vec<([f32; 3], [f32; 3])> = (0..n)
                .map(|i| simd::transform_box(&world, b.center(i), b.half(i)))
                .collect();
            for lvl in levels() {
                let got = simd::cull_boxes_with(lvl, &planes, b, &mut bits).unwrap_or(usize::MAX);
                let want = ref_box.iter().filter(|&&x| x).count();
                checked += 1;
                let mut bad = got != want;
                for (i, &r) in ref_box.iter().enumerate() {
                    bad |= ((bits[i / 64] >> (i % 64)) & 1 == 1) != r;
                }
                let tail = n.div_ceil(64) * 64;
                for i in n..tail {
                    bad |= (bits[i / 64] >> (i % 64)) & 1 == 1;
                }
                if bad {
                    mismatches += 1;
                    println!("  box mismatch level {lvl:?} n {n} round {round}");
                }
                let got = simd::cull_spheres_with(
                    lvl,
                    &planes,
                    (&soa.c[0], &soa.c[1], &soa.c[2], radius),
                    &mut bits,
                )
                .unwrap_or(usize::MAX);
                let mut bad = got != ref_sph.iter().filter(|&&x| x).count();
                for (i, &r) in ref_sph.iter().enumerate() {
                    bad |= ((bits[i / 64] >> (i % 64)) & 1 == 1) != r;
                }
                checked += 1;
                if bad {
                    mismatches += 1;
                    println!("  sphere mismatch level {lvl:?} n {n} round {round}");
                }
                simd::cull_boxes_slabs_with(lvl, &slabs, b, &mut slab_bits);
                let mut bad = false;
                for (i, &r) in ref_slab.iter().enumerate() {
                    for (k, sb) in slab_bits.iter().enumerate() {
                        bad |= ((sb[i / 64] >> (i % 64)) & 1) as u8 != (r >> k) & 1;
                    }
                }
                checked += 1;
                if bad {
                    mismatches += 1;
                    println!("  slab mismatch level {lvl:?} n {n} round {round}");
                }
                let mut out = Soa {
                    c: [(); 3].map(|_| vec![0.0; n]),
                    h: [(); 3].map(|_| vec![0.0; n]),
                };
                {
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
                    );
                }
                let mut bad = false;
                for (i, (c, h)) in ref_tf.iter().enumerate() {
                    for a in 0..3 {
                        for (g, w) in [(out.c[a][i], c[a]), (out.h[a][i], h[a])] {
                            if g.to_bits() != w.to_bits() {
                                if g.is_nan() && w.is_nan() {
                                    nan_payload += 1;
                                    if nan_payload <= 3 {
                                        println!(
                                            "  transform NaN payload differs: level {lvl:?} n {n} i {i} got {:#010x} want {:#010x}",
                                            g.to_bits(),
                                            w.to_bits()
                                        );
                                    }
                                } else {
                                    bad = true;
                                    println!(
                                        "  transform value differs: level {lvl:?} n {n} i {i} got {g:e} want {w:e}"
                                    );
                                }
                            }
                        }
                    }
                }
                checked += 1;
                if bad {
                    mismatches += 1;
                    println!("  transform mismatch level {lvl:?} n {n} round {round}");
                }
            }
        }
    }
    println!(
        "  small/odd lengths: {checked} kernel runs, {mismatches} mismatching runs; {nan_payload} transform lanes where both are NaN but NaN bits differ"
    );

    // Threaded path (n >= PARALLEL_CULL_BOXES) against the single-threaded widest level.
    let mut tmis = 0;
    let mut truns = 0;
    let mut single = Vec::with_capacity(1 << 15);
    let mut slab_single: [Vec<u64>; 4] = [(); 4].map(|_| Vec::with_capacity(1 << 15));
    for &n in &[65_536usize, 65_537, 65_600, 100_003, 262_145, 1_000_001] {
        for adversarial in [false, true] {
            let soa = Soa::random(&mut rng, n, adversarial);
            let planes = frustum(Vec3::new(3.0, 2.0, -9.0), Vec3::ZERO);
            let a = simd::cull_boxes(&planes, soa.boxes(), &mut bits);
            let b = simd::cull_boxes_with(Level::Scalar, &planes, soa.boxes(), &mut single)
                .unwrap_or(usize::MAX);
            truns += 1;
            if a != b || bits != single {
                tmis += 1;
                println!("  threaded box mismatch n {n}: {a} vs {b}");
            }
            let slabs = Slabs4 {
                rows: [Vec3::X, Vec3::Y, Vec3::Z],
                abs: [Vec3::X, Vec3::Y, Vec3::Z],
                min: [[-10.0, -20.0, -40.0, -45.0]; 3],
                max: [[10.0, 20.0, 40.0, 45.0]; 3],
                active: 0b1011,
            };
            simd::cull_boxes_slabs(&slabs, soa.boxes(), &mut slab_bits);
            simd::cull_boxes_slabs_with(Level::Scalar, &slabs, soa.boxes(), &mut slab_single);
            truns += 1;
            if slab_bits != slab_single {
                tmis += 1;
                println!("  threaded slab mismatch n {n}");
            }
        }
    }
    println!("  threaded vs scalar: {truns} runs, {tmis} mismatching runs");
    Ok(())
}
