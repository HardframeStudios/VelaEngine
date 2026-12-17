//! Audit PoC: kinematic sweeps against an f64 reference. Run:
//! cargo test --release -j 6 -p vela-animation --features collision --test audit_collision -- --nocapture
#![cfg(feature = "collision")]
use glam::{DVec3, Vec3};
use vela_animation::collision::{Aabb, Contact, Sphere};

pub struct Rng(pub u64);
impl Rng {
    pub fn bits(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn unit(&mut self) -> f32 {
        (self.bits() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.unit()
    }
    pub fn vec(&mut self, a: f32, b: f32) -> Vec3 {
        Vec3::new(self.range(a, b), self.range(a, b), self.range(a, b))
    }
}

/// A player walks into a wall, then slides along it and finally walks away.
#[test]
fn c1_wall_contact_freezes_the_body() {
    for distance in [2f32, 10., 50., 250., 1000.] {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let (mut slide_lost, mut leave_lost, mut penetrating, cases) = (0, 0, 0, 10_000);
        for _ in 0..cases {
            let half = Vec3::new(rng.range(0.2, 0.5), 0.9, rng.range(0.2, 0.5));
            let wall = Aabb {
                center: Vec3::X * rng.range(distance, 2. * distance),
                half: Vec3::new(rng.range(0.05, 0.5), 10., 1000.),
            };
            let gap = rng.range(0.01, 0.5);
            let mut body = Aabb {
                center: Vec3::X * (wall.center.x - wall.half.x - half.x - gap),
                half,
            };
            // Frame 1: run diagonally into the wall.
            body.move_and_slide(&[wall], Vec3::new(1., 0., 0.1));
            penetrating += usize::from(body.contact(wall).is_some_and(|c| c.depth > 0.));
            // Frame 2: keep pressing and sliding. Expected dz = 0.1.
            let slide = body.move_and_slide(&[wall], Vec3::new(0.1, 0., 0.1));
            slide_lost += usize::from(slide.displacement.z < 0.05);
            // Frames 3..62: walk straight away from the wall. Expected dx = -6.
            let start = body.center.x;
            for _ in 0..60 {
                body.move_and_slide(&[wall], Vec3::new(-0.1, 0., 0.));
            }
            leave_lost += usize::from(start - body.center.x < 1.);
        }
        println!(
            "C1 wall at {distance}..{} m: {penetrating}/{cases} end inside after impact, \
             {slide_lost} lose the slide, {leave_lost} cannot leave in 60 frames",
            2. * distance
        );
    }
}

/// Proposed fix: an overlap that rounding alone can explain blocks only motion
/// that goes deeper. Anything larger is still pushed out as before.
pub fn fixed(body: &mut Aabb, obstacles: &[Aabb], mut delta: Vec3) -> Vec3 {
    let start = body.center;
    for _ in 0..6 {
        let Some(hit) = obstacles
            .iter()
            .filter_map(|&b| {
                let scale = body
                    .center
                    .abs()
                    .max(b.center.abs())
                    .max(body.half + b.half);
                let slop = 4. * f32::EPSILON * scale.max_element();
                body.sweep(b, delta).filter(|h| {
                    let Contact { normal, depth } = h.contact;
                    depth == 0. || depth > slop || delta.dot(normal) < 0.
                })
            })
            .min_by(|a, b| a.fraction.total_cmp(&b.fraction))
        else {
            body.center += delta;
            break;
        };
        let Contact { normal, depth } = hit.contact;
        body.center += delta * hit.fraction + normal * depth;
        delta *= 1. - hit.fraction;
        delta -= normal * delta.dot(normal).min(0.);
    }
    body.center - start
}

#[test]
fn c1b_fix_keeps_the_body_free() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let (mut slide_lost, mut leave_lost, mut worst, cases) = (0, 0, 0f32, 50_000);
    for _ in 0..cases {
        let half = Vec3::new(rng.range(0.2, 0.5), 0.9, rng.range(0.2, 0.5));
        let distance = rng.range(0.1, 2000.);
        let wall = Aabb {
            center: Vec3::X * distance,
            half: Vec3::new(rng.range(0.05, 0.5), 10., 1000.),
        };
        let mut body = Aabb {
            center: Vec3::X * (wall.center.x - wall.half.x - half.x - rng.range(0.01, 0.5)),
            half,
        };
        fixed(&mut body, &[wall], Vec3::new(1., 0., 0.1));
        let slide = fixed(&mut body, &[wall], Vec3::new(0.1, 0., 0.1));
        slide_lost += usize::from(slide.z < 0.05);
        for _ in 0..1000 {
            fixed(&mut body, &[wall], Vec3::new(0.1, 0., 0.));
        }
        worst = worst.max(body.contact(wall).map_or(0., |c| c.depth) / distance);
        let start = body.center.x;
        fixed(&mut body, &[wall], Vec3::new(-0.1, 0., 0.));
        leave_lost += usize::from(start - body.center.x < 0.05);
    }
    println!(
        "C1b fix: {slide_lost}/{cases} lose the slide, {leave_lost} cannot leave, worst overlap after 1000 pressed frames {worst:.1e} x distance"
    );
}

/// Standing on a floor with gravity, walking over tile seams.
#[test]
fn c2_floor_seams() {
    for (label, height) in [("y=0", 0f32), ("y=3.3", 3.3), ("y=37.7", 37.7)] {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        let (mut blocked, mut stuck, runs, frames) = (0, 0, 300, 600);
        for _ in 0..runs {
            let size = rng.range(0.5, 2.);
            let tiles: Vec<_> = (0..64)
                .map(|i| Aabb {
                    center: Vec3::new((i as f32 + 0.5) * size, height - 0.25, 0.),
                    half: Vec3::new(size * 0.5, 0.25, 5.),
                })
                .collect();
            let half = Vec3::new(0.3, 0.9, 0.3);
            let mut body = Aabb {
                center: Vec3::new(size * 0.5, height + 0.95, 0.),
                half,
            };
            let step = Vec3::new(1.4 / 60., -9.81 / 3600., 0.);
            let (mut bad, mut lost) = (0, 0);
            for _ in 0..frames {
                if body.center.x > 60. * size {
                    break;
                }
                let m = body.move_and_slide(&tiles, step);
                bad += usize::from(m.normals.x != 0.);
                lost += usize::from(m.displacement.x < 0.5 * step.x);
            }
            blocked += usize::from(bad > 0);
            stuck += usize::from(lost > frames / 2);
        }
        println!(
            "C2 floor {label}: {blocked}/{runs} walks get a sideways normal from a flat floor, \
             {stuck}/{runs} are frozen more than half of the time"
        );
    }
}

/// One floor box at a random height: fall onto it, then try to walk.
#[test]
fn c2b_random_floor_heights() {
    let mut rng = Rng(0x2222_5678_9abc_def1);
    let (mut frozen, mut fixed_frozen, cases) = (0, 0, 5000);
    for _ in 0..cases {
        let floor = Aabb {
            center: Vec3::Y * rng.range(0., 100.),
            half: Vec3::new(1000., rng.range(0.1, 1.), 1000.),
        };
        let half = Vec3::new(0.3, rng.range(0.7, 1.), 0.3);
        let start = Vec3::Y * (floor.center.y + floor.half.y + half.y + 0.3);
        let step = Vec3::new(1.4 / 60., -0.05, 0.);
        let mut body = Aabb {
            center: start,
            half,
        };
        let mut other = body;
        for _ in 0..120 {
            body.move_and_slide(&[floor], step);
            fixed(&mut other, &[floor], step);
        }
        frozen += usize::from(body.center.x < 60. * step.x);
        fixed_frozen += usize::from(other.center.x < 60. * step.x);
    }
    println!(
        "C2b walking on one floor at a random height: {frozen}/{cases} frozen, {fixed_frozen} with the fix"
    );
}

/// Exact sweep in f64 on boxes that do not start in contact.
pub fn reference(a: Aabb, b: Aabb, d: Vec3) -> Option<f64> {
    let offset = a.center.as_dvec3() - b.center.as_dvec3();
    let extent = a.half.as_dvec3() + b.half.as_dvec3();
    let d = d.as_dvec3();
    let (mut enter, mut exit) = (f64::NEG_INFINITY, f64::INFINITY);
    for i in 0..3 {
        if d[i] == 0. {
            if offset[i].abs() >= extent[i] {
                return None;
            }
            continue;
        }
        let x = (-extent[i] - offset[i]) / d[i];
        let y = (extent[i] - offset[i]) / d[i];
        enter = enter.max(x.min(y));
        exit = exit.min(x.max(y));
    }
    ((0. ..=1.).contains(&enter) && enter < exit).then_some(enter)
}

#[test]
fn c3_random_sweeps_match_f64() {
    let mut rng = Rng(0xfeed_beef_dead_1001);
    let (mut tested, mut disagree, mut worst) = (0, 0, 0f64);
    for _ in 0..2_000_000 {
        let a = Aabb {
            center: rng.vec(-10., 10.),
            half: rng.vec(0.05, 1.),
        };
        let b = Aabb {
            center: rng.vec(-10., 10.),
            half: rng.vec(0.0, 3.),
        };
        let d = rng.vec(-30., 30.) * if rng.unit() < 0.2 { Vec3::X } else { Vec3::ONE };
        let overlap = (a.half + b.half - (a.center - b.center).abs()).min_element();
        if overlap > -1e-4 {
            continue;
        }
        tested += 1;
        match (reference(a, b, d), a.sweep(b, d)) {
            (None, None) => {}
            (Some(x), Some(y)) => worst = worst.max((x - f64::from(y.fraction)).abs()),
            _ => disagree += 1,
        }
    }
    println!(
        "C3 sweeps: {tested} cases, {disagree} hit/miss disagreements, worst fraction error {worst:.2e}"
    );
}

/// No final position may be deeper inside an obstacle than rounding, when
/// obstacles are disjoint and the start is free. Also check for tunnelling.
#[test]
fn c4_random_worlds_do_not_tunnel() {
    let mut rng = Rng(0x0bad_cafe_0000_0003);
    let (mut deep, mut worst, cases) = (0, 0f32, 200_000);
    let (mut lost, mut moved) = (0, 0);
    for _ in 0..cases {
        let mut boxes = Vec::with_capacity(12);
        for _ in 0..12 {
            boxes.push(Aabb {
                center: rng.vec(-6., 6.),
                half: rng.vec(0.1, 1.5),
            });
        }
        let mut body = Aabb {
            center: rng.vec(-6., 6.),
            half: rng.vec(0.1, 0.5),
        };
        if boxes.iter().any(|&b| body.contact(b).is_some()) {
            continue;
        }
        for _ in 0..4 {
            let d = rng.vec(-4., 4.);
            let m = body.move_and_slide(&boxes, d);
            moved += 1;
            lost +=
                usize::from(m.displacement == Vec3::ZERO && m.normals.abs().element_sum() < 2.5);
            let depth = boxes
                .iter()
                .filter_map(|&b| body.contact(b))
                .map(|c| c.depth)
                .fold(0., f32::max);
            worst = worst.max(depth);
            deep += usize::from(depth > 1e-3);
        }
    }
    println!(
        "C4 random worlds: {moved} moves, {deep} end > 1 mm inside, worst {worst:.2e} m, {lost} moves give zero displacement with a free axis"
    );
}

#[test]
fn c5_spheres_match_brute_force() {
    let mut rng = Rng(0x0bad_cafe_0000_0005);
    let (mut wrong, mut worst, n) = (0, 0f64, 1_000_000);
    for _ in 0..n {
        let s = Sphere {
            center: rng.vec(-3., 3.),
            radius: rng.range(0.01, 2.),
        };
        let b = Aabb {
            center: rng.vec(-1., 1.),
            half: rng.vec(0.1, 2.),
        };
        let local = s.center.as_dvec3() - b.center.as_dvec3();
        let half = b.half.as_dvec3();
        let q = local.abs() - half;
        let outside = q.max(DVec3::ZERO).length();
        let signed = outside + q.max_element().min(0.);
        let depth = f64::from(s.radius) - signed;
        match s.contact_box(b) {
            Some(c) => {
                if depth < -1e-5 {
                    wrong += 1;
                }
                worst = worst.max((f64::from(c.depth) - depth).abs());
            }
            None => wrong += usize::from(depth > 1e-5),
        }
    }
    println!("C5 sphere/box: {n} cases, {wrong} wrong overlaps, worst depth error {worst:.2e}");
}

#[test]
fn c6_flat_shapes_and_non_finite_input() {
    // A zero-thickness floor and a point-like probe.
    let floor = Aabb {
        center: Vec3::ZERO,
        half: Vec3::new(10., 0., 10.),
    };
    let mut ray = Aabb {
        center: Vec3::Y,
        half: Vec3::ZERO,
    };
    let m = ray.move_and_slide(&[floor], -2. * Vec3::Y);
    println!(
        "C6 point through a zero-thickness floor: dy {}",
        m.displacement.y
    );
    let mut thin = Aabb {
        center: Vec3::Y,
        half: Vec3::splat(1e-3),
    };
    let m = thin.move_and_slide(&[floor], -2. * Vec3::Y);
    println!("C6 1 mm box through it: dy {}", m.displacement.y);
    for d in [f32::NAN, f32::INFINITY, 1e-45, -0., 1e38] {
        let mut b = Aabb {
            center: Vec3::Y,
            half: Vec3::splat(0.5),
        };
        let m = b.move_and_slide(&[floor], Vec3::new(0., -d, 0.));
        println!(
            "C6 delta {d:e}: dy {}, center {}",
            m.displacement.y, b.center.y
        );
    }
}
