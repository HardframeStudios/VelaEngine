//! Audit PoC: mesh contacts and joint-attached boxes against f64 brute force. Run:
//! cargo test --release -j 6 --features collision,animation --test audit_mesh_contact -- --nocapture
#![cfg(feature = "collision")]
use anyhow::Result;
use glam::DVec3;
use vela::{
    collision::{Aabb, Sphere},
    geometry::Vertex,
    prelude::*,
};

pub struct Rng(pub u64);
impl Rng {
    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        a + (b - a) * ((self.0 >> 40) as f32 / (1u64 << 24) as f32)
    }
    pub fn vec(&mut self, a: f32, b: f32) -> Vec3 {
        Vec3::new(self.range(a, b), self.range(a, b), self.range(a, b))
    }
}

pub fn segment(p: DVec3, a: DVec3, b: DVec3) -> f64 {
    let d = b - a;
    let t = ((p - a).dot(d) / d.length_squared().max(1e-300)).clamp(0., 1.);
    (p - a - d * t).length()
}
pub fn triangle(p: DVec3, [a, b, c]: [DVec3; 3]) -> f64 {
    let n = (b - a).cross(c - a);
    let edges = segment(p, a, b).min(segment(p, b, c)).min(segment(p, c, a));
    let inside = [(a, b), (b, c), (c, a)]
        .iter()
        .all(|&(u, v)| (v - u).cross(p - u).dot(n) >= 0.);
    if inside {
        edges.min((p - a).dot(n).abs() / n.length())
    } else {
        edges
    }
}

#[test]
fn m1_sphere_against_transformed_meshes() -> Result<()> {
    let mut rng = Rng(0x1001_2002_3003_4004);
    let (mut cases, mut hits, mut wrong, mut worst) = (0, 0, 0, 0f64);
    for _ in 0..300 {
        let vertices: Vec<_> = (0..180)
            .map(|i| {
                // Every sixth triangle is a sliver.
                let p = rng.vec(-2., 2.);
                Vertex::new(if i % 18 == 2 { p * 1e-4 } else { p }, Vec3::Y)
            })
            .collect();
        let g = Geometry::new(vertices, (0..180).collect())?;
        let clustered = g.clustered(16)?;
        let s = rng.vec(0.2, 2.) * Vec3::new(1., -1., 1.);
        let axis = rng.vec(-1., 1.).normalize_or(Vec3::Y);
        let world = Affine3A::from_rotation_translation(
            Quat::from_axis_angle(axis, rng.range(-3., 3.)),
            rng.vec(-5., 5.),
        ) * Affine3A::from_scale(s);
        let m = glam::DAffine3::from_cols_array(&world.to_cols_array().map(f64::from));
        for _ in 0..200 {
            let sphere = Sphere {
                center: world.transform_point3(rng.vec(-2.5, 2.5)),
                radius: rng.range(0.01, 0.6),
            };
            let d = g
                .indices()
                .as_chunks::<3>()
                .0
                .iter()
                .map(|t| {
                    triangle(
                        sphere.center.as_dvec3(),
                        t.map(|i| {
                            m.transform_point3(
                                Vec3::from(g.vertices()[i as usize].position).as_dvec3(),
                            )
                        }),
                    )
                })
                .fold(f64::INFINITY, f64::min);
            let depth = f64::from(sphere.radius) - d;
            for mesh in [&g, &clustered] {
                cases += 1;
                match mesh.contact_sphere(world, sphere) {
                    Some(c) => {
                        hits += 1;
                        worst = worst.max((f64::from(c.contact.depth) - depth).abs());
                        wrong += usize::from(depth < -1e-5);
                    }
                    None => wrong += usize::from(depth > 1e-5),
                }
            }
        }
    }
    println!(
        "M1 sphere/mesh: {cases} queries, {hits} hits, {wrong} wrong, worst depth error {worst:.1e} m"
    );
    Ok(())
}

#[test]
fn m2_transformed_boxes_are_conservative() {
    let mut rng = Rng(0x1001_2002_3003_5005);
    let mut outside = 0;
    for _ in 0..200_000 {
        let b = Aabb {
            center: rng.vec(-1., 1.),
            half: rng.vec(0., 1.),
        };
        let axis = rng.vec(-1., 1.).normalize_or(Vec3::Y);
        let m = Mat4::from_translation(rng.vec(-9., 9.))
            * Mat4::from_axis_angle(axis, rng.range(-3., 3.))
            * Mat4::from_scale(rng.vec(-2., 2.));
        let t = b.transformed(m);
        for c in 0..8 {
            let s = |bit: i32| if c & bit != 0 { 1f32 } else { -1. };
            let p = m.transform_point3(b.center + b.half * Vec3::new(s(1), s(2), s(4)));
            outside += usize::from(((p - t.center).abs() - t.half).max_element() > 1e-5);
        }
    }
    println!("M2 transformed boxes: 1600000 corners, {outside} outside by more than 10 um");
}
