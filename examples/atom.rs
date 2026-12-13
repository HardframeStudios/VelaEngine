//! cargo run --release --features devtools --example atom
//! A stylized lithium atom. Inspect each orbit, particle and trail in the hierarchy.
pub mod common;
#[path = "devtools/host.rs"]
pub mod host;

use common::{Garden, Spin};
use std::f32::consts::TAU;
use vela::prelude::*;

fn main() -> anyhow::Result<()> {
    let mut atom = Garden::stage();
    let scene = &mut atom.app.world.scene;
    let camera = scene.transform_mut(atom.camera)?;
    camera.position = Vec3::new(0., 0., 8.);
    camera.look_at(Vec3::ZERO, Vec3::Y);

    let ball = Geometry::sphere(1., 24)?;
    let nucleus = scene.add("nucleus").with(Spin(0.38)).id();
    let amber = Vec3::new(1., 0.24, 0.04);
    let ice = Vec3::new(0.24, 0.56, 1.);
    for i in 0..7 {
        let (s, c) = (TAU * i as f32 / 6.).sin_cos();
        let (name, color, position) = if i == 6 {
            ("neutron", ice, Vec3::ZERO)
        } else if i % 2 == 0 {
            ("proton", amber, Vec3::new(c, s, 0.42) * 0.48)
        } else {
            ("neutron", ice, Vec3::new(c, s, -0.42) * 0.48)
        };
        scene
            .child(nucleus, name)?
            .at(position.x, position.y, position.z)
            .scale(Vec3::splat(0.28))
            .with(Mesh::new(
                ball.clone(),
                Material {
                    color,
                    emission: color * 0.12,
                    roughness: 0.26,
                    ..Default::default()
                },
            ));
    }

    let ring = Geometry::surface(128, 6, |u, v| {
        let (s, c) = (TAU * u).sin_cos();
        let (h, r) = (TAU * v).sin_cos();
        let radial = Vec3::new(c, 0., s);
        let normal = radial * r + Vec3::Y * h;
        Vertex::new(radial + normal * 0.005, normal)
    })?;
    let spark = Geometry::sphere(1., 8)?;
    for (i, color) in [Vec3::new(0.08, 1., 0.78), ice, amber]
        .into_iter()
        .enumerate()
    {
        let phase = i as f32 * TAU / 3.;
        let orbit = scene
            .add("orbit")
            .rotate(
                Quat::from_rotation_z(phase)
                    * Quat::from_rotation_x(0.42)
                    * Quat::from_rotation_y(phase),
            )
            .scale(Vec3::splat(2.18 + 0.1 * i as f32))
            .with(Spin(1.1 + 0.31 * i as f32))
            .id();
        scene
            .child(orbit, "path")?
            .with(Mesh::new(ring.clone(), Material::glow(color * 0.36)));
        scene
            .child(orbit, "electron")?
            .at(1., 0., 0.)
            .scale(Vec3::splat(0.065))
            .with(Mesh::new(ball.clone(), Material::glow(color * 3.)));
        for j in 1..=16 {
            let (s, c) = (j as f32 * 0.061).sin_cos();
            let fade = 1. - j as f32 / 18.;
            scene
                .child(orbit, "trail")?
                .at(c, 0., s)
                .scale(Vec3::splat(0.032 * fade))
                .with(Mesh::new(spark.clone(), Material::glow(color * fade)));
        }
    }
    host::run("Atom", atom)
}
