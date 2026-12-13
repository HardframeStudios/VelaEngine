//! One kinetic sculpture shared by the CPU, offscreen GPU and desktop examples.
use std::{f32::consts::TAU, time::Duration};
use vela::prelude::*;

pub const CLEAR: Vec3 = Vec3::new(0.009, 0.016, 0.042);
pub const SHADOW: u32 = 1024;
pub use anyhow::Result;

pub struct Spin(pub f32);
struct Turntable;
impl Plugin for Turntable {
    fn build(self, app: &mut App) {
        app.add_system(Stage::Update, |w| {
            let dt = w.time.delta_seconds();
            w.scene.animate::<Spin>(|_, t, s| {
                t.rotation = (t.rotation * Quat::from_rotation_y(s.0 * dt)).normalize();
            });
        });
    }
}

pub struct Garden {
    pub app: App,
    pub camera: Object,
    pub sun: Object,
    pub view: RenderList,
    pub shadows: RenderList,
    pub light: Light,
}
impl Garden {
    /// Shared simulation, lighting and views before adding a demonstration scene.
    pub fn stage() -> Self {
        let mut app = App::new();
        app.add_plugin(Turntable);
        let scene = &mut app.world.scene;
        let camera = scene
            .add("camera")
            .at(6.4, 5.6, 9.0)
            .look_at(Vec3::Y * 0.12)
            .with(Camera::perspective(40_f32.to_radians(), 0.1, 80.))
            .id();
        let light = Light {
            direction: Vec3::new(-0.55, 0.85, 0.42).normalize(),
            ..Default::default()
        };
        let p = light.direction * 12.;
        let sun = scene
            .add("sun")
            .at(p.x, p.y, p.z)
            .look_at(Vec3::ZERO)
            .with(Camera::orthographic(12., 0.1, 24.))
            .id();
        Self {
            app,
            camera,
            sun,
            light,
            view: RenderList::new(),
            shadows: RenderList::new(),
        }
    }
    pub fn new() -> Result<Self> {
        let mut garden = Self::stage();
        let scene = &mut garden.app.world.scene;
        let cube = Geometry::cube(1.)?;
        let ball = Geometry::sphere(1., 36)?;
        let bronze = Material::metal(Vec3::new(0.98, 0.48, 0.13), 0.27);
        let mint = Vec3::new(0.04, 0.69, 0.55);
        let coral = Vec3::new(0.98, 0.12, 0.05);
        for z in -7..=7 {
            for x in -7..=7 {
                let d = (x * x + z * z) as f32;
                if d > 54. {
                    continue;
                }
                let h = 0.36 + 0.18 * (d * 1.72).sin();
                let tint = Vec3::new(0.062, 0.12, 0.205) * (0.91 + 0.18 * ((x + z) & 1) as f32);
                scene
                    .add("basalt")
                    .at(x as f32 * 0.54, -h * 0.5, z as f32 * 0.54)
                    .scale(Vec3::new(0.518, h, 0.518))
                    .with(Mesh::new(cube.clone(), tint));
            }
        }
        let ring = Geometry::surface(96, 12, |u, v| {
            let (s, c) = (u * TAU).sin_cos();
            let (h, r) = (v * TAU).sin_cos();
            let outward = Vec3::new(c, 0., s);
            let n = outward * r + Vec3::Y * h;
            Vertex::new(outward + 0.024 * n, n)
        })?;
        let pivot = scene.add("orrery").at(0., 1.82, 0.).with(Spin(0.34)).id();
        scene
            .child(pivot, "heart")?
            .scale(Vec3::splat(0.78))
            .with(Mesh::new(
                ball.clone(),
                Material {
                    color: coral,
                    roughness: 0.24,
                    metallic: 0.36,
                    ..Default::default()
                },
            ));
        for (j, tilt) in [-0.95, 0.25, 1.23].into_iter().enumerate() {
            let radius = 1.18 + 0.23 * j as f32;
            let orbit = scene
                .child(pivot, "orbit")?
                .rotate(Quat::from_rotation_z(tilt) * Quat::from_rotation_x(0.4))
                .with(Spin(j as f32 * 0.32 + 0.38))
                .id();
            scene
                .child(orbit, "inlay")?
                .scale(Vec3::splat(radius))
                .with(Mesh::new(ring.clone(), bronze));
            for k in 0..3 {
                let (s, c) = (TAU * k as f32 / 3. + j as f32 * 0.77).sin_cos();
                let material = if k == 0 {
                    Material::glow(Vec3::new(3., 1.25, 0.28))
                } else {
                    mint.into()
                };
                scene
                    .child(orbit, "moon")?
                    .at(radius * c, 0., radius * s)
                    .scale(Vec3::splat(0.21 - 0.04 * k as f32))
                    .with(Mesh::new(ball.clone(), material));
            }
        }
        for i in 0..36 {
            let angle = TAU * i as f32 / 36.;
            let (s, c) = angle.sin_cos();
            let h = 0.18 + 0.8 * (1. - c * 0.55 - s * 0.8) * (0.6 + 0.4 * (angle * 5.).sin());
            scene
                .add("chime")
                .at(3.32 * s, h * 0.5, 3.32 * c)
                .scale(Vec3::new(0.28, h, 0.28))
                .rotate(Quat::from_rotation_y(angle))
                .with(Mesh::new(
                    cube.clone(),
                    if i % 3 == 0 { bronze } else { mint.into() },
                ));
        }
        Ok(garden)
    }
    pub fn step(&mut self, dt: Duration, width: u32, height: u32) -> Result<()> {
        self.app.step(dt);
        let scene = &self.app.world.scene;
        self.view.extract(scene, self.camera, width, height)?;
        self.shadows.extract(scene, self.sun, SHADOW, SHADOW)?;
        Ok(())
    }
}
