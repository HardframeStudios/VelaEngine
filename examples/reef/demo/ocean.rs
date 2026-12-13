use super::{Options, Result};
use anyhow::Context;
use std::{f32::consts::TAU, path::Path, time::Instant};
use vela::prelude::*;

pub const SHADOW: u32 = 2048;
pub const CLEAR: Vec3 = Vec3::new(0.0024, 0.106, 0.225);

pub struct Ocean {
    pub app: App,
    pub camera: Object,
    pub sun: Object,
    pub light: Light,
    pub bytes: usize,
    pub load_ms: f64,
}
struct School(f32);
struct Swimmer {
    heading: f32,
    phase: f32,
    speed: f32,
    amplitude: f32,
    height: f32,
}
struct Current;
impl Plugin for Current {
    fn build(self, app: &mut App) {
        app.add_system(Stage::Update, |w| {
            let t = w.time.elapsed().as_secs_f32();
            if w.time.delta().is_zero() && w.time.frame() > 1 {
                return;
            }
            w.scene.animate::<School>(|_, tr, speed| {
                tr.rotation = Quat::from_rotation_y(t * speed.0);
            });
            w.scene.animate::<Swimmer>(|_, tr, s| {
                let a = s.phase + t * s.speed;
                let (rise, slope) = a.sin_cos();
                tr.position.y = s.height + s.amplitude * rise;
                tr.rotation = Quat::from_rotation_y(s.heading + 0.16 * (a * 2.7).sin())
                    * Quat::from_rotation_z(0.16 * slope);
            });
        });
    }
}

fn load(dir: &Path, name: &str, total: &mut usize) -> Result<Geometry> {
    let path = dir.join(name);
    let bytes = std::fs::read(&path).with_context(|| path.display().to_string())?;
    let mesh = vela::obj::decode(&bytes).with_context(|| path.display().to_string())?;
    *total += bytes.len();
    println!(
        "  {name:16} {:6} bytes  {:4} verts  {:4} triangles",
        bytes.len(),
        mesh.vertices().len(),
        mesh.indices().len() / 3
    );
    Ok(mesh)
}
fn floor(x: f32, z: f32) -> f32 {
    0.48 * (x * 0.49 + z * 0.23).sin() + 0.26 * (x * 0.84 - z * 0.63).sin() + 0.25 * (z * 1.2).cos()
}
impl Ocean {
    pub fn new(opts: &Options) -> Result<Self> {
        let start = Instant::now();
        let mut bytes = 0;
        let mut asset = |name: &str| load(&opts.assets, name, &mut bytes);
        let fish =
            Mesh::new(asset("tang.obj")?, Vec3::ONE).with_lod(asset("tang-low.obj")?, 0.17)?;
        let ray = asset("manta.obj")?;
        let coral = asset("coral.obj")?;
        let rock = asset("basalt.obj")?;
        let load_ms = start.elapsed().as_secs_f64() * 1000.;
        let mut app = App::new();
        app.add_plugin(Current);
        let scene = &mut app.world.scene;
        scene.reserve(opts.fish + 3200);
        let camera = scene
            .add("diver")
            .with(Camera::perspective(1.01, 0.08, 100.))
            .id();
        let light = Light {
            direction: Vec3::new(-0.52, 0.91, 0.31).normalize(),
            sky: Vec3::new(0.26, 0.55, 0.76),
            ground: Vec3::new(0.11, 0.19, 0.24),
            radiance: Vec3::new(4.6, 4.9, 4.7),
        };
        let p = light.direction * 44. + Vec3::Y * 3.;
        let sun = scene
            .add("sun")
            .at(p.x, p.y, p.z)
            .look_at(Vec3::Y * 3.)
            .with(Camera::orthographic(56., 0.1, 90.))
            .id();
        let sand = Geometry::surface(192, 192, |u, v| {
            let (x, z) = ((u - 0.5) * 112., (v - 0.5) * 112.);
            let n = Vec3::new(
                floor(x - 0.02, z) - floor(x + 0.02, z),
                0.04,
                floor(x, z - 0.02) - floor(x, z + 0.02),
            );
            Vertex::new(Vec3::new(x, floor(x, z), z), n.normalize())
        })?;
        scene
            .add("sand")
            .with(Mesh::new(sand, Vec3::new(0.53, 0.43, 0.29)));
        let mut seed = 0x6a09_e667_u32;
        let mut rng = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 16777216.
        };
        // Outcrops alternate with open sand. A cluster shares one anchor.
        for _ in 0..320 {
            let a = TAU * rng();
            let r = 3. + 27. * rng().sqrt();
            let (x, z) = (r * a.sin(), r * a.cos());
            let y = floor(x, z);
            let anchor = scene
                .add("atoll")
                .at(x, y - 0.18, z)
                .rotate(Quat::from_rotation_y(a))
                .scale(Vec3::splat(0.48 + 1.48 * rng()))
                .id();
            scene
                .child(anchor, "basalt")?
                .with(Mesh::new(rock.clone(), Vec3::new(0.065, 0.11, 0.14)));
            for _ in 0..4 {
                let color = Vec3::new(1., 0.064, 0.05).lerp(Vec3::new(0.82, 0.19, 0.83), rng());
                scene
                    .child(anchor, "fan")?
                    .at(rng() - 0.5, 0.38, rng() - 0.5)
                    .rotate(Quat::from_rotation_y(TAU * rng()))
                    .scale(Vec3::splat(0.38 + rng() * 0.57))
                    .with(Mesh::new(
                        coral.clone(),
                        Material {
                            color,
                            emission: color * 0.29,
                            ..Default::default()
                        },
                    ));
            }
        }
        let palette = [
            Vec3::new(1., 0.44, 0.016),
            Vec3::new(0.03, 0.82, 0.95),
            Vec3::new(0.36, 0.27, 1.),
            Vec3::new(1., 0.168, 0.045),
        ];
        const SCHOOLS: usize = 32;
        for j in 0..SCHOOLS {
            let root = scene.add("gyre").with(School(0.065 + 0.19 * rng())).id();
            let offset = TAU * (j as f32 * 0.618034).fract();
            let radius = 5. + (j % 8) as f32 * 2.86;
            let mid = 2.8 + 7.5 * rng();
            for _ in (j..opts.fish).step_by(SCHOOLS) {
                let spread = rng() * 2. - 1.;
                let a = offset + spread * 0.96;
                let width = (1. - spread * spread).sqrt();
                let r = radius + width * 4.6 * (rng() - 0.5);
                let height = (mid + width * 3.9 * (rng() - 0.5) + (a * 3.).sin()).max(1.5);
                let mut mesh = fish.clone();
                let color = palette[j % 4] * (0.52 + 0.62 * rng());
                mesh.material = Material {
                    color,
                    roughness: 0.29,
                    metallic: 0.23,
                    emission: color * 0.26,
                };
                scene
                    .child(root, "")?
                    .at(r * a.sin(), height, r * a.cos())
                    .scale(Vec3::splat(0.19 + 0.28 * rng()))
                    .with(mesh)
                    .with(Swimmer {
                        heading: a,
                        height,
                        phase: a * 7. + rng(),
                        speed: 1.6 + 0.48 * rng(),
                        amplitude: 0.38,
                    });
            }
        }
        let pod = scene.add("rays").with(School(0.26)).id();
        for i in 0..7 {
            let a = i as f32 * 0.86;
            let height = 4.6 + 1.45 * (a * 3.).sin();
            scene
                .child(pod, "manta")?
                .at(8. * a.sin(), height, 8. * a.cos())
                .scale(Vec3::splat(1.42))
                .with(Mesh::new(ray.clone(), Vec3::new(0.065, 0.17, 0.345)))
                .with(Swimmer {
                    heading: a,
                    height,
                    phase: a,
                    speed: 1.22,
                    amplitude: 0.65,
                });
        }
        println!(
            "loaded {bytes} bytes in {load_ms:.2} ms | {} nodes | {} swimmers",
            scene.len(),
            opts.fish + 7
        );
        Ok(Self {
            app,
            camera,
            sun,
            light,
            bytes,
            load_ms,
        })
    }
    pub fn position_camera(&mut self, zoom: f32, orbit: f32, lod: bool) -> Result<()> {
        let scene = &mut self.app.world.scene;
        let tr = scene.transform_mut(self.camera)?;
        tr.position = Vec3::new(
            zoom * orbit.sin(),
            7.6 + 2.2 * (orbit * 0.63).sin(),
            zoom * orbit.cos(),
        );
        tr.look_at(Vec3::Y * 4.15, Vec3::Y);
        for camera in [self.camera, self.sun] {
            scene
                .get_mut::<Camera>(camera)
                .context("missing reef camera")?
                .lod_pixels = if lod { 4. } else { 0. };
        }
        Ok(())
    }
}
