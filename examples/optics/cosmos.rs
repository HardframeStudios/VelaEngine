use anyhow::Result;
use std::f32::consts::{PI, TAU};
use vela::{gpu::wgpu as w, prelude::*};

pub const PIVOT: Vec3 = Vec3::new(0., 2.42, 0.);
pub const FOV: f32 = 35.;

pub fn hash(mut n: u32) -> f32 {
    n ^= n >> 16;
    n = n.wrapping_mul(0x7feb352d);
    n ^= n >> 15;
    n = n.wrapping_mul(0x846ca68b);
    n ^= n >> 16;
    n as f32 / u32::MAX as f32
}
fn noise(p: Vec2) -> f32 {
    let i = p.floor();
    let f = p - p.floor();
    let t = f * f * (3. - 2. * f);
    let h = (i.x as i32 + i.y as i32 * 3571) as u32;
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    mix(
        mix(hash(h), hash(h.wrapping_add(1)), t.x),
        mix(hash(h.wrapping_add(3571)), hash(h.wrapping_add(3572)), t.x),
        t.y,
    )
}
fn clouds(mut p: Vec2) -> f32 {
    let mut n = 0.;
    let mut w = 0.5;
    for _ in 0..7 {
        n += noise(p) * w;
        p = Vec2::new(p.x - p.y, p.x + p.y) * 1.48;
        w *= 0.53;
    }
    n
}
/// Generate a lat/long sky once, so reflected and refracted paths can see
/// stars and gas outside the viewport. Pixels are encoded in sRGB.
pub fn universe(device: &w::Device, queue: &w::Queue) -> w::TextureView {
    let (width, height) = (4096u32, 2048u32);
    let mut pixels = vec![0u8; (width * height * 4) as usize];
    std::thread::scope(|scope| {
        for (band, rows) in pixels.chunks_mut(128 * width as usize * 4).enumerate() {
            scope.spawn(move || {
                for (id, rgba) in rows.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let i = id as u32 + band as u32 * 128 * width;
                    let x = (i % width) as f32 / width as f32 * TAU - PI;
                    let y = (0.5 - (i / width) as f32 / height as f32) * PI;
                    let p = Vec2::new(x, y - 0.22 * x.sin()) * 5.;
                    let n = clouds(p + Vec2::splat(1.8 * clouds(p * 0.76)));
                    let band = (-((p.y - 0.3 + n * 0.7) * 1.1).abs()).exp();
                    let gas = (n * 1.36).powi(5) * band;
                    let blue = Vec3::new(0.022, 0.20, 0.41);
                    let red = Vec3::new(0.54, 0.084, 0.086);
                    let dust =
                        blue.lerp(red, ((x * 3. + n * 3.).sin() * 0.65 + 0.28).clamp(0., 1.));
                    let mut c = Vec3::new(0.013, 0.023, 0.055) + dust * gas;
                    let star = hash(i ^ 23742);
                    if star > 0.994 {
                        c += Vec3::new(0.74, 0.85, 1.)
                            * ((star - 0.994) / 0.006).powi(8)
                            * (0.5 + band);
                    }
                    // Narrow bands of starlight behind the camera catch the rims.
                    if x.abs() > 1.35 {
                        c += Vec3::new(0.34, 0.65, 1.)
                            * (-90. * (y - 0.35 - 0.23 * (5. * x).sin()).abs()).exp();
                    }
                    rgba.copy_from_slice(&[
                        (c.x * 255.) as u8,
                        (c.y * 255.) as u8,
                        (c.z * 255.) as u8,
                        255,
                    ]);
                }
            });
        }
    });
    let size = w::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let tex = device.create_texture(&w::TextureDescriptor {
        label: Some("Perseus nebula"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format: w::TextureFormat::Rgba8UnormSrgb,
        usage: w::TextureUsages::COPY_DST | w::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    queue.write_texture(
        tex.as_image_copy(),
        &pixels,
        w::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * width),
            rows_per_image: Some(height),
        },
        size,
    );
    tex.create_view(&Default::default())
}

pub struct Ribbons {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}
impl Ribbons {
    fn new(count: usize) -> Self {
        Self {
            vertices: Vec::with_capacity(count * 4),
            indices: Vec::with_capacity(count * 6),
        }
    }
    fn quad(&mut self, center: Vec3, u: Vec3, v: Vec3) {
        let i = self.vertices.len() as u32;
        self.vertices.extend(
            [
                center - u - v,
                center + u - v,
                center + u + v,
                center - u + v,
            ]
            .map(|p| Vertex::new(p, Vec3::Y)),
        );
        self.indices.extend([i, i + 1, i + 2, i, i + 2, i + 3]);
    }
    fn mesh(self, color: Vec3) -> Result<Mesh> {
        Ok(Mesh::new(
            Geometry::new(self.vertices, self.indices)?,
            Material::glow(color),
        )
        .with_double_sided(true))
    }
}

pub struct Orbit(pub f32);
pub struct Prism;

pub fn advance(scene: &mut Scene, time: f32) {
    scene.animate::<Orbit>(|_, transform, phase| {
        let a = phase.0 + time * 0.16;
        let (s, c) = a.sin_cos();
        transform.position = Vec3::new(3.98 * c, 0.22 + 0.14 * (a * 3.).sin(), 3.2 * s);
    });
    scene.animate::<Prism>(|_, transform, _| {
        transform.rotation =
            Quat::from_rotation_z(-0.78) * Quat::from_rotation_x(0.64 * (time * 0.48).sin());
    });
}

pub fn build(scene: &mut Scene) -> Result<(Object, Object, Object)> {
    let camera = scene
        .add("Spectrometer")
        .at(0., PIVOT.y + 1.76, 8.4)
        .look_at(PIVOT)
        .with(Camera::perspective(FOV, 0.05, 120.))
        .id();
    let sun = scene
        .add("White dwarf")
        .at(-3.8, 8., -3.4)
        .with(DirectionalLight::new(Vec3::new(1., 0.93, 0.87), 6.4))
        .id();
    scene.add("Deep space").with(HemisphereLight::new(
        Vec3::new(0.15, 0.23, 0.43),
        Vec3::new(0.04, 0.02, 0.08),
        0.72,
    ));
    let bench = scene.add("Optical bench").id();
    scene
        .child(bench, "Photonic plate")?
        .at(0., -0.09, 0.)
        .with(Mesh::new(
            Geometry::cylinder_geometry(4.72, 4.69, 0.18, 384)?,
            Material {
                color: Vec3::new(0.005, 0.011, 0.024),
                metalness: 0.87,
                roughness: 0.28,
                ..Default::default()
            },
        ));
    let mut dial = Ribbons::new(8192);
    for r in [0.54, 1.45, 1.49, 2.48, 3.45, 3.48, 4.43, 4.61, 4.68] {
        for i in 0..768 {
            let (s, c) = (TAU * i as f32 / 768.).sin_cos();
            let v = Vec3::new(s, 0., c);
            dial.quad(
                v * r + Vec3::Y * 0.003,
                v * (if r > 4.6 { 0.009 } else { 0.003 }),
                v.cross(Vec3::Y) * (r * PI / 767.),
            );
        }
    }
    for i in 0..360 {
        let (s, c) = (TAU * i as f32 / 360.).sin_cos();
        let v = Vec3::new(s, 0., c);
        let h = if i % 10 == 0 { 0.078 } else { 0.024 };
        dial.quad(
            v * (4.4 - h) + Vec3::Y * 0.004,
            v * h,
            v.cross(Vec3::Y) * 0.006,
        );
    }
    scene
        .child(bench, "Radial graticule")?
        .with(dial.mesh(Vec3::new(0.033, 0.17, 0.32))?);
    let clear = Dielectric::default();
    let materials = [
        (
            "Spectral core",
            Vec3::new(0., 0.58, -0.55),
            Vec3::splat(0.42),
            0.,
            Dielectric {
                ior: 1.37,
                dispersion: 1.45,
                film_ior: 2.16,
                film_nm: 385.,
                focus: 0.66,
                ..clear
            }
            .attenuate(Vec3::new(0.57, 0.88, 0.98), 2.),
        ),
        (
            "Solar amber",
            Vec3::new(-1.88, 0.52, -0.69),
            Vec3::splat(0.33),
            0.,
            Dielectric {
                ior: 1.52,
                dispersion: 1.8,
                focus: 0.5,
                ..clear
            }
            .attenuate(Vec3::new(1., 0.37, 0.078), 0.81),
        ),
        (
            "Cryogenic scattering",
            Vec3::new(1.88, 0.52, -0.69),
            Vec3::splat(0.33),
            0.,
            Dielectric {
                roughness: 0.76,
                scattering: Vec3::new(0.32, 0.85, 1.6),
                anisotropy: 0.35,
                focus: 0.18,
                ..clear
            }
            .attenuate(Vec3::new(0.22, 0.83, 1.), 0.7),
        ),
        (
            "Internal reflection",
            Vec3::new(3.55, 0.72, -0.18),
            Vec3::new(0.21, 0.48, 0.32),
            -0.78,
            Dielectric {
                ior: 1.77,
                dispersion: 3.5,
                film_ior: 2.31,
                film_nm: 555.,
                focus: 0.28,
                ..clear
            }
            .attenuate(Vec3::new(0.87, 0.37, 1.), 0.8),
        ),
        (
            "Iridescent satellite",
            Vec3::new(-3.55, 0.72, -0.18),
            Vec3::splat(0.35),
            0.,
            Dielectric {
                ior: 1.24,
                film_ior: 2.45,
                film_nm: 610.,
                focus: 0.32,
                ..clear
            },
        ),
    ];
    for (name, p, r, tilt, material) in materials {
        let node = scene
            .child(bench, name)?
            .at(p.x, p.y, p.z)
            .scale(r)
            .rotate(Quat::from_rotation_z(tilt))
            .with(material);
        if tilt != 0. {
            node.with(Prism);
        }
    }
    for i in 0..144 {
        let a = TAU * i as f32 / 144.;
        let (s, c) = a.sin_cos();
        let radius = if i % 12 == 0 {
            0.105
        } else {
            0.024 + hash(i) * 0.025
        };
        scene
            .child(bench, "Quantum bead")?
            .with(Orbit(a))
            .at(3.98 * c, 0.22 + 0.14 * (a * 3.).sin(), 3.2 * s)
            .scale(Vec3::splat(radius))
            .with(Dielectric {
                casts_shadow: false,
                film_ior: 2.2,
                film_nm: 300. + hash(i) * 450.,
                ..clear
            });
    }
    Ok((camera, sun, bench))
}
