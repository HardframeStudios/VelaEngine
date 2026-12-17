use anyhow::Result;
use std::f32::consts::{PI, TAU};
use vela::{gpu::wgpu as w, prelude::*};

pub const PIVOT: Vec3 = Vec3::new(0., 1.58, 0.);
pub const DUST: usize = 96_000;

fn hash(mut n: u32) -> f32 {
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
                    if star > 0.988 {
                        c += Vec3::new(0.74, 0.85, 1.)
                            * ((star - 0.988) / 0.012).powi(8)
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
pub struct Stream(pub f32);
pub struct Prism;

pub fn advance(scene: &mut Scene, time: f32) {
    scene.animate::<Orbit>(|_, transform, phase| {
        let a = phase.0 + time * 0.16;
        let (s, c) = a.sin_cos();
        transform.position = Vec3::new(3.88 * c, 1.75 + 0.73 * (a * 3.).sin(), 3.2 * s);
    });
    scene.animate::<Stream>(|_, transform, rate| {
        transform.rotation = Quat::from_rotation_z(0.22)
            * Quat::from_rotation_x(0.11)
            * Quat::from_rotation_y(time * rate.0);
    });
    scene.animate::<Prism>(|_, transform, _| {
        transform.rotation =
            Quat::from_rotation_z(-0.78) * Quat::from_rotation_x(0.64 * (time * 0.48).sin());
    });
}

pub fn build(scene: &mut Scene) -> Result<(Object, Object)> {
    let camera = scene
        .add("Spectrometer")
        .at(0., 3.34, 8.4)
        .look_at(PIVOT)
        .with(Camera::perspective(35., 0.05, 120.))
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
    scene
        .add("Photonic plate")
        .at(0., -0.09, 0.)
        .with(Mesh::new(
            Geometry::cylinder_geometry(4.72, 4.69, 0.18, 384)?,
            Material {
                color: Vec3::new(0.019, 0.032, 0.063),
                metalness: 0.46,
                roughness: 0.64,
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
        .add("Radial graticule")
        .with(dial.mesh(Vec3::new(0.12, 0.74, 1.4))?);
    for (group, color) in [
        Vec3::new(5., 1.38, 0.31),
        Vec3::new(0.84, 0.23, 0.094),
        Vec3::new(0.042, 0.22, 0.78),
        Vec3::new(0.34, 0.62, 0.97),
    ]
    .into_iter()
    .enumerate()
    {
        let mut dust = Ribbons::new(DUST / 4);
        for i in 0..DUST / 4 {
            let seed = (group * DUST / 4 + i) as u32 * 13;
            let u = hash(seed + 1);
            let r = 1.15 + group as f32 * 0.84 + u * u * 3.72;
            let angle = TAU * hash(seed + 2);
            let (s, c) = angle.sin_cos();
            let spiral = (angle * 4. + r * 3.9).sin();
            let h =
                (hash(seed + 3) + hash(seed + 4) - 1.) * (0.062 + u * u * 0.28) + 0.055 * spiral;
            let p = Vec3::new(r * c, h, r * s);
            let extent = (0.003 + hash(seed + 5).powi(4) * 0.008) * (1. - 0.62 * u);
            dust.quad(
                p,
                Vec3::new(-s, 0., c) * extent * (3.8 + hash(seed + 6) * 7.),
                Vec3::Y * extent,
            );
        }
        scene
            .add("Accretion stream")
            .at(0., 1.03, -7.9)
            .rotate(Quat::from_rotation_z(0.22) * Quat::from_rotation_x(0.11))
            .with(dust.mesh(color)?)
            .with(Stream(0.24 / (group + 1) as f32));
    }
    // Coherent cyclotron orbits behind the core make the inversion and RGB
    // separation easy to follow even with the sun paused.
    for (tilt, color) in [
        (0.43, Vec3::new(0.14, 1.55, 2.6)),
        (-0.52, Vec3::new(3.1, 0.68, 0.18)),
    ] {
        let mut orbit = Ribbons::new(2048);
        for i in 0..2048 {
            let (s, c) = (TAU * i as f32 / 2048.).sin_cos();
            let p = Vec3::new(3.35 * c, 1.04 * s, 0.);
            let tangent = Vec3::new(-3.35 * s, 1.04 * c, 0.);
            orbit.quad(
                p,
                tangent * (PI / 2046.),
                tangent.cross(Vec3::Z).normalize() * 0.005,
            );
        }
        scene
            .add("Flux loop")
            .at(0., 1.66, -1.75)
            .rotate(Quat::from_rotation_z(tilt))
            .with(orbit.mesh(color)?);
    }
    let clear = Dielectric::default();
    let materials = [
        (
            "Spectral core",
            PIVOT,
            Vec3::splat(1.26),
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
            Vec3::new(-2.32, 1.06, 0.64),
            Vec3::splat(0.69),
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
            Vec3::new(2.57, 0.95, 0.64),
            Vec3::splat(0.61),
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
            Vec3::new(2.03, 2.36, -0.47),
            Vec3::new(0.44, 1.03, 0.58),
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
            Vec3::new(-1.96, 2.73, -0.7),
            Vec3::splat(0.43),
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
            .add(name)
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
            .add("Quantum bead")
            .with(Orbit(a))
            .at(3.88 * c, 1.75 + 0.73 * (a * 3.).sin(), 3.2 * s)
            .scale(Vec3::splat(radius))
            .with(Dielectric {
                casts_shadow: false,
                film_ior: 2.2,
                film_nm: 300. + hash(i) * 450.,
                ..clear
            });
    }
    Ok((camera, sun))
}
