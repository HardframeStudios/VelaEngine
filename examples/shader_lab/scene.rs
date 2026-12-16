//! A tilted gas giant, a divided equatorial ring system and three satellites.
use anyhow::Result;
use std::f32::consts::TAU;
use vela::prelude::*;

pub const DEFAULT_ORBIT: f32 = 0.0;
pub const DEFAULT_PITCH: f32 = 0.29;
pub const DEFAULT_ZOOM: f32 = 10.5;
pub const ZOOM_RANGE: std::ops::RangeInclusive<f32> = 5.6..=22.0;
pub const CAMERA_TARGET: Vec3 = Vec3::ZERO;
pub const TILT: f32 = 0.34;
// Mesh rows: sky, planet, annuli, satellites. Gaps are real, including in the depth pass.
pub const RINGS: [(f32, f32); 7] = [
    (2.52, 2.60),
    (2.64, 2.94),
    (2.96, 3.54),
    (3.66, 3.99),
    (4.02, 4.08),
    (4.15, 4.20),
    (4.30, 4.335),
];

pub struct Moon {
    pub id: Object,
    pub radius: f32,
    pub phase: f32,
    pub inclination: f32,
}

pub struct GalleryScene {
    pub scene: Scene,
    pub camera: Object,
    pub planet: Object,
    pub sky: Object,
    pub rings: Vec<Object>,
    pub moons: Vec<Moon>,
    pub orbit: f32,
    pub pitch: f32,
    pub zoom: f32,
}

pub fn make_material(hex: u32, roughness: f32) -> Material {
    Material {
        color: Color::hex(hex),
        roughness,
        metalness: 0.0,
        emissive: Vec3::ZERO,
    }
}

pub fn build_gallery() -> Result<GalleryScene> {
    let mut scene = Scene::new();
    scene.reserve(16);
    let camera = scene
        .add("camera")
        .with(Camera::perspective(42.0, 0.05, 160.0))
        .id();
    scene.add("sun").at(-7.5, 1.35, 4.0).with(
        DirectionalLight::new(Vec3::new(1.0, 0.89, 0.76), 5.0)
            .with_target(CAMERA_TARGET)
            .with_shadows(true)
            .with_shadow_extent(6.0),
    );
    scene.add("starlight").with(HemisphereLight::new(
        Vec3::new(0.027, 0.048, 0.09),
        Vec3::new(0.008, 0.012, 0.03),
        1.0,
    ));
    // Tile the sky in the mesh so the mapped PBR and custom paths see the
    // same angular texel density (longitude covers twice the latitude).
    let dome = Geometry::sphere_geometry(90.0, 64, 32)?;
    let sky_uvs = dome
        .uvs()
        .ok_or_else(|| anyhow::anyhow!("missing dome UVs"))?
        .iter()
        .map(|[u, v]| [u * 6., v * 3.])
        .collect();
    let sky = scene
        .add("nebula")
        .with(Mesh::new(dome.with_uvs(sky_uvs)?, make_material(0x010309, 1.0)).with_shadows(false))
        .id();
    let planet = scene
        .add("gas_giant")
        .with(Mesh::new(
            Geometry::sphere_geometry(2.06, 160, 80)?,
            make_material(0xf2bd82, 0.78),
        ))
        .id();
    let tilt = Quat::from_rotation_z(TILT);
    let mut rings = Vec::with_capacity(RINGS.len());
    for (index, (inner, outer)) in RINGS.into_iter().enumerate() {
        let annulus = Geometry::surface(384, 1, |u, v| {
            let (s, c) = (u.fract() * TAU).sin_cos();
            Vertex::new(
                Vec3::new(c, 0.0, s) * (inner + v * (outer - inner)),
                Vec3::Y,
            )
        })?;
        let color = [
            0x765b50, 0x927669, 0xf2d2af, 0xafa099, 0xf3daba, 0x95786c, 0xb0a094,
        ][index];
        rings.push(
            scene
                .add(format!("ring_{index}"))
                .rotate(tilt)
                .with(Mesh::new(annulus, make_material(color, 0.95)))
                .id(),
        );
    }
    let mut moons = Vec::with_capacity(3);
    for (name, size, radius, phase, inclination) in [
        ("rime", 0.29, 4.86, 3.57, 0.68),
        ("ember", 0.17, 4.62, 0.63, -0.42),
        ("pearl", 0.095, 5.20, 2.84, -0.83),
    ] {
        let id = scene
            .add(name)
            .with(Mesh::new(
                Geometry::sphere_geometry(size, 48, 24)?,
                make_material(0xc5d7e8, 0.88),
            ))
            .id();
        moons.push(Moon {
            id,
            radius,
            phase,
            inclination,
        });
    }
    let mut gallery = GalleryScene {
        scene,
        camera,
        planet,
        sky,
        rings,
        moons,
        orbit: DEFAULT_ORBIT,
        pitch: DEFAULT_PITCH,
        zoom: DEFAULT_ZOOM,
    };
    gallery.update(0.0, false);
    gallery.scene.update_world();
    Ok(gallery)
}

impl GalleryScene {
    /// Preserve horizontal room for the outer rings when the window is narrow.
    pub fn fit_viewport(&mut self, width: u32, height: u32) {
        let aspect = width.max(1) as f32 / height.max(1) as f32;
        let half_angle = 21.0_f32.to_radians();
        let fov = 2.0
            * (half_angle.tan() * (1.32 / aspect).max(1.0))
                .atan()
                .to_degrees();
        if let Some(camera) = self.scene.get_mut::<Camera>(self.camera) {
            camera.projection =
                Camera::perspective(fov.min(145.0), camera.near, camera.far).projection;
        }
    }

    pub fn update(&mut self, time: f32, camera_override: bool) {
        let tilt = Quat::from_rotation_z(TILT);
        if let Ok(tr) = self.scene.transform_mut(self.planet) {
            tr.rotation = tilt * Quat::from_rotation_y(time * 0.095);
        }
        for moon in &self.moons {
            // Circular Kepler orbits: angular velocity scales with r^(-3/2).
            let angle = moon.phase + time * (3.6 / moon.radius.powi(3)).sqrt();
            let plane = tilt * Quat::from_rotation_x(moon.inclination);
            if let Ok(tr) = self.scene.transform_mut(moon.id) {
                tr.rotation = plane * Quat::from_rotation_y(-angle);
                tr.position = tr.rotation * Vec3::X * moon.radius;
            }
        }
        if !camera_override && let Ok(tr) = self.scene.transform_mut(self.camera) {
            tr.position = Quat::from_rotation_y(self.orbit)
                * Quat::from_rotation_x(-self.pitch)
                * Vec3::Z
                * self.zoom;
            tr.look_at(CAMERA_TARGET, Vec3::Y);
        }
    }
}
