//! Lit 3D shader showcase gallery with architectural stage, directional shadows,
//! and animated orbiting torus, sphere, and cylinder sculptures.

use crate::materials::STATIC_MESH_COUNT;
use anyhow::Result;
use std::f32::consts::TAU;
use vela::prelude::*;

pub const CLEAR_COLOR: Vec3 = Vec3::new(0.015, 0.022, 0.038);
pub const DEFAULT_ORBIT: f32 = 0.58;
pub const DEFAULT_ZOOM: f32 = 10.6;
pub const CAMERA_TARGET: Vec3 = Vec3::new(0.0, 1.85, 0.0);

#[derive(Clone, Copy, Debug)]
pub struct OrbiterSpec {
    pub id: Object,
    pub base_angle: f32,
    pub radius: f32,
    pub height: f32,
    pub bob_phase: f32,
    pub spin_speed: f32,
}

pub struct GalleryScene {
    pub scene: Scene,
    pub camera: Object,
    pub hero_torus: Object,
    pub hero_sphere: Object,
    pub orbiters: Vec<OrbiterSpec>,
    pub orbit: f32,
    pub zoom: f32,
}

/// Parametric closed torus around the Y axis with outward `du x dv` winding.
pub fn torus_geometry(major_r: f32, minor_r: f32, seg_u: u32, seg_v: u32) -> Result<Geometry> {
    let geom = Geometry::surface(seg_u, seg_v, |u, v| {
        let (sin_t, cos_t) = if u == 1.0 {
            (0.0, 1.0)
        } else {
            (u * TAU).sin_cos()
        };
        let (sin_p, cos_p) = if v == 1.0 {
            (0.0, 1.0)
        } else {
            (v * TAU).sin_cos()
        };
        let normal = Vec3::new(cos_t * cos_p, -sin_p, sin_t * cos_p);
        let ring = major_r + minor_r * cos_p;
        let position = Vec3::new(ring * cos_t, -minor_r * sin_p, ring * sin_t);
        Vertex::new(position, normal)
    })?;
    Ok(geom)
}

pub fn camera_eye(zoom: f32, orbit: f32) -> Vec3 {
    Quat::from_rotation_y(orbit) * Vec3::new(0.0, 0.40, 1.0).normalize() * zoom
        + Vec3::new(0.0, 0.9, 0.0)
}

pub fn make_material(hex: u32, roughness: f32, metalness: f32) -> Material {
    Material {
        color: Color::hex(hex),
        roughness,
        metalness,
        emissive: Vec3::ZERO,
    }
}

pub fn build_gallery() -> Result<GalleryScene> {
    let mut scene = Scene::new();
    scene.background = CLEAR_COLOR;
    scene.reserve(24);

    let eye = camera_eye(DEFAULT_ZOOM, DEFAULT_ORBIT);
    let camera = scene
        .add("camera")
        .at(eye.x, eye.y, eye.z)
        .look_at(CAMERA_TARGET)
        .with(Camera::perspective(42.0, 0.1, 160.0))
        .id();

    scene.add("sun").at(7.5, 11.5, 6.5).with(
        DirectionalLight::new(Vec3::new(1.0, 0.96, 0.90), 4.6)
            .with_target(Vec3::new(0.0, 0.8, 0.0))
            .with_shadows(true)
            .with_shadow_extent(10.5),
    );
    scene.add("sky").with(HemisphereLight::new(
        Vec3::new(0.24, 0.36, 0.58),
        Vec3::new(0.06, 0.07, 0.10),
        1.0,
    ));

    // Static architecture occupies Mesh rows 0..STATIC_MESH_COUNT (no vertex wave displacement).
    let floor_geom = Geometry::box_geometry(28.0, 0.3, 28.0)?;
    let floor_mesh = Mesh::new(floor_geom, make_material(0x1c2333, 0.78, 0.08)).with_shadows(false);
    scene
        .add("stage_floor")
        .at(0.0, -0.15, 0.0)
        .with(floor_mesh);

    let plinth_geom = Geometry::cylinder_geometry(2.8, 3.1, 0.24, 64)?;
    let plinth_mesh = Mesh::new(plinth_geom, make_material(0x262f42, 0.55, 0.25));
    scene
        .add("center_pedestal")
        .at(0.0, 0.12, 0.0)
        .with(plinth_mesh);

    let pillar_geom = Geometry::box_geometry(0.52, 4.2, 0.52)?;
    let pillar_mat = make_material(0x2b3448, 0.65, 0.15);
    let pillar_count = STATIC_MESH_COUNT.saturating_sub(2);
    for idx in 0..pillar_count {
        let angle = idx as f32 * (TAU / pillar_count as f32) + 0.28;
        let x = angle.cos() * 6.6;
        let z = angle.sin() * 6.6;
        scene
            .add(format!("pillar_{idx}"))
            .at(x, 2.1, z)
            .rotate(Quat::from_rotation_y(-angle))
            .with(Mesh::new(pillar_geom.clone(), pillar_mat));
    }

    // Animated hero sculptures occupy Mesh rows >= STATIC_MESH_COUNT.
    let hero_torus_geom = torus_geometry(1.40, 0.44, 72, 36)?;
    let hero_torus = scene
        .add("hero_torus")
        .at(0.0, 2.25, 0.0)
        .with(Mesh::new(
            hero_torus_geom,
            make_material(0xd8e4f8, 0.22, 0.85),
        ))
        .id();

    let hero_sphere_geom = Geometry::sphere_geometry(0.68, 64, 32)?;
    let hero_sphere = scene
        .add("hero_sphere")
        .at(0.0, 2.25, 0.0)
        .with(Mesh::new(
            hero_sphere_geom,
            make_material(0xf0b260, 0.18, 0.90),
        ))
        .id();

    let orb_sphere = Geometry::sphere_geometry(0.62, 48, 24)?;
    let orb_torus = torus_geometry(0.58, 0.22, 48, 24)?;
    let orb_cyl = Geometry::cylinder_geometry(0.36, 0.52, 1.35, 48)?;

    let defs: [(&str, Geometry, Material, f32, f32); 6] = [
        (
            "orb_sphere_sapphire",
            orb_sphere.clone(),
            make_material(0x4ea8f5, 0.22, 0.78),
            1.75,
            0.55,
        ),
        (
            "orb_torus_emerald",
            orb_torus.clone(),
            make_material(0x42d9a4, 0.20, 0.80),
            2.15,
            -0.62,
        ),
        (
            "orb_cylinder_platinum",
            orb_cyl.clone(),
            make_material(0xe8dfd0, 0.19, 0.88),
            1.65,
            0.48,
        ),
        (
            "orb_sphere_rose",
            orb_sphere,
            make_material(0xf27d9b, 0.24, 0.82),
            2.05,
            -0.52,
        ),
        (
            "orb_torus_amethyst",
            orb_torus,
            make_material(0xa474f5, 0.22, 0.85),
            1.80,
            0.66,
        ),
        (
            "orb_cylinder_bronze",
            orb_cyl,
            make_material(0xd98c4a, 0.26, 0.86),
            2.10,
            -0.44,
        ),
    ];

    let mut orbiters = Vec::with_capacity(defs.len());
    for (idx, (name, geom, mat, height, spin_speed)) in defs.into_iter().enumerate() {
        let base_angle = idx as f32 * (TAU / 6.0);
        let radius = 3.85;
        let id = scene
            .add(name)
            .at(base_angle.cos() * radius, height, base_angle.sin() * radius)
            .with(Mesh::new(geom, mat))
            .id();
        orbiters.push(OrbiterSpec {
            id,
            base_angle,
            radius,
            height,
            bob_phase: idx as f32 * 1.05,
            spin_speed,
        });
    }

    let mut gallery = GalleryScene {
        scene,
        camera,
        hero_torus,
        hero_sphere,
        orbiters,
        orbit: DEFAULT_ORBIT,
        zoom: DEFAULT_ZOOM,
    };
    gallery.update(0.0, false);
    gallery.scene.update_world();
    Ok(gallery)
}

impl GalleryScene {
    pub fn update(&mut self, anim_time: f32, camera_override: bool) {
        if let Ok(tr) = self.scene.transform_mut(self.hero_torus) {
            tr.position = Vec3::new(0.0, 2.25, 0.0);
            tr.rotation = Quat::from_rotation_y(anim_time * 0.45)
                * Quat::from_rotation_x(0.55 + (anim_time * 0.35).sin() * 0.18);
        }
        if let Ok(tr) = self.scene.transform_mut(self.hero_sphere) {
            tr.position = Vec3::new(0.0, 2.25 + (anim_time * 1.4).sin() * 0.10, 0.0);
            tr.rotation = Quat::from_rotation_y(-anim_time * 0.65);
        }
        for orb in &self.orbiters {
            let angle = orb.base_angle + anim_time * 0.22;
            let bob = (anim_time * 1.3 + orb.bob_phase).sin() * 0.16;
            if let Ok(tr) = self.scene.transform_mut(orb.id) {
                tr.position = Vec3::new(
                    angle.cos() * orb.radius,
                    orb.height + bob,
                    angle.sin() * orb.radius,
                );
                tr.rotation =
                    Quat::from_rotation_y(anim_time * orb.spin_speed) * Quat::from_rotation_z(0.28);
            }
        }
        if !camera_override && let Ok(tr) = self.scene.transform_mut(self.camera) {
            tr.position = camera_eye(self.zoom, self.orbit);
            tr.look_at(CAMERA_TARGET, Vec3::Y);
        }
    }
}
