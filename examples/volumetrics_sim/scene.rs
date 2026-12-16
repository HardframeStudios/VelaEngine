//! Atmospheric temple-canyon testbed for Vela's 5 volumetric & fog implementations:
//! sunlit stone colonnades (casting crepuscular shafts), valley terrain, glowing lanterns,
//! closed-form Local Fog Volumes (quadratic sphere, Gaussian erf, OBB doorway mist), and WeatherZones.

use anyhow::Result;
use vela::{
    lighting::{
        LightingSettings, STAGE_ALL, STAGE_ALL_WITH_VOLUMETRICS, STAGE_FROXEL_FOG, STAGE_GOD_RAYS,
        STAGE_HEIGHT_FOG, STAGE_LOCAL_FOG,
    },
    prelude::*,
};

pub const SUN: Vec3 = Vec3::new(-0.72, 0.32, -0.58);
pub const SKY: Vec3 = Vec3::new(0.16, 0.29, 0.53);
pub const EARTH: Vec3 = Vec3::new(0.08, 0.065, 0.055);
pub const PRESET_COUNT: usize = 6;

#[derive(Clone, Copy, Debug)]
pub struct VolumetricPreset {
    pub id: usize,
    pub short_name: &'static str,
    pub description: &'static str,
    pub stages: u32,
}

pub const PRESETS: [VolumetricPreset; PRESET_COUNT] = [
    VolumetricPreset {
        id: 1,
        short_name: "1: Koschmieder + SkyDissolve",
        description: "Impl 1: Beer-Lambert / Koschmieder visibility + iX-Ray quadratic sky-dissolve",
        stages: STAGE_ALL | STAGE_HEIGHT_FOG,
    },
    VolumetricPreset {
        id: 2,
        short_name: "2: DualHeight + Mie23",
        description: "Impl 2: Dual-layer exponential height fog + Jendersie-d'Eon (SIGGRAPH 2023) Mie",
        stages: STAGE_ALL | STAGE_HEIGHT_FOG,
    },
    VolumetricPreset {
        id: 3,
        short_name: "3: Analytic Local Fog",
        description: "Impl 3: Zero-raymarch Local Fog Volumes (Quadratic + Gaussian erf + OBB) + SIMD cull",
        stages: STAGE_ALL | STAGE_HEIGHT_FOG | STAGE_LOCAL_FOG,
    },
    VolumetricPreset {
        id: 4,
        short_name: "4: CSM God-Rays + JBU",
        description: "Impl 4: Half-res pre-split CSM shadow-space shafts + bounded spot shafts + 2x2 JBU",
        stages: STAGE_ALL | STAGE_HEIGHT_FOG | STAGE_GOD_RAYS,
    },
    VolumetricPreset {
        id: 5,
        short_name: "5: 3D Froxel + Far Handoff",
        description: "Impl 5: Unified 16x16x64 3D Froxels + HZB early-exit + multi-scatter + far handoff",
        stages: STAGE_ALL | STAGE_HEIGHT_FOG | STAGE_LOCAL_FOG | STAGE_FROXEL_FOG,
    },
    VolumetricPreset {
        id: 6,
        short_name: "6: All 5 Combined",
        description: "Unified stack: Froxels + Half-Res God-Rays JBU + Analytic LFVs + Dual-Layer Mie",
        stages: STAGE_ALL_WITH_VOLUMETRICS,
    },
];

pub struct VolumetricWorld {
    pub scene: Scene,
    pub camera: Object,
    pub sun: Object,
    pub lantern_nodes: Vec<Object>,
    pub mist_nodes: Vec<Object>,
    pub time: f32,
}

/// Apply one of the 6 volumetric presets (`preset_idx` in `0..PRESET_COUNT`) to `settings`.
pub fn apply_preset(settings: &mut LightingSettings, preset_idx: usize, droplet_um: f32) {
    let idx = preset_idx.min(PRESET_COUNT - 1);
    let preset = PRESETS[idx];
    settings.stages = preset.stages;
    settings.fog_density = 0.0;
    settings.csm.max_distance = 140.0;
    settings.csm.distribution_ratio = 2.6;
    settings.csm.cascade_count = 4;
    settings.exposure = 1.05;
    settings.surface_grain = 0.72;

    match idx {
        0 => {
            settings.fog =
                FogSettings::from_koschmieder_visibility(190.0, Vec3::new(0.32, 0.44, 0.62));
            settings.fog.sky_dissolve = 0.85;
            settings.fog.sun_inscatter_intensity = 0.9;
            settings.fog.phase = PhaseModel::Schlick { g: 0.68 };
        }
        1 => {
            settings.fog = FogSettings::dual_layer_valley(0.022, 1.5, 0.11, droplet_um);
            settings.fog.sun_inscatter_intensity = 1.45;
            settings.fog.sky_dissolve = 0.35;
        }
        2 => {
            settings.fog = FogSettings::dual_layer_valley(0.010, 1.0, 0.12, droplet_um);
            settings.fog.sun_inscatter_intensity = 0.9;
        }
        3 => {
            settings.fog = FogSettings::dual_layer_valley(0.012, 1.2, 0.10, droplet_um);
            settings.god_rays = GodRayConfig {
                intensity: 1.25,
                max_distance: 135.0,
                steps: 24,
                extinction: 0.014,
                local_light_steps: 8,
                depth_sigma: 0.02,
            };
        }
        4 => {
            settings.fog = FogSettings::dual_layer_valley(0.018, 1.8, 0.095, droplet_um);
            settings.froxel_fog = FroxelFogConfig {
                tile_pixel_shift: 4,
                z_slices: 64,
                log_z_scale: 16.0,
                max_distance: 120.0,
                history_weight: 0.90,
                multi_scatter_octaves: 2,
                multi_scatter_attenuation: 0.5,
                multi_scatter_contribution: 0.5,
                multi_scatter_eccentricity: 0.65,
                tricubic_upsample: false,
            };
        }
        _ => {
            settings.fog = FogSettings::dual_layer_valley(0.007, 1.1, 0.16, droplet_um);
            settings.god_rays = GodRayConfig {
                intensity: 0.85,
                max_distance: 135.0,
                steps: 20,
                extinction: 0.012,
                local_light_steps: 8,
                depth_sigma: 0.02,
            };
            settings.froxel_fog = FroxelFogConfig {
                tile_pixel_shift: 4,
                z_slices: 64,
                log_z_scale: 16.0,
                max_distance: 120.0,
                history_weight: 0.90,
                multi_scatter_octaves: 2,
                multi_scatter_attenuation: 0.5,
                multi_scatter_contribution: 0.5,
                multi_scatter_eccentricity: 0.65,
                tricubic_upsample: false,
            };
        }
    }
    settings.fog.inscatter_color = Vec3::new(0.086, 0.18, 0.31);
    settings.fog.sun_inscatter_intensity *= 0.36;
    settings.fog.sun_angular_radius = 0.012;
}

/// Build the sunlit stone-arch canyon & mist valley scene.
pub fn build_world() -> Result<VolumetricWorld> {
    let mut scene = Scene::new();
    scene.background = Vec3::new(0.14, 0.24, 0.42);

    let camera = scene
        .add("camera")
        .at(0.0, 5.2, 28.0)
        .look_at(Vec3::new(0.0, 4.2, -16.0))
        .with(Camera::perspective(55.0, 0.2, 600.0))
        .id();

    // Low-angle golden sun streaming diagonally through the stone colonnade for vivid shafts.
    let sun_dir = SUN.normalize();
    let sun = scene
        .add("sun")
        .at(sun_dir.x * 80.0, sun_dir.y * 80.0, sun_dir.z * 80.0)
        .with(DirectionalLight::new(Vec3::new(1.0, 0.63, 0.32), 4.3).with_source_radius(0.005115))
        .id();
    scene
        .add("hemi")
        .with(HemisphereLight::new(SKY, EARTH, 1.0));

    // Ground basin and distant canyon walls.
    let floor_geo = Geometry::box_geometry(280.0, 1.0, 280.0)?;
    #[cfg(not(all(feature = "textured-geometry", feature = "texture-rgba8")))]
    let floor = Mesh::new(
        floor_geo,
        Material {
            color: Vec3::new(0.065, 0.126, 0.15),
            roughness: 0.31,
            ..Default::default()
        },
    );
    #[cfg(all(feature = "textured-geometry", feature = "texture-rgba8"))]
    let floor = {
        let uvs = floor_geo
            .vertices()
            .iter()
            .map(|v| [v.position[0] / 3.5, -v.position[2] / 3.5])
            .collect();
        Mesh::new(
            floor_geo.with_uvs(uvs)?,
            Material {
                roughness: 1.,
                ..Default::default()
            },
        )
        .with_material_id(0)
    };
    scene
        .add("basin_floor")
        .at(0.0, -0.5, -40.0)
        .with(floor.as_static());

    // Broken sandstone skyline. A tapered radial profile keeps the foot buried
    // even on the tallest instance and closes the summit at v = 1.
    let cliff = |u: f32, v: f32| {
        let a = u * std::f32::consts::TAU;
        let (s, c) = a.sin_cos();
        let folds = (a * 7. + v).sin() + 0.53 * (a * 17. - 2. * v).cos() + 0.21 * (a * 31.).sin();
        let radius = (1. - v.powi(3)).max(0.).sqrt() * (1. - 0.36 * v + folds * 0.13);
        Vec3::new(
            27. * c * radius,
            v * 42. - 23. + 5. * folds * radius,
            16. * s * radius,
        )
    };
    let ridge_geo = Geometry::surface(112, 20, |u, v| {
        let point = cliff(u, v);
        let tangent = cliff(u + 0.001, v) - cliff(u - 0.001, v);
        let up = cliff(u, v + 0.001) - cliff(u, v - 0.001);
        Vertex::new(point, up.cross(tangent).normalize_or(Vec3::Y))
    })?;
    let ridge_mat = Material {
        color: Vec3::new(0.30, 0.28, 0.25),
        roughness: 0.88,
        ..Default::default()
    };
    for (idx, &(x, y, z, yaw)) in [
        (-46.0, 11.0, -45.0, 0.25),
        (46.0, 13.0, -52.0, -0.3),
        (-32.0, 15.0, -108.0, 0.12),
        (28.0, 17.0, -118.0, -0.18),
        (0.0, 20.0, -152.0, 0.0),
    ]
    .iter()
    .enumerate()
    {
        scene
            .add(format!("ridge_{idx}"))
            .at(x, y, z)
            .rotate(Quat::from_rotation_y(yaw))
            .with(Mesh::new(ridge_geo.clone(), ridge_mat).as_static());
    }

    // Colonnade pillars + cross-lintels generating strong crepuscular shadow shafts.
    let pillar_geo = Geometry::cylinder_geometry(0.73, 0.96, 13.5, 16)?;
    let collar = Geometry::cylinder_geometry(1.04, 1.04, 0.24, 32)?;
    let plinth = Geometry::box_geometry(2.35, 0.82, 2.35)?;
    let bronze = Material {
        color: Vec3::new(0.87, 0.47, 0.15),
        metalness: 0.88,
        roughness: 0.24,
        ..Default::default()
    };
    let lintel_geo = Geometry::box_geometry(2.0, 1.2, 6.2)?;
    let arch_geo = Geometry::box_geometry(16.0, 1.6, 2.2)?;
    let stone_mat = Material {
        color: Vec3::new(0.26, 0.27, 0.29),
        roughness: 0.78,
        ..Default::default()
    };
    for row in 0..8 {
        let z = 14.0 - row as f32 * 8.5;
        for side in [-1.0f32, 1.0] {
            let x = side * 7.8;
            scene
                .add(format!("pillar_{row}_{side}"))
                .at(x, 6.75, z)
                .with(
                    Mesh::new(pillar_geo.clone(), stone_mat)
                        .with_surface_detail(SurfaceDetail::WeatheredStone)
                        .as_static(),
                );
            for y in [0.41, 13.09] {
                scene
                    .add("capital")
                    .at(x, y, z)
                    .with(Mesh::new(plinth.clone(), stone_mat).as_static());
            }
            for y in [0.96, 1.34, 12.19, 12.55] {
                scene
                    .add("gilt collar")
                    .at(x, y, z)
                    .with(Mesh::new(collar.clone(), bronze).as_static());
            }
            if row < 7 {
                scene
                    .add(format!("lintel_{row}_{side}"))
                    .at(x, 13.9, z - 4.25)
                    .with(Mesh::new(lintel_geo.clone(), stone_mat).as_static());
            }
        }
        if (row & 1) == 0 {
            scene
                .add(format!("arch_{row}"))
                .at(0.0, 14.2, z)
                .with(Mesh::new(arch_geo.clone(), stone_mat).as_static());
        }
    }

    // Central hero obelisk + metallic sphere.
    let obelisk_geo = Geometry::box_geometry(2.4, 9.0, 2.4)?;
    scene
        .add("obelisk")
        .at(0.0, 4.5, -24.0)
        .rotate(Quat::from_rotation_y(0.4))
        .with(Mesh::new(
            obelisk_geo,
            Material {
                color: Vec3::new(0.44, 0.47, 0.50),
                roughness: 0.52,
                ..Default::default()
            },
        ));
    // Two inclined meridians frame the solar relic without blocking the aisle.
    let meridian = Geometry::surface(128, 10, |u, v| {
        let (s, c) = (std::f32::consts::TAU * u).sin_cos();
        let (z, r) = (std::f32::consts::TAU * v).sin_cos();
        let radial = Vec3::new(c, s, 0.);
        let n = radial * r + Vec3::Z * z;
        Vertex::new(radial * 2.38 + n * 0.078, n)
    })?;
    for angle in [-0.76, 0.76] {
        scene
            .add("solar meridian")
            .at(0., 10.6, -24.)
            .rotate(Quat::from_rotation_z(0.52) * Quat::from_rotation_y(angle))
            .with(
                Mesh::new(
                    meridian.clone(),
                    Material {
                        emissive: Vec3::new(2.1, 0.65, 0.07),
                        ..bronze
                    },
                )
                .as_static(),
            );
    }
    let orb_geo = Geometry::sphere_geometry(1.5, 64, 32)?;
    scene.add("hero_orb").at(0.0, 10.6, -24.0).with(Mesh::new(
        orb_geo.clone(),
        Material {
            color: Vec3::new(0.85, 0.72, 0.48),
            metalness: 0.85,
            roughness: 0.16,
            emissive: Vec3::new(0.76, 0.18, 0.018),
        },
    ));

    // Warm lanterns (`PointLight` + `SpotLight`) to illuminate 3D froxels & local light shafts.
    let lantern_geo = Geometry::sphere_geometry(0.32, 12, 8)?;
    let mut lantern_nodes = Vec::with_capacity(12);
    for i in 0..6usize {
        let z = 8.0 - i as f32 * 10.0;
        let side = if (i & 1) == 0 { -5.2 } else { 5.2 };
        let col = if (i % 3) == 0 {
            Vec3::new(1.0, 0.58, 0.24)
        } else if (i % 3) == 1 {
            Vec3::new(0.32, 0.78, 1.0)
        } else {
            Vec3::new(0.95, 0.38, 0.62)
        };
        let id = scene
            .add(format!("lantern_{i}"))
            .at(side, 3.2, z)
            .with(Mesh::new(
                lantern_geo.clone(),
                Material {
                    color: col,
                    emissive: col * 3.0,
                    ..Default::default()
                },
            ))
            .with(PointLight::new(col, 24.0, 22.0))
            .id();
        lantern_nodes.push(id);
    }
    // Overhead temple spotlight cone.
    scene.add("sanctuary_spot").at(0.0, 13.0, -14.0).with(
        SpotLight::new(Vec3::new(1.0, 0.85, 0.55), 48.0, 32.0, 0.42, 0.35)
            .with_target(Vec3::new(0.0, 0.0, -18.0)),
    );

    // Closed-form Analytical Local Fog Volumes (all 3 mathematical shapes represented!).
    let mut mist_nodes = Vec::with_capacity(12);
    for (idx, &(x, y, z, rx, ry, rz, shape_id)) in [
        (-4.5, 2.2, 4.0, 6.5, 4.0, 6.5, 0u32),
        (5.5, 2.6, -4.0, 7.0, 4.5, 7.0, 1u32),
        (0.0, 2.4, -14.0, 8.5, 4.2, 6.0, 2u32),
        (-9.0, 3.0, -24.0, 9.5, 5.5, 9.5, 1u32),
        (9.5, 2.8, -32.0, 8.5, 5.0, 8.5, 0u32),
        (0.0, 3.6, -44.0, 12.0, 6.0, 9.0, 2u32),
    ]
    .iter()
    .enumerate()
    {
        let mut lfv = match shape_id {
            0 => LocalFogVolume::sphere_quadratic(0.052, Vec3::new(0.84, 0.90, 1.0)),
            1 => LocalFogVolume::sphere_gaussian(0.063, Vec3::new(0.95, 0.88, 0.78)),
            _ => LocalFogVolume::box_height(0.041, 1.4, Vec3::new(0.76, 0.88, 0.98)),
        };
        lfv.height_density = if shape_id == 0 {
            0.04
        } else {
            lfv.height_density
        };
        lfv.emissive = if idx == 2 {
            Vec3::new(0.006, 0.012, 0.025)
        } else {
            Vec3::ZERO
        };
        let id = scene
            .add(format!("local_fog_{idx}"))
            .at(x, y, z)
            .scale(Vec3::new(rx, ry, rz))
            .with(lfv)
            .id();
        mist_nodes.push(id);
    }

    // Spatial WeatherZone inside the deeper sanctuary (iX-Ray CEnvModifier).
    let zone = WeatherZone {
        shape: WeatherZoneShape::Sphere { radius: 22.0 },
        weight: 0.75,
        density_override: Some(0.032),
        color_override: Some(Vec3::new(0.24, 0.36, 0.56)),
        droplet_um_override: Some(22.0),
        god_ray_intensity_override: Some(1.45),
    };
    scene
        .add("sanctuary_weather_zone")
        .at(0.0, 4.0, -34.0)
        .with(zone);

    scene.update_world();
    Ok(VolumetricWorld {
        scene,
        camera,
        sun,
        lantern_nodes,
        mist_nodes,
        time: 0.0,
    })
}

/// Aim the camera at the sunlit canyon, bright hero orb, and lanterns, with a gentle
/// deterministic drift. Used only by `--post` mode so regular demos stay unchanged.
pub fn step_post_camera(world: &mut VolumetricWorld, dolly: f32, yaw: f32) {
    let t = world.time;
    let sway = (t * 0.32).sin();
    let bob = (t * 0.47).cos();
    let pos = Vec3::new(
        1.5 + sway * 2.0,
        5.3 + bob * 0.22,
        27.0 + dolly + (t * 0.21).cos() * 1.2,
    );
    let look = pos
        + glam::Quat::from_rotation_y(yaw)
            * (Vec3::new(-15.0 + sway * 4.5, 11.2 + bob * 0.5, -12.0 + dolly) - pos);
    if let Ok(xf) = world.scene.transform_mut(world.camera) {
        xf.position = pos;
        xf.look_at(look, Vec3::Y);
    }
    world.scene.update_world();
}

/// Gently animate lanterns and drifting Local Fog Volume pockets.
pub fn step_world(world: &mut VolumetricWorld, dt: f32) {
    world.time += dt;
    let t = world.time;
    for (i, &id) in world.lantern_nodes.iter().enumerate() {
        if let Ok(xf) = world.scene.transform_mut(id) {
            xf.position.y = 3.2 + (t * 1.4 + i as f32 * 1.1).sin() * 0.45;
        }
    }
    for (i, &id) in world.mist_nodes.iter().enumerate() {
        if let Ok(xf) = world.scene.transform_mut(id) {
            xf.position.y = 2.4 + (t * 0.5 + i as f32 * 0.8).sin() * 0.35;
        }
    }
    world.scene.update_world();
}
