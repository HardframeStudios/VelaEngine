//! Four distinct rendering stress-test scenarios for `examples/render_methods/`:
//! 1. `overdraw-foliage`: ~32,000 overlapping woodland meshes + Sunset Clouds + fog + god rays.
//! 2. `virtual-terrain`: 2.0M-triangle mountain range as watertight virtualized DAG clusters.
//! 3. `many-lights`: Architectural plaza with N (default 256) dynamic point & spot lights.
//! 4. `pbr-materials`: Glossy metal / satin plastic / rough stone + fine silhouettes + PBR textures.

#[cfg(all(feature = "advanced-lighting", feature = "texture-rgba8"))]
use crate::assets::install_pbr_material_table;
use crate::assets::{
    build_canopy_cluster_geometry, build_fern_geometry, build_grass_tuft_geometry,
    build_rock_geometry, tag_pbr_material,
};
use anyhow::Result;
use std::f32::consts::{FRAC_PI_2, TAU};
use vela::{
    gpu::wgpu as w,
    lighting::{
        FogFalloffCurve, FogSettings, GodRayConfig, LightingPipeline, LightingSettings, PhaseModel,
        STAGE_ALL, STAGE_GOD_RAYS, STAGE_HEIGHT_FOG, SunsetClouds,
    },
    prelude::*,
};

/// Selectable benchmark and interactive showcase scenarios.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScenarioId {
    OverdrawFoliage,
    VirtualTerrain,
    ManyLights,
    PbrMaterials,
}

impl ScenarioId {
    pub const ALL: [Self; 4] = [
        Self::OverdrawFoliage,
        Self::VirtualTerrain,
        Self::ManyLights,
        Self::PbrMaterials,
    ];

    pub const fn key(self) -> &'static str {
        match self {
            Self::OverdrawFoliage => "overdraw-foliage",
            Self::VirtualTerrain => "virtual-terrain",
            Self::ManyLights => "many-lights",
            Self::PbrMaterials => "pbr-materials",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::OverdrawFoliage => "Overdraw Foliage",
            Self::VirtualTerrain => "Virtual Terrain (DAG)",
            Self::ManyLights => "Many Lights Plaza",
            Self::PbrMaterials => "PBR Materials Showcase",
        }
    }

    pub fn from_key(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "overdraw-foliage" | "foliage" | "overdraw" | "woodland" => Some(Self::OverdrawFoliage),
            "virtual-terrain" | "terrain" | "dag" | "virtual" => Some(Self::VirtualTerrain),
            "many-lights" | "lights" | "plaza" | "courtyard" => Some(Self::ManyLights),
            "pbr-materials" | "pbr" | "materials" | "showcase" => Some(Self::PbrMaterials),
            _ => None,
        }
    }

    pub const fn next(self) -> Self {
        match self {
            Self::OverdrawFoliage => Self::VirtualTerrain,
            Self::VirtualTerrain => Self::ManyLights,
            Self::ManyLights => Self::PbrMaterials,
            Self::PbrMaterials => Self::OverdrawFoliage,
        }
    }
}

/// Configurable parameters for constructing benchmark scenarios.
#[derive(Clone, Copy, Debug)]
pub struct ScenarioConfig {
    pub local_lights: usize,
    pub terrain_grid: u32,
    pub cluster_triangles: u32,
    pub pbr_tex_size: usize,
}

impl Default for ScenarioConfig {
    fn default() -> Self {
        Self {
            local_lights: 256,
            terrain_grid: 1000,
            cluster_triangles: 128,
            pbr_tex_size: 256,
        }
    }
}

/// Deterministic camera orbit parameters for interactive preview and `--moving` benchmarks.
#[derive(Clone, Copy, Debug)]
pub struct OrbitSpec {
    pub target: Vec3,
    pub radius: f32,
    pub height: f32,
    pub height_bob: f32,
    pub speed: f32,
    pub initial_angle: f32,
}

/// Fully constructed scene, camera, lighting settings, and static metadata.
pub struct BuiltScenario {
    pub id: ScenarioId,
    pub scene: Scene,
    pub camera: Object,
    pub orbit: OrbitSpec,
    pub settings: LightingSettings,
    pub occlusion: bool,
    pub mesh_count: usize,
    pub triangle_count: u64,
    pub local_light_count: usize,
    pub dag_groups: u32,
    pub build_ms: f64,
    pub has_material_table: bool,
}

/// Deterministic fast LCG PRNG for reproducible scene layouts across runs.
#[derive(Clone, Copy, Debug)]
pub struct Rng {
    pub state: u64,
}

impl Rng {
    pub const fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9e37_79b9_7f4a_7c15,
        }
    }
    pub fn next_u64(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.state
    }
    pub fn f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32()
    }
}

/// Dielectric `Material` from sRGB hex + roughness.
pub fn mat_hex(hex: u32, roughness: f32) -> Material {
    Material {
        color: Color::hex(hex),
        roughness,
        metalness: 0.0,
        emissive: Vec3::ZERO,
    }
}

/// Static shadow-casting `Mesh` helper.
pub fn static_mesh(geo: Geometry, mat: impl Into<Material>) -> Mesh {
    Mesh::new(geo, mat).as_static().with_shadows(true)
}

/// Triangle count of a `Geometry`.
pub fn tri_len(geo: &Geometry) -> u64 {
    (geo.indices().len() / 3) as u64
}

/// Position and orient `camera` on its scenario orbit at `angle` radians.
pub fn set_orbit_camera(
    scene: &mut Scene,
    camera: Object,
    orbit: &OrbitSpec,
    angle: f32,
) -> Result<()> {
    let (s, c) = angle.sin_cos();
    let tr = scene.transform_mut(camera)?;
    tr.position = Vec3::new(
        orbit.target.x + orbit.radius * s,
        orbit.height + orbit.height_bob * (angle * 2.0).sin(),
        orbit.target.z + orbit.radius * c,
    );
    tr.look_at(orbit.target, Vec3::Y);
    Ok(())
}

/// Build any of the four benchmark scenarios and attach optional PBR textures to `pipe`.
pub fn build_scenario(
    id: ScenarioId,
    cfg: ScenarioConfig,
    pipe: &mut LightingPipeline,
    queue: &w::Queue,
) -> Result<BuiltScenario> {
    let t0 = vela::time::Instant::now();
    let mut built = match id {
        ScenarioId::OverdrawFoliage => build_overdraw_foliage()?,
        ScenarioId::VirtualTerrain => build_virtual_terrain(cfg)?,
        ScenarioId::ManyLights => build_many_lights(cfg.local_lights)?,
        ScenarioId::PbrMaterials => build_pbr_materials(cfg, pipe, queue)?,
    };
    built.build_ms = t0.elapsed().as_secs_f64() * 1000.0;
    set_orbit_camera(
        &mut built.scene,
        built.camera,
        &built.orbit,
        built.orbit.initial_angle,
    )?;
    pipe.settings = built.settings;
    pipe.renderer.occlusion = built
        .occlusion
        .then(|| vela::lighting::gpu::Occlusion::new(&pipe.renderer.device));
    Ok(built)
}

/// Rolling woodland elevation field for `overdraw-foliage`.
pub fn woodland_height(x: f32, z: f32) -> f32 {
    1.65 * (x * 0.055).sin() * (z * 0.048).cos() + 0.62 * (x * 0.14 + z * 0.11).sin()
        - 0.95 * (-((x * x) / 36.0)).exp()
}

/// Scenario 1: ~32,000 overlapping woodland meshes + Sunset Clouds + height fog + god rays.
pub fn build_overdraw_foliage() -> Result<BuiltScenario> {
    let mut scene = Scene::new();
    scene.reserve(32_500);
    scene.background = Vec3::new(0.24, 0.16, 0.28);

    let mut rng = Rng::new(0xF011_A6E1);
    let ground_geo = Geometry::surface(64, 64, |u, v| {
        let (x, z) = ((u - 0.5) * 160.0, (v - 0.5) * 160.0);
        let e = 0.25;
        let n = Vec3::new(
            woodland_height(x - e, z) - woodland_height(x + e, z),
            2.0 * e,
            woodland_height(x, z - e) - woodland_height(x, z + e),
        )
        .normalize();
        Vertex::new(Vec3::new(x, woodland_height(x, z), z), n)
    })?;
    let (mut mesh_count, mut tri_count) = (1usize, tri_len(&ground_geo));
    scene.add("woodland_ground").with(
        static_mesh(ground_geo, mat_hex(0x3a4327, 0.94)).with_surface_detail(SurfaceDetail::Soil),
    );

    let trunk_geo = Geometry::cylinder_geometry(0.16, 0.34, 7.6, 8)?;
    let canopy_geo = build_canopy_cluster_geometry()?;
    let fern_geo = build_fern_geometry()?;
    let grass_geo = build_grass_tuft_geometry()?;
    let rock_geo = build_rock_geometry()?;
    let (trunk_t, canopy_t, fern_t, grass_t, rock_t) = (
        tri_len(&trunk_geo),
        tri_len(&canopy_geo),
        tri_len(&fern_geo),
        tri_len(&grass_geo),
        tri_len(&rock_geo),
    );

    let trunk_m =
        static_mesh(trunk_geo, mat_hex(0x4c3726, 0.92)).with_surface_detail(SurfaceDetail::Bark);
    let rock_m = static_mesh(rock_geo, mat_hex(0x67655d, 0.89))
        .with_surface_detail(SurfaceDetail::WeatheredStone);
    let foliage_m = |geo: &Geometry, hex, rough, shadows| {
        Mesh::new(geo.clone(), mat_hex(hex, rough))
            .with_surface_detail(SurfaceDetail::Foliage)
            .with_double_sided(true)
            .as_static()
            .with_shadows(shadows)
    };
    let canopy_m =
        [0x284c26, 0x355e28, 0x4d6b2b, 0x6b5c26].map(|h| foliage_m(&canopy_geo, h, 0.72, true));
    let fern_m = [0x2e5c24, 0x3d702a].map(|h| foliage_m(&fern_geo, h, 0.68, false));
    let grass_m = [0x3a6424, 0x4d732a, 0x697831].map(|h| foliage_m(&grass_geo, h, 0.76, false));

    // 640 trees x (1 trunk + 8 overlapping canopy clusters) = 5,760 meshes.
    for t in 0..640 {
        let mut x = rng.range(-64.0, 64.0);
        let z = rng.range(-68.0, 56.0);
        if x.abs() < 4.4 && (-28.0..32.0).contains(&z) {
            x += if x >= 0.0 { 4.8 } else { -4.8 };
        }
        let y = woodland_height(x, z);
        let (h_s, r_s) = (rng.range(0.75, 1.48), rng.range(0.72, 1.25));
        let yaw = Quat::from_rotation_y(rng.range(0.0, TAU));
        let tilt = Quat::from_euler(
            glam::EulerRot::YXZ,
            rng.range(0.0, TAU),
            rng.range(-0.06, 0.06),
            rng.range(-0.06, 0.06),
        );
        scene
            .add("trunk")
            .at(x, y + 3.6 * h_s, z)
            .rotate(tilt)
            .scale(Vec3::new(r_s, h_s, r_s))
            .with(trunk_m.clone());
        mesh_count += 1;
        tri_count += trunk_t;
        for layer in 0..8 {
            let frac = layer as f32 / 7.0;
            let spread = (1.15 - frac * 0.62) * r_s;
            let angle = frac * 5.4 + rng.range(0.0, 1.2);
            let (sa, ca) = angle.sin_cos();
            scene
                .add("canopy")
                .at(
                    x + ca * 0.55 * spread,
                    y + (3.2 + frac * 5.2) * h_s,
                    z + sa * 0.55 * spread,
                )
                .rotate(yaw * Quat::from_rotation_y(angle))
                .scale(Vec3::new(spread * 1.25, spread * 0.92, spread * 1.25))
                .with(canopy_m[(t + (layer & 1)) % canopy_m.len()].clone());
            mesh_count += 1;
            tri_count += canopy_t;
        }
    }

    // 9,600 ferns + 16,000 overlapping grass tufts + 640 rocks.
    for i in 0..9_600 {
        let (x, z) = (rng.range(-56.0, 56.0), rng.range(-56.0, 44.0));
        let s = rng.range(0.55, 1.38);
        scene
            .add("fern")
            .at(x, woodland_height(x, z), z)
            .rotate(Quat::from_rotation_y(rng.range(0.0, TAU)))
            .scale(Vec3::new(s, s * rng.range(0.75, 1.2), s))
            .with(fern_m[i % fern_m.len()].clone());
        mesh_count += 1;
        tri_count += fern_t;
    }
    for i in 0..16_000 {
        let (x, z) = if i < 11_000 {
            (rng.range(-28.0, 28.0), rng.range(-32.0, 28.0))
        } else {
            (rng.range(-54.0, 54.0), rng.range(-52.0, 40.0))
        };
        let s = rng.range(0.65, 1.55);
        scene
            .add("grass")
            .at(x, woodland_height(x, z), z)
            .rotate(Quat::from_rotation_y(rng.range(0.0, TAU)))
            .scale(Vec3::new(s, s * rng.range(0.7, 1.35), s))
            .with(grass_m[i % grass_m.len()].clone());
        mesh_count += 1;
        tri_count += grass_t;
    }
    for _ in 0..640 {
        let (x, z) = (rng.range(-58.0, 58.0), rng.range(-58.0, 44.0));
        let s = rng.range(0.35, 1.55);
        scene
            .add("rock")
            .at(x, woodland_height(x, z) + s * 0.25, z)
            .rotate(Quat::from_euler(
                glam::EulerRot::YXZ,
                rng.range(0.0, TAU),
                rng.range(-0.3, 0.3),
                rng.range(-0.3, 0.3),
            ))
            .scale(Vec3::new(s, s * rng.range(0.55, 0.95), s))
            .with(rock_m.clone());
        mesh_count += 1;
        tri_count += rock_t;
    }

    let sun_dir = Vec3::new(-0.18, 0.145, -0.972).normalize();
    scene.add("sun").at_position(sun_dir * 40.0).with(
        DirectionalLight::new(Vec3::new(8.8, 3.6, 1.35), 1.0)
            .with_shadows(true)
            .with_source_radius(0.015),
    );
    scene.add("sky").with(HemisphereLight::new(
        Vec3::new(0.28, 0.22, 0.38),
        Vec3::new(0.11, 0.08, 0.05),
        1.0,
    ));
    let camera = scene
        .add("camera")
        .with(Camera::perspective(56.0, 0.2, 420.0))
        .id();

    let settings = LightingSettings {
        surface_grain: 0.9,
        stages: STAGE_ALL | STAGE_HEIGHT_FOG | STAGE_GOD_RAYS,
        fog: FogSettings {
            curve: FogFalloffCurve::Aerial,
            start_distance: 3.5,
            max_opacity: 0.84,
            inscatter_color: Vec3::new(0.21, 0.11, 0.16),
            sky_max_distance: 210.0,
            sky_fade_start: 135.0,
            sun_angular_radius: 0.015,
            sunset: Some(SunsetClouds {
                offset: Vec2::new(4.2, 1.8),
                coverage: 0.58,
            }),
            sky_dissolve: 0.30,
            sun_inscatter_intensity: 0.18,
            sun_inscatter_start: 12.0,
            phase: PhaseModel::HenyeyGreenstein { g: 0.76 },
            ..FogSettings::dual_layer_valley(0.0042, 1.2, 0.065, 10.0)
        },
        god_rays: GodRayConfig {
            intensity: 0.45,
            max_distance: 46.0,
            steps: 32,
            extinction: 0.02,
            ..Default::default()
        },
        ..Default::default()
    };

    Ok(BuiltScenario {
        id: ScenarioId::OverdrawFoliage,
        scene,
        camera,
        orbit: OrbitSpec {
            target: Vec3::new(0.0, 6.2, -16.0),
            radius: 36.0,
            height: 4.8,
            height_bob: 1.2,
            speed: 0.16,
            initial_angle: 0.0,
        },
        settings,
        occlusion: true,
        mesh_count,
        triangle_count: tri_count,
        local_light_count: 0,
        dag_groups: 0,
        build_ms: 0.0,
        has_material_table: false,
    })
}

/// Multi-octave alpine ridge elevation field for `virtual-terrain`.
pub fn mountain_height(x: f32, z: f32) -> f32 {
    74.0 * (x * 0.0115).sin() * (z * 0.0095).cos()
        + 24.0 * (x * 0.032 + z * 0.026).sin()
        + 6.2 * (x * 0.088).cos() * (z * 0.105).sin()
        + 2.4 * (x * 0.165 + z * 0.132).sin().abs() * (z * 0.21 - x * 0.055).cos()
}

/// Scenario 2: High-density 2.0M-triangle procedural mountain range as virtualized DAG clusters.
pub fn build_virtual_terrain(cfg: ScenarioConfig) -> Result<BuiltScenario> {
    const EXTENT: f32 = 1400.0;
    let grid = cfg.terrain_grid.clamp(128, 2000);
    let base_geo = Geometry::surface(grid, grid, |u, v| {
        let (x, z) = ((u - 0.5) * EXTENT, (v - 0.5) * EXTENT);
        let e = 0.6;
        let slope = Vec3::new(
            mountain_height(x - e, z) - mountain_height(x + e, z),
            2.0 * e,
            mountain_height(x, z - e) - mountain_height(x, z + e),
        );
        Vertex::new(Vec3::new(x, mountain_height(x, z), z), slope.normalize())
    })?;
    let tri_count = tri_len(&base_geo);
    let virtual_geo = base_geo.virtualized(cfg.cluster_triangles.max(16))?;
    let dag_groups = virtual_geo.dag().map_or(0, |d| d.groups.len() as u32);

    let mut scene = Scene::new();
    scene.background = Vec3::new(0.115, 0.29, 0.54);
    scene.add("virtual_mountain_range").with(
        static_mesh(virtual_geo, mat_hex(0x827764, 0.89))
            .with_surface_detail(SurfaceDetail::WeatheredStone)
            .with_clusters_enabled(true),
    );
    scene
        .add("sun")
        .at_position(Vec3::new(0.58, 0.64, 0.50).normalize() * 400.0)
        .with(DirectionalLight::new(Color::hex(0xffcc91), 6.2).with_shadows(true));
    scene.add("sky").with(HemisphereLight::new(
        Vec3::new(0.34, 0.43, 0.62),
        Vec3::new(0.14, 0.10, 0.08),
        1.0,
    ));
    let camera = scene
        .add("camera")
        .with(Camera::perspective(55.0, 0.4, 2400.0))
        .id();

    Ok(BuiltScenario {
        id: ScenarioId::VirtualTerrain,
        scene,
        camera,
        orbit: OrbitSpec {
            target: Vec3::new(0.0, 24.0, -40.0),
            radius: 280.0,
            height: 122.0,
            height_bob: 14.0,
            speed: 0.12,
            initial_angle: 0.42,
        },
        settings: LightingSettings {
            surface_grain: 0.78,
            stages: STAGE_ALL | STAGE_HEIGHT_FOG,
            clustered_shadows: true,
            fog: FogSettings {
                curve: FogFalloffCurve::Aerial,
                inscatter_color: Vec3::new(0.26, 0.33, 0.44),
                sun_angular_radius: 0.014,
                sun_inscatter_intensity: 0.075,
                sky_max_distance: 840.0,
                sky_fade_start: 560.0,
                phase: PhaseModel::HenyeyGreenstein { g: 0.62 },
                ..FogSettings::dual_layer_valley(0.0013, 0.0, 0.022, 14.0)
            },
            ..Default::default()
        },
        occlusion: true,
        mesh_count: 1,
        triangle_count: tri_count,
        local_light_count: 0,
        dag_groups,
        build_ms: 0.0,
        has_material_table: false,
    })
}

/// Scenario 3: Architectural plaza illuminated by `N` (default 256) dynamic point & spot lights.
pub fn build_many_lights(light_count: usize) -> Result<BuiltScenario> {
    let local_lights = light_count.min(2048);
    let mut scene = Scene::new();
    scene.reserve(1400 + local_lights * 2);
    scene.background = Vec3::new(0.014, 0.020, 0.042);

    let mut rng = Rng::new(0x1164_7500 + local_lights as u64);
    let (mut mesh_count, mut tri_count) = (0usize, 0u64);

    let tile_geo = Geometry::box_geometry(2.42, 0.24, 2.42)?;
    let pillar_geo = Geometry::cylinder_geometry(0.42, 0.48, 6.2, 16)?;
    let plinth_geo = Geometry::box_geometry(1.24, 0.56, 1.24)?;
    let beam_geo = Geometry::box_geometry(4.8, 0.62, 0.92)?;
    let arch_geo = Geometry::box_geometry(1.05, 0.58, 0.88)?;
    let sphere_geo = Geometry::sphere_geometry(0.72, 28, 16)?;
    let bulb_geo = Geometry::sphere_geometry(0.14, 12, 8)?;
    let (tile_t, pillar_t, plinth_t, beam_t, arch_t, sphere_t, bulb_t) = (
        tri_len(&tile_geo),
        tri_len(&pillar_geo),
        tri_len(&plinth_geo),
        tri_len(&beam_geo),
        tri_len(&arch_geo),
        tri_len(&sphere_geo),
        tri_len(&bulb_geo),
    );

    let dark_tile = static_mesh(
        tile_geo.clone(),
        Material {
            color: Color::hex(0x272b34),
            roughness: 0.34,
            metalness: 0.18,
            emissive: Vec3::ZERO,
        },
    );
    let stone_tile = static_mesh(tile_geo, mat_hex(0x524d46, 0.86))
        .with_surface_detail(SurfaceDetail::WeatheredStone);
    for gx in -12_i32..12 {
        for gz in -12_i32..12 {
            let tile = if (gx + gz) & 1 == 0 {
                dark_tile.clone()
            } else {
                stone_tile.clone()
            };
            scene
                .add("tile")
                .at((gx as f32 + 0.5) * 2.5, -0.12, (gz as f32 + 0.5) * 2.5)
                .with(tile);
            mesh_count += 1;
            tri_count += tile_t;
        }
    }

    let bronze_pillar = static_mesh(
        pillar_geo.clone(),
        Material::metal(Color::hex(0xb88652), 0.24),
    );
    let stone_pillar = static_mesh(pillar_geo, mat_hex(0x7c766d, 0.84))
        .with_surface_detail(SurfaceDetail::WeatheredStone);
    let plinth_m = static_mesh(plinth_geo, mat_hex(0x5f5a53, 0.82));
    let beam_m = static_mesh(beam_geo, mat_hex(0x6d6860, 0.78));
    let arch_m = static_mesh(arch_geo, Material::metal(Color::hex(0x9da5b5), 0.28));

    for (ring_r, count) in [(11.0_f32, 16usize), (21.0_f32, 24usize)] {
        for i in 0..count {
            let (a, na) = (
                (i as f32 / count as f32) * TAU,
                ((i + 1) as f32 / count as f32) * TAU,
            );
            let p0 = Vec3::new(ring_r * a.sin(), 0.0, ring_r * a.cos());
            let p1 = Vec3::new(ring_r * na.sin(), 0.0, ring_r * na.cos());
            let pillar = if i % 2 == 0 {
                bronze_pillar.clone()
            } else {
                stone_pillar.clone()
            };
            scene
                .add("plinth")
                .at(p0.x, 0.28, p0.z)
                .with(plinth_m.clone());
            scene.add("pillar").at(p0.x, 3.38, p0.z).with(pillar);
            scene
                .add("capital")
                .at(p0.x, 6.62, p0.z)
                .with(plinth_m.clone());
            mesh_count += 3;
            tri_count += plinth_t * 2 + pillar_t;

            let mid = (p0 + p1) * 0.5;
            let span_dir = (p1 - p0).normalize_or(Vec3::X);
            let yaw = span_dir.x.atan2(span_dir.z) + FRAC_PI_2;
            scene
                .add("lintel")
                .at(mid.x, 7.12, mid.z)
                .rotate(Quat::from_rotation_y(yaw))
                .with(beam_m.clone());
            mesh_count += 1;
            tri_count += beam_t;

            if i % 2 == 0 {
                for step in 0..5 {
                    let frac = (step as f32 / 4.0) - 0.5;
                    let ap = mid + span_dir * (frac * 3.1);
                    let ay = 6.25 + (1.0 - (frac * 2.0).powi(2)) * 0.95;
                    scene
                        .add("arch")
                        .at(ap.x, ay, ap.z)
                        .rotate(Quat::from_rotation_y(yaw))
                        .with(arch_m.clone());
                    mesh_count += 1;
                    tri_count += arch_t;
                }
            }
        }
    }

    let orb_mats = [
        Material::metal(Color::hex(0xe4b85e), 0.14),
        Material::metal(Color::hex(0xd47d5a), 0.20),
        Material::metal(Color::hex(0xc4ccd8), 0.12),
        mat_hex(0x4679a8, 0.38),
        mat_hex(0x9a4854, 0.52),
    ];
    for (ring_r, n_orbs, base_y) in [(4.5_f32, 8usize, 1.35_f32), (16.0_f32, 20usize, 1.6_f32)] {
        for i in 0..n_orbs {
            let (s, c) = ((i as f32 / n_orbs as f32) * TAU + 0.15).sin_cos();
            let pos = Vec3::new(ring_r * s, base_y, ring_r * c);
            scene
                .add("orb_pedestal")
                .at(pos.x, base_y * 0.35, pos.z)
                .scale(Vec3::new(0.75, base_y * 0.9, 0.75))
                .with(plinth_m.clone());
            scene
                .add("orb")
                .at(pos.x, pos.y + 0.55, pos.z)
                .with(static_mesh(
                    sphere_geo.clone(),
                    orb_mats[i % orb_mats.len()],
                ));
            mesh_count += 2;
            tri_count += plinth_t + sphere_t;
        }
    }
    scene
        .add("hero_sphere")
        .at(0.0, 2.1, 0.0)
        .scale(Vec3::splat(2.1))
        .with(static_mesh(
            sphere_geo,
            Material::metal(Color::hex(0xdce2ec), 0.10),
        ));
    mesh_count += 1;
    tri_count += sphere_t;

    let palette = [0xff8c3b, 0x3ad6ff, 0xff4a8d, 0xffd25a, 0x5bff9c, 0x9b6bff].map(Color::hex);
    for i in 0..local_lights {
        let r = 2.6 + ((i as f32 + 0.5) / local_lights.max(1) as f32).sqrt() * 23.5;
        let (st, ct) = (i as f32 * 2.399_963_1).sin_cos();
        let (x, z, color) = (r * ct, r * st, palette[i % palette.len()]);
        if i % 10 >= 7 {
            scene.add("spot_light").at(x, rng.range(5.4, 7.6), z).with(
                SpotLight::new(
                    color,
                    rng.range(18.0, 28.0),
                    rng.range(14.0, 20.0),
                    0.50,
                    0.35,
                )
                .with_target(Vec3::new(x * 0.85, 0.0, z * 0.85)),
            );
        } else {
            let b = scene
                .add("point_light")
                .at(x, rng.range(0.95, 5.8), z)
                .with(PointLight::new(
                    color,
                    rng.range(8.0, 15.0),
                    rng.range(8.5, 14.5),
                ));
            if i < 128 {
                b.with(
                    Mesh::new(bulb_geo.clone(), Material::glow(color * 4.5))
                        .with_shadows(false)
                        .with_contact_shadows(false),
                );
                mesh_count += 1;
                tri_count += bulb_t;
            }
        }
    }

    scene
        .add("moon")
        .at(18.0, 28.0, 14.0)
        .with(DirectionalLight::new(Color::hex(0x6b8ec8), 1.15).with_shadows(true));
    scene.add("night_sky").with(HemisphereLight::new(
        Vec3::new(0.035, 0.055, 0.11),
        Vec3::new(0.018, 0.020, 0.028),
        1.0,
    ));
    let camera = scene
        .add("camera")
        .with(Camera::perspective(52.0, 0.2, 220.0))
        .id();

    let mut settings = LightingSettings {
        stages: STAGE_ALL,
        ..Default::default()
    };
    settings.light_grid.max_lights_per_cell = 256;

    Ok(BuiltScenario {
        id: ScenarioId::ManyLights,
        scene,
        camera,
        orbit: OrbitSpec {
            target: Vec3::new(0.0, 2.8, 0.0),
            radius: 28.5,
            height: 11.2,
            height_bob: 1.8,
            speed: 0.18,
            initial_angle: 0.28,
        },
        settings,
        occlusion: true,
        mesh_count,
        triangle_count: tri_count,
        local_light_count: local_lights,
        dag_groups: 0,
        build_ms: 0.0,
        has_material_table: false,
    })
}

/// Scenario 4: Multi-material PBR gallery with glossy metals (0.12), satin plastics (0.45),
/// rough stone/wood (0.90), fine silhouette lattices, and procedural PBR `MaterialTable`.
pub fn build_pbr_materials(
    cfg: ScenarioConfig,
    pipe: &mut LightingPipeline,
    queue: &w::Queue,
) -> Result<BuiltScenario> {
    let has_material_table = {
        #[cfg(all(feature = "advanced-lighting", feature = "texture-rgba8"))]
        {
            install_pbr_material_table(pipe, queue, cfg.pbr_tex_size)?;
            true
        }
        #[cfg(not(all(feature = "advanced-lighting", feature = "texture-rgba8")))]
        {
            let _ = (cfg, pipe, queue);
            false
        }
    };

    let mut scene = Scene::new();
    scene.reserve(512);
    scene.background = Vec3::new(0.06, 0.075, 0.11);

    let floor_geo = Geometry::box_geometry(28.0, 0.4, 24.0)?;
    let wall_geo = Geometry::box_geometry(26.0, 9.0, 0.5)?;
    let plinth_geo = Geometry::box_geometry(1.75, 0.9, 1.75)?;
    let sphere_geo = Geometry::sphere_geometry(0.86, 40, 24)?;
    let cyl_geo = Geometry::cylinder_geometry(0.36, 0.42, 1.7, 28)?;
    let rod_geo = Geometry::cylinder_geometry(0.035, 0.035, 6.2, 8)?;
    let bar_geo = Geometry::box_geometry(0.06, 5.4, 0.06)?;
    let (mut mesh_count, mut tri_count) = (2usize, tri_len(&floor_geo) + tri_len(&wall_geo));
    let (plinth_t, sphere_t, cyl_t, rod_t, bar_t) = (
        tri_len(&plinth_geo),
        tri_len(&sphere_geo),
        tri_len(&cyl_geo),
        tri_len(&rod_geo),
        tri_len(&bar_geo),
    );

    scene
        .add("studio_floor")
        .at(0.0, -0.2, 0.0)
        .with(tag_pbr_material(
            static_mesh(floor_geo, mat_hex(0x464a52, 0.55)),
            2,
        ));
    let wall_mat = Material {
        color: Color::hex(0xb8c0cc),
        roughness: 0.85,
        metalness: 0.0,
        emissive: if has_material_table {
            Vec3::splat(0.85)
        } else {
            Vec3::ZERO
        },
    };
    scene
        .add("studio_wall")
        .at(0.0, 4.3, -9.2)
        .with(tag_pbr_material(static_mesh(wall_geo, wall_mat), 3));

    let metal_hex = [0xdce2ec, 0xf2c45a, 0xd97d54, 0x6b95cf, 0xd6899d];
    let satin_hex = [0xc9353c, 0x289964, 0x2d6fd6, 0xdc9a28, 0xe4dfd4];
    let rough_hex = [0x4e4b47, 0x9b8c76, 0xa8583c, 0x6e4b30, 0x8c7f6b];

    for col in 0..5 {
        let x = (col as f32 - 2.0) * 3.1;
        scene
            .add("plinth_metal")
            .at(x, 0.45, 3.2)
            .with(tag_pbr_material(
                static_mesh(plinth_geo.clone(), mat_hex(0x2c3038, 0.6)),
                2,
            ));
        scene
            .add("metal_sphere")
            .at(x, 1.76, 3.2)
            .with(tag_pbr_material(
                static_mesh(
                    sphere_geo.clone(),
                    Material::metal(Color::hex(metal_hex[col]), 0.12),
                ),
                0,
            ));
        scene
            .add("plinth_satin")
            .at(x, 0.65, -0.3)
            .scale(Vec3::new(1.0, 1.44, 1.0))
            .with(tag_pbr_material(
                static_mesh(plinth_geo.clone(), mat_hex(0x3a3e46, 0.7)),
                2,
            ));
        scene
            .add("satin_sphere")
            .at(x, 2.16, -0.3)
            .with(tag_pbr_material(
                static_mesh(sphere_geo.clone(), mat_hex(satin_hex[col], 0.45)),
                1,
            ));
        let detail = if col % 2 == 0 {
            SurfaceDetail::WeatheredStone
        } else {
            SurfaceDetail::Bark
        };
        scene
            .add("plinth_rough")
            .at(x, 0.85, -3.8)
            .scale(Vec3::new(1.0, 1.88, 1.0))
            .with(tag_pbr_material(
                static_mesh(plinth_geo.clone(), mat_hex(0x47433c, 0.90))
                    .with_surface_detail(SurfaceDetail::WeatheredStone),
                2,
            ));
        scene
            .add("rough_cylinder")
            .at(x, 2.55, -3.8)
            .with(tag_pbr_material(
                static_mesh(cyl_geo.clone(), mat_hex(rough_hex[col], 0.90))
                    .with_surface_detail(detail),
                2,
            ));
        mesh_count += 6;
        tri_count += plinth_t * 3 + sphere_t * 2 + cyl_t;
    }

    let wire_mat = Material::metal(Color::hex(0x1f242c), 0.16);
    let accent_mat = Material::metal(Color::hex(0xe2b862), 0.12);
    for side in [-1.0_f32, 1.0_f32] {
        for i in 0..14 {
            let z = -6.8 + (i as f32 / 13.0) * 11.2;
            scene
                .add("silhouette_rod")
                .at(side * 8.6, 3.0, z)
                .rotate(Quat::from_rotation_z(side * (0.28 + 0.05 * (i % 3) as f32)))
                .with(static_mesh(rod_geo.clone(), wire_mat));
            mesh_count += 1;
            tri_count += rod_t;
        }
    }
    for i in -9_i32..=9 {
        let mat = if i.abs() % 3 == 0 {
            accent_mat
        } else {
            wire_mat
        };
        for angle in [0.38_f32, -0.38_f32] {
            scene
                .add("lattice_strut")
                .at(i as f32 * 0.92, 3.1, -6.6)
                .rotate(Quat::from_rotation_z(angle))
                .with(static_mesh(bar_geo.clone(), mat));
            mesh_count += 1;
            tri_count += bar_t;
        }
    }

    scene
        .add("studio_key")
        .at(9.0, 14.0, 11.0)
        .with(DirectionalLight::new(Vec3::new(4.2, 3.9, 3.5), 1.0).with_shadows(true));
    scene.add("studio_ambient").with(HemisphereLight::new(
        Vec3::new(0.28, 0.34, 0.45),
        Vec3::new(0.11, 0.10, 0.09),
        1.0,
    ));
    let studio_lights = [
        (Vec3::new(-7.5, 4.8, 5.5), 0x46b8ff, 28.0_f32, 18.0_f32),
        (Vec3::new(7.5, 4.8, 5.5), 0xffa44a, 28.0, 18.0),
        (Vec3::new(-5.0, 5.4, -5.0), 0xff5282, 24.0, 16.0),
        (Vec3::new(5.0, 5.4, -5.0), 0x5effb0, 24.0, 16.0),
        (Vec3::new(0.0, 6.2, 2.0), 0xfff4e0, 22.0, 18.0),
        (Vec3::new(0.0, 2.8, -7.8), 0xd6e6ff, 32.0, 16.0),
    ];
    for (pos, hex, intensity, dist) in studio_lights {
        scene
            .add("studio_rim")
            .at_position(pos)
            .with(PointLight::new(Color::hex(hex), intensity, dist));
    }
    let camera = scene
        .add("camera")
        .with(Camera::perspective(46.0, 0.15, 160.0))
        .id();

    Ok(BuiltScenario {
        id: ScenarioId::PbrMaterials,
        scene,
        camera,
        orbit: OrbitSpec {
            target: Vec3::new(0.0, 1.9, -0.8),
            radius: 14.5,
            height: 4.8,
            height_bob: 0.6,
            speed: 0.22,
            initial_angle: 0.22,
        },
        settings: LightingSettings {
            surface_grain: 0.25,
            stages: STAGE_ALL,
            ..Default::default()
        },
        occlusion: true,
        mesh_count,
        triangle_count: tri_count,
        local_light_count: studio_lights.len(),
        dag_groups: 0,
        build_ms: 0.0,
        has_material_table,
    })
}
