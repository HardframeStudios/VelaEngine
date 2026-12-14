//! Procedural Monumental Sanctuary & Citadel world generator spanning 0.1 m to 800 m.
//! Stresses all 6 lighting stages: near-field micro crevices (GTAO + Contact Shadows),
//! 55k+ static meshes (Stage 2 Shadow Cache + SIMD 4-cascade culling), 3k+ animated
//! dynamic casters, and 1,024-4,096 Forward+ clustered point & spot lights.

use anyhow::Result;
use std::f32::consts::{PI, TAU};
use vela::{
    lighting::{LocalLight, SunLight},
    prelude::*,
};

#[derive(Clone, Copy, Debug)]
pub struct Kinetic {
    pub origin: Vec3,
    pub amp: Vec3,
    pub phase: f32,
    pub speed: f32,
    pub spin: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct MovingLight {
    pub origin: Vec3,
    pub orbit_r: f32,
    pub bob_h: f32,
    pub phase: f32,
    pub speed: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct WorldPreset {
    pub name: &'static str,
    pub avenues: usize,
    pub avenue_bays: usize,
    pub grove_rings: usize,
    pub grove_per_ring: usize,
    pub courtyard_clusters: usize,
    pub kinetic_count: usize,
    pub tower_count: usize,
}

pub const PRESETS: [WorldPreset; 3] = [
    WorldPreset {
        name: "15k High",
        avenues: 6,
        avenue_bays: 24,
        grove_rings: 12,
        grove_per_ring: 320,
        courtyard_clusters: 48,
        kinetic_count: 1024,
        tower_count: 48,
    },
    WorldPreset {
        name: "55k Ultra",
        avenues: 8,
        avenue_bays: 64,
        grove_rings: 32,
        grove_per_ring: 480,
        courtyard_clusters: 96,
        kinetic_count: 2560,
        tower_count: 96,
    },
    WorldPreset {
        name: "110k Extreme",
        avenues: 10,
        avenue_bays: 90,
        grove_rings: 48,
        grove_per_ring: 680,
        courtyard_clusters: 140,
        kinetic_count: 4096,
        tower_count: 144,
    },
];

pub struct WorldStats {
    pub static_meshes: usize,
    pub movable_meshes: usize,
    pub local_lights: usize,
}

pub struct GardenWorld {
    pub scene: Scene,
    pub camera: Object,
    pub sun: SunLight,
    /// The scene object carrying the `DirectionalLight` that mirrors `sun`.
    pub sun_object: Object,
    pub sun_azimuth: f32,
    pub sun_elevation: f32,
    pub time: f32,
    pub preset_index: usize,
    pub stats: WorldStats,
}

pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }
    pub fn f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16777216.0)
    }
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32()
    }
}

/// Fluted classical column along Y in `[-0.5, 0.5]`, radius `0.5` (outward CCW winding).
pub fn fluted_cylinder(segments: u32, flutes: f32) -> Result<Geometry> {
    let geom = Geometry::surface(segments.max(4), 2, |u, v| {
        let a = (1.0 - u) * TAU;
        let flute = 1.0 + flutes * (a * 12.0).cos();
        let r = 0.5 * flute;
        let (s, c) = a.sin_cos();
        let pos = Vec3::new(r * c, v - 0.5, r * s);
        let n = Vec3::new(c, 0.0, s).normalize();
        Vertex::new(pos, n)
    })?;
    Ok(geom)
}

/// Tapered cypress / obelisk cone along Y in `[0.0, 1.0]` (outward CCW winding).
pub fn tapered_spire(segments: u32) -> Result<Geometry> {
    let geom = Geometry::surface(segments.max(4), 3, |u, v| {
        let a = (1.0 - u) * TAU;
        let (s, c) = a.sin_cos();
        let profile = (1.0 - v).powf(0.75) * (0.25 + 0.75 * (v * PI).sin().max(0.08));
        let r = 0.5 * profile.max(0.02);
        let pos = Vec3::new(r * c, v, r * s);
        let n = Vec3::new(c, 0.35, s).normalize();
        Vertex::new(pos, n)
    })?;
    Ok(geom)
}

pub fn maybe_cluster(geom: Geometry, cluster_triangles: Option<u32>) -> Result<Geometry> {
    match cluster_triangles {
        Some(max_tris) if geom.indices().len() / 3 > max_tris as usize => {
            Ok(geom.clustered(max_tris)?)
        }
        _ => Ok(geom),
    }
}

pub fn build_world(preset_index: usize, light_count: usize) -> Result<GardenWorld> {
    build_world_with(preset_index, light_count, None)
}

pub fn build_world_with(
    preset_index: usize,
    light_count: usize,
    cluster_triangles: Option<u32>,
) -> Result<GardenWorld> {
    let preset = PRESETS[preset_index.min(PRESETS.len() - 1)];
    let mut scene = Scene::new();
    scene.reserve(130_000);
    let mut rng = Rng(0x5EED_CAFE_BAAD_F00D);

    let box_geo = maybe_cluster(Geometry::box_geometry(1.0, 1.0, 1.0)?, cluster_triangles)?;
    let sphere_hi = maybe_cluster(Geometry::sphere_geometry(0.5, 24, 12)?, cluster_triangles)?;
    let sphere_mid = maybe_cluster(Geometry::sphere_geometry(0.5, 12, 6)?, cluster_triangles)?;
    let sphere_lo = maybe_cluster(Geometry::sphere_geometry(0.5, 6, 3)?, cluster_triangles)?;
    let col_hi = maybe_cluster(fluted_cylinder(24, 0.06)?, cluster_triangles)?;
    let col_mid = maybe_cluster(fluted_cylinder(10, 0.0)?, cluster_triangles)?;
    let col_lo = maybe_cluster(fluted_cylinder(6, 0.0)?, cluster_triangles)?;
    let tree_hi = maybe_cluster(tapered_spire(14)?, cluster_triangles)?;
    let tree_lo = maybe_cluster(tapered_spire(6)?, cluster_triangles)?;

    let stone_light = Material {
        color: Vec3::new(0.76, 0.72, 0.64),
        roughness: 0.78,
        metalness: 0.0,
        emissive: Vec3::ZERO,
    };
    let stone_warm = Material {
        color: Vec3::new(0.62, 0.55, 0.46),
        roughness: 0.84,
        metalness: 0.0,
        emissive: Vec3::ZERO,
    };
    let basalt = Material {
        color: Vec3::new(0.24, 0.25, 0.27),
        roughness: 0.72,
        metalness: 0.08,
        emissive: Vec3::ZERO,
    };
    let bronze = Material::metal(Vec3::new(0.84, 0.62, 0.32), 0.24);
    let chrome = Material::metal(Vec3::new(0.86, 0.88, 0.92), 0.16);
    let grass = Material {
        color: Vec3::new(0.16, 0.30, 0.14),
        roughness: 0.92,
        metalness: 0.0,
        emissive: Vec3::ZERO,
    };
    let cypress = Material {
        color: Vec3::new(0.09, 0.24, 0.11),
        roughness: 0.88,
        metalness: 0.0,
        emissive: Vec3::ZERO,
    };
    let olive = Material {
        color: Vec3::new(0.22, 0.33, 0.16),
        roughness: 0.85,
        metalness: 0.0,
        emissive: Vec3::ZERO,
    };
    let bark = Material {
        color: Vec3::new(0.22, 0.15, 0.10),
        roughness: 0.95,
        metalness: 0.0,
        emissive: Vec3::ZERO,
    };

    let make_col = |mat: Material| -> Result<Mesh> {
        Ok(Mesh::new(col_hi.clone(), mat)
            .with_lod(col_mid.clone(), 0.03)?
            .with_lod(col_lo.clone(), 0.12)?
            .as_static())
    };
    let make_sphere = |mat: Material, is_static: bool| -> Result<Mesh> {
        let m = Mesh::new(sphere_hi.clone(), mat)
            .with_lod(sphere_mid.clone(), 0.02)?
            .with_lod(sphere_lo.clone(), 0.09)?;
        Ok(if is_static { m.as_static() } else { m })
    };
    let make_tree = |mat: Material| -> Result<Mesh> {
        Ok(Mesh::new(tree_hi.clone(), mat)
            .with_lod(tree_lo.clone(), 0.08)?
            .as_static())
    };

    let col_mesh = make_col(stone_light)?;
    let dark_col_mesh = make_col(stone_warm)?;
    let box_stone = Mesh::new(box_geo.clone(), stone_light).as_static();
    let box_warm = Mesh::new(box_geo.clone(), stone_warm).as_static();
    let box_basalt = Mesh::new(box_geo.clone(), basalt).as_static();
    let box_grass = Mesh::new(box_geo.clone(), grass).as_static();
    let box_bark = Mesh::new(box_geo.clone(), bark).as_static();
    let sphere_bronze_static = make_sphere(bronze, true)?;
    let sphere_chrome_static = make_sphere(chrome, true)?;
    let sphere_bronze_dyn = make_sphere(bronze, false)?;
    let tree_cypress = make_tree(cypress)?;
    let tree_olive = make_tree(olive)?;

    let mut static_meshes = 0usize;
    let mut movable_meshes = 0usize;

    // 1. Ground plane & monumental stepped sanctuary terrace (0..800 m).
    scene
        .add("ground")
        .at(0.0, -0.5, 0.0)
        .scale(Vec3::new(1650.0, 1.0, 1650.0))
        .with(box_grass.clone());
    static_meshes += 1;

    for tier in 0..4 {
        let side = 46.0 - tier as f32 * 8.5;
        let y = tier as f32 * 0.42;
        scene
            .add("terrace")
            .at(0.0, y, 0.0)
            .scale(Vec3::new(side, 0.42, side))
            .with(if tier % 2 == 0 {
                box_basalt.clone()
            } else {
                box_stone.clone()
            });
        static_meshes += 1;
    }

    // 2. Foreground micro-detail courtyard (0.2 m .. 18 m): crevices, balustrades,
    // carved relief tiles, fluted columns, and resting metallic/stone spheres.
    for i in 0..preset.courtyard_clusters {
        let angle = (i as f32 / preset.courtyard_clusters as f32) * TAU;
        let ring = 7.0 + (i % 4) as f32 * 4.2;
        let (s, c) = angle.sin_cos();
        let x = c * ring;
        let z = s * ring;

        // Pedestal + fluted column + capital + architrave block + micro balustrade spindles.
        scene
            .add("plinth")
            .at(x, 1.75, z)
            .scale(Vec3::new(1.15, 0.65, 1.15))
            .with(box_basalt.clone());
        scene
            .add("column")
            .at(x, 4.9, z)
            .scale(Vec3::new(0.72, 5.8, 0.72))
            .with(col_mesh.clone());
        scene
            .add("capital")
            .at(x, 7.95, z)
            .scale(Vec3::new(1.22, 0.38, 1.22))
            .with(box_stone.clone());
        // Fine millimeter/centimeter relief ribs & balustrade pins for Contact Shadows + GTAO.
        for sub in 0..6 {
            let off = (sub as f32 - 2.5) * 0.28;
            let px = x - s * off;
            let pz = z + c * off;
            scene
                .add("baluster")
                .at(px, 1.82, pz)
                .scale(Vec3::new(0.11, 0.88, 0.11))
                .with(box_warm.clone());
            static_meshes += 1;
        }
        // Resting sphere seated tightly on a low plinth crevice.
        scene
            .add("relic")
            .at(x * 0.84, 1.85, z * 0.84)
            .scale(Vec3::splat(0.68))
            .with(if i % 2 == 0 {
                sphere_bronze_static.clone()
            } else {
                sphere_chrome_static.clone()
            });
        static_meshes += 4;
    }

    // Fine herringbone stone relief pavers right under the camera's initial sightline.
    for gx in -18..=18 {
        for gz in -18..=18 {
            let x = gx as f32 * 0.72;
            let z = gz as f32 * 0.72;
            if x * x + z * z > 15.0 * 15.0 {
                continue;
            }
            let h = 0.08 + 0.06 * ((gx * 3 + gz * 5) & 3) as f32;
            scene
                .add("paver")
                .at(x, 1.46 + h * 0.5, z)
                .scale(Vec3::new(0.60, h, 0.60))
                .with(if (gx + gz) & 1 == 0 {
                    box_stone.clone()
                } else {
                    box_warm.clone()
                });
            static_meshes += 1;
        }
    }

    // 3. Radial aqueducts, vaulted cloisters & colonnade avenues spanning 20 m .. 440 m.
    for a in 0..preset.avenues {
        let angle = (a as f32 / preset.avenues as f32) * TAU;
        let dir = Vec3::new(angle.cos(), 0.0, angle.sin());
        let side = Vec3::new(-dir.z, 0.0, dir.x);
        let rot = Quat::from_rotation_y(-angle);

        for bay in 0..preset.avenue_bays {
            let dist = 22.0 + bay as f32 * 7.2;
            let center = dir * dist;
            let height = 7.5 + (bay % 5) as f32 * 1.4;
            let half_w = 4.6;

            for sign in [-1.0_f32, 1.0] {
                let p = center + side * (sign * half_w);
                scene
                    .add("pier_base")
                    .at(p.x, 0.55, p.z)
                    .rotate(rot)
                    .scale(Vec3::new(1.5, 1.1, 1.5))
                    .with(box_basalt.clone());
                scene
                    .add("pier")
                    .at(p.x, 1.1 + height * 0.5, p.z)
                    .rotate(rot)
                    .scale(Vec3::new(0.95, height, 0.95))
                    .with(if bay % 2 == 0 {
                        col_mesh.clone()
                    } else {
                        dark_col_mesh.clone()
                    });
                scene
                    .add("cornice")
                    .at(p.x, 1.2 + height, p.z)
                    .rotate(rot)
                    .scale(Vec3::new(7.4, 0.85, 1.35))
                    .with(box_stone.clone());
                // Transverse buttress & garden bench blocks.
                scene
                    .add("buttress")
                    .at(p.x + side.x * sign * 1.4, 1.6, p.z + side.z * sign * 1.4)
                    .rotate(rot)
                    .scale(Vec3::new(0.9, 3.2, 1.8))
                    .with(box_warm.clone());
                static_meshes += 4;
            }
            // Overhead aqueduct span beam connecting the two colonnade rows.
            if bay % 2 == 0 {
                scene
                    .add("aqueduct_span")
                    .at(center.x, 1.6 + height, center.z)
                    .rotate(rot)
                    .scale(Vec3::new(1.6, 1.1, half_w * 2.0 + 1.4))
                    .with(box_stone.clone());
                static_meshes += 1;
            }
        }
    }

    // 4. Dense botanical cypress/olive groves & garden stone walls across 36 m .. 645 m
    // (keeping the central sanctuary courtyard [0, 34 m] unobstructed).
    let grove_step = 609.0 / preset.grove_rings.saturating_sub(1).max(1) as f32;
    let grove_jitter = (0.42 * grove_step).min(10.0);
    for ring in 0..preset.grove_rings {
        let base_r = 36.0 + ring as f32 * grove_step;
        for t in 0..preset.grove_per_ring {
            let theta = (t as f32 / preset.grove_per_ring as f32) * TAU + rng.range(-0.02, 0.02);
            let r = (base_r + rng.range(-grove_jitter, grove_jitter)).max(34.5);
            let x = theta.cos() * r;
            let z = theta.sin() * r;
            let scale = rng.range(0.75, 2.1);
            let h = 5.5 * scale;
            scene
                .add("trunk")
                .at(x, h * 0.22, z)
                .scale(Vec3::new(0.32 * scale, h * 0.45, 0.32 * scale))
                .with(box_bark.clone());
            scene
                .add("canopy")
                .at(x, h * 0.32, z)
                .scale(Vec3::new(2.2 * scale, h * 1.15, 2.2 * scale))
                .with(if (ring + t) & 1 == 0 {
                    tree_cypress.clone()
                } else {
                    tree_olive.clone()
                });
            // Low garden stone plinth / rock cluster next to every tree.
            scene
                .add("garden_stone")
                .at(
                    x + rng.range(-1.4, 1.4),
                    0.35 * scale,
                    z + rng.range(-1.4, 1.4),
                )
                .rotate(Quat::from_rotation_y(rng.range(0.0, TAU)))
                .scale(Vec3::new(1.1 * scale, 0.7 * scale, 0.85 * scale))
                .with(box_warm.clone());
            static_meshes += 3;
        }
    }

    // 5. Outer Citadel Ramparts & 800 m Horizon Skyline Towers (Cascade 3 + Horizon Fade).
    for i in 0..preset.tower_count {
        let a = (i as f32 / preset.tower_count as f32) * TAU;
        let r = 340.0 + (i % 3) as f32 * 155.0;
        let x = a.cos() * r;
        let z = a.sin() * r;
        let h = 42.0 + (i % 5) as f32 * 18.0;
        let rot = Quat::from_rotation_y(-a);
        scene
            .add("citadel_tower")
            .at(x, h * 0.5, z)
            .rotate(rot)
            .scale(Vec3::new(11.0, h, 11.0))
            .with(box_warm.clone());
        scene
            .add("citadel_spire")
            .at(x, h, z)
            .scale(Vec3::new(8.0, 22.0, 8.0))
            .with(dark_col_mesh.clone());
        scene
            .add("rampart_wall")
            .at(x * 0.95, 9.0, z * 0.95)
            .rotate(rot)
            .scale(Vec3::new(4.5, 18.0, 28.0))
            .with(box_basalt.clone());
        static_meshes += 3;
    }

    // 6. Dynamic Movable Kinetic Fleet (Stage 2 SDCM_MovablePrimitivesOnly showcase).
    let dynamic_stone = Mesh::new(box_geo.clone(), stone_warm);
    for i in 0..preset.kinetic_count {
        let a = rng.range(0.0, TAU);
        let r = 4.0 + rng.f32().powf(1.25) * 320.0;
        let y = rng.range(2.4, 18.0);
        let origin = Vec3::new(a.cos() * r, y, a.sin() * r);
        let kinetic = Kinetic {
            origin,
            amp: Vec3::new(
                rng.range(0.3, 1.4),
                rng.range(0.25, 1.1),
                rng.range(0.3, 1.4),
            ),
            phase: rng.range(0.0, TAU),
            speed: rng.range(0.8, 2.4),
            spin: rng.range(0.5, 2.2),
        };
        let scale = rng.range(0.35, 1.15);
        scene
            .add("kinetic_orb")
            .at(origin.x, origin.y, origin.z)
            .scale(Vec3::splat(scale))
            .with(if i % 3 == 0 {
                dynamic_stone.clone()
            } else {
                sphere_bronze_dyn.clone()
            })
            .with(kinetic);
        movable_meshes += 1;
    }

    // 7. Forward+ Clustered Dynamic Local Lights (Point lanterns & architectural Spot uplights).
    let palette = [
        Vec3::new(22.0, 11.5, 4.0),  // warm torch amber
        Vec3::new(6.0, 16.0, 24.0),  // cool sanctuary cyan
        Vec3::new(24.0, 6.5, 11.0),  // crimson brazier
        Vec3::new(14.0, 22.0, 9.0),  // emerald garden glow
        Vec3::new(24.0, 20.0, 14.0), // ivory colonnade spot
    ];
    let bulb_geo = sphere_lo;
    let light_count = light_count.clamp(1, 4096);
    for i in 0..light_count {
        let ring_t = (i as f32 / light_count as f32).sqrt();
        let dist = 3.5 + ring_t * 280.0;
        let angle = (i as f32) * 2.3999632; // golden-angle spiral distribution
        let y = if i < 64 {
            2.2 + (i % 5) as f32 * 1.1
        } else {
            2.6 + rng.range(0.0, 7.5)
        };
        let origin = Vec3::new(angle.cos() * dist, y, angle.sin() * dist);
        let color = palette[i % palette.len()];
        let radius = if i < 64 {
            rng.range(9.0, 16.0)
        } else {
            rng.range(12.0, 26.0)
        };
        let is_spot = i % 3 == 0;
        let light = if is_spot {
            LocalLight::spot(color * 1.35, radius * 1.2, 0.28, 0.62).with_direction(Vec3::new(
                0.15 * angle.cos(),
                -1.0,
                0.15 * angle.sin(),
            ))
        } else {
            LocalLight::point(color, radius)
        };
        let glow_mat = Material::glow((color * 0.25).min(Vec3::splat(5.0)));
        let bulb_mesh = Mesh::new(bulb_geo.clone(), glow_mat)
            .with_shadows(false)
            .with_contact_shadows(false);
        scene
            .add("lantern")
            .at(origin.x, origin.y, origin.z)
            .scale(Vec3::splat(0.24))
            .with(bulb_mesh)
            .with(light)
            .with(MovingLight {
                origin,
                orbit_r: rng.range(0.15, 0.9),
                bob_h: rng.range(0.1, 0.55),
                phase: rng.range(0.0, TAU),
                speed: rng.range(0.6, 1.8),
            });
    }

    let camera = scene
        .add("camera")
        .at(-12.6, 5.5, 17.6)
        .look_at(Vec3::new(4.0, 2.6, -12.0))
        .with(Camera::perspective(55., 0.12, 950.0))
        .id();

    // The sun and sky are scene objects, as in three.js: `render(scene, camera)` reads them.
    scene.background = Vec3::new(0.015, 0.022, 0.042);
    let sun_azimuth = 0.68_f32;
    let sun_elevation = 0.44_f32;
    let sun = sun_from_angles(sun_azimuth, sun_elevation);
    let sun_object = scene
        .add("sun")
        .with(DirectionalLight::new(sun.radiance, 1.0).with_source_radius(sun.source_radius))
        .id();
    scene
        .add("sky")
        .with(HemisphereLight::new(sun.sky, sun.ground, 1.0));
    place_sun(&mut scene, sun_object, &sun);
    scene.update_world();

    Ok(GardenWorld {
        scene,
        camera,
        sun,
        sun_object,
        sun_azimuth,
        sun_elevation,
        time: 0.0,
        preset_index: preset_index.min(PRESETS.len() - 1),
        stats: WorldStats {
            static_meshes,
            movable_meshes,
            local_lights: light_count,
        },
    })
}

/// Move the scene's sun object to where `sun` shines from.
pub fn place_sun(scene: &mut Scene, sun_object: Object, sun: &SunLight) {
    if let Ok(transform) = scene.transform_mut(sun_object) {
        transform.position = sun.direction;
    }
    if let Some(dir_light) = scene.get_mut::<DirectionalLight>(sun_object) {
        dir_light.color = sun.radiance;
        dir_light.intensity = 1.0;
        dir_light.source_radius = sun.source_radius;
    }
}

pub fn sun_from_angles(azimuth: f32, elevation: f32) -> SunLight {
    let el = elevation.clamp(0.12, 1.42);
    let (se, ce) = el.sin_cos();
    let (sa, ca) = azimuth.sin_cos();
    SunLight {
        direction: Vec3::new(ce * ca, se, ce * sa).normalize(),
        radiance: Vec3::new(4.5, 3.85, 3.15),
        sky: Vec3::new(0.30, 0.44, 0.72),
        ground: Vec3::new(0.15, 0.11, 0.08),
        source_radius: 1.0,
    }
}

/// Animate ONLY movable kinetic meshes & dynamic lights so static meshes keep their
/// Graph epoch untouched and hit Stage 2's cached static shadow maps.
pub fn step_world(world: &mut GardenWorld, dt: f32, move_sun: bool) {
    world.time += dt;
    let t = world.time;

    world.scene.animate::<Kinetic>(|_, tr, k| {
        let p = t * k.speed + k.phase;
        tr.position = k.origin
            + Vec3::new(
                p.cos() * k.amp.x,
                p.sin() * k.amp.y,
                (p * 0.7).sin() * k.amp.z,
            );
        tr.rotation = Quat::from_rotation_y(t * k.spin + k.phase)
            * Quat::from_rotation_x(0.4 * (t * k.spin).sin());
    });

    world.scene.animate::<MovingLight>(|_, tr, m| {
        let a = t * m.speed + m.phase;
        tr.position = m.origin
            + Vec3::new(
                a.cos() * m.orbit_r,
                (a * 1.5).sin() * m.bob_h,
                a.sin() * m.orbit_r,
            );
    });

    if move_sun {
        world.sun_azimuth = (world.sun_azimuth + dt * 0.18) % TAU;
        world.sun = sun_from_angles(world.sun_azimuth, world.sun_elevation);
        place_sun(&mut world.scene, world.sun_object, &world.sun);
    }
}
