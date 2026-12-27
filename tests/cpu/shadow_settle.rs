//! A model of the shadow maps: what each layer really holds after the last
//! encoded frame, compared with the scene after random edits, skipped
//! extractions, dropped submissions and changes of the render list.
#![cfg(all(feature = "shadow-cache", feature = "local-shadows"))]

use anyhow::Result;
use std::collections::HashMap;
use vela::{
    lighting::{
        LightingSettings, STAGE_CLUSTERED_LIGHTS, STAGE_CSM, STAGE_SHADOW_CACHE,
        SceneLightingExtractor, SunLight, cluster::MAX_LOCAL_SHADOWS,
    },
    prelude::*,
    three::InstancedMesh,
    view::{InstanceTable, lod::ROW_MASK},
};

/// Object, instance index, geometry and packed world matrix of one drawn caster.
pub type Drawn = HashMap<(u32, u32, usize), (usize, [[u32; 4]; 3])>;

// Operations a run applies at random.
pub const MOVE: u32 = 1;
/// Capture the list up to six times before the extractor looks again.
pub const SKIP: u32 = 1 << 1;
pub const INSTANCED: u32 = 1 << 2;
/// Extract a frame that is then never encoded.
pub const DROP: u32 = 1 << 3;
pub const LISTS: u32 = 1 << 4;
pub const FORCE: u32 = 1 << 5;
pub const EDIT: u32 = 1 << 6;
pub const SPAWN: u32 = 1 << 7;
pub const HIDE: u32 = 1 << 8;
pub const PARENT: u32 = 1 << 9;
pub const SUN: u32 = 1 << 10;
/// Move a caster after the capture: the extractor falls back to its own table.
pub const LATE: u32 = 1 << 11;
pub const REBASE: u32 = 1 << 12;
pub const CAMERA: u32 = 1 << 13;

pub struct Rng(pub u32);
impl Rng {
    pub fn draw(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
    pub fn one_in(&mut self, n: u32) -> bool {
        self.draw().is_multiple_of(n)
    }
    pub fn unit(&mut self) -> f32 {
        (self.draw() >> 8) as f32 / (1 << 24) as f32 * 2. - 1.
    }
}

pub fn drawn(scene: &Scene, table: &InstanceTable, rows: &[u32], out: &mut Drawn) {
    let ids = scene
        .components
        .get::<Mesh>()
        .map_or(&[][..], |c| &c.ids[..]);
    for &r in rows {
        let row = (r & ROW_MASK) as usize;
        let (id, nth) = if row < table.base_mesh_rows {
            (ids[row], usize::MAX)
        } else {
            (table.instanced_meta[row - table.base_mesh_rows].0, row)
        };
        out.insert(
            (id.slot, id.generation, nth),
            (
                table.kind_of(row).key.geometry,
                table.instances[row].rows.map(|v| v.map(f32::to_bits)),
            ),
        );
    }
}

#[derive(Default, Debug, Clone, Copy)]
pub struct Faults {
    /// Cascades showing a caster where it no longer is.
    pub ghost: u32,
    /// Cascades that lack a caster of the scene.
    pub missing: u32,
    /// Frames with a stale local shadow slot.
    pub local: u32,
    /// Static cascade layers drawn after the first frame.
    pub rebuilds: u32,
}

/// Drive one extractor through `frames` frames and count what the maps get wrong.
pub fn run(seed: u32, ops: u32, frames: u32) -> Result<Faults> {
    let mut rng = Rng(seed);
    let shapes = [
        Geometry::box_geometry(1.3, 0.7, 0.9)?,
        Geometry::box_geometry(0.6, 2.1, 0.5)?,
    ];
    let mut scene = Scene::new();
    let cam = scene
        .add("camera")
        .at(0.3, 7.1, 14.7)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(57., 0.1, 300.))
        .id();
    scene.add("lamp").at(0.7, 9.3, 0.4).with(
        SpotLight::new(Vec3::ONE, 900., 40., 1.1, 0.2)
            .with_shadows(true)
            .with_target(Vec3::new(0.1, 0., 0.2)),
    );
    let group = scene.add("group").id();
    let mut casters = Vec::with_capacity(256);
    for i in 0..90u32 {
        let at = Vec3::new(rng.unit() * 9., 0.5 + rng.unit().abs(), rng.unit() * 9.);
        let mesh = Mesh::new(shapes[(i & 1) as usize].clone(), Vec3::splat(0.5));
        let mesh = if i % 3 == 0 { mesh.as_static() } else { mesh };
        casters.push(scene.add("caster").at(at.x, at.y, at.z).with(mesh).id());
    }
    let mut lists = [RenderList::new(), RenderList::new()];
    let mut ex = SceneLightingExtractor::new();
    let mut settings = LightingSettings {
        stages: STAGE_CSM | STAGE_SHADOW_CACHE | STAGE_CLUSTERED_LIGHTS,
        ..Default::default()
    };
    settings.csm.max_distance = 70.;
    settings.csm.receiver_culling = false;
    settings.csm.min_far_caster_texels = 0.;
    settings.local_shadows.budget = 1;
    let mut pages: [Drawn; 4] = Default::default();
    let mut local: [[Drawn; 2]; MAX_LOCAL_SHADOWS] = std::array::from_fn(|_| Default::default());
    let mut faults = Faults::default();
    let mut crowd = None;
    let mut sun_off = 0;
    for frame in 0..frames {
        let skips = if ops & SKIP != 0 && rng.one_in(9) {
            1 + rng.draw() % 6
        } else {
            0
        };
        let which = usize::from(ops & LISTS != 0 && rng.one_in(2));
        if ops & FORCE != 0 {
            lists[which].table.force_rebuild = true;
        }
        for _ in 0..=skips {
            // Rest often enough for pages to bake movable casters.
            if ops & MOVE != 0 && rng.one_in(3) {
                for _ in 0..1 + rng.draw() % 3 {
                    let id = casters[rng.draw() as usize % casters.len()];
                    let d = Vec3::new(rng.unit(), 0., rng.unit()) * 1.7;
                    scene.transform_mut(id)?.position += d;
                }
            }
            if ops & CAMERA != 0 && rng.one_in(2) {
                scene.transform_mut(cam)?.position.x += rng.unit() * 0.37;
            }
            if ops & EDIT != 0 && rng.one_in(6) {
                let id = casters[rng.draw() as usize % casters.len()];
                let pick = rng.draw() % 4;
                if let Some(mesh) = scene.get_mut::<Mesh>(id) {
                    match pick {
                        0 => mesh.cast_shadows = !mesh.cast_shadows,
                        1 => mesh.static_caster = !mesh.static_caster,
                        2 => mesh.material = Material::from(Vec3::splat(0.31)),
                        _ => {
                            let mut next =
                                Mesh::new(shapes[(frame & 1) as usize].clone(), Vec3::ONE);
                            next.static_caster = mesh.static_caster;
                            *mesh = next;
                        }
                    }
                }
            }
            if ops & SPAWN != 0 && rng.one_in(11) {
                let at = rng.draw() as usize % casters.len();
                scene.remove(casters.swap_remove(at))?;
                let mesh = Mesh::new(shapes[0].clone(), Vec3::ONE);
                let x = rng.unit() * 9.;
                casters.push(scene.add("new").at(x, 0.6, rng.unit() * 9.).with(mesh).id());
            }
            if ops & HIDE != 0 && rng.one_in(5) {
                let id = casters[rng.draw() as usize % casters.len()];
                scene.set_visible(id, rng.one_in(2))?;
            }
            if ops & PARENT != 0 && rng.one_in(5) {
                let id = casters[rng.draw() as usize % casters.len()];
                scene.set_parent(id, rng.one_in(2).then_some(group))?;
                scene.transform_mut(group)?.position.z += rng.unit() * 0.3;
            }
            if ops & INSTANCED != 0 && rng.one_in(13) {
                crowd = match crowd {
                    Some(id) => {
                        scene.remove(id)?;
                        None
                    }
                    None => {
                        let mesh = InstancedMesh::new(shapes[1].clone(), Vec3::ONE, 3);
                        Some(
                            scene
                                .add("crowd")
                                .at(rng.unit() * 5., 0.4, 1.1)
                                .with(mesh)
                                .id(),
                        )
                    }
                };
            }
            if ops & REBASE != 0 && rng.one_in(40) {
                let x = f64::from(rng.unit()) * 40.;
                scene.rebase_origin([x, 0., 0.], 8.);
            }
            lists[which].capture(&mut scene, cam, 640, 360)?;
        }
        if ops & LATE != 0 && rng.one_in(7) {
            let id = casters[rng.draw() as usize % casters.len()];
            scene.transform_mut(id)?.position.x += rng.unit();
            scene.update_world();
        }
        if ops & SUN != 0 && sun_off == 0 && rng.one_in(17) {
            sun_off = 1 + rng.draw() % 3;
        }
        let mut sun = SunLight {
            direction: Vec3::new(0.31, 0.92, 0.17).normalize(),
            ..Default::default()
        };
        if sun_off > 0 {
            sun_off -= 1;
            sun.radiance = Vec3::ZERO;
        }
        ex.extract(&scene, &lists[which], sun, &settings, 640, 360);
        let table = if lists[which].table.is_current(&scene) {
            &lists[which].table
        } else {
            &ex.table
        };
        let current = |(slot, generation, nth): (u32, u32, usize)| {
            if nth != usize::MAX {
                return Some(nth);
            }
            let column = scene.components.get::<Mesh>()?;
            let row = *column.sparse.get(slot as usize)? as usize;
            column
                .ids
                .get(row)
                .is_some_and(|id| id.generation == generation && id.slot == slot)
                .then_some(row)
        };
        let ghosts = |page: &Drawn| {
            page.iter()
                .filter(|(key, (geometry, pose))| {
                    !current(**key).is_some_and(|row| {
                        row < table.len()
                            && table.cx[row].is_finite()
                            && table.kind_of(row).cast_shadows
                            && table.kind_of(row).key.geometry == *geometry
                            && table.instances[row].rows.map(|v| v.map(f32::to_bits)) == *pose
                    })
                })
                .count() as u32
        };
        let encoded = !(ops & DROP != 0 && rng.one_in(6));
        if let Some(set) = ex.cascades {
            let mask = ex.cache_plan.rebuild_static_mask;
            if frame > 0 {
                faults.rebuilds += mask.count_ones();
            }
            let mut fresh: [Drawn; 4] = Default::default();
            for c in 0..set.count {
                if mask & (1 << c) != 0 {
                    drawn(&scene, table, &ex.static_lists[c].rows, &mut fresh[c]);
                }
                let shown = if mask & (1 << c) != 0 {
                    &fresh[c]
                } else {
                    &pages[c]
                };
                if encoded && ghosts(shown) != 0 {
                    faults.ghost += 1;
                }
                let mut live = shown.clone();
                drawn(&scene, table, &ex.movable_lists[c].rows, &mut live);
                let mut all = Drawn::new();
                let rows: Vec<u32> = (0..table.len() as u32)
                    .filter(|&r| {
                        let b = table.bounds(r as usize);
                        b.center.is_finite()
                            && table.kind_of(r as usize).cast_shadows
                            && set.simd.cull_aabb_mask(b.center, b.half_size) & (1 << c) != 0
                    })
                    .collect();
                drawn(&scene, table, &rows, &mut all);
                if encoded && all.iter().any(|(k, v)| live.get(k) != Some(v)) {
                    faults.missing += 1;
                }
            }
            if encoded {
                for (c, page) in fresh.into_iter().enumerate() {
                    if mask & (1 << c) != 0 {
                        pages[c] = page;
                    }
                }
            }
        }
        let shadows = &ex.local_shadows;
        if encoded {
            for slot in 0..shadows.allocated_budget as usize {
                let bit = 1u32 << slot;
                if shadows.static_dirty_mask & bit != 0 {
                    local[slot][0].clear();
                    drawn(
                        &scene,
                        table,
                        &shadows.static_lists[slot].rows,
                        &mut local[slot][0],
                    );
                }
                if shadows.movable_dirty_mask & bit != 0 {
                    local[slot][1] = if shadows.copy_static_mask & bit != 0 {
                        local[slot][0].clone()
                    } else {
                        Drawn::new()
                    };
                    drawn(
                        &scene,
                        table,
                        &shadows.movable_lists[slot].rows,
                        &mut local[slot][1],
                    );
                }
                if shadows.slot_cache[slot].is_some() {
                    let layer = shadows.uniform.slots[slot].params[2] as usize;
                    let shown = &local[slot][usize::from(layer != slot)];
                    if ghosts(shown) != 0 || shown.is_empty() {
                        faults.local += 1;
                    }
                }
            }
            ex.confirm_shadows_rendered(1);
        }
    }
    Ok(faults)
}

pub fn sum(ops: u32) -> Result<Faults> {
    let mut all = Faults::default();
    for seed in [0x9e37_79b9, 0x3c6e_f373] {
        let f = run(seed, ops, 500)?;
        all.ghost += f.ghost;
        all.missing += f.missing;
        all.local += f.local;
        all.rebuilds += f.rebuilds;
    }
    Ok(all)
}

#[test]
fn a_refused_frame_leaves_no_stale_local_shadow() -> Result<()> {
    for ops in [MOVE | DROP, MOVE | SUN | DROP] {
        let faults = sum(ops)?;
        assert_eq!(faults.local, 0, "operations {ops:#x}: {faults:?}");
    }
    Ok(())
}

#[test]
fn no_page_shows_a_caster_where_it_no_longer_is() -> Result<()> {
    let edits = EDIT | SPAWN | HIDE | PARENT | REBASE;
    for ops in [
        MOVE,
        MOVE | SKIP,
        MOVE | SKIP | CAMERA,
        MOVE | INSTANCED,
        MOVE | DROP,
        MOVE | LISTS,
        MOVE | FORCE,
        MOVE | LATE,
        MOVE | SUN | DROP,
        MOVE | edits,
        !FORCE,
        u32::MAX,
    ] {
        let faults = sum(ops)?;
        assert_eq!(
            (faults.ghost, faults.missing, faults.local),
            (0, 0, 0),
            "operations {ops:#x}: {faults:?}"
        );
    }
    Ok(())
}

#[test]
fn a_still_scene_rebuilds_no_page() -> Result<()> {
    assert_eq!(sum(0)?.rebuilds, 0);
    Ok(())
}

/// The plan of a refused frame must not be confirmed by a later frame without a sun.
#[test]
fn a_page_refused_before_sunset_is_drawn_at_sunrise() -> Result<()> {
    let mut scene = Scene::new();
    let cam = scene
        .add("camera")
        .at(0.3, 7.1, 14.7)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(57., 0.1, 300.))
        .id();
    let mesh = Mesh::new(Geometry::box_geometry(1.3, 0.7, 0.9)?, Vec3::ONE).as_static();
    let wall = scene.add("wall").at(1.1, 0.4, -0.7).with(mesh).id();
    let settings = LightingSettings {
        stages: STAGE_CSM | STAGE_SHADOW_CACHE,
        ..Default::default()
    };
    let night = SunLight {
        radiance: Vec3::ZERO,
        ..Default::default()
    };
    let day = SunLight::default();
    let mut view = RenderList::new();
    let mut ex = SceneLightingExtractor::new();
    let mut refused = 0u8;
    for (sun, encoded) in [(day, true), (day, false), (night, true)] {
        if !encoded {
            scene.transform_mut(wall)?.position.x = -3.3;
        }
        view.capture(&mut scene, cam, 640, 360)?;
        ex.extract(&scene, &view, sun, &settings, 640, 360);
        if encoded {
            ex.confirm_shadows_rendered(1);
        } else {
            refused = ex.cache_plan.rebuild_static_mask;
        }
    }
    view.capture(&mut scene, cam, 640, 360)?;
    ex.extract(&scene, &view, day, &settings, 640, 360);
    assert!(refused != 0);
    assert_eq!(ex.cache_plan.rebuild_static_mask, refused);
    Ok(())
}

/// Otherwise a caster that moved once would be drawn every frame for good.
#[test]
fn a_caster_back_at_rest_is_baked_by_the_next_rebuild() -> Result<()> {
    let mut scene = Scene::new();
    let cam = scene
        .add("camera")
        .at(0.3, 7.1, 14.7)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(57., 0.1, 300.))
        .id();
    let mesh = Mesh::new(Geometry::box_geometry(1.3, 0.7, 0.9)?, Vec3::ONE);
    let crate_id = scene.add("crate").at(1.1, 0.4, -0.7).with(mesh).id();
    let settings = LightingSettings {
        stages: STAGE_CSM | STAGE_SHADOW_CACHE,
        ..Default::default()
    };
    let mut view = RenderList::new();
    let mut ex = SceneLightingExtractor::new();
    for (moved, baked) in [(None, true), (Some(crate_id), false), (Some(cam), true)] {
        if let Some(id) = moved {
            scene.transform_mut(id)?.position.x += 0.2;
        }
        ex.invalidate_static_shadows();
        view.capture(&mut scene, cam, 640, 360)?;
        ex.extract(&scene, &view, SunLight::default(), &settings, 640, 360);
        ex.confirm_shadows_rendered(1);
        assert_eq!((0..4).any(|c| ex.page_settled(c, 0)), baked);
    }
    Ok(())
}

/// Moving a far static caster (e.g. a streamed chunk at 84m) invalidates only cascades whose
/// old or new bounds overlap it; near cascades stay cached. Also checks SIMD vs scalar parity.
#[test]
fn distant_static_move_invalidates_only_overlapping_cascades_via_simd() -> Result<()> {
    use vela::lighting::cache::{BoxStreams, slice_overlaps_any_box_simd, slice_overlaps_box};

    let mut scene = Scene::new();
    let cam = scene
        .add("camera")
        .at(0., 2., 0.)
        .look_at(Vec3::new(0., 2., -10.))
        .with(Camera::perspective(60., 0.1, 300.))
        .id();
    let mesh = Mesh::new(Geometry::box_geometry(2., 4., 2.)?, Vec3::ONE).as_static();
    let near = scene.add("near").at(0., 2., -3.).with(mesh.clone()).id();
    let far = scene.add("far").at(0., 2., -84.).with(mesh).id();
    let mut settings = LightingSettings {
        stages: STAGE_CSM | STAGE_SHADOW_CACHE,
        ..Default::default()
    };
    settings.csm.max_distance = 108.;
    settings.csm.caster_back_distance = 112.;
    settings.csm.distribution_ratio = 2.25;
    let sun = SunLight {
        direction: Vec3::new(0., 0.9, 0.4).normalize(),
        ..Default::default()
    };
    let mut view = RenderList::new();
    let mut ex = SceneLightingExtractor::new();
    view.capture(&mut scene, cam, 640, 360)?;
    ex.extract(&scene, &view, sun, &settings, 640, 360);
    ex.confirm_shadows_rendered(1);

    // Move far static chunk from -84m to -90m: C0 (0..6m) and C1 (6..18m) must stay cached.
    scene.transform_mut(far)?.position.z = -90.;
    view.capture(&mut scene, cam, 640, 360)?;
    ex.extract(&scene, &view, sun, &settings, 640, 360);
    ex.confirm_shadows_rendered(1);
    assert_eq!(ex.cache_plan.rebuild_static_mask & 0b0011, 0);
    assert_ne!(ex.cache_plan.rebuild_static_mask & 0b1000, 0);

    // Move near static caster inside C0: C0 must invalidate.
    scene.transform_mut(near)?.position.x = 1.5;
    view.capture(&mut scene, cam, 640, 360)?;
    ex.extract(&scene, &view, sun, &settings, 640, 360);
    assert_ne!(ex.cache_plan.rebuild_static_mask & 0b0001, 0);

    // Verify SIMD light-space overlap parity against scalar across 0..17 boxes + NaN hidden rows.
    let slice = ex.shadow_cache.entries[0].cached_slice;
    for n in [0usize, 1, 3, 4, 5, 7, 8, 9, 17] {
        let mut cx = Vec::with_capacity(n);
        let mut cy = Vec::with_capacity(n);
        let mut cz = Vec::with_capacity(n);
        let mut hx = Vec::with_capacity(n);
        let mut hy = Vec::with_capacity(n);
        let mut hz = Vec::with_capacity(n);
        for i in 0..n {
            cx.push(if i == 0 && n > 1 {
                f32::NAN
            } else {
                500. + i as f32 * 20.
            });
            cy.push(500.);
            cz.push(500.);
            hx.push(1.);
            hy.push(1.);
            hz.push(1.);
        }
        let streams = BoxStreams {
            cx: &cx,
            cy: &cy,
            cz: &cz,
            hx: &hx,
            hy: &hy,
            hz: &hz,
        };
        let expected = (0..n).any(|i| {
            slice_overlaps_box(
                &slice,
                Vec3::new(cx[i], cy[i], cz[i]),
                Vec3::new(hx[i], hy[i], hz[i]),
            )
        });
        assert_eq!(slice_overlaps_any_box_simd(&slice, streams), expected);
        if n > 0 {
            let last = n - 1;
            cx[last] = 0.;
            cy[last] = 2.;
            cz[last] = -3.;
            let streams = BoxStreams {
                cx: &cx,
                cy: &cy,
                cz: &cz,
                hx: &hx,
                hy: &hy,
                hz: &hz,
            };
            let expected = (0..n).any(|i| {
                slice_overlaps_box(
                    &slice,
                    Vec3::new(cx[i], cy[i], cz[i]),
                    Vec3::new(hx[i], hy[i], hz[i]),
                )
            });
            assert_eq!(slice_overlaps_any_box_simd(&slice, streams), expected);
        }
    }
    Ok(())
}

/// Repeated settled-caster evictions trigger thrash cooldown with exponential backoff, while
/// `settle_resting = false` disables resting-caster baking entirely.
#[test]
fn settle_thrash_cooldown_stops_repeated_evictions_and_backs_off() -> Result<()> {
    let mut scene = Scene::new();
    let cam = scene
        .add("camera")
        .at(0., 5., 12.)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(55., 0.1, 200.))
        .id();
    let mesh = Mesh::new(Geometry::box_geometry(1.2, 1.2, 1.2)?, Vec3::ONE);
    let a = scene.add("a").at(-1.5, 0.6, 0.).with(mesh.clone()).id();
    let b = scene.add("b").at(1.5, 0.6, 0.).with(mesh).id();
    let mut settings = LightingSettings {
        stages: STAGE_CSM | STAGE_SHADOW_CACHE,
        ..Default::default()
    };
    settings.cache.settle_thrash_cooldown = 8;
    let sun = SunLight::default();
    let mut view = RenderList::new();
    let mut ex = SceneLightingExtractor::new();

    // Frame 0: both rest and get baked into static pages.
    view.capture(&mut scene, cam, 320, 180)?;
    ex.extract(&scene, &view, sun, &settings, 320, 180);
    ex.confirm_shadows_rendered(1);
    assert!((0..4).any(|c| ex.page_settled(c, 0)));
    assert!((0..4).any(|c| ex.page_settled(c, 1)));

    // Frame 1: `a` wakes -> 1st eviction sets window, re-bakes `b` immediately.
    scene.transform_mut(a)?.position.x += 0.25;
    view.capture(&mut scene, cam, 320, 180)?;
    ex.extract(&scene, &view, sun, &settings, 320, 180);
    ex.confirm_shadows_rendered(1);
    assert!((0..4).any(|c| ex.page_settled(c, 1)));

    // Frame 2: `b` wakes within the window -> 2nd eviction triggers thrash cooldown & stops baking.
    scene.transform_mut(b)?.position.x += 0.25;
    view.capture(&mut scene, cam, 320, 180)?;
    ex.extract(&scene, &view, sun, &settings, 320, 180);
    ex.confirm_shadows_rendered(1);
    assert!(ex.settle_cooldown.iter().any(|&cd| cd > 0));
    assert!(!(0..4).any(|c| ex.page_settled(c, 0) || ex.page_settled(c, 1)));

    // Frame 3: `a` moves again during cooldown -> ZERO static rebuilds!
    scene.transform_mut(a)?.position.x += 0.25;
    view.capture(&mut scene, cam, 320, 180)?;
    ex.extract(&scene, &view, sun, &settings, 320, 180);
    ex.confirm_shadows_rendered(1);
    assert_eq!(ex.cache_plan.rebuild_static_mask, 0);

    // Explicit opt-out: `settle_resting = false` never settles resting casters even after cooldown.
    settings.cache.settle_resting = false;
    ex.invalidate_static_shadows();
    view.capture(&mut scene, cam, 320, 180)?;
    ex.extract(&scene, &view, sun, &settings, 320, 180);
    ex.confirm_shadows_rendered(1);
    assert!(!(0..4).any(|c| ex.page_settled(c, 0) || ex.page_settled(c, 1)));
    Ok(())
}
