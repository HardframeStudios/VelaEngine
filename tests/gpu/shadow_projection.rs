//! Contracts for pinned pages, live shadow projections, and receiver-plane PCF.
#![cfg(feature = "shadow-cache")]

use anyhow::Result;
use vela::{
    lighting::{
        CameraSliceInput, SunLight,
        cache::{CascadeCacheConfig, ShadowCache, projected_sun_error},
        csm::{CascadeConfig, build_cascades},
    },
    prelude::*,
};

pub fn camera(eye: Vec3) -> Result<CameraSliceInput> {
    Ok(CameraSliceInput::from_matrices(
        Affine3A::from_translation(-eye),
        Camera::perspective(60., 0.1, 200.).projection_matrix(16. / 9.)?,
        eye,
        0.1,
        200.,
        false,
    ))
}

#[test]
fn low_sun_motion_invalidates_near_pages_before_far_pages() -> Result<()> {
    let cam = camera(Vec3::ZERO)?;
    let cfg = CascadeConfig {
        max_distance: 108.,
        distribution_ratio: 2.25,
        caster_back_distance: 112.,
        ..Default::default()
    };
    let policy = CascadeCacheConfig::default();
    let sun = |e: f32| Vec3::new(e.cos(), e.sin(), 0.);
    let mut cache = ShadowCache::new();
    let mut first = build_cascades(&cam, sun(0.156), &cfg);
    let plan = cache.evaluate_view(&policy, &cfg, sun(0.156), 0, &mut first, Some(&cam));
    cache.confirm_rendered(plan.rebuild_static_mask, 1);
    let next = sun(0.15601);
    assert!(projected_sun_error(&cache.entries[0], next) > policy.sun_error_texels);
    assert!(projected_sun_error(&cache.entries[3], next) < policy.sun_error_texels);
    let live = build_cascades(&cam, next, &cfg);
    let mut frame = live;
    let plan = cache.evaluate_view(&policy, &cfg, next, 0, &mut frame, Some(&cam));
    assert_ne!(plan.rebuild_static_mask & 1, 0);
    assert_ne!(plan.hit_mask & 8, 0);
    assert_eq!(
        frame.slices[3].view_projection,
        first.slices[3].view_projection
    );
    assert_eq!(frame.slices[0].basis, live.basis);
    assert_eq!(frame.simd.row_z, live.basis.z_axis);
    for (i, active) in frame.movable_slices.iter().enumerate() {
        assert_eq!(active.view_projection, live.slices[i].view_projection);
        assert!(active.texel_size < frame.slices[i].texel_size);
    }
    Ok(())
}

#[test]
fn snapped_grid_translates_in_whole_texels_far_from_origin() -> Result<()> {
    let cfg = CascadeConfig {
        max_distance: 108.,
        ..Default::default()
    };
    let sun = Vec3::new(0.3, 0.15, -0.93);
    let point = Vec3::new(8030., 1., -8020.);
    let project = |eye| -> Result<Vec2> {
        let slice = build_cascades(&camera(eye)?, sun, &cfg).slices[0];
        Ok(slice.view_projection.transform_point3(point).truncate()
            * (cfg.shadow_size as f32 * 0.5))
    };
    let origin = project(point)?;
    for step in 1..=16 {
        let delta = project(point + Vec3::X * (step as f32 * 0.022))? - origin;
        assert!((delta - delta.round()).abs().max_element() < 1. / 256.);
    }
    Ok(())
}

#[test]
fn sun_radius_uses_radians_and_follows_a_visible_disk() {
    let sun = SunLight::default();
    assert_eq!(sun.angular_radius(0.), 0.00465);
    assert_eq!(sun.angular_radius(0.021), 0.021);
    assert_eq!(
        DirectionalLight::new(Vec3::ONE, 1.).source_radius,
        sun.source_radius
    );
}

#[test]
fn static_padding_does_not_enlarge_the_movable_caster_list() -> Result<()> {
    use vela::lighting::{LightingSettings, STAGE_CSM, STAGE_SHADOW_CACHE, SceneLightingExtractor};
    let settings = LightingSettings {
        stages: STAGE_CSM | STAGE_SHADOW_CACHE,
        csm: CascadeConfig {
            cascade_count: 1,
            max_distance: 8.,
            receiver_culling: false,
            ..Default::default()
        },
        ..Default::default()
    };
    let sun = SunLight {
        direction: Vec3::Z,
        ..Default::default()
    };
    let mut scene = Scene::new();
    let cam = scene
        .add("camera")
        .with(Camera::orthographic(4., 0.1, 20.))
        .id();
    let mut view = RenderList::new();
    view.capture(&mut scene, cam, 128, 64)?;
    let mut extractor = SceneLightingExtractor::new();
    extractor.extract(&scene, &view, sun, &settings, 128, 64);
    let Some(initial) = extractor.cascades else {
        anyhow::bail!("missing cascades")
    };
    let radius = initial.movable_slices[0].radius;
    let cube = Mesh::new(Geometry::box_geometry(0.1, 0.1, 0.1)?, Vec3::ONE);
    scene
        .add("fixed")
        .at(1.06 * radius, 0., -3.)
        .with(cube.clone().as_static());
    scene.add("mover").at(1.06 * radius, 0., -3.).with(cube);
    view.capture(&mut scene, cam, 128, 64)?;
    extractor.extract(&scene, &view, sun, &settings, 128, 64);
    // The mover is outside the live slice but inside the padded page, so the
    // rebuild bakes it. A later in-page camera move must not pull it back.
    assert_eq!(extractor.static_lists[0].caster_count(), 2);
    assert_eq!(extractor.movable_lists[0].caster_count(), 0);
    extractor.confirm_shadows_rendered(1);
    scene.transform_mut(cam)?.position.x = 0.1 * radius;
    view.capture(&mut scene, cam, 128, 64)?;
    extractor.extract(&scene, &view, sun, &settings, 128, 64);
    assert_eq!(extractor.cache_plan.hit_mask, 1);
    assert_eq!(extractor.movable_lists[0].caster_count(), 0);
    Ok(())
}

#[cfg(feature = "software")]
#[test]
fn sloped_receiver_never_shadows_itself_but_a_blocker_still_does() -> Result<()> {
    let mut map = vela::software::ShadowMap::new(64)?;
    let normal = Vec3::new(2., 0., 1.).normalize();
    for (index, depth) in map.depth.values.iter_mut().enumerate() {
        let x = ((index % 64) as f32 + 0.5) / 32. - 1.;
        *depth = (0.5 - 2. * x).clamp(0., 1.);
    }
    for step in 0..64 {
        let x = step as f32 / 2048.;
        let p = Vec3::new(x, 0., 0.5 - 2. * x);
        assert_eq!(map.visibility_oriented(p, normal, Vec3::Z), 1.);
    }
    map.depth.values.fill(0.95);
    assert_eq!(map.visibility_oriented(Vec3::Z * 0.5, normal, Vec3::Z), 0.);
    Ok(())
}

#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
#[test]
fn grazing_plane_and_soft_blocker_in_the_rendered_image() -> Result<()> {
    use anyhow::Context;
    use vela::{
        gpu::wgpu as w,
        lighting::{DebugView, LightingPipeline, STAGE_CSM, STAGE_SHADOW_CACHE},
    };
    let Some(lease) = crate::support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8Unorm;
    let target = crate::support::target(&device, format, [256, 128]);
    let view = target.create_view(&Default::default());
    let mut pipe = LightingPipeline::new(&device, &queue, format, 256, 128, 512);
    pipe.settings.stages = 0;
    pipe.settings.debug_view = DebugView::DirectOnly;
    pipe.settings.csm.shadow_size = 512;
    pipe.settings.csm.cascade_count = 1;
    pipe.settings.csm.max_distance = 12.;
    let mut scene = Scene::new();
    let mut lens = Camera::orthographic(4., 0.1, 20.);
    lens.layers = 1;
    let cam = scene.add("camera").at(0., 0., 8.).with(lens).id();
    let sun = scene
        .add("sun")
        .at(1., 0., 0.157)
        .with(DirectionalLight::new(Vec3::ONE, 1.))
        .id();
    scene
        .add("receiver")
        .with(Mesh::new(Geometry::box_geometry(12., 8., 0.1)?, Vec3::ONE).as_static());
    let render = |pipe: &mut LightingPipeline, scene: &mut Scene| -> Result<[u8; 256]> {
        pipe.render(&queue, scene, cam, &view)?;
        let mut row = target.as_image_copy();
        row.origin.y = 64;
        let bytes = crate::support::read_rect(&device, &queue, row, [256, 1])?;
        Ok(std::array::from_fn(|i| bytes[4 * i]))
    };
    let unshadowed = render(&mut pipe, &mut scene)?;
    assert!(unshadowed[128] > 0);
    pipe.settings.stages = STAGE_CSM | STAGE_SHADOW_CACHE;
    assert_eq!(render(&mut pipe, &mut scene)?, unshadowed);

    scene.transform_mut(sun)?.position = Vec3::Z;
    let mut blocker = Mesh::new(Geometry::box_geometry(2., 4., 0.1)?, Vec3::ONE);
    blocker.layers = 2;
    let id = scene.add("shadow only").with(blocker).id();
    // Count partially lit pixels on both edges. At 32 px/m, the large disk
    // seen from 4 m produces ~10 px radius vs ~2.5 px in the other cases.
    for pinned in [false, true] {
        scene.get_mut::<Mesh>(id).context("blocker")?.static_caster = pinned;
        let mut widths = [0; 3];
        for (width, (distance, radius)) in
            widths.iter_mut().zip([(1., 0.08), (4., 0.02), (4., 0.08)])
        {
            scene.transform_mut(id)?.position.z = distance;
            scene
                .get_mut::<DirectionalLight>(sun)
                .context("sun")?
                .source_radius = radius;
            let pixels = render(&mut pipe, &mut scene)?;
            assert!(pixels[128] < pixels[0] / 4);
            let margin = pixels[0] / 16;
            *width = pixels
                .iter()
                .filter(|&&v| v > margin && v < pixels[0] - margin)
                .count();
        }
        assert!(widths[2] > widths[0].max(widths[1]) + 4, "{widths:?}");
    }
    Ok(())
}

#[cfg(all(feature = "local-shadows", feature = "area-lights"))]
#[test]
fn local_shadow_budget_occludes_spot_and_area_and_caches_static_slots() -> anyhow::Result<()> {
    use anyhow::Context;
    use vela::gpu::wgpu as w;
    use vela::lighting::{LightingPipeline, STAGE_CLUSTERED_LIGHTS, STAGE_HDR};
    use vela::prelude::*;
    let Some(lease) = crate::support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8Unorm;
    let target = crate::support::target(&device, format, [128, 64]);
    let view = target.create_view(&Default::default());

    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    let mut lens = Camera::orthographic(8., 0.1, 20.);
    lens.layers = 1;
    let cam = scene
        .add("cam")
        .at(0., 6., 0.)
        .rotate(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2))
        .with(lens)
        .id();
    // Wide matte white floor at y = 0.
    let floor_mat = Material {
        color: Vec3::ONE,
        roughness: 1.0,
        ..Default::default()
    };
    scene
        .add("floor")
        .at(0., -0.05, 0.)
        .with(Mesh::new(Geometry::box_geometry(24., 0.1, 12.)?, floor_mat).as_static());

    // Left half (-4, 0, 0): SpotLight at (-4, 3, 0) shining -Y with a movable blocker (range 5.5m).
    scene
        .add("spot")
        .at(-4., 3., 0.)
        .rotate(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2))
        .with(SpotLight::new(Vec3::ONE, 60., 5.5, 0.7, 0.2).with_shadows(true));
    let spot_blocker = scene
        .add("spot_blocker")
        .at(-4., 1.2, 0.)
        .with(Mesh::new(
            Geometry::box_geometry(0.9, 0.2, 0.9)?,
            Vec3::ZERO,
        ))
        .id();

    // Right half (+4, 0, 0): RectAreaLight at (+4, 3, 0) shining -Y with a static blocker (range 5.5m).
    scene
        .add("area")
        .at(4., 3., 0.)
        .rotate(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2))
        .with(
            RectAreaLight::new(Vec3::ONE, 180., 1.0, 0.4)
                .with_distance(5.5)
                .with_shadows(true),
        );
    scene
        .add("area_blocker")
        .at(4., 1.2, 0.)
        .with(Mesh::new(Geometry::box_geometry(0.9, 0.2, 0.9)?, Vec3::ZERO).as_static());

    let mut pipe = LightingPipeline::new(&device, &queue, format, 128, 64, 64);
    pipe.settings.stages = STAGE_HDR | STAGE_CLUSTERED_LIGHTS;
    pipe.settings.exposure = 1.;

    let sample_at =
        |pipe: &mut LightingPipeline, scene: &mut Scene, px: u32, py: u32| -> Result<u8> {
            pipe.render(&queue, scene, cam, &view)?;
            let mut copy = target.as_image_copy();
            copy.origin = w::Origin3d { x: px, y: py, z: 0 };
            Ok(crate::support::read_rect(&device, &queue, copy, [1, 1])?[0])
        };

    // Shadow-only blockers on layer 2 so camera inspects the floor directly underneath.
    scene
        .get_mut::<Mesh>(spot_blocker)
        .context("spot blocker")?
        .layers = 2;
    let area_blocker = scene
        .iter::<Mesh>()
        .find(|&(id, _)| scene.name(id) == Some("area_blocker"))
        .map(|(id, _)| id)
        .context("area_blocker")?;
    scene
        .get_mut::<Mesh>(area_blocker)
        .context("area blocker")?
        .layers = 2;

    // 1. budget == 0: zero allocation, zero shadow slots, light passes through blockers.
    pipe.settings.local_shadows.budget = 0;
    let unlit_spot = sample_at(&mut pipe, &mut scene, 32, 32)?;
    let unlit_area = sample_at(&mut pipe, &mut scene, 96, 32)?;
    assert_eq!(pipe.renderer.local_shadows.budget, 0);
    assert_eq!(pipe.extractor.telemetry.local_shadow_slots, 0);
    assert_eq!(pipe.extractor.telemetry.local_shadow_renders, 0);
    assert!(
        unlit_spot > 60 && unlit_area > 60,
        "budget=0 must not shadow: spot={unlit_spot}, area={unlit_area}"
    );

    // 2. Enable budget = 4, resolution = 256: both spot & rect area cast shadows on Frame 1.
    pipe.settings.local_shadows.budget = 4;
    pipe.settings.local_shadows.resolution = 256;
    pipe.render(&queue, &mut scene, cam, &view)?;
    assert_eq!(pipe.extractor.telemetry.local_shadow_slots, 2);
    assert_eq!(pipe.extractor.telemetry.local_shadow_renders, 2);
    assert_eq!(pipe.extractor.telemetry.local_shadow_cache_hits, 0);
    let img = crate::support::read_rect(&device, &queue, target.as_image_copy(), [128, 64])?;
    let spot_center = img[(32 * 128 + 32) * 4];
    let spot_lit_edge = img[(16 * 128 + 32) * 4];
    let area_center = img[(32 * 128 + 96) * 4];
    let area_lit_edge = img[(16 * 128 + 96) * 4];
    assert!(
        spot_center < spot_lit_edge / 4 && spot_lit_edge > 50,
        "spot shadow failed: center={spot_center}, edge={spot_lit_edge}"
    );
    assert!(
        area_center < area_lit_edge / 4 && area_lit_edge > 50,
        "area shadow failed: center={area_center}, edge={area_lit_edge}"
    );

    // 3. Frame 2 with camera pan (scene stationary): 100% cache hit (0 renders, 2 hits).
    scene.transform_mut(cam)?.position.x = 0.05;
    pipe.render(&queue, &mut scene, cam, &view)?;
    assert_eq!(pipe.extractor.telemetry.local_shadow_renders, 0);
    assert_eq!(pipe.extractor.telemetry.local_shadow_cache_hits, 2);

    // Dropping the backing array must evict both cached slots.
    let stages = pipe.settings.stages;
    pipe.settings.stages &= !vela::lighting::STAGE_CLUSTERED_LIGHTS;
    pipe.render(&queue, &mut scene, cam, &view)?;
    assert_eq!(pipe.renderer.local_shadows.budget, 0);
    pipe.settings.stages = stages;
    assert!(sample_at(&mut pipe, &mut scene, 32, 32)? < spot_lit_edge / 4);
    assert_eq!(pipe.extractor.telemetry.local_shadow_renders, 2);

    // Move the movable spot blocker out of the cone -> only spot slot re-renders!
    scene.transform_mut(cam)?.position.x = 0.0;
    scene.transform_mut(spot_blocker)?.position.z = 8.0;
    pipe.render(&queue, &mut scene, cam, &view)?;
    assert_eq!(pipe.extractor.telemetry.local_shadow_renders, 1);
    assert_eq!(pipe.extractor.telemetry.local_shadow_cache_hits, 1);
    let img2 = crate::support::read_rect(&device, &queue, target.as_image_copy(), [128, 64])?;
    let spot_unblocked = img2[(32 * 128 + 32) * 4];
    let area_still_blocked = img2[(32 * 128 + 96) * 4];
    assert!(
        spot_unblocked > 60,
        "moved blocker should clear spot shadow: {spot_unblocked}"
    );
    assert!(
        area_still_blocked < area_lit_edge / 4,
        "cached area shadow must remain occluded: {area_still_blocked}"
    );

    // 5. Frame 4: steady again -> 100% cache hit.
    pipe.render(&queue, &mut scene, cam, &view)?;
    assert_eq!(pipe.extractor.telemetry.local_shadow_renders, 0);
    assert_eq!(pipe.extractor.telemetry.local_shadow_cache_hits, 2);
    Ok(())
}
