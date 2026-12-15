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
        gpu::{self, wgpu as w},
        lighting::{DebugView, LightingPipeline, STAGE_CSM, STAGE_SHADOW_CACHE},
    };
    let Ok(adapter) =
        pollster::block_on(w::Instance::default().request_adapter(&Default::default()))
    else {
        return Ok(());
    };
    let (device, queue) = pollster::block_on(gpu::request_device(&adapter))?;
    let format = w::TextureFormat::Rgba8Unorm;
    let target = device.create_texture(&w::TextureDescriptor {
        label: None,
        size: w::Extent3d {
            width: 256,
            height: 128,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format,
        usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let row = device.create_buffer(&w::BufferDescriptor {
        label: None,
        size: 1024,
        usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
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
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut src = target.as_image_copy();
        src.origin.y = 64;
        encoder.copy_texture_to_buffer(
            src,
            w::TexelCopyBufferInfo {
                buffer: &row,
                layout: Default::default(),
            },
            w::Extent3d {
                width: 256,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);
        row.slice(..).map_async(w::MapMode::Read, |_| ());
        device.poll(w::PollType::wait_indefinitely())?;
        let bytes = row.slice(..).get_mapped_range()?;
        let red = std::array::from_fn(|i| bytes[4 * i]);
        drop(bytes);
        row.unmap();
        Ok(red)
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
