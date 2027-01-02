//! Exercise the real shader graph, including temporal state changes and HDR ordering.
#![cfg(all(feature = "post", not(target_arch = "wasm32")))]

use crate::support::{self, read_texel};
use anyhow::Result;
use vela::{
    gpu::wgpu as w,
    lighting::{LightingPipeline, STAGE_HDR},
    post::*,
    prelude::*,
};

#[cfg(feature = "dynamic-resolution")]
#[test]
pub fn abandoned_timestamps_do_not_stall_or_contaminate_the_next_view() -> Result<()> {
    use vela::lighting::gpu_timers::{SLOT_POST, SLOT_PREPASS, StageTimers};

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let Some(mut timers) = StageTimers::new(&device, &queue) else {
        return Ok(());
    };
    let target = support::target(&device, w::TextureFormat::Rgba8Unorm, [8, 8]);
    let view = target.create_view(&Default::default());
    let record = |timers: &mut StageTimers, slot| {
        let mut encoder = device.create_command_encoder(&Default::default());
        let writes = timers.render_writes(slot);
        assert!(writes.is_some());
        {
            let _pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                timestamp_writes: writes,
                color_attachments: &[Some(w::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: w::Operations {
                        load: w::LoadOp::Clear(w::Color::BLACK),
                        store: w::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
        }
        timers.finish(&mut encoder);
        encoder
    };
    drop(record(&mut timers, SLOT_PREPASS));
    drop(record(&mut timers, SLOT_POST).finish());
    let _ = timers.poll();
    queue.submit([record(&mut timers, SLOT_POST).finish()]);
    for submit in [true, false] {
        let mut encoder = device.create_command_encoder(&Default::default());
        timers.resolve_deferred(&mut encoder);
        if submit {
            queue.submit([encoder.finish()]);
        }
    }
    device.poll(w::PollType::wait_indefinitely())?;
    assert_eq!(timers.poll().sample_seq, 0);
    queue.submit([record(&mut timers, SLOT_PREPASS).finish()]);
    timers.reset_view();
    for _ in 0..3 {
        queue.submit([record(&mut timers, SLOT_PREPASS).finish()]);
    }
    for _ in 0..2 {
        let mut encoder = device.create_command_encoder(&Default::default());
        timers.resolve_deferred(&mut encoder);
        queue.submit([encoder.finish()]);
    }
    device.poll(w::PollType::wait_indefinitely())?;
    let latest = timers.poll();
    assert_eq!(latest.sample_seq, 4);
    assert_eq!(timers.frame_ms, latest.frame_ms.map(|t| t as f32));
    assert_eq!(timers.take_frame_times().count(), 3);
    assert_eq!(timers.take_frame_times().count(), 0);
    Ok(())
}

#[test]
fn jitter_cycle_is_centered() {
    assert!(JITTER.iter().copied().sum::<Vec2>().length() < 1e-6);
}

#[cfg(all(
    feature = "motion-vectors",
    feature = "taa",
    any(
        feature = "transmission",
        feature = "render-forward-plus",
        all(feature = "gpu-skinning", feature = "morph-targets")
    )
))]
fn motion_target(device: &w::Device, queue: &w::Queue) -> (LightingPipeline, w::TextureView) {
    let format = w::TextureFormat::Rgba8Unorm;
    let target = support::target(device, format, [64, 64]).create_view(&Default::default());
    let mut pipe = LightingPipeline::new(device, queue, format, 64, 64, 64);
    pipe.settings.stages = STAGE_HDR;
    let mut settings = PostSettings::linear();
    settings.temporal.feedback = 0.9;
    settings.temporal.motion_vectors = true;
    pipe.enable_post(settings);
    (pipe, target)
}

#[cfg(all(
    feature = "motion-vectors",
    feature = "taa",
    feature = "render-forward-plus"
))]
#[test]
fn forward_motion_tracks_edit_hold_and_camera_only_frames() -> Result<()> {
    use anyhow::Context;
    use vela::lighting::RenderMethod;
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    for samples in [1, 4] {
        let (mut pipe, target) = motion_target(&device, &queue);
        pipe.settings.render_method = RenderMethod::ForwardPlus;
        pipe.settings.render_config.forward_plus.msaa_samples = samples;
        let mut scene = Scene::new();
        let camera = scene
            .add("camera")
            .with(Camera::orthographic(4., 0.1, 100.))
            .id();
        let actor = scene
            .add("actor")
            .at(0., 0., -4.)
            .with(Mesh::new(Geometry::box_geometry(2., 2., 1.)?, Vec3::ONE))
            .id();
        pipe.render(&queue, &mut scene, camera, &target)?;
        // Orthographic width 4: a quarter unit translates to 1/16 in UV.
        for (move_actor, move_eye, expected) in [
            (false, false, 0),
            (true, false, 0x2c00),
            (false, false, 0),
            (false, true, 0xac00),
            (false, false, 0),
        ] {
            if move_actor {
                scene.transform_mut(actor)?.position.x += 0.25;
            }
            if move_eye {
                scene.transform_mut(camera)?.position.x += 0.25;
            }
            pipe.render(&queue, &mut scene, camera, &target)?;
            let texture = pipe
                .post
                .as_ref()
                .and_then(PostProcessor::motion_vectors)
                .context("motion vectors")?
                .texture();
            let bytes = read_texel::<8>(&device, &queue, texture, [32, 32])?;
            let half = u16::from_le_bytes([bytes[0], bytes[1]]);
            assert!(
                half.abs_diff(expected) <= 1 || (expected == 0 && half & 0x7fff <= 1),
                "{samples}x MSAA: {half:#x} vs {expected:#x}"
            );
        }
    }
    Ok(())
}

#[cfg(all(
    feature = "motion-vectors",
    feature = "gpu-skinning",
    feature = "morph-targets",
    feature = "taa"
))]
#[test]
fn deformation_composes_with_rigid_motion_and_stops_on_held_frames() -> Result<()> {
    use anyhow::Context;
    use vela::{
        animation::{BonePalette, Influence, SurfacePoint},
        gpu::skinning::*,
    };
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let (mut pipe, target) = motion_target(&device, &queue);
    let mut scene = Scene::new();
    let camera = scene
        .add("camera")
        .with(Camera::orthographic(4., 0.1, 100.))
        .id();
    let g = Geometry::box_geometry(2., 2., 1.)?;
    // Reserve a nonzero base vertex and overlap a rigid occluder.
    vela::gpu::lock_scene(&pipe.scene_gpu)
        .pool
        .ensure_base(&device, &queue, &g)?;
    scene
        .add("foreground")
        .at(-1.5, 0., -2.)
        .with(Mesh::new(g.clone(), Vec3::ONE));
    let n = g.vertices().len();
    let morph = MorphTargets {
        vertices: n,
        deltas: vec![
            SurfacePoint {
                position: Vec3::X,
                normal: Vec3::ZERO
            };
            n
        ],
    };
    let mut skin = GpuSkin::new(
        &device,
        SkinningPipeline::new(&device).into(),
        SkinSource {
            geometry: &g,
            bounds: g.bounds(),
            bones: 1,
            morphs: Some(&morph),
            influences: &vec![
                Influence {
                    joints: [0; 4],
                    weights: [1., 0., 0., 0.]
                };
                n
            ],
        },
    )?;
    let actor = scene
        .add("actor")
        .at(0., 0., -4.)
        .with(Mesh::new(skin.geometry.clone(), Vec3::ONE))
        .id();
    #[cfg(feature = "transmission")]
    scene
        .add("lens over animated mesh")
        .at(0.5, 0., -2.)
        .with(Dielectric::default())
        .scale(Vec3::splat(0.25));
    let mut palette = BonePalette::new(1);
    // Expected RGBA16F velocity = (bone + morph + model - camera) delta / 4.
    let revision = |pipe: &LightingPipeline, skin: &GpuSkin| {
        let gpu = vela::gpu::lock_scene(&pipe.scene_gpu);
        gpu.pool
            .slot(skin.geometry.key())?
            .deformation
            .get()
            .map(|p| p.revision.load(std::sync::atomic::Ordering::Relaxed))
    };
    for (pose, model, eye, expected, foreground) in [
        (Some((0., 0.)), 0., 0., 0, 0),
        (Some((0.25, 0.)), 0., 0., 0x2c00, 0),
        (Some((0.25, 0.25)), 0., 0., 0x2c00, 0),
        (Some((0., 0.25)), -0.25, 0., 0xb000, 0),
        (Some((0.25, 0.25)), -0.25, -0.125, 0x2e00, 0x2800),
        // LOD holds still invoke the render hook, including under rigid motion.
        (None, -0.25, -0.125, 0, 0),
        (None, 0., -0.125, 0x2c00, 0),
        (Some((0., 0.25)), 0., -0.125, 0xac00, 0),
    ] {
        scene.transform_mut(camera)?.position.x = eye;
        scene.transform_mut(actor)?.position.x = model;
        let prior = revision(&pipe, &skin);
        if let Some((bone, weight)) = pose {
            palette.current[0] = Mat4::from_translation(Vec3::X * bone);
            // A superseded simulation pose must not become the velocity reference.
            skin.prepare(&mut scene, &[actor], &palette, &[-1.])?;
            let bounds = skin.prepare(&mut scene, &[actor], &palette, &[weight])?;
            assert!((bounds.center.x - bone - weight).abs() < 1e-5);
        }
        if prior.is_none() {
            // Culled before the first capture: keep this same pose pending
            // until the pool actually contains the mesh.
            let gpu = vela::gpu::lock_scene(&pipe.scene_gpu);
            let mut encoder = device.create_command_encoder(&Default::default());
            let mut pass = encoder.begin_compute_pass(&Default::default());
            skin.dispatch(&device, &queue, &mut pass, &gpu.pool)?;
            assert!(skin.pending && !skin.history);
        }
        pipe.capture_view(&mut scene, camera, &target)?;
        pipe.render_captured_with(
            &queue,
            &mut scene,
            camera,
            &target,
            |pipe, encoder| {
                let gpu = vela::gpu::lock_scene(&pipe.scene_gpu);
                let mut pass = encoder.begin_compute_pass(&Default::default());
                skin.dispatch(&device, &queue, &mut pass, &gpu.pool)?;
                Ok(())
            },
            |_| {},
        )?;
        if pose.is_none() {
            assert!(prior.is_some());
            assert_eq!(revision(&pipe, &skin), prior);
        }
        let texture = pipe
            .post
            .as_ref()
            .and_then(PostProcessor::motion_vectors)
            .context("motion vectors")?
            .texture();
        for (x, expected) in [
            (32, expected),
            (22, foreground),
            #[cfg(feature = "transmission")]
            (40, foreground),
        ] {
            let bytes = read_texel::<8>(&device, &queue, texture, [x, 32])?;
            let half = u16::from_le_bytes([bytes[0], bytes[1]]);
            assert!(
                half.abs_diff(expected) <= 1 || (expected == 0 && half & 0x7fff <= 1),
                "pose {pose:?} model {model} x {x}: {half:#x} vs {expected:#x}"
            );
        }
    }
    pipe.render(&queue, &mut scene, camera, &target)?;
    let texture = pipe
        .post
        .as_ref()
        .and_then(PostProcessor::motion_vectors)
        .context("held frame")?
        .texture();
    let bytes = read_texel::<8>(&device, &queue, texture, [32, 32])?;
    for &lane in bytes[..4].as_chunks::<2>().0 {
        assert!(u16::from_le_bytes(lane) & 0x7fff <= 1);
    }
    // Also exercise the ordinary TAA path, without a velocity attachment.
    pipe.post
        .as_mut()
        .context("post")?
        .settings
        .temporal
        .motion_vectors = false;
    skin.prepare(&mut scene, &[actor], &palette, &[0.])?;
    pipe.capture_view(&mut scene, camera, &target)?;
    pipe.render_captured_with(
        &queue,
        &mut scene,
        camera,
        &target,
        |pipe, encoder| {
            let gpu = vela::gpu::lock_scene(&pipe.scene_gpu);
            skin.dispatch(
                &device,
                &queue,
                &mut encoder.begin_compute_pass(&Default::default()),
                &gpu.pool,
            )?;
            Ok(())
        },
        |_| {},
    )?;
    device.poll(w::PollType::wait_indefinitely())?;
    Ok(())
}

#[cfg(feature = "glsl")]
#[test]
fn linear_chain_and_temporal_resets() -> Result<()> {
    use anyhow::Context;
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8Unorm;
    let target = |width, height, format| support::target(&device, format, [width, height]);
    let mut scene = Scene::new();
    scene.background = Vec3::new(4., 1., 0.5);
    let camera = scene
        .add("camera")
        .with(Camera::perspective(60., 0.1, 100.))
        .id();
    let mut pipe = LightingPipeline::new(&device, &queue, format, 17, 11, 64);
    pipe.settings.stages = STAGE_HDR;
    pipe.settings.exposure = 0.5;
    let out = target(17, 11, format);
    let view = out.create_view(&Default::default());
    pipe.enable_post(PostSettings::linear());
    pipe.render(&queue, &mut scene, camera, &view)?;
    let [r, g, b, a] = read_texel::<4>(&device, &queue, &out, [0, 0])?;
    assert!(
        r == 255 && g.abs_diff(128) <= 1 && b.abs_diff(64) <= 1 && a == 255,
        "linear: {r},{g},{b},{a}"
    );
    let post = pipe.post.as_mut().context("missing processor")?;
    post.set_pre_tonemap(Some("return radiance / (1.0 + radiance);"))?;
    assert!(post.set_pre_tonemap(Some("return ???;")).is_err());
    pipe.render(&queue, &mut scene, camera, &view)?;
    let [r, g, b, _] = read_texel::<4>(&device, &queue, &out, [0, 0])?;
    assert!(
        r.abs_diff(102) <= 1 && g.abs_diff(64) <= 1 && b.abs_diff(43) <= 1,
        "pre-exposure: {r},{g},{b}"
    );
    let post = pipe.post.as_mut().context("missing processor")?;
    post.set_pre_tonemap(None)?;
    post.settings.exposure.middle_grey = 0.18;
    post.settings.exposure.min_gain = 0.001;
    post.settings.temporal.feedback = 0.9;
    pipe.settings.exposure = 1.;
    scene.background = Vec3::splat(2.);
    pipe.render(&queue, &mut scene, camera, &view)?;
    assert!(read_texel::<4>(&device, &queue, &out, [0, 0])?[0].abs_diff(46) <= 2);
    scene.background = Vec3::splat(0.2);
    pipe.render(&queue, &mut scene, camera, &view)?;
    assert!(read_texel::<4>(&device, &queue, &out, [0, 0])?[0] < 15);
    // Downstream topology changes must not reset adaptation to the new
    // scene's instant gain. Tightening a gain limit takes effect immediately.
    let post = pipe.post.as_mut().context("missing processor")?;
    post.settings.bloom.strength = 0.1;
    post.settings.bloom.anamorphic = 1.;
    post.settings.temporal.shutter_degrees = 180.;
    pipe.render(&queue, &mut scene, camera, &view)?;
    assert!(read_texel::<4>(&device, &queue, &out, [0, 0])?[0] < 15);
    let post = pipe.post.as_mut().context("missing processor")?;
    post.settings.exposure.min_gain = 0.6;
    pipe.render(&queue, &mut scene, camera, &view)?;
    assert!(read_texel::<4>(&device, &queue, &out, [0, 0])?[0].abs_diff(31) <= 2);
    pipe.post
        .as_mut()
        .context("missing processor")?
        .reset_history();
    pipe.render(&queue, &mut scene, camera, &view)?;
    assert!(read_texel::<4>(&device, &queue, &out, [0, 0])?[0].abs_diff(46) <= 2);
    #[cfg(feature = "temporal-upscaling")]
    {
        let post = pipe.post.as_mut().context("post")?;
        post.set_pre_tonemap(Some("return radiance;"))?;
        #[cfg(feature = "motion-vectors")]
        {
            post.settings.temporal.motion_vectors = true;
        }
        let mut history = None;
        for scale in [0.5, 0.75, 1.] {
            pipe.post.as_mut().context("post")?.settings.render_scale = scale;
            pipe.render(&queue, &mut scene, camera, &view)?;
            let post = pipe.post.as_ref().context("post")?;
            let targets = post.targets.as_ref().context("targets")?;
            let raster = scaled_extent([17, 11], scale);
            assert_eq!(
                [pipe.renderer.screen.width, pipe.renderer.screen.height],
                raster
            );
            assert_eq!(
                targets.custom.as_ref().context("custom")?.texture().width(),
                raster[0]
            );
            let buffer = &targets.history.as_ref().context("history")?[0];
            assert_eq!(buffer.texture().size(), out.size());
            assert_eq!(history.get_or_insert_with(|| buffer.clone()), buffer);
            #[cfg(feature = "motion-vectors")]
            assert_eq!(
                post.motion_vectors().context("vectors")?.texture().size(),
                out.size()
            );
            assert!(read_texel::<4>(&device, &queue, &out, [0, 0])?[0].abs_diff(46) <= 2);
        }
        let post = pipe.post.as_mut().context("post")?;
        post.set_pre_tonemap(None)?;
        post.settings.render_scale = 0.5;
        post.settings.temporal.feedback = 0.;
        assert_eq!(post.render_extent([17, 11]), [17, 11]);
        #[cfg(feature = "dynamic-resolution")]
        {
            post.settings.temporal.feedback = 0.9;
            post.settings.dynamic_resolution = Some(DynamicResolution {
                target_ms: 0.0001,
                ..Default::default()
            });
            for _ in 0..10 {
                pipe.render(&queue, &mut scene, camera, &view)?;
                device.poll(w::PollType::wait_indefinitely())?;
            }
            if pipe.renderer.timers.is_some() {
                assert!(
                    pipe.renderer.screen.width < 17,
                    "GPU feedback must shrink raster"
                );
            }
            let timers = pipe.renderer.timers.take();
            let post = pipe.post.as_mut().context("post")?;
            post.settings.dynamic_resolution = Some(DynamicResolution {
                target_ms: 0.0001,
                max_scale: 0.875,
                ..Default::default()
            });
            let extent = scaled_extent([17, 11], 0.875);
            pipe.post_delta_seconds = 0.5;
            for _ in 0..32 {
                assert_eq!(pipe.scene_extent([17, 11], true), extent);
                assert_eq!(pipe.post.as_ref().context("post")?.resolution.count, 0);
            }
            pipe.post_delta_seconds = 1. / 60.;
            pipe.renderer.timers = timers;
        }
    }
    pipe.enable_post(PostSettings::rain());
    #[cfg(feature = "temporal-upscaling")]
    {
        pipe.post.as_mut().context("post")?.settings.render_scale = 0.5;
    }
    if lease
        .adapter
        .features()
        .contains(w::Features::RG11B10UFLOAT_RENDERABLE)
    {
        assert_eq!(
            graph::bloom_format(&device),
            w::TextureFormat::Rg11b10Ufloat
        );
    }
    for (width, height) in [(1, 1), (5, 3), (17, 11)] {
        let resized = target(width, height, format);
        let view = resized.create_view(&Default::default());
        for _ in 0..2 {
            pipe.render(&queue, &mut scene, camera, &view)?;
        }
        assert_eq!(read_texel::<4>(&device, &queue, &resized, [0, 0])?[3], 255);
    }
    // Rigid motion and camera motion are independent. The same instance must
    // not retain a velocity when its transform stops changing.
    let cube = scene
        .add("moving")
        .at(0., 0., -4.)
        .with(Mesh::new(Geometry::box_geometry(1., 1., 1.)?, Vec3::ONE))
        .id();
    pipe.render(&queue, &mut scene, camera, &view)?;
    scene.transform_mut(cube)?.position.x = 0.5;
    pipe.render(&queue, &mut scene, camera, &view)?;
    let [item] = pipe.motion.transforms.as_slice() else {
        anyhow::bail!("missing rigid motion")
    };
    assert_eq!(item.row, 0);
    let projection = Camera::perspective(60., 0.1, 100.).projection_matrix(17. / 11.)?;
    let before = projection * Vec3::new(0., 0., -4.).extend(1.);
    let after = projection * Vec3::new(0.5, 0., -4.).extend(1.);
    assert!((item.previous_from_current * after).abs_diff_eq(before, 0.0001));
    pipe.render(&queue, &mut scene, camera, &view)?;
    assert!(pipe.motion.transforms.is_empty());
    pipe.settings.hdr.enabled = false;
    pipe.render(&queue, &mut scene, camera, &view)?;
    assert!(!pipe.renderer.vis_resolve.linear_output);
    assert!(pipe.post.as_ref().is_some_and(|p| p.previous.is_none()));

    // Peak-driven filmic compression keeps a bright line's color ratios.
    scene.background = Vec3::new(8., 2., 1.);
    let mut chroma = PostSettings::linear();
    chroma.color.filmic = true;
    chroma.color.highlight_chroma = 1.;
    pipe.settings.hdr.enabled = true;
    pipe.enable_post(chroma);
    pipe.render(&queue, &mut scene, camera, &view)?;
    let [r, g, b, _] = read_texel::<4>(&device, &queue, &out, [0, 0])?;
    assert!(r == 255 && g.abs_diff(64) <= 1 && b.abs_diff(32) <= 1);
    // Scene linear can exceed display white. The extended filmic shoulder must
    // compress, not clip, a value that would overflow the half-float source.
    let hdr = w::TextureFormat::Rgba16Float;
    let float_out = target(17, 11, hdr);
    let float_view = float_out.create_view(&Default::default());
    let mut pipe = LightingPipeline::new(&device, &queue, hdr, 17, 11, 64);
    pipe.settings.stages = STAGE_HDR;
    pipe.settings.exposure = 1.;
    scene.background = Vec3::new(100_000., 4., 0.18);
    let mut grade = PostSettings::linear();
    grade.color.filmic = true;
    grade.color.peak_white = 4.;
    pipe.enable_post(grade);
    pipe.render(&queue, &mut scene, camera, &float_view)?;
    let bytes = read_texel::<8>(&device, &queue, &float_out, [0, 0])?;
    let [r, g, b, a] =
        std::array::from_fn(|i| u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]));
    assert!(
        r <= 0x4400 && r > g && g > 0x3c00 && b < 0x3c00 && a == 0x3c00,
        "HDR: {bytes:?}"
    );
    Ok(())
}

// A moving impulse on a black background isolates shutter integration, bloom
// and the sky visibility test from any artistic choices in the demo scene.
#[test]
fn shutter_bloom_and_occluded_sun() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    // Standalone callers do not necessarily enable any optional device features.
    let (device, queue, _pipelines) = lease.open_with(&Default::default())?;
    assert_eq!(graph::bloom_format(&device), w::TextureFormat::Rgba16Float);
    let format = w::TextureFormat::Rgba8Unorm;
    let texture = |format, size| {
        device.create_texture(&w::TextureDescriptor {
            label: Some("post impulse"),
            size: w::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format,
            usage: w::TextureUsages::RENDER_ATTACHMENT
                | w::TextureUsages::COPY_SRC
                | w::TextureUsages::COPY_DST
                | w::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
    };
    let color = texture(format, 9);
    let depth = texture(format, 9);
    let motion = texture(format, 9);
    let out = texture(format, 9);
    let inputs = PostInputs {
        color: &color.create_view(&Default::default()),
        depth: &depth.create_view(&Default::default()),
        velocity: Some(&motion.create_view(&Default::default())),
        target: &out.create_view(&Default::default()),
    };
    let write = |tex: &w::Texture, values: &[[u8; 4]; 81]| {
        queue.write_texture(
            tex.as_image_copy(),
            values.as_flattened(),
            w::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(36),
                rows_per_image: None,
            },
            tex.size(),
        )
    };
    let mut pixels = [[0; 4]; 81];
    pixels[1] = [255; 4];
    write(&color, &pixels);
    write(&motion, &[[112, 0, 0, 0]; 81]);
    let frame = PostFrame {
        projection: Camera::perspective(60., 0.1, 100.).projection_matrix(1.)?,
        sun_direction: Vec3::NEG_Z,
        sun_radiance: Vec3::ONE,
        ..Default::default()
    };
    let render = |post: &mut PostProcessor| -> Result<u8> {
        let mut encoder = device.create_command_encoder(&Default::default());
        post.encode(&queue, &mut encoder, inputs, frame);
        queue.submit([encoder.finish()]);
        Ok(read_texel::<4>(&device, &queue, &out, [0, 0])?[0])
    };
    let mut s = PostSettings::linear();
    s.temporal.shutter_degrees = 180.;
    let mut post = PostProcessor::new(&device, format, s);
    assert_eq!(render(&mut post)?, 0);
    assert!(render(&mut post)? > 100);
    post.settings.temporal.shutter_degrees = 0.;
    post.settings.bloom.strength = 1.;
    post.settings.bloom.threshold = 0.;
    post.settings.bloom.knee = 0.;
    assert!(render(&mut post)? > 0);
    post.settings = PostSettings::linear();
    post.settings.lens.sun_flare = 2.;
    assert!(render(&mut post)? > 0);
    write(&depth, &[[128; 4]; 81]);
    post.reset_history();
    assert_eq!(render(&mut post)?, 0);

    let visibility = texture(w::TextureFormat::R32Uint, 9);
    let view = visibility.create_view(&Default::default());
    let sparse = |post: &mut PostProcessor, transforms: &[MotionTransform]| -> Result<u8> {
        let mut encoder = device.create_command_encoder(&Default::default());
        post.encode_with_objects(
            &queue,
            &mut encoder,
            PostInputs {
                velocity: None,
                ..inputs
            },
            frame,
            Some(ObjectMotion {
                visibility: &view,
                transforms,
            }),
        );
        queue.submit([encoder.finish()]);
        Ok(read_texel::<4>(&device, &queue, &out, [0, 0])?[0])
    };
    post.settings = s;
    post.reset_history();
    let rows = [0, 5].map(|row| MotionTransform {
        row,
        previous_from_current: Mat4::from_translation(Vec3::new(-8. / 9., 0., 0.)),
    });
    write(&visibility, &[0x8000_0006_u32.to_ne_bytes(); 81]);
    assert_eq!(sparse(&mut post, &rows)?, 0);
    assert!(sparse(&mut post, &rows)? > 100);
    write(&visibility, &[3_u32.to_ne_bytes(); 81]);
    assert_eq!(
        sparse(&mut post, &rows)?,
        0,
        "static gap between moving rows"
    );
    write(&visibility, &[6_u32.to_ne_bytes(); 81]);
    assert_eq!(sparse(&mut post, &[])?, 0, "stopped");

    #[cfg(feature = "motion-vectors")]
    {
        use anyhow::Context;
        post.settings = PostSettings::linear();
        sparse(&mut post, &[])?;
        assert!(post.previous.is_some(), "spatial frame kept camera history");
        post.settings.temporal.motion_vectors = true;
        let sample = |post: &PostProcessor| -> Result<[u16; 4]> {
            let texture = post.motion_vectors().context("motion target")?.texture();
            let bytes = read_texel::<8>(&device, &queue, texture, [0, 0])?;
            Ok(std::array::from_fn(|i| {
                u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]])
            }))
        };
        let object = [MotionTransform {
            row: 5,
            previous_from_current: Mat4::from_translation(Vec3::new(-0.5, 0.25, 0.)),
        }];
        sparse(&mut post, &object)?;
        assert_eq!(sample(&post)?, [0; 4], "no poses after spatial-only frame");
        sparse(&mut post, &object)?;
        let [x, y, z, w] = sample(&post)?;
        // Metal can truncate the interpolated UV difference to the next lower half.
        assert!(x.abs_diff(0x3400) <= 1 && y.abs_diff(0x3000) <= 1);
        assert_eq!(w, 0x3c00);
        assert!(z.abs_diff(0x3804) <= 1);
        sparse(&mut post, &[])?;
        let [x, y, _, w] = sample(&post)?;
        assert_eq!([x & 0x7fff, y & 0x7fff, w], [0, 0, 0x3c00]);
        // Orthographic camera motion alone; changing jitter adds no velocity.
        for (step, expected) in [0, 0x3400, 0].into_iter().enumerate() {
            let mut encoder = device.create_command_encoder(&Default::default());
            let camera = PostFrame {
                view: Mat4::from_translation(Vec3::X * if step == 0 { 0. } else { 0.5 }),
                jitter_uv: JITTER[step] / 9.,
                ..Default::default()
            };
            post.encode(
                &queue,
                &mut encoder,
                PostInputs {
                    velocity: None,
                    ..inputs
                },
                camera,
            );
            queue.submit([encoder.finish()]);
            let [x, y, _, w] = sample(&post)?;
            assert!((x & 0x7fff).abs_diff(expected) <= 1);
            assert_eq!([y & 0x7fff, w], [0, if step == 0 { 0 } else { 0x3c00 }]);
        }
        #[cfg(feature = "taa")]
        {
            post.settings.temporal.feedback = 0.9;
            sparse(&mut post, &object)?;
            assert_eq!(sample(&post)?, [0; 4], "new TAA history");
            sparse(&mut post, &object)?;
            let [x, y, _, w] = sample(&post)?;
            assert!(x.abs_diff(0x3400) <= 1 && y.abs_diff(0x3000) <= 1);
            assert_eq!(w, 0x3c00);
            let targets = post.targets.as_ref().context("missing TAA targets")?;
            for plan in targets.plans.iter().flatten().flatten() {
                assert_eq!(plan.steps.len(), 2, "fused resolve and composite");
            }
            sparse(
                &mut post,
                &[MotionTransform {
                    row: 5,
                    previous_from_current: Mat4::ZERO,
                }],
            )?;
            assert_eq!(sample(&post)?, [0; 4], "unmatched object in fused pass");
        }
        render(&mut post)?;
        assert!(post.motion_vectors().is_none(), "external input wins");
    }

    #[cfg(feature = "taa")]
    {
        post.settings = PostSettings::linear();
        post.settings.temporal.feedback = 0.9;
        post.reset_history();
        assert_ne!(post.jitter_uv([9, 9]), Vec2::ZERO);
        pixels.fill([255; 4]);
        write(&color, &pixels);
        assert_eq!(sparse(&mut post, &[])?, 255);
        pixels[0] = [0; 4];
        write(&color, &pixels);
        assert!(
            sparse(&mut post, &[])? > 140,
            "same-depth history contributes"
        );
        #[cfg(feature = "motion-vectors")]
        {
            post.settings.temporal.motion_vectors = true;
        }
        // Alternate subpixel coverage at an edge. Switching to the dense
        // field must keep history and suppress the full black/white swing.
        pixels[1] = [0; 4];
        let mut last = None;
        for coverage in [255, 0, 255, 0, 255, 0] {
            pixels[0] = [coverage; 4];
            write(&color, &pixels);
            let resolved = sparse(&mut post, &[])?;
            if let Some(previous) = last {
                assert!(resolved.abs_diff(previous) < 128, "unstable coverage");
            }
            last = Some(resolved);
        }
        write(&depth, &[[64; 4]; 81]);
        assert_eq!(sparse(&mut post, &[])?, 0, "zero-motion disocclusion");
        write(&color, &[[255; 4]; 81]);
        sparse(&mut post, &[])?;
        write(&color, &pixels);
        let new_surface = [MotionTransform {
            row: 5,
            previous_from_current: Mat4::ZERO,
        }];
        assert_eq!(
            sparse(&mut post, &new_surface)?,
            0,
            "new object at same depth"
        );
        post.settings.temporal.feedback = 0.;
        assert_eq!(post.jitter_uv([9, 9]), Vec2::ZERO);
        sparse(&mut post, &[])?;
        assert!(post.targets.as_ref().is_some_and(|t| t.history.is_none()));
    }
    #[cfg(feature = "temporal-upscaling")]
    {
        // The bottom right display pixel lies outside the 9x9 input grid.
        // Exercise external motion, reconstruction, and depth rejection there.
        let display = texture(format, 17);
        let scaled = PostInputs {
            target: &display.create_view(&Default::default()),
            ..inputs
        };
        let sample = |post: &mut PostProcessor| -> Result<u8> {
            let mut encoder = device.create_command_encoder(&Default::default());
            post.encode(&queue, &mut encoder, scaled, frame);
            queue.submit([encoder.finish()]);
            Ok(read_texel::<4>(&device, &queue, &display, [16, 16])?[0])
        };
        post.settings = PostSettings::linear();
        post.settings.temporal.feedback = 0.9;
        write(&motion, &[[0; 4]; 81]);
        write(&color, &[[255; 4]; 81]);
        assert_eq!(sample(&mut post)?, 255);
        pixels.fill([255; 4]);
        pixels[80] = [0; 4];
        write(&color, &pixels);
        assert!(sample(&mut post)? > 120, "scaled history contributes");
        write(&depth, &[[128; 4]; 81]);
        assert_eq!(sample(&mut post)?, 0, "scaled disocclusion");
    }
    // Meter a bright neutral field with a black bar. Excluding the bottom
    // quarter of the histogram should recover the neutral target precisely.
    pixels.fill([128; 4]);
    pixels[63..].fill([0; 4]);
    write(&color, &pixels);
    post.settings = PostSettings::linear();
    post.settings.exposure.middle_grey = 0.18;
    post.settings.exposure.percentiles = [0.25, 0.9];
    let trimmed = render(&mut post)?;
    assert!(trimmed.abs_diff(46) <= 2, "trimmed: {trimmed}");
    post.settings.exposure.percentiles = [0., 1.];
    post.reset_history();
    assert!(render(&mut post)? > trimmed + 10);
    post.settings = PostSettings::linear();
    post.settings.color.white_balance = Vec3::new(0.5, 1., 1.);
    post.settings.color.gamma = 2.;
    assert!(render(&mut post)?.abs_diff(128) <= 1);
    post.settings = PostSettings::linear();
    post.settings.underwater.amount = 1.;
    post.settings.underwater.refraction_px = 0.;
    write(&depth, &[[0; 4]; 81]);
    assert!(render(&mut post)? < 6, "distant water absorbs red");

    // Normalized bloom scatters the same energy across a uniform field even
    // on an odd-sized pyramid with the widest horizontal kernel.
    pixels.fill([64; 4]);
    write(&color, &pixels);
    post.settings = PostSettings::linear();
    post.settings.bloom.strength = 1.;
    post.settings.bloom.threshold = 0.;
    post.settings.bloom.knee = 0.;
    for wide in [0., 1.] {
        post.settings.bloom.anamorphic = wide;
        assert!(render(&mut post)?.abs_diff(128) <= 2);
    }
    Ok(())
}

#[test]
fn streamed_rows_preserve_rigid_motion() -> Result<()> {
    use vela::lighting::motion::{Change, MotionHistory, classify};
    let base = [[0.; 4]; 3];
    for i in 0..3 {
        for j in 0..4 {
            let mut next = base;
            next[i][j] = -0.;
            assert_eq!(classify(&base, &next), Change::Stationary);
            next[i][j] = f32::NAN;
            assert_eq!(
                classify(&base, &next),
                if j == 3 {
                    Change::Translation
                } else {
                    Change::Affine
                }
            );
        }
    }
    let mut scene = Scene::new();
    let camera = scene
        .add("camera")
        .with(Camera::perspective(60., 0.1, 100.))
        .id();
    let mesh = Mesh::new(Geometry::box_geometry(1., 1., 1.)?, Vec3::ONE);
    let a = scene.add("leaves").at(0., 0., -4.).with(mesh.clone()).id();
    let b = scene.add("stays").at(1., 0., -4.).with(mesh.clone()).id();
    let mut list = RenderList::new();
    let mut history = MotionHistory::default();
    let frame = PostFrame::default();
    list.capture(&mut scene, camera, 32, 32)?;
    history.capture(&scene, &list.table, frame, None);
    scene.remove(a)?;
    scene.transform_mut(b)?.position.x = 1.5;
    list.capture(&mut scene, camera, 32, 32)?;
    history.capture(&scene, &list.table, frame, Some(frame));
    assert_eq!(history.transforms.len(), 1);
    assert_eq!(
        history.transforms[0].previous_from_current,
        Mat4::from_translation(-0.5 * Vec3::X)
    );
    scene.add("new generation").at(0., 0., -4.).with(mesh);
    scene.transform_mut(b)?.position.x = 2.;
    list.capture(&mut scene, camera, 32, 32)?;
    history.capture(&scene, &list.table, frame, Some(frame));
    assert_eq!(history.transforms.len(), 2);
    // Slot-ordered compaction puts the new generation before the survivor.
    assert_eq!(history.poses[1].object, b);
    assert_eq!(history.transforms[0].previous_from_current, Mat4::ZERO);
    assert_eq!(
        history.transforms[1].previous_from_current,
        Mat4::from_translation(-0.5 * Vec3::X)
    );
    Ok(())
}

#[test]
fn daylight_and_channel_mixing() {
    let grade = PostSettings::linear().color;
    let d65 = grade.with_daylight(6504., 0.);
    assert!((d65.mixer * Vec3::ONE).abs_diff_eq(Vec3::ONE, 0.002));
    let warm = grade.with_daylight(4000., 0.).mixer * Vec3::ONE;
    assert!(warm.z > warm.y && warm.y > warm.x);
    let mut mono = grade;
    mono.saturation = 0.;
    let [r, g, b] = mono.rows();
    assert_eq!(r, g);
    assert_eq!(r, b);
    assert_eq!(r, [0.2126, 0.7152, 0.0722, 0.]);
}

#[cfg(feature = "dynamic-resolution")]
#[test]
pub fn resolution_backlog_preserves_window_and_counts_one_display_tick() {
    let mut controller = ResolutionController::default();
    let display = [512, 288];
    let config = DynamicResolution {
        target_ms: 10.,
        min_scale: 0.5,
        max_scale: 1.,
    };
    controller.update(display, config, None);
    controller.update_samples(display, config, [20., 21., 22., 23.]);
    assert_eq!(controller.scale, 0.875);
    assert_eq!(controller.last_ms, Some(23.));
    assert_eq!(controller.total_frames, 2);
    assert_eq!(controller.scale_history_len, 2);
    controller.update_samples([128, 72], config, [30.; 4]);
    assert_eq!(controller.scale, 1.);
    assert_eq!(controller.count, 0);
    assert_eq!(controller.total_frames, 1);
}

#[cfg(feature = "dynamic-resolution")]
#[test]
fn resolution_budget_feedback() {
    let mut timings = [10.; 16];
    timings[3] = 100.;
    timings[10] = 1.;
    assert_eq!(trimmed_ms(&timings), trimmed_scalar(&timings));
    assert_eq!(trimmed_ms(&timings), 10.);
    let budget = DynamicResolution {
        target_ms: 10.,
        min_scale: 0.6,
        max_scale: 0.9,
    };
    let mut controller = ResolutionController::default();
    let display = [1919, 1079];
    assert_eq!(controller.update(display, budget, None), 0.9);
    for sample in [f32::NAN, -2., f32::INFINITY, 0.] {
        controller.update(display, budget, Some(sample));
    }
    assert_eq!(controller.count, 0);
    for ms in timings {
        controller.update(display, budget, Some(ms));
    }
    assert_eq!(controller.scale, 0.9);
    for _ in 0..16 {
        controller.update(display, budget, Some(25.));
    }
    assert_eq!(controller.scale, 0.6);
    for _ in 0..16 {
        controller.update(display, budget, Some(10.1));
    }
    assert_eq!(controller.scale, 0.6);
    for _ in 0..16 {
        controller.update(display, budget, Some(6.));
    }
    assert!(controller.scale > 0.6 && controller.scale < 0.7);
    assert_eq!(controller.update([1, 1], budget, None), 0.9);
    // A 4.1% overrun at 5/8 scale used to round straight back to 5/8.
    controller.scale = 0.625;
    for _ in 0..16 {
        controller.update([1, 1], budget, Some(10.41));
    }
    assert_eq!(controller.scale, budget.min_scale);
    let narrow = DynamicResolution {
        min_scale: 0.5,
        max_scale: 0.64,
        ..budget
    };
    controller.update(display, narrow, None);
    for _ in 0..32 {
        controller.update(display, narrow, Some(10.41));
    }
    assert_eq!(controller.scale, 0.59375);
    assert_eq!(scaled_extent([1, 1], 0.5), [1, 1]);
    assert_eq!(scaled_extent(display, f32::NAN), display);

    // Verify rolling scale range, time-at-min-scale, and reset_stats without disturbing scale
    let mut rc = ResolutionController::default();
    rc.update(display, budget, None);
    for _ in 0..20 {
        rc.update(display, budget, Some(25.));
    }
    assert_eq!(rc.scale, budget.min_scale);
    assert!(rc.resize_count >= 1);
    assert!(rc.frames_at_min_scale >= 1);
    assert!(rc.ms_at_min_scale > 0.);
    let (r_lo, r_hi) = rc.rolling_scale_range();
    assert!(r_lo <= r_hi && (r_lo - budget.min_scale).abs() < 1e-4);
    let saved_scale = rc.scale;
    rc.reset_stats();
    assert_eq!(rc.scale, saved_scale);
    assert_eq!(rc.frames_at_min_scale, 0);
    assert_eq!(rc.ms_at_min_scale, 0.);
    assert_eq!(rc.resize_count, 0);
}

#[test]
fn indoor_wet_glass_and_underwater_absorption_stay_dark_with_zero_light() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let mut pipe = LightingPipeline::new(&device, &queue, format, 64, 64, 16);
    let mut settings = PostSettings::linear();
    settings.glass.condensation = 0.8;
    settings.glass.droplets = 0.8;
    settings.glass.fog_tint = Vec3::ZERO;
    settings.glass.ambient_glint = 0.0;
    settings.underwater.amount = 0.8;
    settings.underwater.tint = Vec3::ZERO;
    settings.underwater.absorption = Vec3::new(0.9, 0.7, 0.5);
    pipe.post = Some(PostProcessor::new(&device, format, settings));

    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    let camera = scene
        .add("cam")
        .at(0., 0., 3.)
        .with(Camera::perspective(60., 0.1, 30.))
        .id();
    let target = support::target(&device, format, [64, 64]);
    let view = target.create_view(&Default::default());
    pipe.render(&queue, &mut scene, camera, &view)?;
    let px = read_texel::<4>(&device, &queue, &target, [32, 32])?;
    assert!(
        px[0] == 0 && px[1] == 0 && px[2] == 0,
        "pitch-black indoor glass/underwater glowed: {px:?}"
    );
    Ok(())
}

#[cfg(all(feature = "transmission", feature = "motion-vectors", feature = "taa"))]
#[test]
fn temporal_lens_pixels_follow_the_front_surface() -> Result<()> {
    use anyhow::Context;
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let (mut pipe, target) = motion_target(&device, &queue);
    let mut scene = Scene::new();
    let camera = scene
        .add("camera")
        .with(Camera::orthographic(4., 0.1, 100.))
        .id();

    let plane = scene
        .add("moving background")
        .at(0., 0., -5.)
        .with(Mesh::new(
            Geometry::plane_geometry(6., 6.)?,
            Material::glow(Vec3::ONE),
        ))
        .id();
    let other = scene
        .add("culled before second frame")
        .at(-1.75, 0., -2.)
        .with(Dielectric::default())
        .id();
    let lens = scene
        .add("lens")
        .at(0., 0., -2.)
        .with(Dielectric::default())
        .id();
    pipe.render(&queue, &mut scene, camera, &target)?;
    scene.transform_mut(other)?.position.x = -20.;
    // Read the actual RGBA16F motion image inside and outside the silhouette.
    // A 0.25 world-space move in a four-unit view is 0x2c00 in binary16.
    for (background, glass, eye, inside, outside) in [
        (0.25, 0., 0., 0, 0x2c00),
        (0.25, 0.25, 0., 0x2c00, 0),
        (0.25, 0.25, 0.25, 0xac00, 0xac00),
    ] {
        scene.transform_mut(plane)?.position.x = background;
        scene.transform_mut(lens)?.position.x = glass;
        scene.transform_mut(camera)?.position.x = eye;
        pipe.render(&queue, &mut scene, camera, &target)?;
        let texture = pipe
            .post
            .as_ref()
            .and_then(PostProcessor::motion_vectors)
            .context("lens motion")?
            .texture();
        for (x, expected) in [(32, inside), (55, outside)] {
            let bytes = read_texel::<8>(&device, &queue, texture, [x, 32])?;
            let half = u16::from_le_bytes([bytes[0], bytes[1]]);
            assert!(
                half.abs_diff(expected) <= 1 || (expected == 0 && half & 0x7fff <= 1),
                "x {x}: {half:#x} vs {expected:#x}"
            );
        }
    }
    Ok(())
}

#[cfg(feature = "glsl")]
#[test]
fn display_transform_runs_after_linear_bloom_and_agx_looks_match_reference() -> Result<()> {
    use anyhow::Context;
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let out = support::target(&device, format, [64, 64]);
    let view = out.create_view(&Default::default());
    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    let camera = scene
        .add("camera")
        .with(Camera::orthographic(4., 0.1, 100.))
        .id();
    let strip = scene
        .add("emissive_strip")
        .at(0., 0., -2.)
        .with(Mesh::new(
            Geometry::plane_geometry(0.5, 4.)?,
            Material::glow(Vec3::splat(10.)),
        ))
        .id();

    let mut pipe = LightingPipeline::new(&device, &queue, format, 64, 64, 64);
    pipe.settings.stages = STAGE_HDR;
    pipe.settings.exposure = 1.;
    let mut settings = PostSettings::linear();
    settings.bloom.threshold = 1.;
    settings.bloom.knee = 0.5;
    settings.bloom.strength = 0.35;
    settings.bloom.levels = 4;
    pipe.enable_post(settings);

    // Custom display transform runs inside composite after linear HDR bloom:
    // bright emissive strip (radiance 10.0) must create a bloom halo on dark
    // adjacent pixels, and only this display transform executes (no double map).
    let post = pipe.post.as_mut().context("post")?;
    post.set_display_transform(Some("return color / (vec3(1.0) + max(color, vec3(0.0)));"))?;
    // Compile failure must leave the installed display transform untouched.
    assert!(post.set_display_transform(Some("return ???;")).is_err());

    pipe.render(&queue, &mut scene, camera, &view)?;
    let center = read_texel::<4>(&device, &queue, &out, [32, 32])?;
    let halo = read_texel::<4>(&device, &queue, &out, [42, 32])?;
    // Center linear 10 / 11 = 0.909 -> sRGB ~244; halo > 20 from HDR bloom.
    assert!(center[0] >= 235, "center={center:?}");
    assert!(halo[0] >= 12, "expected HDR bloom halo, got {halo:?}");

    // Compare against pre-tonemap Reinhard: clamping before bloom suppresses the halo.
    let post = pipe.post.as_mut().context("post")?;
    post.set_display_transform(None)?;
    post.set_pre_tonemap(Some(
        "return radiance / (vec3(1.0) + max(radiance, vec3(0.0)));",
    ))?;
    pipe.render(&queue, &mut scene, camera, &view)?;
    let pre_halo = read_texel::<4>(&device, &queue, &out, [42, 32])?;
    assert!(
        halo[0] > pre_halo[0] + 10,
        "display transform halo {} must exceed pre-tonemap halo {}",
        halo[0],
        pre_halo[0]
    );

    // Built-in AgX looks on uniform field: verify 0.18 mid-gray matches ~0.461
    // sRGB (118/255) on Base/MediumHigh and Punchy darkens mid-gray (~88/255).
    scene.remove(strip)?;
    let post = pipe.post.as_mut().context("post")?;
    post.set_pre_tonemap(None)?;
    post.settings.bloom.strength = 0.;
    post.settings.color.agx = Some(vela::post::AgxLook::Base);
    scene.background = Vec3::splat(0.18);
    pipe.render(&queue, &mut scene, camera, &view)?;
    let agx_mid = read_texel::<4>(&device, &queue, &out, [32, 32])?[0];
    assert!(agx_mid.abs_diff(118) <= 2, "AgX Base 0.18 sRGB={agx_mid}");

    pipe.post.as_mut().context("post")?.settings.color.agx =
        Some(vela::post::AgxLook::MediumHighContrast);
    pipe.render(&queue, &mut scene, camera, &view)?;
    let agx_mh_mid = read_texel::<4>(&device, &queue, &out, [32, 32])?[0];
    assert!(
        agx_mh_mid.abs_diff(118) <= 2,
        "AgX MedHigh 0.18 pivot sRGB={agx_mh_mid}"
    );

    scene.background = Vec3::splat(1.0);
    pipe.render(&queue, &mut scene, camera, &view)?;
    let agx_mh_hi = read_texel::<4>(&device, &queue, &out, [32, 32])?[0];
    assert!(
        agx_mh_hi > agx_mid + 60,
        "AgX MedHigh 1.0 sRGB={agx_mh_hi} should be bright"
    );

    scene.background = Vec3::splat(0.18);
    pipe.post.as_mut().context("post")?.settings.color.agx = Some(vela::post::AgxLook::Punchy);
    pipe.render(&queue, &mut scene, camera, &view)?;
    let agx_punchy_mid = read_texel::<4>(&device, &queue, &out, [32, 32])?[0];
    assert!(
        agx_punchy_mid.abs_diff(89) <= 3,
        "AgX Punchy 0.18 sRGB={agx_punchy_mid}"
    );
    Ok(())
}

#[cfg(all(feature = "post", feature = "hdr"))]
#[test]
fn pbr_neutral_tonemapper_and_bodycam_black_floor() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let out = support::target(&device, format, [64, 64]);
    let view = out.create_view(&Default::default());
    let mut pipe = LightingPipeline::new(&device, &queue, format, 64, 64, 64);
    pipe.settings.stages = STAGE_HDR;
    pipe.settings.exposure = 1.;
    let mut scene = Scene::new();
    let camera = scene
        .add("cam")
        .at(0., 0., 2.)
        .with(Camera::perspective(55., 0.1, 20.))
        .id();
    scene.update_world();

    // Khronos PBR Neutral: 0.5 linear subtracts 0.04 Fresnel toe -> 0.46 linear = 181 sRGB; high red desaturates.
    let mut settings = PostSettings::linear();
    settings.color = vela::post::ColorGrade::default().with_pbr_neutral();
    settings.bloom.strength = 0.0;
    pipe.enable_post(settings);

    scene.background = Vec3::splat(0.5);
    pipe.render(&queue, &mut scene, camera, &view)?;
    let mid = read_texel::<4>(&device, &queue, &out, [32, 32])?;
    assert!(
        mid[0].abs_diff(181) <= 2 && mid[0].abs_diff(mid[1]) <= 1,
        "PBR Neutral 0.5 midtone (0.46 linear) should be 181 sRGB, got {mid:?}"
    );

    scene.background = Vec3::new(10.0, 0.2, 0.2);
    pipe.render(&queue, &mut scene, camera, &view)?;
    let hi = read_texel::<4>(&device, &queue, &out, [32, 32])?;
    assert!(
        hi[0] > 240 && hi[1] > 180,
        "PBR Neutral bright red highlight should desaturate cleanly, got {hi:?}"
    );

    // Bodycam preset must preserve a positive black floor on zero radiance.
    let mut bc = PostSettings::bodycam();
    bc.temporal.feedback = 0.0;
    bc.bloom.strength = 0.0;
    pipe.enable_post(bc);
    scene.background = Vec3::ZERO;
    pipe.render(&queue, &mut scene, camera, &view)?;
    let floor = read_texel::<4>(&device, &queue, &out, [32, 32])?;
    assert!(
        floor[0] > 0 && floor[2] >= floor[0],
        "bodycam black floor should be > 0 (cool shadow lift), got {floor:?}"
    );
    Ok(())
}

#[cfg(all(feature = "lighting", feature = "mip-blur", feature = "post"))]
#[test]
fn metal_post_timings_exclude_scene_overlap() -> Result<()> {
    use vela::lighting::{
        HdrBlurMips, LightingPipeline, STAGE_CLUSTERED_LIGHTS, STAGE_GTAO, STAGE_HDR,
    };
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    if !device.features().contains(w::Features::TIMESTAMP_QUERY) {
        return Ok(());
    }
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let out = support::target(&device, format, [640, 360]);
    let view = out.create_view(&Default::default());
    let mut scene = Scene::new();
    let mesh_geo = Geometry::sphere_geometry(0.6, 18, 12)?;
    for x in -3..=3 {
        for z in -3..=3 {
            scene
                .add("s")
                .at(x as f32 * 1.3, 0.0, z as f32 * 1.3)
                .with(Mesh::new(
                    mesh_geo.clone(),
                    Material::metal(Vec3::new(0.5, 0.4, 0.3), 0.4),
                ));
        }
    }
    for i in 0..8 {
        scene
            .add("l")
            .at(
                (i % 4) as f32 * 2.5 - 3.75,
                2.0,
                (i / 4) as f32 * 2.5 - 1.25,
            )
            .with(PointLight::new(Vec3::new(1.0, 0.8, 0.6), 4.0, 8.0));
    }
    let camera = scene
        .add("cam")
        .at(0., 3.5, 8.5)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(55., 0.1, 80.))
        .id();
    scene.update_world();

    for (name, post_cfg, blur_mips) in [
        (
            "bodycam_after_effects",
            PostSettings::bodycam(),
            HdrBlurMips::AfterEffects,
        ),
        (
            "bodycam_after_opaque",
            PostSettings::bodycam(),
            HdrBlurMips::AfterOpaque,
        ),
    ] {
        let mut pipe = LightingPipeline::new(&device, &queue, format, 640, 360, 256);
        pipe.settings.stages = STAGE_HDR | STAGE_GTAO | STAGE_CLUSTERED_LIGHTS;
        pipe.settings.hdr.enabled = true;
        pipe.settings.hdr.linear_output = true;
        pipe.settings.hdr.blur_mips = Some(blur_mips);
        pipe.enable_post(post_cfg);
        let mut last_tm = vela::lighting::PassTimings::default();
        for f in 0..10 {
            pipe.capture_extent(&mut scene, camera, [640, 360])?;
            pipe.render_captured_with_effects(
                &queue,
                &mut scene,
                camera,
                &view,
                (|_, _| Ok(()), |_p, _l, _e| {}),
                |_| {},
            )?;
            let _ = device.poll(w::PollType::Poll);
            let tm = pipe.renderer.poll_timings();
            if tm.frame_ms.is_some() {
                last_tm = tm;
            }
            if f == 9 {
                device.poll(w::PollType::wait_indefinitely())?;
                let tm = pipe.renderer.poll_timings();
                if tm.frame_ms.is_some() {
                    last_tm = tm;
                }
            }
        }
        let elapsed = last_tm
            .elapsed_ms
            .ok_or_else(|| anyhow::anyhow!("missing elapsed_ms"))?;
        let frame = last_tm
            .frame_ms
            .ok_or_else(|| anyhow::anyhow!("missing frame_ms"))?;
        let post = last_tm
            .post_ms
            .ok_or_else(|| anyhow::anyhow!("missing post_ms"))?;
        assert!(
            post >= 0.0 && elapsed + post <= frame + 0.05,
            "{name}: post_ms ({post:.4}) overlapped scene elapsed_ms ({elapsed:.4}) vs frame_ms ({frame:.4})"
        );
    }
    Ok(())
}

#[cfg(all(feature = "lighting", feature = "post"))]
#[test]
fn precompiled_wgsl_post_hooks_bodycam_dark_interior_and_capture_extent_at() -> Result<()> {
    use vela::lighting::{LightingPipeline, STAGE_HDR};
    use vela::post::contracts::{display_transform_contract, pre_tonemap_contract};
    use vela::post::graph::{
        display_transform_glsl_source, post_shader_include_dir, pre_tonemap_glsl_source,
    };

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let out = support::target(&device, format, [64, 64]);
    let view = out.create_view(&Default::default());

    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    scene.add("red_wall").at(0.0, 0.0, -3.0).with(Mesh::new(
        Geometry::box_geometry(6.0, 6.0, 0.2)?,
        Material::glow(Vec3::new(1.0, 0.0, 0.0)),
    ));
    let camera = scene
        .add("cam")
        .at(0.0, 0.0, 2.0)
        .look_at(Vec3::new(0.0, 0.0, -3.0))
        .with(Camera::perspective(55.0, 0.1, 40.0))
        .id();
    scene.update_world();

    let mut pipe = LightingPipeline::new(&device, &queue, format, 64, 64, 32);
    pipe.settings.stages = STAGE_HDR;
    pipe.settings.hdr.enabled = true;
    pipe.settings.hdr.linear_output = true;

    // 1. PostSettings::bodycam_dark_interior() must produce exact [0, 0, 0] on zero radiance!
    let mut dark_bc = PostSettings::bodycam_dark_interior();
    dark_bc.temporal.feedback = 0.0;
    dark_bc.bloom.strength = 0.0;
    dark_bc.lens.grain = 0.0;
    pipe.enable_post(dark_bc);

    // Look away from the red wall via capture_extent_at without bumping scene.graph.epoch!
    let epoch_before = scene.graph.epoch;
    let look_away = Mat4::from_rotation_translation(
        Quat::from_rotation_y(std::f32::consts::PI),
        Vec3::new(0.0, 0.0, 2.0),
    );
    pipe.capture_extent_at(&scene, camera, look_away, [64, 64])?;
    assert_eq!(
        scene.graph.epoch, epoch_before,
        "capture_extent_at must not mutate scene or bump graph epoch"
    );
    pipe.render_captured(&queue, &mut scene, camera, &view, |_| {})?;
    let dark_px = read_texel::<4>(&device, &queue, &out, [32, 32])?;
    assert_eq!(
        [dark_px[0], dark_px[1], dark_px[2]],
        [0, 0, 0],
        "bodycam_dark_interior must preserve exact [0, 0, 0] black floor on zero radiance, got {dark_px:?}"
    );

    // 2. Compile pre-tonemap & display-transform WGSL via vela-shader (build.rs workflow)
    //    and install via set_pre_tonemap_wgsl / set_display_transform_wgsl!
    let inc = std::path::Path::new(post_shader_include_dir());
    let pre_src = pre_tonemap_glsl_source("return vec3(radiance.b, radiance.r, radiance.g);");
    let pre_pp = vela_shader::preprocess_str_with_includes(&pre_src, &[inc])?;
    let pre_wgsl = vela_shader::compile_preprocessed(pre_pp, pre_tonemap_contract())?.wgsl;

    let disp_src = display_transform_glsl_source("return clamp(color.bgr, vec3(0.0), vec3(1.0));");
    let disp_pp = vela_shader::preprocess_str_with_includes(&disp_src, &[inc])?;
    let disp_wgsl = vela_shader::compile_preprocessed(disp_pp, display_transform_contract())?.wgsl;

    let mut lin = PostSettings::linear();
    lin.lens.grain = 0.0;
    pipe.enable_post(lin);
    let post = pipe
        .post
        .as_mut()
        .ok_or_else(|| anyhow::anyhow!("missing post processor"))?;
    post.set_pre_tonemap_wgsl(Some(&pre_wgsl))?;

    // Look at red wall -> pre-tonemap rotates (R, G, B) -> (B, R, G) = bright green!
    let look_at_wall = Mat4::from_translation(Vec3::new(0.0, 0.0, 2.0));
    pipe.capture_extent_at(&scene, camera, look_at_wall, [64, 64])?;
    pipe.render_captured(&queue, &mut scene, camera, &view, |_| {})?;
    let green_px = read_texel::<4>(&device, &queue, &out, [32, 32])?;
    assert!(
        green_px[1] > 180 && green_px[0] < 30 && green_px[2] < 30,
        "set_pre_tonemap_wgsl should swizzle red -> green, got {green_px:?}"
    );

    // Clear pre-tonemap and install display-transform WGSL (swizzles RGB -> BGR = bright blue!).
    let post = pipe
        .post
        .as_mut()
        .ok_or_else(|| anyhow::anyhow!("missing post processor"))?;
    post.set_pre_tonemap_wgsl(None)?;
    post.set_display_transform_wgsl(Some(&disp_wgsl))?;
    pipe.capture_extent_at(&scene, camera, look_at_wall, [64, 64])?;
    pipe.render_captured(&queue, &mut scene, camera, &view, |_| {})?;
    let blue_px = read_texel::<4>(&device, &queue, &out, [32, 32])?;
    assert!(
        blue_px[2] > 180 && blue_px[0] < 30 && blue_px[1] < 30,
        "set_display_transform_wgsl should swizzle red -> blue, got {blue_px:?}"
    );
    Ok(())
}

#[cfg(feature = "glsl")]
#[test]
fn display_transform_invalidates_plans_cmos_grain_user_params_and_time_wrap() -> Result<()> {
    use vela::post::{
        GrainModel, PostFrame, PostInputs, PostProcessor, PostSettings, TIME_WRAP_PERIOD,
        contracts::{
            display_transform_contract, display_transform_glsl_source, post_shader_include_dir,
        },
    };
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8Unorm;
    let color_tex = device.create_texture(&w::TextureDescriptor {
        label: Some("post test color"),
        size: w::Extent3d {
            width: 16,
            height: 16,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format: w::TextureFormat::Rgba16Float,
        usage: w::TextureUsages::TEXTURE_BINDING | w::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let depth_tex = device.create_texture(&w::TextureDescriptor {
        label: Some("post test depth"),
        size: w::Extent3d {
            width: 16,
            height: 16,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format: w::TextureFormat::Depth32Float,
        usage: w::TextureUsages::TEXTURE_BINDING | w::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let color_view = color_tex.create_view(&Default::default());
    let depth_view = depth_tex.create_view(&Default::default());
    {
        let mut enc = device.create_command_encoder(&Default::default());
        let _pass = enc.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("clear post test inputs"),
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &color_view,
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(w::Color::TRANSPARENT),
                    store: w::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(w::Operations {
                    load: w::LoadOp::Clear(0.5),
                    store: w::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        drop(_pass);
        queue.submit([enc.finish()]);
    }
    let target = support::target(&device, format, [16, 16]);
    let target_view = target.create_view(&Default::default());

    let mut settings = PostSettings::bodycam_dark_interior();
    settings.temporal.feedback = 0.0;
    settings.bloom.strength = 0.0;
    settings.lens.shadow_grain = 0.0;
    settings.lens.chroma_grain = 0.0;
    let mut post = PostProcessor::new(&device, format, settings);
    let frame = PostFrame::default();

    let run_sample = |post: &mut PostProcessor, f: PostFrame| -> Result<[[u8; 4]; 8]> {
        let mut enc = device.create_command_encoder(&Default::default());
        post.encode(
            &queue,
            &mut enc,
            PostInputs {
                color: &color_view,
                depth: &depth_view,
                velocity: None,
                target: &target_view,
            },
            f,
        );
        queue.submit([enc.finish()]);
        let mut out = [[0u8; 4]; 8];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = read_texel::<4>(&device, &queue, &target, [i as u32 + 2, i as u32 + 2])?;
        }
        Ok(out)
    };

    // 1. FilmicMidtone with shadow_grain=0 keeps pure black [0, 0, 0].
    let black_px = run_sample(&mut post, frame)?;
    assert!(
        black_px.iter().all(|p| p[0] == 0 && p[1] == 0 && p[2] == 0),
        "FilmicMidtone with shadow_grain=0 must preserve exact black floor, got {black_px:?}"
    );

    // CMOS shadow-toe grain & chroma grain produce visible RGB noise in pitch-black shadows!
    post.settings.lens.grain_model = GrainModel::CmosShadowToe;
    post.settings.lens.shadow_grain = 0.35;
    post.settings.lens.chroma_grain = 0.18;
    let cmos_px = run_sample(&mut post, frame)?;
    assert!(
        cmos_px.iter().any(|p| p[0] > 0 || p[1] > 0 || p[2] > 0),
        "CMOS shadow-toe grain must produce noise in dark shadows, got {cmos_px:?}"
    );
    assert!(
        cmos_px.iter().any(|p| p[0] != p[1] || p[1] != p[2]),
        "chroma_grain must produce uncorrelated RGB noise, got {cmos_px:?}"
    );

    // 2. set_display_transform_wgsl AFTER rendering frames must invalidate cached targets.plans
    //    AND expose f.user_params[0]!
    post.settings.lens.shadow_grain = 0.0;
    post.settings.lens.chroma_grain = 0.0;
    post.settings.lens.grain = 0.0;
    post.settings.user_params[0] = [0.6, 0.2, 0.1, 1.0];
    let glsl = display_transform_glsl_source("return f.user_params[0].rgb;");
    let pre = vela::vela_shader::preprocess_str_with_includes(
        &glsl,
        &[std::path::Path::new(post_shader_include_dir())],
    )?;
    let compiled =
        vela::vela_shader::glsl::compile_preprocessed(pre, display_transform_contract())?;
    post.set_display_transform_wgsl(Some(&compiled.wgsl))?;
    let user_px = run_sample(&mut post, frame)?[0];
    assert!(
        user_px[0] > 100 && user_px[1] > 30 && user_px[2] > 10,
        "set_display_transform_wgsl must rebuild cached plans and read f.user_params[0], got {user_px:?}"
    );

    // 3. set = 1 user BindGroupLayout + BindGroup on custom display-transform module!
    let custom_set1 = r#"#version 450
#define VELA_DISPLAY_TRANSFORM
#include "fullscreen.glsl"
#ifdef STAGE_FRAGMENT
#include "frame.glsl"
layout(std140, set = 1, binding = 0) uniform UserFx { vec4 tint; } ufx;
vec3 display_transform(vec3 color, vec2 uv) { return ufx.tint.rgb; }
#include "composite.glsl"
#endif"#;
    let contract_set1 = display_transform_contract().uniform(
        1,
        0,
        "ufx",
        vela::vela_shader::StageMask::FRAGMENT,
        Some(16),
    );
    let pre1 = vela::vela_shader::preprocess_str_with_includes(
        custom_set1,
        &[std::path::Path::new(post_shader_include_dir())],
    )?;
    let comp1 = vela::vela_shader::glsl::compile_preprocessed(pre1, contract_set1.clone())?;
    let mod1 = comp1.create_shader_module(&device, Some("user set1 display"));
    let u_layout = contract_set1.create_bind_group_layout(&device, 1, Some("user set1 layout"));
    let u_buf = device.create_buffer(&w::BufferDescriptor {
        label: Some("user set1 buf"),
        size: 16,
        usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(
        &u_buf,
        0,
        vela::bytemuck::bytes_of(&[0.0f32, 0.75, 0.25, 1.0]),
    );
    let u_bg = device.create_bind_group(&w::BindGroupDescriptor {
        label: Some("user set1 bg"),
        layout: &u_layout,
        entries: &[w::BindGroupEntry {
            binding: 0,
            resource: u_buf.as_entire_binding(),
        }],
    });
    post.set_display_transform_module_with_layout(Some(&mod1), Some(&u_layout))
        .set_display_transform_bind_group(Some(u_bg));
    let set1_px = run_sample(&mut post, frame)?[0];
    assert!(
        set1_px[0] < 5 && set1_px[1] > 140 && set1_px[2] > 40,
        "set=1 user bind group must drive custom display transform, got {set1_px:?}"
    );

    // 4. Time wrapping prevents f32 precision drift after TIME_WRAP_PERIOD seconds.
    post.time = TIME_WRAP_PERIOD - 0.1;
    let mut f2 = frame;
    f2.delta_seconds = 0.25;
    let _ = run_sample(&mut post, f2)?;
    assert!(
        post.time >= 0.0 && post.time < 1.0,
        "PostProcessor::time should wrap modulo TIME_WRAP_PERIOD, got {}",
        post.time
    );

    // 5. PostSettings serde roundtrip when post-serde + devtools are active.
    #[cfg(all(feature = "post-serde", feature = "devtools"))]
    {
        let json = vela::devtools::serde_json::to_string(&post.settings)?;
        let decoded: PostSettings = vela::devtools::serde_json::from_str(&json)?;
        assert_eq!(decoded.lens.grain_model, post.settings.lens.grain_model);
        assert_eq!(decoded.user_params, post.settings.user_params);
    }
    Ok(())
}

/// Disabling HDR (`hdr.enabled = false`) with an active `PostProcessor` and `AlphaMode::Blend`
/// material must not attach a 1x1 `hdr_view` to a full-size `depth_view` or overwrite output with
/// black.
#[cfg(all(feature = "hdr-transparency", feature = "texture-rgba8"))]
#[test]
pub fn ldr_disabled_hdr_with_post_and_blend_renders_without_crash_or_black() -> Result<()> {
    use vela::texture::{AlphaMode, MaterialTable, PbrMaterial, Texture, TextureLayout};

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let errors = support::record_uncaptured_errors(&device);
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let tex = Texture::upload(
        &device,
        &queue,
        TextureLayout {
            size: w::Extent3d {
                width: 2,
                height: 2,
                depth_or_array_layers: 1,
            },
            format: w::TextureFormat::Rgba8UnormSrgb,
            mip_count: 1,
        },
        &[&[220u8, 120, 60, 220].repeat(4)],
    )?;
    let table = MaterialTable::new(
        tex,
        [PbrMaterial {
            base_map: Some(0),
            alpha: AlphaMode::Blend,
            opacity: 0.85,
            ..Default::default()
        }],
    );

    let mut pipe = LightingPipeline::new(&device, &queue, format, 64, 64, 64);
    pipe.settings.stages = STAGE_HDR;
    pipe.settings.hdr.enabled = false;
    pipe.enable_post(PostSettings::linear());
    pipe.set_materials(table)?;

    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    scene
        .add("opaque")
        .at(0., 0., -0.5)
        .with(Mesh::new(Geometry::plane_geometry(5., 5.)?, 0xd07030));
    scene
        .add("plane")
        .with(Mesh::new(Geometry::plane_geometry(2.5, 2.5)?, 0xffffff).with_material_id(0));
    scene
        .add("sun")
        .at(0., 1., 4.)
        .with(DirectionalLight::new(Vec3::ONE, 2.5));
    scene
        .add("sky")
        .with(HemisphereLight::new(Vec3::ONE, Vec3::splat(0.4), 1.0));
    let cam = scene
        .add("cam")
        .at(0., 0., 4.)
        .with(Camera::perspective(45., 0.1, 20.))
        .id();

    let target = support::target(&device, format, [64, 64]);
    let view = target.create_view(&Default::default());
    pipe.render(&queue, &mut scene, cam, &view)?;
    let px = support::read_pixels(&device, &queue, &target)?;
    let center = (32 * 64 + 32) * 4;
    anyhow::ensure!(
        px[center] > 40,
        "LDR (hdr.enabled=false) + Post + Blend rendered black/wrong at center: {:?}",
        &px[center..center + 4]
    );
    support::check_errors(&errors)
}
