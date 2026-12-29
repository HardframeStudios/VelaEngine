//! GPU contracts.
#![cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
use crate::support::{self, read_pixels};
use anyhow::{Context, Result};
use vela::{
    gpu::{self, GeometryPool, InstanceBuffer, wgpu as w},
    prelude::*,
};

#[cfg(feature = "lighting")]
#[test]
fn gpu_intervals_exclude_overlap_and_idle_gaps() {
    use vela_lighting::gpu_timers::scene_intervals;
    assert_eq!(scene_intervals(&mut []), None);
    assert_eq!(
        scene_intervals(&mut [(20, 30), (4, 8), (1, 7), (2, 3), (21, 25)]),
        Some((17, 29))
    );
}

/// Whether binding `buffer` as a read-only storage buffer of a compute stage is valid.
pub fn binds_as_storage(device: &w::Device, buffer: &w::Buffer) -> bool {
    let scope = device.push_error_scope(w::ErrorFilter::Validation);
    let layout = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
        label: None,
        entries: &[w::BindGroupLayoutEntry {
            binding: 0,
            visibility: w::ShaderStages::COMPUTE,
            ty: w::BindingType::Buffer {
                ty: w::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let _group = device.create_bind_group(&w::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[w::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    });
    pollster::block_on(scope.pop()).is_none()
}
pub fn creates_buffer(device: &w::Device, size: u64) -> bool {
    let scope = device.push_error_scope(w::ErrorFilter::Validation);
    let _buffer = device.create_buffer(&w::BufferDescriptor {
        label: None,
        size,
        usage: w::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    pollster::block_on(scope.pop()).is_none()
}

#[test]
fn device_setup_lifts_the_default_buffer_limits() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let adapter = &lease.adapter;
    let offered = adapter.limits();
    let descriptor = gpu::device_descriptor(adapter);
    assert!(adapter.features().contains(descriptor.required_features));
    assert_eq!(
        descriptor.required_limits.max_buffer_size,
        offered.max_buffer_size
    );
    let (plain, ..) = lease.open_with(&Default::default())?;
    let (device, ..) = lease.open()?;
    assert_eq!(plain.limits().max_buffer_size, 256 << 20);
    assert_eq!(device.limits().max_buffer_size, offered.max_buffer_size);
    assert_eq!(
        device.limits().max_storage_buffer_binding_size,
        offered.max_storage_buffer_binding_size
    );
    // A pool just past the default limit: rejected by a default device, fine with Vela's.
    let size = (256 << 20) + 4096;
    assert!(!creates_buffer(&plain, size));
    if offered.max_buffer_size >= size {
        assert!(creates_buffer(&device, size));
    }
    Ok(())
}

#[test]
fn geometry_pool_shares_two_shader_readable_buffers() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let mut pool = GeometryPool::with_capacity(&device, 64, 64);
    let (cube, ball) = (
        Geometry::box_geometry(1., 1., 1.)?,
        Geometry::sphere_geometry(1., 8, 4)?,
    );
    pool.ensure(&device, &queue, &cube)?;
    let first = pool.generation;
    pool.ensure(&device, &queue, &cube)?;
    let slot = pool.slot(cube.key()).context("cube slot")?.clone();
    assert_eq!((slot.base_vertex, slot.first_index), (0, 0));
    assert_eq!((slot.vertex_count, slot.index_count), (24, 36));
    assert_eq!(
        (pool.generation, pool.vertex_len, pool.index_len),
        (first, 24, 36)
    );
    // The second geometry follows the first; both stay inside the capacity.
    pool.ensure(&device, &queue, &ball)?;
    let slot = pool.slot(ball.key()).context("sphere slot")?.clone();
    assert_eq!((slot.base_vertex, slot.first_index), (24, 36));
    assert!(pool.vertex_len <= pool.vertex_capacity && pool.index_len <= pool.index_capacity);
    // Outgrowing the pool repacks it: dead geometry is dropped, live geometry moves down.
    let key = cube.key();
    drop(cube);
    pool.release_dead();
    assert!(pool.slot(key).is_none());
    let big = Geometry::sphere_geometry(1., 64, 32)?;
    pool.ensure(&device, &queue, &big)?;
    assert!(pool.generation > first);
    assert_eq!(pool.slot(ball.key()).context("moved")?.base_vertex, 0);
    let slot = pool.slot(big.key()).context("big slot")?;
    assert_eq!(slot.base_vertex as usize, ball.vertices().len());
    assert_eq!(
        pool.index_len as usize,
        ball.indices().len() + big.indices().len()
    );
    // Both pool buffers bind as storage. A vertex-only buffer, as before the pool, does not.
    assert!(binds_as_storage(&device, &pool.vertices));
    assert!(binds_as_storage(&device, &pool.indices));
    let vertex_only = device.create_buffer(&w::BufferDescriptor {
        label: None,
        size: 1024,
        usage: w::BufferUsages::VERTEX,
        mapped_at_creation: false,
    });
    assert!(!binds_as_storage(&device, &vertex_only));
    Ok(())
}

#[test]
fn instance_buffer_uploads_only_changed_rows() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let mut scene = Scene::new();
    let camera = scene
        .add("camera")
        .at(0., 0., 50.)
        .with(Camera::perspective(1.0_f32.to_degrees(), 0.1, 500.))
        .id();
    let cube = Geometry::box_geometry(1., 1., 1.)?;
    let ids: Vec<Object> = (0..200)
        .map(|i| {
            scene
                .add("cube")
                .at(i as f32 * 0.1, 0., 0.)
                .with(Mesh::new(cube.clone(), Vec3::ONE))
                .id()
        })
        .collect();
    let mut list = RenderList::new();
    let mut buffer = InstanceBuffer::new(&device);
    let frame =
        |scene: &mut Scene, list: &mut RenderList, buffer: &mut InstanceBuffer| -> Result<u64> {
            list.capture(scene, camera, 64, 64)?;
            buffer.upload(&device, &queue, &list.table)?;
            Ok(buffer.uploaded_bytes / InstanceBuffer::BYTES)
        };
    assert_eq!(
        frame(&mut scene, &mut list, &mut buffer)?,
        200,
        "first upload is complete"
    );
    assert_eq!(
        frame(&mut scene, &mut list, &mut buffer)?,
        0,
        "an idle frame uploads nothing"
    );
    scene.transform_mut(ids[7])?.position.y = 1.;
    assert_eq!(frame(&mut scene, &mut list, &mut buffer)?, 1);
    for i in [0, 100, 199] {
        scene.transform_mut(ids[i])?.position.y = 2.;
    }
    assert_eq!(
        frame(&mut scene, &mut list, &mut buffer)?,
        3,
        "distant rows stay separate"
    );
    for i in [10, 12] {
        scene.transform_mut(ids[i])?.position.y = 2.;
    }
    assert_eq!(
        frame(&mut scene, &mut list, &mut buffer)?,
        3,
        "near rows merge into one run"
    );
    scene
        .get_mut::<Mesh>(ids[50])
        .context("mesh")?
        .material
        .roughness = 0.2;
    assert_eq!(
        frame(&mut scene, &mut list, &mut buffer)?,
        1,
        "a material edit is one row"
    );
    // A camera-only sync must preserve a pending instance delta and its version.
    scene.transform_mut(ids[3])?.position.x = 2.;
    list.capture(&mut scene, camera, 64, 64)?;
    let version = list.table.version;
    scene.transform_mut(camera)?.position.y += 0.1;
    assert_eq!(frame(&mut scene, &mut list, &mut buffer)?, 1);
    assert_eq!(list.table.version, version);
    scene
        .get_mut::<Mesh>(ids[4])
        .context("backdrop")?
        .cast_shadows = false;
    assert_eq!(frame(&mut scene, &mut list, &mut buffer)?, 1);
    let shadow_version = list.table.caster_version;
    scene.transform_mut(ids[4])?.position.x += 1.;
    assert_eq!(frame(&mut scene, &mut list, &mut buffer)?, 1);
    assert_eq!(list.table.caster_version, shadow_version);
    for &id in &ids[..120] {
        scene.transform_mut(id)?.position.z += 0.25;
    }
    assert_eq!(frame(&mut scene, &mut list, &mut buffer)?, 200);
    assert!(list.table.dirty.len() > 100);
    buffer.upload(&device, &queue, &list.table)?;
    assert_eq!(buffer.uploaded_bytes, 0);
    scene.transform_mut(camera)?.position.x += 0.1;
    assert_eq!(frame(&mut scene, &mut list, &mut buffer)?, 0);
    // A reader that missed a table version starts over. So does one that sees a rebuild.
    scene.transform_mut(ids[1])?.position.y = 3.;
    list.capture(&mut scene, camera, 64, 64)?;
    scene.transform_mut(ids[2])?.position.y = 3.;
    assert_eq!(frame(&mut scene, &mut list, &mut buffer)?, 200);
    assert_ne!(list.table.caster_version, shadow_version);
    scene.add("late").with(Mesh::new(cube.clone(), Vec3::ONE));
    assert_eq!(
        frame(&mut scene, &mut list, &mut buffer)?,
        1,
        "a spawn is one row"
    );
    // Growing past the capacity replaces the buffer: holders must rebind.
    let generation = buffer.generation;
    for _ in 0..1024 {
        scene.add("more").with(Mesh::new(cube.clone(), Vec3::ONE));
    }
    assert_eq!(frame(&mut scene, &mut list, &mut buffer)?, 1225);
    assert!(buffer.generation > generation && buffer.capacity >= 1225);
    assert_eq!(list.rows().len(), list.instances().len());
    Ok(())
}

/// Rows, shadow casters and uploads kept through births and deaths must draw the frame that
/// a renderer without any history draws.
#[cfg(feature = "lighting")]
#[test]
fn a_frame_after_spawns_and_despawns_matches_a_fresh_renderer() -> Result<()> {
    const OBJECTS: usize = 1500;
    const SIZE: [u32; 2] = [192, 128];
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let shapes = [
        Geometry::box_geometry(0.8, 0.8, 0.8)?,
        Geometry::sphere_geometry(0.5, 12, 8)?,
    ];
    let mut scene = Scene::new();
    scene
        .add("sun")
        .at(6., 9., 5.)
        .with(DirectionalLight::new(Vec3::ONE, 3.));
    scene
        .add("ground")
        .at(0., -9., 0.)
        .with(Mesh::new(Geometry::box_geometry(60., 1., 60.)?, 0x808080));
    let camera = scene
        .add("camera")
        .at(0., 0., 30.)
        .with(Camera::perspective(50., 0.1, 200.))
        .id();
    // Irrational steps: no two objects coincide.
    let mut born = 0usize;
    let mut spawn = |scene: &mut Scene| {
        let [x, y, z] = [0.618_034, 0.414_214, 0.732_051]
            .map(|step: f64| ((born as f64 * step).fract() * 18. - 9.) as f32);
        born += 1;
        scene
            .add("object")
            .at(x, y, z)
            .with(Mesh::new(
                shapes[born % 2].clone(),
                Vec3::new(x, y, z).abs() / 9.,
            ))
            .id()
    };
    let mut ids = std::collections::VecDeque::with_capacity(2 * OBJECTS);
    ids.extend((0..OBJECTS).map(|_| spawn(&mut scene)));
    let draw = |pipeline: &mut vela::lighting::LightingPipeline, scene: &mut Scene| {
        let texture = support::target(&device, format, SIZE);
        let view = texture.create_view(&Default::default());
        pipeline.render(&queue, scene, camera, &view)?;
        read_pixels(&device, &queue, &texture)
    };
    let fresh =
        || vela::lighting::LightingPipeline::new(&device, &queue, format, SIZE[0], SIZE[1], 1024);
    let mut kept = fresh();
    let mut last = draw(&mut kept, &mut scene)?;
    let mut changed = 0;
    for frame in 0..24 {
        for _ in 0..1 + frame % 9 {
            // Neither the oldest nor the newest, so the last row fills the gap.
            let id = ids.remove(ids.len() / 3).context("no objects")?;
            scene.remove(id)?;
        }
        ids.extend((0..1 + frame % 7).map(|_| spawn(&mut scene)));
        let shot = draw(&mut kept, &mut scene)?;
        changed += u32::from(shot != last);
        if frame % 12 == 11 {
            let expected = draw(&mut fresh(), &mut scene)?;
            let wrong = shot.iter().zip(&expected).filter(|(a, b)| a != b).count();
            anyhow::ensure!(wrong == 0, "frame {frame}: {wrong} bytes differ");
        }
        last = shot;
    }
    anyhow::ensure!(changed > 12, "only {changed} of 24 frames show a change");
    Ok(())
}

#[cfg(feature = "software")]
#[test]
fn one_call_render_agrees_on_every_backend() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let (width, height) = (128u32, 64u32);
    let build = || -> Result<(Scene, Object)> {
        let mut scene = Scene::new();
        scene.background = Color::hex(0x204060);
        scene
            .add("sun")
            .at(2., 4., 3.)
            .with(DirectionalLight::new(Vec3::ONE, 3.));
        scene.add("sky").with(HemisphereLight::new(
            Color::hex(0x8fb4ff),
            Color::hex(0x40301c),
            1.,
        ));
        scene
            .add("box")
            .with(Mesh::new(Geometry::box_geometry(2., 2., 2.)?, 0xd0d0d0));
        let camera = scene
            .add("camera")
            .at(0., 0., 6.)
            .with(Camera::perspective(50., 0.1, 100.))
            .id();
        Ok((scene, camera))
    };
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let target = || support::target(&device, format, [width, height]);
    let (mut scene, camera) = build()?;
    let mut canvas = Canvas::new(width, height)?;
    canvas.render(&mut scene, camera)?;
    let pixel = |bytes: &[u8], step: usize, x: u32, y: u32| -> [i32; 3] {
        let i = (y * width + x) as usize * step;
        [bytes[i], bytes[i + 1], bytes[i + 2]].map(i32::from)
    };
    let near = |a: [i32; 3], b: [i32; 3]| a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 3);
    let (sw_box, sw_sky) = (
        pixel(canvas.pixels(), 3, 64, 32),
        pixel(canvas.pixels(), 3, 2, 2),
    );
    assert_eq!(sw_sky, [0x20, 0x40, 0x60]);

    // renderer.render(scene, camera) on the forward renderer.
    let texture = target();
    let mut renderer = gpu::Renderer::new(&device, format, 1);
    renderer.render(
        &queue,
        &mut scene,
        camera,
        &texture.create_view(&Default::default()),
    )?;
    let bytes = read_pixels(&device, &queue, &texture)?;
    let (box_px, sky_px) = (pixel(&bytes, 4, 64, 32), pixel(&bytes, 4, 2, 2));
    assert!(
        near(box_px, sw_box) && near(sky_px, sw_sky),
        "forward {box_px:?} {sky_px:?} vs {sw_box:?}"
    );

    // The same call on the lighting pipeline, with every stage off for a like-for-like frame.
    #[cfg(feature = "lighting")]
    {
        let (mut scene, camera) = build()?;
        let texture = target();
        let mut pipeline =
            vela::lighting::LightingPipeline::new(&device, &queue, format, width, height, 256);
        pipeline.settings.stages = 0;
        let view = texture.create_view(&Default::default());
        pipeline.render(&queue, &mut scene, camera, &view)?;
        let bytes = read_pixels(&device, &queue, &texture)?;
        let (box_px, sky_px) = (pixel(&bytes, 4, 64, 32), pixel(&bytes, 4, 2, 2));
        assert!(
            near(box_px, sw_box) && near(sky_px, sw_sky),
            "lit {box_px:?} {sky_px:?} vs {sw_box:?}"
        );
        // With every stage on, the frame still renders the lit box over the background.
        pipeline.settings.stages = vela::lighting::STAGE_ALL;
        pipeline.render(&queue, &mut scene, camera, &view)?;
        let bytes = read_pixels(&device, &queue, &texture)?;
        assert!(pixel(&bytes, 4, 64, 32).iter().all(|&c| c > 0x40));
    }
    Ok(())
}

#[cfg(feature = "virtual-geometry")]
#[test]
fn cluster_draws_render_the_same_frame_as_the_whole_mesh() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (width, height) = (128u32, 64u32);
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let hills = Geometry::surface(96, 96, |u, v| {
        let (x, z) = ((u - 0.5) * 60., (v - 0.5) * 60.);
        let normal = Vec3::new(-(x * 0.4).cos() * 0.4, 1., (z * 0.3).sin() * 0.3).normalize();
        Vertex::new(Vec3::new(x, (x * 0.4).sin() + (z * 0.3).cos(), z), normal)
    })?;
    // One multi-draw for all cluster runs, then one draw call per run without the feature.
    let mut frames = Vec::new();
    for (clustered, multi_draw) in [(false, true), (true, true), (true, false)] {
        let mut descriptor = gpu::device_descriptor(&lease.adapter);
        if !multi_draw {
            descriptor
                .required_features
                .remove(w::Features::INDIRECT_FIRST_INSTANCE);
        }
        let (device, queue, _pipelines) = lease.open_with(&descriptor)?;
        let mut scene = Scene::new();
        scene.background = Color::hex(0x204060);
        scene
            .add("sun")
            .at(2., 4., 3.)
            .with(DirectionalLight::new(Vec3::ONE, 3.));
        let mesh = Mesh::new(hills.clone(), 0x80a060);
        let mesh = if clustered {
            mesh.with_clusters(32)?
        } else {
            mesh
        };
        scene.add("ground").with(mesh);
        let camera = scene
            .add("camera")
            .at(0., 5., 0.)
            .with(Camera::perspective(50., 0.1, 200.))
            .id();
        let texture = support::target(&device, format, [width, height]);
        let view = texture.create_view(&Default::default());
        let mut forward = gpu::Renderer::new(&device, format, 1);
        forward.render(&queue, &mut scene, camera, &view)?;
        let runs = forward.list.clusters.len();
        assert_eq!(runs > 0, clustered, "the camera sees part of the ground");
        assert_eq!(
            forward.color.multi_draw().is_some(),
            clustered && multi_draw
        );
        frames.push(read_pixels(&device, &queue, &texture)?);
        #[cfg(feature = "lighting")]
        {
            let mut pipeline =
                vela::lighting::LightingPipeline::new(&device, &queue, format, width, height, 256);
            pipeline.render(&queue, &mut scene, camera, &view)?;
            frames.push(read_pixels(&device, &queue, &texture)?);
        }
    }
    let per_device = frames.len() / 3;
    for i in 0..per_device {
        assert!(
            frames[i].chunks(4).any(|px| px[1] > px[2]),
            "the ground is in the frame"
        );
        assert!(
            frames[i] == frames[per_device + i],
            "multi-draw clusters, renderer {i}"
        );
        assert!(
            frames[i] == frames[2 * per_device + i],
            "per-run clusters, renderer {i}"
        );
    }
    Ok(())
}

include!("renderer/occlusion.rs");

#[cfg(feature = "lighting")]
#[test]
fn shared_gpu_scene_uploads_geometry_and_instances_once_across_renderers() -> Result<()> {
    use vela::lighting::LightingPipeline;
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let shared = gpu::GpuScene::shared(&device);
    let mut forward = gpu::Renderer::with_gpu_scene(&device, format, 128, shared.clone());
    let mut lit =
        LightingPipeline::with_gpu_scene(&device, &queue, format, 128, 96, 128, shared.clone());

    let mut scene = Scene::new();
    scene
        .add("sun")
        .at(1., 3., 2.)
        .with(DirectionalLight::new(Vec3::ONE, 3.));
    let box_geom = Geometry::box_geometry(2., 2., 2.)?.clustered(8)?;
    scene
        .add("cube")
        .at(0., 0., -6.)
        .with(Mesh::new(box_geom.clone(), 0xcc8844));
    let camera = scene
        .add("camera")
        .at(0., 1., 0.)
        .with(Camera::perspective(50., 0.1, 100.))
        .id();
    let mut view = RenderList::new();
    view.capture(&mut scene, camera, 128, 96)?;
    let light = vela::view::Light::from_scene(&scene);
    forward.prepare(&queue, &view, light, None)?;
    let first_bytes = forward.uploaded_bytes;
    assert!(first_bytes > 0);
    let slot_after_forward = {
        let gpu = gpu::lock_scene(&shared);
        assert!(gpu.pool.slot(box_geom.key()).is_some());
        gpu.pool.generation
    };

    let mut extractor = vela::lighting::SceneLightingExtractor::new();
    let sun = vela::lighting::sun_from_light(light, lit.sun_radius);
    let settings = lit.settings;
    extractor.extract(&scene, &view, sun, &settings, 128, 96);
    lit.prepare(&queue, &view, &mut extractor, sun, settings, [128, 96])?;
    assert_eq!(
        lit.uploaded_bytes, 0,
        "shared InstanceBuffer skips re-upload on unchanged RenderList"
    );
    let gen_after_lit = gpu::lock_scene(&shared).pool.generation;
    assert_eq!(gen_after_lit, slot_after_forward);
    let mut independent = RenderList::new();
    independent.capture(&mut scene, camera, 128, 96)?;
    assert_ne!(view.table.id, independent.table.id);
    forward.prepare(&queue, &independent, light, None)?;
    assert_eq!(forward.uploaded_bytes, 0);
    scene
        .add("second")
        .at(0., 0., -10.)
        .with(Mesh::new(box_geom, 0x112233));
    view.capture(&mut scene, camera, 128, 96)?;
    forward.prepare(&queue, &view, light, None)?;
    assert!(forward.uploaded_bytes > 0);
    Ok(())
}

#[cfg(feature = "virtual-geometry")]
#[test]
fn geometry_pool_reuses_freed_holes_without_repacking() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let mut pool = GeometryPool::with_capacity(&device, 1024, 4096);
    let keep = Geometry::box_geometry(1., 1., 1.)?.clustered(8)?;
    let temp = Geometry::sphere_geometry(1., 12, 8)?.clustered(16)?;
    let tail = Geometry::box_geometry(2., 2., 2.)?.clustered(8)?;
    pool.ensure(&device, &queue, &keep)?;
    pool.ensure(&device, &queue, &temp)?;
    let temp_slot = pool.slot(temp.key()).context("temp slot")?.clone();
    pool.ensure(&device, &queue, &tail)?;
    let gen_before = pool.generation;
    let vlen_before = pool.vertex_len;
    drop(temp);
    pool.release_dead();
    let replacement = Geometry::sphere_geometry(0.8, 12, 8)?.clustered(16)?;
    pool.ensure(&device, &queue, &replacement)?;
    let rep_slot = pool.slot(replacement.key()).context("rep slot")?.clone();
    assert_eq!(
        rep_slot.base_vertex, temp_slot.base_vertex,
        "freed vertex hole reused in place"
    );
    assert_eq!(
        rep_slot.first_index, temp_slot.first_index,
        "freed index hole reused in place"
    );
    assert_eq!(
        rep_slot.cluster_offset, temp_slot.cluster_offset,
        "freed cluster hole reused in place"
    );
    assert_eq!(pool.vertex_len, vlen_before, "bump cursor did not grow");
    assert_eq!(
        pool.generation, gen_before,
        "no pool repack or reallocation"
    );
    Ok(())
}

#[cfg(feature = "virtual-geometry")]
#[test]
fn pool_repack_sizes_mixed_dag_and_flat_clusters_safely() -> Result<()> {
    use vela::gpu::GeometryPool;
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let mut pool = GeometryPool::new(&device);
    let dag_mesh = Geometry::sphere_geometry(2.0, 24, 16)?.virtualized(64)?;
    let flat_mesh = Geometry::surface(44, 44, |u, v| {
        Vertex::new(Vec3::new((u - 0.5) * 10.0, 0.0, (v - 0.5) * 10.0), Vec3::Y)
    })?
    .clustered(16)?;
    pool.ensure(&device, &queue, &dag_mesh)?;
    pool.ensure(&device, &queue, &flat_mesh)?;
    assert!(pool.slot(dag_mesh.key()).is_some());
    assert!(pool.slot(flat_mesh.key()).is_some());
    assert!(pool.cluster_len <= pool.cluster_capacity);
    assert!(pool.cluster_vert_len <= pool.cluster_vert_capacity);
    assert!(pool.cluster_tri_len <= pool.cluster_tri_capacity);
    queue.submit([]);
    device.poll(w::PollType::wait_indefinitely())?;
    Ok(())
}

#[cfg(feature = "lighting")]
#[test]
fn whole_instance_occlusion_preserves_pixels_and_skips_hidden_meshes() -> Result<()> {
    use vela::lighting::{LightingPipeline, gpu::Occlusion};
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let (width, height) = (192u32, 96u32);
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let mut scene = Scene::new();
    scene.background = Color::hex(0x203040);
    scene
        .add("sun")
        .at(2., 4., 3.)
        .with(DirectionalLight::new(Vec3::ONE, 3.));
    let wall = Geometry::box_geometry(60., 40., 1.)?;
    scene
        .add("wall")
        .at(0., 0., -8.)
        .with(Mesh::new(wall, 0xb0b0b0));
    let cube = Geometry::box_geometry(1.5, 1.5, 1.5)?;
    for i in 0..24 {
        let x = ((i % 6) as f32 - 2.5) * 3.0;
        let y = ((i / 6) as f32 - 1.5) * 3.0;
        scene
            .add("hidden")
            .at(x, y, -25.0)
            .with(Mesh::new(cube.clone(), 0xd06040));
    }
    scene
        .add("visible_front")
        .at(-1.0, 0.0, -4.0)
        .with(Mesh::new(cube, 0x40c080));
    // The union box touches the camera, but only the fine level is
    // selected. It begins outside, then enters after an abrupt move.
    let dense = Geometry::sphere_geometry(0.55, 24, 16)?;
    let oversized = Geometry::box_geometry(80., 2., 2.)?;
    let moving = scene
        .add("wide LOD bounds")
        .at(20., 0., -3.)
        .with(Mesh::new(dense, 0xb08040).with_lod(oversized, 1.)?)
        .id();
    let camera = scene
        .add("camera")
        .at(0., 0., 2.)
        .with(Camera::perspective(55., 0.2, 200.))
        .id();

    let mut plain = LightingPipeline::new(&device, &queue, format, width, height, 256);
    plain.renderer.occlusion = None;
    let mut culled = LightingPipeline::new(&device, &queue, format, width, height, 256);
    culled.renderer.occlusion = Some(Occlusion::new(&device));
    let (tex_a, view_a) = offscreen_target(&device, format, width, height);
    let (tex_b, view_b) = offscreen_target(&device, format, width, height);

    for frame in 0..2 {
        plain.render(&queue, &mut scene, camera, &view_a)?;
        culled.render(&queue, &mut scene, camera, &view_b)?;
        device.poll(w::PollType::wait_indefinitely())?;
        let stats = culled.renderer.poll_occlusion_stats();
        assert_eq!(
            stats.early_drawn + stats.late_drawn + stats.skipped,
            stats.candidates
        );
        let px_a = read_pixels(&device, &queue, &tex_a)?;
        let px_b = read_pixels(&device, &queue, &tex_b)?;
        assert!(
            px_a == px_b,
            "frame {frame}: whole-instance occlusion pixels match"
        );
        if frame == 0 {
            if culled.supports_gpu_cull() {
                assert!(
                    stats.skipped >= 1,
                    "reject the fine cut without previous depth"
                );
            }
            scene.transform_mut(moving)?.position.x = 1.;
        }
        if frame == 1 && culled.supports_gpu_cull() {
            assert!(
                stats.candidates >= 24 && stats.skipped >= 20,
                "expected hidden cubes behind wall to be skipped: {stats:?}"
            );
        }
    }
    Ok(())
}

include!("renderer/shadows_lod.rs");

include!("renderer/scatter.rs");

include!("renderer/clouds.rs");

include!("renderer/hud.rs");

include!("renderer/forward_pbr.rs");

#[cfg(all(
    feature = "preview",
    feature = "devtools",
    not(any(target_arch = "wasm32", target_os = "ios", target_os = "android"))
))]
#[test]
fn preview_headless_benchmark_retains_cold_first_draw_ms_with_same_draw_count() -> Result<()> {
    use std::sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    };
    use std::time::Duration;
    use vela::{
        devtools::{Inspector, Value, json},
        preview::{Options, Preview, headless},
        winit::{event::WindowEvent, event_loop::ActiveEventLoop},
    };

    struct ColdWarmPreview {
        device: w::Device,
        queue: w::Queue,
        inspector: Inspector,
        draws: Arc<AtomicU32>,
    }

    impl Preview for ColdWarmPreview {
        type Setup = Arc<AtomicU32>;
        fn new(
            adapter: &w::Adapter,
            _format: w::TextureFormat,
            _size: [u32; 2],
            draws: Self::Setup,
            _opts: Options,
        ) -> anyhow::Result<Self> {
            let (device, queue) = gpu::block_on(gpu::request_device(adapter))?;
            Ok(Self {
                device,
                queue,
                inspector: Inspector::new(8),
                draws,
            })
        }
        fn device(&self) -> &w::Device {
            &self.device
        }
        fn queue(&self) -> &w::Queue {
            &self.queue
        }
        fn inspector(&mut self) -> &mut Inspector {
            &mut self.inspector
        }
        fn draw(&mut self, _target: &w::TextureView, _dt: Duration) -> anyhow::Result<()> {
            if self.draws.fetch_add(1, Ordering::Relaxed) == 0 {
                // Simulate frame-0 cached generation work that warmup frames exclude.
                std::thread::sleep(Duration::from_millis(8));
            }
            Ok(())
        }
        fn input(
            &mut self,
            _events: &ActiveEventLoop,
            _event: WindowEvent,
            _height: u32,
        ) -> anyhow::Result<()> {
            Ok(())
        }
        fn fixed(&self) -> Duration {
            Duration::from_secs_f64(1.0 / 60.0)
        }
        fn sample(&self) -> anyhow::Result<(f64, usize)> {
            Ok((0.1, 0))
        }
        fn metrics(&self) -> anyhow::Result<Value> {
            Ok(json!({ "custom_metric": 1 }))
        }
    }

    let draws = Arc::new(AtomicU32::new(0));
    let opts = Options {
        frames: Some(4),
        headless: true,
        benchmark: true,
        save: true,
        ..Default::default()
    };
    let report = headless::<ColdWarmPreview>("cold-draw-test", [16, 16], draws.clone(), opts)?
        .ok_or_else(|| anyhow::anyhow!("expected benchmark Report when save=true"))?;
    // Same draw count: 12 warmup + 4 measured = 16 draws, zero extra draws or readbacks.
    assert_eq!(draws.load(Ordering::Relaxed), 16);
    let first = report.payload["first_draw_ms"]
        .as_f64()
        .ok_or_else(|| anyhow::anyhow!("missing first_draw_ms in preview benchmark payload"))?;
    let warm = report.payload["wall_ms"]
        .as_f64()
        .ok_or_else(|| anyhow::anyhow!("missing wall_ms in preview benchmark payload"))?;
    assert!(
        first >= 6.0 && first > warm * 2.0,
        "first_draw_ms ({first:.2} ms) should capture frame-0 cold work separately from warm wall_ms ({warm:.2} ms)"
    );
    Ok(())
}

#[test]
fn with_trusted_shader_and_scene_matches_checked_renderer() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let shared = gpu::GpuScene::shared(&device);
    let mut checked =
        gpu::Renderer::with_shader_and_scene(&device, format, 64, gpu::SHADER, shared.clone());
    // SAFETY: `gpu::SHADER` is Vela's build-time validated `scene.glsl` with bounded accesses
    // and no unbounded loops. Keeping this `unsafe` block also catches an accidental return
    // to a safe signature via `unused_unsafe`.
    let mut trusted = unsafe {
        gpu::Renderer::with_trusted_shader_and_scene(&device, format, 64, gpu::SHADER, shared)
    };
    let mut scene = Scene::new();
    scene
        .add("sun")
        .at(2., 4., 3.)
        .with(DirectionalLight::new(Vec3::ONE, 2.5));
    scene
        .add("cube")
        .at(0., 0., -4.)
        .with(Mesh::new(Geometry::box_geometry(1.5, 1.5, 1.5)?, 0x4488cc));
    let camera = scene
        .add("camera")
        .with(Camera::perspective(50., 0.1, 50.))
        .id();
    let tex_a = support::target(&device, format, [64, 64]);
    let tex_b = support::target(&device, format, [64, 64]);
    checked.render(
        &queue,
        &mut scene,
        camera,
        &tex_a.create_view(&Default::default()),
    )?;
    trusted.render(
        &queue,
        &mut scene,
        camera,
        &tex_b.create_view(&Default::default()),
    )?;
    assert_eq!(
        read_pixels(&device, &queue, &tex_a)?,
        read_pixels(&device, &queue, &tex_b)?,
        "trusted and checked scene shaders must render identically"
    );
    Ok(())
}

#[cfg(feature = "clouds")]
#[test]
#[deny(unused_unsafe)]
fn cloud_shader_factories_require_trusted_sources() -> Result<()> {
    use gpu::{
        cloud::{CLOUD_COMPUTE_SHADER, CLOUD_RENDER_SHADER, create_cloud_pipelines},
        cloud_layouts::cloud_pipelines,
    };
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, _, _) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    // SAFETY: Both built-in shaders are validated at build time and use bounded
    // accesses and loops with the cloud layouts. Check each unsafe boundary separately.
    unsafe { create_cloud_pipelines(&device, format, CLOUD_COMPUTE_SHADER, CLOUD_RENDER_SHADER) };
    // SAFETY: Same built-in shaders and layouts, with the optional motion target.
    unsafe {
        cloud_pipelines(
            &device,
            format,
            CLOUD_COMPUTE_SHADER,
            CLOUD_RENDER_SHADER,
            true,
        )
    };
    Ok(())
}
