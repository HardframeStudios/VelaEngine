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

/// One level of an `R32Float` texture as floats, row by row.
#[cfg(feature = "lighting")]
pub fn read_level(
    device: &w::Device,
    queue: &w::Queue,
    texture: &w::Texture,
    level: u32,
    [width, height]: [u32; 2],
) -> Result<Vec<f32>> {
    let stride = (width * 4).next_multiple_of(w::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = device.create_buffer(&w::BufferDescriptor {
        label: None,
        size: u64::from(stride) * u64::from(height),
        usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        w::TexelCopyTextureInfo {
            texture,
            mip_level: level,
            origin: w::Origin3d::ZERO,
            aspect: w::TextureAspect::All,
        },
        w::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: w::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        w::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);
    buffer.slice(..).map_async(w::MapMode::Read, |_| ());
    device.poll(w::PollType::wait_indefinitely())?;
    let bytes = buffer.slice(..).get_mapped_range()?;
    Ok(bytes
        .chunks(stride as usize)
        .flat_map(|row| row[..width as usize * 4].as_chunks::<4>().0)
        .map(|texel| f32::from_le_bytes(*texel))
        .collect())
}

#[cfg(feature = "lighting")]
#[test]
fn depth_pyramid_keeps_the_farthest_depth_of_every_footprint() -> Result<()> {
    use vela::lighting::gpu::{DepthPyramid, halved};
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    // A synthetic depth image with odd sizes, so three-texel footprints occur at every level.
    let source = [37u32, 21];
    let mut seed = 0x9E37_79B9_u32;
    let depth: Vec<f32> = (0..source[0] * source[1])
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / 16_777_216.
        })
        .collect();
    let texture = device.create_texture(&w::TextureDescriptor {
        label: None,
        size: w::Extent3d {
            width: source[0],
            height: source[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format: w::TextureFormat::R32Float,
        usage: w::TextureUsages::TEXTURE_BINDING | w::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        texture.as_image_copy(),
        &depth
            .iter()
            .flat_map(|d| d.to_le_bytes())
            .collect::<Vec<u8>>(),
        w::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(source[0] * 4),
            rows_per_image: None,
        },
        texture.size(),
    );
    let mut pyramid = DepthPyramid::new(&device);
    let clip = Mat4::from_scale(Vec3::splat(2.));
    let mut encoder = device.create_command_encoder(&Default::default());
    let view = texture.create_view(&Default::default());
    pyramid.build(&device, &mut encoder, (&view, source), clip);
    queue.submit([encoder.finish()]);
    assert!(pyramid.valid && pyramid.clip == clip);
    assert_eq!(pyramid.levels.len(), 5, "18x10, 9x5, 4x2, 2x1, 1x1");
    let target = pyramid.texture.as_ref().context("pyramid texture")?;
    let (mut below, mut below_size) = (depth, source);
    for level in 0..pyramid.levels.len() {
        let size = pyramid.level_size(level);
        assert_eq!(size, halved(below_size));
        let got = read_level(&device, &queue, target, level as u32, size)?;
        let mut expected = Vec::with_capacity(got.len());
        for y in 0..size[1] {
            for x in 0..size[0] {
                // The last texel of an odd row or column also covers the leftover one.
                let reach = |i: u32, n: u32, m: u32| if n % 2 == 1 && i == m - 1 { 3 } else { 2 };
                let mut far = 1f32;
                for dy in 0..reach(y, below_size[1], size[1]) {
                    for dx in 0..reach(x, below_size[0], size[0]) {
                        let sx = (x * 2 + dx).min(below_size[0] - 1);
                        let sy = (y * 2 + dy).min(below_size[1] - 1);
                        far = far.min(below[(sy * below_size[0] + sx) as usize]);
                    }
                }
                expected.push(far);
            }
        }
        assert_eq!(got, expected, "level {level}");
        (below, below_size) = (got, size);
    }
    assert_eq!(below_size, [1, 1]);
    Ok(())
}

#[cfg(feature = "lighting")]
#[test]
fn occlusion_culling_changes_no_pixel_and_skips_hidden_ranges() -> Result<()> {
    use vela::lighting::{LightingPipeline, gpu::Occlusion};
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (width, height) = (192u32, 96u32);
    let format = w::TextureFormat::Rgba8UnormSrgb;
    // Steep ridges across the view: the valleys behind each one are hidden.
    let ridge = |x: f32, z: f32| 9. * (z * 0.35).sin() + 1.5 * (x * 0.5).cos();
    let ground = Geometry::surface(160, 160, |u, v| {
        let (x, z) = ((u - 0.5) * 120., (v - 0.5) * 120.);
        let slope = Vec3::new(0.75 * (x * 0.5).sin(), 1., -3.15 * (z * 0.35).cos());
        Vertex::new(Vec3::new(x, ridge(x, z), z), slope.normalize())
    })?
    .clustered(32)?;
    // A still camera, a small step, a cut to the far side, and a turn.
    let poses = [
        (Vec3::new(0., 12., 55.), 0.0f32),
        (Vec3::new(0., 12., 55.), 0.0),
        (Vec3::new(1.5, 12., 53.), 0.05),
        (Vec3::new(-20., 13., -50.), 3.0),
        (Vec3::new(-20., 13., -50.), 2.6),
        (Vec3::new(-20., 13., -50.), 2.6),
    ];
    let mut frames: [Vec<Vec<u8>>; 2] = Default::default();
    let mut skipped = Vec::new();
    for (pass, shots) in frames.iter_mut().enumerate() {
        let (device, queue, _pipelines) = lease.open()?;
        let mut scene = Scene::new();
        scene.background = Color::hex(0x204060);
        scene
            .add("sun")
            .at(2., 4., 3.)
            .with(DirectionalLight::new(Vec3::ONE, 3.));
        scene
            .add("ground")
            .with(Mesh::new(ground.clone(), 0x80a060));
        // A wall across the first view: most of the ground lies behind it.
        scene
            .add("wall")
            .at(0., 10., 30.)
            .with(Mesh::new(Geometry::box_geometry(90., 40., 1.)?, 0xb0b0b0));
        let camera = scene
            .add("camera")
            .with(Camera::perspective(50., 0.2, 400.))
            .id();
        let texture = support::target(&device, format, [width, height]);
        let view = texture.create_view(&Default::default());
        let mut pipeline = LightingPipeline::new(&device, &queue, format, width, height, 256);
        if pass == 0 {
            pipeline.renderer.occlusion = None;
        } else {
            pipeline.renderer.occlusion = Some(Occlusion::new(&device));
        }
        #[cfg(feature = "volumetric-fog")]
        {
            // A late fog prefix must not destroy the coarse Hi-Z tail.
            pipeline.settings.stages |= vela::lighting::STAGE_GOD_RAYS;
        }
        for (position, yaw) in poses {
            let transform = scene.transform_mut(camera)?;
            transform.position = position;
            transform.rotation = Quat::from_rotation_y(yaw) * Quat::from_rotation_x(-0.1);
            pipeline.render(&queue, &mut scene, camera, &view)?;
            shots.push(read_pixels(&device, &queue, &texture)?);
            if pipeline.renderer.occlusion.is_none() {
                continue;
            }
            device.poll(w::PollType::wait_indefinitely())?;
            let stats = pipeline.renderer.poll_occlusion_stats();
            assert_eq!(
                stats.early_drawn + stats.late_drawn + stats.skipped,
                stats.candidates,
                "exact cluster/instance occlusion accounting"
            );
            skipped.push((stats.candidates as usize, stats.skipped as usize));
        }
    }
    for (i, (plain, culled)) in frames[0].iter().zip(&frames[1]).enumerate() {
        assert!(plain == culled, "pose {i} differs with occlusion culling");
    }
    assert!(frames[0][0] != frames[0][3], "the cut shows another view");
    // The first frame has no pyramid to test against: everything is drawn early.
    // Once the camera rests, the ranges behind the ridges are skipped.
    assert_eq!(skipped[0].1, 0);
    let (count, hidden) = skipped[1];
    assert!(
        count > 20 && hidden * 2 > count && hidden < count,
        "behind the wall: {hidden} of {count}, all poses {skipped:?}"
    );
    assert!(skipped[5].1 > 0, "behind the ridges: {skipped:?}");
    Ok(())
}

#[cfg(feature = "lighting")]
pub fn occlusion_test_scene() -> Result<(Scene, Object)> {
    let ridge = |x: f32, z: f32| 9. * (z * 0.35).sin() + 1.5 * (x * 0.5).cos();
    let ground = Geometry::surface(96, 96, |u, v| {
        let (x, z) = ((u - 0.5) * 120., (v - 0.5) * 120.);
        let slope = Vec3::new(0.75 * (x * 0.5).sin(), 1., -3.15 * (z * 0.35).cos());
        Vertex::new(Vec3::new(x, ridge(x, z), z), slope.normalize())
    })?
    .clustered(32)?;
    let mut scene = Scene::new();
    scene.background = Color::hex(0x204060);
    scene
        .add("sun")
        .at(2., 4., 3.)
        .with(DirectionalLight::new(Vec3::ONE, 3.));
    scene.add("ground").with(Mesh::new(ground, 0x80a060));
    scene
        .add("wall")
        .at(0., 10., 30.)
        .with(Mesh::new(Geometry::box_geometry(90., 40., 1.)?, 0xb0b0b0));
    let camera = scene
        .add("camera")
        .at(0., 12., 55.)
        .rotate(Quat::from_rotation_x(-0.1))
        .with(Camera::perspective(50., 0.2, 400.))
        .id();
    Ok((scene, camera))
}

#[cfg(feature = "lighting")]
pub fn offscreen_target(
    device: &w::Device,
    format: w::TextureFormat,
    width: u32,
    height: u32,
) -> (w::Texture, w::TextureView) {
    let texture = support::target(device, format, [width, height]);
    let view = texture.create_view(&Default::default());
    (texture, view)
}

#[cfg(feature = "lighting")]
#[test]
fn occlusion_edge_paths_and_skipped_range_readback() -> Result<()> {
    use vela::lighting::{LightingPipeline, STAGE_HDR, gpu::Occlusion};
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let (mut scene, camera) = occlusion_test_scene()?;

    // 1. Skipped-range GPU readback, occlusion PassTimings slots, and resize edge paths (including odd sizes).
    {
        let (device, queue, _pipelines) = lease.open()?;
        let mut plain = LightingPipeline::new(&device, &queue, format, 192, 96, 256);
        plain.renderer.occlusion = None;
        let mut culled = LightingPipeline::new(&device, &queue, format, 192, 96, 256);
        culled.renderer.occlusion = Some(Occlusion::new(&device));

        let sizes = [
            (192u32, 96u32),
            (192, 96),
            (240, 128),
            (240, 128),
            (193, 97),
            (193, 97),
        ];
        let mut saw_skipped = false;
        let mut saw_occ_timers = false;
        for (idx, (width, height)) in sizes.into_iter().enumerate() {
            let (tex_a, view_a) = offscreen_target(&device, format, width, height);
            let (tex_b, view_b) = offscreen_target(&device, format, width, height);
            plain.render(&queue, &mut scene, camera, &view_a)?;
            culled.render(&queue, &mut scene, camera, &view_b)?;
            device.poll(w::PollType::wait_indefinitely())?;
            let stats = culled.renderer.poll_occlusion_stats();
            let tm = culled.renderer.poll_timings();
            assert_eq!(
                stats.early_drawn + stats.late_drawn + stats.skipped,
                stats.candidates,
                "resize step {idx} ({width}x{height}): exact range accounting"
            );
            if idx % 2 == 1 {
                assert!(
                    stats.candidates > 10 && stats.skipped > 0,
                    "step {idx} ({width}x{height}) should skip ranges behind wall: {stats:?}"
                );
                saw_skipped = true;
            }
            if device.features().contains(w::Features::TIMESTAMP_QUERY)
                && tm.occlusion_early_ms.is_some()
                && tm.pyramid_ms.is_some()
                && tm.occlusion_late_ms.is_some()
                && tm.prepass_late_ms.is_some()
            {
                saw_occ_timers = true;
            }
            let px_a = read_pixels(&device, &queue, &tex_a)?;
            let px_b = read_pixels(&device, &queue, &tex_b)?;
            assert!(
                px_a == px_b,
                "resize step {idx} ({width}x{height}) pixels differ with occlusion"
            );
        }
        assert!(
            saw_skipped,
            "GPU occlusion readback reported skipped ranges"
        );
        if device.features().contains(w::Features::TIMESTAMP_QUERY) {
            assert!(
                saw_occ_timers,
                "PassTimings recorded occlusion early/late, pyramid, and late prepass"
            );
        }

        // 2. LDR edge path: STAGE_HDR disabled with Occlusion attached silently bypasses occlusion.
        plain.settings.set_stage(STAGE_HDR, false);
        culled.settings.set_stage(STAGE_HDR, false);
        let (tex_a, view_a) = offscreen_target(&device, format, 192, 96);
        let (tex_b, view_b) = offscreen_target(&device, format, 192, 96);
        let scope = device.push_error_scope(w::ErrorFilter::Validation);
        plain.render(&queue, &mut scene, camera, &view_a)?;
        culled.render(&queue, &mut scene, camera, &view_b)?;
        device.poll(w::PollType::wait_indefinitely())?;
        assert!(
            pollster::block_on(scope.pop()).is_none(),
            "LDR validation clean"
        );
        let ldr_stats = culled.renderer.poll_occlusion_stats();
        assert_eq!(ldr_stats.candidates, 0);
        assert_eq!(ldr_stats.skipped, 0);
        assert!(
            read_pixels(&device, &queue, &tex_a)? == read_pixels(&device, &queue, &tex_b)?,
            "LDR with occlusion attached matches LDR without occlusion"
        );
    }

    // 3. Device without INDIRECT_FIRST_INSTANCE: Stream::candidates() is None, direct fallback draws cleanly.
    {
        let (device, queue, _pipelines) = lease.open_with(&w::DeviceDescriptor {
            label: Some("vela no indirect first instance"),
            required_features: w::Features::empty(),
            required_limits: gpu::device_descriptor(&lease.adapter).required_limits,
            ..Default::default()
        })?;
        let mut plain = LightingPipeline::new(&device, &queue, format, 192, 96, 256);
        plain.renderer.occlusion = None;
        let mut with_occ = LightingPipeline::new(&device, &queue, format, 192, 96, 256);
        with_occ.renderer.occlusion = Some(Occlusion::new(&device));
        let (tex_a, view_a) = offscreen_target(&device, format, 192, 96);
        let (tex_b, view_b) = offscreen_target(&device, format, 192, 96);
        let scope = device.push_error_scope(w::ErrorFilter::Validation);
        plain.render(&queue, &mut scene, camera, &view_a)?;
        with_occ.render(&queue, &mut scene, camera, &view_b)?;
        device.poll(w::PollType::wait_indefinitely())?;
        assert!(
            pollster::block_on(scope.pop()).is_none(),
            "no-INDIRECT_FIRST_INSTANCE validation clean"
        );
        assert!(with_occ.color.candidates().is_none());
        let stats = with_occ.renderer.poll_occlusion_stats();
        assert_eq!(stats.candidates, 0);
        assert!(
            read_pixels(&device, &queue, &tex_a)? == read_pixels(&device, &queue, &tex_b)?,
            "no-INDIRECT_FIRST_INSTANCE fallback matches reference"
        );
    }
    Ok(())
}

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

#[cfg(feature = "lighting")]
#[test]
fn clustered_csm_shadows_match_unclustered_shadows() -> Result<()> {
    use vela::lighting::LightingPipeline;
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let (width, height) = (192u32, 96u32);
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let ridge = Geometry::surface(48, 48, |u, v| {
        let (x, z) = ((u - 0.5) * 40., (v - 0.5) * 40.);
        let y = 3.0 * (x * 0.25).sin() * (z * 0.25).cos();
        Vertex::new(Vec3::new(x, y, z), Vec3::Y)
    })?
    .clustered(32)?;
    let mut scene = Scene::new();
    scene.background = Color::hex(0x305070);
    scene
        .add("sun")
        .at(3., 5., 2.)
        .with(DirectionalLight::new(Vec3::ONE, 3.5));
    let ground_id = scene
        .add("ground")
        .with(Mesh::new(ridge, 0x709050).as_static())
        .id();
    let camera = scene
        .add("camera")
        .at(0., 12., 24.)
        .with(Camera::perspective(50., 0.2, 200.))
        .id();
    scene.transform_mut(camera)?.rotation = Quat::from_rotation_x(-0.35);

    let (tex_a, view_a) = offscreen_target(&device, format, width, height);
    let (tex_b, view_b) = offscreen_target(&device, format, width, height);
    let mut clustered_pipe = LightingPipeline::new(&device, &queue, format, width, height, 512);
    clustered_pipe.settings.clustered_shadows = true;
    clustered_pipe.render(&queue, &mut scene, camera, &view_a)?;
    let px_clustered = read_pixels(&device, &queue, &tex_a)?;

    scene
        .get_mut::<Mesh>(ground_id)
        .context("mesh")?
        .use_clusters = false;
    let mut whole_pipe = LightingPipeline::new(&device, &queue, format, width, height, 512);
    whole_pipe.settings.clustered_shadows = false;
    whole_pipe.render(&queue, &mut scene, camera, &view_b)?;
    let px_whole = read_pixels(&device, &queue, &tex_b)?;

    assert!(
        px_clustered == px_whole,
        "clustered CSM shadow rendering matches unclustered whole-mesh shadows"
    );
    Ok(())
}

#[cfg(feature = "lighting")]
#[test]
fn shadow_only_lod_blends_on_the_receiver_and_survives_cache_hits() -> Result<()> {
    use vela::lighting::{LightingPipeline, STAGE_CSM, STAGE_HDR, STAGE_SHADOW_CACHE};
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let (tex, view) = offscreen_target(&device, format, 128, 64);
    let mut pipe = LightingPipeline::new(&device, &queue, format, 128, 64, 256);
    pipe.settings.csm.cascade_count = 1;
    pipe.settings.csm.max_distance = 8.;
    pipe.settings.csm.shadow_size = 256;
    let mut scene = Scene::new();
    let mut camera = Camera::orthographic(4., 0.1, 20.);
    camera.layers = 1;
    let cam = scene.add("camera").at(0., 0., 4.).with(camera).id();
    scene
        .add("sun")
        .at(0., 0., 3.)
        .with(DirectionalLight::new(Vec3::ONE, 3.5));
    scene
        .add("receiver")
        .with(Mesh::new(Geometry::box_geometry(10., 6., 0.1)?, Vec3::ONE).with_shadows(false));
    let fine = Geometry::box_geometry(3., 3., 0.1)?.virtualized(64)?;
    let coarse = Geometry::box_geometry(1., 1., 0.1)?;
    let mut caster = Mesh::new(fine, Vec3::ONE).with_lod(coarse, 1.)?;
    caster.layers = 2; // The camera sees only the receiver.
    let id = scene.add("caster").at(0., 0., 1.).with(caster).id();
    for (cached, fixed, clustered) in [
        (false, false, false),
        (true, false, true),
        (true, true, true),
    ] {
        pipe.settings.stages = STAGE_HDR | STAGE_CSM;
        pipe.settings.set_stage(STAGE_SHADOW_CACHE, cached);
        pipe.settings.clustered_shadows = clustered;
        scene.get_mut::<Mesh>(id).context("caster")?.static_caster = fixed;
        pipe.render(&queue, &mut scene, cam, &view)?;
        let grids = pipe.extractor.cascades.context("cascade")?;
        let budget = if fixed {
            grids.slices[0]
        } else {
            grids.movable_slices[0]
        }
        .lod_error(0);
        let mut values = [0usize; 4];
        for (i, factor) in [1.2, 1., 1., 0.8].into_iter().enumerate() {
            if i != 2 {
                let mesh = scene.get_mut::<Mesh>(id).context("caster")?;
                std::sync::Arc::make_mut(mesh.levels.as_mut().context("levels")?)[0].error =
                    factor * budget;
            }
            pipe.render(&queue, &mut scene, cam, &view)?;
            if cached && i == 2 {
                assert_eq!(pipe.extractor.cache_plan.hit_mask, 1);
                assert_eq!(pipe.movable_update_mask, 0, "reuse the settled depth layer");
            }
            let frame = read_pixels(&device, &queue, &tex)?;
            let pixels = frame.as_chunks::<4>().0;
            // A strip covered by the fine shadow but not the coarse one.
            values[i] = (24..40)
                .flat_map(|y| (76..84).map(move |x| usize::from(pixels[y * 128 + x][0])))
                .sum();
        }
        let [dark, middle, held, light] = values;
        assert!(dark < middle && middle < light, "{values:?}");
        assert_eq!(middle, held);
    }
    // Even with a long far-layer cadence, turning the camera within the
    // pinned page must refresh the newly exposed part of the movable map.
    scene.get_mut::<Mesh>(id).context("caster")?.static_caster = false;
    pipe.settings.cache.far_movable_start_cascade = 0;
    pipe.settings.cache.far_movable_cadence = 64;
    pipe.render(&queue, &mut scene, cam, &view)?;
    scene.transform_mut(cam)?.rotation = Quat::from_rotation_z(1.0);
    pipe.render(&queue, &mut scene, cam, &view)?;
    assert_eq!(pipe.extractor.cache_plan.hit_mask, 1);
    assert_eq!(pipe.movable_update_mask, 1);
    let cropped = read_pixels(&device, &queue, &tex)?;
    pipe.settings.csm.receiver_culling = false;
    pipe.render(&queue, &mut scene, cam, &view)?;
    assert_eq!(pipe.movable_update_mask, 1);
    assert!(cropped == read_pixels(&device, &queue, &tex)?);
    pipe.settings.cache.far_movable_cadence = 1;
    scene.transform_mut(id)?.position.x = 50.;
    pipe.render(&queue, &mut scene, cam, &view)?;
    assert_eq!(pipe.extractor.movable_cascade_mask, 0);
    assert!(cropped != read_pixels(&device, &queue, &tex)?);
    Ok(())
}

#[cfg(feature = "lighting")]
#[test]
fn lod_masks_partition_depth_and_reverse_without_history() -> Result<()> {
    use vela::lighting::{LightingPipeline, STAGE_HDR, gpu::Occlusion};
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let (tex, view) = offscreen_target(&device, format, 128, 64);
    let mut pipe = LightingPipeline::new(&device, &queue, format, 128, 64, 256);
    pipe.renderer.occlusion = Some(Occlusion::new(&device));
    let mut scene = Scene::new();
    scene.background = Color::hex(0x102838);
    let cam = scene
        .add("camera")
        .at(0., 0., 4.)
        .with(Camera::orthographic(4., 0.1, 10.))
        .id();
    // Two perpendicular bars: the middle must never reveal the background;
    // each arm should be half-covered at the error threshold.
    let fine = Geometry::box_geometry(3., 1., 0.2)?.virtualized(64)?;
    let coarse = Geometry::box_geometry(1., 3., 0.2)?.clustered(64)?;
    let mut im = InstancedMesh::new(fine, Vec3::ONE, 1);
    im.mesh.add_level(coarse, 4. / 64.)?;
    let cross = scene.add("cross").with(im).id();
    for hdr in [true, false] {
        pipe.settings.set_stage(STAGE_HDR, hdr);
        let mut midpoint = None;
        for error in [0.8, 1., 1.2, 1.] {
            scene
                .get_mut::<Camera>(cam)
                .context("missing camera")?
                .lod_pixels = error;
            pipe.render(&queue, &mut scene, cam, &view)?;
            let frame = read_pixels(&device, &queue, &tex)?;
            let pixels = frame.as_chunks::<4>().0;
            let occupied = |x: usize, y: usize| pixels[y * 128 + x] != pixels[0];
            let count = |x, y| {
                (y..y + 12)
                    .map(|j| (x..x + 12).filter(|&i| occupied(i, j)).count())
                    .sum::<usize>()
            };
            assert_eq!(count(58, 26), 144);
            let arms = [count(74, 26), count(58, 42)];
            if error == 1. {
                assert!(arms.iter().all(|n| (55..90).contains(n)), "{arms:?}");
                assert_eq!(pipe.list.stats().fading, 1);
                assert_eq!(pipe.list.rows(), &[0, 0]);
                if let Some(previous) = &midpoint {
                    assert!(previous == &frame);
                }
                midpoint = Some(frame);
            } else {
                assert_eq!(arms, if error < 1. { [144, 0] } else { [0, 144] });
                assert!(pipe.list.lod_rows.is_empty());
            }
        }
    }
    if pipe.supports_gpu_cull() {
        // Each stream fits separately, but their sum grows the shared
        // visibility buffer. Both arms must render on that very first frame.
        let cap = pipe.renderer.culler.main_clusters.vis_cap;
        scene
            .get_mut::<InstancedMesh>(cross)
            .context("cross")?
            .transforms
            .resize((cap / 2 + 1) as usize, Affine3A::IDENTITY);
        pipe.render(&queue, &mut scene, cam, &view)?;
        let grown = read_pixels(&device, &queue, &tex)?;
        assert!(pipe.renderer.culler.main_clusters.vis_cap > cap);
        pipe.render(&queue, &mut scene, cam, &view)?;
        assert!(grown == read_pixels(&device, &queue, &tex)?);
    }
    Ok(())
}

#[cfg(feature = "lighting")]
#[test]
fn virtualized_dag_renders_close_up_and_distant_lods_without_cracks() -> Result<()> {
    use vela::lighting::{LightingPipeline, gpu::Occlusion};
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let (width, height) = (192u32, 96u32);
    let format = w::TextureFormat::Rgba8UnormSrgb;

    let ridge = Geometry::surface(96, 96, |u, v| {
        let (x, z) = ((u - 0.5) * 120.0, (v - 0.5) * 120.0);
        let y = 8.0 * (x * 0.08).sin() * (z * 0.08).cos() + 2.0 * (x * 0.2).cos();
        let n = Vec3::new(
            -0.64 * (x * 0.08).cos() * (z * 0.08).cos() + 0.4 * (x * 0.2).sin(),
            1.0,
            0.64 * (x * 0.08).sin() * (z * 0.08).sin(),
        )
        .normalize();
        Vertex::new(Vec3::new(x, y, z), n)
    })?
    .virtualized(64)?;
    let dag = ridge.dag().context("dag")?;
    assert!(dag.leaf_clusters > 64);
    let child = &dag.groups[dag.clusters[0].generating_group as usize];
    let child_count = u32::from(child.cluster_count);
    let transition = Vec3::new(0.0, 500.0, 2400.0);
    let focal = height as f32 * 0.5 / 25_f32.to_radians().tan();
    let projected = child.error * focal
        / (transition.distance(child.sphere.center_vec()) - child.sphere.radius);

    let mut scene = Scene::new();
    scene.background = Color::hex(0x203858);
    scene
        .add("sun")
        .at(3.0, 6.0, 2.0)
        .with(DirectionalLight::new(Vec3::ONE, 3.5));
    scene.add("terrain").with(
        Mesh::new(ridge, 0x709858)
            .as_static()
            .with_double_sided(false),
    );
    let camera = scene
        .add("camera")
        .with(Camera::perspective(50.0, 0.2, 4000.0))
        .id();

    let mut plain = LightingPipeline::new(&device, &queue, format, width, height, 256);
    plain.renderer.occlusion = None;
    let mut culled = LightingPipeline::new(&device, &queue, format, width, height, 256);
    culled.renderer.occlusion = Some(Occlusion::new(&device));
    let (tex_a, view_a) = offscreen_target(&device, format, width, height);
    let (tex_b, view_b) = offscreen_target(&device, format, width, height);

    let poses = [
        (Vec3::new(0.0, 14.0, 48.0), -0.25_f32),
        (Vec3::new(0.0, 14.0, 48.0), -0.25_f32),
        (Vec3::new(0.0, 60.0, 220.0), -0.25_f32),
        (Vec3::new(0.0, 60.0, 220.0), -0.25_f32),
        // At budget the parent is gone; at 1.1x budget both levels contribute.
        (transition, -0.20_f32),
        (transition, -0.20_f32),
        (Vec3::new(0.0, 700.0, 3400.0), -0.20_f32),
        (Vec3::new(0.0, 700.0, 3400.0), -0.20_f32),
    ];

    let mut close_cands = 0u32;
    let mut far_cands = u32::MAX;
    for (idx, (pos, pitch)) in poses.into_iter().enumerate() {
        if idx >= 4 {
            scene
                .get_mut::<Camera>(camera)
                .context("camera")?
                .lod_pixels = if idx == 4 { projected } else { projected * 1.1 };
        }
        let tr = scene.transform_mut(camera)?;
        tr.position = pos;
        tr.rotation = Quat::from_rotation_x(pitch);
        plain.render(&queue, &mut scene, camera, &view_a)?;
        culled.render(&queue, &mut scene, camera, &view_b)?;
        device.poll(w::PollType::wait_indefinitely())?;
        let stats = culled.renderer.poll_occlusion_stats();
        let px_a = read_pixels(&device, &queue, &tex_a)?;
        let px_b = read_pixels(&device, &queue, &tex_b)?;
        assert!(
            px_a == px_b,
            "DAG pose {idx}: occlusion culling must match plain DAG rendering bit-for-bit"
        );
        // Verify non-background pixels actually rendered.
        let bg = [0x20u8, 0x38, 0x58, 0xff];
        let lit_px = px_a.as_chunks::<4>().0.iter().filter(|p| **p != bg).count();
        assert!(
            lit_px > 20,
            "DAG pose {idx}: expected lit geometry pixels (got {lit_px})"
        );
        if culled.supports_gpu_cull() {
            assert_eq!(
                stats.early_drawn + stats.late_drawn + stats.skipped,
                stats.candidates
            );
            if idx == 1 {
                close_cands = stats.candidates;
            }
            if idx == 4 {
                assert_eq!(stats.candidates, child_count, "no coarse pixels at budget");
            }
            if idx == 5 {
                assert_eq!(
                    stats.candidates,
                    child_count + 1,
                    "the two cuts must overlap"
                );
            }
            if idx == 7 {
                far_cands = stats.candidates;
            }
        }
    }
    if culled.supports_gpu_cull() {
        assert!(
            far_cands == 1 && far_cands < close_cands,
            "distant DAG view must collapse to root shortcut (close={close_cands}, far={far_cands})"
        );
    }
    Ok(())
}

#[cfg(feature = "lighting")]
#[test]
fn budgeted_lod_streaming_admits_top_down_evicts_leaves_and_never_cracks() -> Result<()> {
    use vela::{lighting::LightingPipeline, streaming::StreamingPolicy};
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let (width, height) = (192u32, 96u32);
    let format = w::TextureFormat::Rgba8UnormSrgb;

    let geo = Geometry::surface(96, 96, |u, v| {
        let (x, z) = ((u - 0.5) * 120.0, (v - 0.5) * 120.0);
        let y = 7.0 * (x * 0.08).sin() * (z * 0.08).cos();
        Vertex::new(Vec3::new(x, y, z), Vec3::Y)
    })?
    .virtualized(64)?;
    let total_groups = geo.dag().context("dag")?.groups.len() as u32;
    assert!(total_groups > 8);

    let mut scene = Scene::new();
    scene.background = Color::hex(0x182838);
    scene
        .add("sun")
        .at(3.0, 5.0, 2.0)
        .with(DirectionalLight::new(Vec3::ONE, 3.0));
    scene
        .add("terrain")
        .with(Mesh::new(geo, 0x608850).as_static());
    let camera = scene
        .add("camera")
        .at(0.0, 12.0, 42.0)
        .rotate(Quat::from_rotation_x(-0.25))
        .with(Camera::perspective(50.0, 0.2, 2000.0))
        .id();

    let mut pipe = LightingPipeline::new(&device, &queue, format, width, height, 256);
    // Keep the first render's cache valid instead of resizing to the default 2048.
    pipe.settings.csm.shadow_size = 256;
    // Keep the outer cascade coarser than even the first admitted pages.
    pipe.settings.csm.max_distance = 900.;
    {
        let mut g = gpu::lock_scene(&pipe.scene_gpu);
        g.pool.policy = StreamingPolicy::Budgeted {
            upload_bytes_per_frame: 16 * 1024,
            max_resident_bytes: 96 * 1024,
        };
        g.pool.max_slab_bytes = 64 * 1024;
    }
    let (tex, view) = offscreen_target(&device, format, width, height);

    // Frame 0: only the pinned 1-cluster root group is resident, yet frame renders cleanly!
    pipe.render(&queue, &mut scene, camera, &view)?;
    device.poll(w::PollType::wait_indefinitely())?;
    let px0 = read_pixels(&device, &queue, &tex)?;
    let bg = [0x18u8, 0x28, 0x38, 0xff];
    assert!(
        px0.as_chunks::<4>().0.iter().filter(|p| **p != bg).count() > 20,
        "frame 0 must render cleanly from pinned 1-cluster root"
    );
    {
        let g = gpu::lock_scene(&pipe.scene_gpu);
        assert_eq!(g.pool.streamer.latest_stats.resident_groups, 1);
        assert!(g.pool.streamer.verify_top_down_invariant());
    }

    // Hold the initial pose through the first admission to exercise a hit
    // on the cached root, then move during the multi-frame refinement.
    let mut max_resident = 1u32;
    let mut saw_eviction = false;
    let mut saw_upload = false;
    let mut refreshed_cached_cut = false;
    let mut retained_coarse_cut = false;
    let mut stable_under_pressure = false;
    for f in 0..24 {
        if f == 12 {
            // Fly to a different asset so the old leaves really go cold.
            // A full cache alone must no longer force a visible-page eviction.
            let island = Geometry::surface(96, 96, |u, v| {
                let (x, z) = ((u - 0.5) * 120.0, (v - 0.5) * 120.0);
                Vertex::new(
                    Vec3::new(x, 6. * (x * 0.09).cos() * (z * 0.08).sin(), z),
                    Vec3::Y,
                )
            })?
            .virtualized(64)?;
            scene
                .add("island")
                .at(3000., 0., 0.)
                .with(Mesh::new(island, 0x608850).as_static());
        }
        if f > 0 {
            let tr = scene.transform_mut(camera)?;
            let side = if f >= 12 {
                3000.
            } else if f <= 7 {
                -25.0
            } else {
                25.0
            };
            tr.position = Vec3::new(side, 10.0, 35.0);
            tr.rotation = Quat::from_rotation_x(-0.22);
        }
        pipe.render(&queue, &mut scene, camera, &view)?;
        device.poll(w::PollType::wait_indefinitely())?;

        let g = gpu::lock_scene(&pipe.scene_gpu);
        let st = g.pool.streamer.latest_stats;
        assert!(st.resident_bytes <= 96 * 1024);
        assert!(st.uploaded_bytes_frame <= 16 * 1024);
        assert!(
            g.pool.streamer.verify_top_down_invariant(),
            "frame {f}: top-down parent-before-child residency invariant violated!"
        );
        max_resident = max_resident.max(st.resident_groups);
        if st.uploaded_bytes_frame > 0 && f < 12 {
            saw_upload = true;
            // The one terrain instance has unit stretch. Only layers whose
            // projected cut can reach an admitted group need another pass.
            let slices = pipe.extractor.cascades.context("terrain cascades")?.slices;
            let asset = g.pool.streamer.assets.first().context("terrain DAG")?;
            let frame = g.pool.streamer.frame_counter;
            let changes = asset.changes[(frame % vela::streaming::ADMISSION_FRAMES) as usize];
            assert_eq!(changes.frame, frame);
            for (i, entry) in pipe.extractor.shadow_cache.entries.iter().enumerate() {
                if pipe.static_streams[i].total_dag_tiles == 0 {
                    continue;
                }
                let hit = pipe.extractor.cache_plan.hit_mask & (1 << i) != 0;
                let error = slices[i].lod_error(i);
                if changes.admitted > error {
                    assert!(!entry.static_valid, "never cache a partial page fade");
                    refreshed_cached_cut |= hit;
                } else if hit && changes.admitted.max(changes.evicted) < 0.97 * error {
                    assert!(
                        entry.static_valid,
                        "sub-texel pages must not evict this layer"
                    );
                    retained_coarse_cut = true;
                }
            }
        }
        if (8..12).contains(&f) && st.requested_groups_frame > 0 && st.uploaded_bytes_frame == 0 {
            assert_eq!(st.evicted_groups_frame, 0);
            stable_under_pressure = true;
        }
        if f >= 13 && st.evicted_groups_frame > 0 {
            saw_eviction = true;
        }
    }
    if pipe.supports_gpu_cull() {
        assert!(
            saw_upload && max_resident > 1,
            "expected GPU-demand streaming admission (max_resident={max_resident})"
        );
        assert!(
            saw_eviction,
            "expected LRU leaf-first eviction under 96 KiB cap (max_resident={max_resident})"
        );
        assert!(refreshed_cached_cut);
        assert!(retained_coarse_cut);
        assert!(
            stable_under_pressure,
            "visible pages should settle despite outstanding requests"
        );
        // Let the same view finish loading without eviction pressure.
        gpu::lock_scene(&pipe.scene_gpu).pool.policy = StreamingPolicy::Budgeted {
            upload_bytes_per_frame: 4 * 1024 * 1024,
            max_resident_bytes: 0,
        };
        for _ in 0..vela::streaming::ADMISSION_FRAMES + 3 {
            pipe.render(&queue, &mut scene, camera, &view)?;
            device.poll(w::PollType::wait_indefinitely())?;
        }
        assert_eq!(pipe.extractor.cache_plan.frame_hits, 4);
        // Lazily discovering an ordinary mesh level must not discard the
        // streamed terrain or its outstanding residency feedback.
        let mut g = gpu::lock_scene(&pipe.scene_gpu);
        let bytes = g.pool.streamer.resident_bytes;
        let capacity = g.pool.vertex_capacity;
        let next = Geometry::sphere_geometry(1., 128, 128)?;
        g.pool.ensure(&device, &queue, &next)?;
        assert!(g.pool.vertex_capacity > capacity);
        assert_eq!(g.pool.streamer.resident_bytes, bytes);
        assert!(g.pool.streamer.verify_top_down_invariant());

        // Simulate overlapping updates to one cut without depending on the
        // asynchronous GPU readback schedule. A finer admission must neither
        // hide nor extend an earlier visible fade.
        use vela::lighting::{ShadowPageState as State, shadow_page_state};
        use vela::streaming::ADMISSION_FRAMES;
        let asset = g
            .pool
            .streamer
            .assets
            .first_mut()
            .context("resident terrain")?;
        let stream = gpu::Stream {
            dag_min_errors: vec![(asset.key, 3.), (asset.key, 1.)],
            ..Default::default()
        };
        let start = 2 * ADMISSION_FRAMES;
        asset.changes.fill(Default::default());
        asset.changes[0].record(start, 2., true);
        asset.changes[0].record(start, 0.1, true);
        asset.changes[1].record(start + 1, 0.2, true);
        asset.admitted_frame = Some(start + 1);
        asset.changed_frame = start + 1;
        g.pool.streamer.frame_counter = start + 1;
        assert_eq!(shadow_page_state(&g.pool, &stream, 0.), State::Stable);
        assert_eq!(shadow_page_state(&g.pool, &stream, 0.1), State::Fading);
        g.pool.streamer.frame_counter = start + ADMISSION_FRAMES - 1;
        assert_eq!(shadow_page_state(&g.pool, &stream, 0.1), State::Changed);
        g.pool.streamer.frame_counter += 1;
        assert_eq!(shadow_page_state(&g.pool, &stream, 0.1), State::Stable);
        let now = g.pool.streamer.frame_counter;
        let asset = g
            .pool
            .streamer
            .assets
            .first_mut()
            .context("resident terrain")?;
        asset.changes[0].record(now, 1.5, false);
        asset.changed_frame = now;
        assert_eq!(shadow_page_state(&g.pool, &stream, 0.), State::Changed);
        g.pool.streamer.frame_counter += 1;
        assert_eq!(shadow_page_state(&g.pool, &stream, 0.1), State::Stable);
    }
    Ok(())
}

#[cfg(feature = "lighting")]
#[test]
fn scattered_instance_edits_use_gpu_scatter_and_render_identically() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let (width, height) = (128, 96);

    let mut scene = Scene::new();
    scene.background = Color::hex(0x101824);
    scene.reserve(5005);
    scene
        .add("sun")
        .at(3.0, 6.0, 4.0)
        .with(DirectionalLight::new(Vec3::ONE, 3.0));
    scene.add("sky").with(HemisphereLight::new(
        Vec3::splat(0.4),
        Vec3::splat(0.1),
        1.0,
    ));
    let camera = scene
        .add("camera")
        .at(0.0, 2.0, 14.0)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(50.0, 0.1, 200.0))
        .id();

    let cube = Geometry::box_geometry(0.6, 0.6, 0.6)?;
    let mut ids = Vec::with_capacity(5000);
    for i in 0..5000usize {
        // Place the 40 edited targets (stride 100) right in front of the camera in a neat grid.
        let (x, y, z) = if i % 100 == 0 && i < 4000 {
            let k = i / 100;
            let gx = (k % 8) as f32 - 3.5;
            let gy = (k / 8) as f32 - 2.0;
            (gx * 1.1, gy * 1.1, 0.0)
        } else {
            (0.0, 0.0, 100.0 + (i as f32) * 0.01)
        };
        ids.push(
            scene
                .add("cube")
                .at(x, y, z)
                .with(Mesh::new(cube.clone(), Color::hex(0x305080)))
                .id(),
        );
    }

    let make_tex = || support::target(&device, format, [width, height]);

    let tex_scatter = make_tex();
    let view_scatter = tex_scatter.create_view(&Default::default());
    let mut pipe =
        vela::lighting::LightingPipeline::new(&device, &queue, format, width, height, 256);
    pipe.settings.stages = vela::lighting::STAGE_HDR;
    // Frame 0: initial full upload.
    pipe.render(&queue, &mut scene, camera, &view_scatter)?;
    device.poll(w::PollType::wait_indefinitely())?;

    // Frame 1: edit 40 spaced meshes at stride 100 (> MERGE_GAP = 64, > MAX_UPLOAD_RUNS = 24).
    for k in 0..40usize {
        let id = ids[k * 100];
        let mesh = scene.get_mut::<Mesh>(id).context("edited mesh")?;
        mesh.material.color = if k % 2 == 0 {
            Color::hex(0xe84030)
        } else {
            Color::hex(0x30d860)
        };
    }
    pipe.render(&queue, &mut scene, camera, &view_scatter)?;
    device.poll(w::PollType::wait_indefinitely())?;
    assert!(
        pipe.uploaded_bytes > 0 && pipe.uploaded_bytes < 10_000,
        "expected compact GPU scatter staging upload (< 10 KB), got {} B",
        pipe.uploaded_bytes
    );
    let scatter_pixels = read_pixels(&device, &queue, &tex_scatter)?;

    // Reference: fresh LightingPipeline doing a full-buffer upload on the exact same scene state.
    let tex_ref = make_tex();
    let view_ref = tex_ref.create_view(&Default::default());
    let mut ref_pipe =
        vela::lighting::LightingPipeline::new(&device, &queue, format, width, height, 256);
    ref_pipe.settings.stages = vela::lighting::STAGE_HDR;
    ref_pipe.render(&queue, &mut scene, camera, &view_ref)?;
    device.poll(w::PollType::wait_indefinitely())?;
    let ref_pixels = read_pixels(&device, &queue, &tex_ref)?;

    assert_eq!(
        scatter_pixels, ref_pixels,
        "GPU scatter upload must render bit-identically to a full instance buffer upload"
    );
    Ok(())
}

#[test]
fn renderer_render_auto_shadows_and_sphere_cloud() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let (width, height) = (128u32, 96u32);

    let make_tex = || support::target(&device, format, [width, height]);

    let mut scene = Scene::new();
    scene.background = Color::hex(0x050810);
    let cam = scene
        .add("cam")
        .at(0.0, 5.0, 7.0)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(45.0, 0.1, 80.0))
        .id();
    let floor = Geometry::plane_geometry(10.0, 10.0)?;
    scene
        .add("floor")
        .with(Mesh::new(floor, Color::hex(0xe0e0e0)));
    let blocker = Geometry::box_geometry(1.6, 1.6, 1.6)?;
    scene
        .add("blocker")
        .at(0.0, 2.5, 0.0)
        .with(Mesh::new(blocker, Color::hex(0xc04030)));
    let sun_id = scene
        .add("sun")
        .at(0.0, 10.0, 0.2)
        .with(DirectionalLight::new(Vec3::splat(3.5), 1.0).with_shadows(false))
        .id();

    let tex_no_shd = make_tex();
    let view_no_shd = tex_no_shd.create_view(&Default::default());
    let mut renderer = gpu::Renderer::new(&device, format, 512);
    renderer.render(&queue, &mut scene, cam, &view_no_shd)?;
    device.poll(w::PollType::wait_indefinitely())?;
    let px_no_shd = read_pixels(&device, &queue, &tex_no_shd)?;

    // Enable shadows on the DirectionalLight — `Renderer::render` must darken the floor beneath the blocker.
    scene
        .get_mut::<DirectionalLight>(sun_id)
        .context("sun")?
        .cast_shadow = true;
    let tex_shd = make_tex();
    let view_shd = tex_shd.create_view(&Default::default());
    renderer.render(&queue, &mut scene, cam, &view_shd)?;
    device.poll(w::PollType::wait_indefinitely())?;
    assert!(renderer.shadows, "expected automatic shadow pass to engage");
    let px_shd = read_pixels(&device, &queue, &tex_shd)?;

    let mut darker_pixels = 0usize;
    for (a, b) in px_no_shd
        .as_chunks::<4>()
        .0
        .iter()
        .zip(px_shd.as_chunks::<4>().0)
    {
        let la = u32::from(a[0]) + u32::from(a[1]) + u32::from(a[2]);
        let lb = u32::from(b[0]) + u32::from(b[1]) + u32::from(b[2]);
        if lb + 40 < la {
            darker_pixels += 1;
        }
    }
    assert!(
        darker_pixels >= 20,
        "expected shadowed floor pixels to darken significantly, got {darker_pixels}"
    );

    #[cfg(feature = "clouds")]
    {
        // Add a bright cyan SphereCloud to the same scene — `Renderer::render` must draw it automatically.
        let cloud = SphereCloud::from_spheres(vec![CloudSphere::new(
            Vec3::ZERO,
            0.9,
            Material {
                color: Vec3::new(0.1, 0.95, 0.95),
                roughness: 0.35,
                metalness: 0.0,
                emissive: Vec3::new(0.2, 1.5, 1.5),
            },
        )]);
        scene.add("cloud").at(2.5, 1.2, 0.5).with(cloud);
        let tex_cloud = make_tex();
        let view_cloud = tex_cloud.create_view(&Default::default());
        renderer.render(&queue, &mut scene, cam, &view_cloud)?;
        device.poll(w::PollType::wait_indefinitely())?;
        let px_cloud = read_pixels(&device, &queue, &tex_cloud)?;
        let cyan_changed = px_shd
            .as_chunks::<4>()
            .0
            .iter()
            .zip(px_cloud.as_chunks::<4>().0)
            .filter(|(before, after)| {
                after[1].saturating_sub(before[1]) > 40 && after[2].saturating_sub(before[2]) > 40
            })
            .count();
        assert!(
            cyan_changed >= 20,
            "expected SphereCloud pixels in Renderer::render output, got {cyan_changed}"
        );
    }
    Ok(())
}

#[cfg(all(feature = "lighting", feature = "clouds"))]
#[test]
fn lighting_pipeline_renders_instanced_mesh_and_sphere_cloud() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let (width, height) = (128u32, 96u32);

    let mut scene = Scene::new();
    scene.background = Color::hex(0x04060c);
    let cam = scene
        .add("cam")
        .at(0.0, 2.0, 9.0)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(50.0, 0.1, 100.0))
        .id();
    scene
        .add("sun")
        .at(3.0, 6.0, 4.0)
        .with(DirectionalLight::new(Vec3::splat(2.5), 1.0));
    scene.add("point").at(0.0, 1.5, 2.0).with(PointLight::new(
        Vec3::new(1.0, 0.7, 0.4),
        12.0,
        10.0,
    ));
    scene.add("spot").at(-2.0, 3.0, 2.0).with(
        SpotLight::new(Vec3::new(0.4, 0.7, 1.0), 15.0, 12.0, 0.5, 0.25).with_target(Vec3::ZERO),
    );

    let cube = Geometry::box_geometry(1.0, 1.0, 1.0)?;
    let mut im = InstancedMesh::new(cube, Color::hex(0x4080c0), 2);
    im.set_matrix_at(0, Affine3A::from_translation(Vec3::new(-1.8, 0.0, 0.0)));
    im.set_matrix_at(1, Affine3A::from_translation(Vec3::new(0.0, 0.0, 0.0)));
    im.set_color_at(0, Color::hex(0xe84030));
    im.set_color_at(1, Color::hex(0x40e060));
    scene.add("instanced").with(im);

    let cloud = SphereCloud::from_spheres(vec![CloudSphere::new(
        Vec3::ZERO,
        0.9,
        Material {
            color: Vec3::new(0.15, 0.85, 1.0),
            roughness: 0.3,
            metalness: 0.0,
            emissive: Vec3::new(0.2, 1.2, 1.8),
        },
    )]);
    scene.add("cloud").at(2.2, 0.2, 0.0).with(cloud);

    let tex = support::target(&device, format, [width, height]);
    let view = tex.create_view(&Default::default());
    let mut pipe =
        vela::lighting::LightingPipeline::new(&device, &queue, format, width, height, 256);
    pipe.render(&queue, &mut scene, cam, &view)?;
    device.poll(w::PollType::wait_indefinitely())?;

    let pixels = read_pixels(&device, &queue, &tex)?;
    let red_px = pixels
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[0] > 120 && p[0] > p[1].saturating_add(40))
        .count();
    let green_px = pixels
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[1] > 120 && p[1] > p[0].saturating_add(40))
        .count();
    let cyan_px = pixels
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[2] > 140 && p[1] > 100 && p[2] > p[0].saturating_add(40))
        .count();
    assert!(
        red_px >= 20,
        "expected red instanced cube pixels, got {red_px}"
    );
    assert!(
        green_px >= 20,
        "expected green instanced cube pixels, got {green_px}"
    );
    assert!(
        cyan_px >= 20,
        "expected cyan SphereCloud pixels, got {cyan_px}"
    );
    Ok(())
}

#[cfg(all(feature = "software", feature = "hud", feature = "clouds"))]
#[test]
fn software_and_gpu_cloud_macro_shading_agree_and_hud_draws_without_depth() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let (width, height) = (128u32, 128u32);

    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    let cam = scene
        .add("cam")
        .at(0.0, 0.0, 4.0)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(45.0, 0.1, 40.0))
        .id();
    scene
        .add("sun")
        .at(2.0, 4.0, 3.0)
        .with(DirectionalLight::new(Vec3::new(3.5, 3.2, 2.9), 1.0));
    scene.add("sky").with(HemisphereLight::new(
        Vec3::new(0.25, 0.35, 0.55),
        Vec3::new(0.08, 0.06, 0.05),
        1.0,
    ));
    let mat = Material {
        color: Vec3::new(0.75, 0.42, 0.22),
        roughness: 0.35,
        metalness: 0.25,
        emissive: Vec3::new(0.05, 0.02, 0.01),
    };
    scene
        .add("sphere")
        .with(SphereCloud::from_spheres(vec![CloudSphere::new(
            Vec3::ZERO,
            1.0,
            mat,
        )]));

    let mut canvas = vela::software::Canvas::new(width, height)?;
    canvas.render(&mut scene, cam)?;
    let cpu_center = &canvas.pixels()[(64 * width as usize + 64) * 3..][..3];

    let tex = support::target(&device, format, [width, height]);
    let view = tex.create_view(&Default::default());
    let mut renderer = gpu::Renderer::new(&device, format, 1);
    renderer.render(&queue, &mut scene, cam, &view)?;
    device.poll(w::PollType::wait_indefinitely())?;
    let gpu_px = read_pixels(&device, &queue, &tex)?;
    let gpu_center = &gpu_px[(64 * width as usize + 64) * 4..][..3];

    let max_diff = cpu_center
        .iter()
        .zip(gpu_center.iter())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(255);
    assert!(
        max_diff <= 4,
        "CPU software cloud {cpu_center:?} and GPU CloudRenderer {gpu_center:?} must match closely (max_diff={max_diff})"
    );

    // Verify `Hud::draw_without_depth` renders cleanly into a color-only pass (no depth attachment).
    let mut hud = vela::hud::Hud::new(&device, format);
    hud.begin(width, height);
    hud.rect([16.0, 16.0, 48.0, 24.0], [20, 220, 60, 255]);
    #[cfg(feature = "ui-kit")]
    {
        use vela::ui::{Painter, kit::Paint};
        hud.panel(
            [0., 0., 16., 16.],
            Paint::gradient([255, 0, 0, 255], [0, 0, 255, 255], 8.),
        );
        hud.panel([20., 0., 16., 16.], Paint::solid([255; 4], 4.).outline(2.));
        // One lit texel at scale 1.5 covers one pixel and half its neighbor.
        hud.push([40., 0., 12., 12.], [255; 4], [1, 0]);
    }
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("hud depthless test"),
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(w::Color::BLACK),
                    store: w::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        hud.draw_without_depth(&device, &queue, &mut pass);
    }
    queue.submit([encoder.finish()]);
    device.poll(w::PollType::wait_indefinitely())?;
    let hud_px = read_pixels(&device, &queue, &tex)?;
    #[cfg(feature = "ui-kit")]
    {
        let rgb = |x: usize, y: usize| &hud_px[(y * width as usize + x) * 4..][..3];
        assert_eq!(rgb(0, 0), [0; 3]);
        assert!(rgb(8, 2)[0] > rgb(8, 2)[2] && rgb(8, 13)[0] < rgb(8, 13)[2]);
        assert_eq!(rgb(28, 8), [0; 3]);
        assert!(rgb(28, 1)[0] > 200);
        assert!(rgb(40, 0)[0] > 245);
        assert!((100..200).contains(&rgb(41, 0)[0]));
        assert_eq!(rgb(42, 0), [0; 3]);
    }
    let rect_px = &hud_px[(24 * width as usize + 32) * 4..][..3];
    assert!(
        rect_px[1] > 180 && rect_px[0] < 80,
        "expected green HUD rectangle in depthless pass, got {rect_px:?}"
    );
    Ok(())
}

#[cfg(all(
    feature = "devtools",
    feature = "devtools-capture",
    not(target_arch = "wasm32")
))]
#[test]
fn inspector_occluded_target_seeds_frame_zero_once_without_spinning() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, _queue, _pipelines) = lease.open()?;
    let mut inspector = vela::devtools::Inspector::new(4);
    let config = w::SurfaceConfiguration {
        usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
        format: w::TextureFormat::Rgba8UnormSrgb,
        width: 32,
        height: 32,
        present_mode: w::PresentMode::Fifo,
        desired_maximum_frame_latency: 2,
        alpha_mode: w::CompositeAlphaMode::Opaque,
        view_formats: vec![],
        color_space: Default::default(),
    };
    // First call at sequence == 0 returns a one-shot target even before any client watches.
    assert!(
        inspector.occluded_target(&device, &config).is_some(),
        "sequence == 0 should yield one-shot occluded target to seed frame 0"
    );
    assert!(inspector.occluded_seeded);
    // Subsequent call with no watcher/media active returns None (never spins at 60 Hz).
    assert!(
        inspector.occluded_target(&device, &config).is_none(),
        "second occluded_target call without active watcher/media must return None"
    );
    Ok(())
}

#[cfg(all(feature = "debug-draw", not(target_arch = "wasm32")))]
#[test]
fn debug_draw_renders_depth_and_xray_gizmos_and_preserves_alpha() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8Unorm;
    let mut debug =
        vela::debug_draw::DebugDraw::new(&device, format, w::TextureFormat::Depth32Float, 64);

    let mut scene = Scene::new();
    let cam = scene
        .add("cam")
        .transform(Transform::from_position_rotation(
            Vec3::new(0., 0., 3.),
            Quat::IDENTITY,
        ))
        .with(Camera::perspective(55., 0.1, 20.))
        .id();
    let _probe_mat: Mat3 = Mat3::IDENTITY;
    scene.update_world();
    let mut list = RenderList::new();
    list.capture(&mut scene, cam, 32, 32)?;

    // Depth-tested green cross at z=0 (occluded by depth=0.9) + X-ray red line across center (visible!).
    debug.line(
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        [0.0, 1.0, 0.0, 1.0],
    );
    debug.capsule(
        Vec3::new(-0.5, -0.3, 0.0),
        Vec3::new(0.5, 0.3, 0.0),
        0.15,
        [0.2, 0.8, 1.0, 1.0],
    );
    debug.joint_cone(Vec3::ZERO, Vec3::Y, 0.4, 0.5, [1.0, 1.0, 0.0, 1.0]);
    debug.contact(Vec3::ZERO, Vec3::Y, 0.25, [1.0, 0.5, 0.0, 1.0]);
    debug.set_xray(true);
    debug.line(
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        [1.0, 0.0, 0.0, 1.0],
    );
    debug.axes(Vec3::ZERO, _probe_mat, 0.5);
    assert!(debug.line_count() > 20);
    debug.upload(&device, &queue, list.clip);

    let color_tex = support::target(&device, format, [32, 32]);
    let color_view = color_tex.create_view(&Default::default());
    let depth_tex = device.create_texture(&w::TextureDescriptor {
        label: None,
        size: w::Extent3d {
            width: 32,
            height: 32,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format: w::TextureFormat::Depth32Float,
        usage: w::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&Default::default());
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let _clear = enc.begin_render_pass(&w::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &color_view,
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(w::Color {
                        r: 0.0,
                        g: 0.0,
                        b: 0.0,
                        a: 1.0,
                    }),
                    store: w::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(w::Operations {
                    load: w::LoadOp::Clear(0.95), // reverse-Z very close occluder blocks depth-tested z=0 lines
                    store: w::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
    }
    debug.encode_overlay(&mut enc, &color_view, Some(&depth_view));
    queue.submit([enc.finish()]);
    let px = support::read_pixels(&device, &queue, &color_tex)?;
    let has_red_xray = px
        .as_chunks::<4>()
        .0
        .iter()
        .any(|p| p[0] > 200 && p[1] < 40 && p[3] == 255);
    assert!(
        has_red_xray,
        "expected X-ray red debug line rendered over reverse-Z occluder with alpha=255"
    );
    debug.clear();
    assert_eq!(debug.line_count(), 0);

    #[cfg(feature = "textures")]
    {
        let mut cache = vela::texture::SamplerCache::new();
        let cfg_a = vela::texture::SamplerConfig::default().with_anisotropy(16);
        let cfg_b = vela::texture::SamplerConfig::default().with_anisotropy(4);
        let s1 = cache.get_or_create(&device, cfg_a);
        let s2 = cache.get_or_create(&device, cfg_a);
        let s3 = cache.get_or_create(&device, cfg_b);
        assert_eq!(cache.len(), 2);
        assert_eq!(s1, s2);
        assert_ne!(s1, s3);
    }
    Ok(())
}

#[cfg(all(feature = "hud", feature = "hud-images"))]
#[test]
fn hud_scissor_and_registered_image_render_clipped_atlas_quad() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8Unorm;

    // Create a 2x2 RGBA8 atlas texture: top-left=red, top-right=green, bottom-left=blue, bottom-right=white.
    let atlas = device.create_texture(&w::TextureDescriptor {
        label: Some("hud atlas test"),
        size: w::Extent3d {
            width: 2,
            height: 2,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format,
        usage: w::TextureUsages::TEXTURE_BINDING | w::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let atlas_pixels: [u8; 16] = [
        255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
    ];
    queue.write_texture(
        atlas.as_image_copy(),
        &atlas_pixels,
        w::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(8),
            rows_per_image: Some(2),
        },
        w::Extent3d {
            width: 2,
            height: 2,
            depth_or_array_layers: 1,
        },
    );
    let nearest = device.create_sampler(&w::SamplerDescriptor {
        mag_filter: w::FilterMode::Nearest,
        min_filter: w::FilterMode::Nearest,
        ..Default::default()
    });
    let atlas_view = atlas.create_view(&Default::default());

    let target = device.create_texture(&w::TextureDescriptor {
        label: Some("hud target"),
        size: w::Extent3d {
            width: 32,
            height: 32,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format,
        usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target.create_view(&Default::default());

    let mut hud = vela::hud::Hud::with_depth_format(&device, format, None);
    let tex_id = hud.register_texture(&device, &atlas_view, Some(&nearest));
    hud.begin(32, 32);
    // Clip to center 16x16 [8..24, 8..24] and draw full-screen green sub-rect from atlas (top-right UV [0.5, 0.0, 0.5, 0.5]).
    hud.set_clip(Some([8., 8., 16., 16.]));
    hud.image(
        [0., 0., 32., 32.],
        tex_id,
        [0.5, 0.0, 0.5, 0.5],
        [255, 255, 255, 255],
    );
    hud.set_clip(None);

    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_render_pass(&w::RenderPassDescriptor {
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &target_view,
                resolve_target: None,
                depth_slice: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(w::Color::BLACK),
                    store: w::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        hud.draw_without_depth(&device, &queue, &mut pass);
    }
    queue.submit([enc.finish()]);
    let px = support::read_pixels(&device, &queue, &target)?;
    let pixel = |x: usize, y: usize| -> [u8; 4] {
        let i = (y * 32 + x) * 4;
        [px[i], px[i + 1], px[i + 2], px[i + 3]]
    };
    // Center (16, 16) is inside scissor -> green from atlas top-right!
    assert_eq!(pixel(16, 16), [0, 255, 0, 255]);
    // Corner (2, 2) and (30, 30) are outside scissor -> untouched black!
    assert_eq!(pixel(2, 2), [0, 0, 0, 255]);
    assert_eq!(pixel(30, 30), [0, 0, 0, 255]);

    assert!(hud.update_texture(&device, tex_id, &atlas_view, Some(&nearest)));
    hud.unregister_texture(tex_id);
    Ok(())
}

#[cfg(all(
    feature = "pbr",
    feature = "texture-rgba8",
    feature = "texture-render-target",
    feature = "hud-images"
))]
#[test]
fn renderable_material_arrays_write_unorm_sample_srgb_and_feed_hud_thumbnails() -> Result<()> {
    use vela::texture::{
        Extent3d, MaterialTable, PbrMaterial, RenderableArrayOptions, Texture, TextureError,
        TextureFormat, TextureLayout,
    };

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let layout = TextureLayout {
        size: Extent3d {
            width: 16,
            height: 16,
            depth_or_array_layers: 2,
        },
        format: TextureFormat::Rgba8Unorm,
        mip_count: 2,
    };

    // Base array: Rgba8Unorm render attachment + Rgba8UnormSrgb sampled D2Array view.
    let base = Texture::allocate_renderable(
        &device,
        layout,
        RenderableArrayOptions::default()
            .with_sampled_format(TextureFormat::Rgba8UnormSrgb)
            .with_copy_src(true),
    )?;
    assert_eq!(base.texture.format(), TextureFormat::Rgba8Unorm);
    assert!(base.texture.usage().contains(
        w::TextureUsages::RENDER_ATTACHMENT
            | w::TextureUsages::TEXTURE_BINDING
            | w::TextureUsages::COPY_DST
            | w::TextureUsages::COPY_SRC
    ));

    // Normal & ORM stay linear (default sampled_format = None).
    let normal = Texture::allocate_renderable(&device, layout, RenderableArrayOptions::default())?;
    let orm = Texture::allocate_renderable(&device, layout, RenderableArrayOptions::default())?;

    // Error checks: out-of-range layer/mip, incompatible view format.
    assert!(matches!(
        base.layer_view(2, 0),
        Err(TextureError::InvalidSize)
    ));
    assert!(matches!(
        base.layer_view(0, 2),
        Err(TextureError::InvalidMipCount)
    ));
    assert!(matches!(
        base.layer_view_with_format(0, 0, TextureFormat::Rgba16Float),
        Err(TextureError::UnsupportedFormat(TextureFormat::Rgba16Float))
    ));
    assert!(matches!(
        Texture::allocate_renderable(
            &device,
            layout,
            RenderableArrayOptions::default().with_sampled_format(TextureFormat::Rgba16Float),
        ),
        Err(TextureError::UnsupportedFormat(TextureFormat::Rgba16Float))
    ));

    // Render encoded sRGB bytes directly into layer 1, mip 0 & 1 (matching PNG export bytes).
    let mut enc = device.create_command_encoder(&Default::default());
    for mip in 0..2 {
        let attach = base.layer_view(1, mip)?;
        let _ = enc.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("write procedural base layer"),
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &attach,
                resolve_target: None,
                depth_slice: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(w::Color {
                        r: 128.0 / 255.0,
                        g: 192.0 / 255.0,
                        b: 64.0 / 255.0,
                        a: 1.0,
                    }),
                    store: w::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        let norm_attach = normal.layer_view(1, mip)?;
        let _ = enc.begin_render_pass(&w::RenderPassDescriptor {
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &norm_attach,
                resolve_target: None,
                depth_slice: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(w::Color {
                        r: 0.5,
                        g: 0.5,
                        b: 1.0,
                        a: 1.0,
                    }),
                    store: w::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        let orm_attach = orm.layer_view(1, mip)?;
        let _ = enc.begin_render_pass(&w::RenderPassDescriptor {
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &orm_attach,
                resolve_target: None,
                depth_slice: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(w::Color {
                        r: 1.0,
                        g: 0.5,
                        b: 0.0,
                        a: 1.0,
                    }),
                    store: w::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
    }
    queue.submit([enc.finish()]);

    // 1. MaterialTable validates and binds cleanly (base sampled as sRGB D2Array; normal/ORM linear).
    let mut table = MaterialTable::new(
        base.clone(),
        [PbrMaterial {
            base_map: Some(1),
            normal_map: Some(1),
            orm_map: Some(1),
            ..Default::default()
        }],
    );
    table.normal = Some(normal);
    table.orm = Some(orm);
    table.validate()?;
    let mut renderer =
        gpu::Renderer::with_materials(&device, TextureFormat::Rgba8UnormSrgb, 64, table)?;

    let mut scene = Scene::new();
    let cam = scene
        .add("cam")
        .at(0., 0., 2.5)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(45., 0.1, 20.))
        .id();
    let mut mesh = Mesh::new(Geometry::plane_geometry(2., 2.)?, Material::default());
    mesh.material.color = Vec3::ONE;
    mesh.material_id = Some(0);
    scene.add("quad").with(mesh);
    scene
        .add("sun")
        .at(0., 0., 5.)
        .with(DirectionalLight::new(Vec3::ONE, 2.0));
    scene.update_world();

    let target = support::target(&device, TextureFormat::Rgba8UnormSrgb, [32, 32]);
    let target_view = target.create_view(&Default::default());
    renderer.render(&queue, &mut scene, cam, &target_view)?;
    let pbr_px = support::read_pixels(&device, &queue, &target)?;
    let mid = (16 * 32 + 16) * 4;
    assert!(
        pbr_px[mid + 1] > pbr_px[mid] && pbr_px[mid] > pbr_px[mid + 2],
        "PBR sample should preserve G > R > B channel ordering: {:?}",
        &pbr_px[mid..mid + 4]
    );

    // 2. Feed the exact same base layer directly into Hud thumbnails via D2 sRGB view without readback.
    let thumb_view = base.layer_view_with_format(1, 0, TextureFormat::Rgba8UnormSrgb)?;
    let mut hud = vela::hud::Hud::with_depth_format(&device, TextureFormat::Rgba8UnormSrgb, None);
    let tex_id = hud.register_texture(&device, &thumb_view, None);
    hud.begin(32, 32);
    hud.image(
        [0., 0., 32., 32.],
        tex_id,
        [0., 0., 1., 1.],
        [255, 255, 255, 255],
    );
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_render_pass(&w::RenderPassDescriptor {
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &target_view,
                resolve_target: None,
                depth_slice: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(w::Color::BLACK),
                    store: w::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        hud.draw_without_depth(&device, &queue, &mut pass);
    }
    queue.submit([enc.finish()]);
    let hud_px = support::read_pixels(&device, &queue, &target)?;
    let got = [
        hud_px[mid],
        hud_px[mid + 1],
        hud_px[mid + 2],
        hud_px[mid + 3],
    ];
    for (g, want) in got.into_iter().zip([128u8, 192, 64, 255]) {
        assert!(
            g.abs_diff(want) <= 1,
            "HUD thumbnail sRGB round-trip mismatch: got {got:?}, want [128, 192, 64, 255]"
        );
    }
    Ok(())
}

#[cfg(all(feature = "pbr-parallax", feature = "texture-rgba8"))]
#[test]
fn forward_pbr_parallax_shifts_relief_without_hdr() -> Result<()> {
    use vela::texture::{
        Extent3d, MaterialTable, PbrMaterial, Texture, TextureFormat, TextureLayout, pack_ormh,
    };

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;

    // 16x16 checkerboard base + stepped heightfield in ORM.a (left half elevated, right half recessed).
    let (w_px, h_px) = (16usize, 16usize);
    let mut base = vec![0u8; w_px * h_px * 4];
    let mut ao = vec![255u8; w_px * h_px];
    let mut rough = vec![128u8; w_px * h_px];
    let mut metal = vec![0u8; w_px * h_px];
    let mut height = vec![0u8; w_px * h_px];
    for y in 0..h_px {
        for x in 0..w_px {
            let idx = y * w_px + x;
            let stripe = ((x / 4) & 1) == 0;
            let px = &mut base[idx * 4..idx * 4 + 4];
            px.copy_from_slice(if stripe {
                &[240, 40, 40, 255]
            } else {
                &[40, 40, 240, 255]
            });
            height[idx] = if x < w_px / 2 { 255 } else { 0 };
        }
    }
    let mut ormh = vec![[0u8; 4]; w_px * h_px];
    pack_ormh(&mut ormh, &ao, &rough, &metal, &height)?;
    ao.clear();
    rough.clear();
    metal.clear();

    let base_tex = Texture::upload(
        &device,
        &queue,
        TextureLayout {
            size: Extent3d {
                width: w_px as u32,
                height: h_px as u32,
                depth_or_array_layers: 1,
            },
            format: TextureFormat::Rgba8UnormSrgb,
            mip_count: 1,
        },
        &[&base[..]],
    )?;
    let orm_tex = Texture::upload(
        &device,
        &queue,
        TextureLayout {
            size: Extent3d {
                width: w_px as u32,
                height: h_px as u32,
                depth_or_array_layers: 1,
            },
            format: TextureFormat::Rgba8Unorm,
            mip_count: 1,
        },
        &[ormh.as_flattened()],
    )?;

    let mut table = MaterialTable::new(
        base_tex,
        [PbrMaterial {
            base_map: Some(0),
            orm_map: Some(0),
            ..Default::default()
        }],
    );
    table.orm = Some(orm_tex);

    let format = TextureFormat::Rgba8UnormSrgb;
    let mut renderer = gpu::Renderer::with_materials(&device, format, 64, table)?;

    let mut scene = Scene::new();
    // Grazing camera angle so tangent-space ray shifts UV measurably across height contrast.
    let cam = scene
        .add("cam")
        .at(1.8, 0.2, 1.4)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(45., 0.1, 20.))
        .id();
    let mut mesh = Mesh::new(Geometry::plane_geometry(2., 2.)?, Material::default());
    mesh.material.color = Vec3::ONE;
    mesh.material_id = Some(0);
    scene.add("quad").with(mesh);
    scene
        .add("sun")
        .at(2., 2., 4.)
        .with(DirectionalLight::new(Vec3::ONE, 2.5));
    scene.update_world();

    let target = support::target(&device, format, [48, 48]);
    let view = target.create_view(&Default::default());
    renderer.render(&queue, &mut scene, cam, &view)?;
    let flat = support::read_pixels(&device, &queue, &target)?;

    let updated = renderer.pbr.as_mut().is_some_and(|pbr| {
        pbr.set_material(
            &queue,
            0,
            PbrMaterial {
                base_map: Some(0),
                orm_map: Some(0),
                ..Default::default()
            }
            .with_parallax_scale(0.12),
        )
    });
    assert!(updated);
    renderer.render(&queue, &mut scene, cam, &view)?;
    let relief = support::read_pixels(&device, &queue, &target)?;

    let diff_pixels = flat
        .as_chunks::<4>()
        .0
        .iter()
        .zip(relief.as_chunks::<4>().0)
        .filter(|(a, b)| a[0].abs_diff(b[0]) > 10 || a[2].abs_diff(b[2]) > 10)
        .count();
    assert!(
        diff_pixels > 40,
        "forward PBR parallax should shift pixels vs scale 0.0 (only {diff_pixels} differed)"
    );
    Ok(())
}

#[cfg(all(feature = "pbr-glass", feature = "texture-rgba8"))]
#[test]
fn forward_pbr_glass_preserves_sky_hemisphere_for_tilted_and_rippled_panes() -> Result<()> {
    use vela::texture::{
        AlphaMode, Extent3d, MaterialTable, PbrMaterial, Texture, TextureFormat, TextureLayout,
    };

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;

    let base_tex = Texture::upload(
        &device,
        &queue,
        TextureLayout {
            size: Extent3d {
                width: 2,
                height: 2,
                depth_or_array_layers: 1,
            },
            format: TextureFormat::Rgba8UnormSrgb,
            mip_count: 1,
        },
        &[&[255u8; 16]],
    )?;
    // Normal map layer 0 = flat (+Z), layer 1 = rippled (left half tilts up toward sky, right half tilts down).
    let flat_n = [128u8, 128, 255, 255].repeat(4);
    let ripple_n: Vec<u8> = [
        [128u8, 32, 220, 255], // tilts up (in DirectX +dP/dv convention, low G tilts toward +Y on +Z quad)
        [128u8, 224, 220, 255], // tilts down
        [128u8, 32, 220, 255],
        [128u8, 224, 220, 255],
    ]
    .into_iter()
    .flatten()
    .collect();
    let normal_tex = Texture::upload_per_layer(
        &device,
        &queue,
        TextureLayout {
            size: Extent3d {
                width: 2,
                height: 2,
                depth_or_array_layers: 1,
            },
            format: TextureFormat::Rgba8Unorm,
            mip_count: 1,
        },
        &[&[&flat_n[..]], &[&ripple_n[..]]],
    )?;

    let mut table = MaterialTable::new(
        base_tex,
        [
            PbrMaterial {
                base_map: Some(0),
                alpha: AlphaMode::Blend,
                opacity: 0.05,
                ..Default::default()
            },
            PbrMaterial {
                base_map: Some(0),
                normal_map: Some(0),
                alpha: AlphaMode::Glass,
                opacity: 0.05,
                ..Default::default()
            },
            PbrMaterial {
                base_map: Some(0),
                normal_map: Some(1),
                alpha: AlphaMode::Glass,
                opacity: 0.05,
                ..Default::default()
            },
        ],
    );
    table.normal = Some(normal_tex);

    let format = TextureFormat::Rgba8UnormSrgb;
    let mut renderer = gpu::Renderer::with_materials(&device, format, 64, table)?;

    let render_pane = |renderer: &mut gpu::Renderer, mat_id: u32, pitch: f32| -> Result<Vec<u8>> {
        let mut scene = Scene::new();
        scene.background = Vec3::ZERO;
        let cam = scene
            .add("cam")
            .at(0., 0., 2.4)
            .look_at(Vec3::ZERO)
            .with(Camera::perspective(45., 0.1, 20.))
            .id();
        let mut mesh = Mesh::new(
            Geometry::plane_geometry(1.6, 1.6)?,
            Material {
                color: Vec3::ONE,
                roughness: 0.08,
                metalness: 0.0,
                emissive: Vec3::ZERO,
            },
        );
        mesh.material_id = Some(mat_id);
        let obj = scene.add("pane").with(mesh).id();
        scene.transform_mut(obj)?.rotation = Quat::from_rotation_x(pitch);
        // Sun behind pane (no direct glint) + strong sky vs dark ground hemisphere.
        scene
            .add("sun")
            .at(0., 0., -5.)
            .with(DirectionalLight::new(Vec3::ZERO, 0.0));
        scene.add("hemi").with(HemisphereLight::new(
            Vec3::new(1.5, 1.8, 2.2),
            Vec3::new(0.02, 0.02, 0.02),
            1.0,
        ));
        scene.update_world();

        let target = support::target(&device, format, [32, 32]);
        let view = target.create_view(&Default::default());
        renderer.render(&queue, &mut scene, cam, &view)?;
        support::read_pixels(&device, &queue, &target)
    };

    let center_luma = |px: &[u8]| -> f32 {
        let i = (16 * 32 + 16) * 4;
        f32::from(px[i]) + f32::from(px[i + 1]) + f32::from(px[i + 2])
    };

    // Tilted upward pane (reflects bright sky): Glass >> Blend at low opacity 0.05!
    let blend_up = render_pane(&mut renderer, 0, -0.65)?;
    let glass_up = render_pane(&mut renderer, 1, -0.65)?;
    let glass_down = render_pane(&mut renderer, 1, 0.65)?;
    assert!(
        center_luma(&glass_up) > center_luma(&blend_up) * 1.8,
        "forward Glass must preserve sky reflection vs Blend: glass={} blend={}",
        center_luma(&glass_up),
        center_luma(&blend_up)
    );
    // Tilted upward vent reflects bright sky while downward pane reflects dark ground.
    assert!(
        center_luma(&glass_up) > center_luma(&glass_down) * 2.0,
        "tilted upward vent must reflect brighter sky than downward pane: up={} down={}",
        center_luma(&glass_up),
        center_luma(&glass_down)
    );
    // Rippled normal-mapped pane modulates sky response between left and right halves.
    let rippled = render_pane(&mut renderer, 2, 0.0)?;
    let left_i = (16 * 32 + 12) * 4;
    let right_i = (16 * 32 + 20) * 4;
    let left_luma = f32::from(rippled[left_i])
        + f32::from(rippled[left_i + 1])
        + f32::from(rippled[left_i + 2]);
    let right_luma = f32::from(rippled[right_i])
        + f32::from(rippled[right_i + 1])
        + f32::from(rippled[right_i + 2]);
    assert!(
        (left_luma - right_luma).abs() > 15.0,
        "rippled glass normal map must vary sky reflection across pane: left={left_luma} right={right_luma}"
    );
    Ok(())
}

#[cfg(all(
    feature = "pbr",
    feature = "instance-uv-phase",
    feature = "texture-rgba8"
))]
#[test]
fn forward_pbr_instance_uv_phase_shifts_base_normal_and_orm_in_one_batch() -> Result<()> {
    use vela::texture::{
        Extent3d, MaterialTable, PbrMaterial, SamplerConfig, Texture, TextureFormat, TextureLayout,
    };

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;

    // 2x4 striped base texture: rows 0..2 = bright red, rows 2..4 = bright green.
    // U stays fixed (left column brighter, right column darker) to verify U does not drift when phase.x == 0.
    let mut base_bytes = Vec::with_capacity(2 * 4 * 4);
    for y in 0..4 {
        for x in 0..2 {
            let gain = if x == 0 { 240u8 } else { 140u8 };
            if y < 2 {
                base_bytes.extend_from_slice(&[gain, 20, 20, 255]);
            } else {
                base_bytes.extend_from_slice(&[20, gain, 20, 255]);
            }
        }
    }
    let nearest = SamplerConfig {
        mag_filter: w::FilterMode::Nearest,
        min_filter: w::FilterMode::Nearest,
        mipmap_filter: w::MipmapFilterMode::Nearest,
        anisotropy_clamp: 1,
        ..Default::default()
    };
    let base_tex = Texture::upload_with_sampler(
        &device,
        &queue,
        TextureLayout {
            size: Extent3d {
                width: 2,
                height: 4,
                depth_or_array_layers: 1,
            },
            format: TextureFormat::Rgba8UnormSrgb,
            mip_count: 1,
        },
        &[&base_bytes[..]],
        nearest.create(&device),
    )?;
    let table = MaterialTable::new(
        base_tex,
        [PbrMaterial {
            base_map: Some(0),
            ..Default::default()
        }],
    );

    let format = TextureFormat::Rgba8UnormSrgb;
    let mut renderer = gpu::Renderer::with_materials(&device, format, 64, table)?;

    // Single InstancedMesh batch with 2 side-by-side quads sharing one geometry & material slice:
    // instance 0 has phase (0.0, 0.0) -> samples top red half at center;
    // instance 1 has phase (0.0, 0.5) -> V shifted by 0.5, samples green half while U stays fixed!
    let quad = Geometry::plane_geometry(1.0, 1.0)?.with_uvs(vec![
        [0.25, 0.1],
        [0.75, 0.1],
        [0.75, 0.4],
        [0.25, 0.4],
    ])?;
    let mut inst = InstancedMesh::new(quad, Material::default(), 2);
    inst.mesh.material.color = Vec3::ONE;
    inst.mesh.material_id = Some(0);
    assert!(inst.set_matrix_at(0, Affine3A::from_translation(Vec3::new(-0.7, 0.0, 0.0))));
    assert!(inst.set_matrix_at(1, Affine3A::from_translation(Vec3::new(0.7, 0.0, 0.0))));
    assert!(inst.set_uv_phase_at(0, Vec2::new(0.0, 0.0)));
    assert!(inst.set_uv_phase_at(1, Vec2::new(0.0, 0.5)));
    assert_eq!(inst.effective_uv_phase_at(0), Vec2::new(0.0, 0.0));
    assert_eq!(inst.effective_uv_phase_at(1), Vec2::new(0.0, 0.5));
    assert_eq!(inst.packed_uv_phase_at(0), 0);
    assert_ne!(inst.packed_uv_phase_at(1), 0);

    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    let cam = scene
        .add("cam")
        .at(0., 0., 3.2)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(45., 0.1, 20.))
        .id();
    scene.add("rails").with(inst);
    scene
        .add("sun")
        .at(0., 0., 5.)
        .with(DirectionalLight::new(Vec3::ONE, 2.5));
    scene.update_world();

    let target = support::target(&device, format, [64, 32]);
    let view = target.create_view(&Default::default());
    renderer.render(&queue, &mut scene, cam, &view)?;
    let px = support::read_pixels(&device, &queue, &target)?;

    let left = (16 * 64 + 24) * 4;
    let right = (16 * 64 + 40) * 4;
    // Instance 0 (left) samples red band; Instance 1 (right) samples green band in ONE batch!
    assert!(
        px[left] > px[left + 1] + 40,
        "instance 0 (phase V=0.0) should sample red band: {:?}",
        &px[left..left + 4]
    );
    assert!(
        px[right + 1] > px[right] + 40,
        "instance 1 (phase V=0.5) should sample green band: {:?}",
        &px[right..right + 4]
    );
    Ok(())
}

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

#[cfg(feature = "hud")]
#[test]
fn hud_polyline_renders_diagonal_and_clipped_strokes_in_single_batch() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8Unorm;
    let target = support::target(&device, format, [64, 64]);
    let view = target.create_view(&Default::default());
    let mut hud = vela::hud::Hud::with_depth_format(&device, format, None);
    hud.begin(64, 64);
    // Unclipped diagonal from (4, 4) to (60, 60) with 3px width.
    hud.polyline(
        &[[4.0, 4.0], [32.0, 32.0], [60.0, 60.0]],
        3.0,
        [255, 64, 32, 255],
    );
    // Clipped horizontal stroke restricted to x in [16..48].
    hud.set_clip(Some([16.0, 0.0, 32.0, 64.0]));
    hud.polyline(&[[0.0, 56.0], [64.0, 56.0]], 4.0, [32, 255, 64, 255]);
    hud.set_clip(None);
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("hud polyline test"),
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(w::Color::BLACK),
                    store: w::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        hud.draw_without_depth(&device, &queue, &mut pass);
    }
    queue.submit([encoder.finish()]);
    let px = support::read_pixels(&device, &queue, &target)?;
    let at = |x: usize, y: usize| &px[(y * 64 + x) * 4..][..4];
    // Center of diagonal should be strongly lit red.
    assert!(
        at(32, 32)[0] > 200,
        "diagonal center unlit: {:?}",
        at(32, 32)
    );
    // Far off diagonal should stay black.
    assert_eq!(at(8, 40)[0], 0, "off-diagonal bled: {:?}", at(8, 40));
    // Clipped green stroke lit inside clip (x=32, y=56) and zero outside clip (x=8, y=56).
    assert!(
        at(32, 56)[1] > 200,
        "clipped line inside unlit: {:?}",
        at(32, 56)
    );
    assert_eq!(
        at(8, 56)[1],
        0,
        "clipped line bled outside scissor: {:?}",
        at(8, 56)
    );
    Ok(())
}

#[cfg(all(feature = "textures", feature = "instance-uv-phase"))]
#[test]
fn textured_renderer_supports_per_instance_uv_phase() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    // 4x2 texture: left half (u in 0..0.5) is bright red, right half (u in 0.5..1.0) is bright blue.
    let mut pixels = Vec::with_capacity(4 * 2 * 4);
    for _y in 0..2 {
        for x in 0..4 {
            if x < 2 {
                pixels.extend_from_slice(&[255, 16, 16, 255]);
            } else {
                pixels.extend_from_slice(&[16, 16, 255, 255]);
            }
        }
    }
    let tex = vela::texture::Texture::upload(
        &device,
        &queue,
        vela::texture::TextureLayout {
            size: w::Extent3d {
                width: 4,
                height: 2,
                depth_or_array_layers: 1,
            },
            format: w::TextureFormat::Rgba8UnormSrgb,
            mip_count: 1,
        },
        &[&pixels],
    )?;
    let mut renderer = gpu::Renderer::with_textures(&device, format, 1, tex);
    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    scene
        .add("amb")
        .with(HemisphereLight::new(Vec3::ONE, Vec3::ONE, 1.0));
    let cam = scene
        .add("cam")
        .at(0.0, 0.0, 5.0)
        .with(Camera::orthographic(4.0, 0.1, 20.0))
        .id();
    // Quad with U in [0.1, 0.4] (samples left/red half when phase=0, right/blue half when phase.x=0.5).
    let quad = Geometry::plane_geometry(1.5, 1.5)?.with_uvs(vec![
        [0.1, 0.25],
        [0.4, 0.25],
        [0.4, 0.75],
        [0.1, 0.75],
    ])?;
    let mut inst = InstancedMesh::new(quad, Vec3::ONE, 2);
    inst.mesh = inst.mesh.with_base_map(0);
    inst.transforms[0] = Affine3A::from_translation(Vec3::new(-1.0, 0.0, 0.0));
    inst.transforms[1] = Affine3A::from_translation(Vec3::new(1.0, 0.0, 0.0));
    inst.set_uv_phase_at(0, Vec2::new(0.0, 0.0));
    inst.set_uv_phase_at(1, Vec2::new(0.5, 0.0));
    scene.add("boards").with(inst);

    let target = support::target(&device, format, [64, 64]);
    let view = target.create_view(&Default::default());
    renderer.render(&queue, &mut scene, cam, &view)?;
    let px = support::read_pixels(&device, &queue, &target)?;
    let at = |x: usize, y: usize| &px[(y * 64 + x) * 4..][..4];
    let left = at(16, 32);
    let right = at(48, 32);
    assert!(
        left[0] > 180 && left[2] < 80,
        "left instance (phase 0.0) should be red: {left:?}"
    );
    assert!(
        right[2] > 180 && right[0] < 80,
        "right instance (phase 0.5) should be blue: {right:?}"
    );
    Ok(())
}

#[cfg(feature = "forward-ao")]
#[test]
fn forward_ao_darkens_orthographic_crease_and_preserves_background() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let mut scene = Scene::new();
    scene.background = Vec3::new(0.2, 0.4, 0.6);
    scene
        .add("amb")
        .with(HemisphereLight::new(Vec3::ONE, Vec3::ONE, 0.8));
    scene
        .add("sun")
        .at(4.0, 6.0, 4.0)
        .with(DirectionalLight::new(Vec3::ONE, 0.6).with_shadows(false));
    let cam = scene
        .add("cam")
        .at(0.0, 3.0, 5.0)
        .look_at(Vec3::ZERO)
        .with(Camera::orthographic(4.0, 0.1, 20.0))
        .id();
    // Floor + vertical back wall forming a sharp crease along z = 0, y = 0.
    scene.add("floor").at(0.0, -0.5, 0.5).with(Mesh::new(
        Geometry::box_geometry(3.0, 1.0, 2.0)?,
        Vec3::splat(0.85),
    ));
    scene.add("wall").at(0.0, 0.75, -0.5).with(Mesh::new(
        Geometry::box_geometry(3.0, 2.0, 1.0)?,
        Vec3::splat(0.85),
    ));

    let target = support::target(&device, format, [64, 64]);
    let view = target.create_view(&Default::default());
    let mut renderer = gpu::Renderer::new(&device, format, 1);
    renderer.render(&queue, &mut scene, cam, &view)?;
    let base_px = support::read_pixels(&device, &queue, &target)?;

    renderer.set_forward_ao(Some(gpu::forward_ao::ForwardAoOptions {
        radius: 0.35,
        strength: 0.9,
        contact_strength: 0.6,
        ..Default::default()
    }));
    renderer.render(&queue, &mut scene, cam, &view)?;
    let ao_px = support::read_pixels(&device, &queue, &target)?;

    // Background corner pixel must remain identical (depth == 0.0 bypasses AO).
    assert_eq!(
        &base_px[0..4],
        &ao_px[0..4],
        "background pixel should not be darkened by forward AO"
    );
    // Crease near center should darken measurably with AO enabled.
    let mut darkened = 0usize;
    for y in 20..44 {
        for x in 20..44 {
            let idx = (y * 64 + x) * 4;
            if ao_px[idx] + 3 < base_px[idx] {
                darkened += 1;
            }
        }
    }
    assert!(
        darkened >= 16,
        "expected orthographic crease pixels to darken with forward AO (darkened={darkened})"
    );
    Ok(())
}

#[test]
fn opaque_and_post_opaque_hooks_with_depth_equal_pipeline() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    scene
        .add("amb")
        .with(HemisphereLight::new(Vec3::ONE, Vec3::ONE, 1.0));
    let cam = scene
        .add("cam")
        .at(0.0, 0.0, 5.0)
        .with(Camera::orthographic(4.0, 0.1, 20.0))
        .id();
    scene.add("box").at(0.0, 0.0, 0.0).with(Mesh::new(
        Geometry::box_geometry(2.0, 2.0, 0.2)?,
        Vec3::new(0.2, 0.2, 0.2),
    ));

    // Build a depth-Equal additive pipeline using ScenePipelineSpec.
    let shader = device.create_shader_module(w::ShaderModuleDescriptor {
        label: Some("depth equal test"),
        source: w::ShaderSource::Wgsl(gpu::SHADER.into()),
    });
    let eq_pipe = gpu::scene_pipeline_with(
        &device,
        &shader,
        gpu::ScenePipelineSpec {
            format: Some(format),
            textured: false,
            layout: None,
            blend: Some(w::BlendState {
                color: w::BlendComponent {
                    src_factor: w::BlendFactor::One,
                    dst_factor: w::BlendFactor::One,
                    operation: w::BlendOperation::Add,
                },
                alpha: w::BlendComponent::OVER,
            }),
            vertex_options: vela::shader::FAST_PIPELINE_OPTIONS,
            fragment_options: vela::shader::FAST_PIPELINE_OPTIONS,
            depth_compare: Some(w::CompareFunction::Equal),
            depth_write: Some(false),
        },
    );
    let mut renderer = gpu::Renderer::new(&device, format, 1);
    let target = support::target(&device, format, [64, 64]);
    let view = target.create_view(&Default::default());

    renderer.render(&queue, &mut scene, cam, &view)?;
    let base_px = support::read_pixels(&device, &queue, &target)?;

    let mut hook_called = false;
    renderer.render_with_opaque_hook(&queue, &mut scene, cam, &view, |pass, ctx| {
        hook_called = true;
        let gpu_scene = gpu::lock_scene(ctx.scene_gpu);
        let group = device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("eq group"),
            layout: &eq_pipe.get_bind_group_layout(0),
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: ctx.uniform.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: w::BindingResource::TextureView(ctx.shadow_map),
                },
                w::BindGroupEntry {
                    binding: 2,
                    resource: w::BindingResource::Sampler(ctx.shadow_sampler),
                },
                w::BindGroupEntry {
                    binding: 3,
                    resource: gpu_scene.instances.buffer.as_entire_binding(),
                },
            ],
        });
        pass.set_pipeline(&eq_pipe);
        pass.set_bind_group(0, &group, &[]);
        ctx.color.draw(pass, &gpu_scene.pool);
    })?;
    assert!(hook_called);
    let hooked_px = support::read_pixels(&device, &queue, &target)?;
    let center = (32 * 64 + 32) * 4;
    assert!(
        hooked_px[center] > base_px[center] + 10,
        "depth-Equal additive opaque hook should brighten box center: base={:?} hooked={:?}",
        &base_px[center..center + 4],
        &hooked_px[center..center + 4]
    );
    assert_eq!(
        &hooked_px[0..4],
        &[0, 0, 0, 255],
        "background must stay untouched"
    );

    // Also verify post_opaque_hook receives retained read-only depth view and encoder.
    let mut post_called = false;
    renderer.render_with_post_opaque_hook(&queue, &mut scene, cam, &view, |_encoder, ctx| {
        post_called = true;
        assert_eq!(ctx.target_size, [64, 64]);
        let _depth: &w::TextureView = ctx.depth;
    })?;
    assert!(post_called);
    assert!(renderer.depth_view().is_some());
    Ok(())
}

#[test]
fn forward_shadow_cache_reuses_on_camera_orbit_and_invalidates_on_edits() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    scene
        .add("amb")
        .with(HemisphereLight::new(Vec3::ONE, Vec3::ONE, 0.15));
    let sun = scene
        .add("sun")
        .at(2.0, 5.0, 2.0)
        .with(DirectionalLight::new(Vec3::ONE, 1.0).with_shadows(true))
        .id();
    let cam = scene
        .add("cam")
        .at(0.0, 4.0, 6.0)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(50.0, 0.1, 50.0))
        .id();
    scene.add("ground").at(0.0, -0.5, 0.0).with(Mesh::new(
        Geometry::box_geometry(8.0, 1.0, 8.0)?,
        Vec3::splat(0.8),
    ));
    let pillar = scene
        .add("pillar")
        .at(0.0, 1.0, 0.0)
        .with(Mesh::new(
            Geometry::box_geometry(1.0, 2.0, 1.0)?,
            Vec3::splat(0.8),
        ))
        .id();

    let mut renderer = gpu::Renderer::new(&device, format, 128);
    renderer.set_shadow_cache(true);
    let target = support::target(&device, format, [64, 64]);
    let view = target.create_view(&Default::default());

    // Frame 1: cold miss renders shadow map.
    renderer.render(&queue, &mut scene, cam, &view)?;
    assert_eq!(renderer.shadow_cache().misses, 1);
    assert_eq!(renderer.shadow_cache().hits, 0);
    assert!(renderer.shadows);

    // Frames 2 & 3: camera-only orbit -> cache hits (zero shadow rebuilds).
    scene.transform_mut(cam)?.position = Vec3::new(2.0, 4.0, 6.0);
    renderer.render(&queue, &mut scene, cam, &view)?;
    scene.transform_mut(cam)?.position = Vec3::new(-2.0, 4.0, 6.0);
    renderer.render(&queue, &mut scene, cam, &view)?;
    assert_eq!(renderer.shadow_cache().misses, 1);
    assert_eq!(renderer.shadow_cache().hits, 2);

    // Moving a caster automatically invalidates via caster_version.
    scene.transform_mut(pillar)?.position = Vec3::new(1.5, 1.0, 0.0);
    renderer.render(&queue, &mut scene, cam, &view)?;
    assert_eq!(renderer.shadow_cache().misses, 2);

    // Explicit caster_revision bump invalidates.
    renderer.set_shadow_caster_revision(1);
    renderer.render(&queue, &mut scene, cam, &view)?;
    assert_eq!(renderer.shadow_cache().misses, 3);

    // Rotating the directional light invalidates via light VP matrix comparison.
    scene.transform_mut(sun)?.position = Vec3::new(-4.0, 5.0, 2.0);
    renderer.render(&queue, &mut scene, cam, &view)?;
    assert_eq!(renderer.shadow_cache().misses, 4);
    Ok(())
}

#[cfg(feature = "pbr")]
#[test]
fn pbr_prewarmed_pipelines_and_per_instance_material_ids() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;

    // Prewarm pipelines BEFORE allocating any texture arrays or MaterialTable.
    let prewarmed = gpu::pbr::PbrPipelines::new(&device, format, false).with_blend(&device);
    assert!(prewarmed.blend.is_some());

    // 3 solid-color layers: 0=red, 1=green, 2=blue.
    let layer_px = |c: [u8; 4]| [c; 4].as_flattened().to_vec();
    let mut mip0 = Vec::with_capacity(3 * 4 * 4);
    mip0.extend_from_slice(&layer_px([255, 24, 24, 255]));
    mip0.extend_from_slice(&layer_px([24, 255, 24, 255]));
    mip0.extend_from_slice(&layer_px([24, 48, 255, 255]));
    let base = vela::texture::Texture::upload(
        &device,
        &queue,
        vela::texture::TextureLayout {
            size: w::Extent3d {
                width: 2,
                height: 2,
                depth_or_array_layers: 3,
            },
            format: w::TextureFormat::Rgba8UnormSrgb,
            mip_count: 1,
        },
        &[&mip0],
    )?;
    let table = vela::texture::MaterialTable::new(
        base,
        vec![
            vela::texture::PbrMaterial {
                base_map: Some(0),
                ..Default::default()
            },
            vela::texture::PbrMaterial {
                base_map: Some(1),
                ..Default::default()
            },
            vela::texture::PbrMaterial {
                base_map: Some(2),
                alpha: vela::texture::AlphaMode::Blend,
                opacity: 0.9,
                ..Default::default()
            },
        ],
    );
    let mut renderer = gpu::Renderer::with_materials_and_pipelines(
        &device,
        1,
        table,
        &prewarmed,
        gpu::GpuScene::shared(&device),
    )?;

    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    scene
        .add("hemi")
        .with(HemisphereLight::new(Vec3::ONE, Vec3::ONE, 1.0));
    let cam = scene
        .add("cam")
        .at(0.0, 0.0, 5.0)
        .with(Camera::orthographic(6.0, 0.1, 20.0))
        .id();
    let quad = Geometry::plane_geometry(1.4, 1.4)?.with_uvs(vec![
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
    ])?;
    let mut inst = InstancedMesh::new(quad, Vec3::ONE, 3);
    inst.mesh = inst.mesh.with_material_id(0);
    inst.transforms[0] = Affine3A::from_translation(Vec3::new(-2.0, 0.0, 0.0));
    inst.transforms[1] = Affine3A::from_translation(Vec3::new(0.0, 0.0, 0.0));
    inst.transforms[2] = Affine3A::from_translation(Vec3::new(2.0, 0.0, 0.0));
    // Instance 0 inherits mat 0 (red); instance 1 overrides to mat 1 (green); instance 2 overrides to mat 2 (blue blended).
    inst.set_material_id_at(1, 1);
    inst.set_material_id_at(2, 2);
    scene.add("trio").with(inst);

    let target = support::target(&device, format, [96, 64]);
    let view = target.create_view(&Default::default());
    renderer.render(&queue, &mut scene, cam, &view)?;
    let px = support::read_pixels(&device, &queue, &target)?;
    let at = |x: usize, y: usize| &px[(y * 96 + x) * 4..][..4];
    let left = at(27, 32);
    let mid = at(48, 32);
    let right = at(69, 32);
    assert!(
        left[0] > 160 && left[1] < 80,
        "instance 0 should be red: {left:?}"
    );
    assert!(
        mid[1] > 160 && mid[0] < 80,
        "instance 1 should be green: {mid:?}"
    );
    assert!(
        right[2] > 150 && right[0] < 80,
        "instance 2 (blended override) should be blue: {right:?}"
    );
    Ok(())
}

#[cfg(feature = "texture-mip-gen")]
#[test]
fn gpu_mip_gen_dirty_layer_srgb_normal_and_orm_r4_on_odd_dimensions() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;

    // 5x5 odd dimensions, 3 mips (5x5 -> 2x2 -> 1x1), 2 array layers.
    let layout = vela::texture::TextureLayout {
        size: w::Extent3d {
            width: 5,
            height: 5,
            depth_or_array_layers: 2,
        },
        format: w::TextureFormat::Rgba8Unorm,
        mip_count: 3,
    };
    let opts = vela::texture::RenderableArrayOptions::default().with_copy_src(true);
    let srgb_tex = vela::texture::Texture::allocate_renderable(&device, layout, opts)?;
    let norm_tex = vela::texture::Texture::allocate_renderable(&device, layout, opts)?;
    let orm_tex = vela::texture::Texture::allocate_renderable(&device, layout, opts)?;

    // Upload layer 0 mip 0 for all three textures:
    // - sRGB: alternating black (0) and white (255) -> linear avg ~0.5 -> sRGB ~188 (not 128!)
    // - Normal: tilted normals (+X/+Z and -X/+Z) -> average points straight +Z (128, 128, 255)
    // - ORM: alternating roughness 26 (~0.10) and 230 (~0.90) -> r^4 avg ~0.76 (~194, >> naive 128)
    let mut srgb_l0 = Vec::with_capacity(25 * 4);
    let mut norm_l0 = Vec::with_capacity(25 * 4);
    let mut orm_l0 = Vec::with_capacity(25 * 4);
    for i in 0..25 {
        let hi = (i & 1) == 0;
        let v = if hi { 255u8 } else { 0u8 };
        srgb_l0.extend_from_slice(&[v, v, v, 255]);
        let nx = if hi { 218u8 } else { 38u8 }; // symmetric around 128
        norm_l0.extend_from_slice(&[nx, 128, 218, 255]);
        let rough = if hi { 230u8 } else { 26u8 };
        orm_l0.extend_from_slice(&[200, rough, 50, 128]);
    }
    let write_l0 = |tex: &vela::texture::Texture, data: &[u8]| {
        queue.write_texture(
            w::TexelCopyTextureInfo {
                texture: &tex.texture,
                mip_level: 0,
                origin: w::Origin3d { x: 0, y: 0, z: 0 },
                aspect: w::TextureAspect::All,
            },
            data,
            w::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(5 * 4),
                rows_per_image: Some(5),
            },
            w::Extent3d {
                width: 5,
                height: 5,
                depth_or_array_layers: 1,
            },
        );
    };
    write_l0(&srgb_tex, &srgb_l0);
    write_l0(&norm_tex, &norm_l0);
    write_l0(&orm_tex, &orm_l0);

    // Encode ALL three textures' dirty layer 0 into ONE CommandEncoder (no mid-submit, no uniform clobber).
    let mut mip_gen = gpu::mip_gen::MipGenerator::new(&device);
    let mut enc = device.create_command_encoder(&Default::default());
    mip_gen.generate_layer(
        &device,
        &mut enc,
        &srgb_tex,
        0,
        gpu::mip_gen::MipFilter::SrgbBase,
    )?;
    mip_gen.generate_layer(
        &device,
        &mut enc,
        &norm_tex,
        0,
        gpu::mip_gen::MipFilter::Normal,
    )?;
    mip_gen.generate_layer(
        &device,
        &mut enc,
        &orm_tex,
        0,
        gpu::mip_gen::MipFilter::LinearOrm {
            preserve_roughness: true,
        },
    )?;

    // Readback 1x1 mip 2 of layer 0 (and layer 1 to verify untouched) via staging buffer.
    let read_mip2 =
        |tex: &vela::texture::Texture, layer: u32, enc: &mut w::CommandEncoder| -> w::Buffer {
            let buf = device.create_buffer(&w::BufferDescriptor {
                label: Some("mip2 read"),
                size: 256,
                usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            enc.copy_texture_to_buffer(
                w::TexelCopyTextureInfo {
                    texture: &tex.texture,
                    mip_level: 2,
                    origin: w::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
                    aspect: w::TextureAspect::All,
                },
                w::TexelCopyBufferInfo {
                    buffer: &buf,
                    layout: w::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(256),
                        rows_per_image: Some(1),
                    },
                },
                w::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            buf
        };
    let b_srgb0 = read_mip2(&srgb_tex, 0, &mut enc);
    let b_srgb1 = read_mip2(&srgb_tex, 1, &mut enc);
    let b_norm0 = read_mip2(&norm_tex, 0, &mut enc);
    let b_orm0 = read_mip2(&orm_tex, 0, &mut enc);
    queue.submit([enc.finish()]);

    let map4 = |buf: &w::Buffer| -> Result<[u8; 4]> {
        let slice = buf.slice(0..4);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(w::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(w::PollType::wait_indefinitely());
        rx.recv()??;
        let view = slice.get_mapped_range()?;
        let px = [view[0], view[1], view[2], view[3]];
        drop(view);
        buf.unmap();
        Ok(px)
    };
    let srgb0 = map4(&b_srgb0)?;
    let srgb1 = map4(&b_srgb1)?;
    let norm0 = map4(&b_norm0)?;
    let orm0 = map4(&b_orm0)?;

    // sRGB linear-averaged 50% black/white -> ~188 (certainly > 170 and < 210, not naive 128).
    assert!(
        srgb0[0] > 170 && srgb0[0] < 210,
        "sRGB mip2 should be gamma-correct ~188: {srgb0:?}"
    );
    // Layer 1 was never marked dirty and must remain zero.
    assert_eq!(
        srgb1,
        [0, 0, 0, 0],
        "untouched layer 1 should stay zero: {srgb1:?}"
    );
    // Normal map mip2 must be renormalized close to +Z (128, 128, 255).
    assert!(
        (i32::from(norm0[0]) - 128).abs() <= 15 && norm0[2] > 245,
        "normal mip2 should renormalize to +Z: {norm0:?}"
    );
    // ORM mip2 roughness must reflect r^4 energy preservation (~194, well above linear 128).
    assert!(
        orm0[1] > 175 && orm0[1] < 215,
        "ORM r^4 roughness should preserve specular spread (~194): {orm0:?}"
    );
    assert!((i32::from(orm0[0]) - 200).abs() <= 2 && (i32::from(orm0[2]) - 50).abs() <= 2);
    Ok(())
}

#[cfg(all(feature = "pbr-glass", feature = "pbr-hooks"))]
#[test]
fn pbr_glass_backlit_diffuse_transmission_and_forward_pbr_hooks() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;

    // 1. Back-lit diffuse transmission on AlphaMode::Glass (lit from behind, occluded by blocker).
    let white = [255u8; 16];
    let base = vela::texture::Texture::upload(
        &device,
        &queue,
        vela::texture::TextureLayout {
            size: w::Extent3d {
                width: 2,
                height: 2,
                depth_or_array_layers: 1,
            },
            format: w::TextureFormat::Rgba8UnormSrgb,
            mip_count: 1,
        },
        &[&white],
    )?;
    let table = vela::texture::MaterialTable::new(
        base.clone(),
        vec![
            vela::texture::PbrMaterial {
                base_map: Some(0),
                alpha: vela::texture::AlphaMode::Glass,
                opacity: 0.15,
                ..Default::default()
            },
            vela::texture::PbrMaterial {
                base_map: Some(0),
                alpha: vela::texture::AlphaMode::Glass,
                opacity: 0.15,
                ..Default::default()
            }
            .with_diffuse_transmission([1.0, 0.5, 0.1]),
            vela::texture::PbrMaterial {
                base_map: Some(0),
                alpha: vela::texture::AlphaMode::Opaque,
                ..Default::default()
            },
        ],
    );
    let mut renderer = gpu::Renderer::with_materials(&device, format, 128, table)?;
    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    scene
        .add("hemi")
        .with(HemisphereLight::new(Vec3::ZERO, Vec3::ZERO, 0.0));
    // Sun behind the glass pane (at -Z shining toward +Z), camera at +Z looking toward -Z.
    scene
        .add("sun")
        .at(0.0, 0.0, -10.0)
        .with(DirectionalLight::new(Vec3::ONE, 2.5).with_shadows(true));
    let cam = scene
        .add("cam")
        .at(0.0, 0.0, 5.0)
        .with(Camera::orthographic(4.0, 0.1, 20.0))
        .id();
    let pane = Geometry::plane_geometry(1.5, 1.5)?.with_uvs(vec![
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
    ])?;
    // Left pane: plain Glass (diffuse_transmission=0). Right pane: frosted amber diffuse transmission.
    scene
        .add("plain_glass")
        .at(-1.0, 0.0, 0.0)
        .with(Mesh::new(pane.clone(), Vec3::ONE).with_material_id(0));
    scene
        .add("frosted_glass")
        .at(1.0, 0.0, 0.0)
        .with(Mesh::new(pane.clone(), Vec3::ONE).with_material_id(1));

    let target = support::target(&device, format, [64, 64]);
    let view = target.create_view(&Default::default());
    renderer.render(&queue, &mut scene, cam, &view)?;
    let px = support::read_pixels(&device, &queue, &target)?;
    let at = |x: usize, y: usize| &px[(y * 64 + x) * 4..][..4];
    let left_plain = at(16, 32);
    let right_frosted = at(48, 32);
    assert!(
        right_frosted[0] > left_plain[0] + 60 && right_frosted[0] > right_frosted[2] + 40,
        "backlit frosted glass should glow warm amber compared to plain glass: plain={left_plain:?} frosted={right_frosted:?}"
    );
    // Place an opaque blocker behind the frosted glass on the sun entrance side -> backlit glow drops.
    scene
        .add("blocker")
        .at(1.0, 0.0, -2.0)
        .with(Mesh::new(Geometry::box_geometry(2.0, 2.0, 0.5)?, Vec3::ONE).with_material_id(2));
    renderer.render(&queue, &mut scene, cam, &view)?;
    let px_occ = support::read_pixels(&device, &queue, &target)?;
    let right_occluded = &px_occ[(32 * 64 + 48) * 4..][..4];
    assert!(
        right_occluded[0] + 40 < right_frosted[0],
        "entrance-side blocker should shadow backlit frosted glass: lit={right_frosted:?} occluded={right_occluded:?}"
    );

    // 2. Forward PBR hooks: both `app_forward_surface` (material-ID emission/grime) and
    //    `app_directional_transmittance` (RGB amber tint via @group(2) uniform).
    let hook_glsl = r#"
layout(std140, set = 2, binding = 0) uniform HookCfg {
    vec4 sun_tint;
    vec4 glow_add;
} hook_cfg;

void app_forward_surface(inout ForwardSurface s) {
    if (s.material_id == 2u && s.world_pos.x < 0.0) {
        s.emission += hook_cfg.glow_add.rgb;
    }
}

vec3 app_directional_transmittance(vec3 world_pos, vec3 normal, vec3 light_dir, float scalar_vis) {
    return hook_cfg.sun_tint.rgb;
}
"#;
    let app_bindings = [vela::shader::BindingSpec {
        group: gpu::pbr::HOOK_APP_GROUP,
        binding: 0,
        name: "hook_cfg".into(),
        visibility: vela::shader::StageMask::FRAGMENT,
        kind: vela::shader::BindingKind::Uniform {
            size_bytes: Some(32),
            dynamic_offset: false,
            min_binding_size: None,
        },
    }];
    let compiled = gpu::pbr::compile_forward_pbr_hooks(gpu::pbr::ForwardPbrHookSpec {
        glsl: hook_glsl,
        surface_hook: true,
        transmittance_hook: true,
        app_bindings: &app_bindings,
    })?;
    let (hook_pipes, app_layout) =
        gpu::pbr::PbrPipelines::with_hooks(&device, format, false, &compiled);
    let app_layout = app_layout.ok_or_else(|| anyhow::anyhow!("expected group 2 layout"))?;
    let cfg_data: [[f32; 4]; 2] = [
        [1.0, 0.25, 0.05, 1.0], // warm amber directional transmittance
        [0.0, 0.0, 0.8, 0.0],   // blue surface-hook emission on x < 0
    ];
    let cfg_buf = device.create_buffer(&w::BufferDescriptor {
        label: Some("hook cfg"),
        size: 32,
        usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&cfg_buf, 0, bytemuck::cast_slice(&cfg_data));
    let app_group = device.create_bind_group(&w::BindGroupDescriptor {
        label: Some("hook group"),
        layout: &app_layout,
        entries: &[w::BindGroupEntry {
            binding: 0,
            resource: cfg_buf.as_entire_binding(),
        }],
    });
    let table2 = vela::texture::MaterialTable::new(
        base,
        vec![
            vela::texture::PbrMaterial::default(),
            vela::texture::PbrMaterial::default(),
            vela::texture::PbrMaterial {
                base_map: Some(0),
                ..Default::default()
            },
        ],
    );
    let mut hook_renderer = gpu::Renderer::with_materials_and_pipelines(
        &device,
        1,
        table2,
        &hook_pipes,
        gpu::GpuScene::shared(&device),
    )?;
    hook_renderer.set_pbr_app_bind_group(Some(app_group));

    let mut scene2 = Scene::new();
    scene2.background = Vec3::ZERO;
    scene2
        .add("hemi")
        .with(HemisphereLight::new(Vec3::ZERO, Vec3::ZERO, 0.0));
    scene2
        .add("sun")
        .at(0.0, 0.0, 10.0)
        .with(DirectionalLight::new(Vec3::ONE, 2.5).with_shadows(false));
    let cam2 = scene2
        .add("cam")
        .at(0.0, 0.0, 5.0)
        .with(Camera::orthographic(4.0, 0.1, 20.0))
        .id();
    let wall = Geometry::plane_geometry(3.5, 2.0)?.with_uvs(vec![
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
    ])?;
    scene2
        .add("wall")
        .at(0.0, 0.0, 0.0)
        .with(Mesh::new(wall, Vec3::ONE).with_material_id(2));
    hook_renderer.render(&queue, &mut scene2, cam2, &view)?;
    let px2 = support::read_pixels(&device, &queue, &target)?;
    let at2 = |x: usize, y: usize| &px2[(y * 64 + x) * 4..][..4];
    let right_side = at2(48, 32); // x > 0: only amber directional transmittance
    let left_side = at2(16, 32); // x < 0: amber sun + blue surface-hook emission
    assert!(
        right_side[0] > 140 && right_side[0] > right_side[2] + 80,
        "transmittance hook should tint direct sun warm amber: {right_side:?}"
    );
    assert!(
        left_side[2] > right_side[2] + 80,
        "surface hook should inject blue emission on x < 0: left={left_side:?} right={right_side:?}"
    );
    Ok(())
}
