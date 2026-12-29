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
