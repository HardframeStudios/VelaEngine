#![cfg(feature = "clustered-lights")]
use vela::{
    glam::{Affine3A, Vec3},
    lighting::cluster::{
        LightGridConfig, LocalLight, depth_from_z_slice, evaluate_local_attenuation,
        z_slice_from_depth,
    },
};

#[test]
fn decay_is_independent_of_camera_and_range_window() {
    for decay in [0., 1., 2., 2.001, 3.] {
        for light in [
            LocalLight::point(Vec3::ONE, 10.),
            LocalLight::spot(Vec3::ONE, 10., 0.3, 0.6),
        ] {
            let light = light.with_decay(decay);
            let packed = light.pack_gpu(Vec3::ZERO, Vec3::NEG_Y, Affine3A::IDENTITY);
            assert_eq!(packed.attenuation[0], decay);
            let moved =
                light.pack_gpu(Vec3::ZERO, Vec3::NEG_Y, Affine3A::from_translation(Vec3::Y));
            assert_eq!(packed.attenuation, moved.attenuation);
            for d in [0.1f32, 0.5, 1., 2., 4., 8., 10.] {
                let expected = (1. - (d / 10.).powi(4)).powi(2) / d.powf(decay).max(0.01);
                let actual =
                    evaluate_local_attenuation(&light, Vec3::ZERO, Vec3::NEG_Y, Vec3::NEG_Y * d).1;
                assert!((actual - expected).abs() <= 2e-6 * expected.max(1.));
            }
        }
    }
}

#[test]
fn even_extreme_log_grids_start_at_camera_near() {
    for (z_slices, log_z_scale) in [(64, 0.5), (32, 4.), (1, 0.01)] {
        let grid = LightGridConfig {
            z_slices,
            log_z_scale,
            ..Default::default()
        };
        let p = grid.z_params_for_camera(0.055, 2000.);
        assert!(p.is_finite());
        assert!((depth_from_z_slice(p, 0.) - 0.055).abs() < 1e-4);
        assert_eq!(z_slice_from_depth(p, 0.055, z_slices), 0);
        for z in 0..z_slices {
            let d = depth_from_z_slice(p, z as f32 + 0.5);
            assert_eq!(z_slice_from_depth(p, d, z_slices), z);
        }
        assert!((depth_from_z_slice(p, z_slices as f32) - 800.).abs() < 0.001);
    }
}

#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
#[test]
fn grid_keeps_brightest_lights_even_past_shared_capacity() -> anyhow::Result<()> {
    use vela::{gpu::wgpu as w, lighting::gpu_layouts::*};
    let Some(lease) = crate::support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let layout = create_grid_bgl(&device);
    let shader = device.create_shader_module(w::ShaderModuleDescriptor {
        label: None,
        source: w::ShaderSource::Wgsl(LIGHT_GRID_SHADER.into()),
    });
    let pipeline =
        create_compute_pipeline(&device, "grid", &layout, &shader, "light_grid_injection_cs");
    let buf = |size, usage| {
        device.create_buffer(&w::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let storage = w::BufferUsages::STORAGE | w::BufferUsages::COPY_SRC | w::BufferUsages::COPY_DST;
    let uniform = buf(128, w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST);
    let lights = buf(300 * 64, storage);
    let headers = buf(4 * 8, storage);
    let indices = buf(16, storage);
    let allocator = buf(16, storage);
    let dst = buf(48, w::BufferUsages::MAP_READ | w::BufferUsages::COPY_DST);
    let group = build_grid_bg(
        &device, &layout, &uniform, &lights, &headers, &indices, &allocator,
    );
    // Translation puts the lights in the right column at positive view depth 3.
    let records: Vec<_> = (1..=300)
        .map(|i| {
            LocalLight::point(Vec3::splat(i as f32), 0.2).pack_gpu(
                Vec3::new(0., 0., -3.),
                Vec3::Y,
                Affine3A::IDENTITY,
            )
        })
        .collect();
    queue.write_buffer(&lights, 0, bytemuck::cast_slice(&records));
    for (count, ortho) in [(3u32, 0.), (128, 0.), (300, 1.)] {
        let params = GridUniform {
            view_rot_x: [1., 0., 0., 0.5],
            view_rot_y: [0., 1., 0., 0.],
            view_rot_z: [0., 0., 1., 0.],
            proj_params: [1., 1., 1., 5.],
            viewport: [64., 32., 1. / 64., 1. / 32.],
            z_params: [1., 0., 1., ortho],
            grid_dims: [2, 1, 2, 5],
            counts: [count, 2, 4, 0],
        };
        queue.write_buffer(&uniform, 0, bytemuck::bytes_of(&params));
        let mut enc = device.create_command_encoder(&Default::default());
        enc.clear_buffer(&allocator, 0, None);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(2, 1, 1);
        }
        enc.copy_buffer_to_buffer(&headers, 0, &dst, 0, 32);
        enc.copy_buffer_to_buffer(&indices, 0, &dst, 32, 16);
        let bytes = crate::support::read_buffer(&device, &queue, enc, &dst)?;
        let data: &[u32] = bytemuck::cast_slice(&bytes);
        assert_eq!(&data[..8], &[0, 0, 0, 0, 0, 0, 2, 0]);
        let mut best = [data[8], data[9]];
        best.sort_unstable();
        assert_eq!(best, [count - 2, count - 1]);
    }
    Ok(())
}

#[cfg(all(feature = "gpu", feature = "area-lights", not(target_arch = "wasm32")))]
#[test]
fn rect_area_strip_produces_elongated_highlight_and_zero_backface() -> anyhow::Result<()> {
    use vela::gpu::wgpu as w;
    use vela::lighting::{LightingPipeline, STAGE_CLUSTERED_LIGHTS, STAGE_HDR};
    use vela::prelude::*;
    let Some(lease) = crate::support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8Unorm;
    let target = crate::support::target(&device, format, [128, 128]);
    let view = target.create_view(&Default::default());

    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    let camera = scene
        .add("camera")
        .at(0., 1.0, 2.0)
        .look_at(Vec3::new(0., 0., 1.0))
        .with(Camera::perspective(50., 0.1, 50.))
        .id();
    // Pure glossy metallic floor so we measure the strip's specular reflection directly.
    let floor_mat = Material::metal(Vec3::splat(0.9), 0.16);
    scene
        .add("floor")
        .at(0., 0., 0.5)
        .with(Mesh::new(Geometry::box_geometry(8., 0.1, 8.)?, floor_mat));
    // 1.2m x 0.05m horizontal linear strip at y=1.0 shining straight down (-Y).
    scene
        .add("strip")
        .at(0., 1.0, 0.0)
        .rotate(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2))
        .with(RectAreaLight::new(Vec3::ONE, 25., 1.2, 0.05).with_distance(12.));

    let mut pipe = LightingPipeline::new(&device, &queue, format, 128, 128, 64);
    pipe.settings.stages = STAGE_HDR | STAGE_CLUSTERED_LIGHTS;
    pipe.settings.exposure = 1.;
    pipe.render(&queue, &mut scene, camera, &view)?;

    let bytes = crate::support::read_rect(&device, &queue, target.as_image_copy(), [128, 128])?;
    let mut peak = 0u8;
    let (mut peak_x, mut peak_y) = (64usize, 64usize);
    for y in 0..128 {
        for x in 0..128 {
            let v = bytes[(y * 128 + x) * 4];
            if v > peak {
                peak = v;
                peak_x = x;
                peak_y = y;
            }
        }
    }
    assert!(
        peak >= 40,
        "expected bright specular highlight, peak={peak}"
    );
    let thresh = peak / 2;
    let width_x = (0..128)
        .filter(|&x| bytes[(peak_y * 128 + x) * 4] >= thresh)
        .count();
    let height_y = (0..128)
        .filter(|&y| bytes[(y * 128 + peak_x) * 4] >= thresh)
        .count();
    assert!(
        width_x > height_y * 2,
        "1.2m x 0.05m strip highlight must be elongated horizontally: width_x={width_x}, height_y={height_y}, peak={peak} at ({peak_x},{peak_y})"
    );

    // One-sided check: camera looking up at a ceiling plane strictly behind the strip (y=2.0).
    let mut back_scene = Scene::new();
    back_scene.background = Vec3::ZERO;
    let back_cam = back_scene
        .add("cam")
        .at(0., 1.2, 0.)
        .look_at(Vec3::new(0., 3.0, 0.))
        .with(Camera::perspective(60., 0.1, 50.))
        .id();
    back_scene
        .add("ceiling")
        .at(0., 2.2, 0.)
        .with(Mesh::new(Geometry::box_geometry(6., 0.1, 6.)?, Vec3::ONE));
    back_scene
        .add("strip_down")
        .at(0., 1.0, 0.)
        .rotate(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2))
        .with(RectAreaLight::new(Vec3::ONE, 50., 1.2, 0.2).with_distance(12.));
    pipe.render(&queue, &mut back_scene, back_cam, &view)?;
    let back = crate::support::read_rect(&device, &queue, target.as_image_copy(), [128, 128])?;
    let max_back = back
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| p[0].max(p[1]).max(p[2]))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_back, 0,
        "one-sided rect emitter must cast zero light behind its plane"
    );
    Ok(())
}

/// Cells without room for their lights evaluate them all: the same picture, only slower. The
/// list grows until none is left, or not at all if it may not.
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
#[test]
fn light_list_grows_to_what_the_cells_ask_for() -> anyhow::Result<()> {
    use vela::{
        gpu::wgpu as w,
        lighting::{LightingPipeline, STAGE_CLUSTERED_LIGHTS, STAGE_HDR},
        prelude::*,
    };
    let Some(lease) = crate::support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8Unorm;
    let target = crate::support::target(&device, format, [128, 128]);
    let view = target.create_view(&Default::default());
    let mut scene = Scene::new();
    let camera = (scene.add("camera").at(0., 2., 6.))
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(50., 0.1, 50.))
        .id();
    let floor = Geometry::box_geometry(12., 0.1, 12.)?;
    let grey = Material::metal(Vec3::splat(0.5), 0.8);
    scene.add("floor").with(Mesh::new(floor, grey));
    for i in 0..40u8 {
        let (x, z) = (f32::from(i % 8) - 3.5, f32::from(i / 8) - 2.);
        (scene.add("lamp").at(x, 1., z)).with(PointLight::new(Vec3::ONE, 0.3, 20.));
    }
    let mut run = |most| -> anyhow::Result<_> {
        let mut pipe = LightingPipeline::new(&device, &queue, format, 128, 128, 64);
        pipe.settings.stages = STAGE_HDR | STAGE_CLUSTERED_LIGHTS;
        pipe.settings.light_grid.max_culled_entries = 1024;
        pipe.settings.light_grid.max_grown_entries = most;
        let mut pictures = Vec::with_capacity(4);
        for _ in 0..4 {
            pipe.render(&queue, &mut scene, camera, &view)?;
            pictures.push(crate::support::read_pixels(&device, &queue, &target)?);
        }
        let demand = &pipe.renderer.grid_demand;
        Ok((pictures, demand.full_cells, demand.entries))
    };
    let (fixed, full, asked) = run(0)?;
    assert!(full > 0 && asked > 1024, "{full} cells, {asked}");
    let (grown, full, asked) = run(1 << 20)?;
    assert!(full == 0 && asked > 1024, "{full} cells, {asked}");
    for picture in &grown {
        let far = (picture.iter().zip(&fixed[0])).any(|(a, b)| a.abs_diff(*b) > 1);
        assert!(!far, "the picture changes with the length of the list");
    }
    Ok(())
}
