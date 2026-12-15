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
    use vela::{
        gpu::{self, wgpu as w},
        lighting::gpu_layouts::*,
    };
    let Ok(adapter) =
        pollster::block_on(w::Instance::default().request_adapter(&Default::default()))
    else {
        return Ok(());
    };
    let (device, queue) = pollster::block_on(gpu::request_device(&adapter))?;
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
        queue.submit([enc.finish()]);
        dst.slice(..).map_async(w::MapMode::Read, |_| ());
        device.poll(w::PollType::wait_indefinitely())?;
        {
            let bytes = dst.slice(..).get_mapped_range()?;
            let data: &[u32] = bytemuck::cast_slice(&bytes);
            assert_eq!(&data[..8], &[0, 0, 0, 0, 0, 0, 2, 0]);
            let mut best = [data[8], data[9]];
            best.sort_unstable();
            assert_eq!(best, [count - 2, count - 1]);
        }
        dst.unmap();
    }
    Ok(())
}
