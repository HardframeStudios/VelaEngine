#![cfg(all(feature = "gpu", feature = "gtao", not(target_arch = "wasm32")))]

use crate::support;
use vela::{gpu::wgpu as w, lighting::gpu_layouts::*};

#[test]
fn bilateral_filter_matches_clamped_neighbourhoods_at_both_resolutions() -> anyhow::Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let layout = create_gtao_bgl(&device, true);
    let module = device.create_shader_module(w::ShaderModuleDescriptor {
        label: None,
        source: w::ShaderSource::Wgsl(GTAO_SHADER.into()),
    });
    let filter = create_compute_pipeline(&device, "bilateral", &layout, &module, "gtao_filter_cs");
    let uniform = uniform_buffer(&device, "GTAO", size_of::<GtaoUniform>() as u64);
    let texture = |width, height, format, data: &[u8]| {
        let size = w::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let tex = device.create_texture(&w::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format,
            view_formats: &[],
            usage: if data.is_empty() {
                w::TextureUsages::STORAGE_BINDING | w::TextureUsages::COPY_SRC
            } else {
                w::TextureUsages::TEXTURE_BINDING | w::TextureUsages::COPY_DST
            },
        });
        if !data.is_empty() {
            let row = data.len() as u32 / height;
            queue.write_texture(
                tex.as_image_copy(),
                data,
                w::TexelCopyBufferLayout {
                    bytes_per_row: Some(row),
                    ..Default::default()
                },
                size,
            );
        }
        tex
    };
    // Flat +Z surface with a band of sky. Both dimensions leave partial edge groups.
    let (w, h) = (35u32, 19u32);
    let depth_at = |y: u32| if (5..=7).contains(&y) { 0.0f32 } else { 0.5 };
    let depths: Vec<_> = (0..w * h).map(|i| depth_at(i / w)).collect();
    let depth = texture(
        w,
        h,
        w::TextureFormat::R32Float,
        bytemuck::cast_slice(&depths),
    );
    let normals = texture(
        w,
        h,
        w::TextureFormat::Rg32Uint,
        &vec![0; (w * h * 8) as usize],
    );
    let out = texture(w, h, w::TextureFormat::Rgba8Unorm, &[]);
    for ds in [1, 2] {
        let (rw, rh) = (w.div_ceil(ds), h.div_ceil(ds));
        let ao = |x: u32, y: u32| (32 + (x * 59 + y * 97) % 220) as u8;
        let values: Vec<_> = (0..rw * rh)
            .map(|i| [128, 128, 255, ao(i % rw, i / rw)])
            .collect();
        let raw = texture(
            rw,
            rh,
            w::TextureFormat::Rgba8Unorm,
            bytemuck::cast_slice(&values),
        );
        let params = GtaoUniform {
            proj_params: [1., 1., 0.1, 10.],
            viewport: [w as f32, h as f32, rw as f32, rh as f32],
            counts: [1, 1, ds, 0],
            ..Default::default()
        };
        queue.write_buffer(&uniform, 0, bytemuck::bytes_of(&params));
        let view = |tex: &w::Texture| tex.create_view(&Default::default());
        let group = build_ao_bg(
            &device,
            &layout,
            &uniform,
            &view(&depth),
            &view(&normals),
            &view(&out),
            Some(&view(&raw)),
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&filter);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(rw.div_ceil(8), rh.div_ceil(8), 1);
        }
        queue.submit([encoder.finish()]);
        let pixels = support::read_pixels(&device, &queue, &out)?;
        for (i, px) in pixels.as_chunks::<4>().0.iter().enumerate() {
            let (x, y) = (i as u32 % w, i as u32 / w);
            if depth_at(y) == 0. {
                assert_eq!(px[3], 255, "sky at {x},{y}");
                continue;
            }
            // On a single plane only the Gaussian distance and the sky mask remain.
            let mut sum = 0.;
            let mut weight = 0.;
            for dy in -1..=1 {
                let v = (y / ds).saturating_add_signed(dy).min(rh - 1);
                let sy = (v * ds + ds / 2).min(h - 1);
                if depth_at(sy) == 0. {
                    continue;
                }
                for dx in -1..=1 {
                    let u = (x / ds).saturating_add_signed(dx).min(rw - 1);
                    let sx = (u * ds + ds / 2).min(w - 1);
                    let d2 = x.abs_diff(sx).pow(2) + y.abs_diff(sy).pow(2);
                    let k = (-0.5 * d2 as f32 / (1.5 * ds as f32).powi(2)).exp();
                    sum += k * f32::from(ao(u, v));
                    weight += k;
                }
            }
            let expected = if weight > 0. {
                (sum / weight).round() as u8
            } else {
                255
            };
            assert!(
                px[3].abs_diff(expected) <= 1,
                "ds={ds} at {x},{y}: {px:?} vs {expected}"
            );
        }
    }
    Ok(())
}

#[test]
fn gtao_nonpositive_reject_power_stays_finite_on_flat_depth() -> anyhow::Result<()> {
    use vela::prelude::*;
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let target = support::target(&device, format, [64, 64]);
    let view = target.create_view(&Default::default());
    let mut pipe = vela::lighting::LightingPipeline::new(&device, &queue, format, 64, 64, 256);
    pipe.settings.stages = vela::lighting::STAGE_HDR | vela::lighting::STAGE_GTAO;
    let mut scene = Scene::new();
    let cam = scene
        .add("cam")
        .at(0.0, 0.0, 5.0)
        .with(Camera::perspective(50.0, 0.1, 100.0))
        .id();
    scene
        .add("sun")
        .at(1.0, 2.0, 3.0)
        .with(DirectionalLight::new(Vec3::ONE, 3.0));
    scene.add("wall").with(Mesh::new(
        Geometry::box_geometry(20.0, 20.0, 0.5)?,
        Vec3::splat(0.8),
    ));
    for rp in [0.0f32, -2.0, f32::NAN] {
        pipe.settings.gtao.reject_power = rp;
        pipe.render(&queue, &mut scene, cam, &view)?;
        let pixels = support::read_pixels(&device, &queue, &target)?;
        let center = &pixels[(32 * 64 + 32) * 4..][..4];
        assert!(
            center[0] > 0 && center[1] > 0 && center[2] > 0,
            "reject_power={rp} blackened/NaN'd flat surface: {center:?}"
        );
    }
    Ok(())
}
