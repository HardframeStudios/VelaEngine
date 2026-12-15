//! The same homogeneous medium should transmit the same light regardless of
//! which passes own the near, shaft and far intervals of a camera ray.
#![cfg(all(feature = "gpu", feature = "lighting", not(target_arch = "wasm32")))]

use anyhow::Result;
use vela::{
    gpu::{self, wgpu as w},
    lighting::{
        DebugView, LightingPipeline, STAGE_FROXEL_FOG, STAGE_GOD_RAYS, STAGE_HDR, STAGE_HEIGHT_FOG,
    },
    prelude::*,
};

fn read_target(device: &w::Device, queue: &w::Queue, tex: &w::Texture) -> Result<Vec<u8>> {
    let stride = tex.width() * 4;
    let buf = device.create_buffer(&w::BufferDescriptor {
        label: Some("fog interval readback"),
        size: u64::from(stride * tex.height()),
        usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        tex.as_image_copy(),
        w::TexelCopyBufferInfo {
            buffer: &buf,
            layout: w::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        tex.size(),
    );
    queue.submit([enc.finish()]);
    buf.slice(..).map_async(w::MapMode::Read, |_| ());
    device.poll(w::PollType::wait_indefinitely())?;
    Ok(buf.slice(..).get_mapped_range()?.to_vec())
}

#[test]
fn one_medium_across_shrinking_grid_sky_and_geometry() -> Result<()> {
    let instance = w::Instance::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        return Ok(());
    };
    let Ok((device, queue)) = pollster::block_on(gpu::request_device(&adapter)) else {
        return Ok(());
    };
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let target = |height| {
        device.create_texture(&w::TextureDescriptor {
            label: Some("fog interval target"),
            size: w::Extent3d {
                width: 128,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format,
            usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    };
    let small = target(64);
    let view = small.create_view(&Default::default());
    let mut scene = Scene::new();
    let cam = scene
        .add("eye")
        .with(Camera::perspective(70.0, 0.1, 200.0))
        .id();
    scene
        .add("foreground")
        .at(0.0, 0.0, -6.0)
        .with(Mesh::new(Geometry::box_geometry(3.0, 3.0, 1.0)?, Vec3::ONE));
    scene.update_world();
    let mut pipe = LightingPipeline::new(&device, &queue, format, 128, 64, 512);
    pipe.settings.debug_view = DebugView::FogTransmittance;
    pipe.settings.fog.layers[0].density = 0.04;
    pipe.settings.fog.layers[0].falloff = 0.0;
    pipe.settings.fog.sky_max_distance = 40.0;
    pipe.settings.stages = STAGE_HDR | STAGE_HEIGHT_FOG;
    pipe.render(&queue, &mut scene, cam, &view)?;
    let reference = read_target(&device, &queue, &small)?;
    let samples = [(64, 32), (16, 16), (104, 48)].map(|(x, y)| (y * 128 + x) * 4);
    assert!(
        reference[samples[0]] > reference[samples[1]],
        "missing foreground"
    );

    pipe.settings.stages = STAGE_HDR | STAGE_GOD_RAYS;
    pipe.settings.god_rays.extinction = 0.04;
    pipe.settings.god_rays.max_distance = 40.0;
    pipe.render(&queue, &mut scene, cam, &view)?;
    let shafts = read_target(&device, &queue, &small)?;
    pipe.settings.stages |= STAGE_HEIGHT_FOG | STAGE_FROXEL_FOG;
    pipe.settings.god_rays.extinction = 0.3; // ignored when sharing height fog
    pipe.settings.god_rays.max_distance = 23.0;
    pipe.settings.froxel_fog.max_distance = 12.0;
    pipe.settings.froxel_fog.tile_pixel_shift = 3;
    let large = target(96);
    pipe.render(
        &queue,
        &mut scene,
        cam,
        &large.create_view(&Default::default()),
    )?;
    pipe.settings.froxel_fog.z_slices = 16;
    for _ in 0..2 {
        pipe.render(&queue, &mut scene, cam, &view)?;
    }
    let combined = read_target(&device, &queue, &small)?;
    assert_eq!(pipe.renderer.volumetric.froxel_alloc, [16, 8, 16]);
    for i in samples {
        for actual in [shafts[i], combined[i]] {
            assert!(
                reference[i].abs_diff(actual) <= 3,
                "pixel {}: analytic {}, measured {actual}",
                i / 4,
                reference[i]
            );
        }
    }

    // Emptying the medium must leave neither an illuminated history trail
    // nor residual shafts from the independent GodRayConfig.extinction.
    pipe.settings.debug_view = DebugView::VolumetricInscatter;
    pipe.settings.fog.layers[0].density = 0.0;
    pipe.render(&queue, &mut scene, cam, &view)?;
    let cleared = read_target(&device, &queue, &small)?;
    for i in samples {
        assert_eq!(&cleared[i..i + 3], &[0, 0, 0]);
    }
    pipe.settings.debug_view = DebugView::Lit;
    for enabled in [false, true, false] {
        pipe.settings.hdr.edge_aa = enabled;
        pipe.render(&queue, &mut scene, cam, &view)?;
        assert_eq!(
            pipe.renderer.screen.hdr_texture.width(),
            if enabled { 128 } else { 1 }
        );
    }
    Ok(())
}
