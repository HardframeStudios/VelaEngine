#![cfg(all(feature = "ssr", not(target_arch = "wasm32")))]

use anyhow::Result;
use vela::{
    gpu::{self, wgpu as w},
    lighting::{LightingPipeline, STAGE_HDR, STAGE_SSR},
    prelude::*,
};

#[test]
fn glossy_floor_reflects_emitter_but_not_sky_or_rough_surfaces() -> Result<()> {
    let instance = w::Instance::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        return Ok(());
    };
    let (device, queue) = pollster::block_on(gpu::request_device(&adapter))?;
    let format = w::TextureFormat::Rgba8Unorm;
    let target = device.create_texture(&w::TextureDescriptor {
        label: Some("reflection test"),
        size: w::Extent3d {
            width: 96,
            height: 96,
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
    let mut pipe = LightingPipeline::new(&device, &queue, format, 96, 96, 64);
    pipe.settings.stages = STAGE_HDR;
    let mut scene = Scene::new();
    let camera = scene
        .add("camera")
        .with(Camera::perspective(60., 0.1, 100.))
        .id();
    scene.add("mirror").at(0., -1.1, -5.).with(Mesh::new(
        Geometry::box_geometry(12., 0.2, 12.)?,
        Material::metal(Vec3::ONE, 0.1),
    ));
    let emitter = scene
        .add("red")
        .at(0., 0.5, -8.)
        .with(Mesh::new(
            Geometry::box_geometry(4., 3., 0.2)?,
            Material::glow(Vec3::X * 5.),
        ))
        .id();
    let sample = |pipe: &mut LightingPipeline, scene: &mut Scene, camera| -> Result<[u8; 4]> {
        pipe.render(&queue, scene, camera, &view)?;
        let buffer = device.create_buffer(&w::BufferDescriptor {
            label: None,
            size: 4,
            usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut source = target.as_image_copy();
        source.origin = w::Origin3d { x: 48, y: 72, z: 0 };
        encoder.copy_texture_to_buffer(
            source,
            w::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: Default::default(),
            },
            w::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);
        buffer.slice(..).map_async(w::MapMode::Read, |_| {});
        device.poll(w::PollType::wait_indefinitely())?;
        let bytes = buffer.slice(..).get_mapped_range()?;
        Ok(bytes[..].try_into()?)
    };
    let env = sample(&mut pipe, &mut scene, camera)?;
    pipe.settings.set_stage(STAGE_SSR, true);
    let hit = sample(&mut pipe, &mut scene, camera)?;
    assert!(
        hit[0] > hit[1].saturating_add(80) && hit != env,
        "hit={hit:?} env={env:?}"
    );
    pipe.settings.ssr.max_roughness = 0.09;
    assert_eq!(sample(&mut pipe, &mut scene, camera)?, env);
    pipe.settings.ssr.max_roughness = 0.5;
    scene.transform_mut(emitter)?.position.x = 30.;
    assert_eq!(sample(&mut pipe, &mut scene, camera)?, env);
    // A single stride reaches the bottom viewport edge. Only the final
    // interval crosses the panel, well before the edge fade begins.
    let mut scene = Scene::new();
    let camera = scene
        .add("orthographic")
        .with(Camera::orthographic(4., 0.1, 100.))
        .id();
    scene
        .add("tilted mirror")
        .at(0., -1., -5.)
        .rotate(Quat::from_rotation_x(0.8_f32.asin()))
        .with(Mesh::new(
            Geometry::plane_geometry(3., 1.)?,
            Material::metal(Vec3::ONE, 0.1),
        ));
    scene.add("edge panel").at(0., -1.9, -5.18).with(Mesh::new(
        Geometry::plane_geometry(3., 0.8)?,
        Material::glow(Vec3::X * 5.),
    ));
    pipe.settings.ssr.steps = 1;
    let edge = sample(&mut pipe, &mut scene, camera)?;
    assert!(
        edge[0] > edge[1].saturating_add(80),
        "last interval: {edge:?}"
    );
    Ok(())
}
