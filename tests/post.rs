//! Exercise the real shader graph, including temporal state changes and HDR ordering.
#![cfg(all(feature = "post", not(target_arch = "wasm32")))]

use anyhow::{Context, Result};
use vela::{
    gpu::{self, wgpu as w},
    lighting::{LightingPipeline, STAGE_HDR},
    post::*,
    prelude::*,
};

fn read_pixel(device: &w::Device, queue: &w::Queue, texture: &w::Texture) -> Result<[u8; 4]> {
    let buffer = device.create_buffer(&w::BufferDescriptor {
        label: Some("post sample"),
        size: 4,
        usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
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
    let pixel = buffer.slice(..).get_mapped_range()?;
    Ok(pixel[..].try_into()?)
}

#[test]
fn linear_chain_and_temporal_resets() -> Result<()> {
    let instance = w::Instance::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        return Ok(());
    };
    let (device, queue) = pollster::block_on(gpu::request_device(&adapter))?;
    let format = w::TextureFormat::Rgba8Unorm;
    let target = |width, height| {
        device.create_texture(&w::TextureDescriptor {
            label: Some("post result"),
            size: w::Extent3d {
                width,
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
    let mut scene = Scene::new();
    scene.background = Vec3::new(4., 1., 0.5);
    let camera = scene
        .add("camera")
        .with(Camera::perspective(60., 0.1, 100.))
        .id();
    let mut pipe = LightingPipeline::new(&device, &queue, format, 17, 11, 64);
    pipe.settings.stages = STAGE_HDR;
    pipe.settings.exposure = 0.5;
    let out = target(17, 11);
    let view = out.create_view(&Default::default());
    pipe.enable_post(PostSettings::linear());
    pipe.render(&queue, &mut scene, camera, &view)?;
    let [r, g, b, a] = read_pixel(&device, &queue, &out)?;
    assert!(
        r == 255 && g.abs_diff(128) <= 1 && b.abs_diff(64) <= 1 && a == 255,
        "linear: {r},{g},{b},{a}"
    );
    let post = pipe.post.as_mut().context("missing processor")?;
    post.set_pre_tonemap(Some("return radiance / (1.0 + radiance);"))?;
    assert!(post.set_pre_tonemap(Some("return ???;")).is_err());
    pipe.render(&queue, &mut scene, camera, &view)?;
    let [r, g, b, _] = read_pixel(&device, &queue, &out)?;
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
    assert!(read_pixel(&device, &queue, &out)?[0].abs_diff(46) <= 2);
    scene.background = Vec3::splat(0.2);
    pipe.render(&queue, &mut scene, camera, &view)?;
    assert!(read_pixel(&device, &queue, &out)?[0] < 15);
    pipe.post
        .as_mut()
        .context("missing processor")?
        .reset_history();
    pipe.render(&queue, &mut scene, camera, &view)?;
    assert!(read_pixel(&device, &queue, &out)?[0].abs_diff(46) <= 2);
    pipe.enable_post(PostSettings::rain());
    for (width, height) in [(1, 1), (5, 3), (17, 11)] {
        let resized = target(width, height);
        let view = resized.create_view(&Default::default());
        for _ in 0..2 {
            pipe.render(&queue, &mut scene, camera, &view)?;
        }
        assert_eq!(read_pixel(&device, &queue, &resized)?[3], 255);
    }
    pipe.settings.hdr.enabled = false;
    pipe.render(&queue, &mut scene, camera, &view)?;
    assert!(!pipe.renderer.vis_resolve.linear_output);
    assert!(pipe.post.as_ref().is_some_and(|p| p.previous.is_none()));
    Ok(())
}

// A moving impulse on a black background isolates shutter integration, bloom
// and the sky visibility test from any artistic choices in the demo scene.
#[test]
fn shutter_bloom_and_occluded_sun() -> Result<()> {
    let instance = w::Instance::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        return Ok(());
    };
    let (device, queue) = pollster::block_on(gpu::request_device(&adapter))?;
    let format = w::TextureFormat::Rgba8Unorm;
    let texture = || {
        device.create_texture(&w::TextureDescriptor {
            label: Some("post impulse"),
            size: w::Extent3d {
                width: 9,
                height: 9,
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
    let color = texture();
    let depth = texture();
    let motion = texture();
    let out = texture();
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
        Ok(read_pixel(&device, &queue, &out)?[0])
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
    Ok(())
}
