#![cfg(all(feature = "gpu-particles", not(target_arch = "wasm32")))]
use crate::support;
use anyhow::{Context, Result};
use vela::{
    gpu::wgpu as w,
    particles::{Emitter, Particles, Pipeline},
    prelude::*,
};

#[test]
fn rollover_keeps_phase_generation_and_ballistic_state() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let pipeline = Pipeline::new(&device, w::TextureFormat::Rgba16Float, None);
    let mut particles = Particles::new(
        &device,
        &pipeline,
        1,
        Emitter {
            origin: [0.; 3],
            half_extent: [0.; 3],
            velocity: [1., 2., 0.],
            spread: 0.,
            gravity: -2.,
            lifetime: 1.,
            color: [1.; 3],
            radius: 0.1,
            emitting: true,
        },
    )
    .context("particles")?;
    let buffer = device.create_buffer(&w::BufferDescriptor {
        label: None,
        size: 32,
        usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let step = |particles: &Particles, dt, reset| -> Result<[f32; 8]> {
        let mut encoder = device.create_command_encoder(&Default::default());
        if reset {
            particles.reset(&mut encoder);
        }
        particles.simulate(
            &pipeline,
            &queue,
            &mut encoder.begin_compute_pass(&Default::default()),
            Mat4::IDENTITY.to_cols_array_2d(),
            1.,
            dt,
        );
        encoder.copy_buffer_to_buffer(&particles.states, 0, &buffer, 0, 32);
        let state = support::read_buffer(&device, &queue, encoder, &buffer)?;
        Ok(bytemuck::pod_read_unaligned(&state))
    };
    let initial = step(&particles, 0., false)?;
    let equal = step(&particles, 1., false)?;
    assert!(equal[3] > 0. && equal[3] < 1. && (initial[3] - equal[3]).abs() < 1e-6);
    assert_eq!(equal[7], 2.);
    let split = step(&particles, 2.25, false)?;
    let single = step(&particles, 3.25, true)?;
    let age = (initial[3] + 3.25).fract();
    assert!(
        single
            .into_iter()
            .zip(split)
            .all(|(a, b)| (a - b).abs() < 1e-5)
    );
    assert!((single[0] - age).abs() < 1e-6 && (single[1] - age * (2. - age)).abs() < 1e-6);
    assert_eq!(single[7], 1. + (initial[3] + 3.25).floor());
    particles.emitter.emitting = false;
    let dead = step(&particles, 1., false)?;
    assert_eq!([dead[3], dead[7]], [1., 0.]);
    particles.emitter.emitting = true;
    assert_eq!(step(&particles, 0., false)?, initial);
    Ok(())
}

#[cfg(all(feature = "particle-sprites", feature = "particles"))]
#[test]
fn alpha_lit_sprites_and_gpu_particles_preserve_target_alpha() -> Result<()> {
    use vela::{
        gpu::effects::{SpriteMode, Sprites},
        particles::{ParticleBlendMode, Pool, Source, Style},
    };
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8Unorm;
    let _gpu_alpha = Pipeline::new_with_mode(&device, format, None, ParticleBlendMode::AlphaLit);
    let mut sprites = Sprites::new_alpha_lit(&device, format, 16).context("sprites")?;
    assert_eq!(sprites.mode, SpriteMode::AlphaLit);

    let mut scene = Scene::new();
    let cam = scene
        .add("cam")
        .at(0., 0., 2.0)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(55., 0.1, 20.))
        .id();
    scene.update_world();
    let mut list = RenderList::new();
    list.capture(&mut scene, cam, 32, 32)?;

    let mut pool = Pool::new(4, 1);
    pool.burst(
        Source {
            origin: Vec3::ZERO,
            velocity: Vec3::new(0., -1., 0.),
            ..Default::default()
        },
        1,
    );
    let style = Style {
        start: Vec4::new(0.25, 0.02, 0.02, 0.95),
        end: Vec4::new(0.25, 0.02, 0.02, 0.95),
        radius: [0.4, 0.4],
        shutter: 0.0,
    };
    sprites.instances.clear();
    assert_eq!(sprites.append(&pool.live, style), 1);
    sprites.upload(&queue, &list);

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
        let mut pass = enc.begin_render_pass(&w::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &color_view,
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(w::Color {
                        r: 0.9,
                        g: 0.9,
                        b: 0.9,
                        a: 1.0,
                    }),
                    store: w::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(w::Operations {
                    load: w::LoadOp::Clear(0.0),
                    store: w::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        sprites.draw(&mut pass);
    }
    queue.submit([enc.finish()]);
    let px = support::read_pixels(&device, &queue, &color_tex)?;
    let center = &px[(16 * 32 + 16) * 4..(16 * 32 + 16) * 4 + 4];
    // Dark crimson droplet must OCCLUDE bright 0.9 background (not brighten additively) and preserve alpha=255!
    assert!(
        center[1] < 160 && center[2] < 160,
        "expected dark droplet occlusion, got {center:?}"
    );
    assert_eq!(
        center[3], 255,
        "ColorWrites::COLOR must preserve target alpha=1.0 for mip-blur"
    );

    // Verify SpriteSpot multi-light flashlight illuminates a lit sprite even with zero ambient/directional light.
    let mut spot_sprites = Sprites::new_alpha_lit(&device, format, 8).context("spot sprites")?;
    spot_sprites.light = vela::gpu::effects::SpriteLight {
        ambient: Vec3::ZERO,
        color: Vec3::ZERO,
        spot: vela::gpu::effects::SpriteSpot {
            position: Vec3::new(0.0, 0.0, 2.0),
            direction: Vec3::new(0.0, 0.0, -1.0),
            color: Vec3::new(4.0, 4.0, 4.0),
            intensity: 1.0,
            range: 10.0,
            cos_outer: 0.7,
            cos_inner: 0.95,
        },
        ..Default::default()
    };
    let white_style = Style {
        start: Vec4::new(0.8, 0.8, 0.8, 0.95),
        end: Vec4::new(0.8, 0.8, 0.8, 0.95),
        radius: [0.5, 0.5],
        shutter: 0.0,
    };
    spot_sprites.instances.clear();
    assert_eq!(spot_sprites.append(&pool.live, white_style), 1);
    spot_sprites.upload(&queue, &list);

    let mut enc2 = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc2.begin_render_pass(&w::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &color_view,
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(w::Color::BLACK),
                    store: w::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(w::Operations {
                    load: w::LoadOp::Clear(0.0),
                    store: w::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        spot_sprites.draw(&mut pass);
    }
    queue.submit([enc2.finish()]);
    let px2 = support::read_pixels(&device, &queue, &color_tex)?;
    let center2 = &px2[(16 * 32 + 16) * 4..(16 * 32 + 16) * 4 + 4];
    assert!(
        center2[0] > 80 && center2[1] > 80 && center2[2] > 80,
        "SpriteSpot flashlight should illuminate lit alpha droplet, got {center2:?}"
    );
    Ok(())
}
