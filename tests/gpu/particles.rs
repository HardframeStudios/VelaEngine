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
