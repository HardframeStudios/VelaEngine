//! What the engine asks a device for is what its passes bind: no less, or a pipeline fails
//! where only the guaranteed minimum is offered, and no more, or a device is refused in vain.
#![cfg(all(feature = "lighting", not(target_arch = "wasm32")))]
use crate::support;
use anyhow::{Result, ensure};
use std::sync::{Arc, Mutex, PoisonError};
use vela::{
    gpu::{self, wgpu as w},
    lighting::{LightingPipeline, passes::all_pass_contracts},
    shader::{ShaderContract, StageResources},
};

const FORMAT: w::TextureFormat = w::TextureFormat::Rgba8Unorm;

/// Errors of every lighting pipeline on a device with exactly `need`.
fn errors(lease: &support::Lease, need: StageResources) -> Result<Vec<String>> {
    let mut descriptor = gpu::device_descriptor(&lease.adapter);
    let limits = &mut descriptor.required_limits;
    limits.max_sampled_textures_per_shader_stage = need.sampled_textures;
    limits.max_samplers_per_shader_stage = need.samplers;
    limits.max_storage_buffers_per_shader_stage = need.storage_buffers;
    limits.max_storage_textures_per_shader_stage = need.storage_textures;
    limits.max_uniform_buffers_per_shader_stage = need.uniform_buffers;
    let (device, queue, _pipelines) = lease.open_with(&descriptor)?;
    let seen = Arc::new(Mutex::new(Vec::new()));
    let sink = seen.clone();
    device.on_uncaptured_error(Arc::new(move |error| {
        sink.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(error.to_string());
    }));
    LightingPipeline::new(&device, &queue, FORMAT, 64, 64, 64)
        .pipelines()
        .build();
    let seen = seen.lock().unwrap_or_else(PoisonError::into_inner);
    Ok(seen.clone())
}

#[test]
fn passes_bind_exactly_what_is_asked_for() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    // Effects drawn over the lit scene (`water_hdr`, `decals_hdr`, ...) have renderers of their own.
    let need = all_pass_contracts()
        .iter()
        .filter(|pass| !pass.name.ends_with("_hdr"))
        .map(ShaderContract::resources)
        .fold(StageResources::default(), StageResources::max);
    let seen = errors(&lease, need)?;
    ensure!(seen.is_empty(), "{need:?}: {seen:#?}");
    let one_less = |name: &str| {
        let mut less = need;
        *match name {
            "sampled textures" => &mut less.sampled_textures,
            "samplers" => &mut less.samplers,
            "storage buffers" => &mut less.storage_buffers,
            "storage textures" => &mut less.storage_textures,
            _ => &mut less.uniform_buffers,
        } -= 1;
        less
    };
    for name in [
        "sampled textures",
        "samplers",
        "storage buffers",
        "storage textures",
        "uniform buffers",
    ] {
        let seen = errors(&lease, one_less(name))?;
        ensure!(!seen.is_empty(), "fewer {name} than {need:?} would do");
    }
    Ok(())
}

#[test]
fn a_weak_adapter_is_asked_for_all_of_it() {
    let need = gpu::required_resources();
    let ask = |offered| {
        gpu::device_limits(&w::Limits {
            max_sampled_textures_per_shader_stage: offered,
            ..Default::default()
        })
        .max_sampled_textures_per_shader_stage
    };
    // Whatever the features, storage buffers stay within what WebGPU guarantees.
    let least = w::Limits::default();
    assert!(need.storage_buffers <= least.max_storage_buffers_per_shader_stage);
    // Not cut to what is offered: the device request has to fail then, not a pipeline.
    assert_eq!(ask(need.sampled_textures - 1), need.sampled_textures);
    assert_eq!(
        ask(1000),
        need.sampled_textures.max(gpu::WANTED_SAMPLED_TEXTURES)
    );
}
