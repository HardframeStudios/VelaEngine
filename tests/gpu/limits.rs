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
    let pipe = LightingPipeline::new(&device, &queue, FORMAT, 64, 64, 64);
    // Made with the first lit surface. From then on it is one of `pipelines`.
    #[cfg(feature = "baked-light")]
    pipe.renderer.baked_light();
    pipe.pipelines().build();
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

/// Baked light needs no more than WebGPU guarantees, unless the live light already does.
#[cfg(feature = "baked-light")]
#[test]
fn baked_light_fits_the_guaranteed_limits() -> Result<()> {
    use vela::lighting::{baked_contracts as baked, passes};
    let least = w::Limits::default();
    let resolve = baked::vis_resolve_baked_contract().resources();
    let live = passes::vis_resolve_contract().resources();
    let prepass = baked::prepass_baked_contract().resources();
    println!("resolve {live:?}, with baked light {resolve:?}, prepass {prepass:?}");
    let most = least.max_storage_buffers_per_shader_stage;
    ensure!(resolve.storage_buffers <= most && prepass.storage_buffers <= most);
    ensure!(resolve.sampled_textures == live.sampled_textures + 2);
    ensure!(resolve.sampled_textures <= least.max_sampled_textures_per_shader_stage);
    #[cfg(all(feature = "hdr-transparency", feature = "ssr"))]
    {
        // Several sizes of material maps go over what is guaranteed without baked light too.
        let live = passes::blend_ssr_contract().resources();
        let blend = baked::blend_baked_contract().resources();
        println!("transparent {live:?}, with baked light {blend:?}");
        ensure!(blend.storage_buffers <= most && blend.samplers <= live.samplers + 1);
        ensure!(blend.sampled_textures < live.sampled_textures);
        #[cfg(not(feature = "texture-buckets"))]
        ensure!(blend.sampled_textures <= least.max_sampled_textures_per_shader_stage);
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
