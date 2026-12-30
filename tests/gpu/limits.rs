//! What the engine asks a device for is what its passes bind: no less, or a pipeline fails
//! where only the guaranteed minimum is offered, and no more, or a device is refused in vain.
#![cfg(all(feature = "gpu", feature = "lighting", not(target_arch = "wasm32")))]
use crate::support;
use anyhow::{Result, ensure};
use std::sync::{Arc, Mutex, PoisonError};
use vela::{
    gpu::{self, wgpu as w},
    lighting::{LightingPipeline, RenderMethod, passes::all_pass_contracts},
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
    let mut pipe = LightingPipeline::new(&device, &queue, FORMAT, 64, 64, 64);
    for &method in RenderMethod::all_available() {
        pipe.renderer.prepare_method(method);
    }
    // Made with the first lit surface. From then on it is one of `pipelines`.
    #[cfg(feature = "baked-light")]
    pipe.renderer.baked_light();
    pipe.pipelines().build();
    #[cfg(all(feature = "surface-shader", feature = "glsl"))]
    resolve_with_an_application(pipe, (&device, &queue))?;
    let seen = seen.lock().unwrap_or_else(PoisonError::into_inner);
    Ok(seen.clone())
}

/// Its pipelines join `pipelines` once there is a shader.
#[cfg(all(feature = "surface-shader", feature = "glsl"))]
fn resolve_with_an_application(
    mut pipe: LightingPipeline,
    (device, queue): (&w::Device, &w::Queue),
) -> Result<()> {
    use vela::{
        lighting::{gpu_surface::SurfaceInputs, surface_shader::SurfaceShader},
        texture::{Texture, TextureLayout},
    };
    let glsl = "Surface app_surface(Surface s, uint id) { return s; }";
    let layout = TextureLayout {
        size: w::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        format: w::TextureFormat::Rgba8Unorm,
        mip_count: 1,
    };
    let map = Texture::upload(device, queue, layout, &[&[0; 4]])?;
    let inputs = SurfaceInputs {
        params: device.create_buffer(&w::BufferDescriptor {
            label: None,
            size: 16,
            usage: w::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        }),
        maps: map.view.clone(),
        sampler: map.sampler.clone(),
    };
    let shader = SurfaceShader::compile(glsl)?;
    pipe.renderer.set_surface_shader(Some((&shader, inputs)));
    pipe.pipelines().build();
    Ok(())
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
        // Without `glsl` this test has no shader of an application.
        .filter(|pass| cfg!(feature = "glsl") || !pass.name.starts_with("surface_"))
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
        let live = passes::blend_contract().resources();
        let blend = baked::blend_baked_contract().resources();
        println!("transparent {live:?}, with baked light {blend:?}");
        ensure!(blend.storage_buffers <= most && blend.samplers <= live.samplers + 1);
        ensure!(blend.sampled_textures == live.sampled_textures + 1);
    }
    Ok(())
}

/// Several sizes of material maps (`texture-buckets*`) are for devices that offer more. All
/// other features together fit what WebGPU guarantees, whatever a pass is drawn for.
#[test]
fn everything_but_buckets_fits_the_guaranteed_limits() -> Result<()> {
    let least = w::Limits::default();
    // Counted here, not left to a build without the feature: tests run with all of them.
    let of_buckets = |name: &str| {
        ["_extra", "_b2", "_b3"]
            .iter()
            .any(|end| name.ends_with(end))
    };
    let mut left_out = 0;
    for pass in all_pass_contracts() {
        let (name, whole) = (pass.name.clone(), pass.bindings.len());
        let pass = pass.pass(name.clone(), |_| true, |b| !of_buckets(&b.name));
        left_out += whole - pass.bindings.len();
        let need = pass.resources();
        println!("{name}: {need:?}");
        ensure!(
            need.sampled_textures <= least.max_sampled_textures_per_shader_stage
                && need.samplers <= least.max_samplers_per_shader_stage
                && need.storage_buffers <= least.max_storage_buffers_per_shader_stage
                && need.storage_textures <= least.max_storage_textures_per_shader_stage
                && need.uniform_buffers <= least.max_uniform_buffers_per_shader_stage,
            "{name} asks for more than WebGPU guarantees: {need:?}"
        );
    }
    ensure!((left_out > 0) == cfg!(feature = "texture-buckets"));
    Ok(())
}

/// The bindings of an application on top of all that: one more texture and sampler.
#[cfg(feature = "surface-shader")]
#[test]
fn an_application_adds_one_texture_to_the_resolve() -> Result<()> {
    use vela::lighting::{passes, surface_shader as app};
    let live = passes::vis_resolve_contract().resources();
    let mut want = live;
    want.sampled_textures += 1;
    want.samplers += 1;
    want.uniform_buffers += 1;
    ensure!(app::surface_resolve_contract().resources() == want);
    #[cfg(feature = "baked-light")]
    {
        let baked = app::surface_resolve_baked_contract().resources();
        let least = w::Limits::default();
        ensure!(baked.sampled_textures == live.sampled_textures + 3);
        ensure!(baked.sampled_textures <= least.max_sampled_textures_per_shader_stage);
        ensure!(baked.storage_buffers <= least.max_storage_buffers_per_shader_stage);
    }
    Ok(())
}

/// A device that offers too little is refused by name.
#[test]
fn a_refused_device_names_the_limit() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let mut descriptor = gpu::device_descriptor(&lease.adapter);
    let offered = lease.adapter.limits().max_sampled_textures_per_shader_stage;
    descriptor
        .required_limits
        .max_sampled_textures_per_shader_stage = offered + 1;
    let Err(error) = lease.open_with(&descriptor) else {
        anyhow::bail!("a device with more than the adapter offers");
    };
    let error = format!("{error:#}");
    println!("refused: {error}");
    ensure!(
        error.contains("max_sampled_textures_per_shader_stage"),
        "{error}"
    );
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
