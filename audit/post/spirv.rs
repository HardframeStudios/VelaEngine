//! Which entry points of forward_lit.wgsl survive naga's SPIR-V backend (the Vulkan path)?
use anyhow::{Context, Result};
use vela::{gpu::wgpu::naga, lighting::gpu_layouts::FORWARD_LIT_SHADER};

pub fn entries() -> Result<()> {
    let module = naga::front::wgsl::parse_str(FORWARD_LIT_SHADER)?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .ok()
    .context("naga validation")?;
    println!("naga validation: ok");
    for policy in [
        naga::proc::BoundsCheckPolicy::Unchecked,
        naga::proc::BoundsCheckPolicy::Restrict,
    ] {
        for entry in &module.entry_points {
            let options = naga::back::spv::Options {
                bounds_check_policies: naga::proc::BoundsCheckPolicies {
                    index: policy,
                    buffer: policy,
                    image_load: policy,
                    binding_array: policy,
                },
                ..Default::default()
            };
            let pipeline = naga::back::spv::PipelineOptions {
                shader_stage: entry.stage,
                entry_point: entry.name.clone(),
            };
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                naga::back::spv::write_vec(&module, &info, &options, Some(&pipeline))
                    .map(|v| v.len())
            }));
            println!(
                "{policy:?} | {} | {}",
                entry.name,
                match result {
                    Ok(Ok(n)) => format!("ok, {n} words"),
                    Ok(Err(e)) => format!("error {e}"),
                    Err(_) => "PANIC".to_owned(),
                }
            );
        }
    }
    if let Ok(path) = std::env::var("AUDIT_WGSL") {
        std::fs::write(path, FORWARD_LIT_SHADER)?;
    }
    Ok(())
}
