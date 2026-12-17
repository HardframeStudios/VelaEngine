//! Audit PoC: does the lit pipeline exist at all on a SPIR-V (Vulkan) device?
//! VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test --release -j 6 \
//!   --features <set> --test audit_vulkan -- --nocapture --test-threads 1
#![cfg(feature = "lighting")]
use anyhow::Result;
use std::panic::{AssertUnwindSafe, catch_unwind};
use vela::gpu::{self, wgpu as w};

#[test]
fn lit_pipeline_on_vulkan() -> Result<()> {
    let adapter = pollster::block_on(w::Instance::default().request_adapter(&Default::default()))?;
    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(gpu::request_device(&adapter))?;
    let ok = catch_unwind(AssertUnwindSafe(|| {
        vela::lighting::LightingPipeline::new(
            &device,
            &queue,
            w::TextureFormat::Rgba8UnormSrgb,
            64,
            64,
            256,
        );
    }))
    .is_ok();
    println!(
        "{} ({:?}): LightingPipeline::new ok = {ok}",
        info.name, info.backend
    );
    Ok(())
}

/// Translate one WGSL file per entry point: WGSL=path cargo test ... wgsl_to_spirv
#[test]
fn wgsl_to_spirv() -> Result<()> {
    use w::naga::{back::spv, front::wgsl, valid};
    let Ok(path) = std::env::var("WGSL") else {
        return Ok(());
    };
    let text = std::fs::read_to_string(path)?;
    let module = wgsl::parse_str(&text)?;
    let info = valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::all())
        .validate(&module)?;
    if std::env::var("DUMP").is_ok() {
        for (_, f) in module.functions.iter() {
            let name = f.name.clone().unwrap_or_default();
            if let Some((h, x)) = f.expressions.iter().nth(36) {
                let at = f.expressions.get_span(h).to_range().unwrap_or(0..0);
                println!(
                    "{name} [36] {x:?} <= {}",
                    text[at]
                        .chars()
                        .take(90)
                        .collect::<String>()
                        .replace('\n', " ")
                );
            }
        }
    }
    for e in &module.entry_points {
        let pipe = spv::PipelineOptions {
            shader_stage: e.stage,
            entry_point: e.name.clone(),
        };
        use w::naga::proc::{BoundsCheckPolicies, BoundsCheckPolicy as P};
        let mut failed = false;
        for (name, policies) in [
            ("unchecked", BoundsCheckPolicies::default()),
            (
                // What wgpu-hal picks on Vulkan for robust images/buffers.
                "restrict",
                BoundsCheckPolicies {
                    index: P::Restrict,
                    buffer: P::Restrict,
                    image_load: P::Restrict,
                    binding_array: P::Unchecked,
                },
            ),
            (
                "read-zero",
                BoundsCheckPolicies {
                    index: P::Restrict,
                    buffer: P::Unchecked,
                    image_load: P::ReadZeroSkipWrite,
                    binding_array: P::Unchecked,
                },
            ),
        ] {
            let options = spv::Options {
                lang_version: (1, 3),
                bounds_check_policies: policies,
                ..Default::default()
            };
            let r = catch_unwind(AssertUnwindSafe(|| {
                spv::write_vec(&module, &info, &options, Some(&pipe)).map(|v| v.len())
            }));
            failed |= r.is_err();
            println!("{} {name}: {:?}", e.name, r.map_err(|_| "PANIC"));
        }
        if !failed {
            continue;
        }
        for (h, x) in e.function.expressions.iter().take(40).skip(34) {
            println!(
                "   {h:?} {}",
                format!("{x:?}").chars().take(120).collect::<String>()
            );
            let span = e.function.expressions.get_span(h);
            if let Some(r) = span.to_range() {
                println!(
                    "      {}",
                    text[r]
                        .chars()
                        .take(120)
                        .collect::<String>()
                        .replace('\n', " ")
                );
            }
        }
    }
    Ok(())
}
