//! End-to-end GPU parity & real-time switching tests across all compiled `RenderMethod` variants.
#![cfg(all(feature = "gpu", feature = "lighting", not(target_arch = "wasm32")))]

use crate::{
    forward_plus::{parity_scene, rgb_parity},
    support::{self, read_pixels},
};
use anyhow::{Result, ensure};
use std::sync::{Arc, Mutex, PoisonError};
use vela::{
    gpu::wgpu as w,
    lighting::{
        HybridResolve, LightingPipeline, RenderMethod, STAGE_ALL, STAGE_HEIGHT_FOG, gpu::Occlusion,
    },
    prelude::*,
};

const W: u32 = 320;
const H: u32 = 180;
const FORMAT: w::TextureFormat = w::TextureFormat::Rgba8UnormSrgb;

#[test]
fn all_render_methods_match_reference_and_switch_live_without_errors() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let errors = Arc::new(Mutex::new(Vec::<String>::new()));
    let sink = errors.clone();
    device.on_uncaptured_error(Arc::new(move |err| {
        sink.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(err.to_string());
    }));

    let (mut scene, cam) = parity_scene()?;
    let mut pipe = LightingPipeline::new(&device, &queue, FORMAT, W, H, 512);
    pipe.renderer.temporal_jitter = false;
    pipe.renderer.occlusion = Some(Occlusion::new(&device));
    pipe.settings.stages = STAGE_ALL | STAGE_HEIGHT_FOG;
    let target = support::target(&device, FORMAT, [W, H]);
    let view = target.create_view(&Default::default());

    let render_once = |pipe: &mut LightingPipeline, scene: &mut Scene| -> Result<Vec<u8>> {
        // Render 2 frames so two-phase Hi-Z settles identically across methods.
        for _ in 0..2 {
            pipe.render(&queue, scene, cam, &view)?;
        }
        read_pixels(&device, &queue, &target)
    };

    // Baseline: Hybrid Exact with fragment resolve and non-HSR prepass.
    pipe.settings.render_method = RenderMethod::Hybrid;
    pipe.settings.render_config.hybrid.resolve = HybridResolve::Fragment;
    pipe.settings.render_config.hybrid.enable_solid_hsr = false;
    let ref_rgba = render_once(&mut pipe, &mut scene)?;

    // Check Hybrid (Auto + HSR) and, when compiled, Hybrid (Compute + HSR).
    let hybrid_checks: &[(&str, HybridResolve, bool, f64)] = &[
        ("Hybrid (Auto + HSR)", HybridResolve::Auto, true, 42.0),
        #[cfg(feature = "render-hybrid")]
        ("Hybrid (Compute + HSR)", HybridResolve::Compute, true, 42.0),
    ];

    for &(label, resolve, hsr, min_psnr) in hybrid_checks {
        pipe.settings.render_method = RenderMethod::Hybrid;
        pipe.settings.render_config.hybrid.resolve = resolve;
        pipe.settings.render_config.hybrid.enable_solid_hsr = hsr;
        let img = render_once(&mut pipe, &mut scene)?;
        let (psnr, mean) = rgb_parity(&ref_rgba, &img);
        ensure!(
            psnr >= min_psnr,
            "{label} PSNR {psnr:.2} dB < {min_psnr:.1} dB (mean diff {mean:.2}/255)"
        );
    }

    // Check Forward+ (1x Z-prepass & 4x MSAA) against Hybrid (Fragment) without screen-space AO/contact.
    #[cfg(feature = "render-forward-plus")]
    {
        use vela::lighting::{STAGE_BENT_NORMAL, STAGE_CONTACT_SHADOWS, STAGE_GTAO};

        let base_stages = (STAGE_ALL | STAGE_HEIGHT_FOG)
            & !(STAGE_GTAO | STAGE_BENT_NORMAL | STAGE_CONTACT_SHADOWS);
        pipe.settings.stages = base_stages;
        pipe.settings.render_method = RenderMethod::Hybrid;
        pipe.settings.render_config.hybrid.resolve = HybridResolve::Fragment;
        pipe.settings.render_config.hybrid.enable_solid_hsr = false;
        let base_ref = render_once(&mut pipe, &mut scene)?;

        pipe.settings.stages = STAGE_ALL | STAGE_HEIGHT_FOG;
        for (msaa, min_psnr) in [(1, 42.0), (4, 26.0)] {
            pipe.settings.render_method = RenderMethod::ForwardPlus;
            pipe.settings.render_config.forward_plus.z_prepass = true;
            pipe.settings.render_config.forward_plus.msaa_samples = msaa;
            let img = render_once(&mut pipe, &mut scene)?;
            let (psnr, mean) = rgb_parity(&base_ref, &img);
            ensure!(
                psnr >= min_psnr,
                "ForwardPlus {msaa}x PSNR {psnr:.2} dB < {min_psnr:.1} dB (mean diff {mean:.2}/255)"
            );
        }
    }

    // Real-time frame-by-frame live switching across Hybrid sub-paths and every compiled method.
    pipe.settings.stages = STAGE_ALL | STAGE_HEIGHT_FOG;
    for _ in 0..2 {
        pipe.settings.render_method = RenderMethod::Hybrid;
        pipe.settings.render_config.hybrid.resolve = HybridResolve::Fragment;
        pipe.settings.render_config.hybrid.enable_solid_hsr = false;
        pipe.render(&queue, &mut scene, cam, &view)?;

        pipe.settings.render_config.hybrid.resolve = HybridResolve::Auto;
        pipe.settings.render_config.hybrid.enable_solid_hsr = true;
        pipe.render(&queue, &mut scene, cam, &view)?;

        #[cfg(feature = "render-hybrid")]
        {
            pipe.settings.render_config.hybrid.resolve = HybridResolve::Compute;
            pipe.settings.render_config.hybrid.enable_solid_hsr = true;
            pipe.render(&queue, &mut scene, cam, &view)?;
        }

        #[cfg(feature = "render-forward-plus")]
        for msaa in [1, 4] {
            pipe.settings.render_method = RenderMethod::ForwardPlus;
            pipe.settings.render_config.forward_plus.z_prepass = true;
            pipe.settings.render_config.forward_plus.msaa_samples = msaa;
            pipe.render(&queue, &mut scene, cam, &view)?;
        }

        for &method in RenderMethod::all_available() {
            pipe.settings.render_method = method;
            pipe.render(&queue, &mut scene, cam, &view)?;
        }
    }
    let _ = read_pixels(&device, &queue, &target);

    let seen = errors.lock().unwrap_or_else(PoisonError::into_inner);
    ensure!(seen.is_empty(), "uncaptured wgpu errors: {seen:?}");
    Ok(())
}
