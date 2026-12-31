//! End-to-end GPU parity & real-time switching tests across all compiled `RenderMethod` variants.
#![cfg(all(
    feature = "render-forward-plus",
    feature = "render-visibility-true",
    feature = "render-hybrid",
    feature = "lighting",
    not(target_arch = "wasm32")
))]

use crate::{
    forward_plus::{parity_scene, rgb_parity},
    support::{self, read_pixels},
};
use anyhow::{Result, ensure};
use std::sync::{Arc, Mutex, PoisonError};
use vela::{
    gpu::wgpu as w,
    lighting::{
        HybridQuality, LightingPipeline, RenderMethod, STAGE_ALL, STAGE_HEIGHT_FOG, gpu::Occlusion,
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

    pipe.settings.render_method = RenderMethod::VisibilityPrepass;
    let ref_rgba = render_once(&mut pipe, &mut scene)?;

    // Check every compiled rendering method against VisibilityPrepass reference.
    let checks: &[(RenderMethod, Option<HybridQuality>, f64)] = &[
        (RenderMethod::DeferredTiled, None, 55.0),
        (RenderMethod::VisTileCompute, None, 55.0),
        (RenderMethod::CoarseVrs, None, 34.0),
        (RenderMethod::HybridRaster, None, 55.0),
        (RenderMethod::TrueVisibility, None, 55.0),
        (RenderMethod::Hybrid, Some(HybridQuality::Exact), 42.0),
        (RenderMethod::Hybrid, Some(HybridQuality::Balanced), 38.0),
        (RenderMethod::Hybrid, Some(HybridQuality::Performance), 33.5),
    ];

    for &(method, quality, min_psnr) in checks {
        pipe.settings.render_method = method;
        if let Some(q) = quality {
            pipe.settings.render_config.hybrid.quality = q;
        }
        let img = render_once(&mut pipe, &mut scene)?;
        let (psnr, mean) = rgb_parity(&ref_rgba, &img);
        ensure!(
            psnr >= min_psnr,
            "{method:?} ({quality:?}) PSNR {psnr:.2} dB < {min_psnr:.1} dB (mean diff {mean:.2}/255)"
        );
    }

    // Real-time frame-by-frame cycling across every compiled method (2 full loops).
    for _ in 0..2 {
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
