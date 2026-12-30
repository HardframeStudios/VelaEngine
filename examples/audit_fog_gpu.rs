//! Audit probe (branch agent/audit-fog only): headless GPU renders of the volumetrics scene
//! for before/after shader comparisons and the froxel resize check.
//!   audit_fog_gpu render <preset> <debug 0|10|11> <frames> <w> <h> <out.ppm> [stage_off_mask]
//!   audit_fog_gpu resize <preset> <w0> <h0> <w1> <h1> <frames> <out_resized.ppm> <out_fresh.ppm>
//! DevTools: the volumetrics example's bridge is not needed for a headless probe; the
//! `devtools` feature stays enabled through `required-features`.

#[path = "atom_sim/readback.rs"]
pub mod readback;
#[path = "volumetrics_sim/scene.rs"]
pub mod scene;

use anyhow::{Context, Result, bail};
use scene::{apply_preset, build_world, step_world};
use vela::{
    gpu::wgpu as w,
    lighting::{DebugView, LightingPipeline},
};

struct Gpu {
    device: w::Device,
    queue: w::Queue,
}

fn gpu() -> Result<Gpu> {
    let instance = w::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&w::RequestAdapterOptions {
        power_preference: w::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .context("request GPU adapter")?;
    let (device, queue) = pollster::block_on(vela::gpu::request_device(&adapter))?;
    Ok(Gpu { device, queue })
}

fn target(g: &Gpu, wd: u32, ht: u32) -> (w::Texture, w::TextureView) {
    let tex = g.device.create_texture(&w::TextureDescriptor {
        label: Some("audit fog target"),
        size: w::Extent3d {
            width: wd,
            height: ht,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format: w::TextureFormat::Rgba8UnormSrgb,
        usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&w::TextureViewDescriptor::default());
    (tex, view)
}

fn debug_of(v: u32) -> DebugView {
    match v {
        10 => DebugView::FogTransmittance,
        11 => DebugView::VolumetricInscatter,
        _ => DebugView::Lit,
    }
}

fn arg<T: std::str::FromStr>(a: &[String], i: usize) -> Result<T> {
    a.get(i)
        .with_context(|| format!("missing argument {i}"))?
        .parse::<T>()
        .map_err(|_| anyhow::anyhow!("bad argument {i}"))
}

fn render(a: &[String]) -> Result<()> {
    let preset: usize = arg(a, 2)?;
    let debug: u32 = arg(a, 3)?;
    let frames: u32 = arg(a, 4)?;
    let (wd, ht): (u32, u32) = (arg(a, 5)?, arg(a, 6)?);
    let out = a.get(7).context("missing out path")?;
    let off: u32 = a.get(8).map_or(Ok(0), |s| s.parse::<u32>()).unwrap_or(0);
    let g = gpu()?;
    let (tex, view) = target(&g, wd, ht);
    let mut world = build_world()?;
    let mut pipeline = LightingPipeline::new(
        &g.device,
        &g.queue,
        w::TextureFormat::Rgba8UnormSrgb,
        wd,
        ht,
        2048,
    );
    apply_preset(&mut pipeline.settings, preset, 12.0);
    pipeline.settings.stages &= !off;
    pipeline.settings.debug_view = debug_of(debug);
    for _ in 0..frames {
        step_world(&mut world, 1.0 / 60.0);
        pipeline.render(&g.queue, &mut world.scene, world.camera, &view)?;
        g.device.poll(w::PollType::wait_indefinitely())?;
    }
    readback::save(&g.device, &g.queue, &tex, out)
}

fn resize(a: &[String]) -> Result<()> {
    let preset: usize = arg(a, 2)?;
    let (w0, h0, w1, h1): (u32, u32, u32, u32) = (arg(a, 3)?, arg(a, 4)?, arg(a, 5)?, arg(a, 6)?);
    let frames: u32 = arg(a, 7)?;
    let out_resized = a.get(8).context("missing out_resized")?;
    let out_fresh = a.get(9).context("missing out_fresh")?;
    let g = gpu()?;
    let fmt = w::TextureFormat::Rgba8UnormSrgb;
    // Run 1: `frames` at (w0,h0), then `frames` at (w1,h1) on the same pipeline.
    {
        let (_t0, v0) = target(&g, w0, h0);
        let (t1, v1) = target(&g, w1, h1);
        let mut world = build_world()?;
        let mut p = LightingPipeline::new(&g.device, &g.queue, fmt, w0, h0, 2048);
        apply_preset(&mut p.settings, preset, 12.0);
        for (v, n) in [(&v0, frames), (&v1, frames)] {
            for _ in 0..n {
                step_world(&mut world, 1.0 / 60.0);
                p.render(&g.queue, &mut world.scene, world.camera, v)?;
                g.device.poll(w::PollType::wait_indefinitely())?;
            }
        }
        readback::save(&g.device, &g.queue, &t1, out_resized)?;
    }
    // Run 2: fresh pipeline, 2 * `frames` at (w1,h1) with the same world steps.
    let (t1, v1) = target(&g, w1, h1);
    let mut world = build_world()?;
    let mut p = LightingPipeline::new(&g.device, &g.queue, fmt, w1, h1, 2048);
    apply_preset(&mut p.settings, preset, 12.0);
    for _ in 0..2 * frames {
        step_world(&mut world, 1.0 / 60.0);
        p.render(&g.queue, &mut world.scene, world.camera, &v1)?;
        g.device.poll(w::PollType::wait_indefinitely())?;
    }
    readback::save(&g.device, &g.queue, &t1, out_fresh)
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("render") => render(&a),
        Some("resize") => resize(&a),
        _ => bail!("usage: audit_fog_gpu render|resize ..."),
    }
}
