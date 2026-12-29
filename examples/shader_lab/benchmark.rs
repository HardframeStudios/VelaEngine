//! Headless compiler latency micro-benchmark, GPU render pass p50/p95 benchmark
//! (Built-in Trusted `scene.glsl` vs Runtime GLSL `#version 450` vs Runtime TSL `NodeMaterial`),
//! and pixel-accurate GLSL-vs-TSL PSNR parity verification.

use crate::{
    HEIGHT, Options, ShaderLab, WIDTH,
    materials::{compile_custom_glsl, compile_custom_tsl},
    readback,
};
use anyhow::Result;
use std::time::Instant;
use vela::{
    gpu::{self, PassTimer, Renderer, wgpu as w},
    prelude::Vec3,
    shader::{CompiledShader, ShaderError},
};

pub const COMPILE_WARMUP: usize = 10;
pub const COMPILE_ITERS: usize = 100;
pub const GPU_WARMUP_FRAMES: u32 = 8;

#[derive(Clone, Copy, Debug)]
pub struct CompileStats {
    pub median_us: f64,
    pub p95_us: f64,
    pub wgsl_bytes: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct GpuBenchStats {
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub used_timestamps: bool,
}

pub struct GpuBenchCtx<'a> {
    pub device: &'a w::Device,
    pub queue: &'a w::Queue,
    pub target_view: &'a w::TextureView,
    pub depth_view: &'a w::TextureView,
    pub clear: Vec3,
    pub timer: &'a mut Option<PassTimer>,
}

/// Nearest-rank percentile from a non-empty sorted slice (`p` in `[0.0, 1.0]`).
pub fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p.clamp(0.0, 1.0)).round() as usize;
    sorted.get(idx).copied().unwrap_or(0.0)
}

pub fn bench_compile(
    warmup: usize,
    iters: usize,
    mut compile_fn: impl FnMut() -> Result<CompiledShader, ShaderError>,
) -> Result<CompileStats> {
    let mut wgsl_bytes = 0usize;
    for _ in 0..warmup {
        let compiled = compile_fn()?;
        wgsl_bytes = compiled.wgsl.len();
    }
    let mut samples_us = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let compiled = compile_fn()?;
        samples_us.push(t0.elapsed().as_secs_f64() * 1e6);
        wgsl_bytes = compiled.wgsl.len();
    }
    samples_us.sort_by(f64::total_cmp);
    Ok(CompileStats {
        median_us: percentile_sorted(&samples_us, 0.50),
        p95_us: percentile_sorted(&samples_us, 0.95),
        wgsl_bytes,
    })
}

pub fn bench_gpu_pass(
    ctx: &mut GpuBenchCtx<'_>,
    renderer: &Renderer,
    frames: u32,
) -> Result<GpuBenchStats> {
    for _ in 0..GPU_WARMUP_FRAMES {
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        renderer.draw_shadows(&mut encoder);
        {
            let mut pass = gpu::begin_pass_fast(
                &mut encoder,
                ctx.target_view,
                ctx.depth_view,
                ctx.clear,
                None,
            );
            renderer.draw(&mut pass);
        }
        ctx.queue.submit([encoder.finish()]);
    }
    ctx.device.poll(w::PollType::wait_indefinitely())?;
    if let Some(t) = ctx.timer.as_mut() {
        let _ = t.take_ms();
    }

    let mut samples_ms = Vec::with_capacity(frames as usize);
    let mut used_timestamps = false;
    for _ in 0..frames {
        let t0 = Instant::now();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        renderer.draw_shadows(&mut encoder);
        {
            let ts = ctx.timer.as_ref().and_then(PassTimer::writes);
            let mut pass =
                gpu::begin_pass_fast(&mut encoder, ctx.target_view, ctx.depth_view, ctx.clear, ts);
            renderer.draw(&mut pass);
        }
        if let Some(t) = ctx.timer.as_mut() {
            t.resolve(&mut encoder);
        }
        ctx.queue.submit([encoder.finish()]);
        ctx.device.poll(w::PollType::wait_indefinitely())?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        if let Some(gpu_ms) = ctx.timer.as_mut().and_then(PassTimer::take_ms) {
            used_timestamps = true;
            samples_ms.push(gpu_ms);
        } else {
            samples_ms.push(wall_ms);
        }
    }
    samples_ms.sort_by(f64::total_cmp);
    Ok(GpuBenchStats {
        p50_ms: percentile_sorted(&samples_ms, 0.50),
        p95_ms: percentile_sorted(&samples_ms, 0.95),
        used_timestamps,
    })
}

#[cfg(feature = "pbr")]
pub fn bench_orm() -> Result<[f64; 2]> {
    use std::hint::black_box;
    const PIXELS: usize = 512 * 512;
    let planes = [vec![205; PIXELS], vec![81; PIXELS], vec![183; PIXELS]];
    let mut pixels = vec![[0; 4]; PIXELS];
    let mut medians = [0.; 2];
    for (variant, median) in medians.iter_mut().enumerate() {
        let mut samples = Vec::with_capacity(101);
        for _ in 0..101 {
            let [a, r, m] = black_box(&planes);
            let start = Instant::now();
            if variant == 0 {
                for (((pixel, &ao), &rough), &metal) in pixels.iter_mut().zip(a).zip(r).zip(m) {
                    *pixel = [ao, rough, metal, 255];
                }
            } else {
                vela::texture::pack_orm(&mut pixels, a, r, m)?;
            }
            black_box(&pixels);
            samples.push(start.elapsed().as_secs_f64() * 1e6);
        }
        samples.sort_by(f64::total_cmp);
        *median = percentile_sorted(&samples, 0.5);
    }
    Ok(medians)
}

#[cfg(feature = "ibl")]
pub fn bench_probe() -> Result<f64> {
    use std::hint::black_box;
    let sky: Vec<_> = (0..128 * 64)
        .map(|i| [i as f32 / 8192., 0.75, 2.])
        .collect();
    let mut samples = Vec::with_capacity(11);
    for _ in 0..11 {
        let start = Instant::now();
        let probe = vela::lighting::ibl::Probe::bake(black_box(&sky), [128, 64], 64, 128)
            .ok_or_else(|| anyhow::anyhow!("invalid benchmark probe"))?;
        black_box(probe);
        samples.push(start.elapsed().as_secs_f64() * 1000.);
    }
    samples.sort_by(f64::total_cmp);
    Ok(percentile_sorted(&samples, 0.5))
}

pub fn run_benchmark(opts: Options) -> Result<()> {
    let frames = opts.frames.unwrap_or(60).max(1);
    let output = opts.output.clone();

    let tsl_compile = bench_compile(COMPILE_WARMUP, COMPILE_ITERS, compile_custom_tsl)?;
    let glsl_compile = bench_compile(COMPILE_WARMUP, COMPILE_ITERS, compile_custom_glsl)?;
    let speedup = glsl_compile.median_us / tsl_compile.median_us.max(0.001);

    let instance = w::Instance::new(vela::gpu::instance_descriptor());
    let adapter = pollster::block_on(vela::gpu::request_adapter(
        &instance,
        &w::RequestAdapterOptions {
            power_preference: w::PowerPreference::HighPerformance,
            ..Default::default()
        },
    ))?;
    let info = adapter.get_info();
    let format = w::TextureFormat::Rgba8UnormSrgb;

    let mut headless_opts = opts;
    headless_opts.headless = true;
    let mut lab = ShaderLab::new(headless_opts, &adapter, format, WIDTH, HEIGHT)?;

    let target_tex = lab.device.create_texture(&w::TextureDescriptor {
        label: Some("shader lab bench target"),
        size: w::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format,
        usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target_tex.create_view(&Default::default());

    let use_shadow = lab.prepare_scene(WIDTH, HEIGHT)?;
    let shadow_ref = use_shadow.then_some(&lab.shadow_list);

    lab.renderer_builtin.time_seconds = lab.anim_time;
    lab.renderer_builtin
        .prepare(&lab.queue, &lab.view, lab.light, shadow_ref)?;
    lab.renderer_glsl.time_seconds = lab.anim_time;
    lab.renderer_glsl
        .prepare(&lab.queue, &lab.view, lab.light, shadow_ref)?;
    lab.renderer_tsl.time_seconds = lab.anim_time;
    lab.renderer_tsl
        .prepare(&lab.queue, &lab.view, lab.light, shadow_ref)?;

    let clear = lab.gallery.scene.background;
    #[cfg(any(feature = "texture-rgba8", feature = "ktx2"))]
    if let Some(renderer) = &mut lab.renderer_textured {
        renderer.time_seconds = lab.anim_time;
        renderer.prepare(&lab.queue, &lab.view, lab.light, shadow_ref)?;
    }
    #[cfg(all(feature = "pbr", feature = "texture-rgba8"))]
    lab.renderer_pbr
        .prepare(&lab.queue, &lab.view, lab.light, shadow_ref)?;
    let results = {
        let mut ctx = GpuBenchCtx {
            device: &lab.device,
            queue: &lab.queue,
            target_view: &target_view,
            depth_view: &lab.depth,
            clear,
            timer: &mut lab.timer,
        };
        let mut passes = Vec::with_capacity(7);
        passes.push((
            "Built-in scene.glsl",
            bench_gpu_pass(&mut ctx, &lab.renderer_builtin, frames)?,
        ));
        #[cfg(any(feature = "texture-rgba8", feature = "ktx2"))]
        if let Some(renderer) = &lab.renderer_textured {
            passes.push((
                "Textured atmosphere",
                bench_gpu_pass(&mut ctx, renderer, frames)?,
            ));
        }
        #[cfg(all(feature = "pbr", feature = "texture-rgba8"))]
        passes.push((
            "Standard PBR maps",
            bench_gpu_pass(&mut ctx, &lab.renderer_pbr, frames)?,
        ));
        passes.push((
            "Runtime GLSL #version 450",
            bench_gpu_pass(&mut ctx, &lab.renderer_glsl, frames)?,
        ));
        passes.push((
            "Runtime TSL NodeMaterial",
            bench_gpu_pass(&mut ctx, &lab.renderer_tsl, frames)?,
        ));
        #[cfg(all(feature = "advanced-lighting", feature = "texture-rgba8"))]
        {
            let mut samples = Vec::with_capacity(frames as usize);
            let mut gpu = Vec::with_capacity(frames as usize);
            for i in 0..frames + GPU_WARMUP_FRAMES {
                let start = Instant::now();
                lab.lighting.render(
                    &lab.queue,
                    &mut lab.gallery.scene,
                    lab.gallery.camera,
                    &target_view,
                )?;
                lab.device.poll(w::PollType::wait_indefinitely())?;
                if i >= GPU_WARMUP_FRAMES {
                    samples.push(start.elapsed().as_secs_f64() * 1000.);
                    if let Some(ms) = lab.lighting.extractor.telemetry.timings.total_ms() {
                        gpu.push(ms);
                    }
                }
            }
            if !gpu.is_empty() {
                gpu.sort_by(f64::total_cmp);
                passes.push((
                    "Lit PBR (sum of GPU stages)",
                    GpuBenchStats {
                        p50_ms: percentile_sorted(&gpu, 0.5),
                        p95_ms: percentile_sorted(&gpu, 0.95),
                        used_timestamps: true,
                    },
                ));
            }
            samples.sort_by(f64::total_cmp);
            passes.push((
                "Lit PBR frame (sync wall)",
                GpuBenchStats {
                    p50_ms: percentile_sorted(&samples, 0.5),
                    p95_ms: percentile_sorted(&samples, 0.95),
                    used_timestamps: false,
                },
            ));
        }
        passes
    };

    let parity = lab.measure_parity()?;

    let timing_src = if results.iter().all(|(_, stats)| stats.used_timestamps) {
        "GPU timestamp"
    } else if results.iter().any(|(_, s)| s.used_timestamps) {
        "GPU timestamp except sync wall rows"
    } else {
        "sync wall-clock"
    };

    println!("=============================================================================");
    println!(
        " VELA SHADER LAB BENCHMARK  |  {} ({:?})",
        info.name, info.backend
    );
    println!(
        " Viewport: {WIDTH}x{HEIGHT}  |  Compile iters: {COMPILE_ITERS}  |  GPU frames: {frames} ({timing_src})"
    );
    println!("=============================================================================");
    println!(" [1] Shader Compile Time (Common scene_contract -> Validated WGSL)");
    println!(
        "   {:<30} {:>11} {:>11} {:>11} {:>10}",
        "Frontend", "Median (us)", "p95 (us)", "WGSL (B)", "Speedup"
    );
    println!(
        "   {:<30} {:>11.1} {:>11.1} {:>11} {:>9.2}x",
        "TSL NodeMaterial (Rust Arena)",
        tsl_compile.median_us,
        tsl_compile.p95_us,
        tsl_compile.wgsl_bytes,
        speedup
    );
    println!(
        "   {:<30} {:>11.1} {:>11.1} {:>11} {:>10}",
        "GLSL #version 450 (Naga)",
        glsl_compile.median_us,
        glsl_compile.p95_us,
        glsl_compile.wgsl_bytes,
        "1.00x"
    );
    println!("-----------------------------------------------------------------------------");
    println!(" [2] GPU Render Pass (SharedGpuScene + 2048px Directional Shadow Map)");
    println!(
        "   {:<34} {:>12} {:>12}",
        "Pipeline", "p50 (ms)", "p95 (ms)"
    );
    for (name, stats) in &results {
        println!(
            "   {name:<34} {:>12.4} {:>12.4}",
            stats.p50_ms, stats.p95_ms
        );
    }
    #[cfg(feature = "packed-vertices")]
    let packing = crate::packing::benchmark()?;
    #[cfg(feature = "pbr")]
    let orm = bench_orm()?;
    #[cfg(feature = "pbr")]
    println!(
        "   ORM 512x512 p50 (us): iterator {:.2}, pack_orm {:.2}",
        orm[0], orm[1]
    );
    #[cfg(feature = "ibl")]
    let probe_ms = bench_probe()?;
    #[cfg(feature = "ibl")]
    println!("   IBL bake 64px, 128 samples p50: {probe_ms:.3} ms");
    if lab.opts.save {
        use vela::devtools::json;
        let rows: Vec<_> = results
            .iter()
            .map(|(name, s)| {
                json!({
                    "pipeline": name, "p50_ms": s.p50_ms, "p95_ms": s.p95_ms,
                })
            })
            .collect();
        let payload = json!({"frames": frames, "timing": timing_src, "rows": rows});
        #[cfg(feature = "packed-vertices")]
        let payload = {
            let mut data = payload;
            data["packing"] = packing;
            data
        };
        #[cfg(feature = "pbr")]
        let payload = {
            let mut data = payload;
            data["orm_512_p50_us"] = json!({"iterator": orm[0], "pack_orm": orm[1]});
            data
        };
        #[cfg(feature = "ibl")]
        let payload = {
            let mut data = payload;
            data["ibl_64_128_p50_ms"] = json!(probe_ms);
            data
        };
        crate::report::save_section(crate::report::SaveRequest {
            info: &info,
            resolution: [WIDTH, HEIGHT],
            key: "shaders",
            payload,
            explicit_path: None,
            save_auto: true,
        })?;
    }
    println!("-----------------------------------------------------------------------------");
    println!(" [3] Visual Parity (Full-Frame Offscreen GLSL vs TSL Readback)");
    println!(
        "   PSNR: {}  |  Mean |delta|: {:.4}/255  |  Max ch delta: {}  |  Non-black: {:.1}% ({} px)",
        parity.psnr(),
        parity.mean_abs_diff,
        parity.max_channel_diff,
        parity.non_black_pct,
        parity.pixels
    );
    println!("=============================================================================");

    if let Some(path) = output {
        lab.paused = true;
        lab.draw(&target_view, WIDTH, HEIGHT, true)?;
        readback::save_texture_ppm(&lab.device, &lab.queue, &target_tex, &path)?;
    }
    Ok(())
}
