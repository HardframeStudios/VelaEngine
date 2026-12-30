//! Headless GPU + CPU SIMD benchmark runner for `examples/volumetrics.rs`.
//! Saves merged `"volumetrics"` results into `benchmarks/<date>_<commit>_<hardware>.{json,md}`.

use crate::{
    POST_PRESETS, PostMode, frame_height, frame_width, report,
    scene::{
        PRESET_COUNT, PRESETS, VolumetricWorld, apply_preset, build_world, step_post_camera,
        step_world,
    },
};
use anyhow::Result;
use std::time::Instant;
use vela::{
    devtools::{Value, json},
    gpu::wgpu as w,
    lighting::{LightingPipeline, LightingSettings, STAGE_ALL},
    simd_volumetric::{VolumetricSimdBench, run_volumetric_simd_benchmarks},
};

#[derive(Clone, Debug)]
pub struct VolumetricGpuRow {
    pub label: String,
    pub stages_mask: u32,
    pub cpu_ms_p50: f64,
    pub frame_ms_p50: f64,
    pub wall_fps: f64,
    pub god_rays_ms: Option<f64>,
    pub froxel_fog_ms: Option<f64>,
    pub lighting_ms: Option<f64>,
    pub total_ms: Option<f64>,
    pub visible_fog_volumes: u32,
    pub active_froxels: u32,
}

fn median(samples: &mut [f64]) -> Option<f64> {
    if samples.is_empty() {
        return None;
    }
    samples.sort_by(f64::total_cmp);
    Some(samples[samples.len() / 2])
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn opt_round3(v: Option<f64>) -> Value {
    match v {
        Some(x) => json!(round3(x)),
        None => Value::Null,
    }
}

pub struct VolumetricBenchCtx<'a> {
    pub info: &'a w::AdapterInfo,
    pub device: &'a w::Device,
    pub queue: &'a w::Queue,
    pub pipeline: &'a mut LightingPipeline,
    pub world: &'a mut VolumetricWorld,
    pub target_view: &'a w::TextureView,
    pub warmup: u32,
    pub frames: u32,
    pub save: bool,
    pub json_path: Option<&'a str>,
}

impl VolumetricBenchCtx<'_> {
    pub fn measure(&mut self, label: &str, settings: LightingSettings) -> Result<VolumetricGpuRow> {
        self.pipeline.settings = settings;
        self.pipeline.extractor.invalidate_static_shadows();

        for _ in 0..self.warmup {
            step_world(self.world, 1.0 / 60.0);
            self.pipeline.render(
                self.queue,
                &mut self.world.scene,
                self.world.camera,
                self.target_view,
            )?;
            self.device.poll(w::PollType::wait_indefinitely())?;
            let _ = self.pipeline.renderer.poll_timings();
        }

        let cap = self.frames as usize;
        let mut cpu_samples = Vec::with_capacity(cap);
        let mut frame_samples = Vec::with_capacity(cap);
        let mut gr_samples = Vec::with_capacity(cap);
        let mut fx_samples = Vec::with_capacity(cap);
        let mut lit_samples = Vec::with_capacity(cap);
        let mut tot_samples = Vec::with_capacity(cap);

        let wall_t0 = Instant::now();
        for _ in 0..self.frames {
            step_world(self.world, 1.0 / 60.0);
            let t0 = Instant::now();
            self.pipeline.render(
                self.queue,
                &mut self.world.scene,
                self.world.camera,
                self.target_view,
            )?;
            let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
            self.device.poll(w::PollType::wait_indefinitely())?;
            let frame_ms = t0.elapsed().as_secs_f64() * 1000.0;
            cpu_samples.push(cpu_ms);
            frame_samples.push(frame_ms);
            let tm = self.pipeline.renderer.poll_timings();
            if let Some(v) = tm.god_rays_ms {
                gr_samples.push(v);
            }
            if let Some(v) = tm.froxel_fog_ms {
                fx_samples.push(v);
            }
            if let Some(v) = tm.lighting_ms {
                lit_samples.push(v);
            }
            if let Some(v) = tm.total_ms() {
                tot_samples.push(v);
            }
        }
        let wall_s = wall_t0.elapsed().as_secs_f64().max(1e-6);

        Ok(VolumetricGpuRow {
            label: label.to_string(),
            stages_mask: settings.stages,
            cpu_ms_p50: median(&mut cpu_samples).unwrap_or(0.0),
            frame_ms_p50: median(&mut frame_samples).unwrap_or(0.0),
            wall_fps: f64::from(self.frames) / wall_s,
            god_rays_ms: median(&mut gr_samples),
            froxel_fog_ms: median(&mut fx_samples),
            lighting_ms: median(&mut lit_samples),
            total_ms: median(&mut tot_samples),
            visible_fog_volumes: self.pipeline.extractor.telemetry.visible_fog_volumes,
            active_froxels: self.pipeline.extractor.telemetry.active_froxels,
        })
    }
}

#[derive(Clone, Debug)]
pub struct PostBenchRow {
    pub final_extent: [u32; 2],
    pub last_feedback_ms: Option<f32>,
    pub label: String,
    pub submitted_cpu_ms_p50: f64,
    pub frame_wall_ms_p50: f64,
    pub cpu_delta_ms_p50: f64,
    pub frame_delta_ms_p50: f64,
}

impl VolumetricBenchCtx<'_> {
    fn measure_post(&mut self, mode: PostMode) -> Result<PostBenchRow> {
        *self.world = build_world()?;
        let mut settings = LightingSettings::default();
        apply_preset(&mut settings, PRESET_COUNT - 1, 12.0);
        self.pipeline.settings = settings;
        self.pipeline.extractor.invalidate_static_shadows();
        self.pipeline.post = None;
        mode.apply(self.pipeline);

        let run_frame =
            |ctx: &mut Self, sample: bool, cpu: &mut Vec<f64>, wall: &mut Vec<f64>| -> Result<()> {
                step_world(ctx.world, 1.0 / 60.0);
                step_post_camera(ctx.world, 0., 0.);
                ctx.pipeline.post_delta_seconds = 1.0 / 60.0;
                let t0 = Instant::now();
                ctx.pipeline.render(
                    ctx.queue,
                    &mut ctx.world.scene,
                    ctx.world.camera,
                    ctx.target_view,
                )?;
                let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
                ctx.device.poll(w::PollType::wait_indefinitely())?;
                let frame_ms = t0.elapsed().as_secs_f64() * 1000.0;
                if sample {
                    cpu.push(cpu_ms);
                    wall.push(frame_ms);
                }
                Ok(())
            };

        let mut cpu_samples = Vec::with_capacity(self.frames as usize);
        let mut wall_samples = Vec::with_capacity(self.frames as usize);
        for _ in 0..self.warmup {
            run_frame(self, false, &mut cpu_samples, &mut wall_samples)?;
        }
        for _ in 0..self.frames {
            run_frame(self, true, &mut cpu_samples, &mut wall_samples)?;
        }
        #[cfg(feature = "dynamic-resolution")]
        let last_feedback_ms = self
            .pipeline
            .post
            .as_ref()
            .and_then(|post| post.resolution.last_ms);
        #[cfg(not(feature = "dynamic-resolution"))]
        let last_feedback_ms = None;
        Ok(PostBenchRow {
            last_feedback_ms,
            final_extent: [
                self.pipeline.renderer.screen.width,
                self.pipeline.renderer.screen.height,
            ],
            label: mode.label().to_string(),
            submitted_cpu_ms_p50: median(&mut cpu_samples).unwrap_or(0.0),
            frame_wall_ms_p50: median(&mut wall_samples).unwrap_or(0.0),
            cpu_delta_ms_p50: 0.0,
            frame_delta_ms_p50: 0.0,
        })
    }
}

/// Controlled A/B benchmark across post off + every preset, reusing the same
/// deterministic world, lighting, and camera motion for each configuration.
pub fn run_post_benchmark(mut ctx: VolumetricBenchCtx<'_>) -> Result<()> {
    println!(
        "\n=== Vela Post-Processing A/B Benchmark ({} · {:?}, {}x{}, warmup={}, frames={}) ===",
        ctx.info.name,
        ctx.info.backend,
        frame_width(),
        frame_height(),
        ctx.warmup,
        ctx.frames
    );

    let mut rows = Vec::with_capacity(POST_PRESETS.len() + 1);
    rows.push(ctx.measure_post(PostMode::Off)?);
    let (base_cpu, base_wall) = (rows[0].submitted_cpu_ms_p50, rows[0].frame_wall_ms_p50);
    for &mode in POST_PRESETS {
        rows.push(ctx.measure_post(mode)?);
    }
    for row in rows.iter_mut().skip(1) {
        row.cpu_delta_ms_p50 = row.submitted_cpu_ms_p50 - base_cpu;
        row.frame_delta_ms_p50 = row.frame_wall_ms_p50 - base_wall;
    }

    println!(
        "\n{:<14} | {:>16} | {:>16} | {:>13} | {:>13}",
        "Post", "Sub CPU p50 ms", "Frame wall p50", "CPU vs Off", "Wall vs Off"
    );
    println!("{}", "-".repeat(84));
    for r in &rows {
        println!(
            "{:<14} | {:>16.2} | {:>16.2} | {:>+13.2} | {:>+13.2}",
            r.label,
            r.submitted_cpu_ms_p50,
            r.frame_wall_ms_p50,
            r.cpu_delta_ms_p50,
            r.frame_delta_ms_p50,
        );
        if let Some(ms) = r.last_feedback_ms {
            let [width, height] = r.final_extent;
            println!("  Last resolution feedback window: {ms:.2}ms; final scene: {width}x{height}");
        }
    }

    if ctx.save || ctx.json_path.is_some() {
        let payload = build_post_payload(&rows, &ctx);
        report::save_section(report::SaveRequest {
            info: ctx.info,
            resolution: [frame_width(), frame_height()],
            key: "post",
            payload,
            explicit_path: ctx.json_path,
            save_auto: ctx.save,
        })?;
    }
    Ok(())
}

fn build_post_payload(rows: &[PostBenchRow], ctx: &VolumetricBenchCtx<'_>) -> Value {
    let post_rows: Vec<Value> = rows
        .iter()
        .map(|r| {
            json!({
                "label": r.label,
                "final_scene_extent": r.final_extent,
                "last_resolution_feedback_ms": r.last_feedback_ms.map(f64::from).map(round3),
                "submitted_cpu_ms_p50": round3(r.submitted_cpu_ms_p50),
                "frame_wall_ms_p50": round3(r.frame_wall_ms_p50),
                "cpu_delta_ms_p50": round3(r.cpu_delta_ms_p50),
                "frame_delta_ms_p50": round3(r.frame_delta_ms_p50),
            })
        })
        .collect();
    json!({
        "controlled": {
            "lighting_preset": PRESETS[PRESET_COUNT - 1].short_name,
            "scene": "volumetrics canyon",
            "camera_motion": "deterministic gentle pan/yaw toward sun, hero orb, and lanterns",
            "warmup": ctx.warmup,
            "frames": ctx.frames,
            "resolution": [frame_width(), frame_height()],
        },
        "rows": post_rows,
    })
}

pub fn run_volumetrics_benchmark(mut ctx: VolumetricBenchCtx<'_>) -> Result<()> {
    println!(
        "\n=== Vela Volumetric & Fog Benchmark ({} · {:?}, {}x{}, warmup={}, frames={}) ===",
        ctx.info.name,
        ctx.info.backend,
        frame_width(),
        frame_height(),
        ctx.warmup,
        ctx.frames
    );

    let mut rows = Vec::with_capacity(PRESET_COUNT + 1);
    let baseline = LightingSettings {
        stages: STAGE_ALL,
        fog_density: 0.0,
        ..LightingSettings::default()
    };
    rows.push(ctx.measure("0: Baseline (No Volumetrics)", baseline)?);

    for (idx, preset) in PRESETS.iter().enumerate().take(PRESET_COUNT) {
        let mut s = LightingSettings::default();
        apply_preset(&mut s, idx, 12.0);
        rows.push(ctx.measure(preset.short_name, s)?);
    }

    println!(
        "\n{:<30} | {:>7} | {:>7} | {:>6} | {:>7} | {:>7} | {:>7} | {:>7}",
        "Preset", "CPU ms", "Frm ms", "FPS", "GodRay", "Froxel", "Light", "GPU Tot"
    );
    println!("{}", "-".repeat(100));
    let fmt = |v: Option<f64>| v.map_or_else(|| "--".to_string(), |x| format!("{x:.2}"));
    for r in &rows {
        println!(
            "{:<30} | {:>7.2} | {:>7.2} | {:>6.1} | {:>7} | {:>7} | {:>7} | {:>7}",
            r.label,
            r.cpu_ms_p50,
            r.frame_ms_p50,
            r.wall_fps,
            fmt(r.god_rays_ms),
            fmt(r.froxel_fog_ms),
            fmt(r.lighting_ms),
            fmt(r.total_ms),
        );
    }

    let simd = run_volumetric_simd_benchmarks();
    print_simd_bench(&simd);

    if ctx.save || ctx.json_path.is_some() {
        let payload = build_payload(&rows, &simd);
        report::save_section(report::SaveRequest {
            info: ctx.info,
            resolution: [frame_width(), frame_height()],
            key: "volumetrics",
            payload,
            explicit_path: ctx.json_path,
            save_auto: ctx.save,
        })?;
    }
    Ok(())
}

pub fn print_simd_bench(b: &VolumetricSimdBench) {
    println!("\n=== CPU Volumetric SIMD Micro-benchmarks ({}) ===", b.isa);
    println!(
        "  exp2 + erf (1M floats):        scalar {:>7.3} ms | SIMD {:>7.3} ms | {:>5.2}x speedup",
        b.transcendentals_scalar_ms, b.transcendentals_simd_ms, b.transcendentals_speedup
    );
    println!(
        "  Dual-Height + Mie23 (1280x720): scalar {:>7.3} ms | SIMD {:>7.3} ms | {:>5.2}x speedup",
        b.height_fog_scalar_ms, b.height_fog_simd_ms, b.height_fog_speedup
    );
    println!(
        "  Height fog (64 camera tiles):  scalar {:>7.3} ms | SIMD {:>7.3} ms | {:>5.2}x speedup",
        b.height_tiles_scalar_ms, b.height_tiles_simd_ms, b.height_tiles_speedup
    );
    println!(
        "  LFV 3-stage Z->Y->X (256 vols): scalar {:>7.3} ms | SIMD {:>7.3} ms | {:>5.2}x speedup (2D dedup hits: {})",
        b.lfv_cull_scalar_ms, b.lfv_cull_simd_ms, b.lfv_cull_speedup, b.lfv_dedup_hits
    );
    println!(
        "  LFV 4K (240x135 tiles):        scalar {:>7.3} ms | SIMD {:>7.3} ms | {:>5.2}x speedup",
        b.lfv_4k_scalar_ms, b.lfv_4k_simd_ms, b.lfv_4k_speedup
    );
    println!(
        "  Froxel phi1 integ (80x45x64):   scalar {:>7.3} ms | SIMD {:>7.3} ms | {:>5.2}x speedup",
        b.froxel_integrate_scalar_ms, b.froxel_integrate_simd_ms, b.froxel_integrate_speedup
    );
}

fn build_payload(rows: &[VolumetricGpuRow], simd: &VolumetricSimdBench) -> Value {
    let gpu_rows: Vec<Value> = rows
        .iter()
        .map(|r| {
            json!({
                "label": r.label,
                "stages_mask": r.stages_mask,
                "cpu_ms_p50": round3(r.cpu_ms_p50),
                "frame_ms_p50": round3(r.frame_ms_p50),
                "wall_fps": (r.wall_fps * 10.0).round() / 10.0,
                "god_rays_ms": opt_round3(r.god_rays_ms),
                "froxel_fog_ms": opt_round3(r.froxel_fog_ms),
                "lighting_ms": opt_round3(r.lighting_ms),
                "total_ms": opt_round3(r.total_ms),
                "visible_fog_volumes": r.visible_fog_volumes,
                "active_froxels": r.active_froxels,
            })
        })
        .collect();
    json!({
        "gpu_presets": gpu_rows,
        "simd_micro": {
            "isa": simd.isa,
            "transcendentals_scalar_ms": round3(simd.transcendentals_scalar_ms),
            "transcendentals_simd_ms": round3(simd.transcendentals_simd_ms),
            "transcendentals_speedup": (simd.transcendentals_speedup * 100.0).round() / 100.0,
            "height_fog_scalar_ms": round3(simd.height_fog_scalar_ms),
            "height_fog_simd_ms": round3(simd.height_fog_simd_ms),
            "height_fog_speedup": (simd.height_fog_speedup * 100.0).round() / 100.0,
            "height_tiles_scalar_ms": round3(simd.height_tiles_scalar_ms),
            "height_tiles_simd_ms": round3(simd.height_tiles_simd_ms),
            "height_tiles_speedup": (simd.height_tiles_speedup * 100.0).round() / 100.0,
            "lfv_cull_scalar_ms": round3(simd.lfv_cull_scalar_ms),
            "lfv_cull_simd_ms": round3(simd.lfv_cull_simd_ms),
            "lfv_cull_speedup": (simd.lfv_cull_speedup * 100.0).round() / 100.0,
            "lfv_dedup_hits": simd.lfv_dedup_hits,
            "lfv_4k_scalar_ms": round3(simd.lfv_4k_scalar_ms),
            "lfv_4k_simd_ms": round3(simd.lfv_4k_simd_ms),
            "lfv_4k_speedup": (simd.lfv_4k_speedup * 100.0).round() / 100.0,
            "froxel_integrate_scalar_ms": round3(simd.froxel_integrate_scalar_ms),
            "froxel_integrate_simd_ms": round3(simd.froxel_integrate_simd_ms),
            "froxel_integrate_speedup": (simd.froxel_integrate_speedup * 100.0).round() / 100.0,
        }
    })
}
