//! Multi-scenario x multi-method x multi-resolution headless benchmark runner,
//! real-time method switching stress test, Markdown tables, Pareto summary, and JSON export.

use crate::{
    metrics::{ImageQuality, ReadbackScratch, Stats, compute_image_quality, median_opt},
    scenes::{BuiltScenario, ScenarioConfig, ScenarioId, build_scenario, set_orbit_camera},
};
use anyhow::{Context, Result, ensure};
use vela::{
    devtools::{Value, json, serde_json},
    gpu::wgpu as w,
    lighting::{
        LightingPipeline, PassTimings, RenderMethod, RenderMethodConfig, RenderMethodStats,
    },
    time::Instant,
};

/// Standard multi-resolution sweep (`--res-sweep`).
pub const RES_SWEEP: [[u32; 2]; 3] = [[1280, 720], [1920, 1080], [2560, 1440]];

/// Quality tier grouping for Pareto comparison tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QualityTier {
    Reference,
    Exact,
    Balanced,
    Legacy,
}

impl QualityTier {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Reference => "Ref",
            Self::Exact => "Exact",
            Self::Balanced => "Bal",
            Self::Legacy => "LDR",
        }
    }
}

/// One rendering method + configuration variant benchmarked in the matrix.
#[derive(Clone, Debug)]
pub struct MethodVariant {
    pub key: String,
    pub label: String,
    pub tier: QualityTier,
    pub method: RenderMethod,
    pub config: RenderMethodConfig,
}

/// Build the full ordered list of compiled benchmark variants, optionally filtered to `only`.
/// Always keeps `VisibilityPrepass` first as the quality reference baseline.
pub fn build_variants(only: Option<RenderMethod>) -> Vec<MethodVariant> {
    let mut all = Vec::with_capacity(14);
    let base = RenderMethodConfig::default();
    let mut add = |key: &str, label: &str, tier, method, config| {
        all.push(MethodVariant {
            key: key.into(),
            label: label.into(),
            tier,
            method,
            config,
        });
    };

    add(
        "vis-prepass",
        "VisPrepass (Ref)",
        QualityTier::Reference,
        RenderMethod::VisibilityPrepass,
        base,
    );
    add(
        "forward-ldr",
        "ForwardLdr",
        QualityTier::Legacy,
        RenderMethod::ForwardLdr,
        base,
    );

    #[cfg(feature = "render-forward-plus")]
    {
        let mut c1 = base;
        c1.forward_plus.depth_prepass = true;
        c1.forward_plus.msaa_samples = 1;
        add(
            "forward-plus-1x",
            "Forward+ (1x Z-Prepass)",
            QualityTier::Exact,
            RenderMethod::ForwardPlus,
            c1,
        );
        let mut c4 = c1;
        c4.forward_plus.msaa_samples = 4;
        add(
            "forward-plus-4x",
            "Forward+ (4x MSAA)",
            QualityTier::Exact,
            RenderMethod::ForwardPlus,
            c4,
        );
    }

    #[cfg(feature = "render-deferred-tiled")]
    {
        let mut c = base;
        c.deferred_tiled.use_25d_mask = true;
        c.deferred_tiled.max_tile_lights = 256;
        add(
            "deferred-tiled",
            "DeferredTiled (2.5D LDS)",
            QualityTier::Exact,
            RenderMethod::DeferredTiled,
            c,
        );
    }

    #[cfg(feature = "render-vis-compute")]
    {
        let mut ce = base;
        ce.vis_compute.coarse_sky_clouds = false;
        ce.vis_compute.split_fast_opaque = true;
        add(
            "vis-compute-exact",
            "VisTileCompute (Exact)",
            QualityTier::Exact,
            RenderMethod::VisTileCompute,
            ce,
        );
        let mut cs = ce;
        cs.vis_compute.coarse_sky_clouds = true;
        add(
            "vis-compute-sky",
            "VisTileCompute (CoarseSky)",
            QualityTier::Balanced,
            RenderMethod::VisTileCompute,
            cs,
        );
    }

    #[cfg(feature = "render-vrs-coarse")]
    add(
        "coarse-vrs",
        "CoarseVrs (Balanced)",
        QualityTier::Balanced,
        RenderMethod::CoarseVrs,
        base,
    );

    #[cfg(feature = "render-sw-raster")]
    add(
        "sw-raster",
        "HybridRaster (SW+HW)",
        QualityTier::Exact,
        RenderMethod::HybridRaster,
        base,
    );

    #[cfg(feature = "render-visibility-true")]
    add(
        "true-vis",
        "TrueVisibility (Analytic)",
        QualityTier::Exact,
        RenderMethod::TrueVisibility,
        base,
    );

    #[cfg(feature = "render-hybrid")]
    {
        use vela::lighting::HybridQuality;
        for (k, l, t, q) in [
            (
                "hybrid-exact",
                "Hybrid (Exact)",
                QualityTier::Exact,
                HybridQuality::Exact,
            ),
            (
                "hybrid-balanced",
                "Hybrid (Balanced)",
                QualityTier::Balanced,
                HybridQuality::Balanced,
            ),
            (
                "hybrid-perf",
                "Hybrid (Perf)",
                QualityTier::Balanced,
                HybridQuality::Performance,
            ),
        ] {
            let mut c = base;
            c.hybrid.quality = q;
            add(k, l, t, RenderMethod::Hybrid, c);
        }
    }

    if let Some(filter) = only {
        all.retain(|v| v.tier == QualityTier::Reference || v.method == filter);
    }
    all
}

/// Top-level configuration for the headless benchmark suite.
#[derive(Clone, Debug)]
pub struct BenchConfig {
    pub scenarios: Vec<ScenarioId>,
    pub resolutions: Vec<[u32; 2]>,
    pub method_filter: Option<RenderMethod>,
    pub scenario_cfg: ScenarioConfig,
    pub warmup: u32,
    pub frames: u32,
    pub moving: bool,
    pub run_switch_test: bool,
    pub json_path: Option<String>,
}

/// Median per-stage GPU timings in milliseconds (`Shd/Pre/Grid/AO/Cnt/Rays/Lit/AA`).
#[derive(Clone, Copy, Debug, Default)]
pub struct StageBreakdownP50 {
    pub shd: Option<f64>,
    pub pre: Option<f64>,
    pub grid: Option<f64>,
    pub ao: Option<f64>,
    pub cnt: Option<f64>,
    pub rays: Option<f64>,
    pub lit: Option<f64>,
    pub aa: Option<f64>,
    pub total: Option<f64>,
}

/// Benchmark measurement row for one variant in one `(scenario, resolution)` slice.
#[derive(Clone, Debug)]
pub struct VariantRow {
    pub variant: MethodVariant,
    pub cpu: Stats,
    pub frame: Stats,
    pub gpu_total_p50: Option<f64>,
    pub stages: StageBreakdownP50,
    pub wall_fps: f64,
    pub stats: RenderMethodStats,
    pub quality: ImageQuality,
}

/// Measured results for one `(scenario, resolution)` table.
#[derive(Clone, Debug)]
pub struct SliceReport {
    pub scenario: ScenarioId,
    pub resolution: [u32; 2],
    pub mesh_count: usize,
    pub triangle_count: u64,
    pub local_light_count: usize,
    pub dag_groups: u32,
    pub has_material_table: bool,
    pub build_ms: f64,
    pub rows: Vec<VariantRow>,
}

/// Result of the frame-by-frame real-time rendering-method switching stress test.
#[derive(Clone, Debug)]
pub struct SwitchStressResult {
    pub scenario: ScenarioId,
    pub resolution: [u32; 2],
    pub loops: u32,
    pub methods_tested: usize,
    pub frames_executed: u32,
    pub max_frame_ms: f64,
    pub mean_frame_ms: f64,
    pub passed: bool,
}

/// Complete multi-scenario benchmark suite report.
#[derive(Clone, Debug)]
pub struct SuiteReport {
    pub adapter_name: String,
    pub adapter_backend: String,
    pub slices: Vec<SliceReport>,
    pub switch_test: Option<SwitchStressResult>,
}

/// Reusable sample vectors avoiding per-variant heap reallocation.
pub struct TimingSamples {
    pub cpu: Vec<f64>,
    pub frame: Vec<f64>,
    pub total: Vec<f64>,
    pub shd: Vec<f64>,
    pub pre: Vec<f64>,
    pub grid: Vec<f64>,
    pub ao: Vec<f64>,
    pub cnt: Vec<f64>,
    pub rays: Vec<f64>,
    pub lit: Vec<f64>,
    pub aa: Vec<f64>,
}

impl TimingSamples {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            cpu: Vec::with_capacity(cap),
            frame: Vec::with_capacity(cap),
            total: Vec::with_capacity(cap),
            shd: Vec::with_capacity(cap),
            pre: Vec::with_capacity(cap),
            grid: Vec::with_capacity(cap),
            ao: Vec::with_capacity(cap),
            cnt: Vec::with_capacity(cap),
            rays: Vec::with_capacity(cap),
            lit: Vec::with_capacity(cap),
            aa: Vec::with_capacity(cap),
        }
    }

    pub fn clear(&mut self) {
        for buf in [
            &mut self.cpu,
            &mut self.frame,
            &mut self.total,
            &mut self.shd,
            &mut self.pre,
            &mut self.grid,
            &mut self.ao,
            &mut self.cnt,
            &mut self.rays,
            &mut self.lit,
            &mut self.aa,
        ] {
            buf.clear();
        }
    }

    pub fn push_pass_timings(&mut self, t: &PassTimings) {
        let push = |dst: &mut Vec<f64>, val: Option<f64>| {
            if let Some(ms) = val {
                dst.push(ms);
            }
        };
        push(&mut self.total, t.total_ms());
        push(&mut self.shd, sum_opts([t.shadows_ms, t.local_shadows_ms]));
        push(
            &mut self.pre,
            sum_opts([
                t.prepass_ms,
                t.prepass_late_ms,
                t.occlusion_early_ms,
                t.pyramid_ms,
                t.occlusion_late_ms,
            ]),
        );
        push(&mut self.grid, t.light_grid_ms);
        push(&mut self.ao, t.gtao_ms);
        push(&mut self.cnt, t.contact_ms);
        push(&mut self.rays, sum_opts([t.god_rays_ms, t.froxel_fog_ms]));
        push(&mut self.lit, t.lighting_ms);
        push(
            &mut self.aa,
            sum_opts([t.tonemap_ms, t.mip_blur_ms, t.post_ms]),
        );
    }

    pub fn compute_stages(&mut self) -> StageBreakdownP50 {
        StageBreakdownP50 {
            shd: median_opt(&mut self.shd),
            pre: median_opt(&mut self.pre),
            grid: median_opt(&mut self.grid),
            ao: median_opt(&mut self.ao),
            cnt: median_opt(&mut self.cnt),
            rays: median_opt(&mut self.rays),
            lit: median_opt(&mut self.lit),
            aa: median_opt(&mut self.aa),
            total: median_opt(&mut self.total),
        }
    }
}

/// Sum present `Option<f64>` timing slots, returning `None` if all are `None`.
pub fn sum_opts<const N: usize>(opts: [Option<f64>; N]) -> Option<f64> {
    let mut any = false;
    let mut sum = 0.0;
    for v in opts.into_iter().flatten() {
        any = true;
        sum += v;
    }
    any.then_some(sum)
}

/// Create a `RENDER_ATTACHMENT | COPY_SRC` sRGB offscreen texture for headless measurement.
pub fn create_offscreen_target(
    device: &w::Device,
    format: w::TextureFormat,
    [width, height]: [u32; 2],
) -> (w::Texture, w::TextureView) {
    let tex = device.create_texture(&w::TextureDescriptor {
        label: Some("render_methods headless target"),
        size: w::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format,
        usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&Default::default());
    (tex, view)
}

/// Reusable scratch buffers shared across all variants of a benchmark slice.
pub struct BenchScratch {
    pub samples: TimingSamples,
    pub readback: ReadbackScratch,
    pub ref_rgba: Vec<u8>,
    pub cand_rgba: Vec<u8>,
}

impl BenchScratch {
    pub fn new(frames: u32) -> Self {
        Self {
            samples: TimingSamples::with_capacity(frames as usize),
            readback: ReadbackScratch::default(),
            ref_rgba: Vec::new(),
            cand_rgba: Vec::new(),
        }
    }
}

/// Borrowed GPU handles shared across benchmark passes.
#[derive(Clone, Copy)]
pub struct GpuCtx<'a> {
    pub device: &'a w::Device,
    pub queue: &'a w::Queue,
    pub format: w::TextureFormat,
}

/// Run the full multi-scenario x multi-method x multi-resolution benchmark suite.
pub fn run_suite(adapter: &w::Adapter, gpu: GpuCtx<'_>, cfg: &BenchConfig) -> Result<SuiteReport> {
    let info = adapter.get_info();
    let variants = build_variants(cfg.method_filter);
    ensure!(!variants.is_empty(), "no rendering variants selected");

    let mut scratch = BenchScratch::new(cfg.frames);
    let mut slices = Vec::with_capacity(cfg.scenarios.len() * cfg.resolutions.len());

    println!("# Vela Render Methods Benchmark");
    println!(
        "- Adapter: `{}` ({:?}) | Frames: {} (warmup {}) | Camera: {}",
        info.name,
        info.backend,
        cfg.frames,
        cfg.warmup,
        if cfg.moving { "orbiting" } else { "static" }
    );
    println!(
        "- Compiled methods ({}): {}\n",
        RenderMethod::all_available().len(),
        RenderMethod::all_available()
            .iter()
            .map(|m| m.key())
            .collect::<Vec<_>>()
            .join(", ")
    );

    for &scenario_id in &cfg.scenarios {
        let init = cfg.resolutions[0];
        let mut pipe =
            LightingPipeline::new(gpu.device, gpu.queue, gpu.format, init[0], init[1], 2048);
        pipe.renderer.temporal_jitter = false;
        let mut built = build_scenario(scenario_id, cfg.scenario_cfg, &mut pipe, gpu.queue)?;

        for &res in &cfg.resolutions {
            let slice = run_slice(
                gpu,
                &mut pipe,
                &mut built,
                &variants,
                res,
                cfg,
                &mut scratch,
            )?;
            print_slice_tables(&slice);
            slices.push(slice);
        }
    }

    let switch_test = if cfg.run_switch_test {
        let res =
            run_switch_stress_test(gpu, cfg.scenarios[0], cfg.scenario_cfg, cfg.resolutions[0])?;
        print_switch_result(&res);
        Some(res)
    } else {
        None
    };

    print_cross_scenario_summary(&slices);
    let report = SuiteReport {
        adapter_name: info.name,
        adapter_backend: format!("{:?}", info.backend),
        slices,
        switch_test,
    };
    if let Some(path) = &cfg.json_path {
        write_json_report(path, &report)?;
        println!("Saved structured benchmark JSON to `{path}`.");
    }
    Ok(report)
}

/// Measure all variants for a single `(scenario, resolution)` slice.
#[inline(never)]
pub fn run_slice(
    gpu: GpuCtx<'_>,
    pipe: &mut LightingPipeline,
    built: &mut BuiltScenario,
    variants: &[MethodVariant],
    res: [u32; 2],
    cfg: &BenchConfig,
    scratch: &mut BenchScratch,
) -> Result<SliceReport> {
    let (target_tex, target_view) = create_offscreen_target(gpu.device, gpu.format, res);
    let mut rows = Vec::with_capacity(variants.len());
    scratch.ref_rgba.clear();

    // Stabilize GPU boost clocks and shadow-cache pages before measuring the first row.
    if let Some(first) = variants.first() {
        pipe.settings.render_method = first.method;
        pipe.settings.render_config = first.config;
        set_orbit_camera(
            &mut built.scene,
            built.camera,
            &built.orbit,
            built.orbit.initial_angle,
        )?;
        for _ in 0..cfg.warmup.max(24) {
            pipe.render(gpu.queue, &mut built.scene, built.camera, &target_view)?;
            gpu.device.poll(w::PollType::wait_indefinitely())?;
        }
    }

    for variant in variants {
        rows.push(measure_variant(
            gpu,
            pipe,
            built,
            (&target_tex, &target_view, res),
            variant,
            cfg,
            scratch,
        )?);
    }

    Ok(SliceReport {
        scenario: built.id,
        resolution: res,
        mesh_count: built.mesh_count,
        triangle_count: built.triangle_count,
        local_light_count: built.local_light_count,
        dag_groups: built.dag_groups,
        has_material_table: built.has_material_table,
        build_ms: built.build_ms,
        rows,
    })
}

/// Execute warmup + timed frames + RGBA8 quality parity check for one `MethodVariant`.
pub fn measure_variant(
    gpu: GpuCtx<'_>,
    pipe: &mut LightingPipeline,
    built: &mut BuiltScenario,
    (target_tex, target_view, res): (&w::Texture, &w::TextureView, [u32; 2]),
    variant: &MethodVariant,
    cfg: &BenchConfig,
    scratch: &mut BenchScratch,
) -> Result<VariantRow> {
    pipe.settings.render_method = variant.method;
    pipe.settings.render_config = variant.config;
    pipe.renderer.temporal_jitter = false;
    scratch.samples.clear();

    let mut angle = built.orbit.initial_angle;
    set_orbit_camera(&mut built.scene, built.camera, &built.orbit, angle)?;

    let mut prev_seq = pipe.renderer.poll_timings().sample_seq;
    let total_steps = cfg.warmup + cfg.frames;
    let mut wall_start = Instant::now();

    for step in 0..total_steps {
        if step == cfg.warmup {
            wall_start = Instant::now();
        }
        if cfg.moving {
            angle += built.orbit.speed * (1.0 / 60.0);
            set_orbit_camera(&mut built.scene, built.camera, &built.orbit, angle)?;
        }
        let t0 = Instant::now();
        pipe.render(gpu.queue, &mut built.scene, built.camera, target_view)?;
        let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
        gpu.device.poll(w::PollType::wait_indefinitely())?;
        let frame_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let timings = pipe.renderer.poll_timings();

        if step >= cfg.warmup {
            scratch.samples.cpu.push(cpu_ms);
            scratch.samples.frame.push(frame_ms);
            if timings.sample_seq != prev_seq && !timings.reallocated {
                scratch.samples.push_pass_timings(&timings);
            }
        }
        prev_seq = timings.sample_seq;
    }

    let wall_fps = f64::from(cfg.frames) / wall_start.elapsed().as_secs_f64().max(1e-9);
    let render_stats = pipe.renderer.render_stats;

    if cfg.moving {
        set_orbit_camera(
            &mut built.scene,
            built.camera,
            &built.orbit,
            built.orbit.initial_angle,
        )?;
        for _ in 0..2 {
            pipe.render(gpu.queue, &mut built.scene, built.camera, target_view)?;
            gpu.device.poll(w::PollType::wait_indefinitely())?;
        }
    }

    let (rw, rh) =
        scratch
            .readback
            .read_rgba8(gpu.device, gpu.queue, target_tex, &mut scratch.cand_rgba)?;
    ensure!(rw == res[0] && rh == res[1], "readback extent mismatch");

    let quality = if variant.tier == QualityTier::Reference {
        scratch.ref_rgba.clear();
        scratch.ref_rgba.extend_from_slice(&scratch.cand_rgba);
        ImageQuality::identical()
    } else if !scratch.ref_rgba.is_empty() {
        compute_image_quality(&scratch.ref_rgba, &scratch.cand_rgba, rw, rh)?
    } else {
        ImageQuality::identical()
    };

    let cpu = Stats::compute(&mut scratch.samples.cpu);
    let frame = Stats::compute(&mut scratch.samples.frame);
    let stages = scratch.samples.compute_stages();
    Ok(VariantRow {
        variant: variant.clone(),
        cpu,
        frame,
        gpu_total_p50: stages.total,
        stages,
        wall_fps,
        stats: render_stats,
        quality,
    })
}

/// Real-time method switching stress test: cycles through every compiled `RenderMethod`
/// frame-by-frame on a moving camera for 3 full loops and verifies 0 errors & finite timings.
pub fn run_switch_stress_test(
    gpu: GpuCtx<'_>,
    scenario: ScenarioId,
    scenario_cfg: ScenarioConfig,
    res: [u32; 2],
) -> Result<SwitchStressResult> {
    const LOOPS: u32 = 3;
    let methods = RenderMethod::all_available();
    let mut pipe = LightingPipeline::new(gpu.device, gpu.queue, gpu.format, res[0], res[1], 2048);
    pipe.renderer.temporal_jitter = false;
    let mut built = build_scenario(scenario, scenario_cfg, &mut pipe, gpu.queue)?;
    let (_tex, view) = create_offscreen_target(gpu.device, gpu.format, res);

    let mut angle = built.orbit.initial_angle;
    let (mut frames_executed, mut max_frame_ms, mut sum_frame_ms) = (0_u32, 0.0_f64, 0.0_f64);

    for loop_idx in 0..LOOPS {
        for &method in methods {
            angle += built.orbit.speed * 0.05;
            set_orbit_camera(&mut built.scene, built.camera, &built.orbit, angle)?;

            pipe.settings.render_method = method;
            pipe.settings.render_config = RenderMethodConfig::default();
            pipe.settings.render_config.forward_plus.msaa_samples =
                if loop_idx % 2 == 1 { 4 } else { 1 };
            pipe.settings.render_config.hybrid.quality = match loop_idx % 3 {
                0 => vela::lighting::HybridQuality::Exact,
                1 => vela::lighting::HybridQuality::Balanced,
                _ => vela::lighting::HybridQuality::Performance,
            };

            let t0 = Instant::now();
            pipe.render(gpu.queue, &mut built.scene, built.camera, &view)?;
            gpu.device.poll(w::PollType::wait_indefinitely())?;
            let frame_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let timings = pipe.renderer.poll_timings();

            ensure!(
                frame_ms.is_finite() && frame_ms >= 0.0,
                "non-finite frame timing during switch to {}: {frame_ms}",
                method.key()
            );
            if let Some(gpu_ms) = timings.total_ms() {
                ensure!(
                    gpu_ms.is_finite() && gpu_ms >= 0.0,
                    "non-finite GPU timing during switch to {}: {gpu_ms}",
                    method.key()
                );
            }
            max_frame_ms = max_frame_ms.max(frame_ms);
            sum_frame_ms += frame_ms;
            frames_executed += 1;
        }
    }

    Ok(SwitchStressResult {
        scenario,
        resolution: res,
        loops: LOOPS,
        methods_tested: methods.len(),
        frames_executed,
        max_frame_ms,
        mean_frame_ms: sum_frame_ms / f64::from(frames_executed.max(1)),
        passed: true,
    })
}

pub fn fmt_opt_ms(v: Option<f64>) -> String {
    v.map_or_else(|| "  --".into(), |ms| format!("{ms:5.2}"))
}

/// End-to-end synchronized frame p50 (ms) used for fair apples-to-apples Pareto ranking
/// across fragment-resolve and compute-resolve methods on all GPU backends.
pub fn speed_metric_ms(row: &VariantRow) -> f64 {
    row.frame.p50
}

/// Find the fastest non-legacy variant meeting minimum `(psnr_db, ssim)` thresholds.
pub fn tier_winner(rows: &[VariantRow], min_psnr: f64, min_ssim: f64) -> Option<&VariantRow> {
    rows.iter()
        .filter(|r| {
            r.variant.tier != QualityTier::Legacy
                && r.quality.psnr_db >= min_psnr
                && r.quality.ssim >= min_ssim
        })
        .min_by(|a, b| speed_metric_ms(a).total_cmp(&speed_metric_ms(b)))
}

/// Print clean Markdown performance, quality, stage breakdown, and Pareto winner tables.
pub fn print_slice_tables(slice: &SliceReport) {
    println!(
        "## Scenario: `{}` ({}) @ {}x{}",
        slice.scenario.key(),
        slice.scenario.label(),
        slice.resolution[0],
        slice.resolution[1]
    );
    println!(
        "Meshes: {} | Triangles: {} | Local lights: {} | DAG groups: {} | PBR table: {} | Build: {:.1} ms\n",
        slice.mesh_count,
        slice.triangle_count,
        slice.local_light_count,
        slice.dag_groups,
        if slice.has_material_table {
            "yes"
        } else {
            "no"
        },
        slice.build_ms
    );
    println!(
        "| Method | Tier | CPU p50 | Frame p50 | Frame p95 | GPU p50 | Wall FPS | Est. B/px | PSNR dB | SSIM | Mean/Max | >2/255% | EdgeErr |"
    );
    println!(
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    );
    for row in &slice.rows {
        let gpu_str = row
            .gpu_total_p50
            .map_or_else(|| "--".into(), |ms| format!("{ms:.2}ms"));
        let psnr_str = if row.variant.tier == QualityTier::Reference {
            "REF".into()
        } else {
            format!("{:.2}", row.quality.psnr_db)
        };
        let ssim_str = if row.variant.tier == QualityTier::Reference {
            "1.0000".into()
        } else {
            format!("{:.4}", row.quality.ssim)
        };
        println!(
            "| {} | {} | {:.2}ms | {:.2}ms | {:.2}ms | {} | {:.1} | {} | {} | {} | {:.2}/{} | {:.2}% | {:.2} |",
            row.variant.label,
            row.variant.tier.label(),
            row.cpu.p50,
            row.frame.p50,
            row.frame.p95,
            gpu_str,
            row.wall_fps,
            row.stats.gbuffer_bytes_per_px,
            psnr_str,
            ssim_str,
            row.quality.mean_abs_diff,
            row.quality.max_channel_diff,
            row.quality.pct_over_2,
            row.quality.edge_mean_abs_diff,
        );
    }

    println!(
        "\n### GPU Stage Breakdown (p50 ms) — `Shd / Pre / Grid / AO / Cnt / Rays / Lit / AA`"
    );
    println!("| Method | Shd | Pre | Grid | AO | Cnt | Rays | Lit | AA | Total |");
    println!("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
    for row in &slice.rows {
        let s = &row.stages;
        println!(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
            row.variant.label,
            fmt_opt_ms(s.shd),
            fmt_opt_ms(s.pre),
            fmt_opt_ms(s.grid),
            fmt_opt_ms(s.ao),
            fmt_opt_ms(s.cnt),
            fmt_opt_ms(s.rays),
            fmt_opt_ms(s.lit),
            fmt_opt_ms(s.aa),
            fmt_opt_ms(s.total),
        );
    }

    let base = slice
        .rows
        .iter()
        .find(|r| r.variant.tier == QualityTier::Reference)
        .map(speed_metric_ms)
        .unwrap_or(1.0)
        .max(1e-6);
    println!();
    if let Some(w) = tier_winner(&slice.rows, 45.0, 0.998) {
        let ms = speed_metric_ms(w);
        println!(
            "- **Exact Tier Winner** (PSNR >= 45 dB, SSIM >= 0.998): **{}** — Frame p50 {:.2} ms ({:.2}x vs VisPrepass, PSNR {:.2} dB, SSIM {:.4})",
            w.variant.label,
            ms,
            base / ms.max(1e-6),
            w.quality.psnr_db,
            w.quality.ssim
        );
    }
    if let Some(w) = tier_winner(&slice.rows, 35.0, 0.985) {
        let ms = speed_metric_ms(w);
        println!(
            "- **Balanced Tier Winner** (PSNR >= 35 dB, SSIM >= 0.985): **{}** — Frame p50 {:.2} ms ({:.2}x vs VisPrepass, PSNR {:.2} dB, SSIM {:.4})",
            w.variant.label,
            ms,
            base / ms.max(1e-6),
            w.quality.psnr_db,
            w.quality.ssim
        );
    }
    println!();
}

pub fn print_switch_result(res: &SwitchStressResult) {
    println!(
        "## Real-Time Switching Stress Test\n- Status: **{}** (`{}` @ {}x{}): {} methods x {} loops = {} frames, 0 errors, all timings finite (mean {:.2} ms, max {:.2} ms)\n",
        if res.passed { "PASS" } else { "FAIL" },
        res.scenario.key(),
        res.resolution[0],
        res.resolution[1],
        res.methods_tested,
        res.loops,
        res.frames_executed,
        res.mean_frame_ms,
        res.max_frame_ms,
    );
}

pub fn print_cross_scenario_summary(slices: &[SliceReport]) {
    if slices.len() <= 1 {
        return;
    }
    println!("## Cross-Scenario Pareto Summary");
    println!(
        "| Scenario | Resolution | Exact Winner (PSNR>=45dB) | Speedup | Balanced Winner (PSNR>=35dB) | Speedup |"
    );
    println!("| :--- | :---: | :--- | ---: | :--- | ---: |");
    for slice in slices {
        let base = slice
            .rows
            .iter()
            .find(|r| r.variant.tier == QualityTier::Reference)
            .map(speed_metric_ms)
            .unwrap_or(1.0)
            .max(1e-6);
        let (ex_name, ex_sp) = tier_winner(&slice.rows, 45.0, 0.998).map_or(("--", 1.0), |r| {
            (
                r.variant.label.as_str(),
                base / speed_metric_ms(r).max(1e-6),
            )
        });
        let (bl_name, bl_sp) = tier_winner(&slice.rows, 35.0, 0.985).map_or(("--", 1.0), |r| {
            (
                r.variant.label.as_str(),
                base / speed_metric_ms(r).max(1e-6),
            )
        });
        println!(
            "| {} | {}x{} | {} | {:.2}x | {} | {:.2}x |",
            slice.scenario.key(),
            slice.resolution[0],
            slice.resolution[1],
            ex_name,
            ex_sp,
            bl_name,
            bl_sp,
        );
    }
    println!();
}

/// Serialize the complete `SuiteReport` to a pretty-printed JSON file.
pub fn write_json_report(path: &str, report: &SuiteReport) -> Result<()> {
    let slices_json: Vec<Value> = report
        .slices
        .iter()
        .map(|s| {
            let rows_json: Vec<Value> = s
                .rows
                .iter()
                .map(|r| {
                    json!({
                        "key": r.variant.key, "label": r.variant.label,
                        "method": r.variant.method.key(), "tier": r.variant.tier.label(),
                        "cpu_p50_ms": r.cpu.p50, "cpu_p95_ms": r.cpu.p95,
                        "frame_p50_ms": r.frame.p50, "frame_p95_ms": r.frame.p95,
                        "gpu_total_p50_ms": r.gpu_total_p50, "wall_fps": r.wall_fps,
                        "est_gbuffer_bytes_per_px": r.stats.gbuffer_bytes_per_px,
                        "msaa_samples": r.stats.msaa_samples,
                        "stages_ms": {
                            "shd": r.stages.shd, "pre": r.stages.pre, "grid": r.stages.grid,
                            "ao": r.stages.ao, "cnt": r.stages.cnt, "rays": r.stages.rays,
                            "lit": r.stages.lit, "aa": r.stages.aa, "total": r.stages.total,
                        },
                        "quality": {
                            "psnr_db": r.quality.psnr_db, "ssim": r.quality.ssim,
                            "mean_abs_diff": r.quality.mean_abs_diff,
                            "max_channel_diff": r.quality.max_channel_diff,
                            "pct_over_2": r.quality.pct_over_2,
                            "edge_mean_abs_diff": r.quality.edge_mean_abs_diff,
                        }
                    })
                })
                .collect();
            json!({
                "scenario": s.scenario.key(), "label": s.scenario.label(),
                "resolution": s.resolution, "mesh_count": s.mesh_count,
                "triangle_count": s.triangle_count, "local_light_count": s.local_light_count,
                "dag_groups": s.dag_groups, "has_material_table": s.has_material_table,
                "build_ms": s.build_ms, "rows": rows_json,
            })
        })
        .collect();

    let switch_json = report.switch_test.as_ref().map(|sw| {
        json!({
            "passed": sw.passed, "scenario": sw.scenario.key(), "resolution": sw.resolution,
            "loops": sw.loops, "methods_tested": sw.methods_tested,
            "frames_executed": sw.frames_executed,
            "mean_frame_ms": sw.mean_frame_ms, "max_frame_ms": sw.max_frame_ms,
        })
    });
    let doc = json!({
        "adapter": report.adapter_name,
        "backend": report.adapter_backend,
        "compiled_methods": RenderMethod::all_available().iter().map(|m| m.key()).collect::<Vec<_>>(),
        "slices": slices_json,
        "switch_test": switch_json,
    });
    std::fs::write(
        path,
        serde_json::to_string_pretty(&doc).context("serialize JSON")?,
    )
    .with_context(|| format!("write {path}"))?;
    Ok(())
}
