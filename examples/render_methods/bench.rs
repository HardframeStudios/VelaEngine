//! Multi-scenario x multi-method x multi-resolution headless benchmark runner,
//! and real-time method switching stress test.

use crate::{
    metrics::{ImageQuality, ReadbackScratch, Stats, compute_image_quality, median_opt},
    report::{
        print_cross_scenario_summary, print_slice_tables, print_switch_result, write_json_report,
    },
    scenes::{BuiltScenario, ScenarioConfig, ScenarioId, build_scenario, set_orbit_camera},
};
use anyhow::{Result, ensure};
use vela::{
    gpu::wgpu as w,
    lighting::{
        LightingPipeline, PassTimings, RenderMethod, RenderMethodConfig, RenderMethodStats,
        STAGE_BENT_NORMAL, STAGE_CONTACT_SHADOWS, STAGE_GTAO,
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
    /// Draws no GTAO and no contact shadows. Such a variant is held against the reference
    /// that skips them too, or its speed would be that of the missing effects.
    pub without_screen_space: bool,
}

impl MethodVariant {
    /// The variant others are compared with: the default method with the same effects.
    pub fn is_reference(&self) -> bool {
        self.tier == QualityTier::Reference
    }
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
            // Neither has the normals that the two effects read.
            without_screen_space: match method {
                RenderMethod::ForwardLdr => true,
                #[cfg(feature = "render-forward-plus")]
                RenderMethod::ForwardPlus => true,
                _ => false,
            },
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
        all.retain(|v| v.is_reference() || v.method == filter);
    }
    if let Some(reference) = all.first().cloned() {
        all.insert(
            1,
            MethodVariant {
                key: "vis-prepass-plain".into(),
                label: "VisPrepass (Ref, no AO/contact)".into(),
                without_screen_space: true,
                ..reference
            },
        );
    }
    all
}

/// Top-level configuration for the headless benchmark suite.
#[derive(Clone, Debug)]
pub struct BenchConfig {
    pub scenarios: Vec<ScenarioId>,
    pub resolutions: Vec<[u32; 2]>,
    pub method_filter: Option<RenderMethod>,
    #[cfg(feature = "neural-outdoors")]
    pub clouds: Option<String>,
    pub scenario_cfg: ScenarioConfig,
    pub warmup: u32,
    pub frames: u32,
    /// Turns the frames of a variant are split into. The variants alternate, so that a change
    /// of the GPU clock or another program on it meets all of them.
    pub rounds: u32,
    pub sw_cluster_px: Option<f32>,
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
    /// Difference between the slowest and the fastest round, in percent of the median GPU time.
    pub spread: Option<f64>,
    /// Median GPU time of every round.
    pub gpu_rounds: Vec<f64>,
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
    /// Median GPU time of every round.
    pub rounds: Vec<f64>,
    pub wall_seconds: f64,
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
            rounds: Vec::with_capacity(16),
            wall_seconds: 0.0,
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
    pub readback: ReadbackScratch,
    /// Pictures of the reference with GTAO and contact shadows, and of the one without.
    pub ref_rgba: [Vec<u8>; 2],
    pub cand_rgba: Vec<u8>,
}

impl Default for BenchScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl BenchScratch {
    pub fn new() -> Self {
        Self {
            readback: ReadbackScratch::default(),
            ref_rgba: [Vec::new(), Vec::new()],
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
    let mut variants = build_variants(cfg.method_filter);
    if let Some(px) = cfg.sw_cluster_px {
        for variant in &mut variants {
            variant.config.sw_raster.max_cluster_pixels = px;
            variant.config.hybrid.sw_cluster_px = px;
        }
    }
    ensure!(!variants.is_empty(), "no rendering variants selected");

    let mut scratch = BenchScratch::new();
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
        #[cfg(feature = "neural-outdoors")]
        crate::outdoor_fields::install(&mut pipe, gpu.queue, None, cfg.clouds.as_deref())?;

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
    scratch.ref_rgba.iter_mut().for_each(Vec::clear);

    // Stabilize GPU boost clocks and shadow-cache pages before measuring the first row.
    if let Some(first) = variants.first() {
        select_variant(pipe, built, first);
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

    let rounds = cfg.rounds.clamp(1, cfg.frames);
    let per_round = cfg.frames.div_ceil(rounds);
    let mut samples: Vec<TimingSamples> = variants
        .iter()
        .map(|_| TimingSamples::with_capacity((per_round * rounds) as usize))
        .collect();
    for round in 0..rounds {
        // Back and forth: no variant always follows the same neighbour.
        for turn in 0..variants.len() {
            let i = if round % 2 == 0 {
                turn
            } else {
                variants.len() - 1 - turn
            };
            measure_round(
                gpu,
                pipe,
                built,
                &target_view,
                &variants[i],
                (cfg, round, per_round),
                &mut samples[i],
            )?;
        }
    }
    for (variant, samples) in variants.iter().zip(&mut samples) {
        rows.push(finish_variant(
            gpu,
            pipe,
            built,
            (&target_tex, &target_view, res),
            variant,
            samples,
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

/// Set the method of `variant` and the effects it is measured with.
pub fn select_variant(pipe: &mut LightingPipeline, built: &BuiltScenario, variant: &MethodVariant) {
    pipe.settings.render_method = variant.method;
    pipe.settings.render_config = variant.config;
    pipe.settings.stages = if variant.without_screen_space {
        built.settings.stages & !(STAGE_GTAO | STAGE_BENT_NORMAL | STAGE_CONTACT_SHADOWS)
    } else {
        built.settings.stages
    };
    pipe.renderer.temporal_jitter = false;
}

/// One round of warmup and timed frames for one `MethodVariant`.
pub fn measure_round(
    gpu: GpuCtx<'_>,
    pipe: &mut LightingPipeline,
    built: &mut BuiltScenario,
    target_view: &w::TextureView,
    variant: &MethodVariant,
    (cfg, round, frames): (&BenchConfig, u32, u32),
    samples: &mut TimingSamples,
) -> Result<()> {
    select_variant(pipe, built, variant);
    // A moving camera goes on from where the last round of this variant left it.
    let step_angle = built.orbit.speed * (1.0 / 60.0);
    let mut angle = built.orbit.initial_angle + step_angle * (round * frames) as f32;
    set_orbit_camera(&mut built.scene, built.camera, &built.orbit, angle)?;

    // Later rounds find every pipeline and texture in place, but the timings of the last
    // frames of the previous variant are still on their way.
    let warmup = if round == 0 {
        cfg.warmup.max(8)
    } else {
        cfg.warmup.clamp(4, 8)
    };
    let gpu_before = samples.total.len();
    let mut prev_seq = pipe.renderer.poll_timings().sample_seq;
    let mut wall_start = Instant::now();
    for step in 0..warmup + frames {
        if step == warmup {
            wall_start = Instant::now();
        }
        if cfg.moving && step >= warmup {
            angle += step_angle;
            set_orbit_camera(&mut built.scene, built.camera, &built.orbit, angle)?;
        }
        let t0 = Instant::now();
        pipe.render(gpu.queue, &mut built.scene, built.camera, target_view)?;
        let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
        gpu.device.poll(w::PollType::wait_indefinitely())?;
        let frame_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let timings = pipe.renderer.poll_timings();

        if step >= warmup {
            samples.cpu.push(cpu_ms);
            samples.frame.push(frame_ms);
            if timings.sample_seq != prev_seq && !timings.reallocated {
                samples.push_pass_timings(&timings);
            }
        }
        prev_seq = timings.sample_seq;
    }
    samples.wall_seconds += wall_start.elapsed().as_secs_f64();
    let mut round_gpu = samples.total[gpu_before..].to_vec();
    samples.rounds.extend(median_opt(&mut round_gpu));
    Ok(())
}

/// Draw the picture of `variant`, compare it with its reference and sum up its rounds.
pub fn finish_variant(
    gpu: GpuCtx<'_>,
    pipe: &mut LightingPipeline,
    built: &mut BuiltScenario,
    (target_tex, target_view, res): (&w::Texture, &w::TextureView, [u32; 2]),
    variant: &MethodVariant,
    samples: &mut TimingSamples,
    scratch: &mut BenchScratch,
) -> Result<VariantRow> {
    select_variant(pipe, built, variant);
    let angle = built.orbit.initial_angle;
    set_orbit_camera(&mut built.scene, built.camera, &built.orbit, angle)?;
    // Culling against the depth of the last frame settles in two.
    for _ in 0..4 {
        pipe.render(gpu.queue, &mut built.scene, built.camera, target_view)?;
        gpu.device.poll(w::PollType::wait_indefinitely())?;
    }
    let render_stats = pipe.renderer.render_stats;
    let (rw, rh) =
        scratch
            .readback
            .read_rgba8(gpu.device, gpu.queue, target_tex, &mut scratch.cand_rgba)?;
    ensure!(rw == res[0] && rh == res[1], "readback extent mismatch");

    let reference = &mut scratch.ref_rgba[usize::from(variant.without_screen_space)];
    let quality = if variant.is_reference() {
        reference.clear();
        reference.extend_from_slice(&scratch.cand_rgba);
        ImageQuality::identical()
    } else {
        ensure!(!reference.is_empty(), "the reference is drawn first");
        compute_image_quality(reference, &scratch.cand_rgba, rw, rh)?
    };

    let wall_fps = samples.frame.len() as f64 / samples.wall_seconds.max(1e-9);
    let cpu = Stats::compute(&mut samples.cpu);
    let frame = Stats::compute(&mut samples.frame);
    let stages = samples.compute_stages();
    let by_round = Stats::compute(&mut samples.rounds.clone());
    Ok(VariantRow {
        variant: variant.clone(),
        cpu,
        frame,
        gpu_total_p50: stages.total,
        spread: stages
            .total
            .map(|ms| (by_round.max - by_round.min) / ms.max(1e-6) * 100.0),
        gpu_rounds: std::mem::take(&mut samples.rounds),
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
