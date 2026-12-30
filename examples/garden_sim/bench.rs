//! Headless A/B frame benchmark, CPU/SIMD micro-benchmarks, JSON persistence,
//! and baseline `--compare` reporting for `examples/garden.rs`.

use crate::{
    GardenDemo, frame_height, frame_width, report, shader_bench,
    world::{build_world_with, step_world},
};
use anyhow::{Context, Result};
use std::{fs, hint::black_box, time::Instant};
use vela::{
    devtools::{Value, json, serde_json},
    gpu::wgpu as w,
    lighting::{
        OcclusionStats, PassTimings, STAGE_ALL, STAGE_BENT_NORMAL, STAGE_CONTACT_SHADOWS,
        STAGE_CSM, STAGE_GTAO, STAGE_HDR, STAGE_SHADOW_CACHE, cascade_slabs, csm,
    },
    prelude::*,
    simd,
};

#[path = "bench_instances.rs"]
pub mod instances;
#[path = "bench_lights.rs"]
pub mod light_bench;

#[derive(Clone, Copy, Debug)]
pub struct Stats {
    pub p50: f64,
    pub p95: f64,
    pub mean: f64,
}

impl Stats {
    pub fn compute(samples: &mut [f64]) -> Self {
        if samples.is_empty() {
            return Self {
                p50: 0.0,
                p95: 0.0,
                mean: 0.0,
            };
        }
        samples.sort_by(f64::total_cmp);
        let mean = samples.iter().sum::<f64>() / samples.len() as f64;
        let p50 = samples[samples.len() / 2];
        let idx95 = (samples.len() * 95).div_ceil(100) - 1;
        let p95 = samples[idx95];
        Self { p50, p95, mean }
    }
}

#[derive(Clone, Debug)]
pub struct ConfigSpec {
    pub label: &'static str,
    pub stages: u32,
    pub retained_table: bool,
    pub clustered: bool,
    pub clustered_shadows: bool,
    pub occlusion: bool,
    pub edit_meshes: usize,
}

#[derive(Clone, Debug)]
pub struct PassP50 {
    pub shadows_ms: Option<f64>,
    pub occlusion_early_ms: Option<f64>,
    pub prepass_ms: Option<f64>,
    pub pyramid_ms: Option<f64>,
    pub occlusion_late_ms: Option<f64>,
    pub prepass_late_ms: Option<f64>,
    pub light_grid_ms: Option<f64>,
    pub gtao_ms: Option<f64>,
    pub contact_ms: Option<f64>,
    pub god_rays_ms: Option<f64>,
    pub lighting_ms: Option<f64>,
    pub tonemap_ms: Option<f64>,
    pub total_ms: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct RowResult {
    pub label: String,
    pub stages_mask: u32,
    pub edge_aa: bool,
    pub retained_table: bool,
    pub clustered: bool,
    pub clustered_shadows: bool,
    pub occlusion: bool,
    pub edit_meshes: usize,
    pub warmup: u32,
    pub frames: u32,
    pub visible_meshes: usize,
    pub fading_meshes: usize,
    pub receiver_culling: bool,
    pub camera_move: bool,
    pub frozen: bool,
    pub static_rebuilds: [u32; 4],
    pub movable_updates: [u32; 4],
    pub shadow_stats: Option<Stats>,
    pub geometry_stats: Option<Stats>,
    pub batch_build_us: Option<f64>,
    pub streamed_bytes: u64,
    pub evicted_groups: u64,
    pub peak_resident_bytes: u64,
    pub stream_budget_kb: u64,
    pub stream_cap_mb: u64,
    pub movable_shadow_instances: u32,
    pub updated_shadow_layers: u32,
    pub lod_fade: f32,
    pub total_meshes: usize,
    pub triangles: u64,
    pub uploaded_bytes: u64,
    pub clusters_visible: usize,
    pub clusters_total: usize,
    pub cluster_ranges: usize,
    pub occlusion_stats: OcclusionStats,
    pub cpu: Stats,
    pub frame: Stats,
    pub wall_fps: f64,
    pub gpu: PassP50,
}

#[derive(Clone, Debug)]
pub struct MicroResults {
    pub simd_level: String,
    pub mesh_count: usize,
    pub scene_get_mut_ns: f64,
    pub table_rebuild_ms: f64,
    pub table_sync_kinetic_ms: f64,
    pub instanced_rebuild_ms: f64,
    pub uv: instances::UvTimings,
    pub light_timings: Vec<light_bench::LightTiming>,
    pub simd_cull_boxes_scalar_ms: f64,
    pub simd_cull_boxes_active_ms: f64,
    pub simd_cull_boxes_speedup: f64,
    pub simd_cull_slabs_scalar_ms: f64,
    pub simd_cull_slabs_active_ms: f64,
    pub simd_cull_slabs_speedup: f64,
    pub extract_kinetic_ms: f64,
    pub extract_edited_512_ms: f64,
}

/// Without a visibility prepass (e.g. forward-only mode), geometry is
/// included in shading and cannot be timed independently.
pub fn geometry_ms(tm: &PassTimings) -> Option<f64> {
    Some(tm.prepass_ms? + tm.occlusion_overhead_ms().unwrap_or_default())
}

pub fn median_opt(samples: &mut [f64]) -> Option<f64> {
    if samples.is_empty() {
        return None;
    }
    samples.sort_by(f64::total_cmp);
    Some(samples[samples.len() / 2])
}

pub fn median_u32(samples: &mut [u32]) -> u32 {
    if samples.is_empty() {
        return 0;
    }
    samples.sort_unstable();
    samples[samples.len() / 2]
}

pub fn fmt_opt(v: Option<f64>) -> String {
    v.map_or_else(|| "--".into(), |ms| format!("{ms:.2}"))
}

pub fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

pub fn opt_round3(v: Option<f64>) -> Value {
    match v {
        Some(x) => json!(round3(x)),
        None => Value::Null,
    }
}

pub fn collect_edit_targets(scene: &Scene, count: usize) -> Vec<Object> {
    let mut ids = Vec::with_capacity(count);
    let Some(meshes) = scene.components.get::<Mesh>() else {
        return ids;
    };
    let step = (meshes.ids.len() / count.max(1)).max(1);
    let mut i = 0usize;
    while i < meshes.ids.len() && ids.len() < count {
        ids.push(meshes.ids[i]);
        i += step;
    }
    ids
}

pub fn apply_mesh_edits(scene: &mut Scene, targets: &[Object], tick: u32) {
    let r = if (tick & 1) == 0 { 0.78 } else { 0.79 };
    for &id in targets {
        if let Some(mesh) = scene.get_mut::<Mesh>(id) {
            mesh.material.roughness = r;
        }
    }
}

pub fn reset_pose(demo: &mut GardenDemo) {
    demo.time.frame = 0;
    demo.cam_pos = super::world::START + Vec3::Y * demo.altitude;
    demo.yaw = 0.;
    demo.pitch = super::world::flight_pitch(demo.altitude);
    demo.world.time = 0.0;
    demo.paused = true;
    demo.last = None;
}

/// Replay the last frame's whole-mesh batch preparation outside the frame timer.
pub fn batch_build_us(demo: &GardenDemo) -> Option<f64> {
    let pipe = &demo.pipeline;
    if pipe.renderer.culler.whole_insts.active_instances == 0 {
        return None;
    }
    let gpu = vela::gpu::lock_scene(&pipe.scene_gpu);
    let rows = pipe.row_coverages(&demo.view, pipe.splits_cutouts);
    let mut whole = vela::lighting::material_runs::WholeBatches::with_capacity(
        pipe.whole_batches.batches.len(),
    );
    whole.all_solid = pipe.whole_batches.all_solid;
    let mut build = || {
        whole.build(black_box(&pipe.color), &gpu.pool, &demo.view, rows);
        black_box(&whole);
    };
    build();
    let mut samples = [0.; 61];
    for sample in &mut samples {
        let start = Instant::now();
        for _ in 0..8 {
            build();
        }
        *sample = start.elapsed().as_secs_f64() * 1e6 / 8.;
    }
    Some(Stats::compute(&mut samples).p50)
}

pub fn measure_row(
    demo: &mut GardenDemo,
    view: &w::TextureView,
    spec: &ConfigSpec,
    warmup: u32,
    frames: u32,
) -> Result<RowResult> {
    let want_cluster = spec.clustered.then_some(demo.opts.cluster_triangles);
    demo.world = build_world_with(demo.opts.scale, demo.opts.lights, want_cluster)?;
    demo.settings.stages = spec.stages;
    demo.settings.clustered_shadows = spec.clustered_shadows;
    demo.set_retained_table(spec.retained_table);
    demo.set_occlusion(spec.occlusion);
    demo.extractor.invalidate_static_shadows();
    reset_pose(demo);

    let edit_targets = if spec.edit_meshes > 0 {
        collect_edit_targets(&demo.world.scene, spec.edit_meshes)
    } else {
        Vec::with_capacity(0)
    };

    for step in 0..warmup {
        if !demo.opts.frozen {
            step_world(&mut demo.world, 1.0 / 60.0, demo.opts.sun_move);
        }
        if !edit_targets.is_empty() {
            apply_mesh_edits(&mut demo.world.scene, &edit_targets, step);
        }
        demo.draw(view, frame_width(), frame_height())?;
        demo.device.poll(w::PollType::wait_indefinitely())?;
        let _ = demo.pipeline.renderer.poll_timings();
        let _ = demo.pipeline.renderer.poll_occlusion_stats();
    }

    let cap = frames as usize;
    let mut cpu_samples = Vec::with_capacity(cap);
    let mut frame_samples = Vec::with_capacity(cap);
    let mut slot_samples: [Vec<f64>; 13] = std::array::from_fn(|_| Vec::with_capacity(cap));
    let mut cand_samples = Vec::with_capacity(cap);
    let mut early_samples = Vec::with_capacity(cap);
    let mut late_samples = Vec::with_capacity(cap);
    let mut skip_samples = Vec::with_capacity(cap);
    let mut static_rebuilds = [0; 4];
    let mut movable_updates = [0; 4];
    let mut geometry = Vec::with_capacity(cap);
    let mut streamed_bytes = 0;
    let mut evicted_groups = 0;
    let mut peak_resident_bytes = 0;

    let wall_start = Instant::now();
    for frame in 0..frames {
        if !demo.opts.frozen {
            step_world(&mut demo.world, 1.0 / 60.0, demo.opts.sun_move);
        }
        if !edit_targets.is_empty() {
            apply_mesh_edits(&mut demo.world.scene, &edit_targets, warmup + frame);
        }
        let start = Instant::now();
        let cpu_ms = demo.draw(view, frame_width(), frame_height())?;
        demo.device.poll(w::PollType::wait_indefinitely())?;
        let frame_ms = start.elapsed().as_secs_f64() * 1000.0;
        cpu_samples.push(cpu_ms);
        frame_samples.push(frame_ms);

        let tm: PassTimings = demo.pipeline.renderer.poll_timings();
        // Include culling, compaction, both visibility passes and Hi-Z. A
        // cheaper prepass alone can just mean more work moved to compute.
        if let Some(ms) = geometry_ms(&tm) {
            geometry.push(ms);
        }
        let stream = vela::gpu::lock_scene(&demo.pipeline.scene_gpu)
            .pool
            .streamer
            .latest_stats;
        streamed_bytes += stream.uploaded_bytes_frame;
        evicted_groups += u64::from(stream.evicted_groups_frame);
        peak_resident_bytes = peak_resident_bytes.max(stream.resident_bytes);
        let plan = demo.extractor.cache_plan;
        for i in 0..demo.extractor.telemetry.active_cascades as usize {
            static_rebuilds[i] +=
                u32::from(plan.caching_active && plan.rebuild_static_mask & (1 << i) != 0);
            movable_updates[i] += u32::from(demo.pipeline.movable_update_mask & (1 << i) != 0);
        }
        // A fully cached frame has no shadow timestamp, not a missing sample.
        let idle = plan.caching_active
            && plan.rebuild_static_mask == 0
            && demo.pipeline.movable_update_mask == 0;
        let vals = [
            tm.shadows_ms
                .or_else(|| (idle && tm.total_ms().is_some()).then_some(0.)),
            tm.occlusion_early_ms,
            tm.prepass_ms,
            tm.pyramid_ms,
            tm.occlusion_late_ms,
            tm.prepass_late_ms,
            tm.light_grid_ms,
            tm.gtao_ms,
            tm.contact_ms,
            tm.god_rays_ms,
            tm.lighting_ms,
            tm.tonemap_ms,
            tm.total_ms(),
        ];
        for (dst, v) in slot_samples.iter_mut().zip(vals) {
            if let Some(ms) = v {
                dst.push(ms);
            }
        }
        let occ = demo.pipeline.renderer.poll_occlusion_stats();
        cand_samples.push(occ.candidates);
        early_samples.push(occ.early_drawn);
        late_samples.push(occ.late_drawn);
        skip_samples.push(occ.skipped);
    }
    let wall_secs = wall_start.elapsed().as_secs_f64().max(1e-9);
    let st = demo.view.stats();
    let cpu = Stats::compute(&mut cpu_samples);
    let frame = Stats::compute(&mut frame_samples);
    let shadow_stats = (!slot_samples[0].is_empty()).then(|| Stats::compute(&mut slot_samples[0]));
    let gpu = PassP50 {
        shadows_ms: shadow_stats.map(|s| s.p50),
        occlusion_early_ms: median_opt(&mut slot_samples[1]),
        prepass_ms: median_opt(&mut slot_samples[2]),
        pyramid_ms: median_opt(&mut slot_samples[3]),
        occlusion_late_ms: median_opt(&mut slot_samples[4]),
        prepass_late_ms: median_opt(&mut slot_samples[5]),
        light_grid_ms: median_opt(&mut slot_samples[6]),
        gtao_ms: median_opt(&mut slot_samples[7]),
        contact_ms: median_opt(&mut slot_samples[8]),
        god_rays_ms: median_opt(&mut slot_samples[9]),
        lighting_ms: median_opt(&mut slot_samples[10]),
        tonemap_ms: median_opt(&mut slot_samples[11]),
        total_ms: median_opt(&mut slot_samples[12]),
    };

    Ok(RowResult {
        label: spec.label.to_string(),
        stages_mask: spec.stages,
        edge_aa: demo.pipeline.renderer.vis_resolve.edge_aa,
        retained_table: spec.retained_table,
        clustered: spec.clustered,
        clustered_shadows: spec.clustered_shadows,
        occlusion: spec.occlusion,
        edit_meshes: spec.edit_meshes,
        warmup,
        frames,
        visible_meshes: st.considered - st.culled,
        fading_meshes: st.fading,
        receiver_culling: demo.settings.csm.receiver_culling,
        camera_move: demo.opts.camera_move,
        frozen: demo.opts.frozen,
        static_rebuilds,
        movable_updates,
        shadow_stats,
        geometry_stats: (!geometry.is_empty()).then(|| Stats::compute(&mut geometry)),
        batch_build_us: if spec.occlusion && spec.stages & STAGE_HDR != 0 {
            batch_build_us(demo)
        } else {
            None
        },
        streamed_bytes,
        evicted_groups,
        peak_resident_bytes,
        stream_budget_kb: demo.opts.stream_budget_kb,
        stream_cap_mb: demo.opts.stream_cap_mb,
        movable_shadow_instances: demo.extractor.telemetry.movable_shadow_instances,
        updated_shadow_layers: demo.pipeline.movable_update_mask.count_ones(),
        lod_fade: demo.view.fade_width(),
        total_meshes: st.considered,
        triangles: st.triangles,
        uploaded_bytes: demo.pipeline.uploaded_bytes,
        clusters_visible: st.clusters_visible,
        clusters_total: st.clusters,
        cluster_ranges: demo.view.clusters.len(),
        occlusion_stats: OcclusionStats {
            sample_seq: 0,
            candidates: median_u32(&mut cand_samples),
            early_drawn: median_u32(&mut early_samples),
            late_drawn: median_u32(&mut late_samples),
            skipped: median_u32(&mut skip_samples),
        },
        cpu,
        frame,
        wall_fps: frames as f64 / wall_secs,
        gpu,
    })
}

pub fn run_micro(scale: usize, lights: usize) -> Result<MicroResults> {
    let mut world = build_world_with(scale, lights, None)?;
    let mut view = RenderList::new();
    view.capture(
        &mut world.scene,
        world.camera,
        frame_width(),
        frame_height(),
    )?;
    let mesh_count = view.table.len();

    // 1. Scene::get_mut::<Mesh> ns/op
    let targets = collect_edit_targets(&world.scene, 1024);
    let get_mut_rounds = 400u32;
    let mut get_mut_samples = Vec::with_capacity(25);
    for _ in 0..25 {
        let start = Instant::now();
        let mut acc = 0.0_f32;
        for _ in 0..get_mut_rounds {
            for &id in &targets {
                if let Some(m) = world.scene.get_mut::<Mesh>(id) {
                    acc += m.material.roughness;
                }
            }
        }
        black_box(acc);
        let ops = (get_mut_rounds as usize * targets.len().max(1)) as f64;
        get_mut_samples.push(start.elapsed().as_secs_f64() * 1e9 / ops);
    }
    let scene_get_mut_ns = Stats::compute(&mut get_mut_samples).p50;

    // 2. InstanceTable full rebuild vs incremental kinetic sync
    let mut table = vela::view::InstanceTable::with_capacity(mesh_count);
    table.sync(&world.scene);
    let mut rebuild_samples = Vec::with_capacity(30);
    for _ in 0..30 {
        table.force_rebuild = true;
        let start = Instant::now();
        let n = table.sync(&world.scene);
        black_box(n);
        rebuild_samples.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    table.force_rebuild = false;
    table.sync(&world.scene);
    let mut sync_samples = Vec::with_capacity(30);
    for _ in 0..30 {
        step_world(&mut world, 1.0 / 60.0, false);
        world.scene.update_world();
        let start = Instant::now();
        let n = table.sync(&world.scene);
        black_box(n);
        sync_samples.push(start.elapsed().as_secs_f64() * 1000.0);
    }

    // 3. simd::cull_boxes & simd::cull_boxes_slabs (Scalar vs active SIMD)
    let [x, y, z, w] = view
        .view_projection()
        .transpose()
        .to_cols_array_2d()
        .map(Vec4::from);
    let planes = [w + x, w - x, w + y, w - y, z, w - z];
    let cam = vela::lighting::camera_slice_from_view(&view);
    let cascades = csm::build_cascades(&cam, world.sun.direction, &csm::CascadeConfig::default());
    let slabs = cascade_slabs(&cascades.simd);
    let boxes = table.boxes();
    let mut bits = Vec::with_capacity(mesh_count.div_ceil(64));
    let mut slab_bits: [Vec<u64>; 4] =
        std::array::from_fn(|_| Vec::with_capacity(mesh_count.div_ceil(64)));

    let bench_cull = |lvl: simd::Level, bits: &mut Vec<u64>| -> f64 {
        let mut s = Vec::with_capacity(60);
        for _ in 0..10 {
            black_box(simd::cull_boxes_with(lvl, &planes, boxes, bits));
        }
        for _ in 0..60 {
            let t = Instant::now();
            black_box(simd::cull_boxes_with(lvl, &planes, boxes, bits));
            s.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        Stats::compute(&mut s).p50
    };
    let bench_slabs = |lvl: simd::Level, out: &mut [Vec<u64>; 4]| -> f64 {
        let mut s = Vec::with_capacity(60);
        for _ in 0..10 {
            black_box(simd::cull_boxes_slabs_with(lvl, &slabs, boxes, out));
        }
        for _ in 0..60 {
            let t = Instant::now();
            black_box(simd::cull_boxes_slabs_with(lvl, &slabs, boxes, out));
            s.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        Stats::compute(&mut s).p50
    };
    let active = simd::level();
    let simd_cull_boxes_scalar_ms = bench_cull(simd::Level::Scalar, &mut bits);
    let simd_cull_boxes_active_ms = bench_cull(active, &mut bits);
    let simd_cull_slabs_scalar_ms = bench_slabs(simd::Level::Scalar, &mut slab_bits);
    let simd_cull_slabs_active_ms = bench_slabs(active, &mut slab_bits);

    // 4. RenderList::extract (kinetic moves only vs 512 mesh edits/frame)
    let edit_512 = collect_edit_targets(&world.scene, 512);
    let mut extract_kin = Vec::with_capacity(40);
    for _ in 0..40 {
        step_world(&mut world, 1.0 / 60.0, false);
        world.scene.update_world();
        let t = Instant::now();
        view.extract(&world.scene, world.camera, frame_width(), frame_height())?;
        extract_kin.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let mut extract_edit = Vec::with_capacity(40);
    for step in 0..40u32 {
        step_world(&mut world, 1.0 / 60.0, false);
        apply_mesh_edits(&mut world.scene, &edit_512, step);
        world.scene.update_world();
        let t = Instant::now();
        view.extract(&world.scene, world.camera, frame_width(), frame_height())?;
        extract_edit.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    Ok(MicroResults {
        simd_level: active.name().to_string(),
        mesh_count,
        scene_get_mut_ns,
        table_rebuild_ms: Stats::compute(&mut rebuild_samples).p50,
        table_sync_kinetic_ms: Stats::compute(&mut sync_samples).p50,
        instanced_rebuild_ms: instances::instanced_rebuild_ms()?,
        uv: instances::uv_timings()?,
        light_timings: light_bench::sweep()?,
        simd_cull_boxes_scalar_ms,
        simd_cull_boxes_active_ms,
        simd_cull_boxes_speedup: simd_cull_boxes_scalar_ms / simd_cull_boxes_active_ms.max(1e-9),
        simd_cull_slabs_scalar_ms,
        simd_cull_slabs_active_ms,
        simd_cull_slabs_speedup: simd_cull_slabs_scalar_ms / simd_cull_slabs_active_ms.max(1e-9),
        extract_kinetic_ms: Stats::compute(&mut extract_kin).p50,
        extract_edited_512_ms: Stats::compute(&mut extract_edit).p50,
    })
}

pub fn print_table(title: &str, rows: &[RowResult]) {
    println!("\n{title}");
    println!(
        "{:<28} {:>7} {:>7} {:>7} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>7} {:>8}",
        "Config",
        "CPU p50",
        "Frm p50",
        "Frm p95",
        "Shd",
        "Pre",
        "Grd",
        "AO",
        "Cnt",
        "Rays",
        "Lit",
        "AA",
        "GPU p50",
        "Wall FPS"
    );
    for r in rows {
        println!(
            "{:<28} {:>7.3} {:>7.3} {:>7.3} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>7} {:>8.1}",
            r.label,
            r.cpu.p50,
            r.frame.p50,
            r.frame.p95,
            fmt_opt(r.gpu.shadows_ms),
            fmt_opt(r.gpu.prepass_ms),
            fmt_opt(r.gpu.light_grid_ms),
            fmt_opt(r.gpu.gtao_ms),
            fmt_opt(r.gpu.contact_ms),
            fmt_opt(r.gpu.god_rays_ms),
            fmt_opt(r.gpu.lighting_ms),
            fmt_opt(r.gpu.tonemap_ms),
            fmt_opt(r.gpu.total_ms),
            r.wall_fps,
        );
        if let Some(us) = r.batch_build_us {
            println!("  Whole-mesh batch preparation: {us:.3} us CPU p50");
        }
        if r.camera_move
            && let Some(s) = r.geometry_stats
        {
            println!(
                "Moving camera: geometry GPU p50 {:.3} ms, p95 {:.3} ms | streamed {} KiB | evicted {} groups | peak {} KiB",
                s.p50,
                s.p95,
                r.streamed_bytes / 1024,
                r.evicted_groups,
                r.peak_resident_bytes / 1024
            );
        }
        if r.camera_move
            && let Some(s) = r.shadow_stats
        {
            println!(
                "Moving camera: shadow mean {:.3} ms, p95 {:.3} ms | static rebuilds {:?} | movable updates {:?}",
                s.mean, s.p95, r.static_rebuilds, r.movable_updates
            );
        }
    }
}

pub fn print_micro(m: &MicroResults) {
    println!(
        "\nCPU & SIMD Micro-benchmarks ({} meshes, kernel: {})",
        m.mesh_count, m.simd_level
    );
    println!(
        "  Scene::get_mut::<Mesh>:      {:>7.2} ns/op",
        m.scene_get_mut_ns
    );
    println!(
        "  InstanceTable::rebuild:      {:>7.3} ms | delta sync (kinetic): {:>6.3} ms",
        m.table_rebuild_ms, m.table_sync_kinetic_ms
    );
    println!(
        "  InstancedMesh (65537 colored): {:>7.3} ms",
        m.instanced_rebuild_ms
    );
    println!(
        "  UV packing (65537 pairs):    {:>7.3} ms scalar -> {:>6.3} ms {} ({:.2}x)",
        m.uv.scalar_ms, m.uv.active_ms, m.simd_level, m.uv.speedup
    );
    for row in &m.light_timings {
        println!(
            "  Local light extraction ({:?}): {:.3} us | {}/{} visible",
            row.fixture,
            row.p50_us,
            row.visible,
            light_bench::LIGHT_COUNT
        );
    }
    println!(
        "  simd::cull_boxes:            {:>7.3} ms scalar -> {:>6.3} ms {} ({:.2}x)",
        m.simd_cull_boxes_scalar_ms,
        m.simd_cull_boxes_active_ms,
        m.simd_level,
        m.simd_cull_boxes_speedup
    );
    println!(
        "  simd::cull_boxes_slabs (4x): {:>7.3} ms scalar -> {:>6.3} ms {} ({:.2}x)",
        m.simd_cull_slabs_scalar_ms,
        m.simd_cull_slabs_active_ms,
        m.simd_level,
        m.simd_cull_slabs_speedup
    );
    println!(
        "  RenderList::extract:         {:>7.3} ms kinetic | {:>6.3} ms (+512 mesh edits)",
        m.extract_kinetic_ms, m.extract_edited_512_ms
    );
}

pub fn row_to_json(r: &RowResult) -> Value {
    json!({
        "label": r.label,
        "stages_mask": r.stages_mask,
        "features": {
            "retained_table": r.retained_table,
            "edge_aa": r.edge_aa,
            "clusters": r.clustered,
            "clustered_shadows": r.clustered_shadows,
            "receiver_culling": r.receiver_culling,
            "camera_move": r.camera_move,
            "frozen": r.frozen,
            "occlusion": r.occlusion,
            "edit_meshes": r.edit_meshes,
        },
        "warmup": r.warmup,
        "frames": r.frames,
        "visible_meshes": r.visible_meshes,
        "fading_meshes": r.fading_meshes,
        "movable_shadow_instances": r.movable_shadow_instances,
        "updated_movable_layers": r.updated_shadow_layers,
        "static_rebuilds": r.static_rebuilds,
        "movable_updates": r.movable_updates,
        "geometry": {
            "gpu_ms_p50": opt_round3(r.geometry_stats.map(|s| s.p50)),
            "batch_build_us_p50": opt_round3(r.batch_build_us),
            "gpu_ms_p95": opt_round3(r.geometry_stats.map(|s| s.p95)),
            "stream_budget_kb": r.stream_budget_kb,
            "stream_cap_mb": r.stream_cap_mb,
            "streamed_bytes": r.streamed_bytes,
            "evicted_groups": r.evicted_groups,
            "peak_resident_bytes": r.peak_resident_bytes,
        },
        "shadow_ms_mean": opt_round3(r.shadow_stats.map(|s| s.mean)),
        "shadow_ms_p95": opt_round3(r.shadow_stats.map(|s| s.p95)),
        "lod_fade": r.lod_fade,
        "total_meshes": r.total_meshes,
        "triangles": r.triangles,
        "uploaded_bytes": r.uploaded_bytes,
        "clusters_visible": r.clusters_visible,
        "clusters_total": r.clusters_total,
        "cluster_ranges": r.cluster_ranges,
        "occlusion_stats": {
            "candidates": r.occlusion_stats.candidates,
            "early_drawn": r.occlusion_stats.early_drawn,
            "late_drawn": r.occlusion_stats.late_drawn,
            "skipped": r.occlusion_stats.skipped,
        },
        "cpu_ms_p50": round3(r.cpu.p50),
        "cpu_ms_p95": round3(r.cpu.p95),
        "frame_ms_p50": round3(r.frame.p50),
        "frame_ms_p95": round3(r.frame.p95),
        "wall_fps": (r.wall_fps * 10.0).round() / 10.0,
        "gpu_ms_p50": {
            "shadows": opt_round3(r.gpu.shadows_ms),
            "occlusion_early": opt_round3(r.gpu.occlusion_early_ms),
            "prepass": opt_round3(r.gpu.prepass_ms),
            "pyramid": opt_round3(r.gpu.pyramid_ms),
            "occlusion_late": opt_round3(r.gpu.occlusion_late_ms),
            "prepass_late": opt_round3(r.gpu.prepass_late_ms),
            "light_grid": opt_round3(r.gpu.light_grid_ms),
            "gtao": opt_round3(r.gpu.gtao_ms),
            "contact": opt_round3(r.gpu.contact_ms),
            "god_rays": opt_round3(r.gpu.god_rays_ms),
            "lighting": opt_round3(r.gpu.lighting_ms),
            "tonemap": opt_round3(r.gpu.tonemap_ms),
            "total": opt_round3(r.gpu.total_ms),
        }
    })
}

pub fn garden_payload(
    stages: &[RowResult],
    ab: &[RowResult],
    micro: Option<&MicroResults>,
    shaders: Option<&shader_bench::ShaderBenchResults>,
) -> Value {
    let stage_vals: Vec<Value> = stages.iter().map(row_to_json).collect();
    let ab_vals: Vec<Value> = ab.iter().map(row_to_json).collect();
    let micro_val = micro.map_or(Value::Null, |m| {
        json!({
            "simd_level": m.simd_level,
            "mesh_count": m.mesh_count,
            "scene_get_mut_ns": (m.scene_get_mut_ns * 100.0).round() / 100.0,
            "table_rebuild_ms": round3(m.table_rebuild_ms),
            "table_sync_kinetic_ms": round3(m.table_sync_kinetic_ms),
            "instanced_rebuild_ms": round3(m.instanced_rebuild_ms),
            "uv_pack_scalar_ms": round3(m.uv.scalar_ms),
            "uv_pack_active_ms": round3(m.uv.active_ms),
            "uv_pack_speedup": (m.uv.speedup * 100.).round() / 100.,
            "local_light_extraction": m.light_timings.iter().map(light_bench::LightTiming::json).collect::<Vec<_>>(),
            "simd_cull_boxes_scalar_ms": round3(m.simd_cull_boxes_scalar_ms),
            "simd_cull_boxes_active_ms": round3(m.simd_cull_boxes_active_ms),
            "simd_cull_boxes_speedup": (m.simd_cull_boxes_speedup * 100.0).round() / 100.0,
            "simd_cull_slabs_scalar_ms": round3(m.simd_cull_slabs_scalar_ms),
            "simd_cull_slabs_active_ms": round3(m.simd_cull_slabs_active_ms),
            "simd_cull_slabs_speedup": (m.simd_cull_slabs_speedup * 100.0).round() / 100.0,
            "extract_kinetic_ms": round3(m.extract_kinetic_ms),
            "extract_edited_512_ms": round3(m.extract_edited_512_ms),
        })
    });
    let shaders_val = shaders.map_or(Value::Null, shader_bench::shader_bench_json);
    json!({
        "stages": stage_vals,
        "ab_features": ab_vals,
        "micro": micro_val,
        "shaders": shaders_val,
    })
}

pub fn print_compare(path: &str, section: &str, rows: &[RowResult]) -> Result<()> {
    let resolved = report::resolve_compare_path(path)?;
    let text =
        fs::read_to_string(&resolved).with_context(|| format!("read baseline {resolved}"))?;
    let root: Value = serde_json::from_str(&text).with_context(|| format!("parse {resolved}"))?;
    let Some(base_rows) = root
        .get("garden")
        .and_then(|g| g.get(section))
        .and_then(Value::as_array)
    else {
        return Ok(());
    };
    println!("\nBefore/After Delta vs {resolved} (garden.{section})");
    println!(
        "{:<28} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}",
        "Config", "Base CPU", "Now CPU", "dCPU %", "Base Frm", "Now Frm", "dFrm %"
    );
    for r in rows {
        let Some(b) = base_rows
            .iter()
            .find(|v| v.get("label").and_then(Value::as_str) == Some(r.label.as_str()))
        else {
            continue;
        };
        let b_cpu = b.get("cpu_ms_p50").and_then(Value::as_f64).unwrap_or(0.0);
        let b_frm = b.get("frame_ms_p50").and_then(Value::as_f64).unwrap_or(0.0);
        let d_cpu = if b_cpu > 1e-6 {
            (r.cpu.p50 - b_cpu) / b_cpu * 100.0
        } else {
            0.0
        };
        let d_frm = if b_frm > 1e-6 {
            (r.frame.p50 - b_frm) / b_frm * 100.0
        } else {
            0.0
        };
        println!(
            "{:<28} {:>9.3} {:>9.3} {:>+8.1}% {:>9.3} {:>9.3} {:>+8.1}%",
            r.label, b_cpu, r.cpu.p50, d_cpu, b_frm, r.frame.p50, d_frm
        );
    }
    Ok(())
}

pub fn run(demo: &mut GardenDemo, info: &w::AdapterInfo, view: &w::TextureView) -> Result<()> {
    let warmup = demo.opts.warmup;
    let frames = demo.opts.frames.unwrap_or(90).max(16);
    println!(
        "Vela Garden Benchmark | Adapter: {} ({:?}) | {}x{} | Warmup: {} | Frames: {} | Meshes: {} ({} static, {} movable) | Lights: {} | Shadow: {}x{}x{} | SIMD: {}",
        info.name,
        info.backend,
        frame_width(),
        frame_height(),
        warmup,
        frames,
        demo.world.stats.static_meshes + demo.world.stats.movable_meshes,
        demo.world.stats.static_meshes,
        demo.world.stats.movable_meshes,
        demo.world.stats.local_lights,
        demo.opts.shadow_size,
        demo.opts.shadow_size,
        demo.opts.cascades,
        simd::level().name(),
    );

    let mut stage_rows = Vec::with_capacity(7);
    let mut ab_rows = Vec::with_capacity(5);
    let mut micro_res = None;
    let mut shader_res = None;

    if demo.opts.benchmark {
        if demo.opts.single {
            let spec = ConfigSpec {
                label: "custom",
                stages: demo.settings.stages,
                retained_table: demo.opts.retained_table,
                clustered: demo.opts.clustered,
                clustered_shadows: demo.opts.clustered_shadows,
                occlusion: demo.opts.occlusion,
                edit_meshes: 0,
            };
            ab_rows.push(measure_row(demo, view, &spec, warmup, frames)?);
            print_table("Single Configuration (median p50 / p95)", &ab_rows);
        } else {
            let sunset = STAGE_ALL | crate::ATMOSPHERE;
            let stage_configs = [
                ("0: LDR No Shadows", 0),
                ("1: CSM Uncached", STAGE_CSM),
                ("1+2: CSM + Shadow Cache", STAGE_CSM | STAGE_SHADOW_CACHE),
                (
                    "1-3: + HDR + Prepass Split",
                    STAGE_CSM | STAGE_SHADOW_CACHE | STAGE_HDR,
                ),
                (
                    "1-5: + GTAO/Bent + Contact",
                    STAGE_CSM
                        | STAGE_SHADOW_CACHE
                        | STAGE_HDR
                        | STAGE_GTAO
                        | STAGE_BENT_NORMAL
                        | STAGE_CONTACT_SHADOWS,
                ),
                ("1-6: All enabled stages", STAGE_ALL),
                ("Sunset: + Haze + Shafts", sunset),
            ];
            for (label, mask) in stage_configs {
                let spec = ConfigSpec {
                    label,
                    stages: mask,
                    retained_table: demo.opts.retained_table,
                    clustered: demo.opts.clustered,
                    clustered_shadows: demo.opts.clustered_shadows,
                    occlusion: demo.opts.occlusion,
                    edit_meshes: 0,
                };
                stage_rows.push(measure_row(demo, view, &spec, warmup, frames)?);
            }
            print_table("Lighting Stage Sweep (median p50 / p95)", &stage_rows);

            let ab_specs = [
                ConfigSpec {
                    label: "ab: retained table",
                    stages: sunset,
                    retained_table: true,
                    clustered: false,
                    clustered_shadows: demo.opts.clustered_shadows,
                    occlusion: false,
                    edit_meshes: 0,
                },
                ConfigSpec {
                    label: "ab: no retained table",
                    stages: sunset,
                    retained_table: false,
                    clustered: false,
                    clustered_shadows: demo.opts.clustered_shadows,
                    occlusion: false,
                    edit_meshes: 0,
                },
                ConfigSpec {
                    label: "ab: 512 mesh edits/frame",
                    stages: sunset,
                    retained_table: true,
                    clustered: false,
                    clustered_shadows: demo.opts.clustered_shadows,
                    occlusion: false,
                    edit_meshes: 512,
                },
                ConfigSpec {
                    label: "ab: clusters",
                    stages: sunset,
                    retained_table: true,
                    clustered: true,
                    clustered_shadows: demo.opts.clustered_shadows,
                    occlusion: false,
                    edit_meshes: 0,
                },
                ConfigSpec {
                    label: "ab: clusters + occlusion",
                    stages: sunset,
                    retained_table: true,
                    clustered: true,
                    clustered_shadows: demo.opts.clustered_shadows,
                    occlusion: true,
                    edit_meshes: 0,
                },
            ];
            for spec in &ab_specs {
                ab_rows.push(measure_row(demo, view, spec, warmup, frames)?);
            }
            print_table("A/B Feature Matrix (Sunset, median p50 / p95)", &ab_rows);
            let m = run_micro(demo.opts.scale, demo.opts.lights)?;
            print_micro(&m);
            micro_res = Some(m);
            let s = shader_bench::run_shader_bench(demo, view, warmup.min(16), frames.min(48))?;
            shader_bench::print_shader_bench(&s);
            shader_res = Some(s);
        }
    } else if demo.opts.micro {
        let m = run_micro(demo.opts.scale, demo.opts.lights)?;
        print_micro(&m);
        micro_res = Some(m);
    }

    if let Some(compare_path) = demo.opts.compare.clone() {
        if !stage_rows.is_empty() {
            print_compare(&compare_path, "stages", &stage_rows)?;
        }
        if !ab_rows.is_empty() {
            print_compare(&compare_path, "ab_features", &ab_rows)?;
        }
    }
    if demo.opts.save || demo.opts.json.is_some() {
        let payload = garden_payload(
            &stage_rows,
            &ab_rows,
            micro_res.as_ref(),
            shader_res.as_ref(),
        );
        report::save_section(report::SaveRequest {
            info,
            resolution: [frame_width(), frame_height()],
            key: "garden",
            payload,
            explicit_path: demo.opts.json.as_deref(),
            save_auto: demo.opts.save,
        })?;
    }
    Ok(())
}
