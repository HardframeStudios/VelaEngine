//! Headless A/B frame benchmark, cluster CPU/SIMD micro-benchmarks, JSON persistence,
//! and baseline `--compare` reporting for `examples/terrain.rs`.

use crate::{TerrainDemo, frame_height, frame_width, report};
use anyhow::{Context, Result};
use std::{fs, hint::black_box, time::Instant};
use vela::{
    clusters::{ClusterCull, Clusters},
    devtools::{Value, json, serde_json},
    gpu::wgpu as w,
    lighting::{OcclusionStats, PassTimings},
    prelude::*,
    simd::{self, BoxesMut},
};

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

#[derive(Clone, Copy, Debug)]
pub struct ModeSpec {
    pub label: &'static str,
    pub clustered: bool,
    pub occlusion: bool,
    pub retained_table: bool,
}

#[derive(Clone, Debug)]
pub struct PassP50 {
    pub shadows_ms: Option<f64>,
    pub occlusion_early_ms: Option<f64>,
    pub prepass_ms: Option<f64>,
    pub pyramid_ms: Option<f64>,
    pub occlusion_late_ms: Option<f64>,
    pub prepass_late_ms: Option<f64>,
    pub gtao_ms: Option<f64>,
    pub contact_ms: Option<f64>,
    pub lighting_ms: Option<f64>,
    pub tonemap_ms: Option<f64>,
    pub total_ms: Option<f64>,
}

impl PassP50 {
    pub fn occlusion_total(&self) -> Option<f64> {
        let mut any = false;
        let mut sum = 0.0;
        for v in [
            self.occlusion_early_ms,
            self.pyramid_ms,
            self.occlusion_late_ms,
        ]
        .into_iter()
        .flatten()
        {
            any = true;
            sum += v;
        }
        any.then_some(sum)
    }

    pub fn prepass_total(&self) -> Option<f64> {
        let mut any = false;
        let mut sum = 0.0;
        for v in [self.prepass_ms, self.prepass_late_ms]
            .into_iter()
            .flatten()
        {
            any = true;
            sum += v;
        }
        any.then_some(sum)
    }
}

#[derive(Clone, Debug)]
pub struct ModeResult {
    pub label: String,
    pub clustered: bool,
    pub clustered_shadows: bool,
    pub shadows: bool,
    pub occlusion: bool,
    pub retained_table: bool,
    pub warmup: u32,
    pub frames: u32,
    pub in_frustum_tris: u64,
    pub clusters_visible: usize,
    pub clusters_total: usize,
    pub ranges: usize,
    pub occlusion_stats: OcclusionStats,
    pub cpu: Stats,
    pub frame: Stats,
    pub wall_fps: f64,
    pub gpu: PassP50,
}

#[derive(Clone, Debug)]
pub struct ClusterMicroRow {
    pub count: usize,
    pub transform_scalar_ms: f64,
    pub transform_active_ms: f64,
    pub transform_speedup: f64,
    pub cull_run_ms: f64,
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

pub fn measure_mode(
    demo: &mut TerrainDemo,
    view: &w::TextureView,
    spec: ModeSpec,
    warmup: u32,
    frames: u32,
) -> Result<ModeResult> {
    demo.set_clustered(spec.clustered)?;
    demo.set_occlusion(spec.occlusion);
    demo.set_retained_table(spec.retained_table);
    demo.pipeline.extractor.invalidate_static_shadows();

    let cap = frames as usize;
    let mut cpu_samples = Vec::with_capacity(cap);
    let mut frame_samples = Vec::with_capacity(cap);
    let mut slot_samples: [Vec<f64>; 11] = std::array::from_fn(|_| Vec::with_capacity(cap));
    let mut cand_samples = Vec::with_capacity(cap);
    let mut early_samples = Vec::with_capacity(cap);
    let mut late_samples = Vec::with_capacity(cap);
    let mut skip_samples = Vec::with_capacity(cap);
    let mut wall_start = Instant::now();

    for frame in 0..(warmup + frames) {
        if frame == warmup {
            wall_start = Instant::now();
        }
        // The same walk and turn for every mode.
        let step = frame as f32;
        demo.yaw = 0.4 + step * 0.01;
        demo.cam_pos = Vec3::new(step * 1.5, 0.0, step * -1.1);
        demo.walk(0.0, 0.0);

        let start = Instant::now();
        let cpu_ms = demo.draw(view, frame_width(), frame_height())?;
        demo.device.poll(w::PollType::wait_indefinitely())?;
        let frame_ms = start.elapsed().as_secs_f64() * 1000.0;

        let tm: PassTimings = demo.pipeline.renderer.poll_timings();
        let occ: OcclusionStats = demo.pipeline.renderer.poll_occlusion_stats();
        if frame >= warmup {
            cpu_samples.push(cpu_ms);
            frame_samples.push(frame_ms);
            let vals = [
                tm.shadows_ms,
                tm.occlusion_early_ms,
                tm.prepass_ms,
                tm.pyramid_ms,
                tm.occlusion_late_ms,
                tm.prepass_late_ms,
                tm.gtao_ms,
                tm.contact_ms,
                tm.lighting_ms,
                tm.tonemap_ms,
                tm.total_ms(),
            ];
            for (dst, v) in slot_samples.iter_mut().zip(vals) {
                if let Some(ms) = v {
                    dst.push(ms);
                }
            }
            cand_samples.push(occ.candidates);
            early_samples.push(occ.early_drawn);
            late_samples.push(occ.late_drawn);
            skip_samples.push(occ.skipped);
        }
    }
    let wall_secs = wall_start.elapsed().as_secs_f64().max(1e-9);
    let st = demo.pipeline.list.stats();
    let gpu = PassP50 {
        shadows_ms: median_opt(&mut slot_samples[0]),
        occlusion_early_ms: median_opt(&mut slot_samples[1]),
        prepass_ms: median_opt(&mut slot_samples[2]),
        pyramid_ms: median_opt(&mut slot_samples[3]),
        occlusion_late_ms: median_opt(&mut slot_samples[4]),
        prepass_late_ms: median_opt(&mut slot_samples[5]),
        gtao_ms: median_opt(&mut slot_samples[6]),
        contact_ms: median_opt(&mut slot_samples[7]),
        lighting_ms: median_opt(&mut slot_samples[8]),
        tonemap_ms: median_opt(&mut slot_samples[9]),
        total_ms: median_opt(&mut slot_samples[10]),
    };

    Ok(ModeResult {
        label: spec.label.to_string(),
        clustered: spec.clustered,
        clustered_shadows: demo.opts.clustered_shadows,
        shadows: demo.opts.shadows,
        occlusion: spec.occlusion,
        retained_table: spec.retained_table,
        warmup,
        frames,
        in_frustum_tris: st.triangles,
        clusters_visible: st.clusters_visible,
        clusters_total: st.clusters,
        ranges: demo.pipeline.list.clusters.len(),
        occlusion_stats: OcclusionStats {
            sample_seq: 0,
            candidates: median_u32(&mut cand_samples),
            early_drawn: median_u32(&mut early_samples),
            late_drawn: median_u32(&mut late_samples),
            skipped: median_u32(&mut skip_samples),
        },
        cpu: Stats::compute(&mut cpu_samples),
        frame: Stats::compute(&mut frame_samples),
        wall_fps: frames as f64 / wall_secs,
        gpu,
    })
}

#[derive(Clone, Copy, Debug)]
pub struct BoundsTimings {
    pub triangles: usize,
    pub extremals_ns: f64,
    pub sphere_ns: f64,
    pub cone_ns: f64,
    pub packed_cone_ns: f64,
    pub partition_triangles: usize,
    pub partition_us: f64,
}

/// Time the construction kernels on consecutive groups of terrain triangles.
/// Gather vertices once so indexing and allocation are outside the samples.
pub fn bench_bounds(geometry: &Geometry) -> BoundsTimings {
    let indices = geometry.indices().as_chunks::<3>().0;
    let triangles = vela::clusters::MAX_GPU_CLUSTER_TRIANGLES.min(indices.len());
    let vertices = geometry.vertices();
    let faces: Vec<_> = indices
        .iter()
        .take(64 * triangles)
        .map(|face| face.map(|i| vertices[i as usize].position))
        .collect();
    // Restore the same centroid sequence before every in-place partition.
    let centers: Vec<_> = faces
        .iter()
        .enumerate()
        .map(|(i, face)| {
            let [a, b, c] = face.map(Vec3::from);
            ((a + b + c) / 3., i as u32)
        })
        .collect();
    let mut work = Vec::with_capacity(centers.len());
    let mut partition_samples = [0.; 31];
    for us in &mut partition_samples {
        work.clone_from(&centers);
        let start = Instant::now();
        vela::clusters::partition(black_box(&mut work), triangles);
        *us = start.elapsed().as_secs_f64() * 1e6;
    }
    let groups = faces.chunks_exact(triangles);
    let measure = |kernel: fn(&[[[f32; 3]; 3]])| {
        let mut samples = [0.; 31];
        for ns in &mut samples {
            let start = Instant::now();
            for group in groups.clone() {
                kernel(black_box(group));
            }
            *ns = start.elapsed().as_secs_f64() * 1e9 / groups.len() as f64;
        }
        Stats::compute(&mut samples).p50
    };
    BoundsTimings {
        triangles,
        partition_triangles: centers.len(),
        partition_us: Stats::compute(&mut partition_samples).p50,
        extremals_ns: measure(|group| {
            black_box(simd::epos14_extremals(group.as_flattened()));
        }),
        sphere_ns: measure(|group| {
            black_box(simd::compute_sphere_epos14(group.as_flattened()));
        }),
        cone_ns: measure(|group| {
            black_box(simd::compute_normal_cone(group, None));
        }),
        packed_cone_ns: measure(|group| {
            black_box(simd::compute_packed_normal_cone(group, None));
        }),
    }
}

pub fn synthetic_clusters(count: usize) -> Clusters {
    let mut clusters = Clusters::with_capacity(count);
    let side = (count as f32).sqrt().ceil().max(1.0);
    for i in 0..count {
        let gx = (i as f32) % side;
        let gz = ((i as f32) / side).floor();
        let x = (gx / side - 0.5) * 1600.0;
        let z = (gz / side - 0.5) * 1600.0;
        let y = 30.0 * (x * 0.011).sin() * (z * 0.009).cos();
        clusters.ranges.push([(i as u32) * 384, 384]);
        clusters.cx.push(x);
        clusters.cy.push(y);
        clusters.cz.push(z);
        clusters.hx.push(6.0);
        clusters.hy.push(4.5);
        clusters.hz.push(6.0);
    }
    clusters
}

pub fn bench_cluster_count(
    clusters: &Clusters,
    planes: &[Vec4; 6],
    world: &glam::Affine3A,
) -> ClusterMicroRow {
    let n = clusters.len();
    let mut cull = ClusterCull::with_capacity(n);
    let mut cx = vec![0.0; n];
    let mut cy = vec![0.0; n];
    let mut cz = vec![0.0; n];
    let mut hx = vec![0.0; n];
    let mut hy = vec![0.0; n];
    let mut hz = vec![0.0; n];
    let src = clusters.boxes();

    let mut bench_xform = |lvl: simd::Level| -> f64 {
        let mut samples = Vec::with_capacity(60);
        for _ in 0..10 {
            let dst = BoxesMut {
                cx: &mut cx,
                cy: &mut cy,
                cz: &mut cz,
                hx: &mut hx,
                hy: &mut hy,
                hz: &mut hz,
            };
            black_box(simd::transform_boxes_with(lvl, world, src, dst));
        }
        for _ in 0..60 {
            let start = Instant::now();
            let dst = BoxesMut {
                cx: &mut cx,
                cy: &mut cy,
                cz: &mut cz,
                hx: &mut hx,
                hy: &mut hy,
                hz: &mut hz,
            };
            black_box(simd::transform_boxes_with(lvl, world, src, dst));
            samples.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        Stats::compute(&mut samples).p50
    };

    let active = simd::level();
    let transform_scalar_ms = bench_xform(simd::Level::Scalar);
    let transform_active_ms = bench_xform(active);

    let mut run_samples = Vec::with_capacity(60);
    for _ in 0..10 {
        black_box(cull.run(planes, world, clusters));
    }
    for _ in 0..60 {
        let start = Instant::now();
        black_box(cull.run(planes, world, clusters));
        run_samples.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    let cull_run_ms = Stats::compute(&mut run_samples).p50;

    ClusterMicroRow {
        count: n,
        transform_scalar_ms,
        transform_active_ms,
        transform_speedup: transform_scalar_ms / transform_active_ms.max(1e-9),
        cull_run_ms,
    }
}

pub fn run_cluster_micro(demo: &TerrainDemo) -> Vec<ClusterMicroRow> {
    let [x, y, z, w] = demo
        .pipeline
        .list
        .view_projection()
        .transpose()
        .to_cols_array_2d()
        .map(Vec4::from);
    let planes = [w + x, w - x, w + y, w - y, z, w - z];
    let world = glam::Affine3A::from_scale_rotation_translation(
        Vec3::new(1.02, 0.98, 1.01),
        Quat::from_rotation_y(0.25),
        Vec3::new(12.0, -4.0, 7.0),
    );
    let mut rows = Vec::with_capacity(3);
    if let Some(real) = demo.geometry.clusters() {
        rows.push(bench_cluster_count(real, &planes, &world));
    }
    let synth_62k = synthetic_clusters(62_500);
    rows.push(bench_cluster_count(&synth_62k, &planes, &world));
    let synth_140k = synthetic_clusters(140_625);
    rows.push(bench_cluster_count(&synth_140k, &planes, &world));
    rows
}

pub fn print_table(rows: &[ModeResult]) {
    println!(
        "{:<22} {:>10} {:>13} {:>6} {:>9} {:>7} {:>7} {:>7} {:>6} {:>7} {:>7} {:>6} {:>7}",
        "Mode",
        "InFrustum",
        "Clusters",
        "Ranges",
        "Skipped",
        "CPU p50",
        "Frm p50",
        "Frm p95",
        "Shd",
        "Pre+Lt",
        "Pyr+Oc",
        "Lit",
        "GPU p50"
    );
    for r in rows {
        let skipped_str = if r.occlusion_stats.candidates > 0 {
            format!(
                "{}/{}",
                r.occlusion_stats.skipped, r.occlusion_stats.candidates
            )
        } else {
            "--".into()
        };
        println!(
            "{:<22} {:>10} {:>13} {:>6} {:>9} {:>7.3} {:>7.3} {:>7.3} {:>6} {:>7} {:>7} {:>6} {:>7}",
            r.label,
            r.in_frustum_tris,
            format!("{}/{}", r.clusters_visible, r.clusters_total),
            r.ranges,
            skipped_str,
            r.cpu.p50,
            r.frame.p50,
            r.frame.p95,
            fmt_opt(r.gpu.shadows_ms),
            fmt_opt(r.gpu.prepass_total()),
            fmt_opt(r.gpu.occlusion_total()),
            fmt_opt(r.gpu.lighting_ms),
            fmt_opt(r.gpu.total_ms),
        );
    }
}

pub fn print_micro(rows: &[ClusterMicroRow]) {
    let lvl = simd::level().name();
    println!("\nCluster CPU & SIMD Micro-benchmarks (kernel: {lvl})");
    println!(
        "  {:<12} {:>12} {:>12} {:>9} {:>14}",
        "Clusters", "Xform Scalar", "Xform SIMD", "Speedup", "ClusterCull"
    );
    for r in rows {
        println!(
            "  {:<12} {:>9.3} ms {:>9.3} ms {:>8.2}x {:>11.3} ms",
            r.count,
            r.transform_scalar_ms,
            r.transform_active_ms,
            r.transform_speedup,
            r.cull_run_ms
        );
    }
}

pub fn row_to_json(r: &ModeResult) -> Value {
    json!({
        "label": r.label,
        "features": {
            "clusters": r.clustered,
            "clustered_shadows": r.clustered_shadows,
            "shadows": r.shadows,
            "occlusion": r.occlusion,
            "retained_table": r.retained_table,
        },
        "warmup": r.warmup,
        "frames": r.frames,
        "in_frustum_tris": r.in_frustum_tris,
        "clusters_visible": r.clusters_visible,
        "clusters_total": r.clusters_total,
        "ranges": r.ranges,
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
            "gtao": opt_round3(r.gpu.gtao_ms),
            "contact": opt_round3(r.gpu.contact_ms),
            "lighting": opt_round3(r.gpu.lighting_ms),
            "tonemap": opt_round3(r.gpu.tonemap_ms),
            "total": opt_round3(r.gpu.total_ms),
        }
    })
}

pub fn terrain_payload(
    demo: &TerrainDemo,
    modes: &[ModeResult],
    micro: &[ClusterMicroRow],
    bounds: Option<BoundsTimings>,
) -> Value {
    let mode_vals: Vec<Value> = modes.iter().map(row_to_json).collect();
    let micro_vals: Vec<Value> = micro
        .iter()
        .map(|m| {
            json!({
                "clusters": m.count,
                "simd_level": simd::level().name(),
                "transform_scalar_ms": round3(m.transform_scalar_ms),
                "transform_active_ms": round3(m.transform_active_ms),
                "transform_speedup": (m.transform_speedup * 100.0).round() / 100.0,
                "cull_run_ms": round3(m.cull_run_ms),
            })
        })
        .collect();
    json!({
        "triangles": demo.geometry.indices().len() / 3,
        "clusters": demo.geometry.clusters().map_or(0, |c| c.len()),
        "cluster_triangles": demo.opts.cluster_triangles,
        "dag_groups": demo.geometry.dag().map_or(0, |dag| dag.groups.len()),
        "build_ms": round3(demo.build_ms),
        "shadows": demo.opts.shadows,
        "modes": mode_vals,
        "cluster_micro": micro_vals,
        "bounds_micro": bounds.map(|b| json!({
            "triangles": b.triangles,
            "extremals_ns": round3(b.extremals_ns),
            "sphere_ns": round3(b.sphere_ns),
            "cone_ns": round3(b.cone_ns),
            "packed_cone_ns": round3(b.packed_cone_ns),
            "partition_triangles": b.partition_triangles,
            "partition_us": round3(b.partition_us),
        })),
    })
}

pub fn print_compare(path: &str, shadows: bool, rows: &[ModeResult]) -> Result<()> {
    let resolved = report::resolve_compare_path(path)?;
    let text =
        fs::read_to_string(&resolved).with_context(|| format!("read baseline {resolved}"))?;
    let root: Value = serde_json::from_str(&text).with_context(|| format!("parse {resolved}"))?;
    let section = if shadows {
        "terrain_shadows"
    } else {
        "terrain_no_shadows"
    };
    let Some(base_rows) = root
        .get(section)
        .and_then(|s| s.get("modes"))
        .and_then(Value::as_array)
    else {
        return Ok(());
    };
    println!("\nBefore/After Delta vs {resolved} ({section})");
    println!(
        "{:<22} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}",
        "Mode", "Base CPU", "Now CPU", "dCPU %", "Base Frm", "Now Frm", "dFrm %"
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
            "{:<22} {:>9.3} {:>9.3} {:>+8.1}% {:>9.3} {:>9.3} {:>+8.1}%",
            r.label, b_cpu, r.cpu.p50, d_cpu, b_frm, r.frame.p50, d_frm
        );
    }
    Ok(())
}

pub fn run(demo: &mut TerrainDemo, info: &w::AdapterInfo, view: &w::TextureView) -> Result<()> {
    let warmup = demo.opts.warmup;
    let frames = demo.opts.frames.unwrap_or(120).max(20);
    println!(
        "Vela Terrain Benchmark | {} ({:?}) | {}x{} | Warmup: {warmup} | Frames: {frames} | {} tris, {} clusters of <= {} | Shadows: {} | SIMD: {}",
        info.name,
        info.backend,
        frame_width(),
        frame_height(),
        demo.geometry.indices().len() / 3,
        demo.geometry.clusters().map_or(0, |c| c.len()),
        demo.opts.cluster_triangles,
        if demo.opts.shadows { "ON" } else { "OFF" },
        simd::level().name(),
    );

    println!(
        "Cluster build: {:.1} ms ({} DAG groups)",
        demo.build_ms,
        demo.geometry.dag().map_or(0, |dag| dag.groups.len()),
    );

    let mut mode_rows = Vec::with_capacity(4);
    if demo.opts.benchmark {
        if demo.opts.single {
            let spec = ModeSpec {
                label: "custom",
                clustered: demo.opts.clustered,
                occlusion: demo.opts.occlusion,
                retained_table: demo.opts.retained_table,
            };
            mode_rows.push(measure_mode(demo, view, spec, warmup, frames)?);
        } else {
            let specs = [
                ModeSpec {
                    label: "whole",
                    clustered: false,
                    occlusion: false,
                    retained_table: true,
                },
                ModeSpec {
                    label: "whole (no retained)",
                    clustered: false,
                    occlusion: false,
                    retained_table: false,
                },
                ModeSpec {
                    label: "clusters",
                    clustered: true,
                    occlusion: false,
                    retained_table: true,
                },
                ModeSpec {
                    label: "clusters + occlusion",
                    clustered: true,
                    occlusion: true,
                    retained_table: true,
                },
            ];
            for spec in specs {
                mode_rows.push(measure_mode(demo, view, spec, warmup, frames)?);
            }
        }
        print_table(&mode_rows);
    } else {
        // Ensure `demo.pipeline.list` has a valid projection matrix for `--micro` only.
        demo.draw(view, frame_width(), frame_height())?;
        demo.device.poll(w::PollType::wait_indefinitely())?;
    }

    let micro_rows = if demo.opts.micro || (demo.opts.benchmark && !demo.opts.single) {
        let rows = run_cluster_micro(demo);
        print_micro(&rows);
        rows
    } else {
        Vec::with_capacity(0)
    };

    let bounds = (!micro_rows.is_empty()).then(|| {
        let b = bench_bounds(&demo.geometry);
        println!(
            "  Bounds ({} triangles): EPOS scan {:.1} ns | sphere {:.1} ns | cone {:.1} ns | packed {:.1} ns",
            b.triangles, b.extremals_ns, b.sphere_ns, b.cone_ns, b.packed_cone_ns
        );
        println!(
            "  Spatial partition ({} triangles, {} per leaf): {:.1} us",
            b.partition_triangles, b.triangles, b.partition_us
        );
        b
    });

    if let Some(compare_path) = demo.opts.compare.clone()
        && !mode_rows.is_empty()
    {
        print_compare(&compare_path, demo.opts.shadows, &mode_rows)?;
    }
    if demo.opts.save || demo.opts.json.is_some() {
        let key = if demo.opts.shadows {
            "terrain_shadows"
        } else {
            "terrain_no_shadows"
        };
        let payload = terrain_payload(demo, &mode_rows, &micro_rows, bounds);
        report::save_section(report::SaveRequest {
            info,
            resolution: [frame_width(), frame_height()],
            key,
            payload,
            explicit_path: demo.opts.json.as_deref(),
            save_auto: demo.opts.save,
        })?;
    }
    Ok(())
}
