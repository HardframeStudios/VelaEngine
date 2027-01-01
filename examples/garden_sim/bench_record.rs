//! Garden JSON rows and baseline comparison. Serialize only after measurement.
use super::{MicroResults, RowResult, light_bench, opt_round3, report, round3, shader_bench};
use anyhow::Result;
use vela::devtools::{Value, json};

#[derive(Clone, Copy, Debug)]
pub struct ShadowFrame {
    pub frame: u32,
    pub static_mask: u8,
    pub transient_mask: u8,
    pub movable_mask: u8,
    pub shadow_ms: Option<f64>,
    pub gpu_ms: Option<f64>,
    pub frame_ms: f64,
}

impl ShadowFrame {
    pub fn json(&self) -> Value {
        json!({
            "frame": self.frame,
            "static_rebuild_mask": self.static_mask,
            "transient_static_mask": self.transient_mask,
            "movable_update_mask": self.movable_mask,
            "shadow_ms": opt_round3(self.shadow_ms),
            "gpu_ms": opt_round3(self.gpu_ms),
            "frame_ms": round3(self.frame_ms),
        })
    }
}

pub fn row_to_json(r: &RowResult) -> Value {
    let mut row = json!({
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
    });
    row["lod_pixels"] = json!(r.lod_pixels);
    row["shadow_fill_budget"] = json!(r.shadow_fill_budget);
    row["transient_static_draws"] = json!(r.transient_static_draws);
    row["gpu_ms_p50"] = json!({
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
    });
    if !r.shadow_trace.is_empty() {
        row["shadow_trace"] = Value::Array(r.shadow_trace.iter().map(ShadowFrame::json).collect());
    }
    row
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
    let (resolved, root) = report::resolve_comparison(path, &report::enabled_features())?;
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
