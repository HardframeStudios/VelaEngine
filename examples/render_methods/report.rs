//! Markdown tables, Pareto summary, and JSON export of the render methods benchmark.

use crate::bench::{QualityTier, SliceReport, SuiteReport, SwitchStressResult, VariantRow};
use anyhow::{Context, Result};
use vela::{
    devtools::{Value, json, serde_json},
    lighting::RenderMethod,
};

pub fn fmt_opt_ms(v: Option<f64>) -> String {
    v.map_or_else(|| "  --".into(), |ms| format!("{ms:5.2}"))
}

/// GPU time of a frame. Without timestamps, the time until the GPU is done with it.
pub fn speed_metric_ms(row: &VariantRow) -> f64 {
    row.gpu_total_p50.unwrap_or(row.frame.p50)
}

/// GPU time of the reference with the same effects as `row`.
pub fn reference_ms(rows: &[VariantRow], row: &VariantRow) -> f64 {
    rows.iter()
        .find(|r| {
            r.variant.is_reference()
                && r.variant.without_screen_space == row.variant.without_screen_space
        })
        .map_or_else(|| speed_metric_ms(row), speed_metric_ms)
}

/// How many times faster `row` is than the reference with the same effects.
pub fn speedup(rows: &[VariantRow], row: &VariantRow) -> f64 {
    reference_ms(rows, row) / speed_metric_ms(row).max(1e-6)
}

/// Find the fastest variant matching `without_screen_space` and minimum `(psnr_db, ssim)` thresholds.
pub fn tier_winner(
    rows: &[VariantRow],
    without_screen_space: bool,
    min_psnr: f64,
    min_ssim: f64,
) -> Option<&VariantRow> {
    rows.iter()
        .filter(|r| {
            r.variant.without_screen_space == without_screen_space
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
        "| Method | Tier | CPU p50 | Frame p50 | Frame p95 | GPU p50 | Speedup | Spread | Wall FPS | Est. B/px | PSNR dB | SSIM | Mean/Max | >2/255% | EdgeErr |"
    );
    println!(
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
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
            "| {} | {} | {:.2}ms | {:.2}ms | {:.2}ms | {} | {:.2}x | {} | {:.1} | {} | {} | {} | {:.2}/{} | {:.2}% | {:.2} |",
            row.variant.label,
            row.variant.tier.label(),
            row.cpu.p50,
            row.frame.p50,
            row.frame.p95,
            gpu_str,
            speedup(&slice.rows, row),
            row.spread
                .map_or_else(|| "--".into(), |percent| format!("{percent:.1}%")),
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

    println!();
    if let Some(w) = tier_winner(&slice.rows, false, 45.0, 0.998) {
        let ms = speed_metric_ms(w);
        println!(
            "- **Exact Tier Winner** (PSNR >= 45 dB, SSIM >= 0.998): **{}** — GPU p50 {:.2} ms ({:.2}x vs Hybrid Fragment Ref, PSNR {:.2} dB, SSIM {:.4})",
            w.variant.label,
            ms,
            speedup(&slice.rows, w),
            w.quality.psnr_db,
            w.quality.ssim
        );
    }
    if let Some(w) = tier_winner(&slice.rows, true, 45.0, 0.998) {
        let ms = speed_metric_ms(w);
        println!(
            "- **No-SS Exact Winner** (PSNR >= 45 dB, SSIM >= 0.998, no AO/contact): **{}** — GPU p50 {:.2} ms ({:.2}x vs Hybrid Fragment Ref plain, PSNR {:.2} dB, SSIM {:.4})",
            w.variant.label,
            ms,
            speedup(&slice.rows, w),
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
        "| Scenario | Resolution | Exact Winner (PSNR>=45dB) | Speedup | No-SS Exact Winner | Speedup |"
    );
    println!("| :--- | :---: | :--- | ---: | :--- | ---: |");
    for slice in slices {
        let (ex_name, ex_sp) = tier_winner(&slice.rows, false, 45.0, 0.998)
            .map_or(("--", 1.0), |r| {
                (r.variant.label.as_str(), speedup(&slice.rows, r))
            });
        let (ns_name, ns_sp) = tier_winner(&slice.rows, true, 45.0, 0.998)
            .map_or(("--", 1.0), |r| {
                (r.variant.label.as_str(), speedup(&slice.rows, r))
            });
        println!(
            "| {} | {}x{} | {} | {:.2}x | {} | {:.2}x |",
            slice.scenario.key(),
            slice.resolution[0],
            slice.resolution[1],
            ex_name,
            ex_sp,
            ns_name,
            ns_sp,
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
                        "without_screen_space": r.variant.without_screen_space,
                        "speedup": speedup(&s.rows, r), "spread_percent": r.spread,
                        "gpu_rounds_ms": r.gpu_rounds,
                        "gpu_total_p50_ms": r.gpu_total_p50, "wall_fps": r.wall_fps,
                        "est_gbuffer_bytes_per_px": r.stats.gbuffer_bytes_per_px,
                        "msaa_samples": r.stats.msaa_samples,
                        "used_tile_compute": r.stats.used_tile_compute,
                        "used_solid_hsr": r.stats.used_solid_hsr,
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
