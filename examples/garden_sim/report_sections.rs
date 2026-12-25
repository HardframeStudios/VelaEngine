//! Markdown tables of benchmark sections, and the plain one for a section without a table.

use super::opt_f;
use std::{collections::BTreeMap, fmt::Write};
use vela::devtools::Value;

/// GPU medians of two ways to draw the same frames, next to what the second one cost to prepare.
pub fn render_pair_md(
    out: &mut String,
    title: &str,
    section: &Value,
    (width, height): (u64, u64),
    (cost, cost_key): (&str, &str),
    modes: [(&str, &str); 2],
) {
    let _ = writeln!(
        out,
        "\n## {title} ({width}x{height})\n\n{} frames each. {cost}: {} ms.\n\n| GPU median (ms) | Prepass | Lighting | Total |\n| --- | ---: | ---: | ---: |",
        section["frames"],
        opt_f(section.get(cost_key), 1)
    );
    for (label, key) in modes {
        let r = &section[key];
        let _ = writeln!(
            out,
            "| {label} | {} | {} | {} |",
            opt_f(r.get("prepass_ms"), 3),
            opt_f(r.get("lighting_ms"), 3),
            opt_f(r.get("gpu_ms"), 3)
        );
    }
}

/// A section nobody wrote a table for: every value under its JSON path, whose suffix names the unit.
pub fn render_any_md(out: &mut String, key: &str, section: &Value) {
    let _ = writeln!(out, "\n## `{key}`\n\n| Field | Value |\n| --- | ---: |");
    render_fields_md(out, key, section);
}

pub fn render_fields_md(out: &mut String, path: &str, value: &Value) {
    match value {
        Value::Object(fields) if !fields.is_empty() => {
            for (key, value) in fields {
                render_fields_md(out, &format!("{path}.{key}"), value);
            }
        }
        Value::Array(items) if items.iter().any(|v| v.is_object() || v.is_array()) => {
            for (i, value) in items.iter().enumerate() {
                render_fields_md(out, &format!("{path}[{i}]"), value);
            }
        }
        _ => {
            let text = value.to_string().replace('|', "\\|");
            let _ = writeln!(out, "| `{path}` | {text} |");
        }
    }
}

/// Draws section `key` and takes it off the list, unless its renderer had nothing to say.
pub fn render_section(
    out: &mut String,
    rest: &mut BTreeMap<&str, &Value>,
    key: &str,
    render: impl FnOnce(&mut String, &Value),
) {
    if let Some(section) = rest.get(key) {
        let start = out.len();
        render(out, section);
        if out.len() > start {
            rest.remove(key);
        }
    }
}

pub fn render_volumetrics_md(out: &mut String, section: &Value) {
    let _ = writeln!(out, "\n## Volumetric & Fog Implementations\n");
    if let Some(rows) = section.get("gpu_presets").and_then(Value::as_array) {
        let _ = writeln!(
            out,
            "| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |"
        );
        let _ = writeln!(
            out,
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        );
        for r in rows {
            let _ = writeln!(
                out,
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                r.get("label").and_then(Value::as_str).unwrap_or(""),
                opt_f(r.get("cpu_ms_p50"), 2),
                opt_f(r.get("frame_ms_p50"), 2),
                opt_f(r.get("wall_fps"), 1),
                opt_f(r.get("god_rays_ms"), 2),
                opt_f(r.get("froxel_fog_ms"), 2),
                opt_f(r.get("lighting_ms"), 2),
                opt_f(r.get("total_ms"), 2),
                r.get("visible_fog_volumes")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
                r.get("active_froxels").and_then(Value::as_u64).unwrap_or(0),
            );
        }
    }
    if let Some(s) = section.get("simd_micro") {
        let isa = s.get("isa").and_then(Value::as_str).unwrap_or("SIMD");
        let _ = writeln!(
            out,
            "\n### Volumetric CPU & SIMD Micro-benchmarks (`{isa}`)\n"
        );
        let _ = writeln!(out, "| Kernel | Scalar (ms) | SIMD (ms) | Speedup |");
        let _ = writeln!(out, "| --- | ---: | ---: | ---: |");
        let _ = writeln!(
            out,
            "| `fast_exp2` + `fast_erf` (1M floats) | {} | {} | {}x |",
            opt_f(s.get("transcendentals_scalar_ms"), 3),
            opt_f(s.get("transcendentals_simd_ms"), 3),
            opt_f(s.get("transcendentals_speedup"), 2),
        );
        let _ = writeln!(
            out,
            "| Dual-Layer Height + Mie23 (1280x720 rays) | {} | {} | {}x |",
            opt_f(s.get("height_fog_scalar_ms"), 3),
            opt_f(s.get("height_fog_simd_ms"), 3),
            opt_f(s.get("height_fog_speedup"), 2),
        );
        let _ = writeln!(
            out,
            "| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, {} dedup hits) | {} | {} | {}x |",
            s.get("lfv_dedup_hits").and_then(Value::as_u64).unwrap_or(0),
            opt_f(s.get("lfv_cull_scalar_ms"), 3),
            opt_f(s.get("lfv_cull_simd_ms"), 3),
            opt_f(s.get("lfv_cull_speedup"), 2),
        );
        let _ = writeln!(
            out,
            "| Froxel `phi1(-u)` Integration (80x45x64) | {} | {} | {}x |",
            opt_f(s.get("froxel_integrate_scalar_ms"), 3),
            opt_f(s.get("froxel_integrate_simd_ms"), 3),
            opt_f(s.get("froxel_integrate_speedup"), 2),
        );
    }
}

pub fn render_post_md(out: &mut String, section: &Value) {
    let _ = writeln!(out, "\n## Post-Processing (Controlled A/B)\n");
    if let Some(c) = section.get("controlled") {
        let _ = writeln!(
            out,
            "Scene: {} | Lighting: {} | Camera: {} | Warmup: {} | Frames: {}\n",
            c.get("scene").and_then(Value::as_str).unwrap_or("unknown"),
            c.get("lighting_preset")
                .and_then(Value::as_str)
                .unwrap_or("unknown"),
            c.get("camera_motion")
                .and_then(Value::as_str)
                .unwrap_or("unknown"),
            c.get("warmup").and_then(Value::as_u64).unwrap_or(0),
            c.get("frames").and_then(Value::as_u64).unwrap_or(0),
        );
    }
    if let Some(rows) = section.get("rows").and_then(Value::as_array) {
        let _ = writeln!(
            out,
            "| Post | Submitted CPU p50 (ms) | Frame Wall p50 (ms) | CPU vs Off (ms) | Frame vs Off (ms) |"
        );
        let _ = writeln!(out, "| --- | ---: | ---: | ---: | ---: |");
        for r in rows {
            let _ = writeln!(
                out,
                "| {} | {} | {} | {} | {} |",
                r.get("label").and_then(Value::as_str).unwrap_or(""),
                opt_f(r.get("submitted_cpu_ms_p50"), 2),
                opt_f(r.get("frame_wall_ms_p50"), 2),
                opt_f(r.get("cpu_delta_ms_p50"), 2),
                opt_f(r.get("frame_delta_ms_p50"), 2),
            );
        }
    }
}
