//! Markdown tables of benchmark sections, and the plain one for a section without a table.

use super::{Field, opt_f};
use std::fmt::Write;

/// GPU medians of two ways to draw the same frames, next to what the second one cost to prepare.
pub fn render_pair_md(
    out: &mut String,
    title: &str,
    section: &Field<'_>,
    (width, height): (u64, u64),
    (cost, cost_key): (&str, &str),
    modes: [(&str, &str); 2],
) {
    let _ = writeln!(
        out,
        "\n## {title} ({width}x{height})\n\n{} frames each. {cost}: {} ms.\n\n| GPU median (ms) | Prepass | Lighting | Total |\n| --- | ---: | ---: | ---: |",
        section.count("frames"),
        opt_f(section.get(cost_key), 1)
    );
    let empty = Field::Object(Default::default());
    for (label, key) in modes {
        let r = section.get(key).unwrap_or(&empty);
        let _ = writeln!(
            out,
            "| {label} | {} | {} | {} |",
            opt_f(r.get("prepass_ms"), 3),
            opt_f(r.get("lighting_ms"), 3),
            opt_f(r.get("gpu_ms"), 3)
        );
    }
}

/// Suppress empty placeholder tables when only unfamiliar fields were present.
pub fn render_section(
    out: &mut String,
    root: &Field<'_>,
    key: &str,
    render: impl FnOnce(&mut String, &Field<'_>),
) {
    if let Some(section) = root.get(key) {
        let start = out.len();
        render(out, section);
        if !section.used() {
            out.truncate(start);
        }
    }
}

pub fn render_volumetrics_md(out: &mut String, section: &Field<'_>) {
    let _ = writeln!(out, "\n## Volumetric & Fog Implementations\n");
    if let Some(rows) = section.get("gpu_presets").and_then(Field::as_array) {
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
                r.text("label", ""),
                opt_f(r.get("cpu_ms_p50"), 2),
                opt_f(r.get("frame_ms_p50"), 2),
                opt_f(r.get("wall_fps"), 1),
                opt_f(r.get("god_rays_ms"), 2),
                opt_f(r.get("froxel_fog_ms"), 2),
                opt_f(r.get("lighting_ms"), 2),
                opt_f(r.get("total_ms"), 2),
                r.count("visible_fog_volumes"),
                r.count("active_froxels"),
            );
        }
    }
    if let Some(s) = section.get("simd_micro") {
        let isa = s.text("isa", "SIMD");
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
        if let Some(ms) = s.get("height_tiles_simd_ms") {
            let _ = writeln!(
                out,
                "| Height Fog + Per-Ray Inputs (64 camera tiles, 16x16) | {} | {} | {}x |",
                opt_f(s.get("height_tiles_scalar_ms"), 3),
                opt_f(Some(ms), 3),
                opt_f(s.get("height_tiles_speedup"), 2),
            );
        }
        let _ = writeln!(
            out,
            "| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, {} dedup hits) | {} | {} | {}x |",
            s.count("lfv_dedup_hits"),
            opt_f(s.get("lfv_cull_scalar_ms"), 3),
            opt_f(s.get("lfv_cull_simd_ms"), 3),
            opt_f(s.get("lfv_cull_speedup"), 2),
        );
        if let Some(ms) = s.get("lfv_4k_simd_ms") {
            let _ = writeln!(
                out,
                "| LFV 4K Tile Cull (240x135 tiles, 256 vols) | {} | {} | {}x |",
                opt_f(s.get("lfv_4k_scalar_ms"), 3),
                opt_f(Some(ms), 3),
                opt_f(s.get("lfv_4k_speedup"), 2),
            );
        }
        let _ = writeln!(
            out,
            "| Froxel `phi1(-u)` Integration (80x45x64) | {} | {} | {}x |",
            opt_f(s.get("froxel_integrate_scalar_ms"), 3),
            opt_f(s.get("froxel_integrate_simd_ms"), 3),
            opt_f(s.get("froxel_integrate_speedup"), 2),
        );
    }
}

pub fn render_post_md(out: &mut String, section: &Field<'_>) {
    let _ = writeln!(out, "\n## Post-Processing (Controlled A/B)\n");
    if let Some(c) = section.get("controlled") {
        let _ = writeln!(
            out,
            "Scene: {} | Lighting: {} | Camera: {} | Warmup: {} | Frames: {}\n",
            c.text("scene", "unknown"),
            c.text("lighting_preset", "unknown"),
            c.text("camera_motion", "unknown"),
            c.count("warmup"),
            c.count("frames"),
        );
    }
    if let Some(rows) = section.get("rows").and_then(Field::as_array) {
        let _ = writeln!(
            out,
            "| Post | Submitted CPU p50 (ms) | Frame Wall p50 (ms) | CPU vs Off (ms) | Frame vs Off (ms) |"
        );
        let _ = writeln!(out, "| --- | ---: | ---: | ---: | ---: |");
        for r in rows {
            let _ = writeln!(
                out,
                "| {} | {} | {} | {} | {} |",
                r.text("label", ""),
                opt_f(r.get("submitted_cpu_ms_p50"), 2),
                opt_f(r.get("frame_wall_ms_p50"), 2),
                opt_f(r.get("cpu_delta_ms_p50"), 2),
                opt_f(r.get("frame_delta_ms_p50"), 2),
            );
        }
    }
}
