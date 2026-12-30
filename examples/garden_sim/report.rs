//! Shared benchmark metadata probe (hardware, date, git commit), `benchmarks/`
//! persistence (`benchmarks/<date>_<commit>_<hardware>.{json,md}`), Markdown
//! table rendering, and directory-aware `--compare` path resolution.

use anyhow::{Context, Result};
use std::{
    fmt::Write,
    fs,
    path::Path,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};
use vela::{
    devtools::{Value, json, serde_json},
    gpu::wgpu as w,
    simd,
};

pub mod report_fields;
pub mod report_file;
pub mod report_pair;
pub mod report_sections;
pub use report_fields::*;
pub use report_file::*;
pub use report_sections::*;

#[derive(Clone, Debug, Default)]
pub struct SourceMeta {
    pub date: String,
    pub commit_full: String,
    pub commit_short: String,
    pub commit_tag: String,
    pub dirty: bool,
}

#[derive(Clone, Debug, Default)]
pub struct RunMeta {
    pub date: String,
    pub commit_full: String,
    pub commit_short: String,
    pub commit_tag: String,
    pub dirty: bool,
    pub adapter: String,
    pub backend: String,
    pub device_type: String,
    pub driver: String,
    pub cpu: String,
    pub cores: usize,
    pub arch: String,
    pub os: String,
    pub simd: String,
    pub resolution: [u32; 2],
    pub hardware_slug: String,
}

impl RunMeta {
    pub fn default_stem(&self) -> String {
        format!(
            "benchmarks/{}_{}_{}",
            self.date, self.commit_tag, self.hardware_slug
        )
    }

    pub fn to_json(&self) -> Value {
        json!({
            "date": self.date,
            "commit": self.commit_full,
            "commit_short": self.commit_short,
            "dirty": self.dirty,
            "hardware": {
                "adapter": self.adapter,
                "backend": self.backend,
                "device_type": self.device_type,
                "driver": self.driver,
                "cpu": self.cpu,
                "cores": self.cores,
                "arch": self.arch,
                "os": self.os,
                "simd": self.simd,
                "resolution": self.resolution,
                "slug": self.hardware_slug,
            }
        })
    }
}

pub struct SaveRequest<'a> {
    pub info: &'a w::AdapterInfo,
    pub resolution: [u32; 2],
    pub key: &'a str,
    pub payload: Value,
    pub explicit_path: Option<&'a str>,
    pub save_auto: bool,
}

pub fn cmd_stdout(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8(out.stdout).ok()?;
    let trimmed = text.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

pub fn utc_date_fallback() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs()) as i64;
    let z = secs.div_euclid(86_400) + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    format!("{year:04}-{m:02}-{d:02}")
}

pub fn slugify(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut dash = false;
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            dash = false;
        } else if !dash && !out.is_empty() {
            out.push('-');
            dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    if out.is_empty() {
        "unknown".into()
    } else {
        out
    }
}

pub fn probe_cpu() -> String {
    if cfg!(target_os = "macos")
        && let Some(cpu) = cmd_stdout("sysctl", &["-n", "machdep.cpu.brand_string"])
    {
        return cpu;
    }
    if cfg!(target_os = "linux")
        && let Ok(text) = fs::read_to_string("/proc/cpuinfo")
        && let Some(line) = text.lines().find(|l| l.starts_with("model name"))
        && let Some((_, val)) = line.split_once(':')
    {
        return val.trim().to_string();
    }
    std::env::consts::ARCH.to_string()
}

pub fn probe_source() -> SourceMeta {
    let date = cmd_stdout("date", &["+%Y-%m-%d"]).unwrap_or_else(utc_date_fallback);
    let commit_full = cmd_stdout("git", &["rev-parse", "HEAD"]).unwrap_or_else(|| "unknown".into());
    let commit_short =
        cmd_stdout("git", &["rev-parse", "--short=7", "HEAD"]).unwrap_or_else(|| "unknown".into());
    let dirty = Command::new("git")
        .args([
            "status",
            "--porcelain",
            "--untracked-files=no",
            "--",
            "Cargo.toml",
            "Cargo.lock",
            "build.rs",
            "src",
            "crates",
            "examples",
        ])
        .output()
        .ok()
        .is_some_and(|out| out.status.success() && !out.stdout.is_empty());
    let commit_tag = if dirty {
        format!("{commit_short}-dirty")
    } else {
        commit_short.clone()
    };
    SourceMeta {
        date,
        commit_full,
        commit_short,
        commit_tag,
        dirty,
    }
}

pub fn probe_meta(info: &w::AdapterInfo, resolution: [u32; 2]) -> RunMeta {
    let source = probe_source();
    let backend = format!("{:?}", info.backend);
    let device_type = format!("{:?}", info.device_type);
    let driver = if info.driver_info.is_empty() {
        info.driver.clone()
    } else {
        format!("{} ({})", info.driver, info.driver_info)
    };
    let arch = std::env::consts::ARCH.to_string();
    let hardware_slug = slugify(&format!("{}-{}-{}", info.name, backend, arch));
    RunMeta {
        date: source.date,
        commit_full: source.commit_full,
        commit_short: source.commit_short,
        commit_tag: source.commit_tag,
        dirty: source.dirty,
        adapter: info.name.clone(),
        backend,
        device_type,
        driver,
        cpu: probe_cpu(),
        cores: std::thread::available_parallelism().map_or(1, |n| n.get()),
        arch,
        os: std::env::consts::OS.to_string(),
        simd: simd::level().name().to_string(),
        resolution,
        hardware_slug,
    }
}

pub fn resolve_compare_path(path: &str) -> Result<String> {
    let p = Path::new(path);
    if !p.is_dir() {
        return Ok(path.to_string());
    }
    let mut files = Vec::with_capacity(32);
    for entry in fs::read_dir(p).with_context(|| format!("read directory {path}"))? {
        let entry = entry?;
        let ep = entry.path();
        if ep.extension().and_then(|e| e.to_str()) == Some("json")
            && let Some(s) = ep.to_str()
        {
            files.push(s.to_string());
        }
    }
    files.sort();
    files
        .pop()
        .with_context(|| format!("no .json benchmark files in {path}"))
}

pub fn sum_opt(gpu: &Field<'_>, keys: &[&str]) -> Option<f64> {
    let mut any = false;
    let mut sum = 0.0;
    for &k in keys {
        if let Some(v) = gpu.get(k).and_then(|v| v.read(Value::as_f64)) {
            any = true;
            sum += v;
        }
    }
    any.then_some(sum)
}

pub fn render_garden_md(out: &mut String, garden: &Field<'_>) {
    let empty = Field::Object(Default::default());
    if let Some(stages) = garden.get("stages").and_then(Field::as_array)
        && !stages.is_empty()
    {
        let _ = writeln!(out, "\n## Garden Lighting Stage Sweep\n");
        let _ = writeln!(
            out,
            "| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |"
        );
        let _ = writeln!(
            out,
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        );
        for r in stages {
            let gpu = r.get("gpu_ms_p50").unwrap_or(&empty);
            let _ = writeln!(
                out,
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                r.text("label", "--"),
                opt_f(r.get("cpu_ms_p50"), 3),
                opt_f(r.get("frame_ms_p50"), 3),
                opt_f(r.get("frame_ms_p95"), 3),
                opt_f(gpu.get("shadows"), 2),
                opt_f(gpu.get("prepass"), 2),
                opt_f(gpu.get("light_grid"), 2),
                opt_f(gpu.get("gtao"), 2),
                opt_f(gpu.get("contact"), 2),
                opt_f(gpu.get("god_rays"), 2),
                opt_f(gpu.get("lighting"), 2),
                opt_f(gpu.get("tonemap"), 2),
                opt_f(gpu.get("total"), 2),
                opt_f(r.get("wall_fps"), 1),
            );
        }
    }
    if let Some(ab) = garden.get("ab_features").and_then(Field::as_array)
        && !ab.is_empty()
    {
        let _ = writeln!(out, "\n### Garden A/B Feature Matrix\n");
        let _ = writeln!(
            out,
            "| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |"
        );
        let _ = writeln!(
            out,
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        );
        for r in ab {
            let gpu = r.get("gpu_ms_p50").unwrap_or(&empty);
            let pre = sum_opt(gpu, &["prepass", "prepass_late"]);
            let oc = sum_opt(gpu, &["occlusion_early", "pyramid", "occlusion_late"]);
            let occ = r.get("occlusion_stats").unwrap_or(&empty);
            let skipped = if let Some(cand) = occ
                .get("candidates")
                .and_then(|v| v.read(|n| n.as_u64().filter(|&n| n > 0)))
            {
                let skip = occ.count("skipped");

                format!("{skip}/{cand}")
            } else {
                "--".into()
            };
            let _ = writeln!(
                out,
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                r.text("label", "--"),
                r.count("uploaded_bytes"),
                opt_f(r.get("cpu_ms_p50"), 3),
                opt_f(r.get("frame_ms_p50"), 3),
                opt_f(r.get("frame_ms_p95"), 3),
                opt_f(gpu.get("shadows"), 2),
                pre.map_or_else(|| "--".into(), |v| format!("{v:.2}")),
                oc.map_or_else(|| "--".into(), |v| format!("{v:.2}")),
                opt_f(gpu.get("god_rays"), 2),
                opt_f(gpu.get("lighting"), 2),
                opt_f(gpu.get("total"), 2),
                opt_f(r.get("wall_fps"), 1),
                skipped,
            );
        }
    }
    if let Some(m) = garden
        .get("micro")
        .filter(|v| matches!(v, Field::Object(_)))
    {
        let lvl = m.text("simd_level", "SIMD");
        let _ = writeln!(
            out,
            "\n### Garden CPU & SIMD Micro-benchmarks ({} meshes, {lvl})\n",
            m.count("mesh_count")
        );
        let _ = writeln!(out, "| Operation | Scalar | Active ({lvl}) | Speedup |");
        let _ = writeln!(out, "| --- | ---: | ---: | ---: |");
        let _ = writeln!(
            out,
            "| `simd::cull_boxes` | {} ms | {} ms | {}x |",
            opt_f(m.get("simd_cull_boxes_scalar_ms"), 3),
            opt_f(m.get("simd_cull_boxes_active_ms"), 3),
            opt_f(m.get("simd_cull_boxes_speedup"), 2),
        );
        let _ = writeln!(
            out,
            "| `simd::cull_boxes_slabs` (4x) | {} ms | {} ms | {}x |",
            opt_f(m.get("simd_cull_slabs_scalar_ms"), 3),
            opt_f(m.get("simd_cull_slabs_active_ms"), 3),
            opt_f(m.get("simd_cull_slabs_speedup"), 2),
        );
        let _ = writeln!(
            out,
            "| `InstanceTable::rebuild` vs `sync` (kinetic) | {} ms | {} ms | -- |",
            opt_f(m.get("table_rebuild_ms"), 3),
            opt_f(m.get("table_sync_kinetic_ms"), 3),
        );
        if let Some(ms) = m.get("uv_pack_active_ms") {
            let _ = writeln!(
                out,
                "| `pack_uv_phases_unorm16x2` (65,537 pairs) | {} ms | {} ms | {}x |",
                opt_f(m.get("uv_pack_scalar_ms"), 3),
                opt_f(Some(ms), 3),
                opt_f(m.get("uv_pack_speedup"), 2),
            );
        }
        if let Some(ms) = m.get("instanced_rebuild_ms") {
            let _ = writeln!(
                out,
                "| `InstancedMesh` rebuild (65,537 colored) | -- | {} ms | -- |",
                opt_f(Some(ms), 3),
            );
        }
        let _ = writeln!(
            out,
            "| `RenderList::extract` (kinetic vs +512 edits) | {} ms | {} ms | -- |",
            opt_f(m.get("extract_kinetic_ms"), 3),
            opt_f(m.get("extract_edited_512_ms"), 3),
        );
        let _ = writeln!(
            out,
            "| `Scene::get_mut::<Mesh>` | -- | {} ns/op | -- |",
            opt_f(m.get("scene_get_mut_ns"), 2),
        );
        if let Some(rows) = m.get("local_light_extraction").and_then(Field::as_array) {
            let _ = writeln!(out, "\n### Local light extraction\n");
            let _ = writeln!(out, "| Fixture | Lights | Visible | CPU p50 (µs) |");
            let _ = writeln!(out, "| --- | ---: | ---: | ---: |");
            for row in rows {
                let _ = writeln!(
                    out,
                    "| {} | {} | {} | {} |",
                    row.text("fixture", "--"),
                    row.count("count"),
                    row.count("visible"),
                    opt_f(row.get("p50_us"), 3),
                );
            }
        }
    }
    if let Some(sh) = garden
        .get("shaders")
        .filter(|v| matches!(v, Field::Object(_)))
    {
        let _ = writeln!(
            out,
            "\n### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)\n"
        );
        if let Some(c) = sh.get("compiler").filter(|v| matches!(v, Field::Object(_))) {
            let _ = write!(
                out,
                "| Compiler Stage | Median (us) | Notes |\n| --- | ---: | --- |\n\
                 | TSL `NodeMaterial::compile` (Woodland) | {} | {}x vs GLSL #450 |\n\
                 | GLSL #450 `compile_glsl_str` (Woodland) | {} | includes `lighting.glsl` |\n\
                 | GLSL #450 `compile_glsl_str` (`scene.glsl`) | {} | built-in forward+shadow |\n\
                 | Validate all 18 contracts (5 root + 13 lighting) | {} | Naga IR + binding/layout check |\n",
                opt_f(c.get("tsl_compile_us"), 1),
                opt_f(c.get("tsl_vs_glsl_speedup"), 2),
                opt_f(c.get("glsl_woodland_compile_us"), 1),
                opt_f(c.get("glsl_scene_compile_us"), 1),
                opt_f(c.get("all_contracts_validate_us"), 1),
            );
        }
        if let Some(rows) = sh.get("gpu_ab").and_then(Field::as_array)
            && !rows.is_empty()
        {
            let meshes = sh.count("mesh_count");
            let vis = sh.count("visible_meshes");
            let _ = writeln!(
                out,
                "\n| Pipeline ({meshes} meshes, {vis} visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |\n\
                 | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
            );
            for r in rows {
                let _ = writeln!(
                    out,
                    "| {} | {} | {} | {} | {} | {} | {} | {} |",
                    r.text("label", "--"),
                    opt_f(r.get("compile_us"), 1),
                    r.count("wgsl_bytes"),
                    opt_f(r.get("cpu_ms_p50"), 3),
                    opt_f(r.get("frame_ms_p50"), 3),
                    opt_f(r.get("frame_ms_p95"), 3),
                    opt_f(r.get("gpu_ms_p50"), 2),
                    opt_f(r.get("wall_fps"), 1),
                );
            }
        }
        if let Some(p) = sh.get("parity").filter(|v| matches!(v, Field::Object(_))) {
            let _ = writeln!(
                out,
                "\nVisual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR {} dB**, mean channel diff **{} / 255**.",
                opt_f(p.get("glsl_tsl_psnr_db"), 2),
                opt_f(p.get("glsl_tsl_mean_diff"), 4),
            );
        }
    }
}

pub fn render_terrain_md(out: &mut String, title: &str, section: &Field<'_>) {
    let empty = Field::Object(Default::default());
    let Some(modes) = section.get("modes").and_then(Field::as_array) else {
        return;
    };
    if modes.is_empty() {
        return;
    }
    let tris = section.count("triangles");
    let clusters = section.count("clusters");
    let _ = writeln!(out, "\n## {title} ({tris} tris, {clusters} clusters)\n");
    if let Some(build_ms) = section.get("build_ms").and_then(|v| v.read(Value::as_f64)) {
        let groups = section.count("dag_groups");
        let _ = writeln!(
            out,
            "Cluster build, DAG included: **{build_ms:.0} ms** ({groups} groups).\n"
        );
    }
    let _ = writeln!(
        out,
        "| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |"
    );
    let _ = writeln!(
        out,
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    );
    for r in modes {
        let gpu = r.get("gpu_ms_p50").unwrap_or(&empty);
        let pre = sum_opt(gpu, &["prepass", "prepass_late"]);
        let oc = sum_opt(gpu, &["occlusion_early", "pyramid", "occlusion_late"]);
        let occ = r.get("occlusion_stats").unwrap_or(&empty);
        let skipped = if let Some(cand) = occ
            .get("candidates")
            .and_then(|v| v.read(|n| n.as_u64().filter(|&n| n > 0)))
        {
            let skip = occ.count("skipped");
            let early = occ.count("early_drawn");
            let late = occ.count("late_drawn");

            format!("{skip}/{cand} (e{early} l{late})")
        } else {
            "--".into()
        };
        let _ = writeln!(
            out,
            "| {} | {} | {}/{} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
            r.text("label", "--"),
            r.count("in_frustum_tris"),
            r.count("clusters_visible"),
            r.count("clusters_total"),
            r.count("ranges"),
            skipped,
            opt_f(r.get("cpu_ms_p50"), 3),
            opt_f(r.get("frame_ms_p50"), 3),
            opt_f(r.get("frame_ms_p95"), 3),
            opt_f(gpu.get("shadows"), 2),
            pre.map_or_else(|| "--".into(), |v| format!("{v:.2}")),
            oc.map_or_else(|| "--".into(), |v| format!("{v:.2}")),
            opt_f(gpu.get("lighting"), 2),
            opt_f(gpu.get("total"), 2),
        );
    }
    if let Some(b) = section
        .get("bounds_micro")
        .filter(|v| matches!(v, Field::Object(_)))
    {
        let _ = writeln!(
            out,
            "\n### Terrain bounds per {} triangles (CPU p50)\n",
            b.count("triangles")
        );
        let _ = writeln!(
            out,
            "| EPOS-14 scan (ns) | Bounding sphere (ns) | Normal cone (ns) | Packed cone (ns) |"
        );
        let _ = writeln!(out, "| ---: | ---: | ---: | ---: |");
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} |",
            opt_f(b.get("extremals_ns"), 1),
            opt_f(b.get("sphere_ns"), 1),
            opt_f(b.get("cone_ns"), 1),
            opt_f(b.get("packed_cone_ns"), 1),
        );
        if let Some(us) = b.get("partition_us").and_then(|v| v.read(Value::as_f64)) {
            let _ = writeln!(
                out,
                "\nSpatial partition ({} triangles, {} per leaf): {us:.1} µs CPU p50.",
                b.count("partition_triangles"),
                b.count("triangles")
            );
        }
    }
    if let Some(micro) = section.get("cluster_micro").and_then(Field::as_array)
        && !micro.is_empty()
    {
        let _ = writeln!(out, "\n### Cluster CPU & SIMD Micro-benchmarks\n");
        let _ = writeln!(
            out,
            "| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |"
        );
        let _ = writeln!(out, "| ---: | ---: | ---: | ---: | ---: |");
        for m in micro {
            let _ = writeln!(
                out,
                "| {} | {} | {} | {}x | {} |",
                m.count("clusters"),
                opt_f(m.get("transform_scalar_ms"), 3),
                opt_f(m.get("transform_active_ms"), 3),
                opt_f(m.get("transform_speedup"), 2),
                opt_f(m.get("cull_run_ms"), 3),
            );
        }
    }
}

pub fn render_markdown(root: &Value) -> String {
    let mut out = String::with_capacity(4096);
    let fields = Field::new(root);
    let empty = Field::Object(Default::default());
    let meta = fields.get("metadata").unwrap_or(&empty);
    let hw = meta.get("hardware").unwrap_or(&empty);
    let date = meta.text("date", "unknown");
    let commit = meta.text("commit_short", "unknown");
    let commit_full = meta.text("commit", "unknown");
    let dirty = meta
        .get("dirty")
        .and_then(|v| v.read(Value::as_bool))
        .unwrap_or(false);
    let adapter = hw.text("adapter", "unknown");
    let backend = hw.text("backend", "unknown");
    let cpu = hw.text("cpu", "unknown");
    let cores = hw.count("cores");
    let arch = hw.text("arch", "unknown");
    let os = hw.text("os", "unknown");
    let simd = hw.text("simd", "unknown");
    // Inspecting sizes to choose a heading does not render any workload's resolution.
    let size = |section: &Value| {
        let a = section.get("resolution")?.as_array()?;
        Some((a.first()?.as_u64()?, a.get(1)?.as_u64()?))
    };
    let res = size(&root["metadata"]["hardware"]).unwrap_or((1280, 720));
    let resolution = |section: &Field<'_>| section.resolution().unwrap_or(res);
    let _ = writeln!(out, "# Vela Benchmark Results ({date} · `{commit}`)\n");
    let _ = writeln!(out, "| Field | Value |");
    let _ = writeln!(out, "| --- | --- |");
    let _ = writeln!(out, "| Date | `{date}` |");
    let _ = writeln!(
        out,
        "| Commit | `{commit}` (`{commit_full}`{}) |",
        if dirty { ", dirty" } else { "" }
    );
    let _ = writeln!(out, "| GPU / Backend | {adapter} ({backend}) |");
    let _ = writeln!(out, "| CPU / OS | {cpu} ({cores} cores, `{arch}-{os}`) |");
    let _ = writeln!(out, "| SIMD Kernel | `{simd}` |");
    if root
        .as_object()
        .is_some_and(|sections| sections.values().any(|v| size(v).is_some_and(|s| s != res)))
    {
        let _ = writeln!(out, "| Resolution | Per workload (headless offscreen) |");
    } else {
        hw.resolution();
        let _ = writeln!(
            out,
            "| Resolution | `{}x{}` headless offscreen |",
            res.0, res.1
        );
    }

    render_section(&mut out, &fields, "shaders", |out, section| {
        let Some(rows) = section.get("rows").and_then(Field::as_array) else {
            return;
        };
        let _ = writeln!(
            out,
            "\n## Shader gallery ({} frames, {})\n",
            section.count("frames"),
            section.text("timing", "unknown")
        );
        let _ = writeln!(out, "| Pipeline | p50 ms | p95 ms |\n| --- | ---: | ---: |");
        for row in rows {
            let _ = writeln!(
                out,
                "| {} | {} | {} |",
                row.text("pipeline", "unknown"),
                opt_f(row.get("p50_ms"), 4),
                opt_f(row.get("p95_ms"), 4)
            );
        }
        if let Some(packing) = section.get("packing") {
            let _ = writeln!(
                out,
                "\nCPU packing ({} vertices, p50): scalar interleaved {} ms, packed streams {} ms.",
                packing.count("count"),
                opt_f(packing.get("scalar_interleaved_ms"), 4),
                opt_f(packing.get("packed_streams_ms"), 4)
            );
        }
        if let Some(orm) = section.get("orm_512_p50_us") {
            let _ = writeln!(
                out,
                "\nORM packing (512x512, p50): iterator {} us, `pack_orm` {} us.",
                opt_f(orm.get("iterator"), 2),
                opt_f(orm.get("pack_orm"), 2)
            );
        }
        if let Some(ms) = section.get("ibl_64_128_p50_ms") {
            let _ = writeln!(
                out,
                "\nIBL bake (64 px, 128 samples, p50): {} ms.",
                opt_f(Some(ms), 3)
            );
        }
    });
    for (key, label) in [
        ("animation", "Animation"),
        ("animation_taa", "Animation + lit TAA"),
    ] {
        render_section(&mut out, &fields, key, |out, animation| {
            let (width, height) = resolution(animation);
            let _ = writeln!(
                out,
                "\n## {label} ({} joints, {} vertices, {width}x{height})\n",
                animation.count("joints"),
                animation.count("vertices")
            );
            let _ = writeln!(out, "| CPU workload | ns / update |\n| --- | ---: |");
            for (label, key) in [
                ("Full pose + palette", "full_ns"),
                ("Quarter rate + palette", "lod_ns"),
                ("Culled clock", "hidden_ns"),
            ] {
                let _ = writeln!(out, "| {label} | {} |", opt_f(animation.get(key), 2));
            }
            let _ = writeln!(
                out,
                "\nGPU skinning + render (wall, {} frames): {} ms/frame",
                animation.count("frames"),
                opt_f(animation.get("wall_ms"), 3)
            );
        });
    }
    render_section(&mut out, &fields, "pelagia", |out, r| {
        let (width, height) = resolution(r);
        let mode = r.text("mode", "basin");
        let _ = writeln!(
            out,
            "\n## Pelagia — {} ({width}x{height})\n\n{} frames, {} live particles at end. One fixed tick per frame, including GPU completion for full frames.\n\n| Workload | Mean (ms) | p95 (ms) |\n| --- | ---: | ---: |",
            mode,
            r.count("frames"),
            r.count("particles")
        );
        let drift = mode == "DRIFT";
        let waves = if drift {
            "Radial free surface"
        } else {
            "Wave stencil"
        };
        for (label, key) in [
            (waves, "waves_ms"),
            ("Coupled simulation", "simulation_ms"),
            ("Full frame", "frame_ms"),
        ] {
            let _ = writeln!(
                out,
                "| {label} | {} | {} |",
                opt_f(r.get(key).unwrap_or(&empty).get("mean"), 4),
                opt_f(r.get(key).unwrap_or(&empty).get("p95"), 4)
            );
        }
        if drift {
            if let Some(b) = r.get("barrage") {
                let _ = writeln!(
                    out,
                    "\n{} detonations, {} missile misses, {} ejected parcels, {} peak liquid parcels.",
                    b.count("impacts"),
                    b.count("misses"),
                    b.count("ejected"),
                    b.count("peak_parcels")
                );
            }
            if let Some(d) = r.get("dispersal") {
                let _ = writeln!(
                    out,
                    "\n{} core hits, {} bulk water parcels, {} J/kg primary expansion.",
                    d.count("core_hits"),
                    d.count("bulk_parcels"),
                    opt_f(d.get("primary_j_kg"), 3)
                );
            }
            if let Some(f) = r.get("fracture") {
                let _ = writeln!(
                    out,
                    "\n{} core hits, {} pieces, {} J/kg coupled energy.",
                    f.count("core_hits"),
                    f.count("pieces"),
                    opt_f(f.get("energy_j_kg"), 3)
                );
            }
            let body = r.get("asteroid").unwrap_or(&empty);
            let _ = writeln!(
                out,
                "\n{} surface nodes, {} hits, {} misses, {} liquid parcels merged. Full frame includes surface reconstruction.",
                body.count("nodes"),
                body.count("hits"),
                body.count("misses"),
                body.count("merged")
            );
        }
    });
    render_section(&mut out, &fields, "worms", |out, r| {
        let (width, height) = resolution(r);
        let _ = writeln!(
            out,
            "\n## Worms — containment ({width}x{height})\n\n{} worms, {} beads, {} frames. One fixed tick per frame; full frame waits for GPU completion. {} candidate pairs/tick (mean).\n\n| Workload | Mean | p95 |\n| --- | ---: | ---: |\n| Simulation | {} ms | {} ms |\n| Full frame | {} ms | {} ms |",
            r.count("worms"),
            r.count("beads"),
            r.count("frames"),
            opt_f(r.get("pairs"), 0),
            opt_f(r.get("simulation_ms"), 3),
            opt_f(r.get("simulation_p95_ms"), 3),
            opt_f(r.get("wall_ms"), 3),
            opt_f(r.get("wall_p95_ms"), 3)
        );
    });
    render_section(&mut out, &fields, "swarm", |out, r| {
        let (width, height) = resolution(r);
        let _ = writeln!(
            out,
            "\n## Elytra — planetary swarm ({width}x{height})\n\n{} beetles, {} navigation cells, {} frames, up to {} CPU workers. One fixed tick per frame. Wall samples include GPU completion.\n\n| Workload | Mean | p95 |\n| --- | ---: | ---: |\n| Simulation | {} ms | {} ms |\n| Full frame | {} ms | {} ms |\n\n{} million agent updates/s (simulation only). {} pickups, {} deliveries, {} pursuit decisions and {} route-field rebuilds.",
            r.count("agents"),
            r.count("cells"),
            r.count("frames"),
            r.count("workers"),
            opt_f(r.get("ai_ms"), 3),
            opt_f(r.get("ai_p95_ms"), 3),
            opt_f(r.get("wall_ms"), 3),
            opt_f(r.get("wall_p95_ms"), 3),
            opt_f(r.get("million_updates_s"), 2),
            r.count("pickups"),
            r.count("deliveries"),
            r.count("pursuits"),
            r.count("rebuilds")
        );
    });
    render_section(&mut out, &fields, "studio", |out, r| {
        let (width, height) = resolution(r);
        let _ = writeln!(
            out,
            "\n## UI studio ({width}x{height})\n\n{} nodes, {} controls, {} quads in the final draw. Build, input and HUD encoding including landscape (last {} frames): {} us mean, {} us p95. End to end: {} ms/frame over {} frames.",
            r.count("nodes"),
            r.count("controls"),
            r.count("quads"),
            r.count("samples"),
            opt_f(r.get("mean_us"), 2),
            opt_f(r.get("p95_us"), 2),
            opt_f(r.get("wall_ms"), 3),
            r.count("frames")
        );
    });
    render_section(&mut out, &fields, "gameplay", |out, r| {
        let (width, height) = resolution(r);
        let _ = writeln!(
            out,
            "\n## Gameplay ({width}x{height})\n\nA* route ({} expanded): {} ns. Nearest of {} targets: {} ns SIMD, {} ns scalar.",
            r.count("expanded"),
            opt_f(r.get("route_ns"), 2),
            r.count("targets"),
            opt_f(r.get("nearest_ns"), 2),
            opt_f(r.get("scalar_ns"), 2)
        );
        if r.get("steer_ns").is_some() {
            let _ = writeln!(
                out,
                "\nMedian ns/tick (7 × 200,000 ticks): steering {} from rest, {} moving. UI tap including input and layout: {} for 2 buttons / 1 action, {} for 16 buttons / 16 actions.",
                opt_f(r.get("steer_ns"), 2),
                opt_f(r.get("moving_ns"), 2),
                opt_f(r.get("tap_ns_small"), 2),
                opt_f(r.get("tap_ns_large"), 2)
            );
        }
        if let Some(r) = r.get("spawn") {
            let _ = writeln!(
                out,
                "\nExtraction of {} objects (median): {} us turning the camera, {} us when one also dies and one is born.",
                r.count("objects"),
                opt_f(r.get("camera_us"), 1),
                opt_f(r.get("pair_us"), 1)
            );
        }
        if let Some(ns) = r.get("label_ns").and_then(Field::as_array) {
            let _ = writeln!(
                out,
                "\nUI label measurement (median ns): {} short, {} 256-byte, {} multiline.",
                opt_f(ns.first(), 2),
                opt_f(ns.get(1), 2),
                opt_f(ns.get(2), 2)
            );
        }
        if r.get("sensor_ns").is_some() {
            let _ = writeln!(
                out,
                "\nMedian ns: cell of a point in an offset grid {} SIMD, {} scalar. Motion input to direction {}. Trigger sensor update {}.",
                opt_f(r.get("offset_cell_ns"), 2),
                opt_f(r.get("offset_scalar_ns"), 2),
                opt_f(r.get("direction_ns"), 2),
                opt_f(r.get("sensor_ns"), 2)
            );
        }
    });
    render_section(&mut out, &fields, "luna", |out, r| {
        let (width, height) = resolution(r);
        let _ = writeln!(
            out,
            "\n## Luna — Soviet lunar EVA ({width}x{height})\n\n{} frames, {} GPU particles: {} ms/frame. Spatial queries against {} boxes.\n",
            r.count("frames"),
            r.count("particles"),
            opt_f(r.get("wall_ms"), 3),
            r.count("colliders")
        );
        let _ = writeln!(out, "| Workload | ns / query |\n| --- | ---: |");
        for (label, key) in [
            ("Scalar box packet", "scalar_ns"),
            ("SIMD box packet", "simd_ns"),
            ("Linear overlap", "linear_ns"),
            ("BVH overlap", "bvh_ns"),
            ("Nearest ray", "ray_ns"),
            ("Capsule sweep", "sweep_ns"),
            ("Grounded character tick", "character_ns"),
            ("Box slide, linear", "box_slide_ns"),
        ] {
            let _ = writeln!(out, "| {label} | {} |", opt_f(r.get(key), 2));
        }
    });
    render_section(&mut out, &fields, "optics", |out, o| {
        let _ = writeln!(
            out,
            "## Optics — spectral orrery\n\n{} lenses, {} photons. Mean frame time (ms): {} without optics, {} with optics. Photon generation (µs): {} scalar, {} four lanes, {} widest lanes.\n",
            o.count("lenses"),
            o.count("photons"),
            opt_f(o.get("baseline_ms"), 3),
            opt_f(o.get("optics_ms"), 3),
            opt_f(o.get("scalar_us"), 2),
            opt_f(o.get("simd_us"), 2),
            opt_f(o.get("wide_us"), 2)
        );
    });
    render_section(&mut out, &fields, "garden", render_garden_md);
    for (key, title) in [
        ("terrain_shadows", "Terrain Clusters (With Shadows)"),
        (
            "terrain_no_shadows",
            "Terrain Clusters (No Shadows / Main View)",
        ),
    ] {
        render_section(&mut out, &fields, key, |out, section| {
            render_terrain_md(out, title, section)
        });
    }
    render_section(&mut out, &fields, "volumetrics", render_volumetrics_md);
    render_section(&mut out, &fields, "post", render_post_md);
    render_section(&mut out, &fields, "baked_light", |out, r| {
        render_pair_md(
            out,
            "Baked light",
            r,
            resolution(r),
            ("Bake", "bake_ms"),
            [("Live", "live"), ("Baked", "baked")],
        );
    });
    render_section(&mut out, &fields, "surface_shader", |out, r| {
        render_pair_md(
            out,
            "Surface shader",
            r,
            resolution(r),
            ("Shader compilation", "compile_ms"),
            [
                ("Plain material", "plain"),
                ("Surface function", "function"),
            ],
        );
    });
    if let Field::Object(sections) = &fields {
        for (key, section) in sections {
            let path = field_path("", key);
            let mut rows = String::with_capacity(256);
            section.render_remaining(&mut rows, &path);
            if !rows.is_empty() {
                let _ = writeln!(
                    out,
                    "\n## {}\n\n| Field | Value |\n| --- | ---: |",
                    code(&path)
                );
                out.push_str(&rows);
            }
        }
    }
    out
}

/// Puts one section into the record at `path`, and the page next to it when `page` is named.
pub fn save_merged(
    path: &str,
    page: Option<&str>,
    meta: &RunMeta,
    key: &str,
    payload: &Value,
) -> Result<()> {
    publish(path, page, |record| {
        let mut root = read_record(record)?;
        root["metadata"] = meta.to_json();
        root[key] = payload.clone();
        let text = serde_json::to_string_pretty(&root)? + "\n";
        Ok((text, page.map(|_| render_markdown(&root))))
    })
}

pub fn save_section(req: SaveRequest<'_>) -> Result<()> {
    let meta = probe_meta(req.info, req.resolution);
    if req.save_auto {
        let stem = meta.default_stem();
        let (json_path, md_path) = (format!("{stem}.json"), format!("{stem}.md"));
        save_merged(&json_path, Some(&md_path), &meta, req.key, &req.payload)?;
        println!("\nSaved {} results to {json_path} and {md_path}", req.key);
    }
    match req.explicit_path {
        Some("-") => {
            let root = json!({"metadata": meta.to_json(), req.key: req.payload});
            println!("{}", serde_json::to_string_pretty(&root)?);
        }
        Some(path) => {
            let page = path
                .strip_suffix(".json")
                .filter(|_| Path::new(path).starts_with("benchmarks"))
                .map(|stem| format!("{stem}.md"));
            save_merged(path, page.as_deref(), &meta, req.key, &req.payload)?;
            println!("\nSaved {} JSON to {path}", req.key);
        }
        None => {}
    }
    Ok(())
}
