//! Source revision and hardware metadata for benchmark runs.
use super::{RunMeta, SourceMeta};
use std::{
    fs,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};
use vela::{gpu::wgpu as w, simd};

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
