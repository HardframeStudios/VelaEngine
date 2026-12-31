//! `cargo run -p vela-benchmark [-- --save]`. Build once, measure serially.
//! Only the examples without a native report are timed from process launch to exit.
use serde_json::{Value, json};
use std::{
    env,
    error::Error,
    fmt::Write,
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::Instant,
};

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
const NATIVE: &[(&str, &[&str])] = &[
    ("audio", &[]),
    ("studio", &[]),
    ("gameplay", &[]),
    ("pelagia", &[]),
    ("arakis", &[]),
    ("arakis", &["--static"]),
    ("arakis", &["--dunes", "--stress"]),
    ("swarm", &[]),
    ("worms", &[]),
    ("optics", &[]),
    ("animation", &[]),
    ("animation", &["--reef"]),
    ("animation", &["--reef", "--taa"]),
    ("baked_light", &[]),
    ("surface_shader", &[]),
    ("garden", &[]),
    ("terrain", &[]),
    ("terrain", &["--no-shadows"]),
    ("shaders", &[]),
    ("volumetrics", &[]),
    ("volumetrics", &["--post", "bodycam"]),
];
const HEADLESS: &[&str] = &[
    "large_world",
    "atom",
    "afterlight",
    "embedded",
    "render_methods",
];
const FRAMES: u32 = 60;
const INPUT: &str = "crates/vela-bake/tests/fixtures/plain.glb";

type Outcome<T = ()> = Result<T, Box<dyn Error>>;

fn main() -> Outcome {
    let mut save = false;
    for arg in env::args().skip(1) {
        if arg != "--save" {
            return Err(format!("unknown option {arg}; usage: vela-benchmark [--save]").into());
        }
        save = true;
    }
    env::set_current_dir(ROOT)?;
    let target = build()?;
    let release = match env::var_os("CARGO_BUILD_TARGET") {
        Some(triple) if !triple.is_empty() => target.join(triple).join("release"),
        _ => target.join("release"),
    };
    let scratch = target.join("benchmark");
    fs::create_dir_all(&scratch)?;
    let asset = scratch.join("plain.vela");
    let preview = scratch.join("preview.png");
    let bake_report = scratch.join("bake.json");
    let native_report = scratch.join("volumetrics.json");
    for stale in [&asset, &preview, &bake_report, &native_report] {
        if let Err(error) = fs::remove_file(stale)
            && error.kind() != std::io::ErrorKind::NotFound
        {
            return Err(error.into());
        }
    }
    let example = |name: &str| Command::new(binary(&release.join("examples"), name));
    let mut failures = Vec::with_capacity(NATIVE.len() + HEADLESS.len() + 2);
    let mut wall = Vec::with_capacity(HEADLESS.len() + 1);
    let mut bake = Command::new(binary(&release, "vela-bake"));
    bake.arg(INPUT).arg(&asset).arg("--benchmark");
    if save {
        bake.arg("--report").arg(&bake_report);
    }
    if run(&mut bake, &mut failures).is_some() {
        if let Some(ms) = run(example("baked").arg(&asset).arg(&preview), &mut failures) {
            wall.push(("baked", 1, ms));
        }
    } else {
        eprintln!("Skipping baked: no fresh asset");
    }
    for &name in HEADLESS {
        let mut cmd = example(name);
        cmd.args(["--headless", "--frames"]).arg(FRAMES.to_string());
        if let Some(ms) = run(&mut cmd, &mut failures) {
            wall.push((name, FRAMES, ms));
        }
    }
    for &(name, args) in NATIVE {
        let mut cmd = example(name);
        cmd.arg("--benchmark").args(args);
        if save && failures.is_empty() {
            cmd.arg("--save");
            // Use the native probe's adapter, driver, CPU, revision and date, not a second probe.
            if name == "volumetrics" && args.is_empty() {
                cmd.arg("--json").arg(&native_report);
            }
        }
        run(&mut cmd, &mut failures);
    }
    if !failures.is_empty() {
        return Err(format!(
            "{} benchmark failures:\n{}",
            failures.len(),
            failures.join("\n")
        )
        .into());
    }
    if save {
        supplemental(&native_report, &bake_report, &wall)?;
    }
    println!(
        "All {} benchmark cases passed.",
        NATIVE.len() + wall.len() + 1
    );
    Ok(())
}

fn binary(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}{}", env::consts::EXE_SUFFIX))
}

fn build() -> Outcome<PathBuf> {
    let cargo = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let metadata = Command::new(&cargo)
        .args(["metadata", "--locked", "--format-version=1", "--no-deps"])
        .output()?;
    if !metadata.status.success() {
        return Err(String::from_utf8_lossy(&metadata.stderr)
            .into_owned()
            .into());
    }
    let workspace: Value = serde_json::from_slice(&metadata.stdout)?;
    let target = workspace["target_directory"]
        .as_str()
        .ok_or("no Cargo target directory")?;
    // Never silently omit a new example from an all-workloads run.
    let packages = workspace["packages"]
        .as_array()
        .ok_or("no Cargo packages")?;
    let examples = packages
        .iter()
        .find(|p| p["name"] == "vela-examples")
        .ok_or("no vela-examples")?;
    for item in examples["targets"].as_array().ok_or("no Cargo targets")? {
        if item["kind"][0] == "example" {
            let name = item["name"].as_str().ok_or("unnamed example")?;
            if name != "baked"
                && !HEADLESS.contains(&name)
                && !NATIVE.iter().any(|&(n, _)| n == name)
            {
                return Err(format!("missing benchmark case for {name}").into());
            }
        }
    }
    for args in [
        &["-p", "vela-engine", "-p", "vela-examples", "--examples"][..],
        &["-p", "vela-bake", "--bin", "vela-bake"],
    ] {
        let status = Command::new(&cargo)
            .args([
                "build",
                "--release",
                "--locked",
                "--all-features",
                "-j",
                "6",
            ])
            .args(args)
            .status()?;
        if !status.success() {
            return Err(format!("cargo build {}: {status}", args.join(" ")).into());
        }
    }
    Ok(target.into())
}

fn run(cmd: &mut Command, failures: &mut Vec<String>) -> Option<f64> {
    println!("\n== {cmd:?}");
    let start = Instant::now();
    let status = cmd.status();
    let ms = start.elapsed().as_secs_f64() * 1000.;
    let error = match status {
        Ok(status) if status.success() => {
            println!("Launch to exit: {ms:.3} ms");
            return Some(ms);
        }
        Ok(status) => status.to_string(),
        Err(error) => error.to_string(),
    };
    failures.push(format!("{cmd:?}: {error}"));
    None
}

fn supplemental(native: &Path, bake: &Path, wall: &[(&str, u32, f64)]) -> Outcome {
    let mut record: Value = serde_json::from_slice(&fs::read(native)?)?;
    let mut meta = record["metadata"].take();
    // The native resolution belongs to volumetrics only.
    meta["hardware"]
        .as_object_mut()
        .ok_or("missing hardware")?
        .remove("resolution");
    let hardware = &meta["hardware"];
    let slug = hardware["slug"].as_str().ok_or("missing hardware slug")?;
    let adapter = hardware["adapter"].as_str().ok_or("missing adapter")?;
    let cpu = hardware["cpu"].as_str().ok_or("missing CPU")?;
    let date = meta["date"].as_str().ok_or("missing date")?;
    let revision = meta["commit_short"].as_str().ok_or("missing revision")?;
    let dirty = if meta["dirty"] == true { "-dirty" } else { "" };
    let stem = format!("benchmarks/{date}_{revision}{dirty}_{slug}-supplemental");
    let mut page = format!(
        "# Vela supplemental benchmarks ({date} · `{revision}{dirty}`)\n\n{adapter} · {cpu}\n\n\
         Launch to exit, including setup and teardown. Not steady-state frame times.\n\n\
         | Example | Requested frames | Wall ms |\n|---|---:|---:|\n"
    );
    let mut cases = Vec::with_capacity(wall.len());
    for &(name, frames, ms) in wall {
        writeln!(page, "| {name} | {frames} | {ms:.3} |")?;
        cases.push(json!({"example": name, "frames": frames, "whole_process_wall_ms": ms}));
    }
    let bake: Value = serde_json::from_slice(&fs::read(bake)?)?;
    writeln!(
        page,
        "\n## vela-bake · `{INPUT}`\n\n| Operation | p50 ns | p95 ns |\n|---|---:|---:|"
    )?;
    for (key, times) in bake["metrics"].as_object().ok_or("missing bake metrics")? {
        if let Some(label) = key.strip_suffix("_ns") {
            writeln!(page, "| {label} | {} | {} |", times["p50"], times["p95"])?;
        }
    }
    let result = json!({"metadata": meta, "cases": cases, "bake": {"input": INPUT, "metrics": bake["metrics"], "sample": bake["sample"]}});
    let mut json = serde_json::to_vec_pretty(&result)?;
    json.push(b'\n');
    fs::write(format!("{stem}.json"), json)?;
    fs::write(format!("{stem}.md"), page)?;
    println!("Saved {stem}.json and {stem}.md");
    Ok(())
}
