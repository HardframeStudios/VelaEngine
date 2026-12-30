//! `cargo run -p vela-lint [-- fmt|default|all|reduced|each ...]`
//!
//! Without arguments: the first four, in that order. Every step runs, also after one that failed.
//!
//! - `fmt`: formatting of the workspace.
//! - `default`, `all`: Clippy over every target of the workspace.
//! - `reduced`: Clippy over lean libraries and previews. A name that one feature declares
//!   and another uses compiles in both of the above, and only fails for who enables one of them.
//! - `each`: the same for every feature of the lighting and the engine by itself. It takes
//!   minutes, so it is not part of a run without arguments. Run it after moving code between
//!   features, and put what it finds into `REDUCED`.
use std::{
    env, fs,
    path::Path,
    process::{Command, ExitCode},
    time::Instant,
};

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");

/// Package and features, without the default ones. Each set has broken before. One costs
/// a few seconds: add the one that breaks next.
const REDUCED: [(&str, &str); 15] = [
    // Shadows without HDR: no visibility buffer, no prepass, no resolve.
    ("vela-engine", "gpu csm clouds"),
    // HDR without any of the passes that ask whether it is on.
    ("vela-engine", "gpu hdr"),
    // Transparency without baked light: its own branch of the blended pass.
    ("vela-engine", "hdr-transparency"),
    // Forward PBR parallax, thin glass, per-instance UV phase & material IDs without HDR.
    (
        "vela-engine",
        "pbr-parallax pbr-glass instance-uv-phase instance-materials texture-rgba8",
    ),
    // Textured path UV phase & dirty-layer GPU mip generation without PBR or HDR.
    (
        "vela-engine",
        "textures texture-render-target instance-uv-phase instance-materials texture-rgba8",
    ),
    // Opt-in forward screen-space AO without PBR or lighting.
    ("vela-engine", "forward-ao"),
    // Forward planar RGB transmittance projector and runtime GLSL hooks without HDR.
    (
        "vela-engine",
        "forward-transmittance pbr-glass texture-rgba8",
    ),
    ("vela-engine", "forward-hooks pbr-glass texture-rgba8"),
    // Pure CPU shell clipping and asset volume stream without GPU.
    ("vela-engine", "shell-clip"),
    ("vela-engine", "asset-volume"),
    ("vela-engine", "asset-compress"),
    // Offline tetrahedral volume baker without glTF/image codecs.
    ("vela-bake", "volume"),
    // One user of a file that several features share.
    ("vela-engine", "gpu-liquid"),
    // Arakis must not rely on integer vector types pulled into glam by other demos.
    ("vela-engine", "devtools gpu-sand glsl preview"),
    // Alone: in the workspace it gets what its neighbours ask of a shared crate.
    ("vela-particles", "gpu"),
];

/// Packages of the step `each`, with their directory and what every set has besides.
const EACH: [(&str, &str, &str); 2] = [
    ("vela-lighting", "crates/vela-lighting", "gpu"),
    ("vela-engine", "", ""),
];

fn main() -> ExitCode {
    let mut steps: Vec<String> = env::args().skip(1).collect();
    if steps.is_empty() {
        steps = ["fmt", "default", "all", "reduced"]
            .map(String::from)
            .into();
    }
    let mut code = ExitCode::SUCCESS;
    for step in &steps {
        let start = Instant::now();
        let outcome = match step.as_str() {
            "fmt" => cargo("fmt", &["--all", "--check"]),
            "default" => clippy(&["--workspace", "--all-targets"]),
            "all" => clippy(&["--workspace", "--all-targets", "--all-features"]),
            "reduced" => sets(REDUCED.map(|(package, set)| (package, set.into()))),
            "each" => each(),
            _ => Err("expected fmt, default, all, reduced or each".into()),
        };
        let took = start.elapsed().as_secs_f32();
        match outcome {
            Ok(()) => println!("{step}: ok in {took:.1} s"),
            Err(error) => {
                println!("{step}: FAILED in {took:.1} s. {error}");
                code = ExitCode::FAILURE;
            }
        }
    }
    code
}

fn cargo(command: &str, args: &[&str]) -> Result<(), String> {
    let status = Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
        .current_dir(ROOT)
        .arg(command)
        .args(args)
        .status()
        .map_err(|error| format!("cargo did not start: {error}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("cargo {command} {}: {status}", args.join(" ")))
    }
}

fn clippy(args: &[&str]) -> Result<(), String> {
    let mut all = Vec::with_capacity(args.len() + 6);
    all.extend(["-q", "-j", "6"]);
    all.extend(args);
    all.extend(["--", "-D", "warnings"]);
    cargo("clippy", &all)
}

/// Every set runs, to name all that fail.
fn sets(sets: impl IntoIterator<Item = (&'static str, String)>) -> Result<(), String> {
    let mut failed = String::new();
    for (package, features) in sets {
        let start = Instant::now();
        // The volume integration tests import the public module without glTF.
        let target = if package == "vela-bake" && features == "volume" {
            "--tests"
        } else {
            "--lib"
        };
        let library = ["-p", package, target, "--no-default-features"];
        let examples: &[&str] = if features.split_whitespace().any(|f| f == "preview") {
            &["--examples"]
        } else {
            &[]
        };
        let outcome = clippy(&[&library[..], examples, &["--features", &features]].concat());
        let took = start.elapsed().as_secs_f32();
        let said = if outcome.is_ok() { "ok" } else { "FAILED" };
        println!("  {package} with {features}: {said} in {took:.1} s");
        if outcome.is_err() {
            failed += &format!("\n  {package} with {features}");
        }
    }
    if failed.is_empty() {
        Ok(())
    } else {
        Err(failed)
    }
}

fn each() -> Result<(), String> {
    let mut all = Vec::with_capacity(256);
    for (package, directory, besides) in EACH {
        let manifest = Path::new(ROOT).join(directory).join("Cargo.toml");
        let text = fs::read_to_string(&manifest)
            .map_err(|error| format!("{}: {error}", manifest.display()))?;
        let names = features(&text).filter(|name| *name != "default");
        all.extend(names.map(|name| (package, format!("{besides} {name}").trim().into())));
    }
    sets(all)
}

/// Names in the table `[features]` of a manifest.
fn features(manifest: &str) -> impl Iterator<Item = &str> {
    let table = manifest.lines().skip_while(|line| *line != "[features]");
    table
        .skip(1)
        .take_while(|line| !line.starts_with('['))
        .filter_map(|line| line.split_once(" = [").map(|(name, _)| name))
}
