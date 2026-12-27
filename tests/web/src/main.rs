//! `cargo run -p vela-web-tests [-- lint|cpu|shaders|chrome|chrome-software|host|host-software|costs|site|serve ...]`
//!
//! `cargo check` for wasm32 stays green over calls that panic in a browser, so this runs
//! what it cannot see. Without arguments: all of `lint`, `cpu`, `shaders`, `chrome` and `host`.
//!
//! - `lint`: Clippy for the browser target, with `clippy/clippy.toml` next to this package.
//! - `cpu`: `tests/cpu.rs` on wasm32 in Node.
//! - `shaders`: Chrome compiles the WGSL of every shader with the switches of all features on
//!   and off. It refuses some that naga takes, and then a frame stays black without a panic.
//! - `chrome`: one lit frame in headless Chrome, read back. `chrome-software` draws it
//!   without a GPU. `CHROME` names another browser binary.
//! - `host`: `examples/web` on `vela-web` in headless Chrome: files over the network, their
//!   errors, sizes, DevTools, closing. `VELA_WEB_SITE` names a directory where the example
//!   is already built, for a machine without the browser target.
//! - `costs`: what each pipeline outside the lighting costs a cold Chrome, in the median of
//!   several runs. Not part of a run without arguments.
//! - `site`: only build that example, for `VELA_WEB_SITE`.
//! - `serve`: build the same example and serve it until interrupted, to look at it.
mod browser;
mod devtools;
mod host;
mod server;

use browser::Browser;
use server::{Server, Site};
use std::{
    env,
    error::Error,
    fs,
    path::{Path, PathBuf},
    process::{Command, ExitCode},
    sync::Arc,
    time::{Duration, Instant},
};

type Outcome<T = ()> = Result<T, Box<dyn Error>>;

const WASM: &str = "wasm32-unknown-unknown";
/// An odd number has a median.
const COST_RUNS: usize = 5;
/// Longer than the page takes on a loaded machine.
const VERDICT: Duration = Duration::from_secs(240);
/// Without a GPU `host-software` got two frames per second and took 410 s, with every step right.
const SOFTWARE_VERDICT: Duration = Duration::from_secs(600);

fn main() -> ExitCode {
    let mut steps: Vec<String> = env::args().skip(1).collect();
    if steps.is_empty() {
        steps = ["lint", "cpu", "shaders", "chrome", "host"]
            .map(String::from)
            .into();
    }
    let mut code = ExitCode::SUCCESS;
    for step in &steps {
        let start = Instant::now();
        let outcome = match step.as_str() {
            "lint" => lint(),
            "cpu" => cpu(),
            "shaders" => shaders(),
            "chrome" => chrome(false),
            "chrome-software" => chrome(true),
            "host" => host::check(false),
            "host-software" => host::check(true),
            "costs" => costs(),
            "site" => host::site().map(|site| site.display().to_string()),
            "serve" => host::serve(),
            _ => Err(
                "expected lint, cpu, shaders, chrome, host, costs, site, serve, or -software after a browser"
                    .into(),
            ),
        };
        let took = start.elapsed().as_secs_f32();
        match outcome {
            Ok(said) => println!("{step}: ok in {took:.1} s. {said}"),
            Err(error) => {
                println!("{step}: FAILED in {took:.1} s. {error}");
                code = ExitCode::FAILURE;
            }
        }
    }
    code
}

fn package() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

/// Cargo for the browser target, at the root of the workspace.
fn cargo(command: &str) -> Command {
    let mut cargo = Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
    cargo
        .current_dir(package().join("../.."))
        .args([command, "-j", "6", "--target", WASM]);
    cargo
}

fn run(command: &mut Command) -> Outcome {
    let name = command.get_program().to_string_lossy().into_owned();
    let status = command
        .status()
        .map_err(|error| format!("{name} did not start: {error}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("{name}: {status}").into())
    }
}

/// The flags go to the browser target alone: build scripts may use threads and clocks.
fn lint() -> Outcome<String> {
    run(cargo("clippy")
        .args(["--workspace", "--exclude", "vela-bake", "--lib"])
        .args(["--all-features", "--target-dir", "target/web-lint"])
        // Either of these would replace the flags below.
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env("CLIPPY_CONF_DIR", package().join("clippy"))
        .env(
            "CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS",
            "-Dclippy::disallowed_methods",
        ))?;
    Ok("No call that panics in a browser".into())
}

fn cpu() -> Outcome<String> {
    run(cargo("test")
        .args(["-p", "vela-web-tests", "--test", "cpu"])
        .env(
            "CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER",
            "wasm-bindgen-test-runner",
        ))
    .map_err(|error| format!("{error}. {}", tools_hint()))?;
    Ok(String::new())
}

fn tools_hint() -> &'static str {
    "A missing tool? It needs `rustup target add wasm32-unknown-unknown`, Node, and `cargo install \
     wasm-bindgen-cli` in the version of wasm-bindgen in Cargo.lock"
}

/// Build `package` for the browser and put `page.js` and its wasm into `site`.
fn build_page(package: &str, features: &[&str], site: &Path) -> Outcome {
    run(cargo("build")
        .args(["-p", package, "--lib", "--release"])
        .args(features))?;
    fs::create_dir_all(site)?;
    let wasm = package.replace('-', "_") + ".wasm";
    run(Command::new("wasm-bindgen")
        .args(["--target", "web", "--no-typescript", "--out-name", "page"])
        .arg("--out-dir")
        .arg(site)
        .arg(target().join(WASM).join("release").join(wasm)))
    .map_err(|error| format!("{error}. {}", tools_hint()).into())
}

fn target() -> PathBuf {
    env::var_os("CARGO_TARGET_DIR").map_or_else(|| package().join("../../target"), PathBuf::from)
}

fn shaders() -> Outcome<String> {
    let site = target().join("web-shaders");
    if site.exists() {
        fs::remove_dir_all(&site)?;
    }
    fs::create_dir_all(&site)?;
    run(
        Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
            .current_dir(package().join("../.."))
            .args(["test", "-q", "-j", "6", "--all-features", "--test", "gpu"])
            .args(["--", "--ignored", "--exact"])
            .arg("shader_backends::write_every_shader")
            .env("VELA_WGSL", fs::canonicalize(&site)?),
    )?;
    let count = fs::read_dir(&site)?.count();
    if count == 0 {
        return Err("no shader was written".into());
    }
    let server = Server::start(Site {
        index: include_str!("shaders.html").replace("COUNT = 0", &format!("COUNT = {count}")),
        dir: site.clone(),
        shots: None,
    })?;
    let said = judge(&server, false, false, &[], VERDICT)?;
    fs::remove_dir_all(site)?;
    Ok(said)
}

fn chrome(software: bool) -> Outcome<String> {
    let site = target().join("web-check");
    build_page("vela-web-tests", &[], &site)?;
    let server = Server::start(Site {
        index: include_str!("index.html").into(),
        dir: site,
        shots: None,
    })?;
    judge(&server, software, false, &[], VERDICT)
}

/// Every run is a browser that has compiled nothing yet.
fn costs() -> Outcome<String> {
    let site = target().join("web-costs");
    build_page("vela-web-tests", &["--features", "costs"], &site)?;
    let server = Server::start(Site {
        index: include_str!("index.html").replace("page.check()", "page.costs()"),
        dir: site,
        shots: None,
    })?;
    let mut rows: Vec<(String, Vec<f64>)> = Vec::with_capacity(64);
    for _ in 0..COST_RUNS {
        for (at, line) in judge(&server, false, true, &[], VERDICT)?
            .lines()
            .enumerate()
        {
            let (name, ms) = line.rsplit_once('\t').ok_or("a row without a time")?;
            if at == rows.len() {
                rows.push((name.replace('\t', ": "), Vec::with_capacity(COST_RUNS)));
            }
            rows[at].1.push(ms.parse()?);
        }
    }
    let mut table = String::with_capacity(rows.len() * 80);
    table.push_str("Milliseconds: median, least, most\n");
    for (name, times) in &mut rows {
        times.sort_by(f64::total_cmp);
        let (least, most) = (times[0], times[times.len() - 1]);
        let median = times[times.len() / 2];
        table.push_str(&format!("{median:8.1} {least:8.1} {most:8.1}  {name}\n"));
    }
    Ok(table)
}

/// Open the page in Chrome and wait for its verdict.
fn judge(
    server: &Server,
    software: bool,
    cold: bool,
    flags: &[&str],
    limit: Duration,
) -> Outcome<String> {
    let browser = Browser::open(&server.url, software, cold, flags)?;
    // Fails only the second time.
    let _ = server.tools.set(Arc::clone(&browser.tools));
    let said = server.verdict.recv_timeout(limit);
    drop(browser);
    let said = said.map_err(|_| format!("the page said nothing in {} s", limit.as_secs()))?;
    let seen = said
        .strip_prefix("ok: ")
        .ok_or_else(|| said.trim_start_matches("FAILED: ").to_owned())?;
    // Chrome falls back on its own, and then the check no longer covers the driver.
    if !software && seen.ends_with("on software") {
        println!("warning: Chrome found no GPU and drew in software");
    }
    Ok(seen.to_owned())
}
