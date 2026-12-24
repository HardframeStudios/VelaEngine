//! `cargo run -p vela-web-tests [-- lint|cpu|chrome|chrome-software ...]`
//!
//! `cargo check` for wasm32 stays green over calls that panic in a browser, so this runs
//! what it cannot see. Without arguments: all of `lint`, `cpu` and `chrome`.
//!
//! - `lint`: Clippy for the browser target, with `clippy/clippy.toml` next to this package.
//! - `cpu`: `tests/cpu.rs` on wasm32 in Node.
//! - `chrome`: one lit frame in headless Chrome, read back. `chrome-software` draws it
//!   without a GPU. `CHROME` names another browser binary.
use std::{
    env,
    error::Error,
    fs,
    io::{self, BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, ExitCode, Stdio},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

type Outcome<T = ()> = Result<T, Box<dyn Error>>;

const WASM: &str = "wasm32-unknown-unknown";
/// Longer than the page itself waits for its first frame.
const VERDICT: Duration = Duration::from_secs(70);
/// Chrome's helper processes write their profile a moment longer than the browser lives.
const PROFILE_RELEASE: Duration = Duration::from_secs(3);
const MAX_VERDICT: usize = 64 * 1024;

fn main() -> ExitCode {
    let mut steps: Vec<String> = env::args().skip(1).collect();
    if steps.is_empty() {
        steps = ["lint", "cpu", "chrome"].map(String::from).into();
    }
    let mut code = ExitCode::SUCCESS;
    for step in &steps {
        let start = Instant::now();
        let outcome = match step.as_str() {
            "lint" => lint(),
            "cpu" => cpu(),
            "chrome" => chrome(false),
            "chrome-software" => chrome(true),
            _ => Err("expected lint, cpu, chrome or chrome-software".into()),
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

fn chrome(software: bool) -> Outcome<String> {
    run(cargo("build").args(["-p", "vela-web-tests", "--lib", "--release"]))?;
    let target = env::var_os("CARGO_TARGET_DIR")
        .map_or_else(|| package().join("../../target"), PathBuf::from);
    let site = target.join("web-check");
    fs::create_dir_all(&site)?;
    run(Command::new("wasm-bindgen")
        .args(["--target", "web", "--no-typescript", "--out-name", "page"])
        .arg("--out-dir")
        .arg(&site)
        .arg(target.join(WASM).join("release/vela_web_tests.wasm")))
    .map_err(|error| format!("{error}. {}", tools_hint()))?;

    let listener = TcpListener::bind("127.0.0.1:0")?;
    let url = format!("http://{}/", listener.local_addr()?);
    let (send, verdict) = mpsc::channel();
    let served = site.clone();
    thread::spawn(move || {
        // One thread per connection: Chrome opens some that it never uses.
        for stream in listener.incoming().flatten() {
            let (send, site) = (send.clone(), served.clone());
            thread::spawn(move || {
                if let Ok(Some(said)) = answer(stream, &site) {
                    let _ = send.send(said);
                }
            });
        }
    });

    let browser = Browser::open(&url, software)?;
    let said = verdict.recv_timeout(VERDICT);
    drop(browser);
    let said = said.map_err(|_| format!("the page said nothing in {} s", VERDICT.as_secs()))?;
    let seen = said
        .strip_prefix("ok: ")
        .ok_or_else(|| said.trim_start_matches("FAILED: ").to_owned())?;
    // Chrome falls back on its own, and then the check no longer covers the driver.
    if !software && seen.ends_with("on software") {
        println!("warning: Chrome found no GPU and drew in software");
    }
    Ok(seen.to_owned())
}

/// Headless Chrome with a profile of its own. Dropping it ends both.
struct Browser {
    process: Child,
    profile: PathBuf,
}

impl Browser {
    fn open(url: &str, software: bool) -> Outcome<Self> {
        let profile = env::temp_dir().join(format!("vela-web-check-{}", std::process::id()));
        let binary = env::var_os("CHROME").unwrap_or_else(|| {
            if cfg!(target_os = "macos") {
                "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome".into()
            } else {
                "google-chrome".into()
            }
        });
        let mut command = Command::new(&binary);
        command.args(["--headless=new", "--no-first-run", "--enable-unsafe-webgpu"]);
        if software {
            command.arg("--use-webgpu-adapter=swiftshader");
        }
        if cfg!(target_os = "linux") {
            // Without these, headless Chrome on Linux picks its software renderer.
            command.args([
                "--ignore-gpu-blocklist",
                "--enable-features=Vulkan",
                "--use-vulkan=native",
                "--use-angle=vulkan",
            ]);
            // Never a window on the desktop of whoever runs this.
            command.env_remove("DISPLAY").env_remove("WAYLAND_DISPLAY");
        }
        let process = command
            .arg(format!("--user-data-dir={}", profile.display()))
            .arg(url)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|error| format!("{} did not start: {error}", binary.to_string_lossy()))?;
        Ok(Self { process, profile })
    }
}

impl Drop for Browser {
    fn drop(&mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
        let deadline = Instant::now() + PROFILE_RELEASE;
        while self.profile.exists() && Instant::now() < deadline {
            let _ = fs::remove_dir_all(&self.profile);
            thread::sleep(Duration::from_millis(50));
        }
    }
}

/// Answer one request. The page posts its verdict; everything else is one of its files.
fn answer(mut stream: TcpStream, site: &Path) -> io::Result<Option<String>> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request = String::new();
    reader.read_line(&mut request)?;
    let mut length = 0;
    loop {
        let mut header = String::new();
        if reader.read_line(&mut header)? == 0 || header.trim().is_empty() {
            break;
        }
        if let Some((name, value)) = header.split_once(':')
            && name.eq_ignore_ascii_case("content-length")
        {
            length = value.trim().parse().unwrap_or(0);
        }
    }
    if request.starts_with("POST ") {
        let mut body = vec![0; length.min(MAX_VERDICT)];
        reader.read_exact(&mut body)?;
        stream.write_all(b"HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n")?;
        return Ok(Some(String::from_utf8_lossy(&body).into_owned()));
    }
    let (status, kind, body) = match request.split(' ').nth(1) {
        Some("/") => ("200 OK", "text/html", include_bytes!("index.html").to_vec()),
        Some("/page.js") => ("200 OK", "text/javascript", fs::read(site.join("page.js"))?),
        Some("/page_bg.wasm") => (
            "200 OK",
            "application/wasm",
            fs::read(site.join("page_bg.wasm"))?,
        ),
        _ => ("404 Not Found", "text/plain", Vec::new()),
    };
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    )?;
    stream.write_all(&body)?;
    Ok(None)
}
