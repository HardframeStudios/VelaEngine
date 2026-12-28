//! `cargo run -p vela-compare [-- --base REV --new REV --seconds N --features LIST example ...]`
//!
//! Says whether the working copy draws slower than its base. Both are built, then run in turns,
//! and the frame times of neighbouring runs are compared, so a drift of the machine cancels out.
//! Runs repeat until the noise is below one percent or the time is up.
//!
//! - `--base`: the revision to compare with. Default: `HEAD`, or `HEAD~1` without edits.
//! - `--new`: a revision to judge in place of the working copy.
//! - `--seconds`: the time for the runs of one example, without the builds. Default: 90.
//! - `--frames`: frames per run. Shorter runs measure how a GPU raises its clock.
//! - `--features`: default `all`.
//! - `example`: default `garden`. It has to print a `gpu` time when headless.
//!
//! Builds of a commit are kept in `target/compare`. The exit code is 1 when something is slower.
mod verdict;

use std::{
    env,
    error::Error,
    fs,
    path::{Path, PathBuf},
    process::{Command, ExitCode, Stdio},
    thread,
    time::{Duration, Instant},
};
use verdict::{MIN_PAIRS, Verdict};

const LOOKS: u32 = 3;
const LOOK_PAUSE: Duration = Duration::from_millis(700);

type Outcome<T = ()> = Result<T, Box<dyn Error>>;

struct Options {
    base: Option<String>,
    new: Option<String>,
    seconds: u64,
    frames: u32,
    jobs: u32,
    features: String,
    examples: Vec<String>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            base: None,
            new: None,
            seconds: 90,
            frames: 400,
            jobs: 6,
            features: "all".into(),
            examples: Vec::with_capacity(4),
        }
    }
}

impl Options {
    fn parse(mut args: impl Iterator<Item = String>) -> Outcome<Self> {
        let mut options = Self::default();
        while let Some(arg) = args.next() {
            let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
            match arg.as_str() {
                "--base" => options.base = Some(value()?),
                "--new" => options.new = Some(value()?),
                "--seconds" => options.seconds = value()?.parse()?,
                "--frames" => options.frames = value()?.parse()?,
                "--jobs" => options.jobs = value()?.parse()?,
                "--features" => options.features = value()?,
                name if !name.starts_with('-') => options.examples.push(arg),
                _ => return Err(format!("unknown option {arg}").into()),
            }
        }
        if options.examples.is_empty() {
            options.examples.push("garden".into());
        }
        Ok(options)
    }
}

fn main() -> ExitCode {
    match compare() {
        Ok(false) => ExitCode::SUCCESS,
        Ok(true) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("vela-compare: {error}");
            ExitCode::from(2)
        }
    }
}

fn compare() -> Outcome<bool> {
    let options = Options::parse(env::args().skip(1))?;
    let root = PathBuf::from(git(Path::new("."), &["rev-parse", "--show-toplevel"])?);
    let edited = options.new.is_none() && !git(&root, &["status", "--porcelain"])?.is_empty();
    let base = options
        .base
        .as_deref()
        .unwrap_or(match (&options.new, edited) {
            (None, true) => "HEAD",
            _ => "HEAD~1",
        });
    let base = commit(&root, base)?;
    let new = match &options.new {
        Some(new) => Some(commit(&root, new)?),
        None if edited => None,
        None => Some(commit(&root, "HEAD")?),
    };
    let store = Store::open(&root, &options)?;
    let mut slower = false;
    for example in &options.examples {
        let old = store.build(&base, example)?;
        let fresh = match &new {
            Some(new) => store.build(new, example)?,
            None => store.build_working_copy(example)?,
        };
        slower |= judge(example, &old, &fresh, &options)?;
    }
    Ok(slower)
}

/// Runs both builds in turns and prints what the times say.
fn judge(example: &str, old: &Path, new: &Path, options: &Options) -> Outcome<bool> {
    let busy = foreign_load();
    let (start, limit) = (Instant::now(), Duration::from_secs(options.seconds));
    let expected = usize::try_from(options.seconds)?.max(MIN_PAIRS);
    let mut gpu = Vec::with_capacity(expected);
    let mut cpu = Vec::with_capacity(expected);
    // The first run of a build pays for its pipelines and is not counted.
    let quiet = accepts_no_hud(old)? && accepts_no_hud(new)?;
    run(old, options.frames, quiet)?;
    run(new, options.frames, quiet)?;
    loop {
        // The order alternates, or the second place itself would look like a difference.
        let (a, b) = if gpu.len() % 2 == 0 {
            let a = run(old, options.frames, quiet)?;
            (a, run(new, options.frames, quiet)?)
        } else {
            let b = run(new, options.frames, quiet)?;
            (run(old, options.frames, quiet)?, b)
        };
        gpu.push((a.gpu, b.gpu));
        cpu.extend(a.cpu.zip(b.cpu));
        let settled = Verdict::of(&gpu).is_some_and(|verdict| verdict.settled());
        if settled || (gpu.len() >= MIN_PAIRS && start.elapsed() >= limit) {
            break;
        }
    }
    println!(
        "== {example}: {} pairs in {:.0} s",
        gpu.len(),
        start.elapsed().as_secs_f32()
    );
    let mut slower = false;
    for (name, pairs) in [("gpu", &gpu), ("cpu", &cpu)] {
        if let Some(verdict) = Verdict::of(pairs) {
            println!("{name}: {verdict}");
            // The frame's CPU time is a fraction of a millisecond: shown, but the GPU decides
            // unless the difference is one a frame can feel.
            slower |= verdict.slower() && (name == "gpu" || verdict.difference > 0.1);
        }
    }
    if let Some(load) = busy {
        if load > 10 {
            println!("unreliable: something else kept the GPU {load} % busy before the runs");
        } else {
            println!("GPU load before the runs: {load} %");
        }
    }
    Ok(slower)
}

#[derive(Clone, Copy)]
struct Times {
    /// Not every example prints it.
    cpu: Option<f64>,
    gpu: f64,
}

fn run(program: &Path, frames: u32, no_hud: bool) -> Outcome<Times> {
    let frames = frames.to_string();
    let null = if cfg!(windows) { "NUL" } else { "/dev/null" };
    let mut command = Command::new(program);
    command.args(["--headless", "--frames", &frames, "--output", null]);
    if no_hud {
        command.arg("--no-hud");
    }
    let output = command.output()?;
    let said = String::from_utf8_lossy(&output.stdout) + String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        let tail = said.lines().rev().take(5).collect::<Vec<_>>();
        return Err(format!("{} failed: {}", program.display(), tail.join(" | ")).into());
    }
    let last = |name| said.lines().rev().find_map(|line| milliseconds(line, name));
    let gpu = last("gpu ").or_else(|| last("lighting_chain="));
    let gpu = gpu.ok_or_else(|| format!("{} prints no gpu time", program.display()))?;
    Ok(Times {
        cpu: last("cpu "),
        gpu,
    })
}

/// The number in `name 1.23ms`.
fn milliseconds(line: &str, name: &str) -> Option<f64> {
    line.match_indices(name).find_map(|(at, _)| {
        let rest = line[at + name.len()..].trim_start();
        let end = rest.find(|c: char| !c.is_ascii_digit() && c != '.')?;
        rest[end..]
            .trim_start()
            .starts_with("ms")
            .then(|| rest[..end].parse().ok())?
    })
}

fn accepts_no_hud(program: &Path) -> Outcome<bool> {
    let null = if cfg!(windows) { "NUL" } else { "/dev/null" };
    let output = Command::new(program)
        .args(["--headless", "--no-hud", "--frames", "1", "--output", null])
        .output()?;
    Ok(!String::from_utf8_lossy(&output.stderr).contains("unknown option"))
}

/// What others do on the GPU, in percent, where the system tells. The counters still show the
/// runs that just ended, so the least of a few looks counts.
fn foreign_load() -> Option<u32> {
    let mut lowest = gpu_load()?;
    for _ in 1..LOOKS {
        thread::sleep(LOOK_PAUSE);
        if let Some(load) = gpu_load() {
            lowest = lowest.min(load);
        }
    }
    Some(lowest)
}

/// AMDGPU exposes the SMU's utilization counter on the DRM device. Only
/// attribute it to the benchmark when there is a single render node.
#[cfg(target_os = "linux")]
fn amdgpu_load() -> Option<u32> {
    let mut nodes = fs::read_dir("/sys/class/drm")
        .ok()?
        .flatten()
        .filter(|entry| entry.file_name().as_encoded_bytes().starts_with(b"renderD"));
    let device = nodes.next()?.path().join("device");
    if nodes.next().is_some()
        || !fs::read_to_string(device.join("vendor"))
            .ok()?
            .trim()
            .eq_ignore_ascii_case("0x1002")
    {
        return None;
    }
    fs::read_to_string(device.join("gpu_busy_percent"))
        .ok()?
        .trim()
        .parse()
        .ok()
}

fn gpu_load() -> Option<u32> {
    #[cfg(target_os = "linux")]
    if let Some(load) = amdgpu_load() {
        return Some(load);
    }
    let (program, args, key): (_, &[&str], _) = if cfg!(target_os = "macos") {
        (
            "ioreg",
            &["-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"],
            "\"Device Utilization %\"=",
        )
    } else {
        (
            "nvidia-smi",
            &[
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            "",
        )
    };
    let output = Command::new(program)
        .args(args)
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let rest = &text[text.find(key)? + key.len()..];
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse().ok()
}

/// Keeps one build per commit and example, and one source tree the commits are built in.
/// Keep commit artifacts separate from the working copy: Cargo can otherwise
/// reuse a newer base library even when the working sources differ.
struct Store<'a> {
    root: &'a Path,
    folder: PathBuf,
    options: &'a Options,
}

impl<'a> Store<'a> {
    fn open(root: &'a Path, options: &'a Options) -> Outcome<Self> {
        let folder = root.join("target/compare");
        fs::create_dir_all(folder.join("builds"))?;
        Ok(Self {
            root,
            folder,
            options,
        })
    }

    fn build(&self, sha: &str, example: &str) -> Outcome<PathBuf> {
        let name = format!(
            "{sha}-{example}-{}",
            self.options.features.replace(',', "+")
        );
        let kept = self
            .folder
            .join("builds")
            .join(name + env::consts::EXE_SUFFIX);
        if kept.exists() {
            return Ok(kept);
        }
        let tree = self.folder.join("tree");
        let path = tree.to_string_lossy();
        if tree.join(".git").exists() {
            git(&tree, &["checkout", "-q", "--force", "--detach", sha])?;
        } else {
            git(self.root, &["worktree", "prune"])?;
            git(
                self.root,
                &["worktree", "add", "-q", "--detach", &path, sha],
            )?;
        }
        println!("building {example} at {}", &sha[..sha.len().min(7)]);
        self.cargo(&tree, &self.folder.join("commits"), example, &kept)?;
        Ok(kept)
    }

    fn build_working_copy(&self, example: &str) -> Outcome<PathBuf> {
        let name = format!("working-{example}{}", env::consts::EXE_SUFFIX);
        let built = self.folder.join("builds").join(name);
        println!("building {example} from the working copy");
        self.cargo(self.root, &self.root.join("target"), example, &built)?;
        Ok(built)
    }

    fn cargo(&self, tree: &Path, target: &Path, example: &str, to: &Path) -> Outcome {
        let jobs = self.options.jobs.to_string();
        let mut command = Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
        command
            .current_dir(tree)
            .env("CARGO_TARGET_DIR", target)
            .args([
                "build",
                "-q",
                "--release",
                "--locked",
                "-j",
                &jobs,
                "--example",
                example,
            ]);
        match self.options.features.as_str() {
            "all" => command.arg("--all-features"),
            list => command.args(["--no-default-features", "--features", list]),
        };
        if !command.status()?.success() {
            return Err(format!("{example} does not build").into());
        }
        let file = format!("release/examples/{example}{}", env::consts::EXE_SUFFIX);
        fs::copy(target.join(file), to)?;
        Ok(())
    }
}

fn commit(root: &Path, revision: &str) -> Outcome<String> {
    git(
        root,
        &["rev-parse", "--verify", &format!("{revision}^{{commit}}")],
    )
}

fn git(folder: &Path, args: &[&str]) -> Outcome<String> {
    let output = Command::new("git")
        .current_dir(folder)
        .args(args)
        .output()?;
    if !output.status.success() {
        let said = String::from_utf8_lossy(&output.stderr);
        return Err(format!("git {}: {}", args.join(" "), said.trim()).into());
    }
    Ok(String::from_utf8(output.stdout)?.trim().to_owned())
}
