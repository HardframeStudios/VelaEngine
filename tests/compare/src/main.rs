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
//! - `--metric NAME`: judge this time in place of the `gpu` one, such as `ai_ms` of `swarm`: a
//!   field of the JSON record an example prints, or a `NAME 1.23ms` in its text.
//! - `--args "LIST"`: more arguments for the example. Some print times only with `--benchmark`.
//! - `--build-only`: build both and stop, so that the runs can wait for a quiet machine.
//! - `example`: default `garden`. Without a `gpu` time the time of its whole frames decides,
//!   which holds the CPU and every wait too: it says nothing of the GPU alone.
//!
//! Everything is built before the first run: the base of every example, then every new build.
//! Builds of a commit are kept in `target/compare`. The exit code is 1 when something is slower.
mod times;
mod verdict;

use std::{
    env,
    error::Error,
    fs::{self, File, TryLockError},
    hash::{DefaultHasher, Hash, Hasher},
    path::{self, Path, PathBuf},
    process::{Command, ExitCode, Stdio},
    thread,
    time::{Duration, Instant},
};
use times::{FRAMES, GPU, Times};
use verdict::{MIN_PAIRS, Verdict};

/// Set where cargo runs this program in place of `rustc`.
const AS_RUSTC: &str = "VELA_COMPARE_AS_RUSTC";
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
    metric: Option<String>,
    args: Vec<String>,
    build_only: bool,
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
            metric: None,
            args: Vec::with_capacity(4),
            build_only: false,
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
                "--metric" => options.metric = Some(value()?),
                "--args" => options
                    .args
                    .extend(value()?.split_whitespace().map(Into::into)),
                "--build-only" => options.build_only = true,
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
    let result = match env::var_os(AS_RUSTC) {
        Some(_) => rustc(),
        None => compare(),
    };
    match result {
        Ok(false) => ExitCode::SUCCESS,
        Ok(true) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("vela-compare: {error}");
            ExitCode::from(2)
        }
    }
}

/// Stands before `rustc` and changes nothing: see [`Store::wrapper`].
fn rustc() -> Outcome<bool> {
    let mut args = env::args_os().skip(1);
    let program = args.next().ok_or("no compiler to run")?;
    Ok(!Command::new(program).args(args).status()?.success())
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
    // All of one side, then all of the other. The commits share one source tree, and each switch
    // between them builds again what they change.
    let examples = &options.examples;
    let old = examples
        .iter()
        .map(|example| store.build(&base, example))
        .collect::<Outcome<Vec<_>>>()?;
    let fresh = examples
        .iter()
        .map(|example| match &new {
            Some(new) => store.build(new, example),
            None => store.build_working_copy(example),
        })
        .collect::<Outcome<Vec<_>>>()?;
    if options.build_only {
        return Ok(false);
    }
    let mut slower = false;
    for ((example, old), fresh) in examples.iter().zip(&old).zip(&fresh) {
        slower |= judge(example, old, fresh, &options)?;
    }
    Ok(slower)
}

/// Runs both builds in turns and prints what the times say.
fn judge(example: &str, old: &Path, new: &Path, options: &Options) -> Outcome<bool> {
    let busy = foreign_load();
    let (start, limit) = (Instant::now(), Duration::from_secs(options.seconds));
    let expected = usize::try_from(options.seconds)?.max(MIN_PAIRS);
    let mut judged = Vec::with_capacity(expected);
    let mut cpu = Vec::with_capacity(expected);
    // The first run of a build pays for its pipelines and is not counted. Either both draw the
    // panel or neither, or its cost would look like a difference.
    let quiet = accepts_no_hud(old)? && accepts_no_hud(new)?;
    let first = run(old, options, quiet)?;
    let second = run(new, options, quiet)?;
    let judge = Judge::of(options, first, second)
        .ok_or_else(|| nothing_to_judge(example, options, [(old, first), (new, second)]))?;
    loop {
        // The order alternates, or the second place itself would look like a difference.
        let (a, b) = if judged.len() % 2 == 0 {
            let a = run(old, options, quiet)?;
            (a, run(new, options, quiet)?)
        } else {
            let b = run(new, options, quiet)?;
            (run(old, options, quiet)?, b)
        };
        let pair = judge.time(a).zip(judge.time(b));
        judged.push(pair.ok_or_else(|| nothing_to_judge(example, options, [(old, a), (new, b)]))?);
        // The medians only if both print them: a last frame is not compared with a median.
        let medians = a.cpu_median.zip(b.cpu_median);
        cpu.extend(medians.or_else(|| a.cpu.zip(b.cpu)));
        let settled = Verdict::of(&judged).is_some_and(|verdict| verdict.settled());
        if settled || (judged.len() >= MIN_PAIRS && start.elapsed() >= limit) {
            break;
        }
    }
    println!(
        "== {example}: {} pairs in {:.0} s",
        judged.len(),
        start.elapsed().as_secs_f32()
    );
    let mut slower = false;
    let judged_name = judge.name(options);
    if let Judge::Frame(_) = judge {
        println!("no gpu time in both: judged by whole frames, with the CPU and every wait");
    }
    if judged_name == "cpu" {
        cpu.clear();
    }
    for (name, pairs) in [(judged_name, &judged), ("cpu", &cpu)] {
        if let Some(verdict) = Verdict::of(pairs) {
            println!("{name}: {verdict}");
            // The frame's CPU time is a fraction of a millisecond: shown, but the judged one
            // decides unless the difference is one a frame can feel.
            slower |= verdict.slower() && (name == judged_name || verdict.difference > 0.1);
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

/// Which time decides: the one asked for, else the GPU's, else that of whole frames. The number
/// is the place of its name in [`GPU`] or [`FRAMES`].
#[derive(Clone, Copy)]
enum Judge {
    Named,
    Gpu(usize),
    Frame(usize),
}

impl Judge {
    /// The first one that both builds print.
    fn of(options: &Options, old: Times, new: Times) -> Option<Self> {
        let printed = |judge: &Self| judge.time(old).and(judge.time(new)).is_some();
        if options.metric.is_some() {
            return Some(Self::Named).filter(printed);
        }
        let gpu = (0..GPU.len()).map(Self::Gpu);
        gpu.chain((0..FRAMES.len()).map(Self::Frame)).find(printed)
    }

    fn time(self, times: Times) -> Option<f64> {
        match self {
            Self::Named => times.named,
            Self::Gpu(name) => times.gpu[name],
            Self::Frame(name) => times.frame[name],
        }
    }

    fn name(self, options: &Options) -> &str {
        match self {
            Self::Named => options.metric.as_deref().unwrap_or_default(),
            Self::Gpu(name) => GPU[name],
            Self::Frame(name) => FRAMES[name],
        }
    }
}

fn nothing_to_judge(example: &str, options: &Options, runs: [(&Path, Times); 2]) -> String {
    let wanted = options.metric.as_ref().map_or_else(
        || "gpu time and no frame time".into(),
        |name| format!("`{name}` time"),
    );
    let has = |times: &Times| match options.metric {
        Some(_) => times.named.is_some(),
        None => times.gpu.iter().chain(&times.frame).any(Option::is_some),
    };
    let silent = runs.iter().find(|(_, times)| !has(times));
    let Some((program, _)) = silent else {
        return format!("{example}: the two builds print different times; `--metric` names one");
    };
    let who = program.to_string_lossy();
    format!("{who} prints no {wanted}; `--metric` names another, `--args` may ask for one")
}

fn run(program: &Path, options: &Options, no_hud: bool) -> Outcome<Times> {
    let frames = options.frames.to_string();
    let null = if cfg!(windows) { "NUL" } else { "/dev/null" };
    let mut command = Command::new(program);
    command.args(["--headless", "--frames", &frames, "--output", null]);
    if no_hud {
        command.arg("--no-hud");
    }
    command.args(&options.args);
    let output = command.output()?;
    let said = String::from_utf8_lossy(&output.stdout) + String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        let tail = said.lines().rev().take(5).collect::<Vec<_>>();
        return Err(format!("{} failed: {}", program.display(), tail.join(" | ")).into());
    }
    Ok(Times::of(&said, options.metric.as_deref()))
}

fn accepts_no_hud(program: &Path) -> Outcome<bool> {
    let null = if cfg!(windows) { "NUL" } else { "/dev/null" };
    let output = Command::new(program)
        .args(["--headless", "--no-hud", "--frames", "1", "--output", null])
        .output()?;
    let said = String::from_utf8_lossy(&output.stderr);
    Ok(!["unknown option", "unknown argument"]
        .iter()
        .any(|refusal| said.contains(refusal)))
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
    /// Where the working copy is built: `CARGO_TARGET_DIR`, or its own `target`.
    target: PathBuf,
    folder: PathBuf,
    /// Tells this working copy from others in the same folder. Empty if the folder is its own.
    id: String,
    /// The program that keeps the crates of this working copy, and of the commits it is compared
    /// with, apart from those of another one in the same target folder. Cargo would take the
    /// library of the other copy for its own unless a source is newer. It names the crates of a
    /// workspace by `RUSTC_WORKSPACE_WRAPPER` too, and still shares those of the registry. Both
    /// sides take the same one, so that they are built alike.
    wrapper: Option<PathBuf>,
    /// Held while something is built: the folder may be shared.
    lock: File,
    options: &'a Options,
}

impl<'a> Store<'a> {
    fn open(root: &'a Path, options: &'a Options) -> Outcome<Self> {
        let folder = root.join("target/compare");
        fs::create_dir_all(folder.join("builds"))?;
        Ok(Self {
            root,
            target,
            folder,
            id: String::new(),
            wrapper: None,
            lock,
            options,
        };
        let own = fs::canonicalize(root)?;
        // One spelling of the path, for cargo goes by it.
        let folder = fs::canonicalize(&store.folder)?;
        if !folder.starts_with(&own) {
            let mut hasher = DefaultHasher::new();
            own.hash(&mut hasher);
            store.id = format!("-{:016x}", hasher.finish());
            let name = format!("rustc{}{}", store.id, env::consts::EXE_SUFFIX);
            let wrapper = folder.join(name);
            if !wrapper.exists() {
                copy_whole(&env::current_exe()?, &wrapper)?;
            }
            store.wrapper = Some(wrapper);
        }
        Ok(store)
    }

    fn build(&self, sha: &str, example: &str) -> Outcome<PathBuf> {
        let name = format!(
            "{sha}-{example}-{}{}",
            self.options.features.replace(',', "+"),
            self.id
        );
        let kept = self
            .folder
            .join("builds")
            .join(name + env::consts::EXE_SUFFIX);
        if kept.exists() {
            return Ok(kept);
        }
        // A worktree belongs to one repository, so another clone needs one of its own.
        let tree = self.folder.join(format!("tree{}", self.id));
        let path = tree.to_string_lossy();
        if tree.join(".git").exists() {
            if git(&tree, &["rev-parse", "HEAD"]).ok().as_deref() != Some(sha) {
                git(&tree, &["checkout", "-q", "--force", "--detach", sha])?;
            }
        } else {
            if tree.exists() {
                fs::remove_dir_all(&tree)?;
            }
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

    /// Whether `tree` is a worktree of this repository. It is not once the repository has moved,
    /// was deleted, or was copied together with its target folder.
    fn owns(&self, tree: &Path) -> bool {
        // Without a `.git` of its own git would answer for the folder around it.
        tree.join(".git").exists()
            && repository(tree)
                .and_then(|of_tree| Ok(of_tree == repository(self.root)?))
                .unwrap_or(false)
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
        if let Some(wrapper) = &self.wrapper {
            command
                .env("RUSTC_WORKSPACE_WRAPPER", wrapper)
                .env(AS_RUSTC, "1");
        }
        match self.options.features.as_str() {
            "all" => command.arg("--all-features"),
            list => command.args(["--no-default-features", "--features", list]),
        };
        if !command.status()?.success() {
            return Err(format!("{example} does not build").into());
        }
        let file = format!("release/examples/{example}{}", env::consts::EXE_SUFFIX);
        copy_whole(&target.join(file), to)
    }
}

fn commit(root: &Path, revision: &str) -> Outcome<String> {
    git(
        root,
        &["rev-parse", "--verify", &format!("{revision}^{{commit}}")],
    )
}

/// The folder that all worktrees of the repository around `folder` share.
fn repository(folder: &Path) -> Outcome<PathBuf> {
    let path = git(folder, &["rev-parse", "--git-common-dir"])?;
    Ok(fs::canonicalize(folder.join(path))?)
}

/// Copies a program so that `to` never holds a part of it: it is kept for as long as it exists.
fn copy_whole(from: &Path, to: &Path) -> Outcome {
    let mut part = to.as_os_str().to_owned();
    part.push(".part");
    fs::copy(from, &part)?;
    Ok(fs::rename(&part, to)?)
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
