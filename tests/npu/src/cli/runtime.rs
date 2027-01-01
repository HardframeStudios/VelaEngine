//! Runtime provisioning for Cargo demos only, never for the engine, JSON
//! replays or Cargo builds. The archive and the
//! cached library have separate pins; don't load an unchecked file from target/.
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    env::{self, consts},
    fmt::Write,
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
    process::Command,
};
use vela_onnx::Target;

pub const VERSION: &str = "1.32.0";

/// Only consulted on a cache miss. A supplied runtime may have providers
/// that the pinned Microsoft archive doesn't ship.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Download {
    LocalOnly,
    Inference,
    NeuralEngine,
    Metal,
}

impl Download {
    pub fn for_target(target: &Target) -> Self {
        match target {
            Target::Auto | Target::Npu => Self::NeuralEngine,
            Target::Gpu => Self::Metal,
            Target::Cpu => Self::Inference,
            Target::Exact(_) => Self::LocalOnly,
        }
    }

    pub fn available(self, platform: &str) -> bool {
        match self {
            Self::LocalOnly => false,
            Self::Inference => true,
            // Only the macOS archive includes Core ML. Check for the ANE
            // before fetching it: an arm64 VM need not expose the device.
            Self::Metal => platform == "osx-arm64",
            Self::NeuralEngine => {
                platform == "osx-arm64"
                    && Command::new("/usr/sbin/ioreg")
                        .args(["-r", "-n", "ane", "-d", "1"])
                        .output()
                        .is_ok_and(|out| out.status.success() && !out.stdout.is_empty())
            }
        }
    }
}

/// Plain examples keep the per-target policy; a vendor plugin needs the general
/// ONNX Runtime archive instead of the Core ML-only build.
pub fn example_download(request: &Target, plugins: bool) -> Download {
    if plugins {
        Download::Inference
    } else {
        Download::for_target(request)
    }
}

/// Cargo places examples one directory deeper than the lab executable.
/// Share its verified runtime, including custom target directories and triples.
pub fn example_library(request: &Target, plugins: bool) -> Result<PathBuf> {
    let exe = env::current_exe()?;
    let target = exe
        .ancestors()
        .nth(3)
        .context("missing Cargo target directory")?;
    let download = if env::var_os("CARGO").is_some() {
        example_download(request, plugins)
    } else {
        Download::LocalOnly
    };
    resolve(None, &target.join("npu"), download)
}

pub fn example(request: &Target, plugins: &[(String, String)]) -> Result<vela_onnx::Runtime> {
    let plugins = super::resolve_plugins(plugins)?;
    let runtime = vela_onnx::Runtime::open(example_library(request, !plugins.is_empty())?)?;
    for (name, path) in plugins {
        runtime.env.register_ep_library(&name, &path)?;
    }
    Ok(runtime)
}

pub struct Dist {
    pub platform: &'static str,
    pub archive: &'static str,
    pub library: &'static str,
}

impl Dist {
    /// Microsoft ONNX Runtime v1.32.0 release archives, without vendor plugins.
    pub fn host() -> Result<Self> {
        let (platform, archive, library) = match (consts::OS, consts::ARCH) {
            ("macos", "aarch64") => (
                "osx-arm64",
                "8ddca23f532b9d4fbb279ba9b08dab6c0ac94fdc9aec2eb44a1db7049216c043",
                "51c5a25a3dfafd74f62f403e6e0dc7881d97c0e627c703a4d9548c5677abc8fd",
            ),
            ("linux", "x86_64") => (
                "linux-x64",
                "bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503",
                "4213d6d8c42ac4754865849cb139d31fc39127db6a326babf90bbc81a6eb52fc",
            ),
            ("linux", "aarch64") => (
                "linux-aarch64",
                "81a46251dd90da4122f4b9ceb4433f836fbc79ee1eddffca7c09033af81a1939",
                "fd1db07c49cb1ad11370ef4393a405eef959fa9622fb5b2880f85d025757e719",
            ),
            ("windows", "x86_64") => (
                "win-x64",
                "aaa1d04fcf86bd31e84b90bc0cbde80e632bd0720dcc5d8ba05c4fe45c09d127",
                "348c3d29d6995eee37e3451825eaddb7ea7400be3afda6ca2286b12bc775f042",
            ),
            ("windows", "aarch64") => (
                "win-arm64",
                "5eacf4eb3bee0cc99e280ddef563c90c561de61b1e08809fe648922326e3ce50",
                "d9db6113549a3bd1eae55dbcb96bd95ee1f35c2823f39a42972664abab6517d2",
            ),
            (os, arch) => anyhow::bail!("supply --runtime or ORT_DYLIB_PATH on {os}/{arch}"),
        };
        Ok(Self {
            platform,
            archive,
            library,
        })
    }

    pub fn install(&self, cache: &Path, download: Download) -> Result<PathBuf> {
        let name = format!("onnxruntime-{}-{VERSION}", self.platform);
        let folder = cache.join(&name);
        let file = format!("{}onnxruntime{}", consts::DLL_PREFIX, consts::DLL_SUFFIX);
        let path = folder.join(&file);
        if !path.exists() {
            ensure!(
                download.available(self.platform),
                "no suitable runtime download for {download:?}; {} missing; supply --runtime or ORT_DYLIB_PATH",
                path.display()
            );
            fs::create_dir_all(&folder)?;
            let temp = tempfile::tempdir_in(&folder)?;
            let archive = temp.path().join("download");
            let extension = if cfg!(windows) { "zip" } else { "tgz" };
            let url = format!(
                "https://github.com/microsoft/onnxruntime/releases/download/v{VERSION}/{name}.{extension}"
            );
            eprintln!("Downloading native ONNX Runtime: {url}");
            let downloaded = Command::new("curl")
                .args([
                    "--disable",
                    "-fsSL",
                    "--max-time",
                    "180",
                    "--proto",
                    "=https",
                    "-o",
                ])
                .arg(&archive)
                .arg(url)
                .status()
                .context("need curl or --runtime PATH")?;
            ensure!(
                downloaded.success(),
                "ONNX Runtime download failed; supply --runtime PATH"
            );
            verify(&archive, self.archive)?;
            // Windows ships bsdtar (including ZIP). On Linux the unversioned .so is a symlink.
            let member = if cfg!(target_os = "linux") {
                format!("{file}.{VERSION}")
            } else {
                file
            };
            let library = temp.path().join("library");
            let extracted = Command::new("tar")
                .arg("-xOf")
                .arg(&archive)
                .arg(format!("{name}/lib/{member}"))
                .stdout(File::create(&library)?)
                .status()
                .context("need tar or --runtime PATH")?;
            ensure!(extracted.success(), "failed to extract ONNX Runtime");
            verify(&library, self.library)?;
            if let Err(error) = fs::rename(library, &path)
                && !path.exists()
            {
                return Err(error.into());
            }
        }
        verify(&path, self.library)?;
        Ok(path)
    }
}

pub fn verify(path: &Path, expected: &str) -> Result<()> {
    let mut input = File::open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = [0; 32768];
    loop {
        let n = input.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
    }
    let mut checksum = String::with_capacity(64);
    for byte in hash.finalize() {
        write!(checksum, "{byte:02x}")?;
    }
    ensure!(checksum == expected, "SHA-256 mismatch: {}", path.display());
    Ok(())
}

pub fn resolve(explicit: Option<PathBuf>, cache: &Path, download: Download) -> Result<PathBuf> {
    if let Some(path) = explicit.or_else(|| env::var_os("ORT_DYLIB_PATH").map(PathBuf::from)) {
        return path
            .canonicalize()
            .with_context(|| format!("cannot open ONNX Runtime at {}", path.display()));
    }
    let bundled = env::current_exe()?.with_file_name(format!(
        "{}onnxruntime{}",
        consts::DLL_PREFIX,
        consts::DLL_SUFFIX
    ));
    if bundled.is_file() {
        return Ok(bundled);
    }
    let download = if env::var("CARGO_NET_OFFLINE").is_ok_and(|s| s == "true") {
        Download::LocalOnly
    } else {
        download
    };
    Dist::host()?.install(cache, download)
}
