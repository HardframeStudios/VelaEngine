//! The browser under test.
use crate::{Outcome, devtools::DevTools};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

/// Chrome's helper processes write their profile a moment longer than the browser lives.
pub const PROFILE_RELEASE: Duration = Duration::from_secs(3);

/// Headless Chrome with a profile of its own. Dropping it ends both.
pub struct Browser {
    pub process: Child,
    pub profile: PathBuf,
    pub tools: Arc<DevTools>,
}

impl Browser {
    /// `flags` come on top of what every check needs. `cold` hides what the graphics driver
    /// remembers of earlier runs, where that is possible: NVIDIA on Linux.
    pub fn open(url: &str, software: bool, cold: bool, flags: &[&str]) -> Outcome<Self> {
        let profile = env::temp_dir().join(format!("vela-web-check-{}", std::process::id()));
        let binary = env::var_os("CHROME").unwrap_or_else(|| {
            if cfg!(target_os = "macos") {
                "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome".into()
            } else {
                "google-chrome".into()
            }
        });
        // Chrome speaks its protocol on descriptors 3 and 4, a shell puts the pipes there.
        let mut command = Command::new("sh");
        command
            .args(["-c", r#"exec "$0" "$@" 3<&0 4>&1 </dev/null >/dev/null"#])
            .arg(&binary)
            .arg("--remote-debugging-pipe");
        command.args(["--headless=new", "--no-first-run", "--enable-unsafe-webgpu"]);
        command.args(flags);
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
        if cfg!(target_os = "macos") {
            // A new profile would ask the person at the screen for the keychain.
            command.args(["--use-mock-keychain", "--password-store=basic"]);
        }
        if cold {
            command.env("__GL_SHADER_DISK_CACHE", "0");
        }
        let mut process = command
            .arg(format!("--user-data-dir={}", profile.display()))
            .arg(url)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|error| format!("{} did not start: {error}", binary.to_string_lossy()))?;
        let pipes = process.stdin.take().zip(process.stdout.take());
        let tools = pipes
            .ok_or_else(|| "Chrome has no pipes".into())
            .and_then(|(input, output)| DevTools::attach(input, output, url));
        match tools {
            Ok(tools) => Ok(Self {
                process,
                profile,
                tools: Arc::new(tools),
            }),
            Err(error) => {
                close(&mut process, &profile);
                Err(error)
            }
        }
    }
}

impl Drop for Browser {
    fn drop(&mut self) {
        close(&mut self.process, &self.profile);
    }
}

/// End the browser and take its profile away.
pub fn close(process: &mut Child, profile: &Path) {
    let _ = process.kill();
    let _ = process.wait();
    let deadline = Instant::now() + PROFILE_RELEASE;
    while profile.exists() && Instant::now() < deadline {
        let _ = fs::remove_dir_all(profile);
        thread::sleep(Duration::from_millis(50));
    }
}
