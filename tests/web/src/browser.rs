//! The browser under test.
use crate::Outcome;
use std::{
    env, fs,
    path::PathBuf,
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

/// Chrome's helper processes write their profile a moment longer than the browser lives.
pub const PROFILE_RELEASE: Duration = Duration::from_secs(3);

/// Headless Chrome with a profile of its own. Dropping it ends both.
pub struct Browser {
    pub process: Child,
    pub profile: PathBuf,
}

impl Browser {
    /// `flags` come on top of what every check needs.
    pub fn open(url: &str, software: bool, flags: &[&str]) -> Outcome<Self> {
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
