//! Fixed-rate, silent H.264 clips. No local paths or shell arguments from clients.
use crate::Hub;
use anyhow::{Result, ensure};
use serde::Deserialize;
#[cfg(not(target_arch = "wasm32"))]
use {
    anyhow::Context,
    std::{
        io::{Read, Write},
        process::{Command, Stdio},
    },
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Video {
    pub frames: usize,
    pub fps: usize,
    #[serde(default)]
    pub skip: usize,
}
impl Hub {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn video(&self, spec: Video) -> Result<Vec<u8>> {
        let Video { frames, fps, skip } = spec;
        ensure!((1..=120).contains(&fps), "fps must be 1..120");
        let mut stream = self.media.subscribe(frames, skip)?;
        let first = stream.next_frame()?;
        let image = first
            .image
            .as_ref()
            .context("host did not capture pixels")?;
        let (w, h) = (image.width, image.height);
        ensure!(
            image.rgb.len() <= crate::media::MAX_PIXELS * 3,
            "video frame too large"
        );
        let mut child = Command::new("ffmpeg")
            .args([
                "-nostdin",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                &format!("{w}x{h}"),
                "-framerate",
                &fps.to_string(),
                "-i",
                "pipe:0",
                "-an",
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "frag_keyframe+empty_moov+default_base_moof",
                "-f",
                "mp4",
                "pipe:1",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .context("video requires ffmpeg with libx264 on PATH")?;
        const MAX_BYTES: u64 = 32 * 1024 * 1024;
        let result = (|| -> Result<Vec<u8>> {
            let mut input = child.stdin.take().context("missing encoder input")?;
            let output = child.stdout.take().context("missing encoder output")?;
            // Drain concurrently: a full stdout pipe must not block the stdin writer.
            let reader = std::thread::Builder::new().name("vela-mp4".into()).spawn(
                move || -> Result<Vec<u8>> {
                    let mut bytes = Vec::with_capacity(256 * 1024);
                    output.take(MAX_BYTES + 1).read_to_end(&mut bytes)?;
                    ensure!(bytes.len() as u64 <= MAX_BYTES, "video exceeds 32 MiB");
                    Ok(bytes)
                },
            )?;
            input.write_all(&image.rgb)?;
            for _ in 1..frames {
                let frame = stream.next_frame()?;
                let src = frame
                    .image
                    .as_ref()
                    .context("host did not capture pixels")?;
                ensure!(
                    (src.width, src.height) == (w, h),
                    "frame size changed during recording"
                );
                input.write_all(&src.rgb)?;
            }
            drop(input);
            reader
                .join()
                .map_err(|_| anyhow::anyhow!("video reader failed"))?
        })();
        if result.is_err() {
            let _ = child.kill();
        }
        let status = child.wait()?;
        let bytes = result?;
        ensure!(
            status.success() && !bytes.is_empty(),
            "ffmpeg failed: {status}"
        );
        Ok(bytes)
    }

    #[cfg(target_arch = "wasm32")]
    pub fn video(&self, spec: Video) -> Result<Vec<u8>> {
        let Video { frames, fps, skip } = spec;
        ensure!((1..=120).contains(&fps), "fps must be 1..120");
        let _ = (frames, skip);
        anyhow::bail!("video encoding requires a native host with ffmpeg")
    }
}
