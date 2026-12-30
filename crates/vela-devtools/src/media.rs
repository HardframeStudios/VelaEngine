//! A single bounded, on-demand stream. Producers enqueue deferred readbacks;
//! only the requesting client waits for pixels or runs an encoder.
use crate::{Frame, Hub, Image, WakeSignal};
pub use anyhow;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    time::Duration,
};
use vela_time::Instant;

pub const QUEUE: usize = 4;
/// Default single-frame pixel cap (36 MP — covers 4K/5K/6K Retina displays).
/// Frames exceeding the active cap are automatically box-downscaled instead of failing.
pub const MAX_PIXELS: usize = 36 * 1024 * 1024;
/// Default tiled comic pixel cap (64 MP). Larger strips automatically box-downscale panels.
pub const MAX_COMIC_PIXELS: usize = 64 * 1024 * 1024;
pub type Readback = Box<dyn FnOnce() -> Result<Arc<Frame>> + Send>;

pub struct Media {
    pub live: AtomicBool,
    pub active: AtomicBool,
    pub max_pixels: AtomicUsize,
    pub comic_max_pixels: AtomicUsize,
    pub request: Mutex<Option<Request>>,
    pub wake: Arc<WakeSignal>,
}

impl Default for Media {
    fn default() -> Self {
        Self::with_wake(Arc::default())
    }
}

impl Media {
    pub fn with_wake(wake: Arc<WakeSignal>) -> Self {
        Self {
            live: AtomicBool::new(false),
            active: AtomicBool::new(false),
            max_pixels: AtomicUsize::new(MAX_PIXELS),
            comic_max_pixels: AtomicUsize::new(MAX_COMIC_PIXELS),
            request: Mutex::new(None),
            wake,
        }
    }
}

/// Safe integer box-downscale by factor `scale >= 2` (respects `#![forbid(unsafe_code)]`).
pub fn downscale_rgb_box(rgb: &[u8], width: u32, height: u32, scale: u32) -> (u32, u32, Vec<u8>) {
    if scale <= 1 {
        return (width, height, rgb.to_vec());
    }
    let s = scale as usize;
    let sw = width as usize;
    let sh = height as usize;
    let dw = (sw / s).max(1);
    let dh = (sh / s).max(1);
    let area = (s * s) as u32;
    let half = area / 2;
    let mut out = vec![0u8; dw * dh * 3];
    for y in 0..dh {
        for x in 0..dw {
            let (mut r, mut g, mut b) = (0u32, 0u32, 0u32);
            for ky in 0..s {
                let row = ((y * s + ky).min(sh - 1)) * sw * 3;
                for kx in 0..s {
                    let o = row + ((x * s + kx).min(sw - 1)) * 3;
                    r += u32::from(rgb[o]);
                    g += u32::from(rgb[o + 1]);
                    b += u32::from(rgb[o + 2]);
                }
            }
            let d = (y * dw + x) * 3;
            out[d] = ((r + half) / area) as u8;
            out[d + 1] = ((g + half) / area) as u8;
            out[d + 2] = ((b + half) / area) as u8;
        }
    }
    (dw as u32, dh as u32, out)
}
pub struct Request {
    pub sender: Option<mpsc::SyncSender<Readback>>,
    pub remaining: usize,
    pub skip: usize,
    pub until_next: usize,
}
pub struct Stream<'a> {
    pub media: &'a Media,
    pub receiver: mpsc::Receiver<Readback>,
    pub deadline: Instant,
}
impl Media {
    pub fn subscribe(&self, count: usize, skip: usize) -> Result<Stream<'_>> {
        ensure!(
            (1..=600).contains(&count) && skip <= 120,
            "invalid frame count or skip"
        );
        let mut slot = self.request.lock().unwrap_or_else(|e| e.into_inner());
        ensure!(slot.is_none(), "another capture is in progress");
        let (sender, receiver) = mpsc::sync_channel(QUEUE);
        *slot = Some(Request {
            sender: Some(sender),
            remaining: count,
            skip,
            until_next: 0,
        });
        self.active.store(true, Ordering::Release);
        drop(slot);
        self.wake.notify();
        Ok(Stream {
            media: self,
            receiver,
            deadline: Instant::now() + Duration::from_secs(30),
        })
    }

    /// A native presentation hook takes precedence over sparse history publications.
    pub fn present(&self, prepare: impl FnOnce() -> Readback) {
        if !self.live.load(Ordering::Relaxed) {
            self.live.store(true, Ordering::Release);
        }
        self.offer(prepare);
    }

    /// Call once per rendered frame. `prepare` is never called for skipped frames.
    pub fn offer(&self, prepare: impl FnOnce() -> Readback) {
        if !self.active.load(Ordering::Acquire) {
            return;
        }
        let mut slot = self.request.lock().unwrap_or_else(|e| e.into_inner());
        let Some(request) = slot.as_mut() else { return };
        if request.remaining == 0 {
            return;
        }
        if request.until_next > 0 {
            request.until_next -= 1;
            return;
        }
        request.until_next = request.skip;
        request.remaining -= 1;
        if request
            .sender
            .as_ref()
            .is_some_and(|tx| tx.try_send(prepare()).is_err())
        {
            // Never silently change the sampling interval if encoding falls behind.
            request.sender = None;
            request.remaining = 0;
            self.active.store(false, Ordering::Release);
        } else if request.remaining == 0 {
            self.active.store(false, Ordering::Release);
        }
    }
}
impl Stream<'_> {
    /// Waits until the host draws. A browser runs both on one thread, so there this takes
    /// what has already arrived and is an error when nothing has.
    pub fn next_frame(&mut self) -> Result<Arc<Frame>> {
        let timeout = self
            .deadline
            .saturating_duration_since(Instant::now())
            .min(Duration::from_secs(5));
        ensure!(!timeout.is_zero(), "capture exceeded 30 seconds");
        #[cfg(not(target_arch = "wasm32"))]
        let read = self.receiver.recv_timeout(timeout);
        #[cfg(target_arch = "wasm32")]
        let read = self.receiver.try_recv().map_err(|e| match e {
            mpsc::TryRecvError::Empty => mpsc::RecvTimeoutError::Timeout,
            mpsc::TryRecvError::Disconnected => mpsc::RecvTimeoutError::Disconnected,
        });
        let read = read.map_err(|e| match e {
            mpsc::RecvTimeoutError::Timeout => {
                anyhow::anyhow!("capture timed out; check that the host is drawing")
            }
            mpsc::RecvTimeoutError::Disconnected => {
                anyhow::anyhow!("capture queue full; increase skip")
            }
        })?;
        read()
    }
}
impl Drop for Stream<'_> {
    fn drop(&mut self) {
        let mut slot = self.media.request.lock().unwrap_or_else(|e| e.into_inner());
        *slot = None;
        self.media.active.store(false, Ordering::Release);
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Comic {
    pub frames: usize,
    pub columns: usize,
    #[serde(default)]
    pub skip: usize,
    pub capture: Option<u64>,
}
impl Hub {
    /// `capture` selects the first retained snapshot. Otherwise sample future draws,
    /// which a browser cannot wait for.
    pub fn comic(&self, spec: Comic) -> Result<Arc<[u8]>> {
        let Comic {
            frames,
            columns,
            skip,
            capture,
        } = spec;
        ensure!(
            (1..=32).contains(&frames)
                && (1..=frames).contains(&columns)
                && skip <= 120
                && capture != Some(0),
            "expected 1..32 frames, 1..frames columns, 0..120 skipped frames and positive capture IDs"
        );
        let mut stream = if capture.is_none() {
            Some(self.media.subscribe(frames, skip)?)
        } else {
            None
        };
        let mut panel = |i: usize| -> Result<Arc<Frame>> {
            match &mut stream {
                Some(s) => s.next_frame(),
                None => self.frame(Some(
                    capture
                        .and_then(|id| id.checked_add((i * (skip + 1)) as u64))
                        .context("capture overflow")?,
                )),
            }
        };
        let first = panel(0)?;
        let image = first
            .image
            .as_ref()
            .context("host did not capture pixels")?;
        let rows = frames.div_ceil(columns) as u32;
        let limit = self.media.comic_max_pixels.load(Ordering::Relaxed).max(1) as u64;
        let mut scale = 1u32;
        loop {
            let pw = (image.width / scale).max(1);
            let ph = (image.height / scale).max(1);
            let total = u64::from(pw)
                .saturating_mul(columns as u64)
                .saturating_mul(u64::from(ph))
                .saturating_mul(u64::from(rows));
            if total <= limit || scale >= 16 {
                break;
            }
            scale += 1;
        }
        let panel_w = (image.width / scale).max(1);
        let panel_h = (image.height / scale).max(1);
        let width = panel_w
            .checked_mul(columns as u32)
            .context("comic width overflow")?;
        let height = panel_h.checked_mul(rows).context("comic height overflow")?;
        let stride = width as usize * 3;
        let tile = panel_w as usize * 3;
        let mut rgb = vec![0; stride * height as usize];
        for i in 0..frames {
            let frame = if i == 0 { first.clone() } else { panel(i)? };
            let src = frame
                .image
                .as_ref()
                .context("host did not capture pixels")?;
            ensure!(
                (src.width, src.height) == (image.width, image.height),
                "frame size changed during capture"
            );
            let scaled;
            let pixels: &[u8] = if scale > 1 {
                let (_, _, buf) = downscale_rgb_box(&src.rgb, src.width, src.height, scale);
                scaled = buf;
                &scaled
            } else {
                &src.rgb
            };
            let start = i / columns * stride * panel_h as usize + i % columns * tile;
            for (dst, row) in rgb[start..]
                .chunks_mut(stride)
                .zip(pixels.chunks_exact(tile))
            {
                dst[..tile].copy_from_slice(row);
            }
        }
        Image::new(width, height, rgb)?.encode().map_err(Into::into)
    }
}
