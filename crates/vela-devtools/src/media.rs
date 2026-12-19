//! A single bounded, on-demand stream. Producers enqueue deferred readbacks;
//! only the requesting client waits for pixels or runs an encoder.
use crate::{Frame, Hub, Image};
pub use anyhow;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

pub const QUEUE: usize = 4;
pub const MAX_PIXELS: usize = 9 * 1024 * 1024;
pub type Readback = Box<dyn FnOnce() -> Result<Arc<Frame>> + Send>;

#[derive(Default)]
pub struct Media {
    pub live: AtomicBool,
    pub active: AtomicBool,
    pub request: Mutex<Option<Request>>,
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
    pub fn next_frame(&mut self) -> Result<Arc<Frame>> {
        let timeout = self
            .deadline
            .saturating_duration_since(Instant::now())
            .min(Duration::from_secs(5));
        ensure!(!timeout.is_zero(), "capture exceeded 30 seconds");
        let read = self.receiver.recv_timeout(timeout).map_err(|e| match e {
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
    /// `capture` selects the first retained snapshot. Otherwise sample future draws.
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
        let width = image
            .width
            .checked_mul(columns as u32)
            .context("comic width overflow")?;
        let height = image
            .height
            .checked_mul(frames.div_ceil(columns) as u32)
            .context("comic height overflow")?;
        ensure!(
            u64::from(width) * u64::from(height) <= 32 * 1024 * 1024,
            "comic exceeds 32 megapixels; use fewer panels"
        );
        let stride = width as usize * 3;
        let tile = image.width as usize * 3;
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
            let start = i / columns * stride * image.height as usize + i % columns * tile;
            for (dst, row) in rgb[start..]
                .chunks_mut(stride)
                .zip(src.rgb.chunks_exact(tile))
            {
                dst[..tile].copy_from_slice(row);
            }
        }
        Image::new(width, height, rgb)?.encode().map_err(Into::into)
    }
}
