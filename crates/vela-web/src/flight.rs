//! Limits frames on their way to the graphics card when it falls behind.
//!
//! A browser hands a page animation frames evenly even while its GPU process is seconds
//! behind. Submitting every frame keeps the queue full and the picture behind the hand.
//! Tracking submitted frames with `on_submitted_work_done` lets the host skip drawing
//! once the oldest unfinished frame is already late, while still letting a probe frame
//! through if the device stops answering.
use crate::dom;
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};
use vela::gpu::wgpu as w;

/// How old the oldest unfinished frame must be, in milliseconds, before the host waits.
/// Keeps fast screens and unthrottled loops at full rate when the card is not behind.
pub const FRAME_LAG_MS: f64 = 45.0;

/// Per-frame lag budget for small limits (1 or 2), capped by [`FRAME_LAG_MS`].
pub const FRAME_STEP_MS: f64 = 15.0;

/// Without an answer for this many milliseconds, one probe frame goes every such interval
/// so a lost device is still noticed.
pub const FRAME_STUCK_MS: f64 = 1_000.0;

/// Without an answer for this many milliseconds, the host stops waiting until an answer
/// arrives again.
pub const FRAME_SILENT_MS: f64 = 10_000.0;

/// How often to send a probe callback while the card is silent, in milliseconds.
pub const FRAME_SILENT_PROBE_MS: f64 = 100.0;

/// Upper bound on stored submission timestamps so a permanently silent device never grows
/// memory without bound.
pub const MAX_TIMESTAMPS: usize = 256;

/// Pure state of frames in flight for one device.
#[derive(Debug)]
pub struct FlightCore {
    pub sent: u64,
    pub drawn: u64,
    pub heard_ms: f64,
    pub went_ms: f64,
    pub last_sent_ms: f64,
    pub times: VecDeque<(u64, f64)>,
}

impl Default for FlightCore {
    fn default() -> Self {
        Self::new()
    }
}

impl FlightCore {
    pub fn new() -> Self {
        Self {
            sent: 0,
            drawn: 0,
            heard_ms: 0.0,
            went_ms: 0.0,
            last_sent_ms: 0.0,
            times: VecDeque::with_capacity(16),
        }
    }

    /// Number of submitted frames whose GPU work has not yet finished.
    pub fn pending(&self) -> u64 {
        self.sent.saturating_sub(self.drawn)
    }

    /// Whether the next frame should be skipped until the graphics card catches up.
    pub fn should_wait(&mut self, limit: Option<u32>, now_ms: f64) -> bool {
        let Some(limit) = limit.filter(|&n| n > 0) else {
            return false;
        };
        if self.pending() < u64::from(limit) {
            return false;
        }
        let first_ms = self
            .times
            .front()
            .map_or(self.last_sent_ms, |&(_, sent_ms)| sent_ms);
        let lag_ms = (f64::from(limit) * FRAME_STEP_MS).min(FRAME_LAG_MS);
        if now_ms - first_ms < lag_ms {
            return false;
        }
        let since_heard = now_ms - self.heard_ms;
        if since_heard >= FRAME_SILENT_MS {
            return false;
        }
        if since_heard < FRAME_STUCK_MS || now_ms - self.went_ms < FRAME_STUCK_MS {
            return true;
        }
        self.went_ms = now_ms;
        false
    }

    /// Record a submitted frame and return its sequence number if a completion callback
    /// should be attached. Returns `None` when disabled or throttled during long silence.
    pub fn begin(&mut self, limit: Option<u32>, now_ms: f64) -> Option<u64> {
        if limit.is_none_or(|n| n == 0) {
            return None;
        }
        if self.sent > self.drawn
            && now_ms - self.heard_ms >= FRAME_SILENT_MS
            && now_ms - self.went_ms < FRAME_SILENT_PROBE_MS
        {
            return None;
        }
        if self.sent == self.drawn {
            self.heard_ms = now_ms;
            self.went_ms = now_ms - FRAME_STUCK_MS;
        } else if now_ms - self.heard_ms >= FRAME_SILENT_MS {
            self.went_ms = now_ms;
        }
        self.sent += 1;
        self.last_sent_ms = now_ms;
        if self.times.len() < MAX_TIMESTAMPS {
            self.times.push_back((self.sent, now_ms));
        }
        Some(self.sent)
    }

    /// Mark frame `number` (and every earlier frame on the same queue) as finished.
    pub fn complete(&mut self, number: u64, now_ms: f64) {
        self.drawn = self.drawn.max(number);
        self.heard_ms = now_ms;
        while self.times.front().is_some_and(|&(n, _)| n <= number) {
            self.times.pop_front();
        }
    }
}

/// Tracks unfinished frames on one WebGPU queue. Replaced on device restore so late
/// callbacks from a lost device cannot affect the new one.
#[derive(Clone, Default)]
pub struct Flight {
    pub core: Arc<Mutex<FlightCore>>,
}

impl Flight {
    pub fn new() -> Self {
        Self {
            core: Arc::new(Mutex::new(FlightCore::new())),
        }
    }

    pub fn should_wait(&self, limit: Option<u32>, now_ms: f64) -> bool {
        if limit.is_none_or(|n| n == 0) {
            return false;
        }
        self.core
            .lock()
            .is_ok_and(|mut core| core.should_wait(limit, now_ms))
    }

    pub fn record(&self, queue: &w::Queue, limit: Option<u32>) {
        if limit.is_none_or(|n| n == 0) {
            return;
        }
        let now_ms = dom::now();
        let number = self
            .core
            .lock()
            .ok()
            .and_then(|mut core| core.begin(limit, now_ms));
        let Some(number) = number else {
            return;
        };
        let core = Arc::clone(&self.core);
        queue.on_submitted_work_done(move || {
            if let Ok(mut core) = core.lock() {
                core.complete(number, dom::now());
            }
        });
    }
}
