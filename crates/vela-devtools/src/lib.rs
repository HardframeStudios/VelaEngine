//! Bounded flight recorder. Only owned snapshots cross the host thread boundary.
//! Consumers use the same query and command surface in process, over HTTP and via MCP.
#![forbid(unsafe_code)]

#[cfg(feature = "devtools")]
pub mod mcp;
#[cfg(feature = "capture")]
pub mod media;
pub mod model;
pub mod query;
#[cfg(feature = "video")]
pub mod video;
#[cfg(feature = "web")]
pub mod web;
pub use model::*;
pub use query::*;
pub use serde_json;
pub use serde_json::{Value, json};

use anyhow::{Context, anyhow};
use std::{
    collections::VecDeque,
    sync::{
        Arc, RwLock,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

pub type Reply = anyhow::Result<Value>;
pub use anyhow::Error;

pub struct History {
    pub capacity: usize,
    pub paused: bool,
    /// Native selection for the displayed capture, cleared on the next publication.
    pub selection: Option<Value>,
    pub frames: VecDeque<Arc<Frame>>,
    /// When the newest frame arrived.
    pub published: Option<Instant>,
}

/// Schema describing an application-registered custom command exposed over MCP & HTTP.
#[derive(Clone, Debug)]
pub struct CustomCommandSpec {
    pub name: String,
    pub description: String,
    /// JSON Schema object for the command's arguments (`{"type":"object","properties":{...}}`).
    pub input_schema: Value,
    pub read_only: bool,
}

#[derive(Clone)]
pub struct Hub {
    #[cfg(feature = "capture")]
    pub media: Arc<media::Media>,
    pub history: Arc<RwLock<History>>,
    pub commands: mpsc::SyncSender<Request>,
    pub watch: Arc<Audience>,
    pub custom_commands: Arc<RwLock<Vec<CustomCommandSpec>>>,
}

/// When a remote client last asked for anything. A host nobody watches can
/// skip its periodic captures: walking a large scene several times a second
/// costs whole frames. The first request after a quiet spell makes it capture
/// on its next frame, and [`Hub::await_fresh`] holds the reply for that frame.
pub struct Audience {
    pub epoch: Instant,
    /// Milliseconds after `epoch` of the latest request, plus one. Zero before the first.
    pub last_request: AtomicU64,
}
impl Default for Audience {
    fn default() -> Self {
        Self {
            epoch: Instant::now(),
            last_request: AtomicU64::new(0),
        }
    }
}
impl Audience {
    /// How long a host keeps capturing after the latest request.
    pub const WINDOW: Duration = Duration::from_secs(2);
    pub fn touch(&self) {
        let now = self.epoch.elapsed().as_millis() as u64 + 1;
        self.last_request.store(now, Ordering::Relaxed);
    }
    /// Whether a client asked for something within [`Self::WINDOW`].
    pub fn watched(&self) -> bool {
        self.last_request
            .load(Ordering::Relaxed)
            .checked_sub(1)
            .is_some_and(|at| {
                self.epoch
                    .elapsed()
                    .saturating_sub(Duration::from_millis(at))
                    <= Self::WINDOW
            })
    }
}

pub struct Request {
    pub command: Command,
    pub deadline: Instant,
    pub reply: mpsc::SyncSender<Reply>,
}

pub struct Recorder {
    pub hub: Hub,
    pub commands: mpsc::Receiver<Request>,
    pub sequence: u64,
    pub last_publish: Option<Instant>,
}
impl Recorder {
    pub fn new(capacity: usize) -> Self {
        let (tx, rx) = mpsc::sync_channel(16);
        Self {
            hub: Hub {
                #[cfg(feature = "capture")]
                media: Arc::default(),
                history: Arc::new(RwLock::new(History {
                    capacity: capacity.max(1),
                    paused: false,
                    selection: None,
                    frames: VecDeque::new(),
                    published: None,
                })),
                commands: tx,
                watch: Arc::default(),
                custom_commands: Arc::new(RwLock::new(Vec::new())),
            },
            commands: rx,
            sequence: 0,
            last_publish: None,
        }
    }
    /// Replacing a paused pose still gets a distinct, immutable capture ID.
    pub fn publish(&mut self, mut frame: Frame, paused: bool) -> u64 {
        self.sequence += 1;
        frame.sample.capture = self.sequence;
        let now = Instant::now();
        if frame.sample.wall_ms == 0.0
            && let Some(prev) = self.last_publish
        {
            frame.sample.wall_ms = now.duration_since(prev).as_secs_f64() * 1000.0;
        }
        self.last_publish = Some(now);
        let frame = Arc::new(frame);
        #[cfg(feature = "capture")]
        if frame.image.is_some() && !self.hub.media.live.load(Ordering::Relaxed) {
            self.hub.media.offer(|| {
                let frame = frame.clone();
                Box::new(move || Ok(frame))
            });
        }
        let mut history = self.hub.history.write().unwrap_or_else(|e| e.into_inner());
        history.paused = paused;
        history.selection = None;
        let retired = if history.frames.len() >= history.capacity {
            history.frames.pop_front()
        } else {
            None
        };
        history.frames.push_back(frame);
        history.published = Some(Instant::now());
        drop(history);
        drop(retired);
        self.sequence
    }
    pub fn set_paused(&self, paused: bool) {
        self.hub
            .history
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .paused = paused;
    }
    /// Do not apply requests left in the queue by a timed-out caller.
    pub fn pending(&self) -> Option<Request> {
        self.commands
            .try_iter()
            .find(|r| r.deadline > Instant::now())
    }
}
impl Hub {
    /// Register an application-defined command so MCP (`tools/list`, `tools/call`)
    /// and HTTP (`POST /api/command` or `POST /api/<name>`) can invoke it on the host.
    pub fn register_command(&self, spec: CustomCommandSpec) {
        let mut list = self
            .custom_commands
            .write()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = list.iter_mut().find(|c| c.name == spec.name) {
            *existing = spec;
        } else {
            list.push(spec);
        }
    }

    pub fn has_custom_command(&self, name: &str) -> bool {
        self.custom_commands
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|c| c.name == name)
    }

    /// Give a running host up to `patience` to publish a capture younger than
    /// `max_age`. Called for a remote request after [`Audience::touch`]; a paused
    /// host, or one that has not published at all, is not waited for.
    pub fn await_fresh(&self, max_age: Duration, patience: Duration) {
        let deadline = Instant::now() + patience;
        loop {
            let stale = {
                let history = self.history.read().unwrap_or_else(|e| e.into_inner());
                !history.paused && history.published.is_some_and(|at| at.elapsed() > max_age)
            };
            if !stale || Instant::now() >= deadline {
                return;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    pub fn frame(&self, capture: Option<u64>) -> anyhow::Result<Arc<Frame>> {
        let history = self.history.read().unwrap_or_else(|e| e.into_inner());
        match capture {
            None => history.frames.back().cloned().context("no captures yet"),
            Some(id) => history
                .frames
                .iter()
                .rev()
                .find(|f| f.sample.capture == id)
                .cloned()
                .ok_or_else(|| anyhow!("capture {id} not retained")),
        }
    }
    pub fn screenshot(&self, capture: Option<u64>) -> anyhow::Result<Arc<[u8]>> {
        let frame = self.frame(capture);
        // The listener can accept a request before the first presentation. In
        // that case arm the stream now rather than returning "no captures yet".
        #[cfg(feature = "capture")]
        let frame =
            if capture.is_none() && (self.media.live.load(Ordering::Acquire) || frame.is_err()) {
                self.media.subscribe(1, 0)?.next_frame()
            } else {
                frame
            };
        let frame = frame?;
        frame
            .image
            .as_ref()
            .context("host did not capture pixels")?
            .png()
            .map_err(Error::msg)
    }
    /// Called from a client thread. Only the host can acknowledge a mutation.
    pub fn send(&self, command: Command) -> Reply {
        let (tx, rx) = mpsc::sync_channel(1);
        let timeout = Duration::from_secs(3);
        self.commands
            .try_send(Request {
                command,
                deadline: Instant::now() + timeout,
                reply: tx,
            })
            .map_err(|e| anyhow!("{e}"))?;
        rx.recv_timeout(timeout)
            .context("host did not acknowledge command")?
    }
}
