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
#[cfg(all(feature = "web", not(target_arch = "wasm32")))]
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
        atomic::{AtomicU64, AtomicUsize, Ordering},
        mpsc,
    },
    time::Duration,
};
use vela_time::Instant;

/// How long the host may take to acknowledge a command.
pub const COMMAND_TIMEOUT: Duration = Duration::from_secs(3);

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

/// Callback invoked when new remote/in-process inspector demand arrives (HTTP, MCP,
/// screenshot/comic/video subscription, or queued command) so a parked event loop can wake.
pub type WakeCallback = Arc<dyn Fn() + Send + Sync>;

/// Shared wake signal installed by a host event loop (e.g. `winit::event_loop::EventLoopProxy`).
#[derive(Default)]
pub struct WakeSignal {
    pub hook: RwLock<Option<WakeCallback>>,
}

impl WakeSignal {
    pub fn set(&self, hook: Option<WakeCallback>) {
        *self.hook.write().unwrap_or_else(|e| e.into_inner()) = hook;
    }

    pub fn notify(&self) {
        let cb = self.hook.read().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(cb) = cb {
            cb();
        }
    }
}

#[derive(Clone)]
pub struct Hub {
    #[cfg(feature = "capture")]
    pub media: Arc<media::Media>,
    pub history: Arc<RwLock<History>>,
    pub commands: mpsc::SyncSender<Request>,
    pub pending_commands: Arc<AtomicUsize>,
    pub watch: Arc<Audience>,
    pub wake: Arc<WakeSignal>,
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
    pub wake: Arc<WakeSignal>,
}
impl Default for Audience {
    fn default() -> Self {
        Self::with_wake(Arc::default())
    }
}
impl Audience {
    /// How long a host keeps capturing after the latest request.
    pub const WINDOW: Duration = Duration::from_secs(2);
    pub fn with_wake(wake: Arc<WakeSignal>) -> Self {
        Self {
            epoch: Instant::now(),
            last_request: AtomicU64::new(0),
            wake,
        }
    }
    pub fn touch(&self) {
        let now = self.epoch.elapsed().as_millis() as u64 + 1;
        self.last_request.store(now, Ordering::Relaxed);
        self.wake.notify();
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

/// Dropped after the receiver, including when a caller moves the hub out of a recorder.
pub struct CommandDrain(pub Arc<AtomicUsize>);

impl Drop for CommandDrain {
    fn drop(&mut self) {
        self.0.store(0, Ordering::Release);
    }
}

pub struct Recorder {
    pub hub: Hub,
    pub commands: mpsc::Receiver<Request>,
    pub drain: CommandDrain,
    pub sequence: u64,
    pub last_publish: Option<Instant>,
}
impl Recorder {
    pub fn new(capacity: usize) -> Self {
        let (tx, rx) = mpsc::sync_channel(16);
        let wake = Arc::new(WakeSignal::default());
        let pending_commands = Arc::new(AtomicUsize::new(0));
        Self {
            hub: Hub {
                #[cfg(feature = "capture")]
                media: Arc::new(media::Media::with_wake(wake.clone())),
                history: Arc::new(RwLock::new(History {
                    capacity: capacity.max(1),
                    paused: false,
                    selection: None,
                    frames: VecDeque::new(),
                    published: None,
                })),
                commands: tx,
                pending_commands: pending_commands.clone(),
                watch: Arc::new(Audience::with_wake(wake.clone())),
                wake,
                custom_commands: Arc::new(RwLock::new(Vec::new())),
            },
            commands: rx,
            drain: CommandDrain(pending_commands),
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
        while let Ok(request) = self.commands.try_recv() {
            self.hub.finish_command();
            if request.deadline > Instant::now() {
                return Some(request);
            }
        }
        None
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
    /// host, or one that has not published at all, is not waited for. Blocks, so a
    /// browser, where the host and its client share one thread, does not have it.
    #[cfg(not(target_arch = "wasm32"))]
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
        #[cfg(all(feature = "capture", not(target_arch = "wasm32")))]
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
    /// Install a wake hook invoked whenever new inspector demand arrives (HTTP/MCP touch,
    /// queued command, or media capture subscription).
    pub fn set_wake_hook(&self, hook: impl Fn() + Send + Sync + 'static) {
        self.wake.set(Some(Arc::new(hook)));
    }

    /// Remove any installed wake hook.
    pub fn clear_wake_hook(&self) {
        self.wake.set(None);
    }

    /// Whether at least one command is currently queued for the host to drain.
    pub fn has_pending_commands(&self) -> bool {
        self.pending_commands.load(Ordering::Acquire) > 0
    }

    /// Whether a capture subscription or queued command currently needs a host tick.
    pub fn has_active_demand(&self) -> bool {
        #[cfg(feature = "capture")]
        if self.media.active.load(Ordering::Acquire) {
            return true;
        }
        self.has_pending_commands()
    }

    /// Also tolerate requests sent directly through the public channel or a concurrent close.
    pub fn finish_command(&self) {
        let _ = self
            .pending_commands
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1));
    }

    /// Queue a command for the host and return at once. Only the host can acknowledge a
    /// mutation: its reply arrives after it handled the command, or never if it was late.
    pub fn submit(&self, command: Command) -> anyhow::Result<mpsc::Receiver<Reply>> {
        let (tx, rx) = mpsc::sync_channel(1);
        // The host can drain a request as soon as try_send publishes it.
        self.pending_commands.fetch_add(1, Ordering::Release);
        self.commands
            .try_send(Request {
                command,
                deadline: Instant::now() + COMMAND_TIMEOUT,
                reply: tx,
            })
            .map_err(|e| {
                match e {
                    mpsc::TrySendError::Full(_) => self.finish_command(),
                    mpsc::TrySendError::Disconnected(_) => {
                        self.pending_commands.store(0, Ordering::Release);
                    }
                }
                anyhow!("{e}")
            })?;
        self.wake.notify();
        Ok(rx)
    }
    /// [`Hub::submit`] and wait for the reply, from a client thread. A browser runs the
    /// host and its client on one thread, so there this queues nothing and is an error.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn send(&self, command: Command) -> Reply {
        self.submit(command)?
            .recv_timeout(COMMAND_TIMEOUT)
            .context("host did not acknowledge command")?
    }
    /// A browser runs the host and its client on one thread, so waiting is an error.
    #[cfg(target_arch = "wasm32")]
    pub fn send(&self, _: Command) -> Reply {
        Err(anyhow!(
            "a browser cannot wait for its host: use Hub::submit"
        ))
    }
}
