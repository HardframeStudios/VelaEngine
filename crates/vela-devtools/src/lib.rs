//! Bounded flight recorder. Only owned snapshots cross the host thread boundary.
//! Consumers use the same query and command surface in process, over HTTP and via MCP.
#![forbid(unsafe_code)]

#[cfg(feature = "devtools")]
pub mod mcp;
pub mod model;
pub mod query;
#[cfg(feature = "web")]
pub mod web;
pub use model::*;
pub use query::*;
pub use serde_json;
pub use serde_json::{Value, json};

use anyhow::{Context, anyhow};
use std::{
    collections::VecDeque,
    sync::{Arc, RwLock, mpsc},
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
}

#[derive(Clone)]
pub struct Hub {
    pub history: Arc<RwLock<History>>,
    pub commands: mpsc::SyncSender<Request>,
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
}
impl Recorder {
    pub fn new(capacity: usize) -> Self {
        let (tx, rx) = mpsc::sync_channel(16);
        Self {
            hub: Hub {
                history: Arc::new(RwLock::new(History {
                    capacity: capacity.max(1),
                    paused: false,
                    selection: None,
                    frames: VecDeque::new(),
                })),
                commands: tx,
            },
            commands: rx,
            sequence: 0,
        }
    }
    /// Replacing a paused pose still gets a distinct, immutable capture ID.
    pub fn publish(&mut self, mut frame: Frame, paused: bool) -> u64 {
        self.sequence += 1;
        frame.sample.capture = self.sequence;
        let frame = Arc::new(frame);
        let mut history = self.hub.history.write().unwrap_or_else(|e| e.into_inner());
        history.paused = paused;
        history.selection = None;
        let retired = if history.frames.len() >= history.capacity {
            history.frames.pop_front()
        } else {
            None
        };
        history.frames.push_back(frame);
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
        let frame = self.frame(capture)?;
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
