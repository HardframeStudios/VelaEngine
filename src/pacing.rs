//! Frame pacing for `winit` window loops.
//!
//! `Window::request_redraw` is paced by the display on some platforms whatever the
//! surface's present mode says: a Wayland compositor answers it with one frame callback
//! per refresh, so a loop that redraws from `RedrawRequested` renders 60 frames a second
//! on a 60 Hz panel even with `PresentMode::Mailbox`. [`FramePacer`] keeps that path for
//! vsync and draws from `about_to_wait` with [`ControlFlow::Poll`] otherwise, which no
//! compositor throttles. An occluded or minimized window parks on [`ControlFlow::Wait`]
//! (0% CPU) instead of spinning.

use crate::winit::{
    event::WindowEvent,
    event_loop::{ActiveEventLoop, ControlFlow},
    window::Window,
};
use std::time::{Duration, Instant};

/// Chooses between display-paced and free-running redraws for one window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FramePacer {
    /// The window has no visible surface: the compositor reported it occluded, minimized, or the
    /// swapchain had no image to give. Cleared when visible again.
    pub hidden: bool,
    /// True while the window is explicitly occluded (`WindowEvent::Occluded(true)`) or minimized
    /// to zero extent. Prevents spurious `RedrawRequested` / `Outdated` events from spinning CPU.
    pub occluded: bool,
    /// When transiently starved or pumping a bounded `frame_limit` while hidden, wake at most once
    /// per 16 ms (~60 Hz) via `WaitUntil` instead of spinning `request_redraw()`.
    pub retry_at: Option<Instant>,
}

impl FramePacer {
    /// Backoff interval when the swapchain reports transient `Timeout` or bounded occluded runs.
    pub const STARVED_BACKOFF: Duration = Duration::from_millis(16);

    pub const fn new() -> Self {
        Self {
            hidden: false,
            occluded: false,
            retry_at: None,
        }
    }

    /// Frames are drawn from `about_to_wait` as fast as the device presents them.
    pub const fn free_running(&self, vsync: bool) -> bool {
        vela_time::FramePacing {
            hidden: self.hidden || self.occluded,
        }
        .free_running(vsync)
    }

    /// Park the event loop cleanly on [`ControlFlow::Wait`] (0% CPU) until the OS wakes it
    /// (for example via `WindowEvent::Occluded(false)`, `Resized`, or input).
    pub fn park(&mut self) {
        self.hidden = true;
        self.retry_at = None;
    }

    /// Track visibility. Call with every window event, before drawing on `RedrawRequested`.
    pub fn window_event(&mut self, event: &WindowEvent) {
        match event {
            WindowEvent::Occluded(hidden) => {
                self.occluded = *hidden;
                self.hidden = *hidden;
                self.retry_at = None;
            }
            WindowEvent::Resized(size) => {
                if size.width == 0 || size.height == 0 {
                    self.park();
                } else if !self.occluded {
                    self.hidden = false;
                    self.retry_at = None;
                }
            }
            WindowEvent::RedrawRequested if !self.occluded => {
                self.hidden = false;
                self.retry_at = None;
            }
            _ => {}
        }
    }

    /// Call from `ApplicationHandler::about_to_wait`. Sets the loop's control flow and
    /// returns `true` when the caller should draw a frame now.
    ///
    /// Prefer [`Self::about_to_wait_mut`] so expired backoff deadlines advance automatically even
    /// if the caller's draw step returns early.
    pub fn about_to_wait(&self, events: &ActiveEventLoop, vsync: bool) -> bool {
        if events.exiting() {
            events.set_control_flow(ControlFlow::Wait);
            return false;
        }
        if self.free_running(vsync) {
            events.set_control_flow(ControlFlow::Poll);
            return true;
        }
        if let Some(deadline) = self.retry_at {
            let now = Instant::now();
            if now >= deadline {
                events.set_control_flow(ControlFlow::WaitUntil(now + Self::STARVED_BACKOFF));
                return true;
            }
            events.set_control_flow(ControlFlow::WaitUntil(deadline));
            return false;
        }
        events.set_control_flow(ControlFlow::Wait);
        false
    }

    /// Mutable variant of [`Self::about_to_wait`] that advances `retry_at` before returning `true`,
    /// guaranteeing zero busy-spin if `draw()` returns early while occluded or minimized.
    pub fn about_to_wait_mut(&mut self, events: &ActiveEventLoop, vsync: bool) -> bool {
        if events.exiting() {
            events.set_control_flow(ControlFlow::Wait);
            return false;
        }
        if self.free_running(vsync) {
            events.set_control_flow(ControlFlow::Poll);
            return true;
        }
        if let Some(deadline) = self.retry_at {
            let now = Instant::now();
            if now >= deadline {
                let next = now + Self::STARVED_BACKOFF;
                self.retry_at = Some(next);
                events.set_control_flow(ControlFlow::WaitUntil(next));
                return true;
            }
            events.set_control_flow(ControlFlow::WaitUntil(deadline));
            return false;
        }
        events.set_control_flow(ControlFlow::Wait);
        false
    }

    /// Call after presenting a frame: asks the display for the next one when it paces the loop.
    pub fn presented(&self, window: &Window, vsync: bool) {
        if !self.free_running(vsync) && !self.occluded {
            window.request_redraw();
        }
    }

    /// Call when the surface returned a transient `Timeout` (or a finite `frame_limit` run needs
    /// to keep pumping while covered): sleep for 16 ms via `ControlFlow::WaitUntil`.
    pub fn starved(&mut self, _window: &Window) {
        self.hidden = true;
        self.retry_at = Some(Instant::now() + Self::STARVED_BACKOFF);
    }
}
