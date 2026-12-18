//! Frame pacing for `winit` window loops.
//!
//! `Window::request_redraw` is paced by the display on some platforms whatever the
//! surface's present mode says: a Wayland compositor answers it with one frame callback
//! per refresh, so a loop that redraws from `RedrawRequested` renders 60 frames a second
//! on a 60 Hz panel even with `PresentMode::Mailbox`. [`FramePacer`] keeps that path for
//! vsync and draws from `about_to_wait` with [`ControlFlow::Poll`] otherwise, which no
//! compositor throttles. A hidden window falls back to waiting, so it does not spin.
//!
//! ```ignore
//! fn about_to_wait(&mut self, events: &ActiveEventLoop) {
//!     if self.pacer.about_to_wait(events, self.vsync) {
//!         self.draw(events); // ends with `self.pacer.presented(&self.window, self.vsync)`
//!     }
//! }
//! fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
//!     self.pacer.window_event(&event);
//!     if let WindowEvent::RedrawRequested = event {
//!         self.draw(events);
//!     }
//! }
//! ```

use winit::{
    event::WindowEvent,
    event_loop::{ActiveEventLoop, ControlFlow},
    window::Window,
};

/// Chooses between display-paced and free-running redraws for one window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FramePacer {
    /// The window has no visible surface: the compositor reported it occluded, or the
    /// swapchain had no image to give. Cleared by the next `RedrawRequested`.
    pub hidden: bool,
}

impl FramePacer {
    pub const fn new() -> Self {
        Self { hidden: false }
    }

    /// Frames are drawn from `about_to_wait` as fast as the device presents them.
    pub const fn free_running(&self, vsync: bool) -> bool {
        vela_time::FramePacing {
            hidden: self.hidden,
        }
        .free_running(vsync)
    }

    /// Track visibility. Call with every window event, before drawing on `RedrawRequested`.
    pub fn window_event(&mut self, event: &WindowEvent) {
        match event {
            WindowEvent::Occluded(hidden) => self.hidden = *hidden,
            WindowEvent::RedrawRequested => self.hidden = false,
            _ => {}
        }
    }

    /// Call from `ApplicationHandler::about_to_wait`. Sets the loop's control flow and
    /// returns `true` when the caller should draw a frame now.
    pub fn about_to_wait(&self, events: &ActiveEventLoop, vsync: bool) -> bool {
        let free = self.free_running(vsync) && !events.exiting();
        events.set_control_flow(if free {
            ControlFlow::Poll
        } else {
            ControlFlow::Wait
        });
        free
    }

    /// Call after presenting a frame: asks the display for the next one when it paces the loop.
    pub fn presented(&self, window: &Window, vsync: bool) {
        if !self.free_running(vsync) {
            window.request_redraw();
        }
    }

    /// Call when the surface returned `Timeout` or `Occluded`: wait for the display
    /// instead of polling a surface that has nothing to draw into.
    pub fn starved(&mut self, window: &Window) {
        self.hidden = true;
        window.request_redraw();
    }
}
