//! Native presentation of the same immutable RGB capture that the debugger inspects.
use anyhow::{Context as _, Result};
use softbuffer::{Context, SoftBufferError, Surface};
use std::{
    num::NonZeroU32,
    sync::Arc,
    time::{Duration, Instant},
};
use vela::devtools::{Image, Inspector, softbuffer, winit};
use winit::{
    application::ApplicationHandler,
    dpi::{LogicalSize, PhysicalPosition, PhysicalSize},
    event::{ElementState, MouseButton, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{Key, NamedKey},
    window::{Window, WindowId},
};

pub type DisplaySurface = Surface<Arc<Window>, Arc<Window>>;

pub fn display_error(e: SoftBufferError) -> anyhow::Error {
    anyhow::anyhow!("native display: {e}")
}

/// One rectangle for both nearest-neighbor presentation and pointer mapping.
#[derive(Default)]
pub struct Viewport {
    pub left: usize,
    pub top: usize,
    pub width: usize,
    pub height: usize,
}
impl Viewport {
    pub fn fit(size: PhysicalSize<u32>, image: &Image) -> Self {
        let (w, h) = (size.width as usize, size.height as usize);
        let (iw, ih) = (image.width as usize, image.height as usize);
        let width = w.min(h * iw / ih);
        let height = h.min(w * ih / iw);
        Self {
            left: (w - width) / 2,
            top: (h - height) / 2,
            width,
            height,
        }
    }
    pub fn ndc(&self, cursor: PhysicalPosition<f64>) -> Option<[f32; 2]> {
        let x = (cursor.x - self.left as f64) / self.width as f64;
        let y = (cursor.y - self.top as f64) / self.height as f64;
        ((0.0..1.0).contains(&x) && (0.0..1.0).contains(&y))
            .then_some([(2. * x - 1.) as f32, (1. - 2. * y) as f32])
    }
    pub fn blit(&self, image: &Image, dst: &mut [u32], stride: usize) {
        if self.width != stride || self.height * stride != dst.len() {
            dst.fill(0x090c13);
        }
        let source = image.width as usize;
        // Compute the source column only once per output column, not per pixel.
        let columns: Vec<_> = (0..self.width)
            .map(|x| (x * source / self.width) * 3)
            .collect();
        for y in 0..self.height {
            let src = y * image.height as usize / self.height * source * 3;
            let start = (y + self.top) * stride + self.left;
            for (pixel, &x) in dst[start..start + self.width].iter_mut().zip(&columns) {
                let i = src + x;
                *pixel = u32::from_be_bytes([0, image.rgb[i], image.rgb[i + 1], image.rgb[i + 2]]);
            }
        }
    }
}

pub struct Host<'a> {
    pub title: &'a str,
    pub inspector: &'a mut Inspector,
    pub update: &'a mut dyn FnMut(&mut Inspector) -> Result<bool>,
    pub stopped: &'a dyn Fn() -> bool,
    pub interval: Duration,
    pub next: Instant,
    pub surface: Option<DisplaySurface>,
    pub viewport: Viewport,
    pub cursor: Option<PhysicalPosition<f64>>,
    pub error: Option<anyhow::Error>,
}
impl Host<'_> {
    pub fn open(&mut self, events: &ActiveEventLoop) -> Result<()> {
        let attributes = Window::default_attributes()
            .with_title(format!("Vela · {}", self.title))
            .with_inner_size(LogicalSize::new(960, 540));
        let window = Arc::new(events.create_window(attributes)?);
        let context = Context::new(window.clone()).map_err(display_error)?;
        self.surface = Some(Surface::new(&context, window).map_err(display_error)?);
        self.present()
    }
    pub fn present(&mut self) -> Result<()> {
        let Some(surface) = &mut self.surface else {
            return Ok(());
        };
        let size = surface.window().inner_size();
        let (Some(width), Some(height)) =
            (NonZeroU32::new(size.width), NonZeroU32::new(size.height))
        else {
            return Ok(());
        };
        let frame = self.inspector.recorder.hub.frame(None)?;
        let image = frame.image.as_ref().context("native frame has no pixels")?;
        self.viewport = Viewport::fit(size, image);
        surface.resize(width, height).map_err(display_error)?;
        let mut buffer = surface.buffer_mut().map_err(display_error)?;
        self.viewport.blit(image, &mut buffer, size.width as usize);
        buffer.present().map_err(display_error)
    }
    pub fn fail(&mut self, events: &ActiveEventLoop, error: anyhow::Error) {
        self.error = Some(error);
        events.exit();
    }
    pub fn tick(&mut self, events: &ActiveEventLoop) -> Result<()> {
        if (self.stopped)() {
            events.exit();
            return Ok(());
        }
        let now = Instant::now();
        if now >= self.next {
            // Service the debugger even when the OS doesn't deliver redraws
            // (e.g. minimized), but don't render or blit on idle paused ticks.
            if (self.update)(self.inspector)? {
                self.present()?;
            }
            self.next = now
                + if self.inspector.paused {
                    Duration::from_millis(12)
                } else {
                    self.interval
                };
        }
        events.set_control_flow(ControlFlow::WaitUntil(self.next));
        Ok(())
    }
}
impl ApplicationHandler for Host<'_> {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        if self.surface.is_none()
            && let Err(e) = self.open(events)
        {
            self.fail(events, e);
        }
    }
    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => events.exit(),
            WindowEvent::KeyboardInput { event, .. }
                if event.state.is_pressed() && !event.repeat =>
            {
                match event.logical_key {
                    Key::Named(NamedKey::Escape) => events.exit(),
                    Key::Named(NamedKey::Space) => {
                        self.inspector.set_paused(!self.inspector.paused)
                    }
                    _ => {}
                }
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = self.present() {
                    self.fail(events, e)
                }
            }
            WindowEvent::Resized(_) => {
                if let Some(surface) = &self.surface {
                    surface.window().request_redraw()
                }
            }
            WindowEvent::CursorMoved { position, .. } => self.cursor = Some(position),
            WindowEvent::CursorLeft { .. } => self.cursor = None,
            WindowEvent::MouseInput {
                button: MouseButton::Left,
                state: ElementState::Pressed,
                ..
            } => {
                if let Some([x, y]) = self.cursor.and_then(|p| self.viewport.ndc(p))
                    && let Err(e) = self.inspector.select(x, y)
                {
                    self.fail(events, e);
                }
            }
            _ => {}
        }
    }
    fn about_to_wait(&mut self, events: &ActiveEventLoop) {
        if let Err(e) = self.tick(events) {
            self.fail(events, e);
        }
    }
}

pub fn run(
    title: &str,
    inspector: &mut Inspector,
    update: &mut dyn FnMut(&mut Inspector) -> Result<bool>,
    stopped: &dyn Fn() -> bool,
    interval: Duration,
) -> Result<()> {
    let mut host = Host {
        title,
        inspector,
        update,
        stopped,
        interval,
        next: Instant::now() + interval,
        surface: None,
        viewport: Viewport::default(),
        cursor: None,
        error: None,
    };
    EventLoop::new()?.run_app(&mut host)?;
    match host.error {
        Some(e) => Err(e),
        None => Ok(()),
    }
}
