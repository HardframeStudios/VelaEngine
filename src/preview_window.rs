//! Type-erased native window and headless helpers shared across GPU & software previews.
//!
//! Because `WindowSession` stores `Box<dyn WindowHost>`, the entire `winit` + `wgpu::Surface` +
//! `FramePacer` + DevTools capture state machine compiles once instead of monomorphizing per example.

#[cfg(feature = "devtools")]
use crate::devtools::Inspector;
use crate::{
    gpu::{self, wgpu as w},
    pacing::FramePacer,
    winit::{
        application::ApplicationHandler,
        dpi::PhysicalSize,
        event::{DeviceEvent, DeviceId, WindowEvent},
        event_loop::{ActiveEventLoop, EventLoop},
        window::{Window, WindowId},
    },
};
use anyhow::{Context, Result, bail};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

/// Configuration for [`run_window`] / [`run_window_with`].
#[derive(Clone, Debug)]
pub struct WindowConfig {
    pub title: String,
    pub size: [u32; 2],
    pub vsync: bool,
    pub frames: Option<u32>,
    pub power: w::PowerPreference,
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self {
            title: "Vela".into(),
            size: [1600, 900],
            vsync: false,
            frames: None,
            power: w::PowerPreference::HighPerformance,
        }
    }
}

/// Per-frame context passed to [`WindowHost::draw`].
pub struct FrameTick<'a> {
    pub target: &'a w::TextureView,
    pub size: [u32; 2],
    pub dt: Duration,
    pub frame: u64,
    pub vsync: bool,
}

/// Dyn-compatible host trait for windowed GPU scenes and examples.
pub trait WindowHost {
    fn device(&self) -> &w::Device;
    fn queue(&self) -> &w::Queue;
    #[cfg(feature = "devtools")]
    fn inspector(&mut self) -> Option<&mut Inspector> {
        None
    }
    fn draw(&mut self, tick: FrameTick<'_>) -> Result<()>;
    fn event(&mut self, events: &ActiveEventLoop, event: WindowEvent, size: [u32; 2])
    -> Result<()>;
    fn device_event(&mut self, _event: DeviceEvent) {}
    fn resize(&mut self, _size: [u32; 2]) {}
    fn should_exit(&self) -> bool {
        false
    }
    /// Return `Some(new_vsync)` to reconfigure the surface present mode dynamically.
    fn take_vsync_request(&mut self) -> Option<bool> {
        None
    }
    fn on_present_mode(&mut self, _mode: w::PresentMode) {}
    fn on_window_ready(&mut self, _window: &Arc<Window>) {}
    fn cursor_icon(&self) -> Option<crate::winit::window::CursorIcon> {
        None
    }
}

pub type HostFactory =
    Box<dyn FnOnce(&w::Adapter, w::TextureFormat, [u32; 2]) -> Result<Box<dyn WindowHost>>>;

pub struct WindowSession {
    pub window: Arc<Window>,
    pub surface: w::Surface<'static>,
    pub config: w::SurfaceConfiguration,
    pub present_modes: Vec<w::PresentMode>,
    pub device: w::Device,
    pub queue: w::Queue,
    pub host: Box<dyn WindowHost>,
    pub last: Instant,
    pub frame: u64,
    pub frame_limit: Option<u32>,
    pub fallback: Option<w::TextureView>,
    pub vsync: bool,
    pub pacer: FramePacer,
}

impl WindowSession {
    pub fn new(events: &ActiveEventLoop, cfg: &WindowConfig, init: HostFactory) -> Result<Self> {
        let window = Arc::new(
            events.create_window(
                Window::default_attributes()
                    .with_title(cfg.title.as_str())
                    .with_inner_size(PhysicalSize::new(cfg.size[0], cfg.size[1])),
            )?,
        );
        let mut descriptor =
            w::InstanceDescriptor::new_with_display_handle(Box::new(events.owned_display_handle()));
        descriptor.flags = gpu::instance_flags();
        let instance = w::Instance::new(descriptor);
        let surface = instance.create_surface(window.clone())?;
        let adapter = gpu::block_on(instance.request_adapter(&w::RequestAdapterOptions {
            power_preference: cfg.power,
            compatible_surface: Some(&surface),
            ..Default::default()
        }))?;
        let physical = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let mut config = surface
            .get_default_config(&adapter, physical.width.max(1), physical.height.max(1))
            .context("no surface configuration")?;
        #[cfg(feature = "devtools-capture")]
        {
            config.usage |= caps.usages & w::TextureUsages::COPY_SRC;
        }
        let present_modes = caps.present_modes;
        config.present_mode = gpu::pick_present_mode(&present_modes, cfg.vsync);
        config.format = caps
            .formats
            .into_iter()
            .find(w::TextureFormat::is_srgb)
            .context("sRGB surface needed")?;
        let mut host = init(&adapter, config.format, [config.width, config.height])?;
        host.on_present_mode(config.present_mode);
        host.on_window_ready(&window);
        let device = host.device().clone();
        let queue = host.queue().clone();
        surface.configure(&device, &config);
        window.request_redraw();
        Ok(Self {
            window,
            surface,
            config,
            present_modes,
            device,
            queue,
            host,
            last: Instant::now(),
            frame: 0,
            frame_limit: cfg.frames,
            fallback: None,
            vsync: cfg.vsync,
            pacer: FramePacer::default(),
        })
    }

    pub fn fallback_view(&mut self) -> w::TextureView {
        let need = self.fallback.as_ref().is_none_or(|v| {
            let t = v.texture();
            t.width() != self.config.width
                || t.height() != self.config.height
                || t.format() != self.config.format
        });
        if need {
            self.fallback = Some(super::offscreen(
                &self.device,
                [self.config.width, self.config.height],
                self.config.format,
                "vela occluded fallback",
            ));
        }
        match &self.fallback {
            Some(view) => view.clone(),
            None => super::offscreen(
                &self.device,
                [self.config.width, self.config.height],
                self.config.format,
                "vela occluded fallback",
            ),
        }
    }

    pub fn apply_vsync_if_requested(&mut self) {
        if let Some(vsync) = self.host.take_vsync_request()
            && vsync != self.vsync
        {
            self.vsync = vsync;
            self.config.present_mode = gpu::pick_present_mode(&self.present_modes, vsync);
            self.host.on_present_mode(self.config.present_mode);
            self.surface.configure(&self.device, &self.config);
        }
    }

    pub fn draw(&mut self, events: &ActiveEventLoop) -> Result<()> {
        self.apply_vsync_if_requested();
        use w::CurrentSurfaceTexture::*;
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            if self.frame_limit.is_none() {
                self.pacer.park();
            } else {
                self.pacer.starved(&self.window);
            }
            return Ok(());
        }
        if self.pacer.occluded && self.frame_limit.is_none() {
            #[cfg(feature = "devtools-capture")]
            if let Some(inspector) = self.host.inspector()
                && let Some(view) = inspector.occluded_target(&self.device, &self.config)
            {
                let now = Instant::now();
                let dt = now - self.last;
                self.last = now;
                self.host.draw(FrameTick {
                    target: &view,
                    size: [self.config.width, self.config.height],
                    dt,
                    frame: self.frame,
                    vsync: self.vsync,
                })?;
                if let Some(inspector) = self.host.inspector() {
                    inspector.capture_surface(&self.device, &self.queue, view.texture());
                }
            }
            self.pacer.park();
            return Ok(());
        }
        match self.surface.get_current_texture() {
            Success(frame) | Suboptimal(frame) => {
                let now = Instant::now();
                let dt = now - self.last;
                self.last = now;
                let view = frame.texture.create_view(&Default::default());
                self.host.draw(FrameTick {
                    target: &view,
                    size: [self.config.width, self.config.height],
                    dt,
                    frame: self.frame,
                    vsync: self.vsync,
                })?;
                self.window.pre_present_notify();
                #[cfg(feature = "devtools-capture")]
                if let Some(inspector) = self.host.inspector() {
                    inspector.capture_surface(&self.device, &self.queue, &frame.texture);
                }
                self.queue.present(frame);
                self.frame += 1;
                if self.host.should_exit()
                    || self.frame_limit.is_some_and(|n| self.frame >= u64::from(n))
                {
                    events.exit();
                }
                self.pacer.presented(&self.window, self.vsync);
            }
            Lost | Outdated => {
                self.surface.configure(&self.device, &self.config);
                if self.pacer.occluded && self.frame_limit.is_none() {
                    self.pacer.park();
                } else {
                    self.window.request_redraw();
                }
            }
            tex @ (Timeout | Occluded) => {
                let mut target = None;
                #[cfg(feature = "devtools-capture")]
                if let Some(inspector) = self.host.inspector() {
                    target = inspector.occluded_target(&self.device, &self.config);
                }
                if target.is_none() && self.frame_limit.is_some() {
                    target = Some(self.fallback_view());
                }
                if let Some(view) = target {
                    let now = Instant::now();
                    let dt = now - self.last;
                    self.last = now;
                    self.host.draw(FrameTick {
                        target: &view,
                        size: [self.config.width, self.config.height],
                        dt,
                        frame: self.frame,
                        vsync: self.vsync,
                    })?;
                    #[cfg(feature = "devtools-capture")]
                    if let Some(inspector) = self.host.inspector() {
                        inspector.capture_surface(&self.device, &self.queue, view.texture());
                    }
                    self.frame += 1;
                    if self.host.should_exit()
                        || self.frame_limit.is_some_and(|n| self.frame >= u64::from(n))
                    {
                        events.exit();
                    }
                }
                if self.frame_limit.is_none() && (matches!(tex, Occluded) || self.pacer.occluded) {
                    self.pacer.park();
                } else {
                    self.pacer.starved(&self.window);
                }
            }
            Validation => bail!("surface validation failed"),
        }
        Ok(())
    }

    pub fn on_window_event(&mut self, events: &ActiveEventLoop, event: WindowEvent) -> Result<()> {
        self.pacer.window_event(&event);
        match event {
            WindowEvent::CloseRequested => events.exit(),
            WindowEvent::Resized(size) if size.width > 0 && size.height > 0 => {
                self.config.width = size.width;
                self.config.height = size.height;
                self.surface.configure(&self.device, &self.config);
                self.host.resize([size.width, size.height]);
                self.window.request_redraw();
            }
            WindowEvent::Occluded(false) => self.window.request_redraw(),
            WindowEvent::Occluded(true) => {}
            WindowEvent::RedrawRequested => self.draw(events)?,
            other => {
                self.host
                    .event(events, other, [self.config.width, self.config.height])?;
                if let Some(icon) = self.host.cursor_icon() {
                    self.window.set_cursor(icon);
                }
                self.apply_vsync_if_requested();
                if self.host.should_exit() {
                    events.exit();
                }
            }
        }
        Ok(())
    }
}

pub struct WindowRunner {
    pub config: WindowConfig,
    pub init: Option<HostFactory>,
    pub session: Option<WindowSession>,
    pub error: Option<anyhow::Error>,
}

impl ApplicationHandler for WindowRunner {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        if let Some(init) = self.init.take() {
            match WindowSession::new(events, &self.config, init) {
                Ok(session) => self.session = Some(session),
                Err(e) => {
                    self.error = Some(e);
                    events.exit();
                }
            }
        }
    }
    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        if let Some(session) = &mut self.session
            && let Err(e) = session.on_window_event(events, event)
        {
            self.error = Some(e);
            events.exit();
        }
    }
    fn device_event(&mut self, _: &ActiveEventLoop, _: DeviceId, event: DeviceEvent) {
        if let Some(session) = &mut self.session {
            session.host.device_event(event);
        }
    }
    fn about_to_wait(&mut self, events: &ActiveEventLoop) {
        if let Some(session) = &mut self.session
            && session.pacer.about_to_wait_mut(events, session.vsync)
            && let Err(e) = session.draw(events)
        {
            self.error = Some(e);
            events.exit();
        }
    }
}

/// Run a windowed GPU app with zero per-type monomorphization of winit/surface/pacer loops.
pub fn run_window(config: WindowConfig, init: HostFactory) -> Result<()> {
    let mut runner = WindowRunner {
        config,
        init: Some(init),
        session: None,
        error: None,
    };
    EventLoop::new()?.run_app(&mut runner)?;
    runner.error.map_or(Ok(()), Err)
}

/// Typed convenience wrapper around [`run_window`].
pub fn run_window_with<H: WindowHost + 'static>(
    config: WindowConfig,
    init: impl FnOnce(&w::Adapter, w::TextureFormat, [u32; 2]) -> Result<H> + 'static,
) -> Result<()> {
    run_window(
        config,
        Box::new(move |adapter, format, size| Ok(Box::new(init(adapter, format, size)?))),
    )
}

/// Request a headless GPU adapter with standard Vela flags.
pub fn headless_adapter(power: w::PowerPreference) -> Result<w::Adapter> {
    let instance = w::Instance::new(gpu::instance_descriptor());
    let adapter = gpu::block_on(instance.request_adapter(&w::RequestAdapterOptions {
        power_preference: power,
        compatible_surface: None,
        ..Default::default()
    }))?;
    Ok(adapter)
}

/// Create an offscreen `RENDER_ATTACHMENT | COPY_SRC` texture + view for headless rendering.
pub fn create_headless_target(
    device: &w::Device,
    size: [u32; 2],
    format: w::TextureFormat,
    label: &str,
) -> (w::Texture, w::TextureView) {
    let texture = device.create_texture(&w::TextureDescriptor {
        label: Some(label),
        size: w::Extent3d {
            width: size[0].max(1),
            height: size[1].max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format,
        usage: w::TextureUsages::COPY_SRC | w::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    (texture, view)
}
