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
        window::{Window, WindowAttributes, WindowId},
    },
};
use anyhow::{Context, Result, bail};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

/// Optional hook invoked on [`WindowAttributes`] before `create_window` (shared by
/// [`WindowConfig`] and [`crate::preview::Preview`]), allowing maximization, visibility,
/// or min-size configuration before the initial surface size is chosen.
pub type WindowAttributesHook = Arc<dyn Fn(WindowAttributes) -> WindowAttributes>;

/// Build Vela's baseline [`WindowAttributes`] from `title` and physical `size`.
pub fn default_window_attributes(title: &str, size: [u32; 2]) -> WindowAttributes {
    Window::default_attributes()
        .with_title(title)
        .with_inner_size(PhysicalSize::new(size[0], size[1]))
}

/// Configuration for [`run_window`] / [`run_window_with`].
#[derive(Clone)]
pub struct WindowConfig {
    pub title: String,
    pub size: [u32; 2],
    pub vsync: bool,
    pub frames: Option<u32>,
    pub power: w::PowerPreference,
    /// Maximize the window before showing it so the first surface matches the maximized size.
    pub maximized: bool,
    /// Optional attribute customizer run right before `events.create_window`.
    pub window_attributes: Option<WindowAttributesHook>,
}

impl std::fmt::Debug for WindowConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WindowConfig")
            .field("title", &self.title)
            .field("size", &self.size)
            .field("vsync", &self.vsync)
            .field("frames", &self.frames)
            .field("power", &self.power)
            .field("maximized", &self.maximized)
            .field("has_window_attributes", &self.window_attributes.is_some())
            .finish()
    }
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self {
            title: "Vela".into(),
            size: [1600, 900],
            vsync: gpu::DEFAULT_VSYNC,
            frames: None,
            power: w::PowerPreference::HighPerformance,
            maximized: false,
            window_attributes: None,
        }
    }
}

impl WindowConfig {
    /// Request a maximized window before the first surface is created.
    pub fn with_maximized(mut self, maximized: bool) -> Self {
        self.maximized = maximized;
        self
    }

    /// Attach a [`WindowAttributes`] customization hook invoked before `create_window`.
    pub fn with_window_attributes(
        mut self,
        hook: impl Fn(WindowAttributes) -> WindowAttributes + 'static,
    ) -> Self {
        self.window_attributes = Some(Arc::new(hook));
        self
    }

    /// Compose the final [`WindowAttributes`] from this config.
    pub fn build_attributes(&self) -> WindowAttributes {
        let mut attrs = default_window_attributes(self.title.as_str(), self.size);
        if self.maximized {
            attrs = attrs.with_maximized(true);
        }
        if let Some(hook) = &self.window_attributes {
            attrs = hook(attrs);
        }
        attrs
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
    /// Delivered once immediately after window creation with `window.scale_factor()`, and on
    /// every subsequent `WindowEvent::ScaleFactorChanged`.
    fn on_scale_factor(&mut self, _scale: f64) {}
    fn on_window_ready(&mut self, _window: &Arc<Window>) {}
    fn cursor_icon(&self) -> Option<crate::winit::window::CursorIcon> {
        None
    }
}

pub type HostFactory =
    Box<dyn FnOnce(&w::Adapter, w::TextureFormat, [u32; 2]) -> Result<Box<dyn WindowHost>>>;

pub struct WindowSession {
    pub window: Arc<Window>,
    #[cfg(not(target_os = "android"))]
    pub surface: w::Surface<'static>,
    /// Android destroys its native surface on suspend, not the host or device.
    #[cfg(target_os = "android")]
    pub surface: Option<w::Surface<'static>>,
    #[cfg(target_os = "android")]
    pub instance: w::Instance,
    #[cfg(target_os = "android")]
    pub adapter: w::Adapter,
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
        let window = Arc::new(events.create_window(cfg.build_attributes())?);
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
        host.on_scale_factor(window.scale_factor());
        host.on_window_ready(&window);
        let ready_size = window.inner_size();
        if ready_size.width > 0
            && ready_size.height > 0
            && (ready_size.width != config.width || ready_size.height != config.height)
        {
            config.width = ready_size.width;
            config.height = ready_size.height;
            host.resize([config.width, config.height]);
        }
        let device = host.device().clone();
        let queue = host.queue().clone();
        surface.configure(&device, &config);
        window.request_redraw();
        Ok(Self {
            window,
            #[cfg(not(target_os = "android"))]
            surface,
            #[cfg(target_os = "android")]
            surface: Some(surface),
            #[cfg(target_os = "android")]
            instance,
            #[cfg(target_os = "android")]
            adapter,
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

    pub fn active_surface(&self) -> Option<&w::Surface<'static>> {
        #[cfg(target_os = "android")]
        {
            self.surface.as_ref()
        }
        #[cfg(not(target_os = "android"))]
        {
            Some(&self.surface)
        }
    }

    pub fn configure_surface(&self) {
        if let Some(surface) = self.active_surface() {
            surface.configure(&self.device, &self.config);
        }
    }

    #[cfg(target_os = "android")]
    pub fn resume_surface(&mut self) -> Result<()> {
        if self.surface.is_some() {
            return Ok(());
        }
        let surface = self.instance.create_surface(self.window.clone())?;
        let caps = surface.get_capabilities(&self.adapter);
        if !caps.formats.contains(&self.config.format)
            || !caps.usages.contains(self.config.usage)
            || (self.config.alpha_mode != w::CompositeAlphaMode::Auto
                && !caps.alpha_modes.contains(&self.config.alpha_mode))
        {
            bail!("resumed Android surface is incompatible with the active renderer");
        }
        self.present_modes = caps.present_modes;
        self.config.present_mode = gpu::pick_present_mode(&self.present_modes, self.vsync);
        let size = self.window.inner_size();
        self.config.width = size.width.max(1);
        self.config.height = size.height.max(1);
        surface.configure(&self.device, &self.config);
        self.surface = Some(surface);
        self.host.on_present_mode(self.config.present_mode);
        self.host.on_scale_factor(self.window.scale_factor());
        self.host.resize([self.config.width, self.config.height]);
        self.pacer = FramePacer::default();
        self.last = Instant::now();
        self.window.request_redraw();
        Ok(())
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
            self.configure_surface();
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
        let Some(surface) = self.active_surface() else {
            return Ok(());
        };
        match surface.get_current_texture() {
            Success(frame) | Suboptimal(frame) => {
                self.pacer.hidden = false;
                self.pacer.retry_at = None;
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
                self.configure_surface();
                if (self.pacer.occluded || self.pacer.hidden) && self.frame_limit.is_none() {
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
                self.configure_surface();
                self.host.resize([size.width, size.height]);
                self.window.request_redraw();
            }
            WindowEvent::Occluded(false) => self.window.request_redraw(),
            WindowEvent::Occluded(true) => {}
            WindowEvent::RedrawRequested => self.draw(events)?,
            other => {
                if let WindowEvent::ScaleFactorChanged { scale_factor, .. } = &other {
                    self.host.on_scale_factor(*scale_factor);
                }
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
    #[cfg(target_os = "android")]
    fn suspended(&mut self, _: &ActiveEventLoop) {
        if let Some(session) = &mut self.session {
            // winit requires all surfaces to be dropped before this returns.
            session.surface = None;
            session.pacer.park();
        }
    }

    fn resumed(&mut self, events: &ActiveEventLoop) {
        #[cfg(target_os = "android")]
        if let Some(session) = &mut self.session
            && let Err(error) = session.resume_surface()
        {
            self.error = Some(error);
            events.exit();
            return;
        }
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
            && session.active_surface().is_some()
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
            && session.active_surface().is_some()
            && session.pacer.about_to_wait_mut(events, session.vsync)
            && let Err(e) = session.draw(events)
        {
            self.error = Some(e);
            events.exit();
        }
    }
}

/// A shell executable can render offscreen on Android, but creating a winit
/// event loop without an AndroidApp would panic before the first frame.
pub fn native_event_loop() -> Result<EventLoop<()>> {
    #[cfg(target_os = "android")]
    bail!("use --headless from adb, or supply an AndroidApp event loop to run_window_on");
    #[cfg(not(target_os = "android"))]
    Ok(EventLoop::new()?)
}

/// Run a windowed GPU app with zero per-type monomorphization of winit/surface/pacer loops.
pub fn run_window(config: WindowConfig, init: HostFactory) -> Result<()> {
    run_window_on(native_event_loop()?, config, init)
}

/// Use an event loop configured by the host, e.g. with `with_android_app`.
pub fn run_window_on(events: EventLoop<()>, config: WindowConfig, init: HostFactory) -> Result<()> {
    let mut runner = WindowRunner {
        config,
        init: Some(init),
        session: None,
        error: None,
    };
    events.run_app(&mut runner)?;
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

/// Create an offscreen texture + view with explicit [`w::TextureUsages`] (e.g. adding
/// `TEXTURE_BINDING` for shader-generated material caches).
pub fn create_headless_target_with_usage(
    device: &w::Device,
    size: [u32; 2],
    format: w::TextureFormat,
    usage: w::TextureUsages,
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
        usage,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    (texture, view)
}

/// Create an offscreen `RENDER_ATTACHMENT | COPY_SRC` texture + view for headless rendering.
pub fn create_headless_target(
    device: &w::Device,
    size: [u32; 2],
    format: w::TextureFormat,
    label: &str,
) -> (w::Texture, w::TextureView) {
    create_headless_target_with_usage(
        device,
        size,
        format,
        w::TextureUsages::COPY_SRC | w::TextureUsages::RENDER_ATTACHMENT,
        label,
    )
}
