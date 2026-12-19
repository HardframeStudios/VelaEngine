//! A native surface is just another destination for the shared Demo.
use super::{Demo, Options, SIZE};
use anyhow::{Context, Result, bail};
use std::sync::Arc;
use vela::{
    gpu::{self, wgpu as w},
    pacing::FramePacer,
    winit::{
        application::ApplicationHandler,
        dpi::PhysicalSize,
        event::WindowEvent,
        event_loop::{ActiveEventLoop, EventLoop},
        window::{Window, WindowId},
    },
};

pub const VSYNC: bool = true;

pub struct Session {
    pub window: Arc<Window>,
    pub surface: w::Surface<'static>,
    pub config: w::SurfaceConfiguration,
    pub demo: Demo,
    pub pacer: FramePacer,
    pub limit: Option<u64>,
}

impl Session {
    pub fn new(events: &ActiveEventLoop, options: Options) -> Result<Self> {
        let window = Arc::new(
            events.create_window(
                Window::default_attributes()
                    .with_title("Vela / Embedded")
                    .with_inner_size(PhysicalSize::new(SIZE[0], SIZE[1])),
            )?,
        );
        let mut descriptor =
            w::InstanceDescriptor::new_with_display_handle(Box::new(events.owned_display_handle()));
        descriptor.flags = gpu::instance_flags();
        let instance = w::Instance::new(descriptor);
        let surface = instance.create_surface(window.clone())?;
        let adapter = pollster::block_on(instance.request_adapter(&w::RequestAdapterOptions {
            compatible_surface: Some(&surface),
            ..Default::default()
        }))?;
        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .context("surface has no default configuration")?;
        let caps = surface.get_capabilities(&adapter);
        #[cfg(feature = "devtools-capture")]
        {
            config.usage |= caps.usages & w::TextureUsages::COPY_SRC;
        }
        config.format = caps
            .formats
            .into_iter()
            .find(w::TextureFormat::is_srgb)
            .context("an sRGB surface format is required")?;
        config.present_mode = gpu::pick_present_mode(&caps.present_modes, VSYNC);
        let demo = Demo::new(&adapter, config.format, [config.width, config.height])?;
        surface.configure(&demo.renderer.device, &config);
        window.request_redraw();
        Ok(Self {
            window,
            surface,
            config,
            demo,
            pacer: FramePacer::new(),
            limit: options.frames.map(u64::from),
        })
    }

    pub fn draw(&mut self, events: &ActiveEventLoop) -> Result<()> {
        use w::CurrentSurfaceTexture::*;
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        match self.surface.get_current_texture() {
            Success(frame) | Suboptimal(frame) => {
                let view = frame.texture.create_view(&Default::default());
                self.demo.render(&view, None)?;
                self.window.pre_present_notify();
                self.demo.renderer.queue.present(frame);
                self.pacer.presented(&self.window, VSYNC);
                if self.limit.is_some_and(|limit| self.demo.frame >= limit) {
                    events.exit();
                }
            }
            Lost | Outdated => {
                self.surface
                    .configure(&self.demo.renderer.device, &self.config);
                self.window.request_redraw();
            }
            Timeout | Occluded => {
                #[cfg(feature = "devtools-capture")]
                if let Some(view) = self
                    .demo
                    .inspector
                    .occluded_target(&self.demo.renderer.device, &self.config)
                {
                    self.demo.render(&view, None)?;
                }
                self.pacer.starved(&self.window);
            }
            Validation => bail!("surface validation failed"),
        }
        Ok(())
    }

    pub fn event(&mut self, events: &ActiveEventLoop, event: WindowEvent) -> Result<()> {
        self.pacer.window_event(&event);
        match event {
            WindowEvent::CloseRequested => events.exit(),
            WindowEvent::Resized(size) if size.width > 0 && size.height > 0 => {
                self.config.width = size.width;
                self.config.height = size.height;
                self.surface
                    .configure(&self.demo.renderer.device, &self.config);
                self.window.request_redraw();
            }
            WindowEvent::RedrawRequested => self.draw(events)?,
            _ => {}
        }
        Ok(())
    }
}

pub struct Host {
    pub options: Option<Options>,
    pub session: Option<Session>,
    pub error: Option<anyhow::Error>,
}

impl ApplicationHandler for Host {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        if let Some(options) = self.options.take() {
            match Session::new(events, options) {
                Ok(session) => self.session = Some(session),
                Err(error) => {
                    self.error = Some(error);
                    events.exit();
                }
            }
        }
    }

    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        if let Some(session) = &mut self.session
            && let Err(error) = session.event(events, event)
        {
            self.error = Some(error);
            events.exit();
        }
    }

    fn about_to_wait(&mut self, events: &ActiveEventLoop) {
        if let Some(session) = &mut self.session
            && session.pacer.about_to_wait(events, VSYNC)
            && let Err(error) = session.draw(events)
        {
            self.error = Some(error);
            events.exit();
        }
    }
}

pub fn run(options: Options) -> Result<()> {
    let mut host = Host {
        options: Some(options),
        session: None,
        error: None,
    };
    EventLoop::new()?.run_app(&mut host)?;
    host.error.map_or(Ok(()), Err)
}
