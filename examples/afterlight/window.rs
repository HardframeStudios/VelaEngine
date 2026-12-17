use super::{Chamber, Options, SIZE};
use anyhow::{Context, Result, bail};
use std::{sync::Arc, time::Instant};
use vela::{
    gpu::{self, wgpu as w},
    winit::{
        application::ApplicationHandler,
        dpi::PhysicalSize,
        event::WindowEvent,
        event_loop::{ActiveEventLoop, EventLoop},
        window::{Window, WindowId},
    },
};

struct Session {
    window: Arc<Window>,
    surface: w::Surface<'static>,
    config: w::SurfaceConfiguration,
    demo: Chamber,
    last: Instant,
    input: super::Input,
}

impl Session {
    fn new(events: &ActiveEventLoop, options: Options) -> Result<Self> {
        let window = Arc::new(
            events.create_window(
                Window::default_attributes()
                    .with_title(super::TITLE)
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
            .context("no surface configuration")?;
        config.format = surface
            .get_capabilities(&adapter)
            .formats
            .into_iter()
            .find(w::TextureFormat::is_srgb)
            .context("sRGB surface needed")?;
        let demo = Chamber::new(
            &adapter,
            config.format,
            [config.width, config.height],
            options,
        )?;
        surface.configure(&demo.renderer.device, &config);
        window.request_redraw();
        Ok(Self {
            window,
            surface,
            config,
            demo,
            last: Instant::now(),
            input: Default::default(),
        })
    }
    fn event(&mut self, events: &ActiveEventLoop, event: WindowEvent) -> Result<()> {
        match event {
            WindowEvent::CloseRequested => events.exit(),
            WindowEvent::Resized(size) if size.width > 0 && size.height > 0 => {
                self.config.width = size.width;
                self.config.height = size.height;
                self.surface
                    .configure(&self.demo.renderer.device, &self.config);
                self.window.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                use w::CurrentSurfaceTexture::*;
                let size = self.window.inner_size();
                if size.width == 0 || size.height == 0 {
                    return Ok(());
                }
                match self.surface.get_current_texture() {
                    Success(frame) | Suboptimal(frame) => {
                        let now = Instant::now();
                        self.demo.draw(
                            &frame.texture.create_view(&Default::default()),
                            now - self.last,
                        )?;
                        self.last = now;
                        self.window.pre_present_notify();
                        self.demo.renderer.queue.present(frame);
                        if self.demo.opts.frames.map(u64::from) == Some(self.demo.clock.frame) {
                            events.exit();
                        }
                    }
                    Lost | Outdated => self
                        .surface
                        .configure(&self.demo.renderer.device, &self.config),
                    Timeout | Occluded => (),
                    Validation => bail!("surface validation failed"),
                }
                self.window.request_redraw();
            }
            _ => self
                .input
                .handle(&mut self.demo, events, event, self.config.height)?,
        }
        Ok(())
    }
}

struct Host {
    options: Option<Options>,
    session: Option<Session>,
    error: Option<anyhow::Error>,
}
impl ApplicationHandler for Host {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        if let Some(options) = self.options.take() {
            match Session::new(events, options) {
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
            && let Err(e) = session.event(events, event)
        {
            self.error = Some(e);
            events.exit();
        }
    }
}

pub(super) fn run(options: Options) -> Result<()> {
    let mut host = Host {
        options: Some(options),
        session: None,
        error: None,
    };
    EventLoop::new()?.run_app(&mut host)?;
    host.error.map_or(Ok(()), Err)
}
