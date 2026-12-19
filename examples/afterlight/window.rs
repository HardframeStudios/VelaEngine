use super::{Chamber, Options, SIZE};
use anyhow::{Context, Result, bail};
use std::{sync::Arc, time::Instant};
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

struct Session {
    window: Arc<Window>,
    surface: w::Surface<'static>,
    config: w::SurfaceConfiguration,
    demo: Chamber,
    last: Instant,
    input: super::Input,
    vsync: bool,
    pacer: FramePacer,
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
        let caps = surface.get_capabilities(&adapter);
        #[cfg(feature = "devtools-capture")]
        {
            config.usage |= caps.usages & w::TextureUsages::COPY_SRC;
        }
        config.format = caps
            .formats
            .into_iter()
            .find(w::TextureFormat::is_srgb)
            .context("sRGB surface needed")?;
        let vsync = options.vsync;
        config.present_mode = gpu::pick_present_mode(&caps.present_modes, vsync);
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
            vsync,
            pacer: FramePacer::new(),
        })
    }
    fn draw(&mut self, events: &ActiveEventLoop) -> Result<()> {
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
                #[cfg(feature = "devtools-capture")]
                self.demo.inspector.capture_surface(
                    &self.demo.renderer.device,
                    &self.demo.renderer.queue,
                    &frame.texture,
                );
                self.demo.renderer.queue.present(frame);
                if self.demo.opts.frames.map(u64::from) == Some(self.demo.clock.frame) {
                    events.exit();
                }
                self.pacer.presented(&self.window, self.vsync);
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
                    let now = Instant::now();
                    self.demo.draw(&view, now - self.last)?;
                    self.last = now;
                    self.demo.inspector.capture_surface(
                        &self.demo.renderer.device,
                        &self.demo.renderer.queue,
                        view.texture(),
                    );
                }
                self.pacer.starved(&self.window);
            }
            Validation => bail!("surface validation failed"),
        }
        Ok(())
    }
    fn event(&mut self, events: &ActiveEventLoop, event: WindowEvent) -> Result<()> {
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
    // Uncapped frames come from here: a compositor paces `request_redraw` to the display.
    fn about_to_wait(&mut self, events: &ActiveEventLoop) {
        if let Some(session) = &mut self.session
            && session.pacer.about_to_wait(events, session.vsync)
            && let Err(e) = session.draw(events)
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
