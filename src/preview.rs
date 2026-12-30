//! Reusable native preview runner for custom GPU scenes.

#[path = "preview_window.rs"]
pub mod window;
pub use window::*;

use crate::gpu::wgpu as w;
#[cfg(feature = "devtools")]
use crate::{
    devtools::{Inspector, Value, json},
    gpu,
    pacing::FramePacer,
    winit::{
        application::ApplicationHandler,
        event::{DeviceEvent, DeviceId, WindowEvent},
        event_loop::{ActiveEventLoop, EventLoop, EventLoopProxy},
        window::{Window, WindowAttributes, WindowId},
    },
};
#[cfg(feature = "devtools")]
use anyhow::bail;
use anyhow::{Context, ensure};
#[cfg(feature = "devtools")]
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Options {
    pub frames: Option<u32>,
    pub vsync: bool,
    pub headless: bool,
    pub benchmark: bool,
    pub save: bool,
    pub output: Option<String>,
    pub hide: bool,
}
impl Options {
    pub fn parse(
        mut args: impl Iterator<Item = String>,
        mut custom: impl FnMut(&str, &mut dyn Iterator<Item = String>) -> anyhow::Result<()>,
    ) -> anyhow::Result<Self> {
        let mut opts = Self::default();
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--frames" => opts.frames = Some(value(&mut args, &arg)?.parse()?),
                "--no-hud" => opts.hide = true,
                "--vsync" => opts.vsync = true,
                "--headless" => opts.headless = true,
                "--benchmark" => opts.benchmark = true,
                "--save" => opts.save = true,
                "--output" => opts.output = Some(value(&mut args, &arg)?),
                _ => custom(&arg, &mut args)?,
            }
        }
        ensure!(
            opts.frames.is_none_or(|f| (1..=1000000).contains(&f)),
            "--frames must be 1..=1000000"
        );
        ensure!(!opts.save || opts.benchmark, "--save requires --benchmark");
        ensure!(
            !opts.benchmark
                || !opts
                    .output
                    .as_deref()
                    .is_some_and(|path| path.contains("{frame}")),
            "sequence capture is incompatible with --benchmark"
        );
        opts.headless |= opts.benchmark || opts.output.is_some();
        Ok(opts)
    }
}

pub fn value(args: &mut dyn Iterator<Item = String>, flag: &str) -> anyhow::Result<String> {
    args.next()
        .with_context(|| format!("missing value for {flag}"))
}

#[cfg(feature = "devtools")]
pub trait Preview: Sized {
    type Setup;
    fn new(
        adapter: &w::Adapter,
        format: w::TextureFormat,
        size: [u32; 2],
        setup: Self::Setup,
        opts: Options,
    ) -> anyhow::Result<Self>;
    fn device(&self) -> &w::Device;
    fn queue(&self) -> &w::Queue;
    fn inspector(&mut self) -> &mut Inspector;
    fn draw(&mut self, target: &w::TextureView, dt: Duration) -> anyhow::Result<()>;
    fn input(
        &mut self,
        events: &ActiveEventLoop,
        event: WindowEvent,
        height: u32,
    ) -> anyhow::Result<()>;
    fn fixed(&self) -> Duration;
    fn sample(&self) -> anyhow::Result<(f64, usize)>;
    fn metrics(&self) -> anyhow::Result<Value>;
    /// Customize [`WindowAttributes`] before window creation (e.g. `.with_maximized(true)`).
    fn window_attributes(_setup: &Self::Setup, attrs: WindowAttributes) -> WindowAttributes {
        attrs
    }
    /// Delivered once immediately after window creation with `window.scale_factor()`, and on
    /// every subsequent `WindowEvent::ScaleFactorChanged`.
    fn on_scale_factor(&mut self, _scale: f64) {}
    /// Optional post-creation hook with direct access to the native `winit::window::Window`.
    fn on_window_ready(&mut self, _window: &Arc<Window>) {}
    /// Optional raw device input hook (e.g. `DeviceEvent::MouseMotion` for locked fly-camera look).
    fn device_event(&mut self, _event: DeviceEvent) {}
}

#[cfg(feature = "devtools")]
pub struct Report {
    pub info: w::AdapterInfo,
    pub resolution: [u32; 2],
    pub payload: Value,
}

#[cfg(feature = "devtools")]
pub fn save_ppm(
    readback: &w::Buffer,
    rgb: &mut Vec<u8>,
    device: &w::Device,
    queue: &w::Queue,
    color: &w::Texture,
    path: &str,
) -> anyhow::Result<()> {
    crate::devtools::readback::save_image_with(readback, rgb, device, queue, color, path)?;
    println!("wrote {path}");
    Ok(())
}

#[cfg(feature = "devtools")]
pub fn run<P: Preview>(
    title: &str,
    size: [u32; 2],
    setup: P::Setup,
    opts: Options,
) -> anyhow::Result<Option<Report>> {
    ensure!(!size.contains(&0), "empty preview surface");
    if opts.headless {
        return headless::<P>(title, size, setup, opts);
    }
    let event_loop = EventLoop::new()?;
    let mut host = Host::<P> {
        title: title.to_owned(),
        size,
        setup: Some(setup),
        options: Some(opts),
        session: None,
        error: None,
        proxy: Some(event_loop.create_proxy()),
    };
    event_loop.run_app(&mut host)?;
    if let Some(error) = host.error {
        return Err(error);
    }
    Ok(None)
}

/// Single-sample offscreen target with caller-chosen [`w::TextureUsages`] (for example
/// `RENDER_ATTACHMENT | TEXTURE_BINDING | COPY_SRC` for cached shader-generated material maps).
pub fn offscreen_with_usage(
    device: &w::Device,
    [width, height]: [u32; 2],
    format: w::TextureFormat,
    usage: w::TextureUsages,
    label: &str,
) -> w::TextureView {
    device
        .create_texture(&w::TextureDescriptor {
            label: Some(label),
            size: w::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

/// Single-sample target for headless frames or a covered, finite preview.
pub fn offscreen(
    device: &w::Device,
    size: [u32; 2],
    format: w::TextureFormat,
    label: &str,
) -> w::TextureView {
    offscreen_with_usage(
        device,
        size,
        format,
        w::TextureUsages::COPY_SRC | w::TextureUsages::RENDER_ATTACHMENT,
        label,
    )
}

#[cfg(feature = "devtools")]
pub fn headless<P: Preview>(
    title: &str,
    size: [u32; 2],
    setup: P::Setup,
    opts: Options,
) -> anyhow::Result<Option<Report>> {
    let instance = w::Instance::new(gpu::instance_descriptor());
    let adapter = gpu::block_on(gpu::request_adapter(&instance, &Default::default()))?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let frames = opts.frames.unwrap_or(if opts.benchmark { 180 } else { 60 });
    ensure!((1..=1000000).contains(&frames), "invalid frame count");
    let warmup = if opts.benchmark { 12 } else { 0 };
    let save = opts.save;
    let output = opts.output.clone();
    let mut demo = P::new(&adapter, format, size, setup, opts)?;
    let view = offscreen(demo.device(), size, format, title);
    let texture = view.texture();
    let sequence = output.as_deref().filter(|path| path.contains("{frame}"));
    let mut capture = output.as_ref().map(|_| {
        let [width, height] = size;
        let stride = (width * 4).next_multiple_of(w::COPY_BYTES_PER_ROW_ALIGNMENT);
        let readback = demo.device().create_buffer(&w::BufferDescriptor {
            label: Some("preview PPM readback"),
            size: u64::from(stride) * u64::from(height),
            usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        (
            readback,
            Vec::with_capacity(width as usize * height as usize * 3),
        )
    });
    let mut physics = Vec::with_capacity(frames as usize);
    let mut wall = Vec::with_capacity(frames as usize);
    let mut pairs = 0u64;
    // Cold draw (frame 0 draw + device poll, which may include driver/pipeline/cache work),
    // kept separate from the warm `wall_ms` / `wall_p95_ms` statistics.
    let mut first_draw_ms = 0.0_f64;
    for i in 0..frames + warmup {
        let start = Instant::now();
        let dt = demo.fixed();
        demo.draw(&view, dt)?;
        demo.device().poll(w::PollType::wait_indefinitely())?;
        let elapsed_ms = if i == 0 || i >= warmup {
            start.elapsed().as_secs_f64() * 1000.
        } else {
            0.0
        };
        if i == 0 {
            first_draw_ms = elapsed_ms;
        }
        if i >= warmup {
            wall.push(elapsed_ms);
            let (ms, count) = demo.sample()?;
            pairs += count as u64;
            physics.push(ms);
            if let Some(pattern) = sequence
                && let Some((buffer, rgb)) = &mut capture
            {
                let path = pattern.replace("{frame}", &format!("{i:06}"));
                save_ppm(buffer, rgb, demo.device(), demo.queue(), texture, &path)?;
            }
        }
    }
    if let Some(path) = &output
        && sequence.is_none()
        && let Some((buffer, rgb)) = &mut capture
    {
        save_ppm(buffer, rgb, demo.device(), demo.queue(), texture, path)?;
    }
    let summarize = |xs: &mut [f64]| {
        xs.sort_unstable_by(f64::total_cmp);
        (
            xs.iter().sum::<f64>() / xs.len() as f64,
            xs[xs.len() - 1 - xs.len() / 20],
        )
    };
    let (simulation_ms, simulation_p95_ms) = summarize(&mut physics);
    let (wall_ms, wall_p95_ms) = summarize(&mut wall);
    let mut payload = json!({
        "resolution": size,
        "frames": frames,
        "warmup": warmup,
        "first_draw_ms": first_draw_ms,
        "pairs": pairs as f64 / f64::from(frames),
        "simulation_ms": simulation_ms,
        "simulation_p95_ms": simulation_p95_ms,
        "wall_ms": wall_ms,
        "wall_p95_ms": wall_p95_ms,
    });
    let Value::Object(metrics) = demo.metrics()? else {
        bail!("preview metrics must be a JSON object");
    };
    payload
        .as_object_mut()
        .context("preview payload must be a JSON object")?
        .extend(metrics);
    println!("{payload}");
    Ok(save.then(|| Report {
        info: adapter.get_info(),
        resolution: size,
        payload,
    }))
}

#[cfg(feature = "devtools")]
pub struct Session<P: Preview> {
    pub window: Arc<Window>,
    pub surface: w::Surface<'static>,
    pub config: w::SurfaceConfiguration,
    pub device: w::Device,
    pub queue: w::Queue,
    pub demo: P,
    pub last: Instant,
    pub rendered: u32,
    pub frame_limit: Option<u32>,
    pub fallback: Option<w::TextureView>,
    pub vsync: bool,
    pub pacer: FramePacer,
}

#[cfg(feature = "devtools")]
impl<P: Preview> Session<P> {
    pub fn new(
        events: &ActiveEventLoop,
        title: &str,
        size: [u32; 2],
        setup: P::Setup,
        options: Options,
    ) -> anyhow::Result<Self> {
        let attrs = P::window_attributes(&setup, default_window_attributes(title, size));
        let window = Arc::new(events.create_window(attrs)?);
        let mut descriptor =
            w::InstanceDescriptor::new_with_display_handle(Box::new(events.owned_display_handle()));
        descriptor.flags = gpu::instance_flags();
        let instance = w::Instance::new(descriptor);
        let surface = instance.create_surface(window.clone())?;
        let adapter = gpu::block_on(gpu::request_adapter(
            &instance,
            &w::RequestAdapterOptions {
                compatible_surface: Some(&surface),
                ..Default::default()
            },
        ))?;
        let physical = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let mut config = surface
            .get_default_config(&adapter, physical.width.max(1), physical.height.max(1))
            .context("no surface configuration")?;
        #[cfg(feature = "devtools-capture")]
        {
            config.usage |= caps.usages & w::TextureUsages::COPY_SRC;
        }
        let vsync = options.vsync;
        let frame_limit = options.frames;
        config.present_mode = gpu::pick_present_mode(&caps.present_modes, vsync);
        config.format = caps
            .formats
            .into_iter()
            .find(w::TextureFormat::is_srgb)
            .context("sRGB surface needed")?;
        let mut demo = P::new(
            &adapter,
            config.format,
            [config.width, config.height],
            setup,
            options,
        )?;
        demo.on_scale_factor(window.scale_factor());
        demo.on_window_ready(&window);
        let ready_size = window.inner_size();
        if ready_size.width > 0
            && ready_size.height > 0
            && (ready_size.width != config.width || ready_size.height != config.height)
        {
            config.width = ready_size.width;
            config.height = ready_size.height;
        }
        let device = demo.device().clone();
        let queue = demo.queue().clone();
        surface.configure(&device, &config);
        window.request_redraw();
        Ok(Self {
            window,
            surface,
            config,
            device,
            queue,
            demo,
            last: Instant::now(),
            rendered: 0,
            frame_limit,
            fallback: None,
            vsync,
            pacer: FramePacer::new(),
        })
    }

    pub fn draw(&mut self, events: &ActiveEventLoop) -> anyhow::Result<()> {
        use w::CurrentSurfaceTexture::*;
        let size = self.window.inner_size();
        if size.width == 0
            || size.height == 0
            || (self.pacer.occluded && self.frame_limit.is_none())
        {
            if self.draw_occluded(events)? {
                self.pacer.starved(&self.window);
            } else {
                self.pacer.park();
            }
            return Ok(());
        }
        match self.surface.get_current_texture() {
            Success(frame) | Suboptimal(frame) => {
                self.pacer.hidden = false;
                self.pacer.retry_at = None;
                let now = Instant::now();
                let view = frame.texture.create_view(&Default::default());
                self.demo.draw(&view, now - self.last)?;
                self.last = now;
                self.window.pre_present_notify();
                #[cfg(feature = "devtools-capture")]
                self.demo
                    .inspector()
                    .capture_surface(&self.device, &self.queue, &frame.texture);
                self.queue.present(frame);
                self.fallback = None;
                self.pacer.presented(&self.window, self.vsync);
            }
            Lost | Outdated => {
                self.surface.configure(&self.device, &self.config);
                if (self.pacer.occluded || self.pacer.hidden) && self.frame_limit.is_none() {
                    self.pacer.park();
                } else {
                    self.window.request_redraw();
                }
                return Ok(());
            }
            tex @ (Timeout | Occluded) => {
                // Interactive previews park cleanly on ControlFlow::Wait while occluded so
                // macOS/desktop apps use 0% CPU. A finite frame_limit run keeps pumping via backoff.
                if self.frame_limit.is_none() {
                    let keep_pumping = self.draw_occluded(events)?;
                    if !keep_pumping && (matches!(tex, Occluded) || self.pacer.occluded) {
                        self.pacer.park();
                    } else {
                        self.pacer.starved(&self.window);
                    }
                    return Ok(());
                }
                self.pacer.starved(&self.window);
                let view = self.fallback.get_or_insert_with(|| {
                    offscreen(
                        &self.device,
                        [self.config.width, self.config.height],
                        self.config.format,
                        "covered preview",
                    )
                });
                let now = Instant::now();
                self.demo.draw(view, now - self.last)?;
                self.last = now;
                #[cfg(feature = "devtools-capture")]
                self.demo
                    .inspector()
                    .capture_surface(&self.device, &self.queue, view.texture());
            }
            Validation => bail!("surface validation failed"),
        }
        self.rendered = self.rendered.saturating_add(1);
        if self.frame_limit == Some(self.rendered) {
            events.exit();
        }
        Ok(())
    }

    pub fn install_wake_proxy(&mut self, proxy: Option<&EventLoopProxy<()>>) {
        if let Some(proxy) = proxy {
            let proxy = proxy.clone();
            self.demo.inspector().set_wake_hook(move || {
                let _ = proxy.send_event(());
            });
        }
    }

    pub fn draw_occluded(&mut self, events: &ActiveEventLoop) -> anyhow::Result<bool> {
        #[cfg(feature = "devtools-capture")]
        let mut target = self
            .demo
            .inspector()
            .occluded_target(&self.device, &self.config);
        #[cfg(not(feature = "devtools-capture"))]
        let mut target = {
            let inspector = self.demo.inspector();
            (inspector.has_active_demand() || inspector.recorder.hub.watch.watched())
                .then(|| self.fallback_view())
        };
        if target.is_none() && self.frame_limit.is_some() {
            target = Some(self.fallback_view());
        }
        if let Some(view) = target {
            let now = Instant::now();
            self.demo.draw(&view, now - self.last)?;
            self.last = now;
            #[cfg(feature = "devtools-capture")]
            self.demo
                .inspector()
                .capture_surface(&self.device, &self.queue, view.texture());
            self.rendered = self.rendered.saturating_add(1);
            if self.frame_limit == Some(self.rendered) {
                events.exit();
            }
        }
        Ok(self.demo.inspector().has_active_demand() || self.frame_limit.is_some())
    }

    pub fn fallback_view(&mut self) -> w::TextureView {
        let need = self.fallback.as_ref().is_none_or(|v| {
            let t = v.texture();
            t.width() != self.config.width
                || t.height() != self.config.height
                || t.format() != self.config.format
        });
        if need {
            self.fallback = Some(offscreen(
                &self.device,
                [self.config.width, self.config.height],
                self.config.format,
                "covered preview",
            ));
        }
        self.fallback.clone().unwrap_or_else(|| {
            offscreen(
                &self.device,
                [self.config.width, self.config.height],
                self.config.format,
                "covered preview",
            )
        })
    }

    #[cfg(feature = "devtools-capture")]
    pub fn occluded(&mut self) -> anyhow::Result<()> {
        if let Some(view) = self
            .demo
            .inspector()
            .occluded_target(&self.device, &self.config)
        {
            let now = Instant::now();
            self.demo.draw(&view, now - self.last)?;
            self.last = now;
            self.demo
                .inspector()
                .capture_surface(&self.device, &self.queue, view.texture());
        }
        Ok(())
    }

    pub fn event(&mut self, events: &ActiveEventLoop, event: WindowEvent) -> anyhow::Result<()> {
        self.pacer.window_event(&event);
        match event {
            WindowEvent::CloseRequested => events.exit(),
            WindowEvent::Resized(size) if size.width > 0 && size.height > 0 => {
                self.fallback = None;
                self.config.width = size.width;
                self.config.height = size.height;
                self.surface.configure(&self.device, &self.config);
                self.window.request_redraw();
            }
            WindowEvent::Occluded(false) => self.window.request_redraw(),
            WindowEvent::Occluded(true) => {}
            WindowEvent::RedrawRequested => self.draw(events)?,
            other => {
                if let WindowEvent::ScaleFactorChanged { scale_factor, .. } = &other {
                    self.demo.on_scale_factor(*scale_factor);
                }
                self.demo.input(events, other, self.config.height)?;
            }
        }
        Ok(())
    }
}

#[cfg(feature = "devtools")]
pub struct Host<P: Preview> {
    pub title: String,
    pub size: [u32; 2],
    pub setup: Option<P::Setup>,
    pub options: Option<Options>,
    pub session: Option<Session<P>>,
    pub error: Option<anyhow::Error>,
    pub proxy: Option<EventLoopProxy<()>>,
}

#[cfg(feature = "devtools")]
impl<P: Preview> ApplicationHandler for Host<P> {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        if let (Some(setup), Some(options)) = (self.setup.take(), self.options.take()) {
            match Session::new(events, &self.title, self.size, setup, options) {
                Ok(mut session) => {
                    session.install_wake_proxy(self.proxy.as_ref());
                    self.session = Some(session);
                }
                Err(error) => {
                    self.error = Some(error);
                    events.exit();
                }
            }
        }
    }

    fn user_event(&mut self, events: &ActiveEventLoop, _: ()) {
        if let Some(session) = &mut self.session
            && let Err(error) = session.draw(events)
        {
            self.error = Some(error);
            events.exit();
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

    fn device_event(&mut self, _: &ActiveEventLoop, _: DeviceId, event: DeviceEvent) {
        if let Some(session) = &mut self.session {
            session.demo.device_event(event);
        }
    }

    fn about_to_wait(&mut self, events: &ActiveEventLoop) {
        let Some(session) = &mut self.session else {
            return;
        };
        if session.pacer.about_to_wait_mut(events, session.vsync)
            && let Err(error) = session.draw(events)
        {
            self.error = Some(error);
            events.exit();
        }
    }
}
