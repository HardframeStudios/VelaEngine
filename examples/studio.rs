//! Space toggles animation. Click an object to highlight it. Escape quits.
#[cfg(any(target_arch = "wasm32", target_os = "android", target_os = "ios"))]
fn main() {}
#[cfg(not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")))]
mod common;
#[cfg(not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")))]
fn main() -> common::Result<()> {
    desktop::run()
}

#[cfg(not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")))]
mod desktop {
    use super::common::*;
    use anyhow::Context;
    use std::{
        sync::Arc,
        time::{Duration, Instant},
    };
    use vela::winit::{
        application::ApplicationHandler,
        event::{ElementState, MouseButton, WindowEvent},
        event_loop::{ActiveEventLoop, EventLoop},
        keyboard::{Key, NamedKey},
        window::{Window, WindowId},
    };
    use vela::{
        gpu::{self, wgpu as w},
        prelude::*,
    };
    struct Overlay;
    impl Hook for Overlay {
        type Data<'a> = w::RenderPass<'a>;
    }
    struct Studio {
        window: Arc<Window>,
        surface: w::Surface<'static>,
        config: w::SurfaceConfiguration,
        device: w::Device,
        queue: w::Queue,
        depth: w::TextureView,
        renderer: gpu::Renderer,
        garden: Garden,
        last: Instant,
        paused: bool,
        pointer: Vec2,
        selected: Option<(Object, Vec3)>,
    }
    impl Studio {
        async fn new(events: &ActiveEventLoop) -> Result<Self> {
            let window = Arc::new(
                events.create_window(
                    Window::default_attributes()
                        .with_title("Vela • Sun Garden | Space: pause | Click: select"),
                )?,
            );
            let instance = w::Instance::new(w::InstanceDescriptor::new_with_display_handle(
                Box::new(events.owned_display_handle()),
            ));
            let surface = instance.create_surface(window.clone())?;
            let adapter = instance
                .request_adapter(&w::RequestAdapterOptions {
                    compatible_surface: Some(&surface),
                    ..Default::default()
                })
                .await?;
            let (device, queue) = adapter.request_device(&Default::default()).await?;
            let size = window.inner_size();
            let mut config = surface
                .get_default_config(&adapter, size.width.max(1), size.height.max(1))
                .context("no surface config")?;
            config.format = surface
                .get_capabilities(&adapter)
                .formats
                .into_iter()
                .find(|f| f.is_srgb())
                .context("sRGB surface needed")?;
            surface.configure(&device, &config);
            let depth = gpu::depth_texture(&device, config.width, config.height);
            let renderer = gpu::Renderer::new(&device, config.format, SHADOW);
            let mut garden = Garden::new()?;
            // A plugin gets the real borrowed render pass, not a command facade.
            garden
                .app
                .on::<Overlay>(0, |_, pass| pass.insert_debug_marker("after scene"));
            Ok(Self {
                window,
                surface,
                config,
                device,
                queue,
                depth,
                renderer,
                garden,
                last: Instant::now(),
                paused: false,
                pointer: Vec2::ZERO,
                selected: None,
            })
        }
        fn resize(&mut self) {
            let size = self.window.inner_size();
            if size.width == 0 || size.height == 0 {
                return;
            }
            self.config.width = size.width;
            self.config.height = size.height;
            self.surface.configure(&self.device, &self.config);
            self.depth = gpu::depth_texture(&self.device, size.width, size.height);
        }
        fn select(&mut self) {
            let scene = &mut self.garden.app.world.scene;
            if let Some((id, color)) = self.selected.take()
                && let Some(m) = scene.get_mut::<Mesh>(id)
            {
                m.material.emission = color
            }
            if let Some(hit) = self.garden.view.pick(self.pointer)
                && let Some(m) = scene.get_mut::<Mesh>(hit.object)
            {
                self.selected = Some((hit.object, m.material.emission));
                m.material.emission = Vec3::new(0.4, 0.8, 1.);
            }
        }
        fn draw(&mut self) -> Result<()> {
            let size = self.window.inner_size();
            if size.width == 0 || size.height == 0 {
                return Ok(());
            }
            use w::CurrentSurfaceTexture::*;
            let frame = match self.surface.get_current_texture() {
                Success(frame) => frame,
                Suboptimal(frame) => {
                    drop(frame);
                    self.resize();
                    return Ok(());
                }
                Outdated => {
                    self.resize();
                    return Ok(());
                }
                Timeout | Occluded => return Ok(()),
                Lost | Validation => anyhow::bail!("lost or invalid surface"),
            };
            let now = Instant::now();
            let dt = if self.paused {
                Duration::ZERO
            } else {
                now - self.last
            };
            self.last = now;
            self.garden
                .step(dt, self.config.width, self.config.height)?;
            let target = frame.texture.create_view(&Default::default());
            let mut encoder = self.device.create_command_encoder(&Default::default());
            self.renderer.prepare(
                &self.queue,
                &self.garden.view,
                self.garden.light,
                Some(&self.garden.shadows),
            )?;
            self.renderer.draw_shadows(&mut encoder);
            {
                let mut pass = gpu::begin_pass(&mut encoder, &target, &self.depth, CLEAR);
                self.renderer.draw(&mut pass);
                self.garden.app.emit::<Overlay>(&mut pass);
            }
            self.queue.submit([encoder.finish()]);
            self.window.pre_present_notify();
            self.queue.present(frame);
            Ok(())
        }
    }
    #[derive(Default)]
    struct Host {
        studio: Option<Studio>,
        error: Option<anyhow::Error>,
        frames: Option<u32>,
    }
    impl ApplicationHandler for Host {
        fn resumed(&mut self, events: &ActiveEventLoop) {
            if self.studio.is_none() {
                match pollster::block_on(Studio::new(events)) {
                    Ok(s) => {
                        s.window.request_redraw();
                        self.studio = Some(s)
                    }
                    Err(e) => {
                        self.error = Some(e);
                        events.exit()
                    }
                }
            }
        }
        fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
            let Some(s) = &mut self.studio else { return };
            match event {
                WindowEvent::CloseRequested => events.exit(),
                WindowEvent::Resized(_) => {
                    s.resize();
                    s.window.request_redraw()
                }
                WindowEvent::CursorMoved { position, .. } => {
                    s.pointer = Vec2::new(
                        2. * position.x as f32 / s.config.width as f32 - 1.,
                        1. - 2. * position.y as f32 / s.config.height as f32,
                    )
                }
                WindowEvent::MouseInput {
                    state: ElementState::Pressed,
                    button: MouseButton::Left,
                    ..
                } => s.select(),
                WindowEvent::KeyboardInput { event, .. }
                    if event.state.is_pressed() && !event.repeat =>
                {
                    match event.logical_key {
                        Key::Named(NamedKey::Escape) => events.exit(),
                        Key::Named(NamedKey::Space) => s.paused = !s.paused,
                        _ => {}
                    }
                }
                WindowEvent::RedrawRequested => {
                    if let Err(e) = s.draw() {
                        self.error = Some(e);
                        events.exit();
                        return;
                    }
                    if let Some(n) = self.frames.as_mut() {
                        *n = n.saturating_sub(1);
                        if *n == 0 {
                            events.exit();
                            return;
                        }
                    }
                    s.window.request_redraw();
                }
                _ => {}
            }
        }
    }
    pub fn run() -> Result<()> {
        let mut host = Host {
            frames: std::env::args().nth(1).map(|s| s.parse()).transpose()?,
            ..Default::default()
        };
        EventLoop::new()?.run_app(&mut host)?;
        if let Some(e) = host.error {
            return Err(e);
        }
        Ok(())
    }
}
