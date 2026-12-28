//! Vela subsystems without App/Scene: winit + wgpu 30, custom GLSL contract,
//! HDR reverse-Z sphere, PostProcessor (TAA), HUD and metrics-only DevTools.
//! cargo run --example embedded
//! cargo run --example embedded -- --headless [--frames N]
//! DevTools: Pause / Step (one tick, stays paused) / Resume; edits are rejected.

pub mod window;

use anyhow::{Context, Result, bail};
use std::{fmt::Write as _, time::Instant};
use vela::{
    devtools::{Action, Command, Error, Frame, Inspector, json, web},
    diagnostics::FrameTimes,
    glam::camera::rh::view::look_at_mat4,
    gpu::{self, wgpu as w},
    hud::Hud,
    post::{PostFrame, PostInputs, PostProcessor, PostSettings, graph},
    prelude::*,
    shader::{StageMask, compile_glsl_str},
};

pub const SIZE: [u32; 2] = [1280, 720];
pub const DEPTH: w::TextureFormat = w::TextureFormat::R32Float;
pub const FOV: f32 = 50.0;
pub const NEAR: f32 = 0.1;
pub const FAR: f32 = 64.0;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Uniform {
    pub camera: [[f32; 4]; 4], // camera-to-world
    pub time: [f32; 4],        // seconds, jitter uv x/y, tan(fov / 2)
    pub viewport: [f32; 4],    // width, height, near, far
}

pub struct Options {
    pub headless: bool,
    pub frames: Option<u32>,
}

impl Options {
    pub fn parse() -> Result<Self> {
        let mut opts = Self {
            headless: false,
            frames: None,
        };
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--headless" => opts.headless = true,
                "--frames" => {
                    let value = args
                        .next()
                        .with_context(|| format!("{arg} requires a value"))?;
                    opts.frames = Some(value.parse().with_context(|| format!("invalid {value}"))?);
                }
                _ => bail!("usage: embedded [--headless] [--frames N]"),
            }
        }
        if opts.frames == Some(0) {
            bail!("--frames must be positive");
        }
        Ok(opts)
    }
}

pub fn images(device: &w::Device, extent: [u32; 2]) -> (w::TextureView, w::TextureView) {
    (
        graph::image(device, "embedded hdr", extent, false),
        graph::image_with_format(device, "embedded depth", extent, false, DEPTH),
    )
}

pub struct Renderer {
    pub device: w::Device,
    pub queue: w::Queue,
    pub pipeline: w::RenderPipeline,
    pub uniform: w::Buffer,
    pub frame_group: w::BindGroup,
    pub post: PostProcessor,
    pub hud: Hud,
    pub color: w::TextureView,
    pub depth: w::TextureView,
    pub extent: [u32; 2],
}

impl Renderer {
    pub fn new(adapter: &w::Adapter, format: w::TextureFormat, extent: [u32; 2]) -> Result<Self> {
        let (device, queue) = pollster::block_on(gpu::request_device(adapter))?;
        let contract = ShaderContract::new("embedded")
            .uniform(
                0,
                0,
                "f",
                StageMask::VERTEX_FRAGMENT,
                Some(size_of::<Uniform>() as u64),
            )
            .vertex_entry("scene_vs")
            .fragment_entry("scene_fs");
        let layout = contract.create_bind_group_layout(&device, 0, Some("embedded frame"));
        let shader = compile_glsl_str(include_str!("scene.glsl"), &[], contract)?
            .create_shader_module(&device, Some("embedded scene"));
        let uniform = device.create_buffer(&w::BufferDescriptor {
            label: Some("embedded frame"),
            size: size_of::<Uniform>() as u64,
            usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let frame_group = device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("embedded frame"),
            layout: &layout,
            entries: &[w::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("embedded scene"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let color_target = |format| {
            Some(w::ColorTargetState {
                format,
                blend: None,
                write_mask: w::ColorWrites::ALL,
            })
        };
        let pipeline = device.create_render_pipeline(&w::RenderPipelineDescriptor {
            label: Some("embedded scene"),
            layout: Some(&pipeline_layout),
            vertex: w::VertexState {
                module: &shader,
                entry_point: Some("scene_vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(w::FragmentState {
                module: &shader,
                entry_point: Some("scene_fs"),
                compilation_options: Default::default(),
                targets: &[color_target(graph::HDR), color_target(DEPTH)],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let mut settings = PostSettings::default();
        settings.bloom.strength = 0.22;
        settings.lens.vignette = 0.22;
        let post = PostProcessor::new(&device, format, settings);
        let hud = Hud::with_depth_format(&device, format, None);
        // Post's depth_tex is a plain float texture2D, so reverse-Z is a float color target.
        let (color, depth) = images(&device, extent);
        Ok(Self {
            device,
            queue,
            pipeline,
            uniform,
            frame_group,
            post,
            hud,
            color,
            depth,
            extent,
        })
    }

    pub fn draw(
        &mut self,
        target: &w::TextureView,
        time: f32,
        dt: f32,
        text: &str,
    ) -> Result<PostFrame> {
        let size = target.texture().size();
        let extent = [size.width, size.height];
        if extent != self.extent {
            (self.color, self.depth) = images(&self.device, extent);
            self.extent = extent;
        }
        let aspect = extent[0] as f32 / extent[1] as f32;
        let angle = time * 0.22;
        let eye = Vec3::new(
            angle.cos() * 3.6,
            1.15 + 0.25 * (time * 0.5).sin(),
            angle.sin() * 3.6,
        );
        let view = look_at_mat4(eye, Vec3::new(0.0, 0.45, 0.0), Vec3::Y);
        let projection = Camera::perspective(FOV, NEAR, FAR).projection_matrix(aspect)?;
        let jitter = self.post.jitter_uv(extent);
        let data = Uniform {
            camera: view.inverse().to_cols_array_2d(),
            time: [time, jitter.x, jitter.y, (FOV.to_radians() * 0.5).tan()],
            viewport: [extent[0] as f32, extent[1] as f32, NEAR, FAR],
        };
        self.queue
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(&data));

        let attachment = |view, load| {
            Some(w::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load,
                    store: w::StoreOp::Store,
                },
            })
        };
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let clear = w::LoadOp::Clear(w::Color::TRANSPARENT);
            let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                label: Some("embedded scene"),
                color_attachments: &[
                    attachment(&self.color, clear),
                    attachment(&self.depth, clear),
                ],
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.frame_group, &[]);
            pass.draw(0..3, 0..1);
        }
        // The shader subtracts jitter from ray UV. Reprojection needs the original camera.
        let camera = PostFrame {
            projection,
            view,
            jitter_uv: jitter,
            delta_seconds: dt,
            ..Default::default()
        };
        self.post.encode(
            &self.queue,
            &mut encoder,
            PostInputs {
                color: &self.color,
                depth: &self.depth,
                velocity: None,
                target,
            },
            camera,
        );
        {
            let scale = (extent[1] as f32 / 360.0).clamp(1.0, 3.0).floor();
            self.hud.begin(extent[0], extent[1]);
            self.hud
                .text([16.0, 14.0], scale, [230, 242, 255, 255], text);
            self.hud
                .render_overlay(&mut encoder, &self.device, &self.queue, target);
        }
        self.queue.submit([encoder.finish()]);
        Ok(camera)
    }
}

/// Owner thread: keep drawing while paused, and acknowledge a control only after publication.
pub struct Demo {
    pub renderer: Renderer,
    pub inspector: Inspector,
    pub server: Option<web::Server>,
    pub timing: FrameTimes<120>,
    pub last: Instant,
    pub frame: u64,
    pub tick: u64,
    pub time: f32,
    pub hud: String,
}

impl Demo {
    pub fn new(adapter: &w::Adapter, format: w::TextureFormat, extent: [u32; 2]) -> Result<Self> {
        Self::new_with_mode(adapter, format, extent, false)
    }

    pub fn new_with_mode(
        adapter: &w::Adapter,
        format: w::TextureFormat,
        extent: [u32; 2],
        headless: bool,
    ) -> Result<Self> {
        let renderer = Renderer::new(adapter, format, extent)?;
        let inspector = Inspector::new(32);
        let server = if headless {
            None
        } else {
            let srv = web::listen_with_fallback(inspector.hub(), None)?;
            eprintln!("DevTools: http://{}/", srv.addr);
            Some(srv)
        };
        Ok(Self {
            renderer,
            inspector,
            server,
            timing: FrameTimes::default(),
            last: Instant::now(),
            frame: 0,
            tick: 0,
            time: 0.,
            hud: String::with_capacity(96),
        })
    }

    pub fn render(&mut self, target: &w::TextureView, fixed_dt: Option<f32>) -> Result<()> {
        let now = Instant::now();
        let wall = now - self.last;
        self.last = now;
        self.timing.record(wall);
        let stats = self.timing.summary();
        let mut reply = None;
        let mut step = false;
        if let Some(req) = self.inspector.recorder.pending() {
            match req.command {
                Command::Control(action) => {
                    self.inspector.set_paused(!matches!(action, Action::Resume));
                    step = matches!(action, Action::Step);
                    reply = Some(req.reply);
                }
                Command::Edit(_) => {
                    let _ = req
                        .reply
                        .send(Err(Error::msg("metrics-only host has no editable scene")));
                }
                Command::Custom { name, .. } => {
                    let _ = req
                        .reply
                        .send(Err(Error::msg(format!("unknown custom command: {name}"))));
                }
            }
        }
        let paused = self.inspector.paused;
        let dt = if step {
            1. / 60.
        } else if paused {
            0.
        } else {
            fixed_dt.unwrap_or(wall.as_secs_f32().min(0.1))
        };
        if !paused || step {
            self.tick += 1;
            self.time += dt;
        }
        self.frame += 1;
        self.hud.clear();
        let state = if paused { "PAUSED" } else { "RUNNING" };
        write!(
            self.hud,
            "VELA EMBEDDED\nFPS {:3.0}  {:5.2} ms\nTICK {}  {state}",
            stats.fps, stats.mean_ms, self.tick
        )?;
        let camera = self.renderer.draw(target, self.time, dt, &self.hud)?;

        #[cfg(feature = "devtools-capture")]
        self.inspector.capture_surface(
            &self.renderer.device,
            &self.renderer.queue,
            target.texture(),
        );
        let recorder = &mut self.inspector.recorder;
        if reply.is_some() || recorder.sequence == 0 || recorder.hub.watch.watched() {
            let mut frame = Frame::default();
            frame.sample.frame = self.frame;
            frame.sample.tick = self.tick;
            frame.sample.elapsed_ms = f64::from(self.time) * 1000.;
            frame.sample.dt_ms = f64::from(dt) * 1000.;
            frame.sample.wall_ms = wall.as_secs_f64() * 1000.;
            frame.camera = "orbit".into();
            frame.eye = camera.view.inverse().w_axis.truncate().to_array();
            frame.clip = (camera.projection * camera.view).to_cols_array();
            frame.size = Some(self.renderer.extent);
            frame.metric("FPS", stats.fps).metric("Tick", self.tick);
            let capture = recorder.publish(frame, paused);
            if let Some(tx) = reply {
                let _ = tx.send(Ok(json!({"capture": capture, "paused": paused, "frame": self.frame, "tick": self.tick})));
            }
        }
        Ok(())
    }
}

pub fn headless(options: Options) -> Result<()> {
    let instance = w::Instance::new(gpu::instance_descriptor());
    let adapter = pollster::block_on(gpu::request_adapter(&instance, &Default::default()))?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let mut demo = Demo::new_with_mode(&adapter, format, SIZE, true)?;
    let target = graph::image_with_usage(
        &demo.renderer.device,
        "headless",
        SIZE,
        format,
        w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
    );
    let frames = options.frames.unwrap_or(8);
    for _ in 0..frames {
        demo.render(&target, Some(1. / 60.))?;
    }
    demo.renderer
        .device
        .poll(w::PollType::wait_indefinitely())?;
    println!(
        "embedded | {} | {frames} frames completed",
        adapter.get_info().name
    );
    Ok(())
}

fn main() -> Result<()> {
    let options = Options::parse()?;
    if options.headless {
        headless(options)
    } else {
        window::run(options)
    }
}
