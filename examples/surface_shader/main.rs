//! cargo run --release --example surface_shader
//! A rug whose pile leans to and fro, drawn by a function of this example inside the lighting
//! pipeline: `rug.glsl`. The rug on the floor is one mesh, the rolled one is made of clusters.
//! On the right a dark passage through glass, which mirrors the window behind the camera.
//! Space holds the camera, `S` switches the function off and on, `V` goes to the glass.
//! `--headless [--frames N] [--view rug|glass] [--plain] [--opacity 0..1] [--output PNG]`:
//! prints the GPU time of both views and saves the asked one,
//! `--benchmark [--save]`.
#[path = "../garden_sim/report.rs"]
pub mod report;
pub mod scene;

use anyhow::{Context, Result, bail, ensure};
use std::time::{Duration, Instant};
use vela::{
    devtools::{LiveBridge, LiveTarget, json},
    diagnostics::FrameTimes,
    gpu::{self, wgpu as w},
    hud::Hud,
    lighting::{
        LightingPipeline, STAGE_SSR, gpu_surface::SurfaceState, surface_shader::SurfaceShader,
    },
    prelude::*,
    preview::{FrameTick, WindowConfig, WindowHost, run_window_with},
    winit::{
        event::WindowEvent,
        event_loop::ActiveEventLoop,
        keyboard::{Key, NamedKey},
    },
};

pub const SIZE: [u32; 2] = [1280, 720];
/// Seconds from one end of the camera's swing to the other and back.
pub const CYCLE: f32 = 16.;
/// The only entry of the material table.
pub const GLASS: u32 = 0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum View {
    #[default]
    Rug,
    Glass,
}

#[derive(Clone)]
pub struct Options {
    pub headless: bool,
    pub benchmark: bool,
    pub save: bool,
    pub plain: bool,
    pub view: View,
    pub opacity: f32,
    pub frames: Option<u32>,
    pub output: Option<String>,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            headless: false,
            benchmark: false,
            save: false,
            plain: false,
            view: View::Rug,
            opacity: 0.12,
            frames: None,
            output: None,
        }
    }
}
impl Options {
    pub fn parse() -> Result<Self> {
        let mut o = Self::default();
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            let mut value = || args.next().with_context(|| format!("{arg} needs a value"));
            match arg.as_str() {
                "--headless" => o.headless = true,
                "--benchmark" => (o.benchmark, o.headless) = (true, true),
                "--save" => o.save = true,
                "--plain" => o.plain = true,
                "--view" => {
                    o.view = match value()?.as_str() {
                        "rug" => View::Rug,
                        "glass" => View::Glass,
                        other => bail!("unknown view: {other}"),
                    }
                }
                "--opacity" => o.opacity = value()?.parse()?,
                "--frames" => o.frames = Some(value()?.parse()?),
                "--output" => o.output = Some(value()?),
                _ => bail!("unknown option: {arg}"),
            }
        }
        ensure!(o.frames != Some(0), "--frames must be positive");
        Ok(o)
    }
}

pub struct Demo {
    pub device: w::Device,
    pub queue: w::Queue,
    pub pipe: LightingPipeline,
    pub hud: Hud,
    pub scene: Scene,
    pub objects: scene::Objects,
    pub view: View,
    /// The resolve with the function while the frame is drawn without it.
    pub spare: Option<SurfaceState>,
    pub compile_ms: f64,
    /// Part of the camera's swing, 0..1.
    pub swing: f32,
    pub time: Time,
    pub paused: bool,
    pub frames: FrameTimes<120>,
    pub devtools: LiveBridge,
}

impl Demo {
    pub fn new(
        adapter: &w::Adapter,
        format: w::TextureFormat,
        [width, height]: [u32; 2],
        opts: &Options,
    ) -> Result<Self> {
        let (device, queue) = pollster::block_on(gpu::request_device(adapter))?;
        let mut pipe = LightingPipeline::new(&device, &queue, format, width, height, 1024);
        pipe.settings.set_stage(STAGE_SSR, true);
        pipe.set_materials(scene::glass(&device, &queue, opts.opacity)?)?;
        scene::environment(&mut pipe, &queue)?;
        let mut scene = Scene::new();
        scene.background = Vec3::splat(0.02);
        let objects = scene::build(&mut scene)?;
        for (id, rug) in (0..).zip(objects.rugs) {
            let mesh = scene.get_mut::<Mesh>(rug).context("rug")?;
            mesh.surface_detail = SurfaceDetail::App(id);
        }
        // An application that ships does this in its build script.
        let start = Instant::now();
        let shader = SurfaceShader::compile(include_str!("rug.glsl"))?;
        let compile_ms = start.elapsed().as_secs_f64() * 1e3;
        let inputs = scene::inputs(&device, &queue)?;
        pipe.renderer.set_surface_shader(Some((&shader, inputs)));
        let hud = Hud::new(&device, format);
        let mut devtools = LiveBridge::start(90, None, opts.headless, Duration::from_millis(250))?;
        devtools.pause_on_edit = false;
        let mut demo = Self {
            device,
            queue,
            pipe,
            hud,
            scene,
            objects,
            view: opts.view,
            spare: None,
            compile_ms,
            swing: 0.,
            time: Time::default(),
            paused: opts.headless,
            frames: FrameTimes::default(),
            devtools,
        };
        demo.show_function(!opts.plain);
        Ok(demo)
    }

    pub fn has_function(&self) -> bool {
        self.pipe.renderer.surface.is_some()
    }

    /// Swap the state instead of building it again.
    pub fn show_function(&mut self, on: bool) {
        if on != self.has_function() {
            std::mem::swap(&mut self.spare, &mut self.pipe.renderer.surface);
        }
    }

    pub fn place_camera(&mut self) -> Result<()> {
        let sway = (self.swing * std::f32::consts::TAU).sin();
        let (eye, look) = match self.view {
            View::Rug => (
                Vec3::new(-0.4 + 2.2 * sway, 1.7, 4.3),
                Vec3::new(-0.3, 0.1, -0.6),
            ),
            View::Glass => (
                Vec3::new(1.6 + 0.8 * sway, 1.5, 1.4),
                Vec3::new(2.2, 1.2, -3.),
            ),
        };
        let camera = self.scene.transform_mut(self.objects.camera)?;
        *camera = Transform::default();
        camera.position = eye;
        camera.look_at(look, Vec3::Y);
        Ok(())
    }

    pub fn draw(&mut self, target: &w::TextureView, dt: Duration) -> Result<()> {
        let (step, _) = self
            .devtools
            .poll_command(&mut self.scene, &mut self.paused);
        self.frames.record(dt);
        self.time.delta = dt;
        self.time.elapsed += dt;
        self.time.frame += 1;
        if !self.paused || step {
            self.swing = (self.swing + dt.as_secs_f32() / CYCLE).fract();
        }
        self.place_camera()?;
        let fps = self.frames.summary().fps;
        let gpu_ms = self.pipe.extractor.telemetry.timings.total_ms();
        let gpu = gpu_ms.map_or("--".into(), |ms| format!("{ms:.2} ms"));
        let resolve_ms = self.pipe.extractor.telemetry.timings.lighting_ms;
        let function = if self.has_function() { "on" } else { "off" };
        let status = format!("rug.glsl {function} | {fps:.0} fps | GPU {gpu}");
        let hud = &mut self.hud;
        let camera = self.objects.camera;
        self.pipe
            .render_with(&self.queue, &mut self.scene, camera, target, |encoder| {
                let size = target.texture().size();
                hud.begin(size.width, size.height);
                hud.text([14., 12.], 1., [240, 236, 226, 255], &status);
                let keys = "Space hold  S function on or off  V rug or glass  Esc quit";
                hud.text([14., 30.], 1., [190, 190, 190, 255], keys);
                hud.render_overlay(encoder, &self.device, &self.queue, target);
            })?;
        let target = LiveTarget {
            scene: &self.scene,
            time: self.time,
            camera,
            view: &self.pipe.list,
            paused: self.paused,
        };
        let compile_ms = self.compile_ms;
        self.devtools.publish(&target, |frame| {
            frame.sample.wall_ms = dt.as_secs_f64() * 1e3;
            frame.sample.render_ms = gpu_ms.unwrap_or_default();
            frame
                .metric("Application", "Surface shader")
                .metric("Function", function)
                .metric("Compiled at start (ms)", compile_ms)
                .metric("GPU resolve (ms)", resolve_ms)
                .metric("GPU total (ms)", gpu_ms);
        });
        Ok(())
    }
}

impl WindowHost for Demo {
    fn device(&self) -> &w::Device {
        &self.device
    }
    fn queue(&self) -> &w::Queue {
        &self.queue
    }
    fn draw(&mut self, tick: FrameTick<'_>) -> Result<()> {
        Self::draw(self, tick.target, tick.dt)
    }
    fn event(&mut self, events: &ActiveEventLoop, event: WindowEvent, _: [u32; 2]) -> Result<()> {
        let WindowEvent::KeyboardInput { event, .. } = event else {
            return Ok(());
        };
        if !event.state.is_pressed() || event.repeat {
            return Ok(());
        }
        match event.logical_key.as_ref() {
            Key::Named(NamedKey::Escape) => events.exit(),
            Key::Named(NamedKey::Space) => self.paused = !self.paused,
            Key::Character("s" | "S") => self.show_function(!self.has_function()),
            Key::Character("v" | "V") => {
                self.view = match self.view {
                    View::Rug => View::Glass,
                    View::Glass => View::Rug,
                }
            }
            _ => (),
        }
        Ok(())
    }
}

/// Median GPU time of `frames` frames. `None` where the device has no timestamps.
pub fn gpu_ms(demo: &mut Demo, view: &w::TextureView, frames: u32) -> Result<Option<f64>> {
    let mut samples = Vec::with_capacity(frames as usize);
    for _ in 0..frames {
        demo.draw(view, Duration::from_millis(16))?;
        demo.device.poll(w::PollType::wait_indefinitely())?;
        samples.extend(demo.pipe.renderer.poll_timings().total_ms());
    }
    samples.sort_unstable_by(f64::total_cmp);
    Ok(samples.get(samples.len() / 2).copied())
}

/// Median GPU time of the scene without and with the function, in turns.
pub fn measure(
    demo: &mut Demo,
    view: &w::TextureView,
    frames: u32,
) -> Result<vela::devtools::Value> {
    const TURNS: u32 = 8;
    const WARMUP: u32 = 12;
    let mut samples: [[Vec<f64>; 3]; 2] = Default::default();
    for turn in 0..2 * TURNS {
        let function = turn % 2 == 1;
        demo.show_function(function);
        for frame in 0..WARMUP + frames / TURNS {
            demo.draw(view, Duration::from_millis(16))?;
            demo.device.poll(w::PollType::wait_indefinitely())?;
            let t = demo.pipe.renderer.poll_timings();
            if frame >= WARMUP {
                let of = &mut samples[usize::from(function)];
                for (list, ms) in of
                    .iter_mut()
                    .zip([t.prepass_ms, t.lighting_ms, t.total_ms()])
                {
                    list.extend(ms);
                }
            }
        }
    }
    let mut medians = samples.iter_mut().map(|mode| {
        let [prepass, lighting, total] = mode.each_mut().map(|list| {
            list.sort_unstable_by(f64::total_cmp);
            list.get(list.len() / 2).copied()
        });
        json!({ "prepass_ms": prepass, "lighting_ms": lighting, "gpu_ms": total })
    });
    let (plain, function) = (medians.next(), medians.next());
    Ok(json!({
        "frames": frames, "resolution": SIZE, "compile_ms": demo.compile_ms,
        "plain": plain, "function": function,
    }))
}

pub fn main() -> Result<()> {
    let opts = Options::parse()?;
    if !opts.headless && opts.output.is_none() {
        let config = WindowConfig {
            title: "Vela / Surface shader".into(),
            size: SIZE,
            vsync: true,
            frames: opts.frames,
            ..Default::default()
        };
        return run_window_with(config, move |adapter, format, size| {
            Demo::new(adapter, format, size, &opts)
        });
    }
    let instance = w::Instance::new(gpu::instance_descriptor());
    let adapter = pollster::block_on(instance.request_adapter(&w::RequestAdapterOptions {
        power_preference: w::PowerPreference::HighPerformance,
        ..Default::default()
    }))?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let mut demo = Demo::new(&adapter, format, SIZE, &opts)?;
    let target = demo.device.create_texture(&w::TextureDescriptor {
        label: Some("surface shader"),
        size: w::Extent3d {
            width: SIZE[0],
            height: SIZE[1],
            depth_or_array_layers: 1,
        },
        format,
        dimension: w::TextureDimension::D2,
        mip_level_count: 1,
        sample_count: 1,
        usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    if opts.benchmark {
        let payload = measure(&mut demo, &view, opts.frames.unwrap_or(480))?;
        println!("{payload}");
        if opts.save {
            report::save_section(report::SaveRequest {
                info: &adapter.get_info(),
                resolution: SIZE,
                key: "surface_shader",
                payload,
                explicit_path: None,
                save_auto: true,
            })?;
        }
        return Ok(());
    }
    // Both views, the asked one last: `vela-compare` then judges the glass as well.
    let other = match opts.view {
        View::Rug => View::Glass,
        View::Glass => View::Rug,
    };
    let frames = opts.frames.unwrap_or(8);
    let mut medians = [None; 2];
    for (at, median) in [other, opts.view].into_iter().zip(&mut medians) {
        demo.view = at;
        *median = gpu_ms(&mut demo, &view, frames)?;
    }
    if let Some(path) = &opts.output {
        vela::devtools::readback::save_image(&demo.device, &demo.queue, &target, path)?;
    }
    println!("rug.glsl compiled in {:.0} ms", demo.compile_ms);
    if let [Some(first), Some(asked)] = medians {
        let (sum, view) = (first + asked, opts.view);
        println!("gpu {sum:.3} ms: {other:?} {first:.3} ms, {view:?} {asked:.3} ms");
    }
    Ok(())
}
