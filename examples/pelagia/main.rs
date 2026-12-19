//! cargo run --release --example pelagia --features pelagia
//! 1/2/3 water, J jets, click to pulse, right-drag to orbit, wheel to zoom.
//! --mode ocean --output /tmp/basin.ppm --frames 60 | --benchmark --save
#[path = "../atom_sim/readback.rs"]
mod readback;
mod render;
#[path = "../garden_sim/report.rs"]
pub mod report;
mod tank;
#[path = "../afterlight/window.rs"]
mod window;
use anyhow::{Context, Result, bail, ensure};
use std::time::{Duration, Instant};
use tank::{MODES, Tank};
use vela::{
    devtools::{Inspector, json, web},
    gpu::{self, wgpu as w},
    prelude::*,
    winit::{
        event::{MouseButton, MouseScrollDelta, WindowEvent},
        event_loop::ActiveEventLoop,
        keyboard::{KeyCode, PhysicalKey},
    },
};

const SIZE: [u32; 2] = [1600, 900];
const TITLE: &str = "Vela / Pelagia   ·   Wave laboratory";
#[derive(Default)]
struct Options {
    frames: Option<u32>,
    mode: usize,
    vsync: bool,
    headless: bool,
    benchmark: bool,
    save: bool,
    no_hud: bool,
    output: Option<String>,
}
impl Options {
    fn parse() -> Result<Self> {
        let mut o = Self {
            mode: 1,
            ..Self::default()
        };
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            let mut value = || {
                args.next()
                    .with_context(|| format!("missing value for {arg}"))
            };
            match arg.as_str() {
                "--mode" => {
                    let mode = value()?;
                    o.mode = MODES
                        .iter()
                        .position(|m| m.eq_ignore_ascii_case(&mode))
                        .context("expected lake, ocean or river")?;
                }
                "--frames" => o.frames = Some(value()?.parse()?),
                "--vsync" => o.vsync = true,
                "--headless" => o.headless = true,
                "--benchmark" => o.benchmark = true,
                "--save" => o.save = true,
                "--output" => o.output = Some(value()?),
                "--no-hud" => o.no_hud = true,
                _ => bail!("unknown option {arg}"),
            }
        }
        ensure!(
            o.frames.is_none_or(|n| (1..=1_000_000).contains(&n)),
            "invalid frame count"
        );
        ensure!(!o.save || o.benchmark, "--save requires --benchmark");
        o.headless |= o.benchmark || o.output.is_some();
        Ok(o)
    }
}
#[derive(Default)]
struct Input {
    cursor: Option<Vec2>,
    dragging: bool,
    orbit: bool,
}
impl Input {
    fn handle(
        &mut self,
        demo: &mut Chamber,
        events: &ActiveEventLoop,
        event: WindowEvent,
        _height: u32,
    ) -> Result<()> {
        let tank = demo.app.world.resources.get_mut::<Tank>().context("tank")?;
        match event {
            WindowEvent::KeyboardInput { event, .. }
                if event.state.is_pressed() && !event.repeat =>
            {
                if let PhysicalKey::Code(key) = event.physical_key {
                    match key {
                        KeyCode::Escape => events.exit(),
                        KeyCode::Digit1 => tank.select(0),
                        KeyCode::Digit2 => tank.select(1),
                        KeyCode::Digit3 => tank.select(2),
                        KeyCode::Space => tank.paused = !tank.paused,
                        KeyCode::KeyJ => tank.jets = !tank.jets,
                        KeyCode::KeyH => demo.opts.no_hud = !demo.opts.no_hud,
                        _ => (),
                    }
                }
            }
            WindowEvent::Focused(false) | WindowEvent::CursorLeft { .. } => *self = Self::default(),
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Right,
                ..
            } => self.orbit = state.is_pressed(),
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => {
                self.dragging = state.is_pressed();
                if self.dragging
                    && let Some(p) = self.cursor
                {
                    demo.pulse(p)?;
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let p = Vec2::new(position.x as f32, position.y as f32);
                if self.orbit
                    && let Some(last) = self.cursor
                {
                    demo.yaw -= (p.x - last.x) * 0.005;
                    demo.pitch = (demo.pitch + (p.y - last.y) * 0.005).clamp(0.12, 1.52);
                }
                if self.dragging {
                    demo.pulse(p)?;
                }
                self.cursor = Some(p);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let dy = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y * 0.1,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 * 0.002,
                };
                demo.distance = (demo.distance * (-dy).exp()).clamp(7., 40.);
            }
            _ => (),
        }
        Ok(())
    }
}
struct Chamber {
    renderer: render::Renderer,
    opts: Options,
    clock: Time,
    app: App,
    camera: Object,
    list: RenderList,
    inspector: Inspector,
    _server: Option<web::Server>,
    yaw: f32,
    pitch: f32,
    distance: f32,
    fps: f32,
}
impl Chamber {
    fn new(
        adapter: &w::Adapter,
        format: w::TextureFormat,
        size: [u32; 2],
        opts: Options,
    ) -> Result<Self> {
        let renderer = render::Renderer::new(adapter, format, size)?;
        let mut app = App::new();
        let camera = app
            .world
            .scene
            .add("Hydrograph")
            .with(Camera::perspective(34., 0.1, 100.))
            .id();
        app.world.scene.spawn("Pelagia / 12 m basin");
        app.world.resources.insert(Tank::new(opts.mode)?);
        app.add_system(Stage::FixedUpdate, Tank::system);
        let inspector = Inspector::new(32);
        let server = if opts.headless {
            None
        } else {
            let server = web::listen_with_fallback(inspector.hub(), None)?;
            eprintln!("DevTools http://{}/", server.addr);
            Some(server)
        };
        Ok(Self {
            renderer,
            opts,
            clock: Time::default(),
            app,
            camera,
            list: RenderList::new(),
            inspector,
            _server: server,
            yaw: 0.53,
            pitch: 0.405,
            distance: 23.4,
            fps: 60.,
        })
    }
    fn pulse(&mut self, p: Vec2) -> Result<()> {
        let size = self.renderer.depth.texture().size();
        let uv = p / Vec2::new(size.width as f32, size.height as f32);
        let target = self
            .list
            .view_projection()
            .inverse()
            .project_point3(Vec3::new(uv.x * 2. - 1., 1. - uv.y * 2., 0.5));
        let eye = self.list.eye();
        let d = target - eye;
        if d.y < -1e-6 {
            let at = eye - d * (eye.y / d.y);
            self.app
                .world
                .resources
                .get_mut::<Tank>()
                .context("tank")?
                .disturb(Vec2::new(at.x, at.z));
        }
        Ok(())
    }
    fn draw(&mut self, target: &w::TextureView, dt: Duration) -> Result<()> {
        let size = target.texture().size();
        let focus = Vec3::NEG_Y * 0.73;
        let camera = self.app.world.scene.transform_mut(self.camera)?;
        camera.position = focus
            + Quat::from_rotation_y(self.yaw)
                * Quat::from_rotation_x(-self.pitch)
                * Vec3::Z
                * self.distance;
        camera.look_at(focus, Vec3::Y);
        let captured = self.inspector.update(&mut self.app, dt, |app, probe| {
            self.list
                .extract(&app.world.scene, self.camera, size.width, size.height)?;
            let mut frame = probe.capture(&app.world, self.camera, &self.list)?;
            if let Some(t) = app.world.resources.get::<Tank>() {
                frame
                    .metric("Particles", t.live())
                    .metric("Impacts", t.impacts)
                    .metric("Waves (ms)", t.wave_ms)
                    .metric("Simulation (ms)", t.sim_ms);
            }
            Ok::<_, vela::view::ViewError>(frame)
        })?;
        if !captured {
            self.list.capture(
                &mut self.app.world.scene,
                self.camera,
                size.width,
                size.height,
            )?;
        }
        let tank = self.app.world.resources.get::<Tank>().context("tank")?;
        self.fps += (1. / dt.as_secs_f32().max(0.0001) - self.fps) * 0.085;
        self.renderer.hud.begin(size.width, size.height);
        if !self.opts.no_hud {
            render::telemetry(
                &mut self.renderer.hud,
                tank,
                [size.width, size.height],
                (!self.opts.headless).then_some(self.fps),
            );
        }
        self.renderer.draw(target, &self.list, tank);
        self.clock.frame += 1;
        Ok(())
    }
}
fn main() -> Result<()> {
    let opts = Options::parse()?;
    if !opts.headless {
        return window::run(opts);
    }
    let instance = w::Instance::new(gpu::instance_descriptor());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let mut demo = Chamber::new(&adapter, format, SIZE, opts)?;
    let target = demo.renderer.device.create_texture(&w::TextureDescriptor {
        label: Some("Pelagia"),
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
    let frames = demo
        .opts
        .frames
        .unwrap_or(if demo.opts.benchmark { 180 } else { 60 });
    let warmup = if demo.opts.benchmark { 12 } else { 0 };
    let dt = demo.app.schedule.fixed;
    let mut samples = Vec::with_capacity(frames as usize);
    for frame in 0..frames + warmup {
        let start = Instant::now();
        demo.draw(&view, dt)?;
        demo.renderer
            .device
            .poll(w::PollType::wait_indefinitely())?;
        if frame >= warmup {
            let t = demo.app.world.resources.get::<Tank>().context("tank")?;
            samples.push([t.wave_ms, t.sim_ms, start.elapsed().as_secs_f64() * 1000.]);
        }
    }
    let tank = demo.app.world.resources.get::<Tank>().context("tank")?;
    ensure!(
        tank.ticks == (frames + warmup) as usize && tank.live() > 0 && tank.fx.lost_events == 0,
        "invalid simulation budget"
    );
    ensure!(
        tank.ripples.rows().flatten().all(|v| v.is_finite())
            && tank.flow.divergence_rms().is_finite(),
        "non-finite solution"
    );
    if let Some(path) = &demo.opts.output {
        readback::save(&demo.renderer.device, &demo.renderer.queue, &target, path)?;
    }
    let mut summary = |i: usize| {
        samples.sort_unstable_by(|a, b| a[i].total_cmp(&b[i]));
        json!({"mean":samples.iter().map(|v|v[i]).sum::<f64>()/samples.len() as f64,"p95":samples[(samples.len()*95).div_ceil(100)-1][i]})
    };
    let payload = json!({"frames":frames,"warmup":warmup,"resolution":SIZE,"mode":MODES[tank.mode],"particles":tank.live(),"wave_grid":tank::N,"flow_grid":tank::FLOW,"waves_ms":summary(0),"simulation_ms":summary(1),"frame_ms":summary(2)});
    println!("{payload}");
    if demo.opts.save {
        report::save_section(report::SaveRequest {
            info: &adapter.get_info(),
            resolution: SIZE,
            key: "pelagia",
            payload,
            explicit_path: None,
            save_auto: true,
        })?;
    }
    Ok(())
}
