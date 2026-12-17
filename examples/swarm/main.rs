//! Elytra — a living planet. cargo run --release --example swarm --features gameplay
//! Drag to orbit, scroll to magnify, right-click for a pheromone beacon.
//! F follows a beetle, R resets, Space pauses, H hides telemetry, Esc exits.
//! --benchmark --agents 131072 --frames 180 --save measures a GPU-complete frame.
//! --headless --zoom 18 --output /tmp/elytra.ppm captures the surface.
pub mod colony;
pub mod planet;
#[path = "../atom_sim/readback.rs"]
mod readback;
mod render;
#[path = "../garden_sim/report.rs"]
pub mod report;
#[path = "../afterlight/window.rs"]
mod window;

use anyhow::{Context, Result, bail, ensure};
use colony::{COLORS, Colony, Stats};
use render::{Renderer, View};
use std::{
    fmt::Write,
    time::{Duration, Instant},
};
use vela::{
    devtools::{Inspector, json, web},
    glam::Vec3A,
    gpu::{self, wgpu as w},
    hud::Hud,
    prelude::*,
    winit::{
        event::{MouseButton, MouseScrollDelta, WindowEvent},
        event_loop::ActiveEventLoop,
        keyboard::KeyCode,
    },
    workers::cpu_count,
};

const TITLE: &str = "Vela / Elytra   ·   Planetary swarm";
const SIZE: [u32; 2] = [1600, 900];
const MAX_AGENTS: usize = 1_000_000;
struct Options {
    frames: Option<u32>,
    agents: usize,
    workers: usize,
    benchmark: bool,
    headless: bool,
    save: bool,
    output: Option<String>,
    zoom: f32,
    show_hud: bool,
    follow: bool,
}
impl Options {
    fn parse() -> Result<Self> {
        let mut args = std::env::args().skip(1);
        let mut opts = Self {
            frames: None,
            agents: 65536,
            workers: cpu_count(),
            benchmark: false,
            headless: false,
            save: false,
            output: None,
            zoom: 1.,
            show_hud: true,
            follow: false,
        };
        let mut population = None;
        while let Some(arg) = args.next() {
            let mut value = || {
                args.next()
                    .with_context(|| format!("missing value for {arg}"))
            };
            match arg.as_str() {
                "--agents" => population = Some(value()?.parse()?),
                "--threads" => opts.workers = value()?.parse()?,
                "--frames" => opts.frames = Some(value()?.parse()?),
                "--headless" => opts.headless = true,
                "--benchmark" => opts.benchmark = true,
                "--save" => opts.save = true,
                "--output" => opts.output = Some(value()?),
                "--zoom" => opts.zoom = value()?.parse()?,
                "--follow" => opts.follow = true,
                "--no-hud" => opts.show_hud = false,
                _ => bail!("unknown argument {arg}"),
            }
        }
        opts.agents = population.unwrap_or(if opts.benchmark { 131072 } else { 65536 });
        ensure!(
            (1..=MAX_AGENTS).contains(&opts.agents),
            "--agents must be 1..={MAX_AGENTS}"
        );
        ensure!(opts.frames != Some(0), "--frames must be positive");
        ensure!(opts.workers > 0, "--threads must be positive");
        opts.workers = opts
            .workers
            .min(cpu_count())
            .min(opts.agents.div_ceil(colony::BATCH));
        ensure!((0.7..=80.).contains(&opts.zoom), "--zoom must be 0.7..=80");
        ensure!(!opts.save || opts.benchmark, "--save requires --benchmark");
        opts.headless |= opts.benchmark || opts.output.is_some();
        if opts.follow {
            opts.zoom = opts.zoom.max(24.);
        }
        Ok(opts)
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Key {
    Exit,
    Pause,
    Follow,
    Reset,
    Beacon,
    Hud,
    Click,
    Next,
    Previous,
    Accept,
}
#[derive(Default)]
struct Input {
    last: Option<Vec2>,
    drag: bool,
}
impl Input {
    fn handle(
        &mut self,
        demo: &mut Chamber,
        events: &ActiveEventLoop,
        event: WindowEvent,
        _height: u32,
    ) -> Result<()> {
        demo.actions.window_event(&event);
        match event {
            WindowEvent::Focused(false) | WindowEvent::CursorLeft { .. } => *self = Self::default(),
            WindowEvent::MouseInput {
                button: MouseButton::Left,
                state,
                ..
            } => {
                self.drag = state.is_pressed() && !demo.pointer_on_controls();
            }
            WindowEvent::CursorMoved { .. } => {
                let cursor = demo.actions.cursor;
                if self.drag
                    && let (Some(p), Some(prev)) = (cursor, self.last)
                {
                    demo.view.turn(p - prev);
                    demo.opts.follow = false;
                    demo.orbit = false;
                }
                self.last = cursor;
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let d = match delta {
                    MouseScrollDelta::LineDelta(_, y) => 0.17 * y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 * 0.004,
                };
                let v = &mut demo.view;
                let pivot = demo.actions.cursor.and_then(|p| v.surface(p));
                v.zoom = (v.zoom * d.exp()).clamp(0.7, 80.);
                if !demo.opts.follow {
                    demo.orbit = false;
                    if let (Some(old), Some(new)) =
                        (pivot, demo.actions.cursor.and_then(|p| v.surface(p)))
                    {
                        v.rotation = (Quat::from_rotation_arc(new.into(), old.into()) * v.rotation)
                            .normalize();
                    }
                }
            }
            _ => (),
        }
        if demo.actions.state(Key::Exit).pressed {
            events.exit();
        }
        Ok(())
    }
}
struct Chamber {
    renderer: Renderer,
    opts: Options,
    clock: Time,
    app: App,
    inspector: Inspector,
    _server: Option<web::Server>,
    list: RenderList,
    camera: Object,
    actions: Actions<Key>,
    ui: Ui<Key>,
    hud: Hud,
    view: View,
    orbit: bool,
    visible: usize,
    label: String,
    fps: f32,
    ai_ms: f64,
}
impl Chamber {
    fn new(
        adapter: &w::Adapter,
        format: w::TextureFormat,
        size: [u32; 2],
        opts: Options,
    ) -> Result<Self> {
        let renderer = Renderer::new(adapter, format, opts.agents)?;
        let mut hud = Hud::with_depth_format(&renderer.device, format, None);
        hud.glyphs.reserve(768);
        let mut app = App::new();
        app.schedule.max_steps = 2;
        let camera = app
            .world
            .scene
            .add("Observer")
            .at(0., 0., 3.)
            .with(Camera::orthographic(2. / 0.884, 0.1, 10.))
            .id();
        let colony = Colony::new(opts.agents, opts.workers);
        // Keep named landmarks in the scene for the inspector. Agent state is
        // batched, not a hundred thousand individual debug tree nodes.
        let planet = app.world.scene.spawn("Elytra");
        for (list, name) in colony.map.sites.iter().zip(["Hive", "Pollen", "Sap"]) {
            for &i in list {
                let p = colony.map.cells[i].p;
                app.world.scene.child(planet, name)?.at(p.x, p.y, p.z);
            }
        }
        app.world.resources.insert(colony);
        app.add_system(Stage::FixedUpdate, Colony::system);
        let inspector = Inspector::new(32);
        let server = if opts.headless {
            None
        } else {
            let s = web::listen_with_fallback(inspector.hub(), None)?;
            eprintln!("DevTools http://{}/", s.addr);
            Some(s)
        };
        let mut actions = Actions::default();
        actions
            .bind(Key::Exit, KeyCode::Escape)
            .bind(Key::Click, MouseButton::Left)
            .bind(Key::Beacon, MouseButton::Right)
            .bind(Key::Follow, KeyCode::KeyF)
            .bind(Key::Pause, KeyCode::Space)
            .bind(Key::Hud, KeyCode::KeyH)
            .bind(Key::Reset, KeyCode::KeyR)
            .bind(Key::Next, KeyCode::ArrowRight)
            .bind(Key::Previous, KeyCode::ArrowLeft)
            .bind(Key::Accept, KeyCode::Enter);
        let view = View {
            size: Vec2::new(size[0] as f32, size[1] as f32),
            zoom: opts.zoom,
            rotation: Quat::IDENTITY,
        };
        Ok(Self {
            renderer,
            hud,
            app,
            inspector,
            camera,
            actions,
            view,
            _server: server,
            orbit: opts.zoom == 1.,
            opts,
            clock: Time::default(),
            list: RenderList::new(),
            ui: Ui::default(),
            visible: 0,
            label: String::with_capacity(256),
            fps: 60.,
            ai_ms: 0.,
        })
    }
    fn pointer_on_controls(&self) -> bool {
        self.opts.show_hud
            && self.actions.cursor.is_some_and(|p| {
                self.ui
                    .buttons
                    .iter()
                    .any(|(_, [x, y, w, h])| p.x >= *x && p.y >= *y && p.x < x + w && p.y < y + h)
            })
    }
    fn command(&mut self, key: Key) -> Result<()> {
        let colony = self
            .app
            .world
            .resources
            .get_mut::<Colony>()
            .context("colony")?;
        match key {
            Key::Hud => {
                self.opts.show_hud = !self.opts.show_hud;
                self.ui.capture = None;
            }
            Key::Pause => colony.paused = !colony.paused,
            Key::Follow => {
                self.opts.follow = !self.opts.follow;
                self.view.zoom = if self.opts.follow { 24. } else { 1. };
                self.orbit = !self.opts.follow;
            }
            Key::Beacon => {
                let p = if self.actions.state(Key::Beacon).pressed {
                    self.actions
                        .state(Key::Beacon)
                        .pressed_at
                        .or(self.actions.cursor)
                        .and_then(|p| self.view.surface(p))
                } else if colony.map.sites[planet::LURE].is_empty() {
                    Some(Vec3A::from(self.view.rotation * Vec3::Z))
                } else {
                    None
                };
                colony.lure(p);
            }
            Key::Reset => {
                self.opts.follow = false;
                self.orbit = true;
                self.view.zoom = 1.;
                self.view.rotation = Quat::IDENTITY;
                colony.lure(None);
            }
            _ => (),
        }
        Ok(())
    }
    fn draw(&mut self, target: &w::TextureView, dt: Duration) -> Result<()> {
        let size = target.texture().size();
        self.view.size = Vec2::new(size.width as f32, size.height as f32);
        for key in [Key::Hud, Key::Pause, Key::Follow, Key::Reset, Key::Beacon] {
            if self.actions.state(key).pressed {
                self.command(key)?;
            }
        }
        let scene = &mut self.app.world.scene;
        if self.orbit
            && !self.inspector.paused
            && !self
                .app
                .world
                .resources
                .get::<Colony>()
                .context("colony")?
                .paused
        {
            self.view.rotation = (self.view.rotation
                * Quat::from_rotation_y(0.067 * dt.as_secs_f32().min(0.1)))
            .normalize();
        }
        let observer = scene.transform_mut(self.camera)?;
        observer.rotation = self.view.rotation;
        observer.position = self.view.rotation * Vec3::Z * 3.;
        scene.insert(
            self.camera,
            Camera::orthographic(self.view.size.y / self.view.radius(), 0.1, 10.),
        )?;
        self.inspector.update(&mut self.app, dt, |app, probe| {
            self.list
                .extract(&app.world.scene, self.camera, size.width, size.height)?;
            let mut frame = probe.capture(&app.world, self.camera, &self.list)?;
            if let Some(s) = app.world.resources.get::<Colony>() {
                frame
                    .metric("Beetles", self.opts.agents)
                    .metric("Delivered", s.stats.deliveries)
                    .metric("AI (ms)", s.elapsed.as_secs_f64() * 1000.);
            }
            Ok::<_, vela::view::ViewError>(frame)
        })?;
        self.clock.frame += 1;
        let colony = self
            .app
            .world
            .resources
            .get_mut::<Colony>()
            .context("colony")?;
        if self.opts.follow
            && let Some(b) = colony.beetles().next()
        {
            let turn = Quat::from_rotation_arc(self.view.rotation * Vec3::Z, b.position.into());
            self.view.rotation = (turn * self.view.rotation).normalize();
        }
        self.visible = self.renderer.prepare(&self.view, colony);
        self.ai_ms = colony.elapsed.as_secs_f64() * 1000.;
        self.hud.begin(size.width, size.height);
        if self.opts.show_hud {
            self.fps = self.fps * 0.92 + 0.08 / dt.as_secs_f32().max(0.001);
            let overlay = Overlay {
                size: self.view.size,
                zoom: self.view.zoom,
                visible: self.visible,
                fps: self.fps,
                opts: &self.opts,
            };
            let input = self
                .actions
                .ui_input(Key::Click, Key::Previous, Key::Next, Key::Accept);
            let msg = overlay.draw(&mut self.hud, &mut self.ui, &mut self.label, input, colony)?;
            if let Some(key) = msg {
                self.command(key)?;
            }
        }
        self.actions.end_frame();
        self.renderer.draw(target, &mut self.hud);
        Ok(())
    }
}

struct Overlay<'a> {
    size: Vec2,
    zoom: f32,
    visible: usize,
    fps: f32,
    opts: &'a Options,
}
impl Overlay<'_> {
    fn draw(
        &self,
        hud: &mut Hud,
        ui: &mut Ui<Key>,
        s: &mut String,
        input: UiInput,
        colony: &Colony,
    ) -> Result<Option<Key>> {
        let ice = [171, 222, 244, 255];
        let dim = [61, 102, 136, 255];
        let amber = COLORS[0];
        let x = 32.;
        let h = self.size.y;
        hud.rect([x, 32., 6., 34.], amber);
        hud.text([x + 20., 34.], 4., ice, "ELYTRA");
        hud.text([x, 84.], 2., dim, "PLANETARY SWARM");
        s.clear();
        write!(s, "{}", self.opts.agents)?;
        hud.text([x, 148.], 4., [234, 247, 255, 255], s);
        hud.text([x, 192.], 2., dim, "LIVE BEETLES");
        for (i, name) in ["DUNE", "GLASS", "TIGER", "STAG"].into_iter().enumerate() {
            let y = 246. + i as f32 * 46.;
            let n = colony.counts[i];
            hud.rect([x, y, 7., 15.], COLORS[i]);
            s.clear();
            write!(s, "{name:<6}{n:>7}")?;
            hud.text([x + 16., y], 2., ice, s);
            hud.rect([x + 16., y + 21., 206., 2.], [8, 16, 30, 255]);
            hud.rect(
                [
                    x + 16.,
                    y + 21.,
                    206. * n as f32 / self.opts.agents as f32,
                    2.,
                ],
                COLORS[i],
            );
        }
        let right = self.size.x - 298.;
        s.clear();
        if self.opts.headless {
            write!(s, "  {:>8} TICK", colony.ticks)?;
        } else {
            write!(s, "  {:>8.1} FPS", self.fps)?;
        }
        write!(
            s,
            "\n  {:>8.2} MS AI\n  {:>8.1} X\n\n{:>8} DRAWN\n{:>8} HAULS",
            colony.elapsed.as_secs_f64() * 1000.,
            self.zoom,
            self.visible,
            colony.stats.deliveries
        )?;
        hud.text([right, 36.], 2., ice, s);
        hud.text([x, h - 88.], 2., dim, "DRAG  ORBIT\nWHEEL ZOOM\nRMB   LURE");
        let msg = ui.show(
            hud,
            [(self.size.x - 422.).max(12.), h - 80.],
            input,
            row(&[
                button(if colony.paused { "Play" } else { "Hold" }, Key::Pause).width(108.),
                button(
                    if self.opts.follow { "Orbit" } else { "Track" },
                    Key::Follow,
                )
                .width(116.),
                button(
                    if colony.map.sites[planet::LURE].is_empty() {
                        "Lure"
                    } else {
                        "Clear"
                    },
                    Key::Beacon,
                )
                .width(116.),
            ])
            .gap(12.),
        );
        Ok(msg)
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
        label: Some("Elytra"),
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
    let dt = demo.app.schedule.fixed;
    let warmup = if demo.opts.benchmark { 12 } else { 0 };
    for _ in 0..warmup {
        demo.draw(&view, dt)?;
    }
    let sync = |demo: &Chamber| demo.renderer.device.poll(w::PollType::wait_indefinitely());
    sync(&demo)?;
    demo.app
        .world
        .resources
        .get_mut::<Colony>()
        .context("colony")?
        .stats = Stats::default();
    let mut ai = Vec::with_capacity(frames as usize);
    let mut wall = Vec::with_capacity(frames as usize);
    for _ in 0..frames {
        let start = Instant::now();
        demo.draw(&view, dt)?;
        sync(&demo)?;
        wall.push(start.elapsed().as_secs_f64() * 1000.);
        ai.push(demo.ai_ms);
    }
    let colony = demo
        .app
        .world
        .resources
        .get_mut::<Colony>()
        .context("colony")?;
    ensure!(
        colony.ticks == u64::from(frames) + warmup,
        "expected exactly one tick per frame"
    );
    ensure!(
        colony
            .beetles()
            .all(|b| b.position.is_normalized() && b.heading.is_normalized()),
        "invalid beetle pose"
    );
    if let Some(path) = &demo.opts.output {
        readback::save(&demo.renderer.device, &demo.renderer.queue, &target, path)?;
    }
    let summarize = |samples: &mut [f64]| {
        samples.sort_unstable_by(f64::total_cmp);
        (
            samples.iter().sum::<f64>() / samples.len() as f64,
            samples[(samples.len() * 95).div_ceil(100) - 1],
        )
    };
    let (ai_ms, ai_p95) = summarize(&mut ai);
    let (wall_ms, wall_p95) = summarize(&mut wall);
    let stats = colony.stats;
    let payload = json!({"agents":demo.opts.agents,"cells":colony.map.cells.len(),"workers":demo.opts.workers,"frames":frames,"warmup":warmup,"resolution":SIZE,"zoom":demo.view.zoom,"follow":demo.opts.follow,"hud":demo.opts.show_hud,"visible":demo.visible,"ai_ms":ai_ms,"ai_p95_ms":ai_p95,"wall_ms":wall_ms,"wall_p95_ms":wall_p95,"million_updates_s":demo.opts.agents as f64/(ai_ms*1000.),"pickups":stats.pickups,"deliveries":stats.deliveries,"pursuits":stats.pursuits,"rebuilds":stats.rebuilds});
    println!("{payload}");
    if demo.opts.save {
        report::save_section(report::SaveRequest {
            info: &adapter.get_info(),
            resolution: SIZE,
            key: "swarm",
            payload,
            explicit_path: None,
            save_auto: true,
        })?;
    }
    Ok(())
}
