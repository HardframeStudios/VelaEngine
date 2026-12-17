//! Elytra — a living planet. cargo run --release --example swarm --features gameplay
//! Click an insect to dive in, drag to orbit, scroll to magnify, right-click for a pheromone beacon.
//! F follows an insect, Tab switches species, R resets, Space pauses, H hides telemetry, Esc exits.
//! --benchmark --agents 131072 --frames 180 --save measures a GPU-complete frame.
//! --track 42 --zoom 200 --output /tmp/elytra.ppm captures one individual's story.
//! --dive flies to a Titan; --track 0..5 selects one of each species. For a sequence add
//! --output '/tmp/elytra-{frame}.ppm' --frames 660 --no-hud (60 ticks/second).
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
use colony::{COLORS, Colony, NAMES, Stats};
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
const MAX_ZOOM: f32 = 720.;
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
    cinematic: bool,
    tracked: usize,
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
            cinematic: false,
            tracked: 0,
        };
        let mut population = None;
        let mut tracked = None;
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
                "--dive" => {
                    opts.follow = true;
                    opts.cinematic = true;
                }
                "--track" => {
                    tracked = Some(value()?.parse()?);
                    opts.follow = true;
                }
                "--no-hud" => opts.show_hud = false,
                _ => bail!("unknown argument {arg}"),
            }
        }
        opts.agents = population.unwrap_or(if opts.benchmark { 131072 } else { 65536 });
        ensure!(
            (1..=MAX_AGENTS).contains(&opts.agents),
            "--agents must be 1..={MAX_AGENTS}"
        );
        ensure!(
            opts.frames.is_none_or(|n| (1..=1_000_000).contains(&n)),
            "--frames must be 1..=1000000"
        );
        ensure!(opts.workers > 0, "--threads must be positive");
        opts.workers = opts
            .workers
            .min(cpu_count())
            .min(opts.agents.div_ceil(colony::BATCH));
        opts.tracked = tracked.unwrap_or(if opts.cinematic && opts.agents >= NAMES.len() {
            5
        } else {
            0
        });
        ensure!(
            opts.tracked < opts.agents,
            "--track must be a zero-based beetle ID below --agents"
        );
        ensure!(
            (0.7..=MAX_ZOOM).contains(&opts.zoom),
            "--zoom must be 0.7..={MAX_ZOOM}"
        );
        ensure!(!opts.save || opts.benchmark, "--save requires --benchmark");
        ensure!(
            !opts.benchmark || !opts.cinematic,
            "--dive slows time; use --track for benchmarks"
        );
        ensure!(
            !opts.benchmark
                || !opts
                    .output
                    .as_deref()
                    .is_some_and(|s| s.contains("{frame}")),
            "sequence capture is not available during a benchmark"
        );
        opts.headless |= opts.benchmark || opts.output.is_some();
        Ok(opts)
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Key {
    Exit,
    Pause,
    Follow,
    Species,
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
    pressed: Option<(Vec2, Option<usize>)>,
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
                if state.is_pressed() {
                    if !demo.pointer_on_controls()
                        && let Some(point) = demo.actions.cursor
                    {
                        // Resolve on press: at orbital speed a different beetle
                        // may already be under the pointer by mouse-up.
                        let colony = demo
                            .app
                            .world
                            .resources
                            .get_mut::<Colony>()
                            .context("colony")?;
                        self.pressed = Some((point, demo.view.pick(point, colony)));
                    }
                } else {
                    if let Some((_, Some(id))) = self.pressed.take()
                        && !self.drag
                    {
                        demo.opts.tracked = id;
                        demo.opts.follow = true;
                        let colony = demo
                            .app
                            .world
                            .resources
                            .get_mut::<Colony>()
                            .context("colony")?;
                        demo.dive = Some(Dive::new(demo.view.zoom, colony.focus_zoom(id)));
                        demo.orbit = false;
                    }
                    self.drag = false;
                }
            }
            WindowEvent::CursorMoved { .. } => {
                let cursor = demo.actions.cursor;
                if let (Some((start, _)), Some(p), Some(prev)) = (self.pressed, cursor, self.last)
                    && (self.drag || start.distance_squared(p) > 16.)
                {
                    self.drag = true;
                    demo.dive = None;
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
                demo.dive = None;
                let v = &mut demo.view;
                let pivot = demo.actions.cursor.and_then(|p| v.surface(p));
                v.zoom = (v.zoom * d.exp()).clamp(0.7, MAX_ZOOM);
                if !demo.opts.follow {
                    demo.orbit = false;
                    if let (Some(old), Some(new)) =
                        (pivot, demo.actions.cursor.and_then(|p| v.surface(p)))
                    {
                        v.align(new.into(), old.into());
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
/// Ease in log space so the perceived speed is independent of altitude.
struct Dive {
    from: f32,
    to: f32,
    elapsed: f32,
    duration: f32,
}
impl Dive {
    fn new(from: f32, to: f32) -> Self {
        Self {
            from,
            to,
            elapsed: 0.,
            duration: (to / from).ln().abs().mul_add(0.29, 0.15),
        }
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
    dive: Option<Dive>,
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
        mut opts: Options,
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
        let mut colony = Colony::new(opts.agents, opts.workers);
        if opts.follow && opts.zoom == 1. {
            opts.zoom = colony.focus_zoom(opts.tracked);
        }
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
            .bind(Key::Species, KeyCode::Tab)
            .bind(Key::Pause, KeyCode::Space)
            .bind(Key::Hud, KeyCode::KeyH)
            .bind(Key::Reset, KeyCode::KeyR)
            .bind(Key::Next, KeyCode::ArrowRight)
            .bind(Key::Previous, KeyCode::ArrowLeft)
            .bind(Key::Accept, KeyCode::Enter);
        let view = View {
            size: Vec2::new(size[0] as f32, size[1] as f32),
            zoom: if opts.cinematic { 1. } else { opts.zoom },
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
            dive: opts.cinematic.then_some(Dive {
                from: 1.,
                to: opts.zoom,
                elapsed: -1.5,
                duration: 7.,
            }),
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
                self.dive = Some(Dive::new(
                    self.view.zoom,
                    if self.opts.follow {
                        colony.focus_zoom(self.opts.tracked)
                    } else {
                        1.
                    },
                ));
                self.orbit = !self.opts.follow;
            }
            Key::Species => {
                self.opts.tracked = colony.next_species(self.opts.tracked);
                self.opts.follow = true;
                self.dive = Some(Dive::new(
                    self.view.zoom,
                    colony.focus_zoom(self.opts.tracked),
                ));
                self.orbit = false;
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
                self.dive = None;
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
        for key in [
            Key::Hud,
            Key::Pause,
            Key::Follow,
            Key::Species,
            Key::Reset,
            Key::Beacon,
        ] {
            if self.actions.state(key).pressed {
                self.command(key)?;
            }
        }
        if let Some(dive) = &mut self.dive {
            dive.elapsed += dt.as_secs_f32().min(0.05);
            let t = (dive.elapsed / dive.duration).clamp(0., 1.);
            let eased = t * t * (3. - 2. * t);
            self.view.zoom = dive.from * (dive.to / dive.from).powf(eased);
            if t >= 1. {
                self.view.zoom = dive.to;
                self.dive = None;
            }
        }
        let scene = &mut self.app.world.scene;
        let colony = self
            .app
            .world
            .resources
            .get_mut::<Colony>()
            .context("colony")?;
        // Time dilation in the interactive microscope, not skipped agents or ticks.
        colony.rate = if self.opts.headless && !self.opts.cinematic {
            1.
        } else {
            (15. / self.view.zoom).min(1.)
        };
        if self.orbit && self.dive.is_none() && !self.inspector.paused && !colony.paused {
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
                    .metric("Insects", self.opts.agents)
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
        let follow = self.opts.follow.then_some(self.opts.tracked);
        let mut selection = None;
        if let Some(id) = follow
            && let Some(b) = colony.beetles().nth(id)
        {
            self.view
                .align(self.view.rotation * Vec3::Z, b.position.into());
            selection = Some((b.kind as usize, b.mind));
        }
        self.visible = self.renderer.prepare(&self.view, colony, follow);
        self.ai_ms = colony.elapsed.as_secs_f64() * 1000.;
        self.hud.begin(size.width, size.height);
        if self.opts.show_hud {
            self.fps = self.fps * 0.92 + 0.08 / dt.as_secs_f32().max(0.001);
            let overlay = Overlay {
                size: self.view.size,
                zoom: self.view.zoom,
                visible: self.visible,
                selection,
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
    selection: Option<(usize, colony::mind::Mind)>,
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
        let right = self.size.x - 298.;
        if self.zoom > 1.25 || self.size.x < 1200. {
            let shade = [1, 3, 9, 222];
            hud.rect([x - 16., 16., 272., 420.], shade);
            hud.rect([right - 12., 16., 294., 184.], shade);
            hud.rect([x - 16., h - 148., 256., 132.], shade);
        }
        hud.rect([x, 32., 6., 34.], amber);
        hud.text([x + 20., 34.], 4., ice, "ELYTRA");
        hud.text([x, 84.], 2., dim, "PLANETARY SWARM");
        s.clear();
        write!(s, "{}", self.opts.agents)?;
        hud.text([x, 148.], 4., [234, 247, 255, 255], s);
        hud.text([x, 192.], 2., dim, "LIVE INSECTS");
        for (i, name) in NAMES.into_iter().enumerate() {
            let y = 229. + i as f32 * 34.;
            let n = colony.counts[i];
            hud.rect([x, y, 7., 15.], COLORS[i]);
            s.clear();
            write!(s, "{name:<6}{n:>7}")?;
            let ink = if self.selection.is_some_and(|(k, _)| k == i) {
                COLORS[i]
            } else {
                ice
            };
            hud.text([x + 16., y], 2., ink, s);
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
        if colony.rate < 1. {
            s.clear();
            write!(s, "TIME  {:>5.1}%", colony.rate * 100.)?;
            hud.text([right, 170.], 2., amber, s);
        }
        if let Some((kind, mind)) = self.selection {
            let color = COLORS[kind];
            let y = 240.;
            hud.rect([right - 12., y - 18., 294., 174.], [1, 3, 9, 222]);
            s.clear();
            write!(s, "{} {:06}", NAMES[kind], self.opts.tracked)?;
            hud.text([right, y], 2., color, s);
            hud.text([right, y + 30.], 2., ice, mind.activity.label());
            hud.rect([right, y + 64., 256., 5.], [15, 23, 32, 255]);
            hud.rect([right, y + 64., 256. * mind.energy, 5.], color);
            s.clear();
            write!(
                s,
                "ENERGY    {:>3.0}%\nTASKS  {:>7}\nCHOICES{:>7}",
                mind.energy * 100.,
                mind.missions,
                mind.decisions
            )?;
            hud.text([right, y + 82.], 2., ice, s);
        }
        hud.text(
            [x, h - 132.],
            2.,
            dim,
            "CLICK TRACK\nDRAG  ORBIT\nWHEEL ZOOM\nRMB   LURE\nTAB   SPECIES",
        );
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
    let sequence = demo
        .opts
        .output
        .as_deref()
        .is_some_and(|s| s.contains("{frame}"));
    for frame in 0..frames {
        let start = Instant::now();
        demo.draw(&view, dt)?;
        sync(&demo)?;
        wall.push(start.elapsed().as_secs_f64() * 1000.);
        ai.push(demo.ai_ms);
        if sequence && let Some(pattern) = &demo.opts.output {
            let path = pattern.replace("{frame}", &format!("{frame:06}"));
            readback::save(&demo.renderer.device, &demo.renderer.queue, &target, &path)?;
        }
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
    if let Some(path) = &demo.opts.output
        && !sequence
    {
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
    let (decisions, missions) = colony.beetles().fold((0u64, 0u64), |(d, m), b| {
        (
            d + u64::from(b.mind.decisions),
            m + u64::from(b.mind.missions),
        )
    });
    let selected = colony
        .beetles()
        .nth(demo.opts.tracked)
        .context("missing tracked beetle")?;
    let payload = json!({
        "lifetime_choices": decisions, "lifetime_missions": missions,
        "individual": {
            "id": demo.opts.tracked, "species": selected.kind as usize,
            "name": NAMES[selected.kind as usize], "size": selected.scale(),
            "activity": selected.mind.activity.label(), "energy": selected.mind.energy,
            "choices": selected.mind.decisions, "missions": selected.mind.missions,
        },
        "agents": demo.opts.agents,
        "population": {
            "dune": colony.counts[0], "glass": colony.counts[1],
            "tiger": colony.counts[2], "stag": colony.counts[3],
            "spark": colony.counts[4], "titan": colony.counts[5],
        },
        "cells": colony.map.cells.len(),
        "workers": demo.opts.workers,
        "frames": frames, "warmup": warmup, "resolution": SIZE,
        "zoom": demo.view.zoom, "follow": demo.opts.follow,
        "hud": demo.opts.show_hud, "visible": demo.visible,
        "ai_ms": ai_ms, "ai_p95_ms": ai_p95,
        "wall_ms": wall_ms, "wall_p95_ms": wall_p95,
        "million_updates_s": demo.opts.agents as f64 / (ai_ms * 1000.),
        "pickups": stats.pickups, "deliveries": stats.deliveries,
        "pursuits": stats.pursuits, "rebuilds": stats.rebuilds,
    });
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
