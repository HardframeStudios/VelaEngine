//! cargo run --release --example gameplay --features gameplay,gamepad
//! Walk to the gold relays with WASD (or left stick), use E or south button.
//! Navigate the menu with arrows and Enter, D-pad and Start, or the mouse.
//! `--benchmark --save` exercises the same view and simulation offscreen.
#[path = "garden_sim/report.rs"]
pub mod report;
#[path = "afterlight/window.rs"]
mod window;
use anyhow::{Context, Result, bail, ensure};
use std::{
    fmt::Write,
    hint::black_box,
    time::{Duration, Instant},
};
#[cfg(feature = "gamepad")]
use vela::input::gamepad::{Axis, Button, Gilrs};
use vela::{
    devtools::{Inspector, json, web},
    events::{Markers, Sensor},
    gpu::{self, wgpu as w},
    hud::Hud,
    navigation::{Steering, target},
    physics::{Aabb, Capsule, Character, Collider, Shape, SpatialWorld},
    prelude::*,
    winit::{
        event::{MouseButton, WindowEvent},
        event_loop::ActiveEventLoop,
        keyboard::KeyCode,
    },
};
const TITLE: &str = "Vela / Relay station";
const SIZE: [u32; 2] = [1100, 640];
const MAP: [u32; 2] = [17, 13];
#[derive(Default)]
struct Options {
    frames: Option<u32>,
    headless: bool,
    benchmark: bool,
    save: bool,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Action {
    Horizontal,
    Vertical,
    Use,
    Click,
    Next,
    Previous,
    Accept,
    Exit,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Message {
    Pause,
    Route,
    Rebind,
}
#[derive(Default)]
struct Input {}
impl Input {
    fn handle(
        &mut self,
        demo: &mut Chamber,
        events: &ActiveEventLoop,
        event: WindowEvent,
        _height: u32,
    ) -> Result<()> {
        demo.actions.window_event(&event);
        if demo.actions.state(Action::Exit).pressed {
            events.exit();
        }
        Ok(())
    }
}
struct Game {
    grid: NavGrid,
    space: SpatialWorld,
    player: Character,
    npc: Object,
    search: Pathfinder,
    route: Route,
    sensor: Sensor,
    events: Events,
    direction: Vec2,
    interact: bool,
    paused: bool,
    goal: Option<[u32; 2]>,
    relays: [Object; 2],
    active: [bool; 2],
    elapsed: f64,
    pulse: bool,
}
impl Game {
    fn new(scene: &mut Scene) -> Result<Self> {
        let mut grid = NavGrid::new(MAP, 1.).context("map size")?;
        let mut boxes = Vec::with_capacity(96);
        boxes.push(Collider::new(
            0,
            Shape::Box(Aabb {
                center: Vec3::new(8., -0.5, 6.),
                half: Vec3::new(10., 0.5, 8.),
            }),
        ));
        for y in 0..MAP[1] {
            for x in 0..MAP[0] {
                if x == 0 || y == 0 || x == 16 || y == 12 || (x == 6 && y < 9) || (x == 11 && y > 3)
                {
                    grid.set([x, y], 0);
                    boxes.push(Collider::new(
                        boxes.len() as u32,
                        Shape::Box(Aabb {
                            center: Vec3::new(x as f32 + 0.5, 1., y as f32 + 0.5),
                            half: Vec3::new(0.5, 1., 0.5),
                        }),
                    ));
                }
            }
        }
        let mut source = Scene::new();
        let root = source.spawn("Relay");
        source.child(root, "Switch")?.at(0., 1., 0.).with(Trigger {
            half: Vec3::ONE,
            interactive: true,
        });
        let prefab = Prefab::decode(&Prefab::capture(&source, None)?.encode()?)?;
        let mut relay = |x, z| -> Result<Object> {
            let ids = prefab.instantiate(scene, None)?;
            scene.transform_mut(ids[0])?.position = Vec3::new(x, 0., z);
            Ok(ids[1])
        };
        let relays = [relay(4.5, 3.5)?, relay(14.5, 9.5)?];
        let center = Vec3::new(2.5, 1., 3.5);
        let actor = scene.add("Operator").at(center.x, center.y, center.z).id();
        let npc = scene.add("Scout").at(14.5, 1., 2.5).id();
        Ok(Self {
            search: Pathfinder::new(&grid),
            grid,
            space: SpatialWorld::new(boxes),
            player: Character::new(Capsule {
                center,
                radius: 0.3,
                half_segment: 0.7,
            }),
            npc,
            route: Route::default(),
            sensor: Sensor::new(actor),
            events: Events::default(),
            direction: Vec2::ZERO,
            interact: false,
            paused: false,
            goal: None,
            relays,
            active: [false; 2],
            elapsed: 0.,
            pulse: false,
        })
    }
    fn tick(world: &mut World) {
        let Some(game) = world.resources.get_mut::<Self>() else {
            return;
        };
        if game.paused {
            return;
        }
        let dt = world.time.delta_seconds();
        let scene = &mut world.scene;
        let dir = game.direction;
        game.player.step(
            &game.space,
            Vec3::new(dir.x, 0., dir.y) * 4. * dt,
            false,
            dt,
        );
        let pos = game.player.body.center;
        let Ok(actor) = scene.transform_mut(game.sensor.actor) else {
            return;
        };
        actor.position = pos;
        let Ok(npc) = scene.transform_mut(game.npc) else {
            return;
        };
        let point = Vec2::new(npc.position.x, npc.position.z);
        let goal = game.grid.cell(Vec2::new(pos.x, pos.z));
        if game.goal != goal
            && let (Some(start), Some(end)) = (game.grid.cell(point), goal)
        {
            game.search.find(&game.grid, start, end, &mut game.route);
            game.goal = goal;
        }
        if let Steering::Move(delta) = game.route.steer(&game.grid, point, 2.1 * dt) {
            npc.position += Vec3::new(delta.x, 0., delta.y);
        }
        scene.update_world();
        game.sensor
            .update(scene, std::mem::take(&mut game.interact), &mut game.events);
        let start = game.elapsed;
        game.elapsed += f64::from(dt);
        Markers(&[(0., 0), (0.5, 1)]).emit(
            game.npc,
            [start, game.elapsed],
            1.,
            true,
            &mut game.events,
        );
        for event in game.events.drain() {
            match event {
                GameplayEvent::Interact { target, .. } => {
                    if let Some(i) = game.relays.iter().position(|&id| id == target) {
                        game.active[i] = !game.active[i];
                    }
                }
                GameplayEvent::Animation { marker, .. } => game.pulse = marker == 1,
                _ => (),
            }
        }
    }
    fn board(&self, hud: &mut Hud, scene: &Scene, side: f32, show_route: bool) -> Result<()> {
        let square = |x: f32, y: f32, s: f32| {
            [
                24. + (x - s * 0.5) * side,
                24. + (y - s * 0.5) * side,
                s * side,
                s * side,
            ]
        };
        for (i, &cost) in self.grid.costs.iter().enumerate() {
            let x = (i % MAP[0] as usize) as f32;
            let y = (i / MAP[0] as usize) as f32;
            hud.rect(
                square(x + 0.5, y + 0.5, 0.95),
                if cost == 0 {
                    [33, 51, 76, 255]
                } else {
                    [5, 11, 20, 255]
                },
            );
        }
        if show_route {
            for &[x, y] in self.route.cells.iter().skip(self.route.next) {
                hud.rect(
                    square(x as f32 + 0.5, y as f32 + 0.5, 0.15),
                    [90, 62, 120, 255],
                );
            }
        }
        for (i, &id) in self.relays.iter().enumerate() {
            let p = scene.world_matrix(id).context("relay")?.translation;
            hud.rect(
                square(p.x, p.z, 0.7),
                if self.active[i] {
                    [19, 200, 95, 255]
                } else {
                    [255, 155, 32, 255]
                },
            );
            hud.rect(square(p.x, p.z, 0.39), [8, 15, 27, 255]);
        }
        let p = scene.transform(self.npc)?.position;
        hud.rect(
            square(p.x, p.z, if self.pulse { 0.56 } else { 0.44 }),
            [175, 78, 235, 255],
        );
        let p = self.player.body.center;
        hud.rect(square(p.x, p.z, 0.6), [27, 220, 240, 255]);
        Ok(())
    }
}
struct Renderer {
    device: w::Device,
    queue: w::Queue,
}
struct Chamber {
    renderer: Renderer,
    hud: Hud,
    opts: Options,
    clock: Time,
    app: App,
    camera: Object,
    list: RenderList,
    inspector: Inspector,
    _server: Option<web::Server>,
    actions: Actions<Action>,
    ui: Ui<Message>,
    show_route: bool,
    rebound: bool,
    stats: String,
    #[cfg(feature = "gamepad")]
    pad: Option<Gilrs>,
}
impl Chamber {
    fn new(
        adapter: &w::Adapter,
        format: w::TextureFormat,
        _size: [u32; 2],
        opts: Options,
    ) -> Result<Self> {
        let (device, queue) = pollster::block_on(gpu::request_device(adapter))?;
        let mut app = App::new();
        let camera = app
            .world
            .scene
            .add("Map")
            .at(8., 6., 20.)
            .with(Camera::orthographic(14., 0.1, 100.))
            .id();
        let game = Game::new(&mut app.world.scene)?;
        app.world.resources.insert(game);
        app.add_system(Stage::FixedUpdate, Game::tick);
        let inspector = Inspector::new(32);
        let server = if opts.headless {
            None
        } else {
            let server = web::listen_with_fallback(inspector.hub(), None)?;
            eprintln!("DevTools http://{}/", server.addr);
            Some(server)
        };
        let mut actions = Actions::default();
        use Action::*;
        actions
            .bind(Horizontal, KeyCode::KeyD)
            .axis(Horizontal, KeyCode::KeyA, -1., 0.)
            .bind(Vertical, KeyCode::KeyS)
            .axis(Vertical, KeyCode::KeyW, -1., 0.)
            .bind(Use, KeyCode::KeyE)
            .bind(Click, MouseButton::Left)
            .bind(Exit, KeyCode::Escape)
            .bind(Next, KeyCode::ArrowDown)
            .bind(Previous, KeyCode::ArrowUp)
            .bind(Accept, KeyCode::Enter);
        #[cfg(feature = "gamepad")]
        actions
            .axis(Horizontal, (0, Axis::LeftStickX), 1., 0.15)
            .axis(Vertical, (0, Axis::LeftStickY), -1., 0.15)
            .bind(Use, (0, Button::South))
            .bind(Next, (0, Button::DPadDown))
            .bind(Previous, (0, Button::DPadUp))
            .bind(Accept, (0, Button::Start));
        let mut hud = Hud::with_depth_format(&device, format, None);
        hud.glyphs.reserve(512);
        #[cfg(feature = "gamepad")]
        let pad = if !opts.headless {
            Gilrs::new().ok()
        } else {
            None
        };
        Ok(Self {
            renderer: Renderer { device, queue },
            hud,
            opts,
            app,
            camera,
            list: RenderList::new(),
            inspector,
            _server: server,
            clock: Time::default(),
            actions,
            ui: Ui::default(),
            stats: String::with_capacity(100),
            show_route: true,
            rebound: false,
            #[cfg(feature = "gamepad")]
            pad,
        })
    }
    fn draw(&mut self, target: &w::TextureView, dt: Duration) -> Result<()> {
        use Action::*;
        let size = target.texture().size();
        let (w, h) = (size.width, size.height);
        let a = &mut self.actions;
        #[cfg(feature = "gamepad")]
        if let Some(pad) = &mut self.pad {
            while let Some(e) = pad.next_event() {
                a.gamepad_event(e);
            }
        }
        let game = self.app.world.resources.get_mut::<Game>().context("game")?;
        game.direction = a.direction(Horizontal, Vertical);
        if !game.paused && !self.inspector.paused {
            game.interact |= a.state(Use).pressed;
        }
        self.inspector.update(&mut self.app, dt, |app, probe| {
            self.list.extract(&app.world.scene, self.camera, w, h)?;
            probe.capture(&app.world, self.camera, &self.list)
        })?;
        self.clock.frame += 1;
        let hud = &mut self.hud;
        hud.begin(w, h);
        let side = ((w as f32 - 355.) / 17.)
            .min((h as f32 - 48.) / 13.)
            .max(1.);
        let game = self.app.world.resources.get_mut::<Game>().context("game")?;
        game.board(hud, &self.app.world.scene, side, self.show_route)?;
        let input = a.ui_input(Click, Previous, Next, Accept);
        self.stats.clear();
        write!(
            self.stats,
            "{} FPS\nA* {} nodes\nRelays {}/2",
            dt.as_secs_f32().recip().round(),
            game.search.expanded,
            game.active.iter().filter(|&&on| on).count()
        )?;
        use Message::*;
        let message = self.ui.show(
            hud,
            [48. + 17. * side, 24.],
            input,
            menu(&[
                text("RELAY STATION").color([32, 226, 250, 255]),
                text("WASD to move"),
                text(if self.rebound {
                    "F to interact"
                } else {
                    "E to interact"
                })
                .color(if game.sensor.focus.is_some() {
                    [255, 165, 42, 255]
                } else {
                    [110, 135, 160, 255]
                }),
                button(if game.paused { "Resume" } else { "Pause" }, Pause).width(232.),
                button(
                    if self.show_route {
                        "Hide trail"
                    } else {
                        "Show trail"
                    },
                    Route,
                )
                .width(232.),
                button(if self.rebound { "Use E" } else { "Use F" }, Rebind).width(232.),
                text(&self.stats),
            ])
            .gap(18.),
        );
        match message {
            Some(Pause) => game.paused = !game.paused,
            Some(Route) => self.show_route = !self.show_route,
            Some(Rebind) => {
                self.rebound = !self.rebound;
                a.remap(
                    Use,
                    if self.rebound {
                        KeyCode::KeyF
                    } else {
                        KeyCode::KeyE
                    },
                );
                #[cfg(feature = "gamepad")]
                a.bind(Use, (0, Button::South));
            }
            None => (),
        }
        a.end_frame();
        let Renderer { device, queue } = &self.renderer;
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                color_attachments: &[Some(w::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    depth_slice: None,
                    ops: w::Operations {
                        load: w::LoadOp::Clear(w::Color {
                            r: 0.009,
                            g: 0.018,
                            b: 0.04,
                            a: 1.,
                        }),
                        store: w::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            hud.draw_without_depth(device, queue, &mut pass);
        }
        queue.submit([encoder.finish()]);
        Ok(())
    }
}
fn measure(mut run: impl FnMut()) -> f64 {
    for _ in 0..128 {
        run();
    }
    let start = Instant::now();
    for _ in 0..8192 {
        run();
    }
    start.elapsed().as_secs_f64() * 1e9 / 8192.
}
// Short paths need longer samples than the search kernels above.
fn median_ns(mut step: impl FnMut()) -> f64 {
    const STEPS: usize = 200_000;
    let mut samples = [0.; 7];
    for ns in &mut samples {
        let start = Instant::now();
        for _ in 0..STEPS {
            step();
        }
        *ns = start.elapsed().as_secs_f64() * 1e9 / STEPS as f64;
    }
    samples.sort_unstable_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn tap_ns<const N: usize>(actions: &mut Actions<i32>) -> f64 {
    let mut ui = Ui::default();
    let controls = std::array::from_fn::<_, N, _>(|i| button("A", i as i32));
    let root = row(&controls);
    actions.cursor = Some(Vec2::ONE);
    median_ns(|| {
        actions.feed(Control::Mouse(0), 1.);
        actions.feed(Control::Mouse(0), 0.);
        black_box(ui.update([0., 0.], actions.ui_input(1, 2, 3, 4), black_box(root)));
        actions.end_frame();
    })
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut opts = Options::default();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--headless" => opts.headless = true,
            "--benchmark" => opts.benchmark = true,
            "--save" => opts.save = true,
            "--frames" => opts.frames = Some(args.next().context("frames")?.parse()?),
            _ => bail!("unknown argument {arg}"),
        }
    }
    ensure!(opts.frames != Some(0), "--frames must be positive");
    opts.headless |= opts.benchmark;
    if !opts.headless {
        return window::run(opts);
    }
    let instance = w::Instance::new(gpu::instance_descriptor());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let mut demo = Chamber::new(&adapter, format, SIZE, opts)?;
    let target = demo.renderer.device.create_texture(&w::TextureDescriptor {
        label: Some("Relay"),
        size: w::Extent3d {
            width: SIZE[0],
            height: SIZE[1],
            depth_or_array_layers: 1,
        },
        format,
        dimension: w::TextureDimension::D2,
        mip_level_count: 1,
        sample_count: 1,
        usage: w::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let frames = demo.opts.frames.unwrap_or(90);
    for frame in 0..frames {
        match frame {
            0 => demo.actions.feed(KeyCode::KeyD, 1.),
            30 => {
                demo.actions.feed(KeyCode::KeyD, 0.);
                demo.actions.feed(KeyCode::KeyE, 1.);
            }
            _ => (),
        }
        demo.draw(&view, Duration::from_secs_f64(1. / 60.))?;
    }
    demo.renderer
        .device
        .poll(w::PollType::wait_indefinitely())?;
    let game = demo.app.world.resources.get_mut::<Game>().context("game")?;
    if frames > 30 {
        ensure!(
            game.active[0] && !game.route.cells.is_empty(),
            "relay or pursuit failed"
        );
    }
    if demo.opts.benchmark {
        let targets: Vec<_> = (0..4099)
            .map(|i| [(i * 3571 % 4099) as f32, (i * 139 % 4099) as f32])
            .collect();
        let origin = Vec2::new(1832., 1446.);
        let scalar_ns = measure(|| {
            black_box(target::scalar(origin, black_box(&targets)));
        });
        let nearest_ns = measure(|| {
            black_box(target::nearest(origin, black_box(&targets)));
        });
        let route_ns = measure(|| {
            black_box(
                game.search
                    .find(&game.grid, [14, 2], [2, 3], &mut game.route),
            );
        });
        let grid = NavGrid::new([3, 3], 1.).context("steering grid")?;
        let mut path = Route {
            cells: vec![[1, 0], [2, 1]],
            next: 1,
        };
        let start = grid.center(path.cells[0]);
        let steer_ns = median_ns(|| {
            black_box(path.steer(black_box(&grid), black_box(start), 0.1));
        });
        let mut position = start;
        let moving_ns = median_ns(|| match path.steer(black_box(&grid), position, 0.1) {
            Steering::Move(delta) => position += delta,
            Steering::Arrived => {
                position = start;
                path.next = 1;
            }
            _ => unreachable!("open diagonal"),
        });
        let mut actions = Actions::default();
        actions.bind(1, Control::Mouse(0));
        let tap_ns_small = tap_ns::<2>(&mut actions);
        for id in 2..=16 {
            actions.bind(id, Control::Key(id as u32));
        }
        let tap_ns_large = tap_ns::<16>(&mut actions);
        let payload = json!({
            "targets": targets.len(), "scalar_ns": scalar_ns, "nearest_ns": nearest_ns,
            "route_ns": route_ns, "expanded": game.search.expanded, "frames": frames,
            "steer_ns": steer_ns, "moving_ns": moving_ns,
            "tap_ns_small": tap_ns_small, "tap_ns_large": tap_ns_large,
        });
        println!("{payload}");
        if demo.opts.save {
            report::save_section(report::SaveRequest {
                info: &adapter.get_info(),
                resolution: SIZE,
                key: "gameplay",
                payload,
                explicit_path: None,
                save_auto: true,
            })?;
        }
    }
    Ok(())
}
