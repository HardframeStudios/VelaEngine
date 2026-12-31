//! cargo run --release --example gameplay
//! Walk to the gold relays with WASD (or left stick), use E or south button.
//! Navigate the dock with arrows and Enter, D-pad and Start, or the mouse;
//! P pauses, T toggles the scout trail, B remaps the use key.
//! `--benchmark --save` exercises the same view and simulation offscreen;
//! `--output /tmp/relay.ppm` captures the last headless frame.
#[path = "shared/feedback.rs"]
pub mod feedback;
#[path = "gameplay_sim/hud.rs"]
pub mod hud;
#[path = "garden_sim/report.rs"]
pub mod report;
#[path = "afterlight/window.rs"]
mod window;
use anyhow::{Context, Result, bail, ensure};
use std::{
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
    output: Option<String>,
    vsync: bool,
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
    Hold,
    Trail,
    Swap,
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Message {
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
pub struct Game {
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
    mfd: hud::Mfd,
    show_route: bool,
    rebound: bool,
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
            .bind(Accept, KeyCode::Enter)
            .bind(Hold, KeyCode::KeyP)
            .bind(Trail, KeyCode::KeyT)
            .bind(Swap, KeyCode::KeyB);
        #[cfg(feature = "gamepad")]
        actions
            .axis(Horizontal, (0, Axis::LeftStickX), 1., 0.15)
            .axis(Vertical, (0, Axis::LeftStickY), -1., 0.15)
            .bind(Use, (0, Button::South))
            .bind(Next, (0, Button::DPadDown))
            .bind(Previous, (0, Button::DPadUp))
            .bind(Accept, (0, Button::Start));
        let mut hud = Hud::with_depth_format(&device, format, None);
        hud.glyphs.reserve(1024);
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
            mfd: hud::Mfd::default(),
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
        self.mfd.frames.record(dt);
        let game = self.app.world.resources.get_mut::<Game>().context("game")?;
        let clicked = self.mfd.draw(
            hud,
            &hud::Frame {
                game,
                scene: &self.app.world.scene,
                screen: [w as f32, h as f32],
                show_route: self.show_route,
                rebound: self.rebound,
            },
            a.ui_input(Click, Previous, Next, Accept),
        )?;
        // Keys and dock clicks share one command path.
        let keyed = [
            (Hold, Message::Pause),
            (Trail, Message::Route),
            (Swap, Message::Rebind),
        ]
        .map(|(action, message)| a.state(action).pressed.then_some(message));
        for message in keyed.into_iter().chain([clicked]).flatten() {
            self.mfd.feedback.click();
            match message {
                Message::Pause => game.paused = !game.paused,
                Message::Route => self.show_route = !self.show_route,
                Message::Rebind => {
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
            }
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
                            r: 0.002,
                            g: 0.005,
                            b: 0.006,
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
    let mut opts = Options {
        vsync: vela::gpu::DEFAULT_VSYNC,
        ..Default::default()
    };
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--headless" => opts.headless = true,
            "--benchmark" => opts.benchmark = true,
            "--save" => opts.save = true,
            "--vsync" => opts.vsync = true,
            "--no-vsync" => opts.vsync = false,
            "--output" => opts.output = Some(args.next().context("output")?),
            "--frames" => opts.frames = Some(args.next().context("frames")?.parse()?),
            _ => bail!("unknown argument {arg}"),
        }
    }
    ensure!(opts.frames != Some(0), "--frames must be positive");
    opts.headless |= opts.benchmark || opts.output.is_some();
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
        usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let frames = demo.opts.frames.unwrap_or(90);
    let start = Instant::now();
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
    let wall_ms = start.elapsed().as_secs_f64() * 1000. / f64::from(frames);
    if let Some(path) = &demo.opts.output {
        vela::devtools::readback::save_image(
            &demo.renderer.device,
            &demo.renderer.queue,
            &target,
            path,
        )?;
    }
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
        let label_ns = |label: &str| {
            median_ns(|| {
                black_box(text::<()>(black_box(label)).size);
            })
        };
        let short_ns = label_ns("Continue");
        let long_ns = label_ns(&"Mission control ".repeat(16));
        let multiline_ns = label_ns(&"Telemetry online\n".repeat(8));
        let mut offset_grid = NavGrid::new([32, 32], 0.75).context("offset grid")?;
        offset_grid.origin = Vec2::splat(-6.);
        let offset_cell_ns = median_ns(|| {
            black_box(black_box(&offset_grid).cell(black_box(Vec2::new(1.25, -0.125))));
        });
        let offset_scalar_ns = median_ns(|| {
            let grid = black_box(&offset_grid);
            let point = black_box(Vec2::new(1.25, -0.125));
            let cell = grid.offset_cell_scalar(point);
            black_box(
                (point.cmpge(grid.origin).all() && grid.index(cell).is_some()).then_some(cell),
            );
        });
        let mut motion = Actions::default();
        motion
            .axis(0, Control::MotionX, 2., 0.)
            .bind(1, Control::MotionY);
        let direction_ns = median_ns(|| {
            motion.feed(Control::MotionX, black_box(2.));
            motion.feed(Control::MotionY, black_box(3.));
            black_box(motion.direction(0, 1));
            motion.end_frame();
        });
        let mut scene = Scene::new();
        let actor = scene.add("actor").at(1e9, 0., 0.).id();
        let root = scene.add("rig").at(1e9, 0., 0.).id();
        scene.child(root, "relay")?.at(0.25, 0., 0.).with(Trigger {
            half: Vec3::ONE,
            interactive: true,
        });
        scene.update_world();
        let mut sensor = Sensor::new(actor);
        let mut events = Events::default();
        let sensor_ns = median_ns(|| {
            sensor.update(black_box(&scene), false, &mut events);
            black_box(sensor.focus);
        });
        let spawn_objects = 100_000;
        let [camera_us, pair_us] = measure_spawn(spawn_objects, 120)?;
        let payload = json!({
            "offset_cell_ns": offset_cell_ns, "offset_scalar_ns": offset_scalar_ns,
            "direction_ns": direction_ns, "sensor_ns": sensor_ns,
            "targets": targets.len(), "scalar_ns": scalar_ns, "nearest_ns": nearest_ns,
            "route_ns": route_ns, "expanded": game.search.expanded, "frames": frames,
            "wall_ms": wall_ms, "resolution": SIZE,
            "steer_ns": steer_ns, "moving_ns": moving_ns,
            "tap_ns_small": tap_ns_small, "tap_ns_large": tap_ns_large,
            "label_ns": [short_ns, long_ns, multiline_ns],
            "spawn": {"objects": spawn_objects, "camera_us": camera_us, "pair_us": pair_us},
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

/// Median extraction time of a frame that only turns the camera, and of one in which an
/// object also dies and another is born. The two kinds of frame alternate.
fn measure_spawn(objects: usize, frames: usize) -> Result<[f64; 2]> {
    let cube = Geometry::box_geometry(1., 1., 1.)?;
    let mut scene = Scene::new();
    scene.reserve(objects + 1);
    let camera = scene
        .add("camera")
        .with(Camera::perspective(60., 0.1, 500.))
        .id();
    let side = (objects as f32).cbrt().ceil() as usize;
    let spawn = |scene: &mut Scene, i: usize| {
        let [x, y, z] = [i % side, i / side % side, i / side / side]
            .map(|cell| 3. * (cell as f32 - 0.5 * side as f32));
        scene
            .add("object")
            .at(x, y, z)
            .with(Mesh::new(cube.clone(), Vec3::ONE))
            .id()
    };
    let mut ids: Vec<_> = (0..objects).map(|i| spawn(&mut scene, i)).collect();
    let mut list = RenderList::new();
    list.capture(&mut scene, camera, 1920, 1080)?;
    let mut samples = [Vec::with_capacity(frames), Vec::with_capacity(frames)];
    for frame in 0..2 * frames {
        scene.transform_mut(camera)?.rotation = Quat::from_rotation_y(frame as f32 * 0.01);
        if frame % 2 == 1 {
            let at = frame * 7919 % objects;
            scene.remove(ids[at])?;
            ids[at] = spawn(&mut scene, at);
        }
        let start = Instant::now();
        list.capture(&mut scene, camera, 1920, 1080)?;
        samples[frame % 2].push(start.elapsed().as_secs_f64() * 1e6);
    }
    Ok(samples.map(|mut samples| {
        samples.sort_by(f64::total_cmp);
        samples[frames / 2]
    }))
}
