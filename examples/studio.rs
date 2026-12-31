//! cargo run --release --example studio
//! Tab / Shift-Tab or up/down to focus; Space / Enter activates. Left/right,
//! Home and End adjust a slider or move the caret. Drag, type, or click.
//! `--output /tmp/studio.ppm`, `--compact`, `--day`, `--benchmark --save`.
#[path = "shared/feedback.rs"]
pub mod feedback;
#[path = "garden_sim/report.rs"]
pub mod report;
#[path = "studio/view.rs"]
pub mod view;
use anyhow::{Context, Result, bail, ensure};
use std::time::{Duration, Instant};
use vela::{
    devtools::{Inspector, json, web},
    diagnostics::FrameTimes,
    gpu::{self, wgpu as w},
    hud::Hud,
    prelude::{Actions, App, Camera, Object, RenderList, Time},
    ui::kit::{self, Command, Surface},
    winit::{
        event::{MouseButton, WindowEvent},
        event_loop::ActiveEventLoop,
        keyboard::{KeyCode, PhysicalKey},
    },
};
use view::{Model, Msg};
const TITLE: &str = "Vela / Farlight";
const SIZE: [u32; 2] = [1200, 760];
#[derive(Default)]
struct Options {
    frames: Option<u32>,
    headless: bool,
    benchmark: bool,
    save: bool,
    output: Option<String>,
    vsync: bool,
    compact: bool,
    dialog: bool,
    day: bool,
    script: bool,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Action {
    Click,
    Previous,
    Next,
    Accept,
    Tab,
}
#[derive(Default)]
struct Input {
    shift: bool,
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
            WindowEvent::ModifiersChanged(mods) => self.shift = mods.state().shift_key(),
            WindowEvent::Focused(false) => self.shift = false,
            WindowEvent::KeyboardInput {
                event,
                is_synthetic: false,
                ..
            } if event.state.is_pressed() => {
                use KeyCode::*;
                let PhysicalKey::Code(key) = event.physical_key else {
                    return Ok(());
                };
                let command = match key {
                    Escape if demo.model.confirming => {
                        demo.command = Some(Command::Dismiss);
                        None
                    }
                    Escape => {
                        events.exit();
                        None
                    }
                    ArrowLeft => Some(Command::Step(-1)),
                    ArrowRight => Some(Command::Step(1)),
                    Home => Some(Command::Home),
                    End => Some(Command::End),
                    Backspace => Some(Command::Backspace),
                    Delete => Some(Command::Delete),
                    Tab | Enter | ArrowUp | ArrowDown => None,
                    _ if demo.screen.ui.focus == Some(Msg::Name) => {
                        event.text.as_deref().map(Command::Insert)
                    }
                    _ => None,
                };
                // Consume every edit (including key repeat) even between redraws.
                if let Some(key) = command {
                    if demo.screen.ui.focus == Some(Msg::Name) {
                        demo.model.name.apply(key);
                    } else {
                        demo.command = Some(match key {
                            Command::Step(n) => Command::Step(n),
                            Command::Home => Command::Home,
                            Command::End => Command::End,
                            _ => return Ok(()),
                        });
                    }
                }
            }
            _ => (),
        }
        demo.reverse = self.shift;
        Ok(())
    }
}
struct Renderer {
    device: w::Device,
    queue: w::Queue,
}
#[derive(Default)]
struct Stats {
    quads: usize,
    controls: usize,
    ui_us: f64,
}
struct Chamber {
    renderer: Renderer,
    opts: Options,
    hud: Hud,
    clock: Time,
    app: App,
    camera: Object,
    list: RenderList,
    inspector: Inspector,
    _server: Option<web::Server>,
    feedback: feedback::Feedback,
    actions: Actions<Action>,
    reverse: bool,
    command: Option<Command<'static>>,
    screen: Surface<Msg>,
    model: Model,
    frames: FrameTimes,
    cpu: FrameTimes,
}
impl Chamber {
    fn new(
        adapter: &w::Adapter,
        format: w::TextureFormat,
        _size: [u32; 2],
        opts: Options,
    ) -> Result<Self> {
        let (device, queue) = pollster::block_on(gpu::request_device(adapter))?;
        let mut hud = Hud::with_depth_format(&device, format, None);
        hud.glyphs.reserve(2048);
        let mut app = App::new();
        app.world.resources.insert(Stats::default());
        let camera = app
            .world
            .scene
            .add("Studio")
            .with(Camera::orthographic(1., 0.1, 10.))
            .id();
        let mut inspector = Inspector::new(32);
        inspector.probe.watch_resource::<Stats>(
            |s| json!({"controls":s.controls,"quads":s.quads,"ui_us":s.ui_us}),
        );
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
            .bind(Click, MouseButton::Left)
            .bind(Previous, KeyCode::ArrowUp)
            .bind(Next, KeyCode::ArrowDown)
            .bind(Accept, KeyCode::Enter)
            .bind(Accept, KeyCode::Space)
            .bind(Tab, KeyCode::Tab);
        let screen = Surface::with_capacity(96, 24, 512);
        let model = Model {
            day: opts.day,
            confirming: opts.dialog,
            ..Model::default()
        };
        Ok(Self {
            renderer: Renderer { device, queue },
            opts,
            hud,
            clock: Time::default(),
            app,
            camera,
            list: RenderList::new(),
            inspector,
            _server: server,
            feedback: Default::default(),
            actions,
            reverse: false,
            command: None,
            screen,
            model,
            frames: FrameTimes::default(),
            cpu: FrameTimes::default(),
        })
    }
    /// Drive deterministic clicks & canvas drags using the real `Surface::hit_rect` bounds.
    fn scripted_frame(
        screen: &Surface<Msg>,
        frame: u64,
        out: &mut [vela::ui::PointerTransition; 2],
    ) -> (Option<[f32; 2]>, usize) {
        use vela::ui::PointerTransition::{Press, Release};
        let tap = |id: Msg, out: &mut [vela::ui::PointerTransition; 2]| {
            let Some(pt) = screen.hit_center(id) else {
                return (None, 0);
            };
            out[0] = Press(Some(pt));
            out[1] = Release(Some(pt));
            (Some(pt), 2)
        };
        match frame {
            2 => tap(Msg::Scene(1), out),
            4 => tap(Msg::Grid, out),
            6 => {
                let Some([x, y, w, h]) = screen.hit_rect(Msg::Viewport) else {
                    return (None, 0);
                };
                let start = [x + w * 0.35, y + h * 0.6];
                out[0] = Press(Some(start));
                (Some(start), 1)
            }
            7 => {
                let Some([x, y, w, h]) = screen.hit_rect(Msg::Viewport) else {
                    return (None, 0);
                };
                (Some([x + w * 0.55, y + h * 0.4]), 0)
            }
            8 => {
                let Some([x, y, w, h]) = screen.hit_rect(Msg::Viewport) else {
                    return (None, 0);
                };
                let end = [x + w * 0.65, y + h * 0.35];
                out[0] = Release(Some(end));
                (Some(end), 1)
            }
            10 => tap(Msg::Theme, out),
            _ => (None, 0),
        }
    }

    fn draw(&mut self, target: &w::TextureView, dt: Duration) -> Result<()> {
        let size = target.texture().size();
        let (w, h) = (size.width, size.height);
        self.inspector.update(&mut self.app, dt, |app, probe| {
            self.list.extract(&app.world.scene, self.camera, w, h)?;
            probe.capture(&app.world, self.camera, &self.list)
        })?;
        self.clock.frame += 1;
        self.frames.record(dt);
        let stats = self
            .app
            .world
            .resources
            .get_mut::<Stats>()
            .context("UI stats")?;
        self.model.advance(
            if self.inspector.paused {
                0.
            } else {
                dt.as_secs_f32()
            },
            self.frames.summary().fps,
            stats.ui_us,
            stats.quads,
        )?;
        let palette = self.model.palette();
        self.screen.palette = palette;
        let hud = &mut self.hud;
        hud.begin(w, h);
        let start = Instant::now();
        let compact = w as f32 / (h as f32) < 1.05;
        self.screen.build(
            [0., 0., w as f32, h as f32],
            view::studio(&self.model, compact),
        );
        use Action::*;
        let mut script_transitions = [vela::ui::PointerTransition::Cancel; 2];
        let event = if self.opts.script {
            let (pointer, count) =
                Self::scripted_frame(&self.screen, self.clock.frame, &mut script_transitions);
            self.screen.update(vela::ui::UiInput {
                pointer,
                transitions: &script_transitions[..count],
                ..Default::default()
            })
        } else {
            let mut ui = self.actions.ui_input(Click, Previous, Next, Accept);
            if self.actions.state(Tab).pressed {
                ui.navigate = if self.reverse { -1 } else { 1 };
            }
            self.screen.update(kit::Input {
                ui,
                command: self.command.take(),
            })
        };
        self.screen
            .paint_with(hud, |_, p, rect| view::landscape(&self.model, p, rect));
        let elapsed = start.elapsed();
        self.cpu.record(elapsed);
        stats.ui_us = elapsed.as_secs_f64() * 1e6;
        stats.quads = hud.glyphs.len();
        stats.controls = self.screen.ui.buttons.len();
        if let Some(event) = event {
            if matches!(event, kit::Event::Click(_)) {
                self.feedback.click();
            }
            self.model.reduce(event);
        }
        self.actions.end_frame();
        let Renderer { device, queue } = &self.renderer;
        let mut encoder = device.create_command_encoder(&Default::default());
        let [r, g, b, _] = palette.canvas.map(|v| f64::from(v) / 255.);
        {
            let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                color_attachments: &[Some(w::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    depth_slice: None,
                    ops: w::Operations {
                        load: w::LoadOp::Clear(w::Color { r, g, b, a: 1. }),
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
            "--day" => opts.day = true,
            "--script" => opts.script = true,
            "--dialog" => opts.dialog = true,
            "--compact" => opts.compact = true,
            "--output" => opts.output = Some(args.next().context("output")?),
            "--frames" => opts.frames = Some(args.next().context("frames")?.parse()?),
            _ => bail!("unknown argument {arg}"),
        }
    }
    ensure!(opts.frames != Some(0), "--frames must be positive");
    opts.headless |= opts.benchmark || opts.output.is_some() || opts.script;
    let size = if opts.compact { [680, 1320] } else { SIZE };
    if !opts.headless {
        let cfg = vela::preview::WindowConfig {
            title: TITLE.into(),
            size,
            vsync: opts.vsync,
            frames: opts.frames,
            ..Default::default()
        };
        return vela::preview::run_window_with(cfg, move |adapter, format, extent| {
            struct StudioHost {
                demo: Chamber,
                input: Input,
            }
            impl vela::preview::WindowHost for StudioHost {
                fn device(&self) -> &w::Device {
                    &self.demo.renderer.device
                }
                fn queue(&self) -> &w::Queue {
                    &self.demo.renderer.queue
                }
                fn inspector(&mut self) -> Option<&mut Inspector> {
                    Some(&mut self.demo.inspector)
                }
                fn draw(&mut self, tick: vela::preview::FrameTick<'_>) -> Result<()> {
                    self.demo.draw(tick.target, tick.dt)
                }
                fn event(
                    &mut self,
                    events: &ActiveEventLoop,
                    event: WindowEvent,
                    size: [u32; 2],
                ) -> Result<()> {
                    self.input.handle(&mut self.demo, events, event, size[1])
                }
                fn should_exit(&self) -> bool {
                    self.demo.opts.frames.map(u64::from) == Some(self.demo.clock.frame)
                }
            }
            Ok(StudioHost {
                demo: Chamber::new(adapter, format, extent, opts)?,
                input: Input::default(),
            })
        });
    }
    let instance = w::Instance::new(gpu::instance_descriptor());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let mut demo = Chamber::new(&adapter, format, size, opts)?;
    let target = demo.renderer.device.create_texture(&w::TextureDescriptor {
        label: Some(TITLE),
        size: w::Extent3d {
            width: size[0],
            height: size[1],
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
    let frames = demo.opts.frames.unwrap_or(180);
    let start = Instant::now();
    for _ in 0..frames {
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
    if demo.opts.benchmark {
        let cpu = demo.cpu.summary();
        let payload = json!({"resolution":size,"frames":frames,"wall_ms":wall_ms,"samples":cpu.samples,
            "mean_us":cpu.mean_ms*1000.,"p95_us":cpu.p95_ms*1000.,"nodes":demo.screen.tree.nodes.len(),
            "controls":demo.screen.ui.buttons.len(),"quads":demo.hud.glyphs.len()});
        println!("{payload}");
        if demo.opts.save {
            report::save_section(report::SaveRequest {
                info: &adapter.get_info(),
                resolution: size,
                key: "studio",
                payload,
                explicit_path: None,
                save_auto: true,
            })?;
        }
    }
    Ok(())
}
