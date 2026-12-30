//! cargo run --release --example arakis
//! --planet | --dunes | --static | --cone | --chute | --compare
//! --stress   --contours   --pour-seconds 3   --mip-bias 0   --cell-pixels 0 (full mesh)
//! --material sand|fine|coarse|gravel|silt|loam|clay|basalt   --grain-mm 0.8
//! --compare --material fine,loam,clay   (same rate, different aggregates)
//! --view orbit|still|macro|top|descent   --range-km 50   --station -18,5 (east,north degrees)
//! --frames 180   --output /tmp/arakis.png
//! 0..5 specimen, M material, [ ] diameter. Drag to pour, right drag orbit, wheel zoom.
//! D descend, P gate, +/- flow, R reset, A tour, Tab contours, Space pause, H instruments.
pub mod experiment;
pub mod instruments;
pub mod orbit;
pub mod planet;
#[path = "../garden_sim/report.rs"]
pub mod report;
pub mod stage;
pub mod survey;
pub mod window;

use anyhow::{Context, Result, bail, ensure};
use experiment::{CONTOUR, CUT, Detail, Experiment, Layer, NAMES, Samples, Specimen};
use instruments::{Action, Layout, Panel};
use orbit::{FOV_DEGREES, Motion, Orbit};
use std::time::Duration;
use vela::{
    devtools::{Inspector, Value, json, web},
    diagnostics::FrameTimes,
    gpu::{
        self,
        sand::{GrainPacket, SandFrame, SandPass, SandStyle, Work},
        wgpu as w,
    },
    hud::Hud,
    prelude::*,
    preview::{self, Options, Preview},
    sand::{Kind, Patch},
    time::Instant,
    winit::{
        event::{MouseButton, MouseScrollDelta, WindowEvent},
        event_loop::ActiveEventLoop,
        keyboard::{KeyCode, PhysicalKey},
    },
};

#[derive(Clone, Copy, Default)]
pub enum Shot {
    #[default]
    Orbit,
    Still,
    Macro,
    Top,
    Descent,
}
#[derive(Clone, Copy, Default)]
pub struct Setup {
    pub scene: Specimen,
    pub samples: Samples,
    pub shot: Shot,
    pub stress: bool,
    pub contours: bool,
    pub mip_bias: f32,
    pub cell_pixels: Option<f32>,
    pub stop: Option<f32>,
    pub range_km: Option<f32>,
    pub planet: planet::Planet,
}
impl Setup {
    pub fn detail(self) -> Detail {
        let mut detail = if self.stress {
            Detail::stress()
        } else {
            Detail::default()
        };
        if self.scene == Specimen::Planet {
            detail.planet = self.planet;
            detail.spray.run = 0.029 * detail.planet.radius;
            detail.spray.bounce = 0.008 * detail.planet.radius;
            detail.spray.dispersion = 0.005 * detail.planet.radius;
            // A short exposure gives a continuous near-field stream. A
            // high sample count already covers the same pixels in stress mode.
            if !self.stress {
                detail.spray.shutter = 1. / 3200.;
            }
        }
        detail
    }
    pub fn lens(self) -> Camera {
        if self.scene == Specimen::Planet {
            let planet = self.detail().planet;
            Camera::perspective(
                FOV_DEGREES,
                planet.radius * planet.range[0] * 0.005,
                planet.radius * planet.range[1] * 4.,
            )
        } else {
            Camera::perspective(FOV_DEGREES, 0.002, 12.)
        }
    }
    pub fn style(self) -> SandStyle {
        let detail = self.detail();
        let base = SandStyle {
            mixture: self.samples.mixture(),
            mip_bias: self.mip_bias,
            ..SandStyle::default()
        };
        if self.scene == Specimen::Planet {
            SandStyle {
                sun: detail.planet.sun,
                cell_pixels: self.cell_pixels.unwrap_or(base.cell_pixels),
                shadow_radius: detail.meridians / 20,
                ambient: Vec3::new(0.15, 0.145, 0.23),
                intensity: 2.52,
                // At orbital distances particles represent a sample of
                // the flow, never metre-wide spheres on the ground.
                pixel_radius: 0.55,
                grain_scale: detail.planet.radius * 0.00032,
                wind: detail.planet.wind,
                ripple_pitch: detail.planet.radius * detail.planet.ripple,
                ..base
            }
        } else {
            SandStyle {
                base: Some(CUT),
                sun: match self.scene {
                    Specimen::Dunes | Specimen::Static => Vec3::new(-0.94, 0.35, -0.29),
                    _ => Vec3::new(-0.96, 0.36, 0.07),
                },
                shadow_radius: detail.columns / 3,
                ..base
            }
        }
    }
    pub fn renderer(
        self,
        device: &w::Device,
        format: w::TextureFormat,
    ) -> Result<(SandPass, Vec<GrainPacket>)> {
        let detail = self.detail();
        let cap = if self.scene == Specimen::Static {
            0
        } else {
            detail.air_capacity() + detail.trace_capacity()
        };
        let mut pass = SandPass::new(device, format, detail.grid(self.scene), cap)
            .context("adapter cannot hold this surface")?;
        pass.style = self.style();
        pass.spray = detail.spray;
        Ok((pass, Vec::with_capacity(cap)))
    }
}

pub struct Lab {
    pub setup: Setup,
    pub options: Options,
    pub app: App,
    pub inspector: Inspector,
    pub server: Option<web::Server>,
    pub camera: Object,
    pub orbit: Orbit,
    pub list: RenderList,
    pub device: w::Device,
    pub queue: w::Queue,
    pub format: w::TextureFormat,
    pub size: [u32; 2],
    pub depth: w::TextureView,
    pub table: stage::Table,
    pub renderer: SandPass,
    pub local: Vec<SandPass>,
    pub work: Work,
    pub packets: Vec<GrainPacket>,
    pub hud: Hud,
    pub times: FrameTimes,
    pub clock: Instant,
    pub buffer: String,
}
impl Lab {
    pub fn reset(&mut self, scene: Specimen) -> Result<()> {
        let setup = Setup {
            scene,
            ..self.setup
        };
        let orbit = Orbit {
            cursor: self.orbit.cursor,
            ..Orbit::new(setup)
        };
        let sim = Experiment::new(
            scene,
            setup.detail(),
            setup.stop,
            setup.samples,
            orbit.distance,
        )?;
        if self.renderer.grid != sim.surface().grid
            || (scene == Specimen::Static) != (self.setup.scene == Specimen::Static)
        {
            (self.renderer, self.packets) = setup.renderer(&self.device, self.format)?;
        }
        self.renderer.cached_light = None;
        self.renderer.style = setup.style();
        self.app.world.scene.insert(self.camera, setup.lens())?;
        self.app.world.resources.insert(sim);
        self.setup = setup;
        self.orbit = orbit;
        self.local.clear();
        self.inspector.set_paused(false);
        Ok(())
    }
    pub fn simulation(&self) -> Result<&Experiment> {
        self.app
            .world
            .resources
            .get::<Experiment>()
            .context("missing experiment")
    }
    pub fn hover(&self) -> Option<Action> {
        if self.options.hide {
            return None;
        }
        Layout::new(self.size).hit(self.setup.scene, self.orbit.cursor?)
    }
    pub fn command(&mut self, action: Action) -> Result<()> {
        if let Action::Scene(scene) = action {
            return self.reset(scene);
        }
        let sim = self
            .app
            .world
            .resources
            .get_mut::<Experiment>()
            .context("missing experiment")?;
        match action {
            Action::Feed(kind) => {
                sim.select(kind);
                if let Layer::Fixed(surface) = &mut sim.layer {
                    for cell in &mut surface.cells {
                        *cell = kind.coat(*cell);
                    }
                    self.renderer.cached_light = None;
                }
            }
            Action::Finer | Action::Natural | Action::Coarser => {
                let k = sim.samples.kinds(sim.scene)[0];
                let mm = self.renderer.style.mixture[k].mean_diameter() * 1000.;
                let factor = if action == Action::Finer {
                    0.75
                } else {
                    1. / 0.75
                };
                sim.samples.diameters_mm[k as usize] =
                    (action != Action::Natural).then_some((mm * factor).clamp(0.05, 8.));
                let mix = sim.samples.mixture();
                if let Layer::Live(f) = &mut sim.layer {
                    ensure!(f.sand.set_material(k, mix[k]), "invalid material");
                    for parent in &mut f.parents {
                        ensure!(parent.set_material(k, mix[k]), "invalid material");
                    }
                }
                self.renderer.style.mixture = mix;
            }
            Action::Gate if matches!(sim.layer, Layer::Live(_)) => {
                sim.feeding = !sim.feeding;
                sim.stop = None;
            }
            _ => {}
        }
        self.setup.samples = sim.samples;
        Ok(())
    }
    pub fn key(&mut self, events: &ActiveEventLoop, key: KeyCode) -> Result<()> {
        match key {
            KeyCode::Escape => events.exit(),
            KeyCode::Digit0 => self.reset(Specimen::Planet)?,
            KeyCode::Digit1 => self.reset(Specimen::Dunes)?,
            KeyCode::Digit2 => self.reset(Specimen::Cone)?,
            KeyCode::Digit3 => self.reset(Specimen::Flume)?,
            KeyCode::Digit4 => self.reset(Specimen::Static)?,
            KeyCode::Digit5 => self.reset(Specimen::Compare)?,
            KeyCode::KeyM => {
                let kind = self.setup.samples.kinds(self.setup.scene)[0];
                self.command(Action::Feed(
                    Kind::ALL[(kind as usize + 1) % Kind::ALL.len()],
                ))?;
            }
            KeyCode::BracketLeft => self.command(Action::Finer)?,
            KeyCode::BracketRight => self.command(Action::Coarser)?,
            KeyCode::KeyP => self.command(Action::Gate)?,
            KeyCode::KeyR => self.reset(self.setup.scene)?,
            KeyCode::KeyA => {
                self.orbit.motion = if matches!(self.orbit.motion, Motion::Tour) {
                    Motion::Free
                } else {
                    Motion::Tour
                };
            }
            KeyCode::KeyD => self.orbit.descend(),
            KeyCode::KeyH => self.options.hide = !self.options.hide,
            KeyCode::Tab => self.setup.contours = !self.setup.contours,
            KeyCode::Space => self.inspector.set_paused(!self.inspector.paused),
            _ => {
                let sim = self
                    .app
                    .world
                    .resources
                    .get_mut::<Experiment>()
                    .context("missing experiment")?;
                match key {
                    KeyCode::Equal | KeyCode::NumpadAdd => sim.rate = (sim.rate * 1.25).min(4.),
                    KeyCode::Minus | KeyCode::NumpadSubtract => {
                        sim.rate = (sim.rate / 1.25).max(0.125)
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }
}
impl Preview for Lab {
    type Setup = Setup;
    fn new(
        adapter: &w::Adapter,
        format: w::TextureFormat,
        size: [u32; 2],
        setup: Setup,
        options: Options,
    ) -> Result<Self> {
        let (device, queue) = gpu::block_on(gpu::request_device(adapter))?;
        let depth = gpu::depth_texture(&device, size[0], size[1]);
        let table = stage::Table::new(&device, format)?;
        let mut hud = Hud::new(&device, format);
        hud.glyphs.reserve(1024);
        let orbit = Orbit::new(setup);
        let sim = Experiment::new(
            setup.scene,
            setup.detail(),
            setup.stop,
            setup.samples,
            orbit.distance,
        )?;
        let (renderer, packets) = setup.renderer(&device, format)?;
        let mut app = App::new();
        app.schedule.max_steps = 3;
        let camera = app.world.scene.add("Survey camera").with(setup.lens()).id();
        app.add_plugin(sim);
        let inspector = Inspector::new(32);
        let server = if options.headless {
            None
        } else {
            let server = web::listen_with_fallback(inspector.hub(), None)?;
            eprintln!("DevTools http://{}/", server.addr);
            Some(server)
        };
        Ok(Self {
            setup,
            options,
            app,
            inspector,
            server,
            camera,
            orbit,
            list: RenderList::new(),
            device,
            queue,
            format,
            size,
            depth,
            table,
            renderer,
            local: Vec::with_capacity(setup.detail().levels as usize),
            work: Work::default(),
            packets,
            hud,
            times: FrameTimes::default(),
            clock: Instant::now(),
            buffer: String::with_capacity(64),
        })
    }
    fn device(&self) -> &w::Device {
        &self.device
    }
    fn queue(&self) -> &w::Queue {
        &self.queue
    }
    fn inspector(&mut self) -> &mut Inspector {
        &mut self.inspector
    }
    fn fixed(&self) -> Duration {
        self.app.schedule.fixed
    }
    fn draw(&mut self, target: &w::TextureView, dt: Duration) -> Result<()> {
        let now = Instant::now();
        self.times.record(now - self.clock);
        self.clock = now;
        let size = target.texture().size();
        let viewport = [size.width, size.height];
        if viewport != self.size {
            self.depth = gpu::depth_texture(&self.device, size.width, size.height);
            self.size = viewport;
        }
        let hover = self.hover();
        let sim = self
            .app
            .world
            .resources
            .get_mut::<Experiment>()
            .context("missing experiment")?;
        if !self.inspector.paused && !self.orbit.pour {
            self.orbit.survey(dt.as_secs_f32(), sim);
        }
        sim.range = self.orbit.distance;
        if let Some(planet) = self.orbit.planet {
            sim.viewer = Vec2::new(self.orbit.yaw, -self.orbit.pitch) * planet.radius;
            sim.probe = matches!(self.orbit.motion, Motion::Probe);
        }
        let seconds = if self.inspector.paused {
            0.
        } else {
            dt.as_secs_f32()
        };
        *self.app.world.scene.transform_mut(self.camera)? = self.orbit.pose(viewport, sim, seconds);
        sim.manual = if self.orbit.pour && hover.is_none() {
            self.orbit.pick(sim, viewport)
        } else {
            None
        };
        let captured = self.inspector.update(&mut self.app, dt, |app, probe| {
            self.list
                .extract(&app.world.scene, self.camera, size.width, size.height)?;
            let mut frame = probe.capture(&app.world, self.camera, &self.list)?;
            frame.size = Some(viewport);
            if let Some(s) = app.world.resources.get::<Experiment>() {
                if s.scene == Specimen::Planet {
                    frame
                        .metric("Range (km)", f64::from(s.range) * 0.001)
                        .metric("Deposited (km³)", s.volume() * 1e-9)
                        .metric("Flux (km³/s)", s.rate() * 1e-9);
                } else {
                    frame.metric("Deposited (mL)", s.volume() * 1e6);
                }
                frame
                    .metric("Column visits", s.step.visited)
                    .metric("Transfers", s.step.transfers)
                    .metric("Transport (ms)", s.elapsed.as_secs_f64() * 1000.);
            }
            Ok::<_, ViewError>(frame)
        })?;
        if !captured {
            self.list
                .extract(&self.app.world.scene, self.camera, size.width, size.height)?;
        }
        let sim = self
            .app
            .world
            .resources
            .get_mut::<Experiment>()
            .context("missing experiment")?;
        self.packets.clear();
        let planet = sim.detail.planet;
        self.renderer.spray = sim.detail.spray;
        let mut contour = CONTOUR;
        if sim.scene == Specimen::Planet {
            let scale = planet.brush(sim.range);
            let projection = self.list.projection_matrix().y_axis.y * 0.5 * size.height as f32;
            self.renderer.spray.copies =
                planet.spray_samples(sim.range, projection, sim.detail.spray.copies);
            self.renderer.spray.run *= scale;
            self.renderer.spray.bounce *= scale;
            self.renderer.spray.dispersion *= scale;
            contour = sim.range * 0.012;
        }
        self.renderer.style.contours = if self.setup.contours { contour } else { 0. };
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let mut work = Work::default();
        let mut depth = 0;
        match &mut sim.layer {
            Layer::Fixed(s) => {
                work = self
                    .renderer
                    .prepare(
                        &self.queue,
                        &mut encoder,
                        s,
                        SandFrame {
                            view: &self.list,
                            viewport,
                            dirty: Patch::default(),
                            packets: &[],
                            flying: 0,
                        },
                    )
                    .context("invalid fixed surface")?;
            }
            Layer::Live(f) => {
                f.stream(sim.tick, &mut self.packets);
                depth = f.parents.len();
                let style = self.renderer.style;
                let spray = self.renderer.spray;
                // Keep the buffers for the next visit, but draw only active charts.
                for (level, field) in f.parents.iter_mut().chain([&mut f.sand]).enumerate() {
                    let grid = field.surface.grid;
                    let renderer = if level == 0 {
                        &mut self.renderer
                    } else {
                        if level > self.local.len() {
                            self.local.push(
                                self.renderer
                                    .layer(&self.device, grid)
                                    .context("adapter cannot hold local dunes")?,
                            );
                        }
                        let local = &mut self.local[level - 1];
                        if grid != local.grid {
                            local.grid = grid;
                            local.cached_light = None;
                        }
                        local.style = style;
                        local.style.skirt = window::skirt(grid, f.focus_point, sim.range);
                        local.spray = spray;
                        local
                    };
                    let dirty = field.take_dirty();
                    work += renderer
                        .prepare(
                            &self.queue,
                            &mut encoder,
                            &field.surface,
                            SandFrame {
                                view: &self.list,
                                viewport,
                                dirty,
                                packets: if level == depth { &self.packets } else { &[] },
                                flying: if level == depth {
                                    f.rain.parcels.len()
                                } else {
                                    0
                                },
                            },
                        )
                        .context("invalid sand frame")?;
                }
            }
        }
        self.work = work;
        self.hud.begin(size.width, size.height);
        if !self.options.hide {
            Panel {
                times: &self.times,
                layout: Layout::new(viewport),
                hover,
                work,
                paused: self.inspector.paused,
                contours: self.setup.contours,
                text: &mut self.buffer,
            }
            .draw(&mut self.hud, sim)?;
        }
        {
            let mut pass =
                gpu::begin_pass_fast(&mut encoder, target, &self.depth, Vec3::ZERO, None);
            for local in self.local[..depth].iter().rev() {
                local.draw(&mut pass);
            }
            self.renderer.draw(&mut pass);
            self.table
                .draw(&self.list, &self.queue, &mut pass, &self.renderer);
            if !self.options.hide {
                self.hud.draw(&self.device, &self.queue, &mut pass);
            }
        }
        self.queue.submit([encoder.finish()]);
        Ok(())
    }
    fn sample(&self) -> Result<(f64, usize)> {
        let sim = self.simulation()?;
        Ok((sim.elapsed.as_secs_f64() * 1000., sim.step.visited))
    }
    fn metrics(&self) -> Result<Value> {
        let sim = self.simulation()?;
        let (active, air, issued, levels, pitch) = match &sim.layer {
            Layer::Fixed(s) => (0, 0, 0, 0, s.grid.spacing),
            Layer::Live(f) => {
                let air = f
                    .rain
                    .parcels
                    .iter()
                    .map(|p| u64::from(p.units))
                    .sum::<u64>();
                let scale = f.multiplier(sim.detail);
                ensure!(
                    f.issued == f.deposited(sim.detail) + air * scale && f.rejected == 0,
                    "sample lost volume"
                );
                (
                    f.sand.frontier.len(),
                    air * scale,
                    f.issued,
                    f.parents.len(),
                    f.sand.surface.grid.spacing,
                )
            }
        };
        let work = self.work;
        let lod = self
            .renderer
            .globe
            .as_ref()
            .map(|g| g.lod)
            .unwrap_or_default();
        let kinds = sim.samples.kinds(sim.scene);
        let grades = kinds.map(|k| self.renderer.style.mixture[k].diameter.map(|d| d * 1000.));
        Ok(
            json!({"specimen":sim.scene.name(), "stress":self.setup.stress, "grid":sim.surface().grid.size,
            "materials":kinds.map(|k| NAMES[k as usize]), "diameter_mm":grades,
            "deposited_ml":sim.volume() * 1e6,"issued_units":issued,"in_flight_units":air,"active":active,
            "range_m":sim.range, "rate_m3_s":sim.rate(), "deposited_m3":sim.volume(),
            "detail_levels":levels,"spacing_m":pitch,
            "mesh_stride":lod.stride,"mesh_morph":lod.morph,"mip_bias":self.setup.mip_bias,
            "surface_bytes":work.surface_bytes,"bake_rows":work.bake_rows,"packet_bytes":work.packet_bytes,
            "bake_cells":work.bake_cells,"surface_vertices":work.surface_vertices,
            "grains":work.grains,"hud":!self.options.hide}),
        )
    }
    fn input(&mut self, events: &ActiveEventLoop, event: WindowEvent, height: u32) -> Result<()> {
        match event {
            WindowEvent::Focused(false) | WindowEvent::CursorLeft { .. } => {
                self.orbit.cursor = None;
                self.orbit.drag = false;
                self.orbit.pour = false;
            }
            WindowEvent::CursorMoved { position, .. } => {
                let p = Vec2::new(position.x as f32, position.y as f32);
                if self.orbit.drag
                    && let Some(old) = self.orbit.cursor
                {
                    self.orbit.turn(p - old, height);
                }
                self.orbit.cursor = Some(p);
            }
            WindowEvent::MouseInput {
                button: MouseButton::Right,
                state,
                ..
            } => {
                self.orbit.drag = state.is_pressed();
                self.orbit.motion = Motion::Probe;
            }
            WindowEvent::MouseInput {
                button: MouseButton::Left,
                state,
                ..
            } => {
                self.orbit.pour = false;
                if state.is_pressed() {
                    if let Some(action) = self.hover() {
                        self.command(action)?;
                    } else if let Some(sim) = self.app.world.resources.get_mut::<Experiment>()
                        && matches!(sim.layer, Layer::Live(_))
                        && self.orbit.pick(sim, self.size).is_some()
                    {
                        self.orbit.pour = true;
                        self.orbit.motion = Motion::Probe;
                        sim.feeding = false;
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 60.,
                };
                if let Some(sim) = self.app.world.resources.get::<Experiment>() {
                    self.orbit.zoom(lines, sim, self.size);
                }
            }
            WindowEvent::KeyboardInput { event, .. }
                if event.state.is_pressed() && !event.repeat =>
            {
                if let PhysicalKey::Code(key) = event.physical_key {
                    self.key(events, key)?;
                }
            }
            _ => {}
        }
        Ok(())
    }
}
pub fn main() -> Result<()> {
    let mut setup = Setup::default();
    let mut diameter = None;
    let options = Options::parse(std::env::args().skip(1), |flag, args| {
        match flag {
            "--planet" => setup.scene = Specimen::Planet,
            "--dunes" => setup.scene = Specimen::Dunes,
            "--static" => setup.scene = Specimen::Static,
            "--cone" => setup.scene = Specimen::Cone,
            "--chute" => setup.scene = Specimen::Flume,
            "--compare" => setup.scene = Specimen::Compare,
            "--material" => {
                let input = preview::value(args, flag)?;
                let mut kinds = [Kind::Sand; 3];
                let mut count = 0;
                for name in input.split(',') {
                    let kind = Kind::ALL
                        .into_iter()
                        .find(|&k| name.eq_ignore_ascii_case(NAMES[k as usize]))
                        .context(
                            "expected sand, fine, coarse, gravel, silt, loam, clay or basalt",
                        )?;
                    *kinds.get_mut(count).context("at most three feeds")? = kind;
                    count += 1;
                }
                ensure!(
                    count == 1 || count == 3,
                    "--material expects one or three names"
                );
                setup.samples.feeds = Some(if count == 1 { [kinds[0]; 3] } else { kinds });
            }
            "--grain-mm" => {
                let mm = preview::value(args, flag)?.parse::<f32>()?;
                ensure!(
                    (0.05..=8.).contains(&mm),
                    "grain diameter must be 0.05..8 mm"
                );
                diameter = Some(mm);
            }
            "--cell-pixels" => {
                let pixels = preview::value(args, flag)?.parse::<f32>()?;
                ensure!(
                    pixels.is_finite() && pixels >= 0.,
                    "expected non-negative cell size"
                );
                setup.cell_pixels = Some(pixels);
            }
            "--mip-bias" => {
                setup.mip_bias = preview::value(args, flag)?.parse()?;
                ensure!(
                    (-2.0..=4.0).contains(&setup.mip_bias),
                    "mip bias must be -2..4 octaves"
                );
            }
            "--contours" => setup.contours = true,
            "--stress" => setup.stress = true,
            "--pour-seconds" => {
                let seconds = preview::value(args, flag)?.parse::<f32>()?;
                ensure!(
                    seconds.is_finite() && seconds >= 0.,
                    "duration must be finite and non-negative"
                );
                setup.stop = Some(seconds);
            }
            "--station" => {
                let site = preview::value(args, flag)?;
                let (lon, lat) = site
                    .split_once(',')
                    .context("--station east,north (degrees)")?;
                let x = lon.parse::<f32>()?;
                let y = lat.parse::<f32>()?;
                ensure!(
                    (-180.0..=180.).contains(&x) && (-90.0..=90.).contains(&y),
                    "invalid longitude or latitude"
                );
                setup.planet.station = Vec2::new(x.to_radians(), -y.to_radians());
                setup.planet.traverse = Vec2::ZERO;
            }
            "--range-km" => {
                let km = preview::value(args, flag)?.parse::<f32>()?;
                ensure!(
                    km.is_finite() && km > 0.,
                    "range must be finite and positive"
                );
                setup.range_km = Some(km);
            }
            "--view" => {
                setup.shot = match preview::value(args, flag)?.as_str() {
                    "orbit" => Shot::Orbit,
                    "still" => Shot::Still,
                    "macro" => Shot::Macro,
                    "top" => Shot::Top,
                    "descent" => Shot::Descent,
                    _ => bail!("--view orbit|still|macro|top|descent"),
                }
            }
            _ => bail!("unknown option {flag}"),
        }
        Ok(())
    })?;
    for kind in setup.samples.kinds(setup.scene) {
        setup.samples.diameters_mm[kind as usize] = diameter;
    }
    if let Some(run) = preview::run::<Lab>("Vela / Arakis", [1600, 900], setup, options)? {
        let key = match (setup.scene, setup.stress) {
            (Specimen::Planet, true) => "arakis_planet_stress",
            (_, true) => "arakis_stress",
            (Specimen::Static, false) => "arakis_static",
            (Specimen::Planet, false) => "arakis",
            _ => "arakis_lab",
        };
        report::save_section(report::SaveRequest {
            info: &run.info,
            resolution: run.resolution,
            key,
            payload: run.payload,
            explicit_path: None,
            save_auto: true,
        })?;
    }
    Ok(())
}
