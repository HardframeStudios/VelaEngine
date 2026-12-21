//! Native live preview of a deformable swarm. The simulation and renderer can
//! also be used independently of the preview, or in another `App`.
pub mod render;
use crate::{
    devtools::{Inspector, Value, json, web},
    diagnostics::FrameTimes,
    glam::{Vec3A, Vec3Swizzles},
    gpu::wgpu as w,
    hud::Hud,
    physics::crawlers::{Block, Colony, HZ, Settings},
    prelude::*,
    preview::{self, Options, Preview, Report},
    winit::{
        event::{MouseButton, MouseScrollDelta, WindowEvent},
        event_loop::ActiveEventLoop,
        keyboard::{KeyCode, PhysicalKey},
    },
};
use anyhow::{Context, Result, bail, ensure};
pub use render::Renderer;
use std::{
    fmt::Write,
    time::{Duration, Instant},
};

#[derive(Clone, Debug)]
pub struct Habitat {
    pub settings: Settings,
    pub blocks: Vec<Block>,
    pub route: Vec<Vec3A>,
    pub seconds_per_stop: f32,
    pub burst: Option<u32>,
}
impl Default for Habitat {
    fn default() -> Self {
        Self {
            settings: Settings::default(),
            blocks: Vec::default(),
            route: Vec::default(),
            seconds_per_stop: 3.2,
            burst: None,
        }
    }
}
impl Habitat {
    /// Start a native preview with optional count and scatter-frame overrides.
    /// Pass arguments without the executable name, as in `std::env::args().skip(1)`.
    pub fn run(
        mut self,
        title: &str,
        size: [u32; 2],
        args: impl Iterator<Item = String>,
    ) -> Result<Option<Report>> {
        let opts = Options::parse(args, |flag, args| {
            match flag {
                "--worms" => self.settings.count = preview::value(args, flag)?.parse()?,
                "--burst" => self.burst = Some(preview::value(args, flag)?.parse()?),
                _ => bail!("unknown option {flag}"),
            }
            Ok(())
        })?;
        ensure!(
            (1..=Colony::MAX_COUNT).contains(&self.settings.count),
            "--worms must be 1..={}",
            Colony::MAX_COUNT
        );
        preview::run::<CrawlerView>(title, size, self, opts)
    }
    pub fn simulation(self) -> Result<Simulation> {
        ensure!(
            self.seconds_per_stop.is_finite()
                && self.seconds_per_stop > 0.
                && self.route.iter().all(|p| p.is_finite()),
            "invalid lure path"
        );
        Ok(Simulation {
            colony: Colony::new(self.settings, &self.blocks)
                .context("invalid colony or terrain")?,
            route: self.route,
            seconds_per_stop: self.seconds_per_stop,
            elapsed: Duration::ZERO,
        })
    }
}

pub struct Simulation {
    pub colony: Colony,
    pub route: Vec<Vec3A>,
    pub seconds_per_stop: f32,
    pub elapsed: Duration,
}
impl Simulation {
    /// Only the lure follows the tour. An empty route holds the current target.
    pub fn goal(&self, seconds: f32) -> Vec3A {
        if self.route.is_empty() {
            return self.colony.target;
        }
        let u = seconds.max(0.) / self.seconds_per_stop;
        let i = u as usize % self.route.len();
        let k = ((u.fract() - 0.2) / 0.6).clamp(0., 1.);
        self.route[i].lerp(
            self.route[(i + 1) % self.route.len()],
            k * k * (3. - 2. * k),
        )
    }
    pub fn tick(world: &mut World) {
        if let Some(sim) = world.resources.get_mut::<Self>() {
            let start = Instant::now();
            sim.colony.step(sim.goal(sim.colony.time + 1. / HZ));
            sim.elapsed = start.elapsed();
        }
    }
}
impl Plugin for Simulation {
    fn build(self, app: &mut App) {
        app.schedule.fixed = Duration::from_secs_f64(1. / f64::from(HZ));
        app.world.resources.insert(self);
        app.add_system(Stage::FixedUpdate, Self::tick);
    }
}

pub struct View {
    pub focus: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub pullback: f32,
    pub size: Vec2,
}
impl View {
    pub const DISTANCE: f32 = 7.25;
    pub const CAMERA: Camera = Camera {
        projection: crate::view::Projection::Perspective { fov: 40. },
        near: 0.045,
        far: 60.,
        layers: u32::MAX,
        lod_pixels: 1.,
    };
    pub fn new([w, h]: [u32; 2]) -> Self {
        Self {
            focus: Vec3::Y * 0.55,
            yaw: 0.29,
            pitch: 0.52,
            distance: Self::DISTANCE,
            pullback: 1.,
            size: Vec2::new(w as f32, h as f32),
        }
    }
    pub fn pose(&self) -> Transform {
        let rotation = Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(-self.pitch);
        Transform {
            position: self.focus + rotation * Vec3::Z * (self.distance * self.pullback),
            rotation,
            scale: Vec3::ONE,
        }
    }
    pub fn clip(&self) -> Result<Mat4> {
        let camera = self.pose();
        Ok(Self::CAMERA.projection_matrix(self.size.x / self.size.y)?
            * Mat4::from(camera.affine()).inverse())
    }
    /// Intersect the screen ray with the floor and each raised landing surface.
    pub fn aim(&self, cursor: Vec2, blocks: &[Block], limit: f32) -> Result<Option<Vec3A>> {
        let eye = self.pose().position;
        let ndc = (cursor / self.size * 2. - 1.) * Vec2::new(1., -1.);
        let dir = self.clip()?.inverse().project_point3(ndc.extend(0.)) - eye;
        if dir.y >= 0. {
            return Ok(None);
        }
        let mut hit = eye - dir * (eye.y / dir.y);
        for b in blocks {
            if b.height >= eye.y || b.height <= hit.y {
                continue;
            }
            let top = eye + dir * ((b.height - eye.y) / dir.y);
            if (top.xz() - b.center).abs().cmple(b.half).all() {
                hit = top;
            }
        }
        let margin = (limit - 0.5).max(0.);
        let bound = Vec3::new(margin, limit.max(0.), margin);
        Ok(Some(hit.clamp(-bound, bound).into()))
    }
}

#[derive(Default)]
pub struct Input {
    pub cursor: Option<Vec2>,
    pub orbit: bool,
}
pub struct CrawlerView {
    pub opts: Options,
    pub renderer: Renderer,
    pub view: View,
    pub app: App,
    pub inspector: Inspector,
    pub server: Option<web::Server>,
    pub camera: Object,
    pub list: RenderList,
    pub frame: u64,
    pub burst: Option<u32>,
    pub input: Input,
    pub hud: Hud,
    pub times: FrameTimes,
    pub stats: String,
}
impl Preview for CrawlerView {
    type Setup = Habitat;
    fn new(
        adapter: &w::Adapter,
        format: w::TextureFormat,
        size: [u32; 2],
        setup: Habitat,
        opts: Options,
    ) -> Result<Self> {
        let burst = setup.burst;
        let sim = setup.simulation()?;
        let renderer = Renderer::new(adapter, format, size, sim.colony.worms.len())?;
        let mut hud = Hud::with_depth_format(&renderer.device, format, None);
        hud.glyphs.reserve(512);
        let mut app = App::new();
        app.schedule.max_steps = 3;
        let view = View::new(size);
        let camera = app.world.scene.add("Observer").with(View::CAMERA).id();
        for (i, block) in sim.colony.blocks.iter().enumerate() {
            app.world.scene.add(format!("Obstacle {i}")).at(
                block.center.x,
                block.height,
                block.center.y,
            );
        }
        app.add_plugin(sim);
        let inspector = Inspector::new(32);
        let server = if opts.headless {
            None
        } else {
            let s = web::listen_with_fallback(inspector.hub(), None)?;
            eprintln!("DevTools http://{}/", s.addr);
            Some(s)
        };
        Ok(Self {
            opts,
            renderer,
            view,
            app,
            inspector,
            server,
            camera,
            list: RenderList::new(),
            frame: 0,
            burst,
            input: Input::default(),
            hud,
            times: FrameTimes::default(),
            stats: String::with_capacity(128),
        })
    }
    fn draw(&mut self, target: &w::TextureView, dt: Duration) -> Result<()> {
        let size = target.texture().size();
        self.view.size = Vec2::new(size.width as f32, size.height as f32);
        let sim = &mut self
            .app
            .world
            .resources
            .get_mut::<Simulation>()
            .context("missing colony")?
            .colony;
        if self.burst.map(u64::from) == Some(self.frame) {
            sim.pending_blast = Some(sim.center);
        }
        // Freeze the camera pivot under mouse control so chasing the cursor can't
        // move the floor out from under it. The tour tracks the actual swarm.
        if sim.manual.is_none() && !self.inspector.paused {
            // Widen the shot as the pile erupts, then ease back into pursuit.
            let spread = sim.blast.map_or(0., |(_, t)| {
                let age = sim.time - t;
                (age * 3.).min(1.) * ((2.6 - age) * 0.65).clamp(0., 1.)
            });
            let wide = 1. + 0.78 * spread + 0.09 * sim.target.y;
            self.view.pullback +=
                (wide - self.view.pullback) * (1. - (-dt.as_secs_f32() * 7.).exp());
            let center =
                Vec3::from(sim.center) * 0.84 + Vec3::from(sim.target) * 0.16 + Vec3::Y * 0.18;
            self.view.focus = self
                .view
                .focus
                .lerp(center, 1. - (-dt.as_secs_f32() * 4.5).exp());
        }
        *self.app.world.scene.transform_mut(self.camera)? = self.view.pose();
        self.inspector.update(&mut self.app, dt, |app, probe| {
            self.list
                .extract(&app.world.scene, self.camera, size.width, size.height)?;
            let mut frame = probe.capture(&app.world, self.camera, &self.list)?;
            frame.size = Some([size.width, size.height]);
            if let Some(s) = app.world.resources.get::<Simulation>() {
                frame
                    .metric("Worms", s.colony.worms.len())
                    .metric("Candidate pairs", s.colony.pairs)
                    .metric("Physics (ms)", s.elapsed.as_secs_f64() * 1000.);
            }
            Ok::<_, crate::view::ViewError>(frame)
        })?;
        self.frame += 1;
        let sim = self
            .app
            .world
            .resources
            .get::<Simulation>()
            .context("missing colony")?;
        let elapsed = sim.elapsed;
        let sim = &sim.colony;
        self.renderer
            .prepare(&self.view, sim, self.app.world.time.alpha())?;
        self.hud.begin(size.width, size.height);
        if !self.opts.hide {
            self.times.record(dt);
            self.stats.clear();
            let mode = if self.inspector.paused {
                "PAUSED"
            } else if sim.manual.is_some() {
                "LURE"
            } else {
                "AUTO"
            };
            write!(
                self.stats,
                "{} WORMS  /  {} BEADS  /  {} PAIRS\n{:.2} MS PHYSICS  /  ",
                sim.worms.len(),
                sim.points.len(),
                sim.pairs,
                elapsed.as_secs_f64() * 1000.
            )?;
            if self.opts.headless {
                write!(self.stats, "FRAME {}", self.frame)?;
            } else {
                write!(self.stats, "{:.0} FPS", self.times.summary().fps)?;
            }
            let s = (self.view.size.y / 900.).round().max(1.);
            let ink = [175, 209, 221, 255];
            let panel = [1, 3, 5, 210];
            self.hud.rect([24. * s, 24. * s, 358. * s, 69. * s], panel);
            self.hud
                .rect([24. * s, 24. * s, 3. * s, 69. * s], [255, 46, 45, 255]);
            self.hud
                .text([40. * s, 36. * s], 2. * s, [240, 224, 213, 255], "WORMS");
            self.hud
                .text([133. * s, 41. * s], s, [53, 215, 199, 255], mode);
            self.hud.text([40. * s, 62. * s], s, ink, &self.stats);
            let help = "MOVE lure   CLICK scatter   RMB orbit   WHEEL zoom   A auto   SPACE pause   R reset   H hide";
            let w = help.len() as f32 * 8. * s;
            if self.view.size.x > w + 48. * s {
                let x = ((self.view.size.x - w) * 0.5).round();
                let y = self.view.size.y - 44. * s;
                self.hud
                    .rect([x - 12. * s, y - 10. * s, w + 24. * s, 28. * s], panel);
                self.hud.text([x, y], s, ink, help);
            }
        }
        self.renderer.draw(target, &mut self.hud);
        Ok(())
    }

    fn device(&self) -> &w::Device {
        &self.renderer.device
    }
    fn queue(&self) -> &w::Queue {
        &self.renderer.queue
    }
    fn inspector(&mut self) -> &mut Inspector {
        &mut self.inspector
    }
    fn fixed(&self) -> Duration {
        self.app.schedule.fixed
    }
    fn sample(&self) -> Result<(f64, usize)> {
        let sim = self
            .app
            .world
            .resources
            .get::<Simulation>()
            .context("missing colony")?;
        ensure!(sim.colony.center.is_finite(), "invalid swarm position");
        ensure!(
            self.app.world.time.tick() == self.frame,
            "expected one tick per frame"
        );
        Ok((sim.elapsed.as_secs_f64() * 1000., sim.colony.pairs))
    }
    fn metrics(&self) -> Result<Value> {
        let sim = &self
            .app
            .world
            .resources
            .get::<Simulation>()
            .context("missing colony")?
            .colony;
        Ok(
            json!({"worms": sim.worms.len(), "beads": sim.points.len(), "center": sim.center.to_array(), "target": sim.target.to_array(), "hud": !self.opts.hide}),
        )
    }
    fn input(&mut self, events: &ActiveEventLoop, event: WindowEvent, height: u32) -> Result<()> {
        let sim = &mut self
            .app
            .world
            .resources
            .get_mut::<Simulation>()
            .context("missing colony")?
            .colony;
        match event {
            WindowEvent::Focused(false) | WindowEvent::CursorLeft { .. } => {
                self.input = Input::default()
            }
            WindowEvent::CursorMoved { position, .. } => {
                let p = Vec2::new(position.x as f32, position.y as f32);
                if self.input.orbit {
                    if let Some(prev) = self.input.cursor {
                        let d = (p - prev) * (3.5 / height as f32);
                        self.view.yaw -= d.x;
                        self.view.pitch = (self.view.pitch + d.y).clamp(0.13, 1.52);
                    }
                } else if self.input.cursor.is_some_and(|prev| prev != p)
                    && let Some(aim) = self.view.aim(p, &sim.blocks, sim.settings.limit)?
                {
                    sim.manual = Some(aim);
                }
                self.input.cursor = Some(p);
            }
            WindowEvent::MouseInput {
                button: MouseButton::Right,
                state,
                ..
            } => self.input.orbit = state.is_pressed(),
            WindowEvent::MouseInput {
                button: MouseButton::Left,
                state,
                ..
            } if state.is_pressed() => {
                let hit = self
                    .input
                    .cursor
                    .map(|p| self.view.aim(p, &sim.blocks, sim.settings.limit))
                    .transpose()?
                    .flatten();
                sim.pending_blast = Some(hit.unwrap_or(sim.center));
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 60.,
                };
                self.view.distance = (self.view.distance * (-0.13 * lines).exp()).clamp(1.6, 17.);
            }
            WindowEvent::KeyboardInput { event, .. }
                if event.state.is_pressed() && !event.repeat =>
            {
                if let PhysicalKey::Code(key) = event.physical_key {
                    match key {
                        KeyCode::Escape => events.exit(),
                        KeyCode::KeyH => self.opts.hide = !self.opts.hide,
                        KeyCode::KeyA => sim.manual = None,
                        KeyCode::Space => self.inspector.set_paused(!self.inspector.paused),
                        KeyCode::KeyR => {
                            *sim =
                                Colony::new(sim.settings, &sim.blocks).context("invalid colony")?;
                            self.view = View::new(self.view.size.to_array().map(|v| v as u32));
                            self.renderer.frames.fill(None);
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
}
