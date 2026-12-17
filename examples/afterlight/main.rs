//! Afterlight — slow-motion magnetic bubble chamber (illustrative, not a detector simulation).
//! cargo run --release --example afterlight
//! cargo run --release --example afterlight -- --look bath --split --output /tmp/bath.ppm
//! 0 raw, 1 spectral, 2 cold glass, 3 immersion, 4 photographic negative.
//! Films cycle at each collision. 0-4 lock a film, A resumes the tour.
//! Drag to turn, right-drag to roll, scroll to zoom, R to resume the camera.
//! Tab compare | Space hold | Enter fire | arrows field/orbit | +/- tracks | B bloom | M shutter | T TAA | H HUD.
//! --view <yaw> <pitch> <roll> (degrees) fixes the camera for headless captures.

mod orbit;
#[path = "../atom_sim/readback.rs"]
pub mod readback;
mod renderer;
mod window;

use anyhow::{Context, Result, bail, ensure};
use renderer::Renderer;
use std::{
    fmt::Write,
    time::{Duration, Instant},
};
use vela::{
    devtools::{Action, Command, Inspector, edit, json, web},
    diagnostics::FrameTimes,
    gpu::{self, wgpu as w},
    post::PostSettings,
    prelude::*,
    winit::keyboard::KeyCode,
};

const SIZE: [u32; 2] = [1600, 900];
#[path = "../shared/frame_size.rs"]
mod frame_size;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Look {
    Raw,
    Spectral,
    Glass,
    Bath,
    Negative,
}

impl Look {
    // A silver-halide style negative. Replace the filmic display curve, not
    // the scene shader: this hook receives linear radiance before the graph.
    const NEGATIVE: &str = "float density = dot(radiance,vec3(0.21,0.72,0.07)); return vec3(0.94,0.86,0.7)/(1.0+vec3(5.0,6.5,8.0)*density);";
    fn at(time: f32) -> Self {
        let sequence = [Self::Spectral, Self::Glass, Self::Bath, Self::Negative];
        sequence[(time / 8.) as usize % sequence.len()]
    }

    fn label(self) -> &'static str {
        match self {
            Self::Raw => "LINEAR",
            Self::Spectral => "SPECTRAL",
            Self::Glass => "COLD GLASS",
            Self::Bath => "IMMERSION",
            Self::Negative => "NEGATIVE",
        }
    }
    fn settings(self) -> PostSettings {
        let mut s = match self {
            Self::Raw => return PostSettings::linear(),
            Self::Negative => {
                let mut film = PostSettings::linear();
                film.temporal.feedback = 0.77;
                film.lens.grain = 0.075;
                film.lens.vignette = 0.28;
                film.color.gamma = 0.91;
                return film;
            }
            Self::Glass => PostSettings::rain(),
            Self::Bath => PostSettings::underwater(),
            Self::Spectral => PostSettings::bodycam(),
        };
        s.temporal.feedback = 0.78;
        s.temporal.shutter_degrees = 220.;
        s.exposure.middle_grey = 0.038;
        s.exposure.min_gain = 0.48;
        s.exposure.max_gain = 3.3;
        s.exposure.percentiles = [0.08, 0.99];
        s.bloom.strength = 0.52;
        s.bloom.threshold = 0.46;
        s.bloom.knee = 0.35;
        s.bloom.levels = 7;
        s.bloom.scatter = 0.91;
        s.bloom.anamorphic = 0.87;
        s.color = s.color.with_daylight(6900., 0.002);
        s.color.highlight_chroma = 0.57;
        s.color.lift = Vec3::ZERO;
        s.color.contrast = 1.005;
        s.color.saturation = 1.04;
        s.color.gamma = 1.035;
        s.lens.distortion = 0.087;
        s.lens.aberration_px = 1.65;
        s.lens.grain = 0.024;
        s.lens.vignette = 0.57;
        s.lens.sun_flare = 1.4;
        s.lens.ghosts = 0.83;
        if self == Self::Glass {
            s.glass.refraction_px = 15.;
            s.glass.condensation = 0.58;
        } else if self == Self::Bath {
            s.underwater.tint = Vec3::new(0.003, 0.06, 0.105);
            s.underwater.refraction_px = 4.8;
            s.underwater.caustics = 0.96;
        }
        s
    }
}

struct Options {
    look: Look,
    field: f32,
    tracks: u32,
    angles: Option<Vec3>,
    tour: bool,
    start: f32,
    split: bool,
    hud: bool,
    headless: bool,
    frames: Option<u32>,
    output: Option<String>,
}

impl Options {
    fn parse() -> Result<Self> {
        let mut opts = Self {
            look: Look::Spectral,
            field: 2.,
            tracks: 640,
            angles: None,
            tour: true,
            start: 2.35,
            split: false,
            hud: true,
            headless: false,
            frames: None,
            output: None,
        };
        let mut hud = None;
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            let mut value = || {
                args.next()
                    .with_context(|| format!("{arg} requires a value"))
            };
            match arg.as_str() {
                "--look" => {
                    opts.tour = false;
                    opts.look = match value()?.as_str() {
                        "raw" => Look::Raw,
                        "spectral" => Look::Spectral,
                        "glass" => Look::Glass,
                        "bath" => Look::Bath,
                        "negative" => Look::Negative,
                        _ => bail!("--look raw|spectral|glass|bath|negative"),
                    }
                }
                "--field" => opts.field = value()?.parse()?,
                "--tracks" => opts.tracks = value()?.parse()?,
                "--view" => {
                    let mut degrees = || -> Result<f32> { Ok(value()?.parse()?) };
                    let angles = Vec3::new(degrees()?, degrees()?, degrees()?);
                    ensure!(angles.is_finite(), "--view requires three finite angles");
                    opts.angles = Some(angles);
                }
                "--time" => opts.start = value()?.parse()?,
                "--split" => opts.split = true,
                "--no-hud" => hud = Some(false),
                "--hud" => hud = Some(true),
                "--headless" => opts.headless = true,
                "--frames" => opts.frames = Some(value()?.parse()?),
                "--output" => {
                    opts.output = Some(value()?);
                    opts.headless = true;
                }
                _ => bail!("unknown option {arg}"),
            }
        }
        ensure!(
            (0.5..=5.).contains(&opts.field),
            "--field must be 0.5..5 tesla"
        );
        ensure!((0.0..86400.).contains(&opts.start), "invalid --time");
        ensure!(opts.frames != Some(0), "--frames must be positive");
        ensure!(
            (1..=4096).contains(&opts.tracks),
            "--tracks must be 1..4096"
        );
        opts.hud = hud.unwrap_or(!opts.headless);
        if opts.tour {
            opts.look = Look::at(opts.start);
        }
        Ok(opts)
    }
}

struct Chamber {
    renderer: Renderer,
    opts: Options,
    scene: Scene,
    camera: Object,
    collision: Object,
    view: RenderList,
    clock: Time,
    guided: bool,
    timing: FrameTimes<90>,
    caption: String,
    inspector: Inspector,
    server: Option<web::Server>,
    published: Instant,
}

impl Chamber {
    fn new(
        adapter: &w::Adapter,
        format: w::TextureFormat,
        size: [u32; 2],
        opts: Options,
    ) -> Result<Self> {
        let mut scene = Scene::new();
        let camera = scene
            .add("Observation port")
            .with(Camera::perspective(49., 0.08, 100.))
            .id();
        let collision = scene.add("Interaction vertex").at(-0.32, 0.13, 0.).id();
        let guided = opts.angles.is_none();
        let vertex = scene.transform(collision)?.position;
        let pose = scene.transform_mut(camera)?;
        if let Some(angles) = opts.angles {
            pose.position = vertex + Vec3::Z * 7.7;
            for (axis, angle) in [Vec3::Y, Vec3::X, Vec3::Z]
                .into_iter()
                .zip(angles.to_array())
            {
                orbit::apply(pose, vertex, axis * (angle % 360.).to_radians(), 0.);
            }
        } else {
            Self::flyby(pose, opts.start);
        }
        let inspector = Inspector::new(90);
        let server = if opts.headless {
            None
        } else {
            match web::listen_with_fallback(inspector.hub(), None) {
                Ok(server) => {
                    eprintln!("DevTools: http://{}/", server.addr);
                    Some(server)
                }
                Err(e) => {
                    eprintln!("DevTools listener unavailable: {e}");
                    None
                }
            }
        };
        Ok(Self {
            renderer: Renderer::new(adapter, format, size, &opts)?,
            opts,
            scene,
            camera,
            collision,
            view: RenderList::new(),
            clock: Time::default(),
            guided,
            timing: FrameTimes::default(),
            caption: String::with_capacity(128),
            inspector,
            server,
            published: Instant::now(),
        })
    }

    fn flyby(camera: &mut Transform, time: f32) {
        // A short recoil as the pulse fires, then a slow tracking shot.
        let age = time % 8.;
        let kick = age * 4. * (-4. * age).exp();
        let yaw = 0.39 * (time * 0.37).sin() + 0.24 * kick;
        let distance = 7.7 + 0.85 * (time * 0.62).cos() + 1.4 * kick;
        camera.position = Vec3::new(
            distance * yaw.sin(),
            1.45 * (time * 0.31).cos(),
            distance * yaw.cos(),
        );
        camera.look_at(Vec3::new(0.38 * (time * 0.52).sin(), -0.13, 0.), Vec3::Y);
    }

    fn orbit(&mut self, angles: Vec3, zoom: f32) -> Result<()> {
        let pivot = self.scene.transform(self.collision)?.position;
        orbit::apply(self.scene.transform_mut(self.camera)?, pivot, angles, zoom);
        self.guided = false;
        Ok(())
    }

    fn key(&mut self, key: KeyCode) -> Result<()> {
        let s = &mut self.renderer.post.settings;
        match key {
            KeyCode::Digit0
            | KeyCode::Digit1
            | KeyCode::Digit2
            | KeyCode::Digit3
            | KeyCode::Digit4 => {
                self.opts.tour = false;
                self.opts.look = match key {
                    KeyCode::Digit0 => Look::Raw,
                    KeyCode::Digit1 => Look::Spectral,
                    KeyCode::Digit2 => Look::Glass,
                    KeyCode::Digit3 => Look::Bath,
                    _ => Look::Negative,
                };
                self.renderer.select(self.opts.look);
            }
            KeyCode::KeyA => self.opts.tour = !self.opts.tour,
            KeyCode::KeyH => self.opts.hud = !self.opts.hud,
            KeyCode::Tab => self.opts.split = !self.opts.split,
            KeyCode::Space => self.inspector.set_paused(!self.inspector.paused),
            KeyCode::Enter => {
                self.opts.start =
                    ((self.opts.start + self.clock.elapsed.as_secs_f32()) / 8.).floor() * 8. + 8.;
                self.clock.elapsed = Duration::ZERO;
                self.inspector.set_paused(false);
                self.renderer.post.reset_history();
            }
            KeyCode::KeyR => {
                self.guided = true;
                Self::flyby(
                    self.scene.transform_mut(self.camera)?,
                    self.opts.start + self.clock.elapsed.as_secs_f32(),
                );
                self.renderer.post.reset_history();
            }
            KeyCode::ArrowUp => self.opts.field = (self.opts.field + 0.25).min(5.),
            KeyCode::ArrowDown => self.opts.field = (self.opts.field - 0.25).max(0.5),
            KeyCode::ArrowLeft => self.orbit(-0.08 * Vec3::Y, 0.)?,
            KeyCode::ArrowRight => self.orbit(0.08 * Vec3::Y, 0.)?,
            KeyCode::Equal | KeyCode::NumpadAdd => {
                self.opts.tracks = (self.opts.tracks + 128).min(4096)
            }
            KeyCode::Minus | KeyCode::NumpadSubtract => {
                self.opts.tracks = self.opts.tracks.saturating_sub(128).max(1)
            }
            KeyCode::KeyB => s.bloom.strength = if s.bloom.strength > 0. { 0. } else { 0.52 },
            KeyCode::KeyM => {
                s.temporal.shutter_degrees = if s.temporal.shutter_degrees > 0. {
                    0.
                } else {
                    220.
                }
            }
            KeyCode::KeyT => s.temporal.feedback = if s.temporal.feedback > 0. { 0. } else { 0.78 },
            _ => {}
        }
        Ok(())
    }

    fn overlay(&mut self, [width, height]: [u32; 2], fps: f64, time: f32) {
        let hud = &mut self.renderer.hud;
        hud.begin(width, height);
        let s = (height as f32 / 720.).clamp(1., 3.).floor();
        let pad = 24. * s;
        let cyan = [38, 205, 247, 255];
        let pale = [210, 235, 255, 255];
        let shade = [3, 12, 24, 197];
        hud.rect([pad, pad - 8. * s, 316. * s, 63. * s], shade);
        hud.rect([pad, pad - 8. * s, 3. * s, 63. * s], cyan);
        hud.text([pad + 12. * s, pad], 2. * s, pale, "AFTERLIGHT");
        self.caption.clear();
        let _ = write!(
            self.caption,
            "BUBBLE CHAMBER / {:.2} T / T+{:05.2} s",
            self.opts.field,
            time % 8.
        );
        hud.text([pad + 12. * s, pad + 24. * s], s, cyan, &self.caption);
        self.caption.clear();
        let _ = write!(self.caption, "{} TRACKS", self.opts.tracks);
        hud.text([pad + 12. * s, pad + 40. * s], s, pale, &self.caption);
        hud.text(
            [pad + 136. * s, pad + 40. * s],
            s,
            [255, 171, 72, 255],
            "+ CHARGE",
        );
        hud.text([pad + 222. * s, pad + 40. * s], s, cyan, "- CHARGE");
        if width as f32 > 720. * s {
            let x = width as f32 - pad - 248. * s;
            hud.rect([x, pad - 8. * s, 248. * s, 45. * s], shade);
            self.caption.clear();
            let status = if self.inspector.paused {
                "HOLD"
            } else if self.opts.tour {
                "TOUR"
            } else {
                "LIVE"
            };
            let _ = write!(
                self.caption,
                "{status}  /  {}  /  {:.0} FPS",
                self.opts.look.label(),
                fps
            );
            hud.text([x + 10. * s, pad], s, pale, &self.caption);
            let settings = &self.renderer.post.settings;
            for (i, (label, on)) in [
                ("B BLOOM", settings.bloom.strength > 0.),
                ("M SHUTTER", settings.temporal.shutter_degrees > 0.),
                ("T TAA", settings.temporal.feedback > 0.),
            ]
            .into_iter()
            .enumerate()
            {
                hud.text(
                    [x + (10. + 84. * i as f32) * s, pad + 19. * s],
                    s,
                    if on { cyan } else { [122, 142, 160, 255] },
                    label,
                );
            }
        }
        let y = height as f32 - pad - 8. * s;
        if width as f32 > 740. * s {
            hud.rect([pad - 8. * s, y - 27. * s, 676. * s, 44. * s], shade);
            hud.text(
                [pad, y - 18. * s],
                s,
                cyan,
                "DRAG ROTATE   RIGHT DRAG ROLL   WHEEL ZOOM   R FLYBY   UP/DOWN FIELD   +/- TRACKS",
            );
            hud.text(
                [pad, y],
                s,
                pale,
                "0-4 FILM   A TOUR   TAB COMPARE   ENTER FIRE   SPACE HOLD   H HUD",
            );
        }
        if self.opts.split {
            let x = width as f32 * 0.5;
            hud.rect([x, 0., s, height as f32], cyan);
            hud.text([x - 64. * s, pad], s, pale, "LINEAR");
        }
    }

    fn draw(&mut self, target: &w::TextureView, delta: Duration) -> Result<()> {
        let request = self.inspector.recorder.pending();
        let mut step = false;
        if let Some(req) = &request {
            match &req.command {
                Command::Control(action) => {
                    self.inspector.set_paused(!matches!(action, Action::Resume));
                    step = matches!(action, Action::Step);
                }
                Command::Edit(patch) => {
                    if let Err(msg) = edit(&mut self.scene, patch) {
                        let _ = req.reply.send(Err(anyhow::Error::msg(msg)));
                        return Ok(());
                    }
                    self.inspector.set_paused(true);
                }
            }
        }
        self.timing.record(delta);
        let fps = self.timing.summary().fps;
        let dt = if step {
            Duration::from_secs_f64(1. / 60.)
        } else if self.inspector.paused {
            Duration::ZERO
        } else {
            delta.min(Duration::from_millis(100))
        };
        self.clock.delta = dt;
        self.clock.elapsed += dt;
        self.clock.frame += 1;
        let time = self.opts.start + self.clock.elapsed.as_secs_f32();
        let vertex = self.scene.transform(self.collision)?.position;
        let size = target.texture().size();
        if self.guided && (!self.inspector.paused || step) {
            Self::flyby(self.scene.transform_mut(self.camera)?, time);
        }
        if self.opts.tour && self.opts.look != Look::at(time) {
            self.opts.look = Look::at(time);
            self.renderer.select(self.opts.look);
        }
        self.view
            .capture(&mut self.scene, self.camera, size.width, size.height)?;
        if self.opts.hud {
            self.overlay([size.width, size.height], fps, time);
        }
        self.renderer.draw(
            target,
            &self.view,
            vertex,
            time,
            dt.as_secs_f32(),
            &self.opts,
        );
        if request.is_some()
            || (self.server.is_some()
                && (self.inspector.recorder.sequence == 0
                    || (self.inspector.recorder.hub.watch.watched()
                        && self.published.elapsed() >= Duration::from_millis(100))))
        {
            let mut frame = self.inspector.probe.capture_scene(
                &self.scene,
                self.clock,
                self.camera,
                &self.view,
            )?;
            frame.sample.wall_ms = delta.as_secs_f64() * 1000.;
            frame
                .metric("Application", "Afterlight")
                .metric("Film", self.opts.look.label())
                .metric("Field (T)", self.opts.field)
                .metric("Tracks", self.opts.tracks)
                .metric("FPS", fps);
            let seq = self
                .inspector
                .recorder
                .publish(frame, self.inspector.paused);
            self.published = Instant::now();
            if let Some(req) = request {
                let _ = req.reply.send(Ok(
                    json!({"capture":seq,"paused":self.inspector.paused,"frame":self.clock.frame}),
                ));
            }
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    vela::audit::mark("start:main");
    let options = Options::parse()?;
    if !options.headless {
        return window::run(options);
    }
    let instance = w::Instance::new(gpu::instance_descriptor());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    vela::audit::mark("start:adapter");
    let mut demo = Chamber::new(&adapter, format, frame_size::size(SIZE), options)?;
    vela::audit::mark("start:chamber");
    let target = demo.renderer.device.create_texture(&w::TextureDescriptor {
        label: Some("afterlight print"),
        size: w::Extent3d {
            width: frame_size::size(SIZE)[0],
            height: frame_size::size(SIZE)[1],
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
    let frames = demo.opts.frames.unwrap_or(16);
    for _ in 0..frames {
        demo.draw(&view, Duration::from_secs_f64(1. / 60.))?;
        vela::audit::mark("cpu:after");
        vela::audit::pace(&demo.renderer.device, &demo.renderer.queue)?;
        vela::audit::mark("wait");
    }
    vela::audit::report(60);
    let r = &demo.renderer;
    r.device.poll(w::PollType::wait_indefinitely())?;
    println!(
        "Afterlight | {} | {} | {} T | {frames} frames",
        adapter.get_info().name,
        demo.opts.look.label(),
        demo.opts.field
    );
    if let Some(path) = &demo.opts.output {
        readback::save(&r.device, &r.queue, &target, path)?;
    }
    Ok(())
}
