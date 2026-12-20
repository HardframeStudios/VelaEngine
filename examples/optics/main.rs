//! cargo run --release --example optics
//! B hides the optical bench (`--sky-only`), R switches the exaggerated
//! Hawking detector (`--no-hawking`), `--time 6` starts six seconds in.
//! Drag to orbit, scroll to zoom. Tab toggles the dielectric pass; P toggles
//! focused photons. Space freezes the orbits and sun. H toggles telemetry;
//! the bottom dock tabs click through the same key handlers.
//! Headless: `--output /tmp/orrery.ppm` or `--benchmark --save`.
//! `--raw` selects the lighting resolve without the bloom/film post stack.
mod cosmos;
#[path = "../shared/feedback.rs"]
pub mod feedback;
mod horizon;
mod hud;
#[path = "../afterlight/orbit.rs"]
mod orbit;
#[path = "../afterlight/orbit_input.rs"]
mod orbit_input;
use hud::Input;
#[path = "../atom_sim/readback.rs"]
pub mod readback;
#[path = "../garden_sim/report.rs"]
pub mod report;
mod sky_shader;
#[path = "../afterlight/window.rs"]
mod window;
use anyhow::{Context, Result, bail, ensure};
use std::time::{Duration, Instant};
use vela::{
    devtools::{Action, Command, Inspector, edit, json, web},
    diagnostics::FrameTimes,
    gpu::{self, wgpu as w},
    hud::Hud,
    lighting::{LightingPipeline, STAGE_HDR},
    optics::photons::Receiver,
    post::PostSettings,
    prelude::*,
    winit::keyboard::KeyCode,
};
const TITLE: &str = "Vela / Spectral Orrery   ·   Binary horizon";
const SIZE: [u32; 2] = [1600, 900];
const PLATE: Receiver = Receiver {
    y: 0.,
    resolution: 96,
    albedo: 0.24,
};
#[derive(Default)]
struct Options {
    headless: bool,
    benchmark: bool,
    save: bool,
    frames: Option<u32>,
    output: Option<String>,
    hud: bool,
    raw: bool,
    no_hawking: bool,
    sky_only: bool,
    time: Duration,
    vsync: bool,
}
impl Options {
    fn parse() -> Result<Self> {
        let mut opt = Self::default();
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--frames" => opt.frames = Some(args.next().context("frame count")?.parse()?),
                "--headless" => opt.headless = true,
                "--benchmark" => opt.benchmark = true,
                "--save" => opt.save = true,
                "--output" => opt.output = Some(args.next().context("path.ppm")?),
                "--hud" => opt.hud = true,
                "--raw" => opt.raw = true,
                "--no-hawking" => opt.no_hawking = true,
                "--sky-only" => opt.sky_only = true,
                "--vsync" => opt.vsync = true,
                "--time" => {
                    opt.time = Duration::try_from_secs_f64(
                        args.next().context("simulation seconds")?.parse()?,
                    )?
                }
                _ => bail!("unknown option {arg}"),
            }
        }
        opt.headless |= opt.output.is_some() || opt.benchmark;
        opt.hud |= !opt.headless && !opt.sky_only;
        ensure!(
            !opt.benchmark || !opt.sky_only,
            "benchmark requires the optical bench"
        );
        ensure!(opt.frames != Some(0), "positive frame count required");
        ensure!(!opt.save || opt.benchmark, "--save requires --benchmark");
        Ok(opt)
    }
}
struct Renderer {
    device: w::Device,
    queue: w::Queue,
    pipe: LightingPipeline,
    horizon: horizon::Horizon,
    hud: Hud,
}
struct Chamber {
    opts: Options,
    renderer: Renderer,
    scene: Scene,
    camera: Object,
    sun: Object,
    bench: Object,
    clock: Time,
    inspector: Inspector,
    server: Option<web::Server>,
    published: Instant,
    timing: FrameTimes<90>,
    overlay: hud::Overlay,
}
impl Chamber {
    fn new(
        adapter: &w::Adapter,
        format: w::TextureFormat,
        size: [u32; 2],
        opts: Options,
    ) -> Result<Self> {
        let (device, queue) = pollster::block_on(gpu::request_device(adapter))?;
        let mut pipe = LightingPipeline::new(&device, &queue, format, size[0], size[1], 256);
        pipe.settings.stages = STAGE_HDR;
        pipe.settings.hdr.enabled = true;
        let panorama = cosmos::universe(&device, &queue);
        let (mut horizon, sky) = horizon::Horizon::new(&device, &queue, &panorama)?;
        horizon.hawking = !opts.no_hawking;
        pipe.optics.panorama = Some(panorama);
        pipe.optics.sky = Some(sky);
        pipe.optics.gain = 6.5;
        pipe.optics.receiver = Some(PLATE);
        pipe.optics.probe_distance = 5.6;
        if !opts.raw {
            let mut post = PostSettings::linear();
            post.bloom.strength = 0.19;
            post.bloom.threshold = 0.76;
            post.lens.vignette = 0.3;
            post.color.filmic = true;
            pipe.enable_post(post);
        }
        let mut scene = Scene::new();
        let (camera, sun, bench) = cosmos::build(&mut scene)?;
        scene.set_visible(bench, !opts.sky_only)?;
        let mut hud = Hud::with_depth_format(&device, format, None);
        hud.glyphs.reserve(1536);
        let inspector = Inspector::new(32);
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
        let clock = Time {
            elapsed: opts.time,
            ..Default::default()
        };
        Ok(Self {
            opts,
            renderer: Renderer {
                device,
                queue,
                pipe,
                horizon,
                hud,
            },
            scene,
            camera,
            sun,
            bench,
            clock,
            inspector,
            server,
            published: Instant::now(),
            timing: FrameTimes::default(),
            overlay: hud::Overlay::default(),
        })
    }
    fn orbit(&mut self, angles: Vec3, zoom: f32) -> Result<()> {
        orbit::apply(
            self.scene.transform_mut(self.camera)?,
            cosmos::PIVOT,
            angles,
            zoom,
        );
        Ok(())
    }
    fn key(&mut self, key: KeyCode) -> Result<()> {
        let optics = &mut self.renderer.pipe.optics;
        match key {
            KeyCode::Space => self.inspector.set_paused(!self.inspector.paused),
            KeyCode::KeyH => self.opts.hud = !self.opts.hud,
            KeyCode::KeyR => self.renderer.horizon.hawking = !self.renderer.horizon.hawking,
            KeyCode::KeyB => {
                self.opts.sky_only = !self.opts.sky_only;
                self.scene.set_visible(self.bench, !self.opts.sky_only)?;
            }
            KeyCode::Tab => optics.enabled = !optics.enabled,
            KeyCode::KeyP => optics.receiver = optics.receiver.is_none().then_some(PLATE),
            KeyCode::ArrowLeft => self.orbit(Vec3::Y * 0.055, 0.)?,
            KeyCode::ArrowRight => self.orbit(-Vec3::Y * 0.055, 0.)?,
            _ => return Ok(()),
        }
        self.overlay.feedback.click();
        Ok(())
    }
    fn draw(&mut self, target: &w::TextureView, delta: Duration) -> Result<()> {
        // Dock clicks replay the keyboard path before this frame advances.
        if let Some(code) = self.overlay.command.take() {
            self.key(code)?;
        }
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
                Command::Custom { name, .. } => {
                    let _ = req
                        .reply
                        .send(Err(anyhow::anyhow!("unknown custom command: {name}")));
                    return Ok(());
                }
            }
        }
        self.timing.record(delta);
        let summary = self.timing.summary();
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
        let time = self.clock.elapsed.as_secs_f32();
        if !self.inspector.paused || step {
            if !self.opts.sky_only {
                cosmos::advance(&mut self.scene, time);
            }
            self.scene.transform_mut(self.sun)?.position =
                Quat::from_rotation_y(time * 0.24) * Vec3::new(-3.8, 8., -3.4);
        }
        let size = target.texture().size();
        self.update_hud(size.width, size.height, summary)?;
        let Renderer {
            device,
            queue,
            pipe,
            horizon,
            hud,
        } = &mut self.renderer;
        horizon.update(
            queue,
            self.scene.transform(self.camera)?,
            size,
            time,
            self.opts.sky_only,
        );
        pipe.post_delta_seconds = dt.as_secs_f32();
        pipe.render_with(queue, &mut self.scene, self.camera, target, |encoder| {
            if self.opts.hud {
                let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                    label: Some("orrery telemetry"),
                    color_attachments: &[Some(w::RenderPassColorAttachment {
                        view: target,
                        depth_slice: None,
                        resolve_target: None,
                        ops: w::Operations {
                            load: w::LoadOp::Load,
                            store: w::StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                });
                hud.draw_without_depth(device, queue, &mut pass);
            }
        })?;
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
                &pipe.list,
            )?;
            frame.sample.wall_ms = delta.as_secs_f64() * 1000.;
            frame
                .metric("Application", "Spectral Orrery")
                .metric("Lenses", pipe.optics.visible.len())
                .metric("Photons", pipe.optics.photons.len())
                .metric("Plasma knots", horizon::DUST)
                .metric("Hawking temperature (K)", horizon::HAWKING_K)
                .metric("Hawking detector", horizon.hawking)
                .metric("FPS", summary.fps);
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
    let options = Options::parse()?;
    if !options.headless {
        return window::run(options);
    }
    let instance = w::Instance::new(gpu::instance_descriptor());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let mut demo = Chamber::new(&adapter, format, SIZE, options)?;
    let target = demo.renderer.device.create_texture(&w::TextureDescriptor {
        label: Some("spectral plate"),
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
    if demo.opts.benchmark {
        let frames = demo.opts.frames.unwrap_or(120);
        let mut run = |enabled| -> Result<f64> {
            demo.renderer.pipe.optics.enabled = enabled;
            demo.clock.elapsed = Duration::ZERO;
            for _ in 0..12 {
                demo.draw(&view, Duration::from_secs_f64(1. / 60.))?;
            }
            demo.renderer
                .device
                .poll(w::PollType::wait_indefinitely())?;
            let start = Instant::now();
            for _ in 0..frames {
                demo.draw(&view, Duration::from_secs_f64(1. / 60.))?;
            }
            demo.renderer
                .device
                .poll(w::PollType::wait_indefinitely())?;
            Ok(start.elapsed().as_secs_f64() * 1000. / frames as f64)
        };
        let baseline = run(false)?;
        let optics = run(true)?;
        let state = &demo.renderer.pipe.optics;
        let sun = demo.scene.transform(demo.sun)?.position.normalize();
        let scalar = measure(&state.lenses, |lens, out| {
            PLATE.trace::<f32>(lens, sun, out)
        });
        let simd = measure(&state.lenses, |lens, out| {
            PLATE.trace::<Vec4>(lens, sun, out)
        });
        // The lanes the frame uses: eight rays per step where the CPU has AVX2.
        let wide = measure(&state.lenses, |lens, out| PLATE.trace_wide(lens, sun, out));
        let payload = json!({"frames":frames,"lenses":state.lenses.len(),"photons":state.photons.len(),"particles":horizon::DUST,"baseline_ms":baseline,"optics_ms":optics,"scalar_us":scalar,"simd_us":simd,"wide_us":wide,"sky":"Schwarzschild binary"});
        println!("{payload}");
        if demo.opts.save {
            report::save_section(report::SaveRequest {
                info: &adapter.get_info(),
                resolution: SIZE,
                key: "optics",
                payload,
                explicit_path: None,
                save_auto: true,
            })?;
        }
    } else {
        for _ in 0..demo.opts.frames.unwrap_or(1) {
            demo.draw(&view, Duration::from_secs_f64(1. / 60.))?;
        }
    }
    let r = &demo.renderer;
    r.device.poll(w::PollType::wait_indefinitely())?;
    if let Some(path) = &demo.opts.output {
        readback::save(&r.device, &r.queue, &target, path)?;
    }
    Ok(())
}
fn measure(
    lenses: &[vela::optics::Lens],
    trace: impl Fn(vela::optics::Lens, &mut Vec<vela::optics::photons::Photon>),
) -> f64 {
    let casters = lenses
        .iter()
        .filter(|l| l.material.casts_shadow)
        .take(16)
        .filter(|l| l.material.focus > 0.);
    let mut photons = Vec::with_capacity(casters.clone().count() * PLATE.diameter().pow(2));
    let start = Instant::now();
    for _ in 0..200 {
        photons.clear();
        for lens in casters.clone() {
            trace(*lens, &mut photons);
        }
        std::hint::black_box(&photons);
    }
    start.elapsed().as_secs_f64() * 1e6 / 200.
}
