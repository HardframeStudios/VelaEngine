mod atlas;
mod moon;
mod runner;
use super::{readback, report};
use vela::{
    particles::{Emitter, Particles, Pipeline},
    physics::{Aabb, Collider, Filter, Shape, SpatialWorld},
};
#[path = "../afterlight/orbit.rs"]
mod orbit;
#[path = "../afterlight/orbit_input.rs"]
mod orbit_input;
use orbit_input::Input;
#[path = "../afterlight/window.rs"]
mod window;
use anyhow::{Context, Result, bail, ensure};
use std::{
    fmt::Write,
    time::{Duration, Instant},
};
use vela::{
    devtools::{Action, Command, Inspector, edit, json, web},
    diagnostics::FrameTimes,
    gpu::{self, wgpu as w},
    hud::Hud,
    lighting::{LightingPipeline, STAGE_HDR},
    post::PostSettings,
    prelude::*,
    winit::keyboard::KeyCode,
};
const TITLE: &str = "Vela / LUNA   ·   Soviet EVA / Mare Imbrium";
const SIZE: [u32; 2] = [1440, 810];
#[derive(Default)]
struct Options {
    headless: bool,
    benchmark: bool,
    save: bool,
    frames: Option<u32>,
    output: Option<String>,
    hud: bool,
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
                "--output" => opt.output = Some(args.next().context("file.png")?),
                "--hud" => opt.hud = true,
                _ => bail!("unknown option {arg}"),
            }
        }
        opt.headless |= opt.output.is_some() || opt.benchmark;
        opt.hud |= !opt.headless;
        ensure!(opt.frames != Some(0), "positive frame count required");
        ensure!(!opt.save || opt.benchmark, "--save requires --benchmark");
        Ok(opt)
    }
}
struct Renderer {
    device: w::Device,
    queue: w::Queue,
    pipe: LightingPipeline,
    effects: Pipeline,
    dust_emitters: [Particles; 2],
    hud: Hud,
}
struct Chamber {
    opts: Options,
    renderer: Renderer,
    scene: Scene,
    camera: Object,
    runner: runner::Runner,
    moon: moon::Moon,
    intent: Option<f32>,
    jump: bool,
    tick: u64,
    remainder: f32,
    clock: Time,
    inspector: Inspector,
    server: Option<web::Server>,
    published: Instant,
    timing: FrameTimes<90>,
    caption: String,
}
impl Chamber {
    fn new(
        adapter: &w::Adapter,
        format: w::TextureFormat,
        size: [u32; 2],
        opts: Options,
    ) -> Result<Self> {
        let (device, queue) = pollster::block_on(gpu::request_device(adapter))?;
        let mut pipe = LightingPipeline::new(&device, &queue, format, size[0], size[1], 1024);
        pipe.settings.stages = STAGE_HDR | vela::lighting::STAGE_CSM;
        pipe.settings.csm.shadow_size = 1024;
        pipe.settings.csm.cascade_count = 3;
        pipe.settings.csm.max_distance = 21.;
        pipe.settings.csm.caster_back_distance = 18.;
        pipe.set_materials(atlas::maps(&device, &queue)?)?;
        pipe.settings.hdr.enabled = true;

        let mut post = PostSettings::linear();
        post.bloom.strength = 0.15;
        post.bloom.threshold = 0.9;
        post.lens.vignette = 0.31;
        post.color.filmic = true;
        post.temporal.feedback = 0.80;
        pipe.enable_post(post);
        let mut scene = Scene::new();
        let moon = moon::Moon::build(&mut scene)?;
        let camera = moon.camera;
        let runner = runner::Runner::new(&mut scene, &device)?;
        let effects = Pipeline::new(
            &device,
            w::TextureFormat::Rgba16Float,
            Some(w::TextureFormat::Depth32Float),
        );
        let emit =
            |n, e| Particles::new(&device, &effects, n, e).context("unsupported particle capacity");
        // No hovering smoke in vacuum: each boot kicks a ballistic spray.
        let dust = Emitter {
            origin: [0.; 3],
            half_extent: [0.085, 0.012, 0.07],
            velocity: [-0.85, 0.54, 0.],
            spread: 0.4,
            gravity: -1.62,
            lifetime: 0.82,
            color: [0.82, 0.79, 0.74],
            radius: 0.024,
            emitting: false,
        };
        let dust_emitters = [emit(384, dust)?, emit(384, dust)?];
        let hud = Hud::with_depth_format(&device, format, None);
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
        Ok(Self {
            opts,
            renderer: Renderer {
                device,
                queue,
                pipe,
                hud,
                effects,
                dust_emitters,
            },
            scene,
            camera,
            moon,
            runner,
            intent: None,
            jump: false,
            tick: 0,
            remainder: 0.,
            clock: Time::default(),
            inspector,
            server,
            published: Instant::now(),
            timing: FrameTimes::default(),
            caption: String::with_capacity(128),
        })
    }
    fn orbit(&mut self, angles: Vec3, zoom: f32) -> Result<()> {
        orbit::apply(
            self.scene.transform_mut(self.camera)?,
            self.moon.pivot,
            angles,
            zoom,
        );
        Ok(())
    }
    fn key(&mut self, key: KeyCode) -> Result<()> {
        match key {
            KeyCode::Digit1 => self.intent = Some(0.),
            KeyCode::Digit2 => self.intent = Some(1.44),
            KeyCode::Digit3 => self.intent = Some(4.5),
            KeyCode::KeyA => self.intent = None,
            KeyCode::Space => self.jump = true,
            KeyCode::KeyP => self.inspector.set_paused(!self.inspector.paused),
            KeyCode::KeyH => self.opts.hud = !self.opts.hud,
            _ => {}
        }
        Ok(())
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
        const STEP: f32 = 1. / 120.;
        self.remainder += dt.as_secs_f32();
        let mut cut = false;
        while self.remainder >= STEP {
            let phase = self.tick % 1440;
            let speed = self.intent.unwrap_or(match phase {
                0..=539 | 1080.. => 4.5,
                540..=755 | 900..=1079 => 1.44,
                _ => 0.,
            });
            let jump = std::mem::take(&mut self.jump)
                || (self.intent.is_none() && matches!(phase, 252 | 1176));
            self.runner.tick(&self.moon.world, speed, jump, STEP)?;
            if self.runner.controller.body.center.x >= 96. {
                self.runner.controller.body.center.x -= 96.;
                cut = true;
                if let Some(p) = &mut self.renderer.pipe.post {
                    p.reset_history();
                }
            }
            self.tick += 1;
            self.remainder -= STEP;
        }
        let runner = &mut self.runner;
        let feet = runner.controller.feet();
        self.moon
            .track(&mut self.scene, feet, &runner.graph.mixer.pose, cut)?;
        runner.prepare(&mut self.scene)?;
        let Renderer {
            device,
            queue,
            pipe,
            hud,
            effects,
            dust_emitters,
        } = &mut self.renderer;
        let size = target.texture().size();
        if self.opts.hud {
            hud.begin(size.width, size.height);
            let s = (size.height as f32 / 800.).max(1.);
            let white = [245, 244, 255, 255];
            let accent = [255, 203, 140, 255];
            let shade = [6, 10, 19, 201];
            hud.rect([24., 24., 320. * s, 74. * s], shade);
            hud.rect([24., 24., 5. * s, 74. * s], [232, 28, 30, 255]);
            hud.text([40., 36.], s * 1.65, white, "CCCP   /   LUNA");
            self.caption.clear();
            write!(
                self.caption,
                "{}   {:.1} M/S    {:.0} FPS   {}",
                runner.graph.mixer.clip.name,
                runner.speed,
                fps,
                if self.inspector.paused {
                    "PAUSED"
                } else if self.intent.is_some() {
                    "MANUAL"
                } else {
                    "AUTO"
                }
            )?;
            hud.text([40., 36. + 29. * s], s, accent, &self.caption);
            let right = size.width as f32 - 264. * s;
            if right > 360. * s {
                hud.text([right, 38.], s * 1.26, white, "MARE IMBRIUM    /   EVA");
                hud.text([right, 64.], s, accent, "GRAVITY   1.62 M/S2");
            }
            let y = size.height as f32 - 45. * s;
            if right > 660. * s {
                self.caption.clear();
                write!(
                    self.caption,
                    "DIST {:05.1} M   ALT {:.2} M",
                    runner.distance,
                    feet.y.max(0.)
                )?;
                hud.rect([right - 10., y - 10., 240. * s, 31. * s], shade);
                hud.text([right, y], s, accent, &self.caption);
            }
            hud.rect([24., y - 10., 615. * s, 31. * s], shade);
            hud.text(
                [36., y],
                s,
                white,
                "1 IDLE   2 WALK   3 RUN   SPACE JUMP   A AUTO   P PAUSE   H HUD   DRAG ORBIT",
            );
        }
        for (dust, bone) in dust_emitters.iter_mut().zip([6, 11]) {
            let boot =
                runner.graph.mixer.pose.world[bone].transform_point3(Vec3::new(-0.05, -0.073, 0.));
            dust.emitter.origin = (feet + boot).to_array();
            dust.emitter.emitting = runner.speed > 0.5 && feet.y + boot.y < 0.097;
        }
        pipe.post_delta_seconds = dt.as_secs_f32();
        pipe.capture_view(&mut self.scene, self.camera, target)?;
        pipe.render_captured_with_effects(
            queue,
            &mut self.scene,
            self.camera,
            target,
            (
                |pipe, encoder| {
                    if cut {
                        for p in dust_emitters.iter() {
                            p.reset(encoder);
                        }
                    }
                    let pool = gpu::lock_scene(&pipe.scene_gpu);
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    for (_, skin) in &mut runner.parts {
                        skin.dispatch(device, queue, &mut pass, &pool.pool)?;
                    }
                    Ok(())
                },
                |pipe, list, encoder| {
                    {
                        let mut pass = encoder.begin_compute_pass(&Default::default());
                        for particles in dust_emitters.iter() {
                            particles.simulate(
                                effects,
                                queue,
                                &mut pass,
                                list.view_projection().to_cols_array_2d(),
                                size.width as f32 / size.height as f32,
                                dt.as_secs_f32(),
                            );
                        }
                    }
                    let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                        label: Some("ballistic lunar dust"),
                        color_attachments: &[Some(w::RenderPassColorAttachment {
                            view: &pipe.renderer.screen.hdr_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: w::Operations {
                                load: w::LoadOp::Load,
                                store: w::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                            view: pipe.depth_view(),
                            depth_ops: None,
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });
                    for particles in dust_emitters.iter() {
                        particles.draw(effects, &mut pass);
                    }
                },
            ),
            |encoder| {
                if self.opts.hud {
                    let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                        label: Some("runner telemetry"),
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
            },
        )?;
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
                .metric("Application", "Luna")
                .metric("State", runner.graph.mixer.clip.name.as_str())
                .metric("Speed", runner.speed)
                .metric("Distance", runner.distance)
                .metric("Particles", dust_emitters[0].count + dust_emitters[1].count)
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

pub fn run() -> Result<()> {
    let options = Options::parse()?;
    if !options.headless {
        return window::run(options);
    }
    let instance = w::Instance::new(gpu::instance_descriptor());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let mut demo = Chamber::new(&adapter, format, SIZE, options)?;
    let target = demo.renderer.device.create_texture(&w::TextureDescriptor {
        label: Some("Luna"),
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
    let dt = Duration::from_secs_f64(1. / 60.);
    let frames = demo
        .opts
        .frames
        .unwrap_or(if demo.opts.benchmark { 120 } else { 65 });
    if demo.opts.benchmark {
        for _ in 0..12 {
            demo.draw(&view, dt)?;
        }
        demo.renderer
            .device
            .poll(w::PollType::wait_indefinitely())?;
    }
    let start = Instant::now();
    for _ in 0..frames {
        demo.draw(&view, dt)?;
    }
    let r = &demo.renderer;
    r.device.poll(w::PollType::wait_indefinitely())?;
    let wall_ms = start.elapsed().as_secs_f64() * 1000. / frames as f64;
    if demo.opts.benchmark {
        let [scalar, simd, linear, bvh, ray, sweep, character] = measure();
        let payload = json!({"resolution":SIZE,"frames":frames,"wall_ms":wall_ms,"particles":r.dust_emitters[0].count+r.dust_emitters[1].count,"colliders":4096,"scalar_ns":scalar,"simd_ns":simd,"linear_ns":linear,"bvh_ns":bvh,"ray_ns":ray,"sweep_ns":sweep,"character_ns":character});
        println!("{payload}");
        if demo.opts.save {
            report::save_section(report::SaveRequest {
                info: &adapter.get_info(),
                resolution: SIZE,
                key: "luna",
                payload,
                explicit_path: None,
                save_auto: true,
            })?;
        }
    }
    if let Some(path) = &demo.opts.output {
        let mut rgba = Vec::with_capacity((SIZE[0] * SIZE[1] * 4) as usize);
        let (w, h) = readback::read_texture_rgba(&r.device, &r.queue, &target, &mut rgba)?;
        let rgb = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        std::fs::write(path, vela::devtools::Image::new(w, h, rgb)?.encode()?)?;
    }
    Ok(())
}
fn measure() -> [f64; 7] {
    use std::hint::black_box;
    let world = SpatialWorld::new(
        (0..4096)
            .map(|i| {
                Collider::new(
                    i,
                    Shape::Box(Aabb {
                        center: Vec3::new((i % 64) as f32, 0., (i / 64) as f32),
                        half: Vec3::splat(0.33),
                    }),
                )
            })
            .collect(),
    );
    let time = |f: &mut dyn FnMut(Aabb), n| {
        let mut results = [0.; 7];
        for result in &mut results {
            let start = Instant::now();
            for i in 0..n {
                f(black_box(Aabb {
                    center: Vec3::new((i % 64) as f32, 0., (i * 17 % 64) as f32),
                    half: Vec3::splat(1.1),
                }));
            }
            *result = start.elapsed().as_secs_f64() * 1e9 / n as f64;
        }
        results.sort_by(f64::total_cmp);
        results[3]
    };
    let packet = &world.nodes[0].bounds;
    let scalar = time(
        &mut |q| {
            black_box(packet.scalar(q.center - q.half, q.center + q.half));
        },
        200000,
    );
    let simd = time(
        &mut |q| {
            black_box(packet.mask(q.center - q.half, q.center + q.half));
        },
        200000,
    );
    let linear = time(
        &mut |q| {
            black_box(
                world
                    .colliders
                    .iter()
                    .filter(|c| q.overlaps(c.shape.bounds()))
                    .count(),
            );
        },
        1024,
    );
    let filter = Filter::default();
    let bvh = time(
        &mut |q| {
            let mut n = 0;
            world.query(q, filter, |_| n += 1);
            black_box(n);
        },
        16384,
    );
    let ray = time(
        &mut |q| {
            black_box(world.raycast(q.center + Vec3::Y * 10., -Vec3::Y, 20., filter));
        },
        16384,
    );
    let sweep = time(
        &mut |q| {
            black_box(world.sweep_capsule(
                vela::physics::Capsule {
                    center: q.center + Vec3::Y * 10.,
                    radius: 0.3,
                    half_segment: 0.6,
                },
                Vec3::NEG_Y * 20.,
                filter,
            ));
        },
        16384,
    );
    let character = time(
        &mut |q| {
            let mut walker = vela::physics::Character::new(vela::physics::Capsule {
                center: q.center + Vec3::Y * 1.231,
                radius: 0.3,
                half_segment: 0.6,
            });
            walker.ground = Some(Vec3::Y);
            black_box(walker.step(&world, Vec3::X * 0.05, false, 1. / 60.));
            black_box(walker);
        },
        32768,
    );
    [scalar, simd, linear, bvh, ray, sweep, character]
}
