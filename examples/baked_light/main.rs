//! cargo run --release --example baked_light
//! A courtyard from day over dusk to lamplight: three layers of baked light, the floor in a
//! light map, the rest by vertex. The hour only moves weights. A lantern stays live and adds
//! to it. Space holds the hour, left and right move it, `B` compares with live light alone.
//! `--headless [--frames N] [--hour 0..1] [--live] [--output PNG]`, `--benchmark [--save]`.
#[path = "bake.rs"]
pub mod bake;
#[path = "../garden_sim/report.rs"]
pub mod report;

use anyhow::{Context, Result, bail, ensure};
use bake::{Bake, Block, Sky};
use std::time::{Duration, Instant};
use vela::{
    asset::light::LightGroup,
    devtools::{LiveBridge, LiveTarget, json},
    diagnostics::FrameTimes,
    gpu::{self, wgpu as w},
    hud::Hud,
    lighting::{
        LightingPipeline,
        baked::{BakedGroup, BakedLight},
    },
    prelude::*,
    preview::{FrameTick, WindowConfig, WindowHost, run_window_with},
    texture::TextureLayout,
    winit::{
        event::WindowEvent,
        event_loop::ActiveEventLoop,
        keyboard::{Key, NamedKey},
    },
};

pub const SIZE: [u32; 2] = [1280, 720];
/// Seconds from day to night and back.
pub const CYCLE: f32 = 24.;

#[derive(Clone, Default)]
pub struct Options {
    pub headless: bool,
    pub benchmark: bool,
    pub save: bool,
    pub live: bool,
    pub frames: Option<u32>,
    pub hour: Option<f32>,
    pub output: Option<String>,
}
impl Options {
    pub fn parse() -> Result<Self> {
        let mut o = Self::default();
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            let mut value = || args.next().with_context(|| format!("{arg} needs a value"));
            match arg.as_str() {
                "--headless" => o.headless = true,
                "--benchmark" => (o.benchmark, o.headless) = (true, true),
                "--save" => o.save = true,
                "--live" => o.live = true,
                "--frames" => o.frames = Some(value()?.parse()?),
                "--hour" => o.hour = Some(value()?.parse()?),
                "--output" => o.output = Some(value()?),
                _ => bail!("unknown option: {arg}"),
            }
        }
        ensure!(o.frames != Some(0), "--frames must be positive");
        Ok(o)
    }
}

pub struct Demo {
    pub device: w::Device,
    pub queue: w::Queue,
    pub pipe: LightingPipeline,
    pub hud: Hud,
    pub scene: Scene,
    pub camera: Object,
    pub sun: Object,
    pub sky: Object,
    pub lantern: Object,
    pub group: Object,
    /// Every lit object and its light.
    pub lit: Vec<(Object, BakedLight)>,
    pub baked: bool,
    pub bake_ms: f64,
    pub hour: f32,
    pub time: Time,
    pub paused: bool,
    pub frames: FrameTimes<120>,
    pub devtools: LiveBridge,
}

impl Demo {
    pub fn new(
        adapter: &w::Adapter,
        format: w::TextureFormat,
        [width, height]: [u32; 2],
        opts: &Options,
    ) -> Result<Self> {
        let (device, queue) = pollster::block_on(gpu::request_device(adapter))?;
        let mut pipe = LightingPipeline::new(&device, &queue, format, width, height, 256);
        let blocks = bake::courtyard();
        let mut geometries = Vec::with_capacity(blocks.len());
        for block in &blocks {
            geometries.push(bake::cells(block.half)?);
        }
        let start = Instant::now();
        let Bake { light, maps } = bake::bake(&blocks, &geometries)?;
        let bake_ms = start.elapsed().as_secs_f64() * 1e3;
        let layout = TextureLayout {
            size: w::Extent3d {
                width: bake::MAP,
                height: bake::MAP,
                depth_or_array_layers: 1,
            },
            format: w::TextureFormat::Rgba16Float,
            mip_count: 1,
        };
        for (map, layer) in maps.iter().zip(1..) {
            pipe.baked
                .load_map(&device, &queue, (&light, layer), layout, &[map])?;
        }

        let mut scene = Scene::new();
        let camera = scene
            .add("camera")
            .at(5.6, 3.9, 8.6)
            .look_at(Vec3::new(-0.6, 1., -1.6))
            .with(Camera::perspective(50., 0.1, 80.))
            .id();
        let active = LightGroup::new(&[(1, 1.), (2, 0.), (3, 0.)]).context("group")?;
        let group = scene.add("courtyard").with(BakedGroup { light, active });
        let group = group.id();
        let mut lit = Vec::with_capacity(blocks.len() + 1);
        for (i, (block, geometry)) in blocks.iter().zip(geometries).enumerate() {
            let &Block { color, center, .. } = block;
            let material = Material {
                color,
                roughness: if block.metal { 0.3 } else { 0.85 },
                metalness: f32::from(u8::from(block.metal)),
                ..Default::default()
            };
            let mesh = Mesh::new(geometry, material).as_static().with_shadows(true);
            let [x, y, z] = center.to_array();
            let id = scene.add("block").at(x, y, z).with(mesh).id();
            lit.push((id, BakedLight::new(group, bake::surface(blocks.len(), i)?)));
        }
        let ground = Material {
            color: bake::GROUND,
            roughness: 0.9,
            ..Default::default()
        };
        let mesh = Mesh::new(bake::floor()?, ground)
            .as_static()
            .with_shadows(true);
        let id = scene.add("floor").with(mesh).id();
        let surface = bake::surface(blocks.len(), blocks.len())?;
        lit.push((id, BakedLight::new(group, surface)));
        let flame = Vec3::new(1., 0.42, 0.12);
        let ball = Mesh::new(
            Geometry::sphere_geometry(0.14, 24, 12)?,
            Material::glow(flame * 5.),
        );
        let lantern = scene
            .add("lantern")
            .with(ball)
            .with(PointLight::new(flame, 9., 6.))
            .id();
        let sun = DirectionalLight::new(Vec3::ONE, 1.).with_shadows(true);
        let sun = scene.add("sun").with(sun).id();
        let sky = HemisphereLight::new(Vec3::ONE, Vec3::ZERO, 1.);
        let sky = scene.add("sky").with(sky).id();
        let hud = Hud::new(&device, format);
        let mut devtools = LiveBridge::start(90, None, opts.headless, Duration::from_millis(250))?;
        devtools.pause_on_edit = false;
        let mut demo = Self {
            device,
            queue,
            pipe,
            hud,
            scene,
            camera,
            sun,
            sky,
            lantern,
            group,
            lit,
            baked: false,
            bake_ms,
            hour: opts.hour.unwrap_or(0.),
            time: Time::default(),
            paused: opts.hour.is_some(),
            frames: FrameTimes::default(),
            devtools,
        };
        demo.show_baked(!opts.live)?;
        Ok(demo)
    }

    /// Give the surfaces their baked light, or leave them to the live one.
    pub fn show_baked(&mut self, baked: bool) -> Result<()> {
        for (id, light) in &self.lit {
            if baked {
                self.scene.insert(*id, light.clone())?;
            } else {
                self.scene.take::<BakedLight>(*id);
            }
        }
        self.baked = baked;
        Ok(())
    }

    /// Day at 0, dusk at 0.5, night at 1 and back: weights of the baked layers, and the live
    /// light that glints and that everything without baked light takes.
    pub fn set_hour(&mut self) -> Result<()> {
        let t = 1. - (2. * self.hour.rem_euclid(1.) - 1.).abs();
        let ramp = |from: f32, to: f32| {
            let x = ((t - from) / (to - from)).clamp(0., 1.);
            x * x * (3. - 2. * x)
        };
        let (dusk, night, lamps) = (ramp(0.2, 0.5), ramp(0.55, 0.95), ramp(0.45, 0.7));
        let weights = [1. - dusk, dusk * (1. - 0.97 * night), lamps];
        let group = self.scene.get_mut::<BakedGroup>(self.group);
        let group = group.context("group")?;
        for (weight, layer) in weights.into_iter().zip(1..) {
            group.set_weight(layer, weight);
        }
        let mix = |of: fn(&Sky) -> Vec3| of(&bake::DAY) * weights[0] + of(&bake::DUSK) * weights[1];
        let (radiance, sky) = (mix(|s| s.sun), mix(|s| s.sky));
        let from = if weights[0] > weights[1] {
            bake::DAY.sun_from
        } else {
            bake::DUSK.sun_from
        };
        let sun = self.scene.get_mut::<DirectionalLight>(self.sun);
        sun.context("sun")?.color = radiance;
        self.scene.transform_mut(self.sun)?.position = from * 2.;
        let light = self.scene.get_mut::<HemisphereLight>(self.sky);
        let light = light.context("sky")?;
        (light.sky_color, light.ground_color) = (sky, sky * bake::GROUND);
        self.scene.background = sky;
        let (sin, cos) = (self.time.elapsed.as_secs_f32() * 0.7).sin_cos();
        let position = Vec3::new(
            cos * 3.6 - 0.4,
            1.1 + 0.15 * (3. * sin).sin(),
            sin * 1.7 + 2.,
        );
        self.scene.transform_mut(self.lantern)?.position = position;
        Ok(())
    }

    pub fn draw(&mut self, target: &w::TextureView, dt: Duration) -> Result<()> {
        let (step, _) = self
            .devtools
            .poll_command(&mut self.scene, &mut self.paused);
        self.frames.record(dt);
        self.time.delta = dt;
        self.time.elapsed += dt;
        self.time.frame += 1;
        if !self.paused || step {
            self.hour = (self.hour + dt.as_secs_f32() / CYCLE).fract();
        }
        self.set_hour()?;
        let fps = self.frames.summary().fps;
        let baked = &self.pipe.baked;
        let gpu_ms = self.pipe.extractor.telemetry.timings.total_ms();
        let gpu = gpu_ms.map_or("--".into(), |ms| format!("{ms:.2} ms"));
        let light = if self.baked { "baked" } else { "live" };
        let status = format!(
            "{light} light | hour {:.2} | {fps:.0} fps | GPU {gpu} | records written {} times, \
             weights {} times",
            self.hour, baked.rebuilds, baked.group_writes
        );
        let hud = &mut self.hud;
        self.pipe.render_with(
            &self.queue,
            &mut self.scene,
            self.camera,
            target,
            |encoder| {
                let size = target.texture().size();
                hud.begin(size.width, size.height);
                hud.text([14., 12.], 1., [240, 236, 226, 255], &status);
                let keys = "Space hold  Left/Right hour  B baked or live  Esc quit";
                hud.text([14., 30.], 1., [190, 190, 190, 255], keys);
                hud.render_overlay(encoder, &self.device, &self.queue, target);
            },
        )?;
        let target = LiveTarget {
            scene: &self.scene,
            time: self.time,
            camera: self.camera,
            view: &self.pipe.list,
            paused: self.paused,
        };
        let (baked, hour, bake_ms) = (&self.pipe.baked, self.hour, self.bake_ms);
        self.devtools.publish(&target, |frame| {
            frame.sample.wall_ms = dt.as_secs_f64() * 1e3;
            frame.sample.render_ms = gpu_ms.unwrap_or_default();
            frame
                .metric("Application", "Baked light")
                .metric("Light", light)
                .metric("Hour", hour)
                .metric("Bake at start (ms)", bake_ms)
                .metric("Baked light in view", baked.visible)
                .metric("Records rebuilt", baked.rebuilds)
                .metric("Weights written", baked.group_writes)
                .metric(
                    "Light by vertex uploaded (bytes)",
                    baked.planes.written_bytes,
                )
                .metric("GPU total (ms)", gpu_ms);
        });
        Ok(())
    }
}

impl WindowHost for Demo {
    fn device(&self) -> &w::Device {
        &self.device
    }
    fn queue(&self) -> &w::Queue {
        &self.queue
    }
    fn draw(&mut self, tick: FrameTick<'_>) -> Result<()> {
        Self::draw(self, tick.target, tick.dt)
    }
    fn event(&mut self, events: &ActiveEventLoop, event: WindowEvent, _: [u32; 2]) -> Result<()> {
        let WindowEvent::KeyboardInput { event, .. } = event else {
            return Ok(());
        };
        if !event.state.is_pressed() {
            return Ok(());
        }
        match event.logical_key.as_ref() {
            Key::Named(NamedKey::Escape) => events.exit(),
            Key::Named(NamedKey::Space) => self.paused = !self.paused,
            Key::Named(NamedKey::ArrowLeft) => self.hour -= 0.01,
            Key::Named(NamedKey::ArrowRight) => self.hour += 0.01,
            Key::Character("b" | "B") if !event.repeat => self.show_baked(!self.baked)?,
            _ => (),
        }
        Ok(())
    }
}

/// Median GPU time of the scene with live light alone and with baked light, in turns.
pub fn measure(
    demo: &mut Demo,
    view: &w::TextureView,
    frames: u32,
) -> Result<vela::devtools::Value> {
    const TURNS: u32 = 8;
    const WARMUP: u32 = 12;
    let mut samples: [[Vec<f64>; 3]; 2] = Default::default();
    for turn in 0..2 * TURNS {
        let baked = turn % 2 == 1;
        demo.show_baked(baked)?;
        for frame in 0..WARMUP + frames / TURNS {
            demo.draw(view, Duration::from_millis(16))?;
            demo.device.poll(w::PollType::wait_indefinitely())?;
            let t = demo.pipe.renderer.poll_timings();
            if frame >= WARMUP {
                let of = &mut samples[usize::from(baked)];
                for (list, ms) in of
                    .iter_mut()
                    .zip([t.prepass_ms, t.lighting_ms, t.total_ms()])
                {
                    list.extend(ms);
                }
            }
        }
    }
    let mut medians = samples.iter_mut().map(|mode| {
        let [prepass, lighting, total] = mode.each_mut().map(|list| {
            list.sort_unstable_by(f64::total_cmp);
            list.get(list.len() / 2).copied()
        });
        json!({ "prepass_ms": prepass, "lighting_ms": lighting, "gpu_ms": total })
    });
    let (live, baked) = (medians.next(), medians.next());
    Ok(json!({
        "frames": frames, "resolution": SIZE, "bake_ms": demo.bake_ms,
        "live": live, "baked": baked,
    }))
}

pub fn main() -> Result<()> {
    let opts = Options::parse()?;
    if !opts.headless && opts.output.is_none() {
        let config = WindowConfig {
            title: "Vela / Baked light".into(),
            size: SIZE,
            vsync: true,
            frames: opts.frames,
            ..Default::default()
        };
        return run_window_with(config, move |adapter, format, size| {
            Demo::new(adapter, format, size, &opts)
        });
    }
    let instance = w::Instance::new(gpu::instance_descriptor());
    let adapter = pollster::block_on(instance.request_adapter(&w::RequestAdapterOptions {
        power_preference: w::PowerPreference::HighPerformance,
        ..Default::default()
    }))?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let mut demo = Demo::new(&adapter, format, SIZE, &opts)?;
    let target = demo.device.create_texture(&w::TextureDescriptor {
        label: Some("baked light"),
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
    if opts.benchmark {
        let payload = measure(&mut demo, &view, opts.frames.unwrap_or(480))?;
        println!("{payload}");
        if opts.save {
            report::save_section(report::SaveRequest {
                info: &adapter.get_info(),
                resolution: SIZE,
                key: "baked_light",
                payload,
                explicit_path: None,
                save_auto: true,
            })?;
        }
        return Ok(());
    }
    for _ in 0..opts.frames.unwrap_or(8) {
        demo.draw(&view, Duration::from_millis(16))?;
        demo.device.poll(w::PollType::wait_indefinitely())?;
    }
    if let Some(path) = &opts.output {
        vela::devtools::readback::save_image(&demo.device, &demo.queue, &target, path)?;
    }
    println!("baked in {:.0} ms", demo.bake_ms);
    Ok(())
}
