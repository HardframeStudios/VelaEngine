//! Interactive & headless showcase for Vela's 5 volumetric & fog implementations:
//!   cargo run --release --example volumetrics
//!   cargo run --release --example volumetrics -- --headless --frames 16 --output /tmp/volumetrics.ppm
//!   cargo run --release --example volumetrics -- --headless --software --output /tmp/volumetrics_sw.ppm
//!   cargo run --release --example volumetrics -- --headless --benchmark --save
//!
//!   cargo run --release --example volumetrics -- --no-npu
//!   cargo run --release --example volumetrics -- --froxels npu --lamps-only
//!   cargo run --release --example volumetrics -- --post taa
//!   cargo run --release --example volumetrics -- --post vectors
//!   cargo run --release --example volumetrics -- --post upscale
//!   cargo run --release --example volumetrics -- --post dynamic
//!   cargo run --release --example volumetrics -- --post ssr
//!   cargo run --release --example volumetrics -- --headless --post rain --output /tmp/volumetrics_post.ppm
//!   cargo run --release --example volumetrics -- --headless --benchmark --post bodycam --save
//!
//! Controls: 1-6 switch presets | [ / ] Mie droplet diameter (um) | V cycle DebugView | O cycle Post | P pause | WASD move
//! N toggles the loaded ONNX volume against native GPU fog on the same scene.

#[path = "volumetrics_sim/bench.rs"]
pub mod bench;
#[path = "volumetrics_sim/devtools.rs"]
pub mod devtools;
#[path = "shared/feedback.rs"]
pub mod feedback;
#[path = "volumetrics_sim/hud.rs"]
pub mod hud;
#[cfg(feature = "npu")]
#[path = "shared/neural_lighting.rs"]
pub mod neural_lighting;
#[cfg(any(
    feature = "ibl",
    all(feature = "textured-geometry", feature = "texture-rgba8")
))]
#[path = "shared/outdoors.rs"]
pub mod outdoors;
#[path = "garden_sim/report.rs"]
pub mod report;
#[path = "volumetrics_sim/scene.rs"]
pub mod scene;

use anyhow::{Context, Result};
use devtools::VolumetricDevtoolsSnapshot;
use scene::{
    PRESET_COUNT, PRESETS, VolumetricWorld, apply_preset, build_world, step_post_camera, step_world,
};
use std::{
    fs::File,
    io::BufWriter,
    time::{Duration, Instant},
};
use vela::{
    diagnostics::FrameWork,
    gpu::wgpu as w,
    hud::Hud,
    lighting::{DebugView, LightingPipeline, LightingSettings, simd_fog::VolumetricSimdIsa},
    post::PostSettings,
    prelude::*,
    simd_volumetric::SoftwareVolumetricScratch,
    software::ShadowMap,
    winit::{
        event::{ElementState, WindowEvent},
        event_loop::ActiveEventLoop,
        keyboard::{KeyCode, PhysicalKey},
    },
};

pub const WIDTH: u32 = 1280;
pub const HEIGHT: u32 = 720;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PostMode {
    Off,
    Clean,
    Bodycam,
    Rain,
    Underwater,
    Spatial,
    Taa,
    #[cfg(feature = "motion-vectors")]
    Vectors,
    #[cfg(feature = "temporal-upscaling")]
    Upscale,
    #[cfg(feature = "dynamic-resolution")]
    Dynamic,
    #[cfg(feature = "ssr")]
    Ssr,
}

pub const POST_PRESETS: &[PostMode] = &[
    PostMode::Clean,
    PostMode::Bodycam,
    PostMode::Rain,
    PostMode::Underwater,
    PostMode::Spatial,
    PostMode::Taa,
    #[cfg(feature = "motion-vectors")]
    PostMode::Vectors,
    #[cfg(feature = "temporal-upscaling")]
    PostMode::Upscale,
    #[cfg(feature = "dynamic-resolution")]
    PostMode::Dynamic,
    #[cfg(feature = "ssr")]
    PostMode::Ssr,
];

impl PostMode {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "spatial" => Some(Self::Spatial),
            "taa" => Some(Self::Taa),
            #[cfg(feature = "motion-vectors")]
            "vectors" => Some(Self::Vectors),
            #[cfg(feature = "temporal-upscaling")]
            "upscale" => Some(Self::Upscale),
            #[cfg(feature = "dynamic-resolution")]
            "dynamic" => Some(Self::Dynamic),
            #[cfg(feature = "ssr")]
            "ssr" => Some(Self::Ssr),
            "off" => Some(Self::Off),
            "clean" => Some(Self::Clean),
            "bodycam" => Some(Self::Bodycam),
            "rain" => Some(Self::Rain),
            "underwater" => Some(Self::Underwater),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Spatial => "Spatial",
            Self::Taa => "TAA",
            #[cfg(feature = "motion-vectors")]
            Self::Vectors => "TAA + vectors",
            #[cfg(feature = "temporal-upscaling")]
            Self::Upscale => "TAAU 67%",
            #[cfg(feature = "dynamic-resolution")]
            Self::Dynamic => "Dynamic 2.5ms",
            #[cfg(feature = "ssr")]
            Self::Ssr => "TAA + SSR",
            Self::Off => "Off",
            Self::Clean => "Clean",
            Self::Bodycam => "Bodycam",
            Self::Rain => "Rain",
            Self::Underwater => "Underwater",
        }
    }

    pub fn settings(self) -> Option<PostSettings> {
        match self {
            Self::Spatial | Self::Taa => {
                let mut s = PostSettings::linear();
                s.color.filmic = true;
                s.temporal.feedback = if self == Self::Spatial { 0. } else { 0.9 };
                Some(s)
            }
            #[cfg(feature = "motion-vectors")]
            Self::Vectors => {
                let mut s = Self::Taa.settings()?;
                s.temporal.motion_vectors = true;
                Some(s)
            }
            #[cfg(feature = "temporal-upscaling")]
            Self::Upscale => {
                let mut s = Self::Taa.settings()?;
                s.render_scale = 2. / 3.;
                Some(s)
            }
            #[cfg(feature = "dynamic-resolution")]
            Self::Dynamic => {
                let mut s = Self::Taa.settings()?;
                s.dynamic_resolution = Some(vela::post::DynamicResolution {
                    target_ms: 2.5,
                    ..Default::default()
                });
                Some(s)
            }
            #[cfg(feature = "ssr")]
            Self::Ssr => Self::Taa.settings(),
            Self::Off => None,
            Self::Clean => Some(PostSettings::default()),
            Self::Bodycam => Some(PostSettings::bodycam()),
            Self::Rain => Some(PostSettings::rain()),
            Self::Underwater => Some(PostSettings::underwater()),
        }
    }

    pub fn apply(self, pipeline: &mut LightingPipeline) {
        #[cfg(feature = "ssr")]
        pipeline
            .settings
            .set_stage(vela::lighting::STAGE_SSR, self == Self::Ssr);
        if let Some(settings) = self.settings() {
            pipeline.enable_post(settings);
        } else {
            pipeline.post = None;
        }
    }

    pub fn next(self) -> Self {
        let next = POST_PRESETS
            .iter()
            .position(|&mode| mode == self)
            .map_or(0, |i| i + 1);
        POST_PRESETS.get(next).copied().unwrap_or(Self::Off)
    }
}

#[derive(Clone, Debug)]
pub struct Options {
    pub preset: usize,
    pub droplet_um: f32,
    pub warmup: u32,
    pub frames: u32,
    pub headless: bool,
    pub maximized: bool,
    pub software: bool,
    pub benchmark: bool,
    pub save: bool,
    pub json: Option<String>,
    pub output: Option<String>,
    pub port: Option<u16>,
    pub post: PostMode,
    pub lamps_only: bool,
    #[cfg(feature = "npu")]
    pub neural_lighting: Option<vela::onnx::Target>,
    #[cfg(feature = "npu")]
    pub plugins: Vec<(String, String)>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            preset: 5,
            droplet_um: 12.0,
            warmup: 16,
            frames: 60,
            headless: false,
            maximized: false,
            software: false,
            benchmark: false,
            save: false,
            json: None,
            output: None,
            port: None,
            post: PostMode::Off,
            lamps_only: false,
            #[cfg(feature = "npu")]
            neural_lighting: None,
            #[cfg(feature = "npu")]
            plugins: Vec::with_capacity(1),
        }
    }
}

impl Options {
    pub fn configure(
        &self,
        pipeline: &mut LightingPipeline,
        world: &mut VolumetricWorld,
    ) -> Result<()> {
        apply_preset(&mut pipeline.settings, self.preset, self.droplet_um);
        self.post.apply(pipeline);
        if self.lamps_only {
            let scene = &mut world.scene;
            scene.set_visible(world.sun, false)?;
            if let Some(hemi) = scene.get_object_by_name("hemi") {
                scene.set_visible(hemi, false)?;
            }
            scene.background = Vec3::new(0.002, 0.005, 0.014);
            pipeline.settings.fog.inscatter_color = Vec3::ZERO;
            pipeline.settings.fog.sun_angular_radius = 0.;
            for (i, &node) in world.mist_nodes.iter().enumerate() {
                let fog = if i % 2 == 0 {
                    LocalFogVolume::steam(0.22)
                } else {
                    LocalFogVolume::smoke(0.34)
                };
                scene.insert(node, fog)?;
            }
            for &id in &world.lantern_nodes {
                if let Some(lamp) = scene.get_mut::<PointLight>(id) {
                    lamp.intensity = 90.;
                }
            }
            if let Some(spot) = scene.get_object_by_name("sanctuary_spot")
                && let Some(light) = scene.get_mut::<SpotLight>(spot)
            {
                light.intensity = 360.;
            }
        }
        #[cfg(feature = "npu")]
        if let Some(target) = &self.neural_lighting {
            neural_lighting::install(pipeline, target, &self.plugins)?;
        }
        Ok(())
    }
}

pub fn parse_args() -> Result<Options> {
    let mut opts = Options::default();
    #[cfg(feature = "npu")]
    let mut auto_npu = true;
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--headless" => opts.headless = true,
            "--maximized" => opts.maximized = true,
            "--software" => opts.software = true,
            "--lamps-only" => opts.lamps_only = true,
            #[cfg(feature = "npu")]
            "--no-npu" => auto_npu = false,
            #[cfg(all(feature = "npu", not(target_arch = "wasm32")))]
            "--plugin" => {
                let arg = it.next().context("--plugin needs NAME=PATH")?;
                opts.plugins
                    .push(vela_npu::cli::pair(&arg).map_err(anyhow::Error::msg)?);
            }
            #[cfg(feature = "npu")]
            "--froxels" => {
                opts.neural_lighting = Some(
                    it.next()
                        .context("--froxels needs auto|npu|cpu|gpu")?
                        .parse()?,
                );
            }
            #[cfg(not(feature = "npu"))]
            "--froxels" => anyhow::bail!("build with --features npu"),
            "--benchmark" => {
                opts.benchmark = true;
                opts.headless = true;
            }
            "--save" => opts.save = true,
            "--preset" => {
                let v = it.next().context("--preset requires 1..6")?;
                let p: usize = v.parse().context("invalid --preset")?;
                opts.preset = p.saturating_sub(1).min(PRESET_COUNT - 1);
            }
            "--droplet" => {
                let v = it.next().context("--droplet requires micrometers")?;
                opts.droplet_um = v
                    .parse::<f32>()
                    .context("invalid --droplet")?
                    .clamp(1.5, 50.0);
            }
            "--frames" => {
                let v = it.next().context("--frames requires count")?;
                opts.frames = v.parse().context("invalid --frames")?;
            }
            "--warmup" => {
                let v = it.next().context("--warmup requires count")?;
                opts.warmup = v.parse().context("invalid --warmup")?;
            }
            "--output" => opts.output = Some(it.next().context("--output requires path")?),
            "--json" => opts.json = Some(it.next().context("--json requires path")?),
            "--port" => {
                let v = it.next().context("--port requires u16")?;
                opts.port = Some(v.parse().context("invalid --port")?);
            }
            "--post" => {
                let v = it.next().context(
                    "--post requires off|clean|bodycam|rain|underwater|spatial|taa|vectors|upscale|dynamic|ssr",
                )?;
                match v.as_str() {
                    "vectors" if !cfg!(feature = "motion-vectors") => {
                        anyhow::bail!("--post vectors requires --features motion-vectors")
                    }
                    "upscale" if !cfg!(feature = "temporal-upscaling") => {
                        anyhow::bail!("--post upscale requires --features temporal-upscaling")
                    }
                    "dynamic" if !cfg!(feature = "dynamic-resolution") => {
                        anyhow::bail!("--post dynamic requires --features dynamic-resolution")
                    }
                    "ssr" if !cfg!(feature = "ssr") => {
                        anyhow::bail!("--post ssr requires --features ssr")
                    }
                    _ => {}
                }
                opts.post = PostMode::parse(&v).with_context(|| {
                    format!("invalid --post `{v}` (expected off|clean|bodycam|rain|underwater|spatial|taa|vectors|upscale|dynamic|ssr)")
                })?;
            }
            other => anyhow::bail!("unknown option `{other}`"),
        }
    }
    anyhow::ensure!(opts.frames > 0, "--frames must be positive");
    anyhow::ensure!(
        !opts.maximized || !(opts.headless || opts.software),
        "--maximized needs a GPU window"
    );
    #[cfg(feature = "npu")]
    if auto_npu && !opts.headless && !opts.software && opts.preset >= 4 {
        opts.neural_lighting.get_or_insert(vela::onnx::Target::Auto);
    }
    #[cfg(feature = "npu")]
    anyhow::ensure!(
        opts.neural_lighting.is_some() || opts.plugins.is_empty(),
        "--plugin needs neural lighting (--froxels)"
    );
    #[cfg(feature = "npu")]
    if opts.neural_lighting.is_some() {
        anyhow::ensure!(
            opts.preset >= 4,
            "neural lighting needs froxel preset 5 or 6"
        );
        anyhow::ensure!(
            !opts.software && !opts.benchmark,
            "use the window or --headless for neural lighting"
        );
    }
    anyhow::ensure!(
        !opts.lamps_only || (!opts.software && !opts.benchmark),
        "--lamps-only needs the window or --headless"
    );
    Ok(opts)
}

fn run_software(opts: &Options) -> Result<()> {
    let mut world = build_world()?;
    let mut settings = LightingSettings::default();
    apply_preset(&mut settings, opts.preset, opts.droplet_um);
    let mut canvas = Canvas::new(WIDTH, HEIGHT)?;
    let mut shadow = ShadowMap::new(512)?;
    let mut scratch = SoftwareVolumetricScratch::new();

    // Render sun shadow map for software volumetric god-rays.
    let light_cam = world
        .scene
        .add("sw_sun_cam")
        .at(-42.0, 26.0, -52.0)
        .look_at(Vec3::new(0.0, 4.0, -14.0))
        .with(Camera::orthographic(85.0, 1.0, 180.0))
        .id();
    world.scene.update_world();
    let mut light_list = RenderList::new();
    light_list.capture(&mut world.scene, light_cam, 512, 512)?;
    shadow.update(&light_list);

    let frames = opts.frames.clamp(1, 8);
    let mut total_ms = 0.0;
    for _ in 0..frames {
        step_world(&mut world, 1.0 / 60.0);
        let t0 = Instant::now();
        canvas.render_volumetric(
            &mut world.scene,
            world.camera,
            &settings,
            Some(&shadow),
            &mut scratch,
        )?;
        total_ms += t0.elapsed().as_secs_f64() * 1000.0;
    }
    println!(
        "Software SIMD ({}) volumetric render ({}): {:.2} ms/frame across {} frame(s)",
        VolumetricSimdIsa::active().label(),
        PRESETS[opts.preset].short_name,
        total_ms / f64::from(frames),
        frames
    );
    if let Some(path) = &opts.output {
        let f = File::create(path).with_context(|| format!("create {path}"))?;
        canvas.write_ppm(BufWriter::new(f))?;
        println!("Wrote {path}");
    }
    Ok(())
}

#[cfg(any(
    feature = "ibl",
    all(feature = "textured-geometry", feature = "texture-rgba8")
))]
pub fn sanctuary_lighting(pipe: &mut LightingPipeline, queue: &w::Queue) -> Result<()> {
    #[cfg(feature = "ibl")]
    outdoors::skylight(pipe, queue, scene::SUN, scene::SKY, scene::EARTH)?;
    #[cfg(all(feature = "textured-geometry", feature = "texture-rgba8"))]
    outdoors::relief::install(pipe, queue, 512, |u, v| {
        use outdoors::relief::{Sample, noise};
        // Polished basalt flags, with a brass fillet just inside the bevel.
        let edge = 0.5 - (u - 0.5).abs().max((v - 0.5).abs());
        let bevel = (edge * 85.).clamp(0., 1.);
        let vein = (noise(u, v, 3) - 0.5 + noise(u, v, 23) * 0.08).abs();
        let brass = (0.037..0.045).contains(&edge);
        let stone =
            Vec3::new(0.055, 0.113, 0.137) * (0.72 + noise(u, v, 9) * 0.5 + (-vein * 95.).exp());
        Sample {
            color: if brass {
                Vec3::new(0.87, 0.49, 0.11)
            } else {
                stone * bevel
            },
            height: bevel * 3. + noise(u, v, 81) * 0.36,
            roughness: if brass {
                0.2
            } else {
                0.24 + noise(u, v, 5) * 0.29
            },
        }
    })?;
    Ok(())
}

fn run_headless_gpu(opts: &Options) -> Result<()> {
    let instance = w::Instance::new(vela::gpu::instance_descriptor());
    let adapter = pollster::block_on(instance.request_adapter(&w::RequestAdapterOptions {
        power_preference: w::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .context("request GPU adapter")?;
    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(vela::gpu::request_device(&adapter))?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let target = device.create_texture(&w::TextureDescriptor {
        label: Some("volumetrics headless target"),
        size: w::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format,
        usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target.create_view(&w::TextureViewDescriptor::default());

    let mut world = build_world()?;
    let mut pipeline = LightingPipeline::new(&device, &queue, format, WIDTH, HEIGHT, 2048);
    #[cfg(any(
        feature = "ibl",
        all(feature = "textured-geometry", feature = "texture-rgba8")
    ))]
    if !opts.lamps_only {
        sanctuary_lighting(&mut pipeline, &queue)?;
    }
    pipeline.renderer.occlusion = Some(vela::lighting::gpu::Occlusion::new(&device));

    if opts.benchmark {
        let run = if opts.post != PostMode::Off {
            bench::run_post_benchmark
        } else {
            bench::run_volumetrics_benchmark
        };
        return run(bench::VolumetricBenchCtx {
            info: &info,
            device: &device,
            queue: &queue,
            pipeline: &mut pipeline,
            world: &mut world,
            target_view: &target_view,
            warmup: opts.warmup,
            frames: opts.frames,
            save: opts.save,
            json_path: opts.json.as_deref(),
        });
    }

    opts.configure(&mut pipeline, &mut world)?;
    let frames = opts.frames.max(1);
    let mut samples = 0_u32;
    let mut total_gpu = 0.;
    let mut total_froxel = 0.;
    let mut total_wall = 0.;
    let mut last_seq = 0;
    for i in 0..frames {
        let start = Instant::now();
        step_world(&mut world, 1.0 / 60.0);
        if opts.post != PostMode::Off {
            step_post_camera(&mut world, 0., 0.);
            pipeline.post_delta_seconds = 1.0 / 60.0;
        }
        pipeline.render(&queue, &mut world.scene, world.camera, &target_view)?;
        device.poll(w::PollType::wait_indefinitely())?;
        let tm = pipeline.renderer.poll_timings();
        if i >= opts.warmup
            && tm.sample_seq != last_seq
            && let Some(ms) = tm.total_ms()
        {
            samples += 1;
            total_gpu += ms;
            total_froxel += tm.froxel_fog_ms.unwrap_or_default();
            total_wall += start.elapsed().as_secs_f64() * 1000.;
        }
        last_seq = tm.sample_seq;
    }
    if samples > 0 {
        let n = f64::from(samples);
        println!(
            "Mean ({samples} samples): gpu={:.3}ms froxel={:.3}ms wall={:.3}ms",
            total_gpu / n,
            total_froxel / n,
            total_wall / n
        );
    }
    #[cfg(feature = "npu")]
    neural_lighting::report(&pipeline, opts.neural_lighting.as_ref())?;
    let tm = pipeline.renderer.poll_timings();
    println!(
        "Headless GPU ({}) — {} | Post {} | god_rays={:.2}ms froxel={:.2}ms lighting={:.2}ms lighting_chain={:.2}ms",
        info.name,
        PRESETS[opts.preset].short_name,
        opts.post.label(),
        tm.god_rays_ms.unwrap_or(0.0),
        tm.froxel_fog_ms.unwrap_or(0.0),
        tm.lighting_ms.unwrap_or(0.0),
        tm.total_ms().unwrap_or(0.0),
    );
    println!(
        "Scene {}x{} -> {}x{}",
        pipeline.renderer.screen.width, pipeline.renderer.screen.height, WIDTH, HEIGHT
    );
    #[cfg(feature = "dynamic-resolution")]
    if let Some(ms) = pipeline
        .post
        .as_ref()
        .and_then(|post| post.resolution.last_ms)
    {
        println!("Last resolution feedback window: {ms:.2}ms");
    }
    if let Some(path) = &opts.output {
        vela::devtools::readback::save_image(&device, &queue, &target, path)?;
    }
    Ok(())
}

struct VolumetricsHost {
    device: w::Device,
    queue: w::Queue,
    pipeline: LightingPipeline,
    hud: Hud,
    world: VolumetricWorld,
    preset_idx: usize,
    droplet_um: f32,
    post: PostMode,
    paused: bool,
    lamps_only: bool,
    time: Time,
    dt_bridge: vela::devtools::LiveBridge,
    overlay: hud::Overlay,
    show_hud: bool,
    cpu_ms: f64,
    cam_pos: Vec3,
    yaw: f32,
}

impl VolumetricsHost {
    fn apply(&mut self, command: hud::Command) {
        self.overlay.feedback.click();
        let mut changed = false;
        match command {
            hud::Command::Preset(i) => {
                self.preset_idx = i.min(PRESET_COUNT - 1);
                changed = true;
            }
            hud::Command::Droplet(step) => {
                self.droplet_um = (self.droplet_um + f32::from(step) * 2.0).clamp(1.5, 50.0);
                changed = true;
            }
            hud::Command::View => {
                self.pipeline.settings.debug_view = self.pipeline.settings.debug_view.next();
            }
            hud::Command::Post => {
                self.post = self.post.next();
                self.post.apply(&mut self.pipeline);
            }
            hud::Command::Pause => self.paused = !self.paused,
        }
        if changed {
            let dv = self.pipeline.settings.debug_view;
            apply_preset(
                &mut self.pipeline.settings,
                self.preset_idx,
                self.droplet_um,
            );
            if self.lamps_only {
                self.pipeline.settings.fog.inscatter_color = Vec3::ZERO;
                self.pipeline.settings.fog.sun_angular_radius = 0.;
            }
            self.pipeline.settings.debug_view = dv;
            self.post.apply(&mut self.pipeline);
        }
    }
}

impl vela::preview::WindowHost for VolumetricsHost {
    fn device(&self) -> &w::Device {
        &self.device
    }
    fn queue(&self) -> &w::Queue {
        &self.queue
    }
    fn inspector(&mut self) -> Option<&mut vela::devtools::Inspector> {
        Some(&mut self.dt_bridge.inspector)
    }
    fn draw(&mut self, tick: vela::preview::FrameTick<'_>) -> Result<()> {
        if let Some(command) = self.overlay.command.take() {
            self.apply(command);
        }
        let dt = tick.dt.as_secs_f32().clamp(0.0, 0.1);
        let (step_once, _) = self
            .dt_bridge
            .poll_command(&mut self.world.scene, &mut self.paused);
        if !self.paused || step_once {
            step_world(&mut self.world, dt);
        }
        // Keyboard repeat used to jump two metres in a single frame, enough
        // to invalidate the volume. Integrate held controls at display rate.
        let actions = &self.overlay.actions;
        self.cam_pos.z += actions.state(hud::Pointer::Dolly).value * dt * 8.;
        self.yaw += actions.state(hud::Pointer::Turn).value * dt * 1.65;
        let look = self.cam_pos + Vec3::new(-self.yaw.sin(), -0.04, -self.yaw.cos()) * 20.0;
        if let Ok(xf) = self.world.scene.transform_mut(self.world.camera) {
            xf.position = self.cam_pos;
            xf.look_at(look, Vec3::Y);
        }
        self.world.scene.update_world();
        if self.post != PostMode::Off {
            step_post_camera(&mut self.world, self.cam_pos.z - 28., self.yaw);
        }
        let cpu_ms = self.cpu_ms;
        let tm = self.pipeline.renderer.poll_timings();
        let diagnostics = &mut self.dt_bridge.inspector.diagnostics;
        diagnostics.record(
            tick.dt,
            FrameWork {
                cpu_ms: (self.time.frame > 0).then_some(cpu_ms),
                gpu_ms: tm.total_ms(),
                #[cfg(feature = "npu")]
                npu: self
                    .pipeline
                    .neural
                    .as_deref()
                    .and_then(vela::diagnostics::NpuStats::from_lighting),
                ..Default::default()
            },
        );
        let summary = diagnostics.frames.summary();
        self.time.frame = self.time.frame.wrapping_add(1);
        self.time.elapsed += Duration::from_secs_f32(dt);
        let timing = ("pre-post", tm.total_ms().unwrap_or(0.0));
        #[cfg(feature = "dynamic-resolution")]
        let timing = self
            .pipeline
            .post
            .as_ref()
            .and_then(|post| post.resolution.last_ms)
            .map_or(timing, |ms| ("feedback", f64::from(ms)));
        let debug = if self.pipeline.settings.debug_view == DebugView::Lit {
            "Lit"
        } else {
            self.pipeline.settings.debug_view.label()
        };
        let render = [
            self.pipeline.renderer.screen.width,
            self.pipeline.renderer.screen.height,
        ];
        let simd = VolumetricSimdIsa::active().label();
        let post = self.post.label();
        let show_hud = self.show_hud;
        if show_hud {
            let frame = hud::Frame {
                frames: &diagnostics.frames,
                #[cfg(feature = "npu")]
                neural: self.pipeline.neural.as_deref(),
                summary,
                cpu_ms,
                timings: tm,
                preset: self.preset_idx,
                post,
                droplet_um: self.droplet_um,
                debug_view: debug,
                paused: self.paused,
                size: tick.size,
                render,
                simd,
                motion_rows: self.pipeline.motion.transforms.len(),
                fog_volumes: self.pipeline.extractor.telemetry.visible_fog_volumes,
                timing,
            };
            if let Err(err) = self.overlay.show(&mut self.hud, &frame) {
                eprintln!("HUD layout failed: {err}");
            }
        } else {
            self.overlay.idle();
        }
        self.pipeline.post_delta_seconds = dt;
        let t0 = Instant::now();
        let dev = &self.device;
        let queue = &self.queue;
        let hud = &mut self.hud;
        self.pipeline.render_with(
            queue,
            &mut self.world.scene,
            self.world.camera,
            tick.target,
            |enc| {
                if show_hud {
                    hud.render_overlay(enc, dev, queue, tick.target);
                }
            },
        )?;
        self.cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
        devtools::publish(
            &mut self.dt_bridge,
            self.paused,
            &VolumetricDevtoolsSnapshot {
                scene: &self.world.scene,
                time: self.time,
                camera: self.world.camera,
                view: &self.pipeline.list,
                settings: &self.pipeline.settings,
                telemetry: self.pipeline.extractor.telemetry,
                preset_label: PRESETS[self.preset_idx].short_name,
                post_label: self.post.label(),
                droplet_um: self.droplet_um,
                fps: summary.fps,
                cpu_ms: self.cpu_ms,
            },
        );
        Ok(())
    }
    fn event(
        &mut self,
        event_loop: &ActiveEventLoop,
        event: WindowEvent,
        _size: [u32; 2],
    ) -> Result<()> {
        self.overlay.actions.window_event(&event);
        if let WindowEvent::KeyboardInput {
            event,
            is_synthetic: false,
            ..
        } = event
            && event.state == ElementState::Pressed
            && let PhysicalKey::Code(code) = event.physical_key
        {
            #[cfg(feature = "npu")]
            if !event.repeat
                && code == KeyCode::KeyN
                && let Some(pass) = &mut self.pipeline.neural
            {
                pass.paused = !pass.paused;
            }
            match code {
                KeyCode::Escape => event_loop.exit(),
                KeyCode::BracketLeft => self.apply(hud::Command::Droplet(-1)),
                KeyCode::BracketRight => self.apply(hud::Command::Droplet(1)),
                _ if event.repeat => {}
                KeyCode::Digit1 => self.apply(hud::Command::Preset(0)),
                KeyCode::Digit2 => self.apply(hud::Command::Preset(1)),
                KeyCode::Digit3 => self.apply(hud::Command::Preset(2)),
                KeyCode::Digit4 => self.apply(hud::Command::Preset(3)),
                KeyCode::Digit5 => self.apply(hud::Command::Preset(4)),
                KeyCode::Digit6 => self.apply(hud::Command::Preset(5)),
                KeyCode::KeyV => self.apply(hud::Command::View),
                KeyCode::KeyO => self.apply(hud::Command::Post),
                KeyCode::KeyP => self.apply(hud::Command::Pause),
                KeyCode::KeyH => self.show_hud = !self.show_hud,
                _ => {}
            }
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    let opts = parse_args()?;
    if opts.software {
        anyhow::ensure!(opts.post == PostMode::Off, "--post needs the GPU renderer");
        return run_software(&opts);
    }
    if opts.headless {
        return run_headless_gpu(&opts);
    }
    let preset_idx = opts.preset;
    let droplet_um = opts.droplet_um;
    let post = opts.post;
    let port = opts.port;
    let cfg = vela::preview::WindowConfig {
        title:
            "Vela Volumetric & Fog Showcase [1-6: Presets | V: View | O: Post | P: Pause | H: HUD]"
                .into(),
        size: [WIDTH, HEIGHT],
        frames: std::env::args_os()
            .any(|arg| arg == "--frames")
            .then_some(opts.frames),
        maximized: opts.maximized,
        ..Default::default()
    };
    vela::preview::run_window_with(cfg, move |adapter, format, size| {
        let (device, queue) = pollster::block_on(vela::gpu::request_device(adapter))?;
        let mut pipeline = LightingPipeline::new(&device, &queue, format, size[0], size[1], 2048);
        #[cfg(any(
            feature = "ibl",
            all(feature = "textured-geometry", feature = "texture-rgba8")
        ))]
        if !opts.lamps_only {
            sanctuary_lighting(&mut pipeline, &queue)?;
        }
        pipeline.renderer.occlusion = Some(vela::lighting::gpu::Occlusion::new(&device));
        let mut world = build_world()?;
        opts.configure(&mut pipeline, &mut world)?;
        let mut hud = Hud::new(&device, format);
        hud.glyphs.reserve(1536);
        Ok(VolumetricsHost {
            device,
            queue,
            pipeline,
            hud,
            world,
            lamps_only: opts.lamps_only,
            preset_idx,
            droplet_um,
            post,
            paused: false,
            time: Time::default(),
            dt_bridge: {
                let mut b =
                    vela::devtools::LiveBridge::start(90, port, false, Duration::from_millis(120))?;
                b.publish_while_paused = true;
                b
            },
            overlay: hud::Overlay::default(),
            show_hud: true,
            cpu_ms: 0.0,
            cam_pos: Vec3::new(0.0, 5.2, 28.0),
            yaw: 0.0,
        })
    })
}
