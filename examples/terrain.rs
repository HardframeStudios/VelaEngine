//! cargo run --release --example terrain
//! cargo run --release --example terrain -- --headless --benchmark
//! A mountain range of millions of triangles in one mesh. Drawn whole, every
//! triangle goes to the GPU; drawn by clusters, only the parts in the frustum
//! do, and `O` adds GPU occlusion culling: ranges of clusters hidden behind the
//! mountains in front of them are not drawn either. `C` switches clusters off.

//! Add `--features showcase` for baked skylight and mapped surfaces.
//! `--features neural-outdoors` adds `--alpine FILE` (N toggles it); use
//! `--replace-gtao` to trade screen-space AO for cached terrain visibility.
//! Live NPU weather is automatic in the window. `--no-npu` keeps the stock scene.
//! Add `--transport` to compute surface lighting and integrated valley mist.
#[cfg(feature = "neural-outdoors")]
#[path = "terrain_sim/alpine.rs"]
pub mod alpine_field;
#[path = "terrain_sim/bench.rs"]
pub mod bench;
#[path = "shared/feedback.rs"]
pub mod feedback;
#[path = "terrain_sim/hud.rs"]
pub mod hud;
#[cfg(feature = "neural-outdoors")]
#[path = "shared/outdoor_fields.rs"]
pub mod outdoor_fields;
#[cfg(any(
    feature = "ibl",
    all(feature = "textured-geometry", feature = "texture-rgba8")
))]
#[path = "shared/outdoors.rs"]
pub mod outdoors;
#[path = "garden_sim/report.rs"]
pub mod report;
#[cfg(feature = "neural-outdoors")]
#[path = "shared/weather.rs"]
pub mod weather;

use anyhow::{Context, Result};
use std::{
    fmt::Write,
    time::{Duration, Instant},
};
use vela::{
    devtools::{LiveBridge, LiveTarget},
    diagnostics::FrameWork,
    gpu::{self, wgpu as w},
    hud::Hud,
    lighting::{LightingPipeline, OcclusionStats, PassTimings, gpu::Occlusion, sun_from_light},
    prelude::*,
    winit::{
        event::WindowEvent,
        event_loop::ActiveEventLoop,
        keyboard::{Key, NamedKey},
    },
};

pub const WIDTH: u32 = 1280;
pub const HEIGHT: u32 = 720;
/// Side of the square terrain in meters.
pub const EXTENT: f32 = 1600.0;

#[derive(Clone, Debug)]
pub struct Options {
    /// Quads per side: `size * size * 2` triangles.
    pub size: u32,
    #[cfg(feature = "neural-outdoors")]
    pub weather: weather::Options,
    #[cfg(feature = "neural-outdoors")]
    pub alpine: Option<String>,
    #[cfg(feature = "neural-outdoors")]
    pub ambient: outdoor_fields::Ambient,
    #[cfg(feature = "neural-outdoors")]
    pub dump_heights: Option<String>,
    pub cluster_triangles: u32,
    /// Use Stage 2 flat clusters instead of Stage 3 watertight virtualized DAG.
    pub flat_clusters: bool,
    /// Optional Stage 4 streaming budget in KiB/frame (`None` = Immediate upload).
    pub stream_budget_kb: Option<u64>,
    /// Optional Stage 4 streaming resident cap in MiB (`None` = default 256 MiB when budgeted).
    pub stream_cap_mb: Option<u64>,
    pub warmup: u32,
    pub clustered: bool,
    pub clustered_shadows: bool,
    /// Cull cluster ranges against the depth pyramid on the GPU.
    pub occlusion: bool,
    /// Whether the terrain casts shadows. The cascades draw it whole.
    pub shadows: bool,
    pub retained_table: bool,
    pub single: bool,
    pub micro: bool,
    pub save: bool,
    pub vsync: bool,
    pub hud: bool,
    pub headless: bool,
    pub benchmark: bool,
    pub frames: Option<u32>,
    pub output: Option<String>,
    pub json: Option<String>,
    pub compare: Option<String>,
    pub port: Option<u16>,
    pub render_method: vela::lighting::RenderMethod,
    pub hybrid_quality: vela::lighting::HybridQuality,
    pub sw_cluster_px: f32,
    pub msaa_samples: u32,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            size: 1500,
            #[cfg(feature = "neural-outdoors")]
            weather: weather::Options::default(),
            #[cfg(feature = "neural-outdoors")]
            alpine: None,
            #[cfg(feature = "neural-outdoors")]
            ambient: outdoor_fields::Ambient::Screen,
            #[cfg(feature = "neural-outdoors")]
            dump_heights: None,
            cluster_triangles: vela::clusters::CLUSTER_TRIANGLES,
            flat_clusters: false,
            stream_budget_kb: None,
            stream_cap_mb: None,
            warmup: 30,
            clustered: true,
            clustered_shadows: true,
            occlusion: true,
            shadows: true,
            retained_table: true,
            single: false,
            micro: false,
            save: false,
            vsync: false,
            hud: true,
            headless: false,
            benchmark: false,
            frames: None,
            output: None,
            json: None,
            compare: None,
            port: None,
            render_method: vela::lighting::RenderMethod::default(),
            hybrid_quality: vela::lighting::HybridQuality::default(),
            sw_cluster_px: 64.0,
            msaa_samples: 1,
        }
    }
}
pub fn parse_args() -> Result<Options> {
    let mut o = Options::default();
    #[cfg(all(
        feature = "npu",
        feature = "neural-outdoors",
        not(target_arch = "wasm32")
    ))]
    let mut auto_weather = true;
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = |name: &str| it.next().with_context(|| format!("{name} needs a value"));
        match arg.as_str() {
            #[cfg(all(
                feature = "npu",
                feature = "neural-outdoors",
                not(target_arch = "wasm32")
            ))]
            "--no-npu" => auto_weather = false,
            #[cfg(feature = "neural-outdoors")]
            "--alpine" => o.alpine = Some(value("--alpine")?),
            #[cfg(feature = "neural-outdoors")]
            "--weather" | "--weather-live" | "--weather-off" | "--weather-hz"
            | "--weather-field-hz" => o.weather.parse(&arg, value(&arg)?)?,
            #[cfg(feature = "neural-outdoors")]
            "--replace-gtao" | "--no-gtao" => o.ambient.select(&arg)?,
            #[cfg(feature = "neural-outdoors")]
            "--dump-heights" => o.dump_heights = Some(value("--dump-heights")?),
            "--size" => o.size = value("--size")?.parse::<u32>()?.clamp(16, 4000),
            "--cluster" => o.cluster_triangles = value("--cluster")?.parse::<u32>()?.max(1),
            "--flat-clusters" => o.flat_clusters = true,
            "--virtual-dag" => o.flat_clusters = false,
            "--stream-budget-kb" => {
                o.stream_budget_kb = Some(value("--stream-budget-kb")?.parse::<u64>()?.max(4));
            }
            "--stream-cap-mb" => {
                o.stream_cap_mb = Some(value("--stream-cap-mb")?.parse::<u64>()?.max(1));
            }
            "--warmup" => o.warmup = value("--warmup")?.parse()?,
            "--frames" => o.frames = Some(value("--frames")?.parse()?),
            "--output" => o.output = Some(value("--output")?),
            "--json" => o.json = Some(value("--json")?),
            "--compare" => o.compare = Some(value("--compare")?),
            "--port" => o.port = Some(value("--port")?.parse()?),
            "--method" => {
                let raw = value("--method")?;
                o.render_method = vela::lighting::RenderMethod::from_key(&raw)
                    .ok_or_else(|| anyhow::anyhow!("unknown render method `{raw}`"))?;
            }
            "--hybrid-quality" => {
                let raw = value("--hybrid-quality")?;
                o.hybrid_quality = match raw.to_ascii_lowercase().as_str() {
                    "exact" => vela::lighting::HybridQuality::Exact,
                    "balanced" => vela::lighting::HybridQuality::Balanced,
                    "performance" | "perf" => vela::lighting::HybridQuality::Performance,
                    _ => anyhow::bail!("unknown --hybrid-quality `{raw}`"),
                };
            }
            "--sw-cluster-px" => o.sw_cluster_px = value("--sw-cluster-px")?.parse()?,
            "--msaa" => o.msaa_samples = value("--msaa")?.parse()?,
            "--whole" | "--no-clusters" => o.clustered = false,
            "--clusters" => o.clustered = true,
            "--clustered-shadows" => o.clustered_shadows = true,
            "--no-clustered-shadows" => o.clustered_shadows = false,
            "--occlusion" => o.occlusion = true,
            "--no-occlusion" => o.occlusion = false,
            "--shadows" => o.shadows = true,
            "--no-shadows" => o.shadows = false,
            "--retained-table" => o.retained_table = true,
            "--no-retained-table" => o.retained_table = false,
            "--single" => o.single = true,
            "--save" => o.save = true,
            "--micro" => (o.micro, o.headless) = (true, true),
            "--headless" => o.headless = true,
            "--benchmark" => (o.benchmark, o.headless) = (true, true),
            "--vsync" => o.vsync = true,
            "--no-hud" => o.hud = false,
            other => anyhow::bail!("unknown option: {other}"),
        }
    }
    #[cfg(all(
        feature = "npu",
        feature = "neural-outdoors",
        not(target_arch = "wasm32")
    ))]
    if auto_weather
        && !o.headless
        && o.alpine.is_none()
        && o.ambient != outdoor_fields::Ambient::Replace
        && o.weather.auto(&mut o.render_method)
        && !std::env::args_os().any(|arg| arg == "--size")
    {
        o.size = 1024;
    }
    Ok(o)
}

/// Height of the range at a ground position: long ridges with smaller folds on top.
pub fn ground(x: f32, z: f32) -> f32 {
    70.0 * (x * 0.011).sin() * (z * 0.009).cos()
        + 22.0 * (x * 0.031 + z * 0.027).sin()
        + 5.0 * (x * 0.09).cos() * (z * 0.11).sin()
        + 2.1 * (x * 0.17 + z * 0.13).sin().abs() * (z * 0.22 - x * 0.05).cos()
}
#[cfg(all(feature = "textured-geometry", feature = "texture-rgba8"))]
pub fn alpine(u: f32, v: f32) -> outdoors::relief::Sample {
    use outdoors::relief::{Sample, noise};
    let x = (u - 0.5) * EXTENT;
    let z = (v - 0.5) * EXTENT;
    let altitude = ground(x, z);
    let slope = (ground(x + 1., z) - altitude).hypot(ground(x, z + 1.) - altitude);
    let fleck = noise(u, v, 431);
    let scree = noise(u, v, 116) * 0.55 + noise(u, v, 31) * 0.3 + fleck * 0.15;
    let rock = ((slope + 0.6 * scree - 0.84) * 2.4).clamp(0., 1.);
    let snow = ((altitude + 29. * scree - 16. * slope - 50.) / 9.).clamp(0., 1.);
    let grass = Vec3::new(0.036, 0.092, 0.064).lerp(Vec3::new(0.46, 0.31, 0.092), scree * scree);
    let shale = Vec3::new(0.23, 0.19, 0.17) * (0.38 + fleck);
    Sample {
        color: grass
            .lerp(shale, rock)
            .lerp(Vec3::new(0.78, 0.87, 0.96), snow),
        height: (fleck + scree) * (1. + rock) * (1. - snow * 0.8),
        roughness: 0.95 - snow * 0.34,
    }
}

pub fn build_terrain(size: u32) -> Result<Geometry> {
    Ok(Geometry::surface(size, size, |u, v| {
        let (x, z) = ((u - 0.5) * EXTENT, (v - 0.5) * EXTENT);
        let e = 0.5;
        let slope = Vec3::new(
            ground(x - e, z) - ground(x + e, z),
            2.0 * e,
            ground(x, z - e) - ground(x, z + e),
        );
        Vertex::new(Vec3::new(x, ground(x, z), z), slope.normalize())
    })?)
}

/// Loopback inspector and MCP endpoint: the scene, the view and the cluster statistics.
pub fn publish_terrain_devtools(bridge: &mut LiveBridge, demo: &TerrainStats<'_>) {
    let target = LiveTarget {
        scene: demo.scene,
        time: demo.time,
        camera: demo.camera,
        view: demo.view,
        paused: demo.paused,
    };
    bridge.publish(&target, |frame| {
        let stats = demo.view.stats();
        frame.sample.wall_ms = demo.wall_ms;
        frame.sample.extract_ms = demo.cpu_ms;
        frame.sample.render_ms = demo.timings.total_ms().unwrap_or(demo.cpu_ms);
        frame
            .metric(
                "Application",
                if demo.dag_groups > 0 {
                    "Terrain · virtualized DAG geometry"
                } else {
                    "Terrain · clustered geometry"
                },
            )
            .metric("Drawn by clusters", demo.clustered)
            .metric("DAG groups", demo.dag_groups)
            .metric("DAG levels", demo.dag_levels)
            .metric("Resident groups", demo.resident_groups)
            .metric("GPU occlusion culling", demo.occlusion)
            .metric(
                "Occlusion candidates",
                if demo.occlusion_stats.candidates > 0 {
                    demo.occlusion_stats.candidates as usize
                } else {
                    demo.view.cluster_boxes.len()
                },
            )
            .metric("Occlusion early drawn", demo.occlusion_stats.early_drawn)
            .metric("Occlusion late drawn", demo.occlusion_stats.late_drawn)
            .metric("Occlusion skipped", demo.occlusion_stats.skipped)
            .metric("Triangles in the mesh", demo.triangles)
            .metric("Triangles drawn", stats.triangles)
            .metric("Clusters tested", stats.clusters)
            .metric("Clusters in view", stats.clusters_visible)
            .metric("Cluster index ranges", demo.view.clusters.len())
            .metric("Culling kernel", vela::simd::level().name())
            .metric("GPU Shadows ms", demo.timings.shadows_ms)
            .metric("GPU Occl Early ms", demo.timings.occlusion_early_ms)
            .metric("GPU Prepass ms", demo.timings.prepass_ms)
            .metric("GPU Pyramid ms", demo.timings.pyramid_ms)
            .metric("GPU Occl Late ms", demo.timings.occlusion_late_ms)
            .metric("GPU Prepass Late ms", demo.timings.prepass_late_ms)
            .metric("GPU Lit ms", demo.timings.lighting_ms)
            .metric("GPU Total ms", demo.timings.total_ms());
    });
}
/// What one frame shows in the HUD, the status line and DevTools.
pub struct TerrainStats<'a> {
    pub scene: &'a Scene,
    pub view: &'a RenderList,
    pub camera: Object,
    pub time: Time,
    pub paused: bool,
    pub clustered: bool,
    pub occlusion: bool,
    pub dag_groups: u32,
    pub dag_levels: u32,
    pub resident_groups: u32,
    pub triangles: usize,
    pub timings: PassTimings,
    pub occlusion_stats: OcclusionStats,
    pub wall_ms: f64,
    pub cpu_ms: f64,
}

pub struct TerrainDemo {
    pub opts: Options,
    pub device: w::Device,
    pub queue: w::Queue,
    pub pipeline: LightingPipeline,
    #[cfg(feature = "neural-outdoors")]
    pub alternative: Option<alpine_field::Alternative>,
    #[cfg(feature = "neural-outdoors")]
    pub weather: Option<weather::Weather>,
    pub hud: Hud,
    pub overlay: hud::Overlay,
    pub scene: Scene,
    pub camera: Object,
    pub terrain: Object,
    /// Single clustered terrain geometry toggled between whole and clustered draws via `Mesh::use_clusters`.
    pub geometry: Geometry,
    /// Wall time of clustering the terrain, its DAG included.
    pub build_ms: f64,
    pub clustered: bool,
    pub cam_pos: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub paused: bool,
    pub last: Option<Instant>,
    pub time: Time,
    pub status: String,
    pub devtools: LiveBridge,
}
impl TerrainDemo {
    pub fn new(
        opts: Options,
        adapter: &w::Adapter,
        format: w::TextureFormat,
        (width, height): (u32, u32),
    ) -> Result<Self> {
        let (device, queue) = pollster::block_on(gpu::request_device(adapter))?;
        let mut pipeline = LightingPipeline::new(&device, &queue, format, width, height, 2048);
        if let Some(budget_kb) = opts.stream_budget_kb {
            let cap_mb = opts.stream_cap_mb.unwrap_or(256);
            let mut gpu_scene = gpu::lock_scene(&pipeline.scene_gpu);
            gpu_scene.pool.policy = vela::streaming::StreamingPolicy::Budgeted {
                upload_bytes_per_frame: budget_kb * 1024,
                max_resident_bytes: cap_mb * 1024 * 1024,
            };
        }
        let mut hud = Hud::new(&device, format);
        hud.glyphs.reserve(1536);
        let base_geo = build_terrain(opts.size)?;
        let build_t0 = Instant::now();
        let geometry = if opts.flat_clusters {
            base_geo.clustered(opts.cluster_triangles)?
        } else {
            base_geo.virtualized(opts.cluster_triangles)?
        };
        let build_ms = build_t0.elapsed().as_secs_f64() * 1000.0;
        if let Some(dag) = geometry.dag() {
            eprintln!(
                "Built virtualized terrain DAG in {build_ms:.2}ms: {} leaves, {} groups, {} tiles, {} LODs",
                dag.leaf_clusters,
                dag.groups.len(),
                dag.tiles.len(),
                dag.max_lod + 1
            );
        }
        let mut scene = Scene::new();
        scene.background = Vec3::new(0.115, 0.29, 0.54);
        let sun = Vec3::new(0.58, 0.76, 0.4);
        let sky = Vec3::new(0.35, 0.41, 0.57);
        let earth = Vec3::new(0.13, 0.095, 0.07);
        pipeline.settings.render_method = opts.render_method;
        pipeline.settings.render_config.hybrid.quality = opts.hybrid_quality;
        pipeline.settings.render_config.hybrid.sw_cluster_px = opts.sw_cluster_px;
        pipeline.settings.render_config.sw_raster.max_cluster_pixels = opts.sw_cluster_px;
        pipeline.settings.render_config.forward_plus.msaa_samples = opts.msaa_samples;
        pipeline
            .settings
            .set_stage(vela::lighting::STAGE_HEIGHT_FOG, true);
        pipeline.settings.fog = vela::lighting::FogSettings {
            inscatter_color: Vec3::new(0.27, 0.32, 0.41),
            sun_angular_radius: 0.018,
            sun_inscatter_intensity: 0.068,
            sky_max_distance: 780.,
            sky_fade_start: 540.,
            phase: vela::lighting::PhaseModel::HenyeyGreenstein { g: 0.62 },
            ..vela::lighting::FogSettings::dual_layer_valley(0.0014, 0., 0.023, 12.)
        };
        #[cfg(feature = "ibl")]
        outdoors::skylight(&mut pipeline, &queue, sun, sky, earth)?;
        #[cfg(not(all(feature = "textured-geometry", feature = "texture-rgba8")))]
        let mountain = {
            pipeline.settings.surface_grain = 0.8;
            Mesh::new(geometry.clone(), 0x847456).with_surface_detail(SurfaceDetail::WeatheredStone)
        };
        #[cfg(all(feature = "textured-geometry", feature = "texture-rgba8"))]
        let mountain = {
            outdoors::relief::install(&mut pipeline, &queue, 1024, alpine)?;
            Mesh::new(
                geometry.clone(),
                Material {
                    roughness: 1.,
                    ..Default::default()
                },
            )
            .with_material_id(0)
        };
        scene
            .add("sun")
            .at(sun.x, sun.y, sun.z)
            .with(DirectionalLight::new(Color::hex(0xffc287), 6.4));
        scene.add("sky").with(HemisphereLight::new(sky, earth, 1.0));
        let terrain = scene
            .add("terrain")
            .with(
                mountain
                    .as_static()
                    .with_shadows(opts.shadows)
                    .with_clusters_enabled(opts.clustered),
            )
            .id();
        let camera = scene
            .add("camera")
            .with(Camera::perspective(55.0, 0.3, 2400.0))
            .id();
        let mut devtools =
            LiveBridge::start(90, opts.port, opts.headless, Duration::from_millis(250))?;
        devtools.pause_on_edit = false;
        pipeline.settings.clustered_shadows = opts.clustered_shadows;
        pipeline.list.table.force_rebuild = !opts.retained_table;
        pipeline.renderer.occlusion = opts.occlusion.then(|| Occlusion::new(&device));
        #[cfg(feature = "neural-outdoors")]
        let alternative = {
            let saved = opts
                .ambient
                .configure(&mut pipeline.settings, opts.alpine.is_some())?;
            opts.alpine
                .as_deref()
                .map(|path| alpine_field::Alternative::install(&mut pipeline, &queue, path, saved))
                .transpose()?
        };
        let cam_pos = Vec3::new(76., ground(76., 0.) + 12., 0.);
        #[cfg(feature = "neural-outdoors")]
        let weather = {
            scene.update_world();
            let light = sun_from_light(Light::from_scene(&scene), pipeline.sun_radius);
            opts.weather.install(
                &mut pipeline,
                &queue,
                weather::protocol::TERRAIN,
                cam_pos,
                light,
            )?
        };
        Ok(Self {
            #[cfg(feature = "neural-outdoors")]
            weather,
            #[cfg(feature = "neural-outdoors")]
            alternative,
            clustered: opts.clustered,
            opts,
            device,
            queue,
            pipeline,
            hud,
            overlay: hud::Overlay::default(),
            scene,
            camera,
            terrain,
            geometry,
            build_ms,
            cam_pos,
            yaw: 0.96,
            pitch: -0.22,
            paused: false,
            last: None,
            time: Time::default(),
            status: String::with_capacity(256),
            devtools,
        })
    }
    /// Draw the terrain whole or cluster by cluster from the same pooled geometry.
    pub fn set_clustered(&mut self, clustered: bool) -> Result<()> {
        let mesh = self
            .scene
            .get_mut::<Mesh>(self.terrain)
            .context("terrain mesh")?;
        mesh.use_clusters = clustered;
        self.clustered = clustered;
        Ok(())
    }
    /// Switch GPU occlusion culling of the cluster ranges.
    pub fn set_occlusion(&mut self, on: bool) {
        self.pipeline.renderer.occlusion = on.then(|| Occlusion::new(&self.device));
    }
    pub fn occlusion(&self) -> bool {
        self.pipeline.renderer.occlusion.is_some()
    }
    pub fn set_retained_table(&mut self, retained: bool) {
        self.pipeline.list.table.force_rebuild = !retained;
    }
    pub fn walk(&mut self, forward: f32, right: f32) {
        let (sin, cos) = self.yaw.sin_cos();
        self.cam_pos += Vec3::new(-sin, 0.0, -cos) * forward + Vec3::new(cos, 0.0, -sin) * right;
        let limit = EXTENT * 0.48;
        self.cam_pos = self.cam_pos.clamp(Vec3::splat(-limit), Vec3::splat(limit));
        self.cam_pos.y = ground(self.cam_pos.x, self.cam_pos.z) + 12.0;
    }
    pub fn draw(&mut self, target: &w::TextureView, width: u32, height: u32) -> Result<f64> {
        let now = Instant::now();
        let wall = self.last.map_or(Duration::ZERO, |t| now.duration_since(t));
        self.last = Some(now);
        self.time.frame += 1;
        self.time.delta = wall;
        self.time.elapsed += wall;
        if self
            .devtools
            .poll_command(&mut self.scene, &mut self.paused)
            .1
            == Some(self.camera)
            && let Ok(transform) = self.scene.transform(self.camera)
        {
            self.cam_pos = transform.position;
            let forward = (transform.rotation * Vec3::NEG_Z).normalize_or(Vec3::NEG_Z);
            self.pitch = forward.y.clamp(-0.99, 0.99).asin();
            self.yaw = (-forward.x).atan2(-forward.z);
        }
        let transform = self.scene.transform_mut(self.camera)?;
        transform.position = self.cam_pos;
        transform.rotation = Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(self.pitch);

        // The explicit form of `pipeline.render`, so the HUD shares the frame's encoder.
        let cpu_start = Instant::now();
        let (mut view, mut extractor) = (
            std::mem::take(&mut self.pipeline.list),
            std::mem::take(&mut self.pipeline.extractor),
        );
        view.gpu_clusters = self.pipeline.supports_gpu_cull();
        view.skip_cpu_instances = true;
        view.cluster_group = if !view.gpu_clusters && self.occlusion() {
            vela::clusters::OCCLUSION_GROUP
        } else {
            0
        };
        view.capture(&mut self.scene, self.camera, width, height)?;
        let sun = sun_from_light(Light::from_scene(&self.scene), self.pipeline.sun_radius);
        #[cfg(feature = "neural-outdoors")]
        if !self.paused
            && let Some(weather) = &mut self.weather
        {
            if self.opts.benchmark && self.time.frame == u64::from(self.opts.warmup) + 1 {
                weather.stats = weather::Stats::default();
            }
            weather.advance(&self.queue, self.cam_pos, sun, wall.as_secs_f64())?;
        }
        let settings = self.pipeline.settings;
        self.pipeline.sync_shadow_cache(&mut extractor);
        extractor.extract(&self.scene, &view, sun, &settings, width, height);
        self.pipeline.prepare(
            &self.queue,
            &view,
            &mut extractor,
            sun,
            settings,
            [width, height],
        )?;
        let cpu_ms = cpu_start.elapsed().as_secs_f64() * 1000.0;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.pipeline
            .encode(&mut encoder, target, &mut extractor, self.scene.background);
        let (dag_groups, dag_levels) = self.geometry.dag().map_or((0, 0), |d| {
            (d.groups.len() as u32, u32::from(d.max_lod) + 1)
        });
        let resident_groups = gpu::lock_scene(&self.pipeline.scene_gpu)
            .pool
            .streamer
            .latest_stats
            .resident_groups;
        let view_stats = view.stats();
        let timings = extractor.telemetry.timings;
        let work = FrameWork {
            cpu_ms: Some(cpu_ms),
            gpu_ms: timings.total_ms(),
            ..Default::default()
        };
        #[cfg(feature = "neural-outdoors")]
        let work = self
            .weather
            .as_ref()
            .map_or(work, |weather| weather.frame_work(work));
        let diagnostics = &mut self.devtools.inspector.diagnostics;
        diagnostics.record(wall, work);
        let sum = diagnostics.frames.summary();
        let occlusion_stats = extractor.telemetry.occlusion;
        let triangles = self.geometry.indices().len() / 3;
        if self.opts.hud {
            self.build_hud(
                width,
                height,
                hud::Readout {
                    stats: view_stats,
                    summary: sum,
                    timings,
                    occlusion: occlusion_stats,
                    dag_groups,
                    dag_levels,
                    resident_groups,
                    triangles,
                    ranges: view.clusters.len(),
                    cpu_ms,
                },
            )?;
            self.hud
                .render_overlay(&mut encoder, &self.device, &self.queue, target);
        } else {
            self.overlay.idle();
        }
        let stats = TerrainStats {
            scene: &self.scene,
            view: &view,
            camera: self.camera,
            time: self.time,
            paused: self.paused,
            clustered: self.clustered,
            occlusion: self.occlusion(),
            dag_groups,
            dag_levels,
            resident_groups,
            triangles,
            timings,
            occlusion_stats,
            wall_ms: wall.as_secs_f64() * 1000.0,
            cpu_ms,
        };
        self.status.clear();
        let (st, tm, occ) = (view_stats, stats.timings, stats.occlusion_stats);
        let mode_tag = if !self.clustered {
            "whole"
        } else if dag_groups > 0 {
            "dag"
        } else {
            "clusters"
        };
        let line1 = format!(
            "Terrain [{}{}] {:6.1} FPS | cpu {:4.2}ms | gpu {} (shd {} pre {}+{} pyr {} occ {} lit {})",
            mode_tag,
            if stats.occlusion { " + occ" } else { "" },
            sum.fps,
            cpu_ms,
            fmt_ms(tm.total_ms()),
            fmt_ms(tm.shadows_ms),
            fmt_ms(tm.prepass_ms),
            fmt_ms(tm.prepass_late_ms),
            fmt_ms(tm.pyramid_ms),
            fmt_ms(tm.occlusion_ms()),
            fmt_ms(tm.lighting_ms),
        );
        let skip_info = if occ.candidates > 0 {
            format!(
                "skip {}/{} (e{} l{})",
                occ.skipped, occ.candidates, occ.early_drawn, occ.late_drawn
            )
        } else {
            "skip --".into()
        };
        let dag_info = if dag_groups > 0 {
            format!(" | dag {resident_groups}/{dag_groups}g ({dag_levels}L)")
        } else {
            String::new()
        };
        let line2 = format!(
            "CPU tris {}/{} | CPU clusters {}/{} | ranges {} {}{} | cull {}",
            st.triangles,
            stats.triangles,
            st.clusters_visible,
            st.clusters,
            view.clusters.len(),
            skip_info,
            dag_info,
            vela::simd::level().name(),
        );
        let _ = write!(self.status, "{line1} | {line2}");
        #[cfg(feature = "neural-outdoors")]
        if let Some(weather) = &self.weather {
            self.status.push_str(" | ");
            self.status.push_str(weather.readout());
        }
        self.queue.submit([encoder.finish()]);
        publish_terrain_devtools(&mut self.devtools, &stats);
        (self.pipeline.list, self.pipeline.extractor) = (view, extractor);
        Ok(cpu_ms)
    }
}
pub fn fmt_ms(v: Option<f64>) -> String {
    v.map_or_else(|| "--".into(), |ms| format!("{ms:.2}ms"))
}

pub fn run_headless(opts: Options) -> Result<()> {
    let adapter = pollster::block_on(
        w::Instance::new(vela::gpu::instance_descriptor()).request_adapter(
            &w::RequestAdapterOptions {
                power_preference: w::PowerPreference::HighPerformance,
                ..Default::default()
            },
        ),
    )?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let mut demo = TerrainDemo::new(opts.clone(), &adapter, format, (WIDTH, HEIGHT))?;
    let texture = demo.device.create_texture(&w::TextureDescriptor {
        label: Some("vela terrain offscreen"),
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
    let view = texture.create_view(&Default::default());
    let frames = opts.frames.unwrap_or(120).max(20);
    if opts.benchmark || opts.micro {
        bench::run(&mut demo, &adapter.get_info(), &view)?;
    } else {
        for _ in 0..frames {
            demo.draw(&view, WIDTH, HEIGHT)?;
            let _ = demo.device.poll(w::PollType::Poll);
        }
        println!("{}", demo.status);
    }
    if let Some(path) = &opts.output {
        demo.draw(&view, WIDTH, HEIGHT)?;
        vela::devtools::readback::save_image(&demo.device, &demo.queue, &texture, path)?;
    }
    Ok(())
}
struct TerrainHost {
    demo: TerrainDemo,
    report: Instant,
    rendered: u32,
    vsync_req: Option<bool>,
}

impl TerrainHost {
    fn apply(&mut self, command: hud::Command) -> Result<()> {
        self.demo.overlay.feedback.click();
        let d = &mut self.demo;
        match command {
            hud::Command::Pause => d.paused = !d.paused,
            hud::Command::Clusters => d.set_clustered(!d.clustered)?,
            hud::Command::Occlusion => {
                let on = !d.occlusion();
                d.opts.occlusion = on;
                d.set_occlusion(on);
            }
            hud::Command::Vsync => {
                d.opts.vsync = !d.opts.vsync;
                self.vsync_req = Some(d.opts.vsync);
            }
        }
        Ok(())
    }
}

impl vela::preview::WindowHost for TerrainHost {
    fn device(&self) -> &w::Device {
        &self.demo.device
    }
    fn queue(&self) -> &w::Queue {
        &self.demo.queue
    }
    fn inspector(&mut self) -> Option<&mut vela::devtools::Inspector> {
        Some(&mut self.demo.devtools.inspector)
    }
    fn take_vsync_request(&mut self) -> Option<bool> {
        self.vsync_req.take()
    }
    fn draw(&mut self, tick: vela::preview::FrameTick<'_>) -> Result<()> {
        if let Some(command) = self.demo.overlay.command.take() {
            self.apply(command)?;
        }
        self.demo.draw(tick.target, tick.size[0], tick.size[1])?;
        self.rendered += 1;
        let done = self.demo.opts.frames == Some(self.rendered);
        if self.report.elapsed().as_secs() >= 2 || done {
            println!("{}", self.demo.status);
            self.report = Instant::now();
        }
        Ok(())
    }
    fn should_exit(&self) -> bool {
        self.demo.opts.frames == Some(self.rendered)
    }
    fn event(
        &mut self,
        events: &ActiveEventLoop,
        event: WindowEvent,
        _size: [u32; 2],
    ) -> Result<()> {
        self.demo.overlay.actions.window_event(&event);
        if let WindowEvent::KeyboardInput {
            event,
            is_synthetic: false,
            ..
        } = event
            && event.state.is_pressed()
        {
            #[cfg(feature = "neural-outdoors")]
            if !event.repeat
                && let Some(weather) = &mut self.demo.weather
                && weather.key(
                    event.physical_key,
                    &mut self.demo.pipeline,
                    &self.demo.queue,
                )
            {
                return Ok(());
            }
            let mut command = None;
            match event.logical_key {
                Key::Named(NamedKey::Escape) => events.exit(),
                Key::Named(NamedKey::ArrowLeft) => self.demo.yaw += 0.05,
                Key::Named(NamedKey::ArrowRight) => self.demo.yaw -= 0.05,
                Key::Named(NamedKey::ArrowUp) => {
                    self.demo.pitch = (self.demo.pitch + 0.04).min(1.2)
                }
                Key::Named(NamedKey::ArrowDown) => {
                    self.demo.pitch = (self.demo.pitch - 0.04).max(-1.2)
                }
                Key::Named(NamedKey::Space) if !event.repeat => command = Some(hud::Command::Pause),
                Key::Character(c) => match c.to_ascii_lowercase().as_str() {
                    "w" => self.demo.walk(6.0, 0.0),
                    "s" => self.demo.walk(-6.0, 0.0),
                    "a" => self.demo.walk(0.0, -6.0),
                    "d" => self.demo.walk(0.0, 6.0),
                    _ if event.repeat => {}
                    "c" => command = Some(hud::Command::Clusters),
                    "o" => command = Some(hud::Command::Occlusion),
                    "v" => command = Some(hud::Command::Vsync),
                    #[cfg(feature = "neural-outdoors")]
                    "n" => {
                        if let Some(other) = &mut self.demo.alternative {
                            other.swap(&mut self.demo.pipeline)?;
                        }
                    }
                    "h" => self.demo.opts.hud = !self.demo.opts.hud,
                    "r" => {
                        let next = self.demo.pipeline.settings.render_method.next();
                        self.demo.pipeline.settings.render_method = next;
                    }
                    _ => {}
                },
                _ => {}
            }
            if let Some(command) = command {
                self.apply(command)?;
            }
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    #[cfg(all(
        feature = "npu",
        feature = "neural-outdoors",
        not(target_arch = "wasm32")
    ))]
    if vela_npu::example_worker()? {
        return Ok(());
    }
    let opts = parse_args()?;
    #[cfg(feature = "neural-outdoors")]
    if let Some(path) = &opts.dump_heights {
        return weather::dump_heights(path, alpine_field::SIDE, EXTENT, ground);
    }
    #[cfg(feature = "neural-outdoors")]
    {
        opts.weather
            .validate(opts.render_method, opts.alpine.is_some())?;
        anyhow::ensure!(
            opts.weather.source.is_none() || !opts.benchmark || opts.single,
            "weather benchmarks require --single"
        );
    }
    if opts.headless {
        return run_headless(opts);
    }
    let title = "Vela · Terrain Clusters & GPU Hi-Z Occlusion | WASD/Arrows | C: clusters | O: occlusion | V: VSync | Space: pause";
    #[cfg(feature = "neural-outdoors")]
    let title = if opts.weather.source.is_some() {
        weather::TERRAIN_TITLE
    } else {
        title
    };
    let cfg = vela::preview::WindowConfig {
        title: title.into(),
        size: [WIDTH, HEIGHT],
        vsync: opts.vsync,
        frames: opts.frames,
        ..Default::default()
    };
    vela::preview::run_window_with(cfg, move |adapter, format, size| {
        Ok(TerrainHost {
            demo: TerrainDemo::new(opts, adapter, format, (size[0], size[1]))?,
            report: Instant::now(),
            rendered: 0,
            vsync_req: None,
        })
    })
}
