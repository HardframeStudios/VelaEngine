//! Command line and scene defaults for the garden.
use super::*;
use anyhow::Context;

pub struct Options {
    pub scale: usize,
    #[cfg(feature = "npu")]
    pub neural_lighting: Option<vela::onnx::Target>,
    #[cfg(feature = "npu")]
    pub neural_plugins: Vec<(String, String)>,
    pub weather: weather::Options,
    /// Trade the dynamic CSM shaft pass for the transport graph's canopy proxy.
    pub replace_shafts: bool,
    pub dump_heights: Option<String>,
    pub canopy: Option<String>,
    pub exposure: Option<exposure::Source>,
    pub ambient: outdoor_fields::Ambient,
    pub clouds: Option<String>,
    pub dump_crowns: Option<String>,
    pub dump_occluders: Option<String>,
    pub lights: usize,
    pub cascades: usize,
    pub shadow_size: u32,
    pub warmup: u32,
    pub clustered: bool,
    pub show_clusters: bool,
    pub cluster_triangles: u32,
    /// Per-frame DAG refinement budget. Zero selects eager upload for A/B runs.
    pub stream_budget_kb: u64,
    pub lod_pixels: f32,
    pub lod_fade: f32,
    pub stream_cap_mb: u64,
    pub clustered_shadows: bool,
    pub receiver_culling: bool,
    pub shadows: bool,
    pub edge_aa: bool,
    pub occlusion: bool,
    pub retained_table: bool,
    pub single: bool,
    pub micro: bool,
    pub save: bool,
    pub vsync: bool,
    pub maximized: bool,
    pub render_height: Option<resolution::RenderHeight>,
    pub hud: bool,
    pub headless: bool,
    pub benchmark: bool,
    pub software: bool,
    pub frozen: bool,
    pub sun_move: bool,
    pub camera_move: bool,
    pub shadow_trace: bool,
    pub shadow_fill_budget: u8,
    pub start: Vec3,
    pub altitude: f32,
    pub frames: Option<u32>,
    pub output: Option<String>,
    pub json: Option<String>,
    pub compare: Option<String>,
    pub port: Option<u16>,
    pub shader_mode: shader_bench::ShaderMode,
    pub render_method: vela::lighting::RenderMethod,
    pub hybrid_quality: vela::lighting::HybridQuality,
    pub msaa_samples: u32,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            scale: 2,
            #[cfg(feature = "npu")]
            neural_lighting: None,
            #[cfg(feature = "npu")]
            neural_plugins: Vec::default(),
            canopy: None,
            weather: weather::Options::default(),
            replace_shafts: false,
            dump_heights: None,
            exposure: None,
            ambient: outdoor_fields::Ambient::Screen,
            clouds: None,
            dump_crowns: None,
            dump_occluders: None,
            lights: if cfg!(feature = "showcase") { 512 } else { 0 },
            cascades: 4,
            shadow_size: 2048,
            warmup: 30,
            clustered: true,
            show_clusters: false,
            cluster_triangles: vela::clusters::CLUSTER_TRIANGLES,
            stream_budget_kb: 4096,
            lod_pixels: Camera::default().lod_pixels,
            lod_fade: vela::view::lod::DEFAULT_FADE,
            stream_cap_mb: 96,
            clustered_shadows: true,
            receiver_culling: true,
            shadows: true,
            edge_aa: true,
            occlusion: true,
            retained_table: true,
            single: false,
            micro: false,
            save: false,
            vsync: vela::gpu::DEFAULT_VSYNC,
            maximized: false,
            render_height: None,
            hud: true,
            headless: false,
            benchmark: false,
            software: false,
            frozen: false,
            sun_move: false,
            camera_move: false,
            shadow_trace: false,
            shadow_fill_budget: 0,
            start: world::START,
            altitude: 36.,
            frames: None,
            output: None,
            json: None,
            compare: None,
            port: None,
            shader_mode: shader_bench::ShaderMode::Lighting,
            render_method: vela::lighting::RenderMethod::default(),
            hybrid_quality: vela::lighting::HybridQuality::default(),
            msaa_samples: 1,
        }
    }
}

pub fn parse_args() -> Result<Options> {
    let mut o = Options::default();
    #[cfg(all(feature = "npu", not(target_arch = "wasm32")))]
    let mut auto_weather = true;
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            #[cfg(all(feature = "npu", not(target_arch = "wasm32")))]
            "--no-npu" => auto_weather = false,
            #[cfg(feature = "npu")]
            "--froxels" => {
                o.neural_lighting = Some(
                    it.next()
                        .context("--froxels needs auto|npu|cpu|gpu")?
                        .parse()?,
                );
            }
            #[cfg(not(feature = "npu"))]
            "--froxels" => anyhow::bail!("build with --features npu"),
            "--canopy" => o.canopy = Some(it.next().context("--canopy requires a field")?),
            "--replace-shafts" => o.replace_shafts = true,
            "--weather" | "--weather-live" | "--weather-off" | "--weather-hz"
            | "--weather-field-hz" | "--plugin" => o
                .weather
                .parse(&arg, it.next().context("weather option needs a value")?)?,
            "--dump-heights" => {
                o.dump_heights = Some(it.next().context("--dump-heights needs a file")?)
            }
            "--dump-occluders" => {
                o.dump_occluders = Some(it.next().context("--dump-occluders needs a file")?)
            }
            "--sci" | "--sci-sync" | "--sci-gpu" | "--sci-lut" => {
                anyhow::ensure!(o.exposure.is_none(), "select only one SCI source");
                let path = it
                    .next()
                    .context("SCI requires a trusted request or kernels")?;
                o.exposure = Some(if arg == "--sci-gpu" {
                    exposure::Source::Device(path)
                } else if arg == "--sci-lut" {
                    exposure::Source::Table(path)
                } else {
                    exposure::Source::Stream {
                        request: path,
                        sync: arg == "--sci-sync",
                    }
                });
            }
            "--replace-gtao" | "--no-gtao" => o.ambient.select(&arg)?,
            "--clouds" => o.clouds = Some(it.next().context("--clouds requires a field")?),
            "--dump-crowns" => {
                o.dump_crowns = Some(it.next().context("--dump-crowns requires a file")?)
            }
            "--scale" => {
                o.scale = it
                    .next()
                    .context("--scale requires 0|1|2")?
                    .parse::<usize>()?
                    .min(2)
            }
            "--lights" => {
                o.lights = it
                    .next()
                    .context("--lights requires count")?
                    .parse::<usize>()?
                    .clamp(0, 4096)
            }
            "--cascades" => {
                o.cascades = it
                    .next()
                    .context("--cascades requires 1..4")?
                    .parse::<usize>()?
                    .clamp(1, 4)
            }
            "--shadow-size" => {
                o.shadow_size = it
                    .next()
                    .context("--shadow-size requires texels")?
                    .parse::<u32>()?
                    .clamp(256, 4096)
            }
            "--lod-pixels" => {
                o.lod_pixels = it
                    .next()
                    .context("--lod-pixels requires a pixel budget")?
                    .parse()?;
                anyhow::ensure!(
                    o.lod_pixels.is_finite() && o.lod_pixels >= 0.,
                    "--lod-pixels requires a finite non-negative value (0 = original meshes)"
                );
            }
            "--lod-fade" => {
                o.lod_fade = it.next().context("--lod-fade requires 0..0.5")?.parse()?;
                anyhow::ensure!(
                    (0.0..=0.5).contains(&o.lod_fade),
                    "--lod-fade requires 0..0.5"
                );
            }
            "--stream-budget-kb" => {
                o.stream_budget_kb = it
                    .next()
                    .context("--stream-budget-kb requires KiB")?
                    .parse()?;
            }
            "--stream-cap-mb" => {
                o.stream_cap_mb = it
                    .next()
                    .context("--stream-cap-mb requires MiB")?
                    .parse::<u64>()?
                    .max(1);
            }
            "--frames" => o.frames = Some(it.next().context("--frames requires count")?.parse()?),
            "--warmup" => o.warmup = it.next().context("--warmup requires count")?.parse()?,
            "--cluster" => {
                o.cluster_triangles = it
                    .next()
                    .context("--cluster requires triangle count")?
                    .parse::<u32>()?
                    .max(1)
            }
            "--output" => o.output = Some(it.next().context("--output requires path")?),
            "--json" => o.json = Some(it.next().context("--json requires path")?),
            "--compare" => o.compare = Some(it.next().context("--compare requires path")?),
            "--port" => o.port = Some(it.next().context("--port requires port")?.parse()?),
            "--method" => {
                let raw = it.next().context("--method requires a render method key")?;
                o.render_method = vela::lighting::RenderMethod::from_key(&raw)
                    .ok_or_else(|| anyhow::anyhow!("unknown render method `{raw}`"))?;
            }
            "--hybrid-quality" => {
                let raw = it
                    .next()
                    .context("--hybrid-quality requires exact|balanced|performance")?;
                o.hybrid_quality = match raw.to_ascii_lowercase().as_str() {
                    "exact" => vela::lighting::HybridQuality::Exact,
                    "balanced" => vela::lighting::HybridQuality::Balanced,
                    "performance" | "perf" => vela::lighting::HybridQuality::Performance,
                    _ => anyhow::bail!("unknown --hybrid-quality `{raw}`"),
                };
            }
            "--msaa" => o.msaa_samples = it.next().context("--msaa requires 1 or 4")?.parse()?,
            "--show-clusters" => o.show_clusters = true,
            "--clusters" | "--virtual-dag" => o.clustered = true,
            "--no-clusters" | "--whole" => o.clustered = false,
            "--clustered-shadows" => o.clustered_shadows = true,
            "--no-clustered-shadows" => o.clustered_shadows = false,
            "--no-receiver-culling" => o.receiver_culling = false,
            "--shadows" => o.shadows = true,
            "--no-shadows" => o.shadows = false,
            "--no-aa" => o.edge_aa = false,
            "--occlusion" => o.occlusion = true,
            "--no-occlusion" => o.occlusion = false,
            "--retained-table" => o.retained_table = true,
            "--no-retained-table" => o.retained_table = false,
            "--single" => o.single = true,
            "--save" => o.save = true,
            "--micro" => {
                o.micro = true;
                o.headless = true;
            }
            "--headless" => o.headless = true,
            "--benchmark" => {
                o.benchmark = true;
                o.headless = true;
            }
            "--software" => o.software = true,
            "--vsync" => o.vsync = true,
            "--no-vsync" => o.vsync = false,
            "--maximized" => o.maximized = true,
            "--render-height" => {
                let raw = it
                    .next()
                    .context("--render-height needs native, auto or a height")?;
                o.render_height = Some(match raw.as_str() {
                    "native" => resolution::RenderHeight::Native,
                    "auto" => resolution::RenderHeight::Auto,
                    _ => resolution::RenderHeight::Limit(
                        raw.parse()
                            .context("--render-height needs native, auto or a positive integer")?,
                    ),
                });
            }
            "--no-hud" => o.hud = false,
            "--frozen" => o.frozen = true,
            "--sun-move" => o.sun_move = true,
            "--camera-move" => o.camera_move = true,
            "--shadow-trace" => o.shadow_trace = true,
            "--shadow-fill-budget" => {
                o.shadow_fill_budget = it
                    .next()
                    .context("--shadow-fill-budget requires a page count")?
                    .parse()?;
                anyhow::ensure!(
                    usize::from(o.shadow_fill_budget) <= vela::lighting::csm::MAX_CASCADES,
                    "--shadow-fill-budget requires 0..4 (0 = unlimited)"
                );
            }
            "--position" => {
                let x: f32 = it.next().context("--position needs X Z")?.parse()?;
                let z: f32 = it.next().context("--position needs X Z")?.parse()?;
                anyhow::ensure!(
                    x.abs() <= world::HORIZON && z.abs() <= world::HORIZON,
                    "--position needs finite X Z within the horizon"
                );
                o.start = Vec3::new(x, world::height(x, z) + world::START.y, z);
            }
            "--altitude" => {
                o.altitude = it.next().context("--altitude requires metres")?.parse()?;
                anyhow::ensure!(
                    (0.0..=36.0).contains(&o.altitude),
                    "--altitude requires 0..36"
                );
            }
            "--shader-mode" => {
                let raw = it
                    .next()
                    .context("--shader-mode requires lighting|glsl|tsl")?;
                o.shader_mode = shader_bench::ShaderMode::parse(&raw)?;
            }
            other => anyhow::bail!("unknown option: {other}"),
        }
    }
    // Keep the reference and headless budget unchanged. Only interactive
    // mobile views opt into the measured 2px geometry budget by default.
    if cfg!(any(target_os = "android", target_os = "ios"))
        && !o.headless
        && !std::env::args_os().any(|arg| arg == "--lod-pixels")
    {
        o.lod_pixels = 2.;
    }
    #[cfg(all(feature = "npu", not(target_arch = "wasm32")))]
    if auto_weather
        && o.dump_heights.is_none()
        && o.dump_occluders.is_none()
        && o.dump_crowns.is_none()
        && !o.headless
        && !o.software
        && o.shader_mode == shader_bench::ShaderMode::Lighting
        && o.neural_lighting.is_none()
        && o.canopy.is_none()
        && o.clouds.is_none()
        && o.exposure.is_none()
        && !o.replace_shafts
        && o.ambient != outdoor_fields::Ambient::Replace
        && o.weather.auto(&mut o.render_method, o.scale as u32)
    {
        if !std::env::args_os().any(|arg| arg == "--altitude") {
            o.altitude = 0.;
        }
        o.render_height
            .get_or_insert(resolution::RenderHeight::Auto);
    }
    anyhow::ensure!(
        !o.shadow_trace || (o.benchmark && o.json.is_some()),
        "--shadow-trace requires --benchmark --json FILE"
    );
    o.weather.ambient = o.weather.source.is_some() && o.ambient == outdoor_fields::Ambient::Replace;
    #[cfg(feature = "npu")]
    if o.neural_lighting.is_some() {
        o.neural_plugins = std::mem::take(&mut o.weather.plugins);
        if !o.headless {
            o.render_height
                .get_or_insert(resolution::RenderHeight::Auto);
        }
        anyhow::ensure!(
            !o.software
                && !o.benchmark
                && !o.micro
                && o.shader_mode == shader_bench::ShaderMode::Lighting
                && o.render_method.uses_hdr_pipeline(),
            "use the HDR lighting window or --headless for neural lighting"
        );
        anyhow::ensure!(
            o.weather.source.is_none(),
            "choose built-in --froxels or the outdoor --weather experiment"
        );
    }
    anyhow::ensure!(
        !(o.maximized && (o.headless || o.software)),
        "--maximized needs a GPU window"
    );
    anyhow::ensure!(
        !o.headless || !matches!(o.render_height, Some(resolution::RenderHeight::Auto)),
        "--render-height auto needs a GPU window"
    );
    anyhow::ensure!(
        o.render_height.is_none()
            || (!o.software
                && !o.benchmark
                && !o.micro
                && o.shader_mode == shader_bench::ShaderMode::Lighting),
        "--render-height needs GPU lighting outside benchmark mode"
    );
    Ok(o)
}
