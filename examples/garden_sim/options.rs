//! Command line and scene defaults for the garden.
use super::*;
use anyhow::Context;

#[derive(Clone, Debug)]
pub struct Options {
    pub scale: usize,
    #[cfg(feature = "npu")]
    pub neural_lighting: Option<vela::onnx::Target>,
    #[cfg(feature = "neural-outdoors")]
    pub weather: weather::Options,
    /// Trade the dynamic CSM shaft pass for the transport graph's canopy proxy.
    #[cfg(feature = "neural-outdoors")]
    pub replace_shafts: bool,
    #[cfg(feature = "neural-outdoors")]
    pub dump_heights: Option<String>,
    #[cfg(feature = "neural-outdoors")]
    pub canopy: Option<String>,
    #[cfg(feature = "neural-outdoors")]
    pub exposure: Option<exposure::Source>,
    #[cfg(feature = "neural-outdoors")]
    pub ambient: outdoor_fields::Ambient,
    #[cfg(feature = "neural-outdoors")]
    pub clouds: Option<String>,
    #[cfg(feature = "neural-outdoors")]
    pub dump_crowns: Option<String>,
    #[cfg(feature = "neural-outdoors")]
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
            #[cfg(feature = "neural-outdoors")]
            canopy: None,
            #[cfg(feature = "neural-outdoors")]
            weather: weather::Options::default(),
            #[cfg(feature = "neural-outdoors")]
            replace_shafts: false,
            #[cfg(feature = "neural-outdoors")]
            dump_heights: None,
            #[cfg(feature = "neural-outdoors")]
            exposure: None,
            #[cfg(feature = "neural-outdoors")]
            ambient: outdoor_fields::Ambient::Screen,
            #[cfg(feature = "neural-outdoors")]
            clouds: None,
            #[cfg(feature = "neural-outdoors")]
            dump_crowns: None,
            #[cfg(feature = "neural-outdoors")]
            dump_occluders: None,
            lights: if cfg!(feature = "showcase") { 512 } else { 0 },
            cascades: 4,
            shadow_size: 2048,
            warmup: 30,
            clustered: true,
            show_clusters: false,
            cluster_triangles: vela::clusters::CLUSTER_TRIANGLES,
            stream_budget_kb: 4096,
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
            vsync: false,
            maximized: false,
            render_height: None,
            hud: true,
            headless: false,
            benchmark: false,
            software: false,
            frozen: false,
            sun_move: false,
            camera_move: false,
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
    #[cfg(all(
        feature = "npu",
        feature = "neural-outdoors",
        not(target_arch = "wasm32")
    ))]
    let mut auto_weather = true;
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            #[cfg(all(
                feature = "npu",
                feature = "neural-outdoors",
                not(target_arch = "wasm32")
            ))]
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
            #[cfg(feature = "neural-outdoors")]
            "--canopy" => o.canopy = Some(it.next().context("--canopy requires a field")?),
            #[cfg(feature = "neural-outdoors")]
            "--replace-shafts" => o.replace_shafts = true,
            #[cfg(feature = "neural-outdoors")]
            "--weather" | "--weather-live" | "--weather-off" | "--weather-hz"
            | "--weather-field-hz" => o
                .weather
                .parse(&arg, it.next().context("weather option needs a value")?)?,
            #[cfg(feature = "neural-outdoors")]
            "--dump-heights" => {
                o.dump_heights = Some(it.next().context("--dump-heights needs a file")?)
            }
            #[cfg(feature = "neural-outdoors")]
            "--dump-occluders" => {
                o.dump_occluders = Some(it.next().context("--dump-occluders needs a file")?)
            }
            #[cfg(feature = "neural-outdoors")]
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
            #[cfg(feature = "neural-outdoors")]
            "--replace-gtao" | "--no-gtao" => o.ambient.select(&arg)?,
            #[cfg(feature = "neural-outdoors")]
            "--clouds" => o.clouds = Some(it.next().context("--clouds requires a field")?),
            #[cfg(feature = "neural-outdoors")]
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
    #[cfg(all(
        feature = "npu",
        feature = "neural-outdoors",
        not(target_arch = "wasm32")
    ))]
    if auto_weather
        && !o.headless
        && !o.software
        && o.shader_mode == shader_bench::ShaderMode::Lighting
        && o.neural_lighting.is_none()
        && o.canopy.is_none()
        && o.clouds.is_none()
        && o.exposure.is_none()
        && !o.replace_shafts
        && o.ambient != outdoor_fields::Ambient::Replace
        && o.weather.auto(&mut o.render_method)
    {
        if !std::env::args_os().any(|arg| arg == "--altitude") {
            o.altitude = 0.;
        }
        o.render_height
            .get_or_insert(resolution::RenderHeight::Auto);
    }
    #[cfg(feature = "neural-outdoors")]
    {
        o.weather.ambient =
            o.weather.source.is_some() && o.ambient == outdoor_fields::Ambient::Replace;
    }
    #[cfg(feature = "npu")]
    if o.neural_lighting.is_some() {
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
        #[cfg(feature = "neural-outdoors")]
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
