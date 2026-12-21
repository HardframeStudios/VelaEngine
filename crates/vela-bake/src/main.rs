use anyhow::{Context, Result, bail, ensure};
use std::{path::PathBuf, time::Instant};
use vela::asset::{Asset, Profile, Slot};
use vela_bake::{Bake, BakeEffort, BakeOptions, LightUnits};

const USAGE: &str = "usage: vela-bake INPUT [OUTPUT.vela|OUTPUT.vanim|OUTPUT.vaud] \
[--profile bc|astc|etc2] [--effort fast|default|slow] \
[--max-texture-size N] [--max-base N] [--max-normal N] [--max-orm N] [--max-emissive N] \
[--light-units compat|photometric] [--strip-tangents] [--fold-constants] [--preserve-orm-height] [--toksvig F] \
[--scene-sidecar FILE.json] [--dag|--virtualize] [--dag-quality] [--compress-bc1] [--buckets N] [--linear] [--slot base|normal|orm|emissive] \
[--base-color FILE] [--environment FILE] [--size N] [--samples N] [--report FILE.json] [--benchmark]";

pub fn measure<T>(label: &str, mut run: impl FnMut() -> Result<T>) -> Result<[f64; 2]> {
    for _ in 0..5 {
        let _ = std::hint::black_box(run()?);
    }
    let mut times = Vec::with_capacity(64);
    for _ in 0..64 {
        let start = Instant::now();
        let _ = std::hint::black_box(run()?);
        times.push(start.elapsed().as_nanos() as f64);
    }
    times.sort_by(f64::total_cmp);
    let [p50, p95] = [times[times.len() / 2], times[times.len() * 95 / 100]];
    println!("{label}: p50 {:.2} us, p95 {:.2} us", p50 / 1e3, p95 / 1e3);
    Ok([p50, p95])
}

fn parse_slot(s: &str) -> Result<Slot> {
    match s {
        "base" => Ok(Slot::Base),
        "normal" => Ok(Slot::Normal),
        "orm" => Ok(Slot::Orm),
        "emissive" => Ok(Slot::Emissive),
        _ => bail!("expected base, normal, orm or emissive"),
    }
}

pub fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut input, mut output) = (None, None);
    let mut opts = BakeOptions::default();
    let mut benchmark = false;
    #[cfg(feature = "audio")]
    let mut audio_rate = None;
    #[cfg(feature = "png")]
    let mut base = None;
    #[cfg(feature = "hdr")]
    let mut environment = None;
    #[cfg(feature = "devtools")]
    let mut report = None;
    while let Some(arg) = args.next() {
        let mut value = || {
            args.next()
                .with_context(|| format!("missing value for {arg}"))
        };
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                #[cfg(feature = "audio")]
                println!(
                    "vela-bake INPUT.wav OUTPUT.vaud [--audio-rate HZ] (also accepts enabled music codecs)"
                );
                return Ok(());
            }
            "-o" | "--output" => output = Some(PathBuf::from(value()?)),
            "--profile" => {
                opts.profile = match value()?.as_str() {
                    "astc" => Profile::Astc,
                    "etc2" => Profile::Etc2,
                    "bc" => Profile::Bc,
                    _ => bail!("expected bc, astc or etc2"),
                }
            }
            "--effort" => {
                opts.effort = match value()?.as_str() {
                    "fast" => BakeEffort::Fast,
                    "default" => BakeEffort::Default,
                    "slow" => BakeEffort::Slow,
                    _ => bail!("expected fast, default or slow"),
                }
            }
            "--light-units" => {
                opts.light_units = match value()?.as_str() {
                    "compat" | "radiometric" => LightUnits::Compat,
                    "spec" | "photometric" => LightUnits::Photometric,
                    _ => bail!("expected compat or photometric"),
                }
            }
            "--max-texture-size" | "--max-size" => opts.max_texture_size = value()?.parse()?,
            "--max-base" => opts.max_slot_size[0] = value()?.parse()?,
            "--max-normal" => opts.max_slot_size[1] = value()?.parse()?,
            "--max-orm" => opts.max_slot_size[2] = value()?.parse()?,
            "--max-emissive" => opts.max_slot_size[3] = value()?.parse()?,
            "--strip-tangents" => opts.strip_tangents = true,
            "--fold-constants" => opts.fold_constant_maps = true,
            "--preserve-orm-height" => opts.preserve_orm_height = true,
            "--toksvig" => opts.toksvig_strength = value()?.parse::<f32>()?.max(0.0),
            "--scene-sidecar" => opts.scene_sidecar = Some(PathBuf::from(value()?)),
            "--linear" => opts.linear = true,
            "--dag" | "--virtualize" => opts.build_dag = true,
            "--dag-quality" => {
                opts.build_dag = true;
                opts.dag_quality = true;
            }
            "--compress-bc1" => opts.compress_bc1 = true,
            "--buckets" => opts.max_buckets = value()?.parse()?,
            "--slot" => opts.slot = Some(parse_slot(&value()?)?),
            "--size" => opts.env_size = value()?.parse()?,
            "--samples" => opts.env_samples = value()?.parse()?,
            "--benchmark" => benchmark = true,
            #[cfg(feature = "audio")]
            "--audio-rate" => audio_rate = Some(value()?.parse::<u32>()?),
            #[cfg(feature = "png")]
            "--base-color" => base = Some(PathBuf::from(value()?)),
            #[cfg(feature = "hdr")]
            "--environment" => environment = Some(PathBuf::from(value()?)),
            #[cfg(feature = "devtools")]
            "--report" => report = Some(PathBuf::from(value()?)),
            _ if arg.starts_with('-') => bail!("unknown or disabled option {arg}\n{USAGE}"),
            _ if input.is_none() => input = Some(PathBuf::from(arg)),
            _ if output.is_none() => output = Some(PathBuf::from(arg)),
            _ => bail!("{USAGE}"),
        }
    }
    let input = input.context(USAGE)?;
    let output = output.unwrap_or_else(|| input.with_extension("vela"));
    #[cfg(feature = "audio")]
    if output
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("vaud"))
    {
        let clip = vela::audio::decode::Decoder::open(&input)?.clip()?;
        let clip = match audio_rate {
            Some(rate) => clip.resampled(rate)?,
            None => clip,
        };
        let mut writer = std::io::BufWriter::new(std::fs::File::create(&output)?);
        clip.write(&mut writer)?;
        std::io::Write::flush(&mut writer)?;
        println!(
            "{}: {} stereo frames at {} Hz",
            output.display(),
            clip.frames.len(),
            clip.rate
        );
        return Ok(());
    }
    #[cfg(feature = "audio")]
    ensure!(audio_rate.is_none(), "--audio-rate requires .vaud output");
    #[cfg(feature = "animation")]
    if output
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("vanim"))
    {
        let asset = vela_bake::animation::import(&std::fs::read(&input)?, input.parent())?;
        let mut writer = std::io::BufWriter::new(std::fs::File::create(&output)?);
        asset.write(&mut writer)?;
        std::io::Write::flush(&mut writer)?;
        println!(
            "{}: {} joints, {} clips, {} primitives",
            output.display(),
            asset.skeleton.joints.len(),
            asset.clips.len(),
            asset.meshes.len()
        );
        return Ok(());
    }
    ensure!(
        output
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("vela")),
        "expected .vela output"
    );
    let start = Instant::now();
    #[cfg(any(feature = "png", feature = "hdr"))]
    let mut bake =
        Bake::open_with_options(&input, &opts).with_context(|| input.display().to_string())?;
    #[cfg(not(any(feature = "png", feature = "hdr")))]
    let bake =
        Bake::open_with_options(&input, &opts).with_context(|| input.display().to_string())?;
    #[cfg(feature = "png")]
    if let Some(path) = base {
        bake.set_slot_map(Slot::Base, &path, &opts)?;
    }
    #[cfg(feature = "hdr")]
    if let Some(path) = environment {
        bake.environment_with_effort(&path, opts.env_size, opts.env_samples, opts.effort)?;
    }
    let texture_bytes: usize = bake.textures.iter().flatten().map(|t| t.bytes.len()).sum();
    #[cfg(feature = "devtools")]
    let bucket_rows: Vec<vela_devtools::serde_json::Value> = bake
        .textures
        .iter()
        .enumerate()
        .filter_map(|(binding, tex)| {
            let t = tex.as_ref()?;
            let semantic = Slot::semantic(binding)?;
            let bucket = binding / 5;
            let name = match semantic {
                Slot::Base => "base",
                Slot::Normal => "normal",
                Slot::Orm => "orm",
                Slot::Emissive => "emissive",
                Slot::Environment => "environment",
            };
            Some(vela_devtools::serde_json::json!({
                "slot": name,
                "bucket": bucket,
                "width": t.header.width,
                "height": t.header.height,
                "layers": t.header.layers,
                "mips": t.header.mip_count(),
                "bytes": t.bytes.len(),
                "upscale_waste_bytes": t.upscale_waste_bytes,
            }))
        })
        .collect();
    let mut bytes = Vec::with_capacity(size_of::<vela::asset::Header>());
    let asset = bake.write(&mut bytes)?;
    let elapsed = start.elapsed().as_secs_f64() * 1000.;
    let triangles: u64 = asset
        .geometries
        .iter()
        .map(|g| (g.indices().len() / 3) as u64)
        .sum();
    let meshlets: usize = asset
        .geometries
        .iter()
        .filter_map(|g| g.clusters())
        .map(|c| c.len())
        .sum();
    let materials = asset.materials.len();
    let arrays = asset.images.iter().flatten().count();
    let objects = asset.nodes.len();
    drop(asset);
    drop(bake);
    let geometry_bytes = bytes.len().saturating_sub(texture_bytes);
    std::fs::write(&output, &bytes)?;
    println!(
        "{}: {} bytes (geom {}, tex {}), {objects} nodes, {triangles} triangles, {meshlets} meshlets, {materials} materials, {arrays} texture arrays, {elapsed:.2} ms",
        output.display(),
        bytes.len(),
        geometry_bytes,
        texture_bytes
    );
    let mut timings = Vec::with_capacity(4);
    if benchmark {
        timings.push((
            "native_read_ns",
            measure("Native read", || {
                Ok(Asset::read(std::hint::black_box(&bytes))?)
            })?,
        ));
        #[cfg(feature = "async-asset")]
        {
            let loader = vela::asset::loader::AssetLoader::default();
            let handle = loader.request(&output)?;
            handle.wait().as_ref().map_err(|e| anyhow::anyhow!("{e}"))?;
            timings.push((
                "warm_request_ns",
                measure("Cached asset request", || {
                    Ok(loader.request(std::hint::black_box(&output))?)
                })?,
            ));
            timings.push((
                "fingerprint_ns",
                measure("Content fingerprint", || {
                    Ok(vela::asset::cache::fingerprint(std::hint::black_box(
                        &bytes,
                    )))
                })?,
            ));
        }
        #[cfg(feature = "obj")]
        if input
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("obj"))
        {
            let source = std::fs::read(&input)?;
            timings.push((
                "obj_decode_ns",
                measure("OBJ decode (no meshlet build)", || {
                    Bake::obj(std::hint::black_box(&source))
                })?,
            ));
        }
    }
    #[cfg(feature = "devtools")]
    {
        use vela_devtools::{Frame, Sample, serde_json};
        let mut frame = Frame {
            sample: Sample {
                wall_ms: elapsed,
                objects,
                triangles,
                stream_bytes: bytes.len(),
                geometry_bytes,
                ..Sample::default()
            },
            ..Frame::default()
        };
        frame
            .metric("meshlets", meshlets)
            .metric("materials", materials)
            .metric("texture_arrays", arrays)
            .metric("geometry_bytes", geometry_bytes)
            .metric("texture_bytes", texture_bytes)
            .metric("texture_buckets", serde_json::Value::Array(bucket_rows));
        for (name, [p50, p95]) in timings {
            frame.metric(name, serde_json::json!({"p50":p50,"p95":p95}));
        }
        if let Some(path) = report {
            ensure!(
                path.extension().is_some_and(|e| e == "json"),
                "expected .json report"
            );
            std::fs::write(path, serde_json::to_vec_pretty(&frame)?)?;
        }
    }
    Ok(())
}
