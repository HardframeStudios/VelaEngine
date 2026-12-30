use anyhow::{Context, Result, bail, ensure};
use std::{path::PathBuf, time::Instant};
use vela::asset::{Asset, Profile, Slot};
use vela_bake::{Bake, BakeEffort, BakeOptions, LightUnits, Warning};

const USAGE: &str = "usage: vela-bake INPUT [OUTPUT.vela|OUTPUT.vanim|OUTPUT.vaud|DIR] [-o|--output PATH] \
(output format auto-detected from extension: .vela scene/mesh, .vanim animation, .vaud audio, .ktx2 one texture) \
[--profile bc|astc|etc2|plain] [--effort fast|default|slow] \
[--max-texture-size N] [--max-base N] [--max-normal N] [--max-orm N] [--max-emissive N] \
[--role color|data|normal|light] [--light-range F] [--flip-y] [--zstd] \
[--light-units compat|photometric] [--strip-tangents] [--fold-constants] [--preserve-orm-height] [--toksvig F] \
[--scene-sidecar FILE.json] [--strict] [--dag|--virtualize] [--dag-quality] [--compress-bc1] [--compress-geometry] [--volume] [--buckets N] [--linear] [--slot base|normal|orm|emissive] \
[--audio-rate HZ] [--audio-codec i16|qoa|f32|v1] [--audio-channels auto|mono|stereo] \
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

pub fn print_warnings(warnings: &[Warning]) {
    for warning in warnings {
        eprintln!("warning: {warning}");
    }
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

#[cfg(feature = "ktx2")]
pub fn parse_role(s: &str) -> Result<vela_bake::ktx2::TextureRole> {
    use vela_bake::ktx2::TextureRole;
    Ok(match s {
        "color" => TextureRole::Color,
        "data" => TextureRole::Data,
        "normal" => TextureRole::Normal,
        "light" => TextureRole::Light,
        _ => bail!("expected color, data, normal or light"),
    })
}

#[cfg(feature = "ktx2")]
pub fn bake_texture(
    input: &std::path::Path,
    output: &std::path::Path,
    opts: &vela_bake::ktx2::Ktx2Options,
    compression: vela_bake::ktx2::LevelCompression,
) -> Result<()> {
    let start = Instant::now();
    let texture =
        vela_bake::ktx2::open(input, opts).with_context(|| input.display().to_string())?;
    let bytes = texture.write(compression)?;
    std::fs::write(output, &bytes)?;
    let layout = texture.layout;
    print!(
        "{}: {:?} {}x{}x{}, {} levels, {} bytes, {} on the GPU, {:.2} ms",
        output.display(),
        layout.format,
        layout.size.width,
        layout.size.height,
        layout.size.depth_or_array_layers,
        layout.mip_count,
        bytes.len(),
        texture.bytes.len(),
        start.elapsed().as_secs_f64() * 1000.
    );
    match texture.light_range {
        Some(range) => println!(", light = {range} * texel^2"),
        None => println!(),
    }
    Ok(())
}

#[cfg(feature = "audio")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioCodecArg {
    V1,
    F32,
    I16,
    Qoa,
}

#[cfg(feature = "audio")]
pub fn is_audio_input(path: &std::path::Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    match ext.to_ascii_lowercase().as_str() {
        "wav" => true,
        #[cfg(feature = "vorbis")]
        "ogg" => true,
        #[cfg(feature = "opus")]
        "opus" => true,
        #[cfg(feature = "flac")]
        "flac" => true,
        _ => false,
    }
}

#[cfg(feature = "audio")]
pub fn bake_audio_file(
    input: &std::path::Path,
    output: &std::path::Path,
    audio_rate: Option<u32>,
    codec: AudioCodecArg,
    channels: vela::audio::archive::VaudChannels,
) -> Result<(u64, u64, usize, u32)> {
    use vela::audio::archive::{VaudEncoding, VaudOptions};
    let in_bytes = std::fs::metadata(input)?.len();
    let clip = vela::audio::decode::Decoder::open(input)?.clip()?;
    let clip = match audio_rate {
        Some(rate) => clip.resampled(rate)?,
        None => clip,
    };
    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut writer = std::io::BufWriter::new(std::fs::File::create(output)?);
    match codec {
        AudioCodecArg::V1 => clip.write(&mut writer)?,
        AudioCodecArg::F32 => clip.write_v2(
            &mut writer,
            VaudOptions {
                encoding: VaudEncoding::F32,
                channels,
            },
        )?,
        AudioCodecArg::I16 => clip.write_v2(
            &mut writer,
            VaudOptions {
                encoding: VaudEncoding::I16,
                channels,
            },
        )?,
        AudioCodecArg::Qoa => clip.write_v2(
            &mut writer,
            VaudOptions {
                encoding: VaudEncoding::Qoa,
                channels,
            },
        )?,
    }
    std::io::Write::flush(&mut writer)?;
    let out_bytes = std::fs::metadata(output)?.len();
    Ok((in_bytes, out_bytes, clip.frames.len(), clip.rate))
}

#[cfg(feature = "audio")]
pub fn collect_audio_inputs(dir: &std::path::Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            collect_audio_inputs(&path, out)?;
        } else if is_audio_input(&path) {
            out.push(path);
        }
    }
    Ok(())
}

pub fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut input, mut output) = (None, None);
    let mut opts = BakeOptions::default();
    let mut benchmark = false;
    #[cfg(feature = "ktx2")]
    let mut texture = vela_bake::ktx2::Ktx2Options::default();
    #[cfg(feature = "ktx2")]
    let mut compression = vela_bake::ktx2::LevelCompression::None;
    #[cfg(feature = "audio")]
    let mut audio_rate = None;
    #[cfg(feature = "audio")]
    let mut audio_codec = AudioCodecArg::I16;
    #[cfg(feature = "audio")]
    let mut audio_channels = vela::audio::archive::VaudChannels::Auto;
    #[cfg(feature = "audio")]
    let mut audio_flag_used = false;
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
                    "vela-bake INPUT(.wav|DIR) OUTPUT(.vaud|DIR) [--audio-rate HZ] [--audio-codec i16|qoa|f32|v1] [--audio-channels auto|mono|stereo]"
                );
                return Ok(());
            }
            "-o" | "--output" => output = Some(PathBuf::from(value()?)),
            "--profile" => {
                opts.profile = match value()?.as_str() {
                    "astc" => Profile::Astc,
                    "etc2" => Profile::Etc2,
                    "bc" => Profile::Bc,
                    "plain" => Profile::Plain,
                    _ => bail!("expected bc, astc, etc2 or plain"),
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
            "--scene-sidecar" => {
                #[cfg(not(feature = "scene"))]
                bail!("--scene-sidecar requires building vela-bake with `--features scene`");
                #[cfg(feature = "scene")]
                {
                    opts.scene_sidecar = Some(PathBuf::from(value()?));
                }
            }
            "--linear" => opts.linear = true,
            "--flip-y" => opts.flip_normal_y = true,
            #[cfg(feature = "ktx2")]
            "--role" => texture.role = Some(parse_role(&value()?)?),
            #[cfg(feature = "ktx2")]
            "--light-range" => texture.light_range = Some(value()?.parse()?),
            #[cfg(feature = "ktx2")]
            "--zstd" => compression = vela_bake::ktx2::LevelCompression::Zstd,
            "--strict" => opts.strict = true,
            "--dag" | "--virtualize" => opts.build_dag = true,
            "--dag-quality" => {
                opts.build_dag = true;
                opts.dag_quality = true;
            }
            "--compress-bc1" => opts.compress_bc1 = true,
            "--compress-geometry" => {
                #[cfg(not(feature = "compress-geometry"))]
                bail!(
                    "--compress-geometry requires building vela-bake with `--features compress-geometry`"
                );
                #[cfg(feature = "compress-geometry")]
                {
                    opts.compress_geometry = true;
                }
            }
            "--volume" => {
                #[cfg(not(feature = "volume"))]
                bail!("--volume requires building vela-bake with `--features volume`");
                #[cfg(feature = "volume")]
                {
                    opts.build_volume = true;
                }
            }
            "--buckets" => opts.max_buckets = value()?.parse()?,
            "--slot" => opts.slot = Some(parse_slot(&value()?)?),
            "--size" => opts.env_size = value()?.parse()?,
            "--samples" => opts.env_samples = value()?.parse()?,
            "--benchmark" => benchmark = true,
            #[cfg(feature = "audio")]
            "--audio-rate" => {
                audio_rate = Some(value()?.parse::<u32>()?);
                audio_flag_used = true;
            }
            #[cfg(feature = "audio")]
            "--audio-codec" => {
                audio_codec = match value()?.as_str() {
                    "v1" => AudioCodecArg::V1,
                    "f32" => AudioCodecArg::F32,
                    "i16" | "pcm16" => AudioCodecArg::I16,
                    "qoa" => AudioCodecArg::Qoa,
                    _ => bail!("expected v1, f32, i16 or qoa"),
                };
                audio_flag_used = true;
            }
            #[cfg(feature = "audio")]
            "--audio-channels" => {
                audio_channels = match value()?.as_str() {
                    "auto" => vela::audio::archive::VaudChannels::Auto,
                    "mono" | "1" => vela::audio::archive::VaudChannels::Mono,
                    "stereo" | "2" => vela::audio::archive::VaudChannels::Stereo,
                    _ => bail!("expected auto, mono or stereo"),
                };
                audio_flag_used = true;
            }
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
    #[cfg(feature = "audio")]
    if input.is_dir() {
        let mut files = Vec::new();
        collect_audio_inputs(&input, &mut files)?;
        files.sort();
        ensure!(
            !files.is_empty(),
            "no supported audio files found in {}",
            input.display()
        );
        let out_dir = output.unwrap_or_else(|| input.clone());
        let mut total_in = 0u64;
        let mut total_out = 0u64;
        for src in &files {
            let rel = src.strip_prefix(&input).unwrap_or(src.as_path());
            let dst = out_dir.join(rel).with_extension("vaud");
            let (in_b, out_b, frames, rate) =
                bake_audio_file(src, &dst, audio_rate, audio_codec, audio_channels)?;
            total_in += in_b;
            total_out += out_b;
            println!(
                "{}: {} frames at {} Hz ({} B -> {} B)",
                dst.display(),
                frames,
                rate,
                in_b,
                out_b
            );
        }
        println!(
            "baked {} audio files ({:?}): {:.2} MiB -> {:.2} MiB",
            files.len(),
            audio_codec,
            total_in as f64 / (1024.0 * 1024.0),
            total_out as f64 / (1024.0 * 1024.0),
        );
        return Ok(());
    }
    #[cfg(feature = "audio")]
    let default_is_audio = output.is_none() && (audio_flag_used || is_audio_input(&input));
    #[cfg(not(feature = "audio"))]
    let default_is_audio = false;
    let output = output.unwrap_or_else(|| {
        if default_is_audio {
            input.with_extension("vaud")
        } else {
            input.with_extension("vela")
        }
    });
    #[cfg(feature = "audio")]
    if output
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("vaud"))
    {
        let (in_b, out_b, frames, rate) =
            bake_audio_file(&input, &output, audio_rate, audio_codec, audio_channels)?;
        println!(
            "{}: {} frames at {} Hz ({:?}, {} B -> {} B)",
            output.display(),
            frames,
            rate,
            audio_codec,
            in_b,
            out_b
        );
        return Ok(());
    }
    #[cfg(feature = "audio")]
    ensure!(
        !audio_flag_used,
        "--audio-rate/--audio-codec/--audio-channels require .vaud or directory output"
    );
    #[cfg(feature = "animation")]
    if output
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("vanim"))
    {
        let mut warnings = Vec::new();
        let asset = vela_bake::animation::import_with_warnings(
            &std::fs::read(&input)?,
            input.parent(),
            &mut warnings,
        )?;
        if opts.strict {
            vela_bake::warning::deny(&warnings)?;
        }
        print_warnings(&warnings);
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
    #[cfg(not(feature = "animation"))]
    ensure!(
        !output
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("vanim")),
        ".vanim output requires building vela-bake with `--features animation`"
    );
    #[cfg(not(feature = "audio"))]
    ensure!(
        !output
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("vaud")),
        ".vaud output requires building vela-bake with `--features audio`"
    );
    if output
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("ktx2"))
    {
        #[cfg(feature = "ktx2")]
        return bake_texture(&input, &output, &texture.with(&opts), compression);
        #[cfg(not(feature = "ktx2"))]
        bail!(".ktx2 output requires building vela-bake with `--features ktx2`");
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
    print_warnings(&bake.warnings);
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
            let codec_name = match (semantic, t.header.codec()) {
                (Slot::Environment, _) => "bc6h",
                (Slot::Normal, _) => "bc5",
                (_, Some(vela::asset::ImageCodec::Bc1)) => "bc1",
                _ => "bc7",
            };
            Some(vela_devtools::serde_json::json!({
                "slot": name,
                "bucket": bucket,
                "codec": codec_name,
                "width": t.header.width,
                "height": t.header.height,
                "layers": t.header.layers,
                "mips": t.header.mip_count(),
                "bytes": t.bytes.len(),
                "upscale_waste_bytes": t.upscale_waste_bytes,
                "bc1_blocked_by": t.bc1_blocked_by,
            }))
        })
        .collect();
    #[cfg(feature = "devtools")]
    let warning_rows: Vec<_> = bake
        .warnings
        .iter()
        .map(|w| {
            vela_devtools::serde_json::json!({
                "kind": w.kind.name(),
                "place": w.place,
                "detail": w.detail,
            })
        })
        .collect();
    let mut bytes = Vec::with_capacity(size_of::<vela::asset::Header>());
    let (asset, geom_stats) = bake.write_with_stats(&mut bytes)?;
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
    if geom_stats.packed_bytes != geom_stats.decoded_bytes {
        println!(
            "{}: {} bytes (geom {} packed / {} decoded, tex {}), {objects} nodes, {triangles} triangles, {meshlets} meshlets, {materials} materials, {arrays} texture arrays, {elapsed:.2} ms",
            output.display(),
            bytes.len(),
            geom_stats.packed_bytes,
            geom_stats.decoded_bytes,
            texture_bytes
        );
    } else {
        println!(
            "{}: {} bytes (geom {}, tex {}), {objects} nodes, {triangles} triangles, {meshlets} meshlets, {materials} materials, {arrays} texture arrays, {elapsed:.2} ms",
            output.display(),
            bytes.len(),
            geometry_bytes,
            texture_bytes
        );
    }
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
            .metric("geometry_packed_bytes", geom_stats.packed_bytes)
            .metric("geometry_decoded_bytes", geom_stats.decoded_bytes)
            .metric("texture_bytes", texture_bytes)
            .metric("texture_buckets", serde_json::Value::Array(bucket_rows))
            .metric("warnings", serde_json::Value::Array(warning_rows));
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
