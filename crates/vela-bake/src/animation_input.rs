//! The CLI only maps flags and prints the library diagnostics.
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::path::PathBuf;
use vela_animation::archive::v5::Target;
use vela_bake::vanim::input::{Layout, Scene};

pub const HELP: &str = "vela-bake animation --input JOB.json --output FILE.vanim [--layout bundle|clips|rig] [--max-surface-mm MM] [--block-seconds S] [--key-rate auto|source|HZ]";

pub fn targets(list: &[Target]) -> Vec<Value> {
    list.iter()
        .map(|t| json!({"index":t.index,"channel":format!("{:?}",t.channel)}))
        .collect()
}

pub fn run(mut args: impl Iterator<Item = String>) -> Result<()> {
    use vela_bake::vanim::KeyRate;
    let mut rate = None;
    let mut input = None;
    let mut output = None;
    let mut layout = Layout::default();
    let mut max = None;
    let mut seconds = None;
    let mut seen = std::collections::HashSet::with_capacity(5);
    while let Some(flag) = args.next() {
        if flag == "--help" || flag == "-h" {
            println!("{HELP}");
            return Ok(());
        }
        ensure!(seen.insert(flag.clone()), "duplicate {flag}");
        let value = args
            .next()
            .with_context(|| format!("missing value for {flag}\n{HELP}"))?;
        match flag.as_str() {
            "--key-rate" => {
                rate = Some(match value.as_str() {
                    "auto" => KeyRate::Auto,
                    "source" => KeyRate::Source,
                    _ => KeyRate::Hz(value.parse().context("--key-rate")?),
                })
            }
            "--input" => input = Some(PathBuf::from(value)),
            "--output" => output = Some(PathBuf::from(value)),
            "--layout" => {
                layout = match value.as_str() {
                    "bundle" => Layout::Bundle,
                    "clips" => Layout::Clips,
                    "rig" => Layout::Rig,
                    _ => bail!("unknown layout {value}\n{HELP}"),
                }
            }
            "--max-surface-mm" => {
                let x = value.parse::<f32>().context("--max-surface-mm")?;
                ensure!(x.is_finite() && x >= 0., "invalid --max-surface-mm");
                max = Some(x);
            }
            "--block-seconds" => {
                let x = value.parse::<f64>().context("--block-seconds")?;
                ensure!((0.5..=2.).contains(&x), "invalid --block-seconds");
                seconds = Some(x);
            }
            _ => bail!("unknown animation option {flag}\n{HELP}"),
        }
    }
    let input = input.context(HELP)?;
    let output = output.context(HELP)?;
    ensure!(
        output.extension().is_some_and(|x| x == "vanim"),
        "--output must end in .vanim"
    );
    let mut scene = Scene::read(&input)?;
    if let Some(r) = rate {
        scene.options.key_rate = r;
    }
    if let Some(max) = max {
        scene.options.max_surface_mm = max;
    }
    let baked = scene.bake_with_blocks(layout, seconds)?;
    vela_bake::output::replace(&output, &baked.bytes)
        .with_context(|| output.display().to_string())?;
    let clips: Vec<_> = baked
        .clips
        .iter()
        .map(|c| {
            let m = c.measured;
            let p = m.protection;
            json!({
                "name":c.name,
            "source_rate":c.frequency.source,"key_rate":c.frequency.stored,
            "grids":c.frequency.grids,"full_checks":c.frequency.full_checks,
            "warning":c.frequency.warning(),
                "error_reference":"supplied samples and their SLERP/linear interpolation",
                "raw":c.raw,
                "speed_m_s":{"observed":m.observed_m_s,"bound":m.bound_m_s,"sample_hz":m.observed_hz},
                "surface":{"max_mm":m.all.max_mm,"rms_mm":m.all.rms_mm,"samples":m.all.samples},
                "attachments":{
                    "max_mm":p.stats.max_mm,"rms_mm":p.stats.rms_mm,"samples":p.stats.samples,
                    "joint":p.joint,"seconds":p.seconds
                },
                "constant_channels":targets(&c.constant_channels),
                "omitted":targets(&c.coverage.omitted),
                "protected":c.coverage.protected
            })
        })
        .collect();
    println!("{}", json!({"bytes":baked.bytes.len(),"clips":clips}));
    Ok(())
}
