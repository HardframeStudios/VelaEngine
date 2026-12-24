//! Audit PoCs for the temporal/post area. One subcommand per finding.
mod half;
mod meter;
mod resolve;
mod rig;
mod spirv;
mod stage;

use anyhow::{Result, bail};

fn main() -> Result<()> {
    if std::env::args().nth(1).as_deref() == Some("spirv") {
        return spirv::entries();
    }
    let rig = rig::Rig::new()?;
    println!("adapter: {}", rig.name);
    for arg in std::env::args().skip(1) {
        println!("== {arg}");
        match arg.as_str() {
            "silhouette" => resolve::silhouette(&rig)?,
            "upscale" => resolve::upscale(&rig)?,
            "pan" => resolve::pan(&rig)?,
            "poison" => resolve::poison(&rig)?,
            "exposure-scale" => resolve::exposure_scale(&rig)?,
            "far-depth" => resolve::far_depth(&rig)?,
            "jitter-mean" => resolve::jitter_mean(),
            "resolve-cost" => resolve::resolve_cost(&rig)?,
            "cloud-motion" => stage::cloud_motion(&rig)?,
            "sparse-upload" => meter::sparse_upload(&rig)?,
            "shutter" => meter::shutter(&rig)?,
            "disocclusion" => resolve::disocclusion(&rig)?,
            "real-motion" => stage::real_motion(&rig)?,
            "mip-bias" => stage::mip_bias(&rig)?,
            "cadence" => stage::cadence(&rig)?,
            "rebase-exposure" => stage::rebase_exposure(&rig)?,
            "gtao-phase" => stage::gtao_phase(&rig)?,
            "adaptation" => meter::adaptation(&rig)?,
            "sampling" => meter::sampling(&rig)?,
            "invariants" => meter::invariants(&rig)?,
            "controller" => meter::controller(),
            "fog-history" => stage::fog_history(&rig)?,
            "real-silhouette" => stage::real_silhouette(&rig)?,
            "resolution-reset" => stage::resolution_reset(&rig)?,
            "reallocation" => stage::reallocation(&rig)?,
            "motion-cost" => stage::motion_cost()?,
            "far-origin" => stage::far_origin()?,
            "round-trip" => half::round_trip(&half::wide_rig()?)?,
            "meter-variants" => half::meter_variants(&half::wide_rig()?)?,
            "meter-cost" => half::meter_cost(&half::wide_rig()?)?,
            "taa-bias" => half::taa_bias(&half::wide_rig()?)?,
            "taa-cost" => half::taa_cost(&half::wide_rig()?)?,
            "bloom-format" => half::bloom_format()?,
            "far-velocity" => half::far_velocity(&half::wide_rig()?)?,
            "ssr" => stage::ssr(&rig)?,
            _ => bail!("unknown PoC {arg}"),
        }
    }
    Ok(())
}
