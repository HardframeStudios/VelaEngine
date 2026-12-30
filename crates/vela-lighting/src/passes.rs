//! One contract per pipeline layout, and what a device must offer to all of them.

use crate::contracts::{all_lighting_contracts, forward_lit_contract};
use vela_shader::{ShaderContract, StageMask, StageResources};

/// The forward pass of [`forward_lit_contract`]: whole instances and virtual clusters.
pub fn lit_pass_contract() -> ShaderContract {
    forward_lit_contract().pass(
        "lit",
        |entry| matches!(entry, "vertex" | "vertex_virtual" | "fragment"),
        |b| b.group < 2 || b.visibility == StageMask::VERTEX,
    )
}

/// The visibility resolve of [`forward_lit_contract`]. Of group 1 it binds the instances only.
pub fn vis_resolve_contract() -> ShaderContract {
    forward_lit_contract().pass(
        "vis_resolve",
        |entry| matches!(entry, "vis_resolve_vs" | "vis_resolve_fs"),
        |b| match b.group {
            1 => b.name == "instances",
            2 => matches!(b.name.as_ref(), "vis_tex" | "vis_depth_tex" | "surface_tex"),
            _ => true,
        },
    )
}

/// The transparent pass of [`forward_lit_contract`], with `ssr` reflecting the screen. It
/// leaves out the two textures of group 0 with the occlusion of the opaque surface behind.
#[cfg(feature = "hdr-transparency")]
pub fn blend_contract() -> ShaderContract {
    forward_lit_contract().pass(
        "blend",
        |entry| matches!(entry, "vertex" | "blend_fs"),
        |b| match b.group {
            0 => !matches!(b.name.as_ref(), "gtao_tex" | "contact_tex"),
            1 => true,
            _ => {
                cfg!(feature = "ssr")
                    && matches!(
                        b.name.as_ref(),
                        "vis_tex" | "vis_depth_tex" | "hdr_snapshot"
                    )
            }
        },
    )
}

/// A culling shader in the two layouts it is used with: the `prepare_*` entries write
/// `dispatch_args`, which no other entry may bind (see [`crate::gpu_cull::prepare`]).
pub fn cull_contracts(contract: ShaderContract) -> [ShaderContract; 2] {
    let prepares = |entry: &str| entry.starts_with("prepare_");
    let name = contract.name.clone();
    [
        contract.clone().pass(
            name.clone(),
            |entry| !prepares(entry),
            |b| b.name != "dispatch_args",
        ),
        contract.pass(format!("{name}_prepare"), prepares, |b| {
            matches!(b.name.as_ref(), "params" | "ctrl" | "dispatch_args")
        }),
    ]
}

/// One contract per pipeline layout of this feature set: [`all_lighting_contracts`] with
/// the shaders that serve several split into their passes.
pub fn all_pass_contracts() -> Vec<ShaderContract> {
    let whole = all_lighting_contracts();
    let mut passes = Vec::with_capacity(whole.len() + 8);
    for contract in whole {
        match contract.name.as_ref() {
            "forward_lit" => passes.extend([
                lit_pass_contract(),
                vis_resolve_contract(),
                #[cfg(feature = "surface-shader")]
                crate::surface_shader::surface_resolve_contract(),
                #[cfg(all(feature = "surface-shader", feature = "baked-light"))]
                crate::surface_shader::surface_resolve_baked_contract(),
                #[cfg(feature = "hdr-transparency")]
                blend_contract(),
            ]),
            "cluster_cull" | "dag_cull" | "instance_cull" => {
                passes.extend(cull_contracts(contract));
            }
            #[cfg(feature = "baked-light")]
            "prepass" => passes.extend([
                contract,
                crate::baked_contracts::prepass_baked_contract(),
                crate::baked_contracts::vis_resolve_baked_contract(),
                #[cfg(feature = "hdr-transparency")]
                crate::baked_contracts::blend_baked_contract(),
            ]),
            #[cfg(feature = "render-forward-plus")]
            "z_prepass" => {}
            #[cfg(feature = "render-deferred-tiled")]
            "deferred_tiled" => {}
            #[cfg(feature = "render-vis-compute")]
            "vis_classify" | "vis_compute_shade" => {}
            #[cfg(feature = "render-vrs-coarse")]
            "vrs_coarse" => {}
            #[cfg(feature = "render-sw-raster")]
            "sw_raster" => {}
            #[cfg(feature = "render-visibility-true")]
            "true_vis" => {}
            _ => passes.push(contract),
        }
    }
    let extra: &[fn() -> Vec<ShaderContract>] = &[
        #[cfg(feature = "render-forward-plus")]
        crate::forward_plus_contracts::all_contracts,
        #[cfg(feature = "render-deferred-tiled")]
        crate::deferred_tiled_contracts::all_contracts,
        #[cfg(feature = "render-vis-compute")]
        crate::vis_compute_contracts::all_contracts,
        #[cfg(feature = "render-vrs-coarse")]
        crate::vrs_coarse_contracts::all_contracts,
        #[cfg(feature = "render-sw-raster")]
        crate::sw_raster_contracts::all_contracts,
        #[cfg(feature = "render-visibility-true")]
        crate::true_vis_contracts::all_contracts,
    ];
    for f in extra {
        passes.extend(f());
    }
    passes
}

/// What a device must offer to one shader stage for every pass of this feature set.
pub fn required_resources() -> StageResources {
    all_pass_contracts()
        .iter()
        .map(ShaderContract::resources)
        .fold(Default::default(), StageResources::max)
}
