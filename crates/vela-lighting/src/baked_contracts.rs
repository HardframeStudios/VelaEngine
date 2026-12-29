//! Contracts of the shader variants that a frame with baked light draws with. The build
//! script compiles them from the files of the ordinary prepass and resolve, with `VELA_BAKED`.
use crate::contracts::{forward_lit_contract, prepass_contract};
use vela_shader::{BindingKind, BindingSpec, SampleKind, ShaderContract, StageMask, TextureDim};

/// Bind group of baked light in its passes: the fourth, the last a WebGPU device must have.
pub const BAKED_GROUP: u32 = 3;

/// `prepass.glsl` with a third target: the light of a vertex-lit surface or the place in the
/// map of a mapped one.
pub fn prepass_baked_contract() -> ShaderContract {
    prepass_contract()
        .pass("prepass_baked", |_| true, |_| true)
        .storage_ro(BAKED_GROUP, 0, "baked_records", StageMask::VERTEX, Some(4))
        .storage_ro(BAKED_GROUP, 1, "baked_vertices", StageMask::VERTEX, Some(4))
}

/// The visibility resolve of `forward_lit.glsl` that reads that target.
pub fn vis_resolve_baked_contract() -> ShaderContract {
    forward_lit_contract()
        .pass(
            "vis_resolve_baked",
            |entry| matches!(entry, "vis_resolve_vs" | "vis_resolve_fs"),
            |b| match b.group {
                1 => b.name == "instances",
                2 => matches!(b.name.as_ref(), "vis_tex" | "vis_depth_tex" | "surface_tex"),
                _ => true,
            },
        )
        .storage_ro(
            BAKED_GROUP,
            0,
            "baked_records",
            StageMask::FRAGMENT,
            Some(4),
        )
        .utexture_2d(BAKED_GROUP, 2, "baked_tex", StageMask::FRAGMENT)
        .with_binding(baked_maps())
        .sampler(BAKED_GROUP, 4, "baked_sampler", StageMask::FRAGMENT)
}

/// The visibility resolve with baked light, compiled without rectangular area light code.
#[cfg(feature = "area-lights")]
pub fn vis_resolve_baked_no_area_contract() -> ShaderContract {
    vis_resolve_baked_contract().pass("vis_resolve_baked_no_area", |_| true, |_| true)
}

pub fn baked_maps() -> BindingSpec {
    BindingSpec {
        group: BAKED_GROUP,
        binding: 3,
        name: "baked_maps".into(),
        visibility: StageMask::FRAGMENT,
        kind: BindingKind::Texture {
            dim: TextureDim::D2Array,
            sample: SampleKind::Float { filterable: true },
            multisampled: false,
        },
    }
}

/// The transparent pass of `forward_lit.glsl`, with and without reflections of the screen.
/// Group 0 is that of `passes::blend_contract`, without the occlusion of the opaque surface.
#[cfg(feature = "hdr-transparency")]
pub fn blend_baked_contract() -> ShaderContract {
    let contract = forward_lit_contract().pass(
        "blend_baked",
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
    );
    contract
        .storage_ro(
            BAKED_GROUP,
            0,
            "baked_records",
            StageMask::VERTEX_FRAGMENT,
            Some(4),
        )
        .storage_ro(BAKED_GROUP, 1, "baked_vertices", StageMask::VERTEX, Some(4))
        .with_binding(baked_maps())
        .sampler(BAKED_GROUP, 4, "baked_sampler", StageMask::FRAGMENT)
}
