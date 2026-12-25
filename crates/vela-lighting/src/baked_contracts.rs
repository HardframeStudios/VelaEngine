//! Contracts of the shader variants that a frame with baked light draws with. The build
//! script compiles them from the files of the ordinary prepass and resolve, with `VELA_BAKED`.
use crate::contracts::{forward_lit_contract, prepass_contract};
use vela_shader::{BindingKind, BindingSpec, SampleKind, ShaderContract, StageMask, TextureDim};

/// Bind group of baked light in both passes: the fourth, the last a WebGPU device must have.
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
        .with_binding(BindingSpec {
            group: BAKED_GROUP,
            binding: 3,
            name: "baked_maps".into(),
            visibility: StageMask::FRAGMENT,
            kind: BindingKind::Texture {
                dim: TextureDim::D2Array,
                sample: SampleKind::Float { filterable: true },
                multisampled: false,
            },
        })
        .sampler(BAKED_GROUP, 4, "baked_sampler", StageMask::FRAGMENT)
}
