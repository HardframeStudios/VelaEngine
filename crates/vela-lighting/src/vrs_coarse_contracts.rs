//! Shader contracts for Adaptive Edge-Aware Software VRS (`render-vrs-coarse`).
//!
//! Zero `wgpu` dependency — shared between `build.rs` (GLSL -> Naga IR -> WGSL validation)
//! and runtime layout creation in [`crate::gpu_vrs_coarse`].

use vela_shader::{ShaderContract, StageMask, StorageFormat, StorageTextureAccess};

/// Contract for `src/shaders/vrs_coarse.glsl` (8x8 workgroup with 16 `2x2` quads,
/// shared-memory pixel compaction, and edge-preserving bilateral reconstruction).
///
/// Storage buffer budget: 5 (Group 0 `lit_compute_bg`) + 1 (Group 1 `instances`) + 0 (Group 2) = 6 <= 8.
pub fn vrs_coarse_contract() -> ShaderContract {
    let contract = crate::contracts::lit_group0_compute_contract("vrs_coarse")
        .storage_ro(1, 0, "instances", StageMask::COMPUTE, Some(80))
        .uniform(2, 0, "vrs_u", StageMask::COMPUTE, Some(48))
        .utexture_2d(2, 10, "vis_tex", StageMask::COMPUTE)
        .texture_2d(2, 11, "vis_depth_tex", StageMask::COMPUTE, false)
        .storage_texture_2d(
            2,
            13,
            "hdr_out",
            StageMask::COMPUTE,
            StorageFormat::Rgba16Float,
            StorageTextureAccess::WriteOnly,
        )
        .compute_entry("vrs_coarse_cs", [8, 8, 1]);
    #[cfg(feature = "materials")]
    let contract = contract.utexture_2d(2, 12, "surface_tex", StageMask::COMPUTE);
    contract
}

/// All shader contracts owned by `render-vrs-coarse`.
pub fn all_contracts() -> Vec<ShaderContract> {
    vec![vrs_coarse_contract()]
}
