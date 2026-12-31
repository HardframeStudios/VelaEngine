//! Shader contracts for 8x8 Tile-Classified Compute Visibility Shading (`render-vis-compute`).
//!
//! Zero `wgpu` dependency — shared between `build.rs` (GLSL -> Naga IR -> WGSL validation)
//! and runtime layout creation in [`crate::gpu_vis_compute`].

use vela_shader::{ShaderContract, StageMask, StorageFormat, StorageTextureAccess};

/// Exact byte size of `LitFrame` matching [`crate::contracts::lit_group0_contract_with`].
pub const fn lit_frame_size() -> u64 {
    let flags = crate::LitGroup0Flags::compiled();
    960 + 32 * (flags.ssr as u64)
        + 16 * (flags.mip_blur as u64)
        + 16 * (flags.sunset_clouds as u64)
        + 1040 * (flags.transmission_shadows as u64)
}

/// Contract for `src/shaders/vis_classify.glsl` (reset -> 8x8 tile classify + pure-sky clear -> prepare indirect args).
///
/// Storage buffer budget: 4 without `clustered-lights`, 5 with `clustered-lights` (<= 8 WebGPU limit).
pub fn vis_classify_contract() -> ShaderContract {
    let contract = ShaderContract::new("vis_classify")
        .uniform(0, 0, "frame", StageMask::COMPUTE, Some(lit_frame_size()))
        .uniform(0, 1, "u", StageMask::COMPUTE, Some(48))
        .storage_atomic(0, 2, "tile_ctrl", StageMask::COMPUTE)
        .storage_rw(0, 3, "tile_lists", StageMask::COMPUTE, Some(4))
        .storage_rw(0, 4, "dispatch_args", StageMask::COMPUTE, Some(4))
        .utexture_2d(0, 6, "vis_tex", StageMask::COMPUTE)
        .texture_2d(0, 7, "vis_depth_tex", StageMask::COMPUTE, false)
        .storage_texture_2d(
            0,
            9,
            "hdr_out",
            StageMask::COMPUTE,
            StorageFormat::Rgba16Float,
            StorageTextureAccess::WriteOnly,
        )
        .uniform(
            0,
            10,
            "fog_u",
            StageMask::COMPUTE,
            Some(crate::LitGroup0Flags::compiled().fog_uniform_size()),
        )
        .storage_ro(1, 0, "instances", StageMask::COMPUTE, Some(80))
        .compute_entry("vis_reset_cs", [1, 1, 1])
        .compute_entry("vis_classify_cs", [8, 8, 1])
        .compute_entry("vis_prepare_cs", [1, 1, 1]);
    #[cfg(feature = "clustered-lights")]
    let contract = contract.storage_ro(0, 5, "cell_headers", StageMask::COMPUTE, Some(8));
    #[cfg(feature = "materials")]
    let contract = contract.utexture_2d(0, 8, "surface_tex", StageMask::COMPUTE);
    contract
}

/// Contract for `src/shaders/vis_compute_shade.glsl` (3 specialized low-register indirect compute entry points:
/// `vis_shade_sky_cs`, `vis_shade_fast_cs`, and `vis_shade_full_cs`).
///
/// Storage buffer budget: 5 (Group 0 `lit_compute_bg`) + 1 (Group 1 `instances`) + 1 (Group 2 `tile_lists`) = 7 <= 8.
pub fn vis_compute_shade_contract() -> ShaderContract {
    let contract = crate::contracts::lit_group0_compute_contract("vis_compute_shade")
        .storage_ro(1, 0, "instances", StageMask::COMPUTE, Some(80))
        .uniform(2, 0, "shade_u", StageMask::COMPUTE, Some(32))
        .storage_ro(2, 1, "tile_lists", StageMask::COMPUTE, Some(4))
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
        .compute_entry("vis_shade_sky_cs", [8, 8, 1])
        .compute_entry("vis_shade_fast_cs", [8, 8, 1])
        .compute_entry("vis_shade_full_cs", [8, 8, 1]);
    #[cfg(feature = "materials")]
    let contract = contract.utexture_2d(2, 12, "surface_tex", StageMask::COMPUTE);
    contract
}

/// All shader contracts owned by `render-vis-compute`.
pub fn all_contracts() -> Vec<ShaderContract> {
    vec![vis_classify_contract(), vis_compute_shade_contract()]
}
