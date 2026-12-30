//! Shader contracts for 2.5D Harada Tiled Compute Deferred (`render-deferred-tiled`).

use vela_shader::{ShaderContract, StageMask, StorageFormat, StorageTextureAccess};

/// Exact byte size of `TiledDeferredUniform` (`mat4 view`, `mat4 proj`, `vec4 proj_params`,
/// `vec4 clear_color`, `uvec4 config`).
pub const TILED_DEFERRED_UNIFORM_BYTES: u64 = 176;

/// Contract for `src/shaders/deferred_tiled.glsl` (single-pass 16x16 compute tile-based
/// deferred shading with Harada 2.5D depth-bitmask workgroup LDS light culling).
///
/// Resource budget (Compute stage):
/// - Storage buffers: 5 (Group 0) + 1 (Group 1) + 0 (Group 2) = 6 <= 8 (WebGPU baseline).
/// - Storage textures: 1 (`hdr_out`, `Rgba16Float`, write-only) <= 4.
/// - Workgroup size: `[16, 16, 1]` (256 threads).
pub fn deferred_tiled_contract() -> ShaderContract {
    let contract = crate::contracts::lit_group0_compute_contract("deferred_tiled")
        .storage_ro(1, 0, "instances", StageMask::COMPUTE, Some(80))
        .uniform(
            2,
            0,
            "tiled_u",
            StageMask::COMPUTE,
            Some(TILED_DEFERRED_UNIFORM_BYTES),
        )
        .utexture_2d(2, 10, "vis_tex", StageMask::COMPUTE)
        .texture_2d(2, 11, "vis_depth_tex", StageMask::COMPUTE, false);
    #[cfg(feature = "materials")]
    let contract = contract.utexture_2d(2, 12, "surface_tex", StageMask::COMPUTE);
    contract
        .storage_texture_2d(
            2,
            13,
            "hdr_out",
            StageMask::COMPUTE,
            StorageFormat::Rgba16Float,
            StorageTextureAccess::WriteOnly,
        )
        .compute_entry("deferred_tiled_cs", [16, 16, 1])
}

pub fn all_contracts() -> Vec<ShaderContract> {
    vec![deferred_tiled_contract()]
}
