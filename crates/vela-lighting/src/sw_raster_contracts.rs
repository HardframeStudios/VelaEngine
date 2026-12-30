//! Shader contracts for Hybrid Compute SW+HW Micro-Polygon Rasterizer (`render-sw-raster`).
//!
//! Zero `wgpu` dependency — shared between `build.rs` (compile-time GLSL -> Naga IR -> WGSL)
//! and runtime layout creation in [`crate::gpu_sw_raster`].

use vela_shader::{ShaderContract, StageMask, StorageFormat, StorageTextureAccess};

/// Exact byte size of `SwParams` uniform
/// (`vec4 thresholds; uvec4 dims; vec4 eye; vec4 parallel; uvec4 buf_layout;`).
pub const SW_PARAMS_BYTES: u64 = 80;

/// Contract for `src/shaders/sw_raster.glsl`:
/// - `sw_clear_cs`: clears only the previous pass's dirty SW screen bounding box (0 WGs if empty).
/// - `sw_reset_hw_cs`: resets early/late HW draw args in `ctrl` and SW pass header in `sw_depth`.
/// - `sw_raster_depth_cs`: 1 workgroup (128 threads) per visible cluster; transforms vertices once
///   into shared screen-space coordinates, classifies micro-clusters, software-rasterizes them
///   with watertight 24.8 fixed-point incremental edge stepping + 32-bit Reverse-Z `atomicMax`,
///   appends surviving SW clusters into the compact SW list, and compacts HW clusters in-place.
/// - `sw_prepare_cs`: writes indirect args for `sw_raster_vis_cs`, tight-bbox `sw_merge`, and
///   next-pass `sw_clear_cs` (reusing binding `(0, 6)` so compute stays strictly `<= 8` storage).
/// - `sw_raster_vis_cs`: dispatches strictly over surviving SW clusters (`0` HW clusters touched)
///   for exact race-free Pass 2 visibility/normal output into `Rgba32Uint` `sw_vis_tex`.
/// - `sw_merge_vs` / `sw_merge_fs`: tight screen-bbox depth-tested merge (`CompareFunction::Greater`)
///   combining SW depth + visibility with HW prepass output in the same render pass (0 draws if empty).
///
/// Resource budget (strictly <= core engine passes and WebGPU baseline):
/// - Compute stage: 7 (Group 0 `compact_bgl`) + 1 (Group 1 `sw_depth`) = 8 <= 8 storage buffers;
///   1 storage texture <= 4; 2 uniforms (`params` + `sw_params`) <= 12.
/// - Vertex stage: 1 storage buffer (`sw_depth_ro`) <= 8; 1 uniform (`sw_merge_params`) <= 12.
/// - Fragment stage: 1 storage buffer (`sw_depth_ro`) <= 8; 1 sampled texture <= 16; 2 uniforms.
pub fn sw_raster_contract() -> ShaderContract {
    ShaderContract::new("sw_raster")
        // Group 0 (Compute): exact match for `GpuClusterCuller::layouts.compact_bgl`.
        // `sw_prepare_cs` binds `sw_indirect` at `(0, 6)` without adding a 9th compute storage buffer.
        .uniform(0, 0, "params", StageMask::COMPUTE, Some(96))
        .storage_ro(0, 1, "instances", StageMask::COMPUTE, Some(80))
        .storage_ro(0, 2, "pool_verts", StageMask::COMPUTE, Some(4))
        .storage_ro(0, 3, "cluster_verts", StageMask::COMPUTE, Some(4))
        .storage_ro(0, 4, "cluster_tris", StageMask::COMPUTE, Some(4))
        .storage_ro(0, 5, "vis_clusters", StageMask::COMPUTE, Some(16))
        .storage_rw(0, 6, "compacted_indices", StageMask::COMPUTE, Some(4))
        .storage_atomic(0, 7, "ctrl", StageMask::COMPUTE)
        // Group 0 (Render): tight-bbox depth-tested merge into screen depth + visibility (+ surface).
        .uniform(
            0,
            8,
            "sw_merge_params",
            StageMask::VERTEX_FRAGMENT,
            Some(SW_PARAMS_BYTES),
        )
        .storage_ro(0, 9, "sw_depth_ro", StageMask::VERTEX_FRAGMENT, Some(4))
        .utexture_2d(0, 10, "sw_vis_sampled", StageMask::FRAGMENT)
        .uniform(0, 11, "sw_merge_prepass", StageMask::FRAGMENT, Some(112))
        // Group 1 (Compute): unified SW scratch buffer (header + cluster list + depth) + packed vis target.
        .uniform(1, 0, "sw_params", StageMask::COMPUTE, Some(SW_PARAMS_BYTES))
        .storage_atomic(1, 1, "sw_depth", StageMask::COMPUTE)
        .storage_texture_2d(
            1,
            2,
            "sw_vis_tex",
            StageMask::COMPUTE,
            StorageFormat::Rgba32Uint,
            StorageTextureAccess::WriteOnly,
        )
        .compute_entry("sw_clear_cs", [8, 8, 1])
        .compute_entry("sw_reset_hw_cs", [1, 1, 1])
        .compute_entry("sw_raster_depth_cs", [128, 1, 1])
        .compute_entry("sw_prepare_cs", [1, 1, 1])
        .compute_entry("sw_raster_vis_cs", [128, 1, 1])
        .vertex_entry("sw_merge_vs")
        .fragment_entry("sw_merge_fs")
}

/// All shader contracts owned by `render-sw-raster`.
pub fn all_contracts() -> Vec<ShaderContract> {
    vec![sw_raster_contract()]
}
