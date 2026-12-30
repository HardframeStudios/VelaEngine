//! Shader contracts for Burns & Hunt True Triangle-ID Visibility Buffer (`render-visibility-true`).
//!
//! Zero `wgpu` dependency — shared between `build.rs` (compile-time GLSL -> Naga IR -> WGSL)
//! and runtime layout creation in [`crate::gpu_true_vis`].

use crate::contracts::surface_contract;
use vela_shader::{ShaderContract, StageMask, StorageFormat, StorageTextureAccess};

/// Exact byte size of `TvParams` uniform (`mat4 clip; vec4 eye; vec4 parallel; vec4 inv_viewport; uvec4 state;`).
pub const TV_PARAMS_BYTES: u64 = 128;

/// Contract for `src/shaders/true_vis.glsl`:
/// - Compute preparation (`tv_prep_virtual_cs`, `tv_prep_whole_cs`, `tv_fill_inst_batch_cs`):
///   converts indexed indirect args into non-indexed `DrawIndirectArgs` (100% WebGPU portable,
///   zero `PRIMITIVE_INDEX` extension required).
/// - Pass 1 ultra-thin 12 B/px visibility prepass (`tv_vs_whole`, `tv_vs_virtual`, `tv_fs_solid`,
///   `tv_fs_cutout`): writes only `Depth32Float` (4 B) + `Rg32Uint vis_id` (8 B) with zero
///   surface G-buffer writes, zero normal packing, and zero `dFdx`/`dFdy`.
/// - Pass 2a decoupled compute barycentric decode (`tv_decode_whole_cs`, `tv_decode_virtual_cs`):
///   calls `eval_barycentrics_1rcp` once per visible pixel to reconstruct exact perspective-correct
///   world position, smooth normal, analytic triangle face normal `ng`, and analytic DAG UV gradients
///   into packed `Rgba32Uint` target(s).
/// - Pass 2b fullscreen output (`tv_decode_vs`, `tv_decode_fs`) + Equal-Z textured whole/flat
///   overlay under `materials` (`tv_tex_vs_whole`, `tv_tex_vs_virtual`, `tv_tex_fs_solid`,
///   `tv_tex_fs_cutout`): writes `screen.vis_view` (+ `screen.surface_view`) with zero overdraw.
///
/// Resource budget (strictly <= core engine passes and WebGPU default limits):
/// - Compute stage: 7 (Group 0 `compact_bgl`) + 1 (Group 1 `instances`) = 8 <= 8 storage buffers;
///   1-2 storage textures <= 2; 1 sampled texture <= 16; 2 uniforms <= 2.
/// - Vertex stage: 1-3 (Group 1) + 3 (Group 2 `virtual_bgl`) + 2 (Group 3) = 6-8 <= 8 storage buffers;
///   2 uniforms <= 2.
/// - Fragment stage: 1-2 storage buffers <= 8; 2-7 sampled textures (excl. buckets) <= 16; 2 uniforms.
pub fn true_vis_contract() -> ShaderContract {
    let contract = ShaderContract::new("true_vis")
        // Group 0 (Compute): exact match for `GpuClusterCuller::layouts.compact_bgl`.
        .uniform(0, 0, "params", StageMask::COMPUTE, Some(96))
        .storage_ro(0, 1, "c_instances", StageMask::COMPUTE, Some(80))
        .storage_ro(0, 2, "c_pool_verts", StageMask::COMPUTE, Some(4))
        .storage_ro(0, 3, "c_u32_a", StageMask::COMPUTE, Some(4))
        .storage_ro(0, 4, "c_u32_b", StageMask::COMPUTE, Some(4))
        .storage_ro(0, 5, "c_uvec4", StageMask::COMPUTE, Some(16))
        .storage_rw(0, 6, "c_rw_u32", StageMask::COMPUTE, Some(4))
        .storage_atomic(0, 7, "c_ctrl", StageMask::COMPUTE)
        // Group 0 (Render): prepass + decode uniforms and decoded visibility textures.
        .uniform(0, 8, "r_prepass", StageMask::VERTEX_FRAGMENT, Some(112))
        .uniform(
            0,
            9,
            "r_tv_params",
            StageMask::VERTEX_FRAGMENT,
            Some(TV_PARAMS_BYTES),
        )
        .utexture_2d(0, 10, "r_decoded_vis", StageMask::FRAGMENT)
        .utexture_2d(0, 12, "r_vis_id", StageMask::FRAGMENT)
        // Group 1: shared instance buffer (+ materials under `feature = "materials"`).
        .storage_ro(1, 0, "instances", StageMask::ALL, Some(80))
        // Group 2 (Vertex): exact match for `GpuClusterCuller::layouts.virtual_bgl`.
        .storage_ro(2, 0, "v_pool_verts", StageMask::VERTEX, Some(4))
        .storage_ro(2, 1, "v_u32_a", StageMask::VERTEX, Some(4))
        .storage_ro(2, 2, "v_uvec4", StageMask::VERTEX, Some(16))
        // Group 2 (Compute): merged camera/decode uniform, vis_id input, packed Rgba32Uint output.
        .uniform(
            2,
            3,
            "cs_tv_params",
            StageMask::COMPUTE,
            Some(TV_PARAMS_BYTES),
        )
        .utexture_2d(2, 5, "cs_vis_id_tex", StageMask::COMPUTE)
        .storage_texture_2d(
            2,
            6,
            "cs_decoded_vis",
            StageMask::COMPUTE,
            StorageFormat::Rgba32Uint,
            StorageTextureAccess::WriteOnly,
        )
        // Group 3 (Vertex): extra non-indexed vertex-pulling streams (indices/rows + inst_batch).
        .storage_ro(3, 0, "v_extra_a", StageMask::VERTEX, Some(4))
        .storage_ro(3, 1, "v_extra_b", StageMask::VERTEX, Some(4))
        // Compute entries.
        .compute_entry("tv_prep_virtual_cs", [1, 1, 1])
        .compute_entry("tv_prep_whole_cs", [64, 1, 1])
        .compute_entry("tv_fill_inst_batch_cs", [64, 1, 1])
        .compute_entry("tv_decode_whole_cs", [8, 8, 1])
        .compute_entry("tv_decode_virtual_cs", [8, 8, 1])
        // Pass 1 render entries (12 B/px Depth + Rg32Uint vis_id).
        .vertex_entry_invariant("tv_vs_whole")
        .vertex_entry_invariant("tv_vs_virtual")
        .fragment_entry("tv_fs_solid")
        .fragment_entry("tv_fs_cutout")
        // Pass 2b render entries (fullscreen decode write).
        .vertex_entry("tv_decode_vs")
        .fragment_entry("tv_decode_fs");

    #[cfg(feature = "materials")]
    let contract = contract
        .vertex_entry_invariant("tv_tex_vs_whole")
        .vertex_entry_invariant("tv_tex_vs_virtual")
        .fragment_entry("tv_tex_fs_solid")
        .fragment_entry("tv_tex_fs_cutout");

    #[cfg(all(feature = "materials", feature = "textured-geometry"))]
    let contract = contract
        .utexture_2d(0, 13, "r_decoded_dag", StageMask::FRAGMENT)
        .storage_texture_2d(
            2,
            7,
            "cs_decoded_dag",
            StageMask::COMPUTE,
            StorageFormat::Rgba32Uint,
            StorageTextureAccess::WriteOnly,
        );

    surface_contract(contract, false)
}

/// All shader contracts owned by `render-visibility-true`.
pub fn all_contracts() -> Vec<ShaderContract> {
    vec![true_vis_contract()]
}
