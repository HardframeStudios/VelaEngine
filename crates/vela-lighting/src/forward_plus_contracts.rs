//! Shader contracts for Z-Prepass Forward+ (`render-forward-plus`).

use crate::contracts::{MESH_ROW_ATTRS, MESH_VERTEX_ATTRS, surface_contract};
use vela_shader::{
    BindingKind, BindingSpec, SampleKind, ShaderContract, StageMask, TextureDim, VertexStep,
};

/// Contract for `src/shaders/z_prepass.glsl`:
/// - Depth-only solid (`fragment: None`) and alpha-cutout/LOD-dithered Reverse-Z prepasses
///   for whole meshes and virtual clusters/DAGs.
/// - Raw-HDR edge-AA tonemap and 4x MSAA sky-coverage composite helpers for Forward+.
/// - The depth of a 4x MSAA prepass at one sample and half the size.
pub fn z_prepass_contract() -> ShaderContract {
    let contract = ShaderContract::new("z_prepass")
        .uniform(0, 0, "prepass", StageMask::VERTEX_FRAGMENT, Some(112))
        .uniform(0, 1, "r", StageMask::FRAGMENT, Some(16))
        .texture_2d(0, 2, "fp_hdr_tex", StageMask::FRAGMENT, false)
        .with_binding(BindingSpec {
            group: 0,
            binding: 3,
            name: "fp_msaa_depth".into(),
            visibility: StageMask::FRAGMENT,
            kind: BindingKind::Texture {
                dim: TextureDim::D2,
                sample: SampleKind::Float { filterable: false },
                multisampled: true,
            },
        })
        .storage_ro(1, 0, "instances", StageMask::VERTEX_FRAGMENT, Some(80))
        .storage_ro(2, 0, "v_pool_verts", StageMask::VERTEX, Some(4))
        .storage_ro(2, 1, "v_cluster_verts", StageMask::VERTEX, Some(4))
        .storage_ro(2, 2, "v_vis_clusters", StageMask::VERTEX, Some(16))
        .vertex_stream(0, 24, VertexStep::Vertex, &MESH_VERTEX_ATTRS)
        .vertex_stream(1, 4, VertexStep::Instance, &MESH_ROW_ATTRS)
        .vertex_entry_invariant("z_prepass_solid_vs")
        .vertex_entry_invariant("z_prepass_vs")
        .vertex_entry_invariant("z_prepass_vs_virtual_solid")
        .vertex_entry_invariant("z_prepass_vs_virtual")
        .fragment_entry("z_prepass_cutout_fs")
        .vertex_entry("fp_tonemap_vs")
        .fragment_entry("fp_tonemap_fs")
        .fragment_entry("fp_msaa_composite_fs")
        .fragment_entry("fp_msaa_depth_fs");
    surface_contract(contract, true)
}

pub fn all_contracts() -> Vec<ShaderContract> {
    vec![z_prepass_contract()]
}
