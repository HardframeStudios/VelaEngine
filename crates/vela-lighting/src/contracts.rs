//! Build-time and runtime [`ShaderContract`] definitions for compiled GPU shaders
//! in `vela-lighting`.
//!
//! This module has zero `wgpu` dependency and is shared directly between `build.rs`
//! (compile-time GLSL → Naga IR → WGSL validation) and `lib.rs` (runtime introspection).

use vela_shader::{
    AttrFormat, ShaderContract, StageMask, StorageFormat, StorageTextureAccess, VertexAttrSpec,
    VertexStep,
};

/// Shared vertex buffer attributes for indexed mesh draws (`location 0 = pos`, `location 1 = normal`).
pub const MESH_VERTEX_ATTRS: [VertexAttrSpec; 2] = [
    VertexAttrSpec {
        location: 0,
        offset: 0,
        format: AttrFormat::Float32x3,
    },
    VertexAttrSpec {
        location: 1,
        offset: 12,
        format: AttrFormat::Float32x3,
    },
];

/// Per-instance vertex buffer attribute carrying the instance row index (`location 2 = row`).
pub const MESH_ROW_ATTRS: [VertexAttrSpec; 1] = [VertexAttrSpec {
    location: 2,
    offset: 0,
    format: AttrFormat::Uint32,
}];

/// Unfiltered aliases of the same depth views used for comparison sampling.
/// Like vis_depth_tex, load as float to keep GLSL texelFetch's vector result.
pub fn blocker_array(binding: u32, name: &'static str) -> vela_shader::BindingSpec {
    vela_shader::BindingSpec {
        group: 0,
        binding,
        name: name.into(),
        visibility: StageMask::FRAGMENT,
        kind: vela_shader::BindingKind::Texture {
            dim: vela_shader::TextureDim::D2Array,
            sample: vela_shader::SampleKind::Float { filterable: false },
            multisampled: false,
        },
    }
}

pub fn surface_contract(contract: ShaderContract, shadow: bool) -> ShaderContract {
    if !cfg!(feature = "materials") {
        return contract;
    }
    let map = |binding, name: &'static str| vela_shader::BindingSpec {
        group: 1,
        binding,
        name: name.into(),
        visibility: StageMask::FRAGMENT,
        kind: vela_shader::BindingKind::Texture {
            dim: vela_shader::TextureDim::D2Array,
            sample: vela_shader::SampleKind::Float { filterable: true },
            multisampled: false,
        },
    };
    let contract = contract
        .sampler(1, 1, "base_sampler", StageMask::FRAGMENT)
        .storage_ro(1, 2, "map_ids", StageMask::VERTEX, Some(4))
        .storage_ro(1, 3, "materials", StageMask::FRAGMENT, Some(32))
        .storage_ro(1, 7, "uvs", StageMask::VERTEX, Some(8))
        .with_binding(map(8, "base_maps"));
    #[cfg(feature = "buckets")]
    let contract = contract.with_binding(map(9, "base_extra"));
    #[cfg(feature = "buckets-4")]
    let contract = contract
        .with_binding(map(13, "base_b2"))
        .with_binding(map(17, "base_b3"));
    if shadow {
        contract
    } else {
        #[cfg(feature = "buckets")]
        let contract = contract
            .with_binding(map(10, "normal_extra"))
            .with_binding(map(11, "orm_extra"))
            .with_binding(map(12, "emissive_extra"));
        #[cfg(feature = "buckets-4")]
        let contract = contract
            .with_binding(map(14, "normal_b2"))
            .with_binding(map(15, "orm_b2"))
            .with_binding(map(16, "emissive_b2"))
            .with_binding(map(18, "normal_b3"))
            .with_binding(map(19, "orm_b3"))
            .with_binding(map(20, "emissive_b3"));
        contract
            .with_binding(map(4, "normal_maps"))
            .with_binding(map(5, "orm_maps"))
            .with_binding(map(6, "emissive_maps"))
    }
}

/// Shared Group 0 (`lit_bg`) contract bindings parameterized by explicit [`crate::LitGroup0Flags`]
/// so `build.rs` scripts can compile custom shaders with zero `wgpu` build-dependency.
pub fn lit_group0_contract_with(
    name: &'static str,
    flags: crate::LitGroup0Flags,
) -> ShaderContract {
    let mut contract = ShaderContract::new(name)
        .uniform(
            0,
            0,
            "frame",
            StageMask::VERTEX_FRAGMENT,
            Some(
                960 + 32 * u64::from(flags.ssr)
                    + 16 * u64::from(flags.mip_blur)
                    + 16 * u64::from(flags.sunset_clouds)
                    + 1040 * u64::from(flags.transmission_shadows),
            ),
        )
        .depth_texture_2d_array(0, 1, "shadow_array", StageMask::FRAGMENT)
        .comparison_sampler(0, 2, "shadow_sampler", StageMask::FRAGMENT)
        .texture_2d(0, 3, "gtao_tex", StageMask::FRAGMENT, true)
        .texture_2d(0, 4, "contact_tex", StageMask::FRAGMENT, true)
        .sampler(0, 5, "linear_sampler", StageMask::FRAGMENT)
        .storage_ro(0, 6, "lights", StageMask::FRAGMENT, Some(64))
        .storage_ro(0, 7, "cell_headers", StageMask::FRAGMENT, Some(8))
        .storage_ro(0, 8, "cell_indices", StageMask::FRAGMENT, Some(4))
        .with_binding(blocker_array(16, "shadow_blockers"))
        .uniform(
            0,
            10,
            "fog_u",
            StageMask::FRAGMENT,
            Some(flags.fog_uniform_size()),
        )
        .storage_ro(0, 11, "lfv_instances", StageMask::FRAGMENT, Some(112))
        .storage_ro(0, 12, "lfv_tiles", StageMask::FRAGMENT, Some(4))
        .texture_3d(0, 13, "froxel_lut", StageMask::FRAGMENT, true)
        .texture_2d(0, 14, "god_rays_tex", StageMask::FRAGMENT, true)
        .texture_2d(0, 15, "half_depth_tex", StageMask::FRAGMENT, false);
    if flags.ibl {
        contract = contract
            .uniform(0, 19, "probes", StageMask::FRAGMENT, Some(2560))
            .with_binding(vela_shader::BindingSpec {
                group: 0,
                binding: 18,
                name: "environment_cube".into(),
                visibility: StageMask::FRAGMENT,
                kind: vela_shader::BindingKind::Texture {
                    dim: vela_shader::TextureDim::CubeArray,
                    sample: vela_shader::SampleKind::Float { filterable: true },
                    multisampled: false,
                },
            });
    }
    if flags.local_shadows {
        contract = contract
            .depth_texture_2d_array(0, 20, "local_shadow_array", StageMask::FRAGMENT)
            .uniform(0, 21, "local_shadows", StageMask::FRAGMENT, Some(3088));
    }
    if flags.spot_cookies {
        contract = contract.with_binding(vela_shader::BindingSpec {
            group: 0,
            binding: 22,
            name: "spot_cookie_array".into(),
            visibility: StageMask::FRAGMENT,
            kind: vela_shader::BindingKind::Texture {
                dim: vela_shader::TextureDim::D2Array,
                sample: vela_shader::SampleKind::Float { filterable: true },
                multisampled: false,
            },
        });
    }
    contract
}

/// Shared Group 0 (`lit_bg`) contract bindings for any pass reusing `LightingPipeline`'s scene lighting.
pub fn lit_group0_contract(name: &'static str) -> ShaderContract {
    lit_group0_contract_with(name, crate::LitGroup0Flags::compiled())
}

/// Group 0 (`lit_compute_bg`) contract bindings with `StageMask::COMPUTE` visibility for
/// compute-based deferred, tile-classified, and adaptive VRS shading passes.
#[cfg(any(
    feature = "render-deferred-tiled",
    feature = "render-vis-compute",
    feature = "render-vrs-coarse"
))]
pub fn lit_group0_compute_contract(name: &'static str) -> ShaderContract {
    let mut contract = lit_group0_contract(name);
    for b in &mut contract.bindings {
        if b.group == 0 {
            b.visibility = StageMask::COMPUTE;
        }
    }
    contract
}

/// Contract for `src/shaders/forward_lit.glsl` (Stages 1–6 Forward+ lit & Visibility Buffer resolve).
pub fn forward_lit_contract() -> ShaderContract {
    let contract = lit_group0_contract("forward_lit")
        .storage_ro(1, 0, "instances", StageMask::VERTEX_FRAGMENT, Some(80))
        .storage_ro(2, 0, "v_pool_verts", StageMask::VERTEX, Some(4))
        .storage_ro(2, 1, "v_cluster_verts", StageMask::VERTEX, Some(4))
        .storage_ro(2, 2, "v_vis_clusters", StageMask::VERTEX, Some(16))
        .utexture_2d(2, 10, "vis_tex", StageMask::FRAGMENT)
        .texture_2d(2, 11, "vis_depth_tex", StageMask::FRAGMENT, false)
        .vertex_stream(0, 24, VertexStep::Vertex, &MESH_VERTEX_ATTRS)
        .vertex_stream(1, 4, VertexStep::Instance, &MESH_ROW_ATTRS)
        .vertex_entry_invariant("vertex")
        .vertex_entry_invariant("vertex_virtual")
        .fragment_entry("fragment")
        .vertex_entry("vis_resolve_vs")
        .fragment_entry("vis_resolve_fs");
    #[cfg(feature = "materials")]
    let contract = contract.utexture_2d(2, 12, "surface_tex", StageMask::FRAGMENT);
    #[cfg(all(feature = "hdr-transparency", feature = "ssr"))]
    let contract = contract.texture_2d(2, 13, "hdr_snapshot", StageMask::FRAGMENT, false);
    #[cfg(feature = "hdr-transparency")]
    let contract = contract.fragment_entry("blend_fs");
    surface_contract(contract, false)
}

#[cfg(feature = "crawlers")]
pub fn crawlers_hdr_contract() -> ShaderContract {
    lit_group0_contract("crawlers_hdr")
        .uniform(1, 0, "crawler", StageMask::VERTEX_FRAGMENT, Some(192))
        .storage_ro(1, 1, "spine", StageMask::VERTEX, Some(48))
        .storage_ro(1, 2, "chunks", StageMask::VERTEX, Some(48))
        .vertex_entry("skin_hdr_vs")
        .fragment_entry("skin_hdr_fs")
}

#[cfg(feature = "hdr-water")]
pub fn water_hdr_contract() -> ShaderContract {
    lit_group0_contract("water_hdr")
        .uniform(1, 0, "water", StageMask::VERTEX_FRAGMENT, Some(352))
        .texture_2d(1, 1, "hdr_snapshot", StageMask::FRAGMENT, true)
        .texture_2d(1, 2, "scene_depth", StageMask::FRAGMENT, false)
        .texture_2d(1, 3, "ripples_tex", StageMask::FRAGMENT, false)
        .sampler(1, 4, "water_sampler", StageMask::FRAGMENT)
        .vertex_entry("water_hdr_vs")
        .fragment_entry("water_hdr_fs")
}

#[cfg(feature = "decals")]
pub fn decals_hdr_contract() -> ShaderContract {
    lit_group0_contract("decals_hdr")
        .uniform(1, 0, "decals_u", StageMask::FRAGMENT, Some(64))
        .storage_ro(1, 1, "decals", StageMask::VERTEX_FRAGMENT, Some(192))
        .texture_2d(1, 2, "scene_depth", StageMask::FRAGMENT, false)
        .utexture_2d(1, 3, "vis_tex", StageMask::FRAGMENT)
        .texture_2d(1, 4, "albedo_tex", StageMask::FRAGMENT, true)
        .sampler(1, 5, "decal_sampler", StageMask::FRAGMENT)
        .vertex_entry("decals_hdr_vs")
        .fragment_entry("decals_hdr_fs")
}

#[cfg(feature = "hdr-liquid")]
pub fn liquid_hdr_contract() -> ShaderContract {
    lit_group0_contract("liquid_hdr")
        .uniform(1, 0, "liq", StageMask::FRAGMENT, Some(176))
        .texture_2d(1, 1, "scene_hdr", StageMask::FRAGMENT, false)
        .texture_2d(1, 2, "front_depth", StageMask::FRAGMENT, false)
        .texture_2d(1, 3, "optical_col", StageMask::FRAGMENT, false)
        .vertex_entry("liquid_hdr_vs")
        .fragment_entry("liquid_hdr_fs")
}

/// Contract for `src/shaders/depth_pyramid.glsl` (Reverse-Z Hi-Z min-depth reduction).
pub fn depth_pyramid_contract() -> ShaderContract {
    ShaderContract::new("depth_pyramid")
        .texture_2d(0, 0, "src", StageMask::COMPUTE, false)
        .storage_texture_2d(
            0,
            1,
            "dst",
            StageMask::COMPUTE,
            StorageFormat::R32Float,
            StorageTextureAccess::WriteOnly,
        )
        .compute_entry("reduce", [8, 8, 1])
}

/// Contract for `src/shaders/occlusion.glsl` (legacy two-phase draw-candidate Hi-Z culling).
pub fn occlusion_contract() -> ShaderContract {
    ShaderContract::new("occlusion")
        .uniform(0, 0, "params", StageMask::COMPUTE, Some(96))
        .storage_ro(0, 1, "boxes", StageMask::COMPUTE, Some(32))
        .storage_ro(0, 2, "source", StageMask::COMPUTE, Some(20))
        .storage_ro(0, 3, "earlier", StageMask::COMPUTE, Some(20))
        .storage_rw(0, 4, "result", StageMask::COMPUTE, Some(20))
        .texture_2d(0, 5, "pyramid", StageMask::COMPUTE, false)
        .storage_atomic(0, 6, "counts", StageMask::COMPUTE)
        .compute_entry("cull", [64, 1, 1])
}

/// Contract for `src/shaders/cluster_cull.glsl` (Stage 2 GPU cluster frustum & Hi-Z culler).
pub fn cluster_cull_contract() -> ShaderContract {
    ShaderContract::new("cluster_cull")
        .uniform(0, 0, "params", StageMask::COMPUTE, Some(368))
        .storage_ro(0, 1, "instances", StageMask::COMPUTE, Some(80))
        .storage_ro(0, 2, "cluster_meta", StageMask::COMPUTE, Some(48))
        .storage_ro(0, 3, "jobs", StageMask::COMPUTE, Some(16))
        .storage_rw(0, 4, "vis_clusters", StageMask::COMPUTE, Some(16))
        .storage_rw(0, 5, "reject_clusters", StageMask::COMPUTE, Some(4))
        .storage_atomic(0, 6, "ctrl", StageMask::COMPUTE)
        .storage_atomic(0, 7, "stats_counts", StageMask::COMPUTE)
        .texture_2d(0, 8, "pyramid", StageMask::COMPUTE, false)
        .storage_rw(0, 9, "dispatch_args", StageMask::COMPUTE, Some(4))
        .compute_entry("reset_cull", [1, 1, 1])
        .compute_entry("cull_clusters_early", [64, 1, 1])
        .compute_entry("cull_clusters_late", [64, 1, 1])
        .compute_entry("prepare_early_compact", [1, 1, 1])
        .compute_entry("prepare_late_compact", [1, 1, 1])
}

/// Contract for `src/shaders/dag_cull.glsl` (Stages 3–4 watertight cluster DAG traversal; 8 SSBOs).
pub fn dag_cull_contract() -> ShaderContract {
    ShaderContract::new("dag_cull")
        .uniform(0, 0, "params", StageMask::COMPUTE, Some(400))
        .storage_ro(0, 1, "instances", StageMask::COMPUTE, Some(80))
        .storage_ro(0, 2, "dag_hierarchy", StageMask::COMPUTE, Some(16))
        .storage_ro(0, 3, "cluster_meta", StageMask::COMPUTE, Some(48))
        .storage_ro(0, 4, "jobs", StageMask::COMPUTE, Some(16))
        .storage_atomic(0, 5, "group_residency", StageMask::COMPUTE)
        .storage_rw(0, 6, "vis_clusters", StageMask::COMPUTE, Some(16))
        .storage_rw(0, 7, "work_queues", StageMask::COMPUTE, Some(8))
        .storage_atomic(0, 8, "ctrl", StageMask::COMPUTE)
        .texture_2d(0, 9, "pyramid", StageMask::COMPUTE, false)
        .storage_rw(0, 10, "dispatch_args", StageMask::COMPUTE, Some(4))
        .compute_entry("reset_dag_cull", [1, 1, 1])
        .compute_entry("cull_dag_tiles", [64, 1, 1])
        .compute_entry("prepare_dag_groups", [1, 1, 1])
        .compute_entry("cut_and_cull_dag_groups", [64, 1, 1])
        .compute_entry("prepare_dag_early_compact", [1, 1, 1])
        .compute_entry("cull_dag_tiles_late", [64, 1, 1])
        .compute_entry("prepare_dag_late_groups", [1, 1, 1])
        .compute_entry("cut_and_cull_dag_groups_late", [64, 1, 1])
        .compute_entry("cull_dag_late", [64, 1, 1])
        .compute_entry("prepare_dag_late_compact", [1, 1, 1])
}

/// Contract for `src/shaders/cluster_compact.glsl` (GPU triangle cull & virtual-index compaction).
pub fn cluster_compact_contract() -> ShaderContract {
    ShaderContract::new("cluster_compact")
        .uniform(0, 0, "params", StageMask::COMPUTE, Some(96))
        .storage_ro(0, 1, "instances", StageMask::COMPUTE, Some(80))
        .storage_ro(0, 2, "pool_verts", StageMask::COMPUTE, Some(4))
        .storage_ro(0, 3, "cluster_verts", StageMask::COMPUTE, Some(4))
        .storage_ro(0, 4, "cluster_tris", StageMask::COMPUTE, Some(4))
        .storage_ro(0, 5, "vis_clusters", StageMask::COMPUTE, Some(16))
        .storage_rw(0, 6, "compacted_indices", StageMask::COMPUTE, Some(4))
        .storage_atomic(0, 7, "ctrl", StageMask::COMPUTE)
        .compute_entry("compact_cluster_tris", [128, 1, 1])
        .compute_entry("clamp_compact_args", [1, 1, 1])
}

/// Contract for `src/shaders/instance_cull.glsl` (whole-instance batched GPU Hi-Z occlusion).
pub fn instance_cull_contract() -> ShaderContract {
    let contract = ShaderContract::new("instance_cull")
        .uniform(0, 0, "params", StageMask::COMPUTE, Some(192))
        .storage_ro(0, 1, "instances", StageMask::COMPUTE, Some(80))
        .storage_ro(0, 2, "batches", StageMask::COMPUTE, Some(64))
        .storage_ro(0, 3, "src_rows", StageMask::COMPUTE, Some(4))
        .storage_atomic_fields(0, 4, "out_draws", StageMask::COMPUTE, 20, &[1])
        .storage_rw(0, 5, "out_rows", StageMask::COMPUTE, Some(4))
        .storage_rw(0, 6, "reject_insts", StageMask::COMPUTE, Some(8))
        .storage_atomic(0, 7, "ctrl", StageMask::COMPUTE)
        .texture_2d(0, 8, "pyramid", StageMask::COMPUTE, false)
        .storage_rw(0, 9, "dispatch_args", StageMask::COMPUTE, Some(4))
        .compute_entry("reset_inst_draws", [64, 1, 1])
        .compute_entry("cull_instances_early", [64, 1, 1])
        .compute_entry("prepare_inst_late", [1, 1, 1])
        .compute_entry("cull_instances_late", [64, 1, 1]);
    #[cfg(feature = "gpu-driven")]
    let contract = contract.compute_entry("compact_inst_draws", [64, 1, 1]);
    contract
}

/// Contract for `src/shaders/shadow_depth.glsl` (CSM depth & LOD-dithered coverage passes).
pub fn shadow_depth_contract() -> ShaderContract {
    let contract = ShaderContract::new("shadow_depth")
        .uniform_dynamic(0, 0, "shadow_view", StageMask::VERTEX_FRAGMENT, 80)
        .storage_ro(1, 0, "instances", StageMask::VERTEX_FRAGMENT, Some(80))
        .storage_ro(2, 0, "v_pool_verts", StageMask::VERTEX, Some(4))
        .storage_ro(2, 1, "v_cluster_verts", StageMask::VERTEX, Some(4))
        .storage_ro(2, 2, "v_vis_clusters", StageMask::VERTEX, Some(16))
        .vertex_stream(0, 24, VertexStep::Vertex, &MESH_VERTEX_ATTRS)
        .vertex_stream(1, 4, VertexStep::Instance, &MESH_ROW_ATTRS)
        .vertex_entry_invariant("depth")
        .vertex_entry_invariant("depth_masked")
        .fragment_entry("coverage_fs")
        .vertex_entry_invariant("depth_virtual");
    surface_contract(contract, true)
}

/// Contract for `src/shaders/prepass.glsl` (Stage 3 Reverse-Z depth + `Rg32Uint` visibility prepass).
pub fn prepass_contract() -> ShaderContract {
    let contract = ShaderContract::new("prepass")
        .uniform(0, 0, "prepass", StageMask::VERTEX_FRAGMENT, Some(112))
        .storage_ro(1, 0, "instances", StageMask::VERTEX_FRAGMENT, Some(80))
        .storage_ro(2, 0, "v_pool_verts", StageMask::VERTEX, Some(4))
        .storage_ro(2, 1, "v_cluster_verts", StageMask::VERTEX, Some(4))
        .storage_ro(2, 2, "v_vis_clusters", StageMask::VERTEX, Some(16))
        .vertex_stream(0, 24, VertexStep::Vertex, &MESH_VERTEX_ATTRS)
        .vertex_stream(1, 4, VertexStep::Instance, &MESH_ROW_ATTRS)
        .vertex_entry_invariant("prepass_vs")
        .vertex_entry_invariant("prepass_vs_virtual")
        .fragment_entry("prepass_fs")
        .fragment_entry("prepass_solid_fs");
    surface_contract(contract, false)
}

/// Contract for `src/shaders/tonemap.glsl` (Stage 3 HDR ACES tonemap & diagnostic visualizers).
pub fn tonemap_contract() -> ShaderContract {
    ShaderContract::new("tonemap")
        .uniform(0, 0, "r", StageMask::FRAGMENT, Some(16))
        .texture_2d(0, 1, "hdr_tex", StageMask::FRAGMENT, true)
        .texture_2d(0, 2, "gtao_tex", StageMask::FRAGMENT, true)
        .texture_2d(0, 3, "contact_tex", StageMask::FRAGMENT, true)
        .sampler(0, 4, "linear_sampler", StageMask::FRAGMENT)
        .vertex_entry("resolve_vs")
        .fragment_entry("resolve_fs")
}

/// Contract for `src/shaders/gtao.glsl` (Stage 4 cosine-domain GTAO + cross-bilateral filter).
pub fn gtao_contract() -> ShaderContract {
    ShaderContract::new("gtao")
        .uniform(0, 0, "u", StageMask::COMPUTE, Some(160))
        .texture_2d(0, 1, "depth_tex", StageMask::COMPUTE, false)
        .utexture_2d(0, 2, "vis_tex", StageMask::COMPUTE)
        .storage_texture_2d(
            0,
            3,
            "out_tex",
            StageMask::COMPUTE,
            StorageFormat::Rgba8Unorm,
            StorageTextureAccess::WriteOnly,
        )
        .texture_2d(0, 4, "raw_gtao", StageMask::COMPUTE, false)
        .compute_entry("gtao_cs", [8, 8, 1])
        .compute_entry("gtao_filter_cs", [8, 8, 1])
}

/// Contract for `src/shaders/contact_shadows.glsl` (Stage 5 early-out screen-space contact shadows).
pub fn contact_shadows_contract() -> ShaderContract {
    ShaderContract::new("contact_shadows")
        .uniform(0, 0, "u", StageMask::COMPUTE, Some(272))
        .texture_2d(0, 1, "depth_tex", StageMask::COMPUTE, false)
        .utexture_2d(0, 2, "vis_tex", StageMask::COMPUTE)
        .storage_texture_2d(
            0,
            3,
            "contact_out",
            StageMask::COMPUTE,
            StorageFormat::Rgba8Unorm,
            StorageTextureAccess::WriteOnly,
        )
        .compute_entry("contact_shadows_cs", [8, 8, 1])
}

/// Contract for `src/shaders/light_grid.glsl` (Stage 6 cooperative Forward+ froxel light grid).
pub fn light_grid_contract() -> ShaderContract {
    ShaderContract::new("light_grid")
        .uniform(0, 0, "g", StageMask::COMPUTE, Some(128))
        .storage_ro(0, 1, "lights", StageMask::COMPUTE, Some(64))
        .storage_rw(0, 2, "cell_headers", StageMask::COMPUTE, Some(8))
        .storage_rw(0, 3, "cell_indices", StageMask::COMPUTE, Some(4))
        .storage_atomic(0, 4, "allocator", StageMask::COMPUTE)
        .compute_entry("light_grid_reset_cs", [1, 1, 1])
        .compute_entry("light_grid_injection_cs", [64, 1, 1])
}

/// Contract for `src/shaders/god_rays.glsl` (Implementation 4: half-res CSM & local light shafts).
pub fn god_rays_contract() -> ShaderContract {
    let contract = ShaderContract::new("god_rays")
        .uniform(0, 0, "gr", StageMask::COMPUTE, Some(768))
        .depth_texture_2d_array(0, 1, "shadow_array", StageMask::COMPUTE)
        .comparison_sampler(0, 3, "shadow_sampler", StageMask::COMPUTE)
        .texture_2d(0, 4, "half_depth_tex", StageMask::COMPUTE, false)
        .storage_ro(0, 5, "lights", StageMask::COMPUTE, Some(64))
        .storage_ro(0, 6, "cell_headers", StageMask::COMPUTE, Some(8))
        .storage_ro(0, 7, "cell_indices", StageMask::COMPUTE, Some(4))
        .storage_texture_2d(
            0,
            8,
            "god_rays_out",
            StageMask::COMPUTE,
            StorageFormat::Rgba16Float,
            StorageTextureAccess::WriteOnly,
        )
        .uniform(
            0,
            13,
            "fog_u",
            StageMask::COMPUTE,
            Some(crate::LitGroup0Flags::compiled().fog_uniform_size()),
        );
    #[cfg(feature = "local-shadows")]
    let contract = contract
        .depth_texture_2d_array(0, 9, "local_shadow_array", StageMask::COMPUTE)
        .uniform(0, 10, "local_shadows", StageMask::COMPUTE, Some(3088));
    contract.compute_entry("god_rays_cs", [8, 8, 1])
}

/// Contract for `src/shaders/froxel_scatter.glsl` (Implementation 5 Pass 1: 3D froxel scattering).
pub fn froxel_scatter_contract() -> ShaderContract {
    let contract = ShaderContract::new("froxel_scatter")
        .uniform(0, 0, "fx", StageMask::COMPUTE, Some(976))
        .depth_texture_2d_array(0, 1, "shadow_array", StageMask::COMPUTE)
        .comparison_sampler(0, 3, "shadow_sampler", StageMask::COMPUTE)
        .texture_2d(0, 4, "hiz_pyramid", StageMask::COMPUTE, false)
        .storage_ro(0, 7, "lights", StageMask::COMPUTE, Some(64))
        .storage_ro(0, 8, "cell_headers", StageMask::COMPUTE, Some(8))
        .storage_ro(0, 9, "cell_indices", StageMask::COMPUTE, Some(4))
        .storage_ro(0, 10, "lfv_instances", StageMask::COMPUTE, Some(112))
        .storage_ro(0, 11, "lfv_tiles", StageMask::COMPUTE, Some(4))
        .storage_texture_3d(
            0,
            12,
            "scatter_out",
            StageMask::COMPUTE,
            StorageFormat::Rgba16Float,
            StorageTextureAccess::WriteOnly,
        )
        .uniform(
            0,
            13,
            "fog_u",
            StageMask::COMPUTE,
            Some(crate::LitGroup0Flags::compiled().fog_uniform_size()),
        );
    #[cfg(feature = "local-shadows")]
    let contract = contract
        .depth_texture_2d_array(0, 5, "local_shadow_array", StageMask::COMPUTE)
        .uniform(0, 6, "local_shadows", StageMask::COMPUTE, Some(3088));
    contract.compute_entry("froxel_scatter_cs", [4, 4, 4])
}

/// Contract for `src/shaders/froxel_integrate.glsl` (Implementation 5 Pass 2: Hillaire slice march).
pub fn froxel_integrate_contract() -> ShaderContract {
    ShaderContract::new("froxel_integrate")
        .uniform(0, 0, "fx", StageMask::COMPUTE, Some(976))
        .texture_3d(0, 1, "scatter_in", StageMask::COMPUTE, false)
        .storage_texture_3d(
            0,
            2,
            "integrated_out",
            StageMask::COMPUTE,
            StorageFormat::Rgba16Float,
            StorageTextureAccess::WriteOnly,
        )
        .texture_3d(0, 3, "history_tex", StageMask::COMPUTE, true)
        .sampler(0, 4, "linear_sampler", StageMask::COMPUTE)
        .storage_texture_3d(
            0,
            5,
            "history_out",
            StageMask::COMPUTE,
            StorageFormat::Rgba16Float,
            StorageTextureAccess::WriteOnly,
        )
        .compute_entry("froxel_integrate_cs", [8, 8, 1])
}

#[cfg(feature = "mip-blur")]
pub fn mip_blur_contract() -> ShaderContract {
    ShaderContract::new("mip_blur")
        .texture_2d(0, 0, "src", StageMask::COMPUTE, false)
        .storage_texture_2d(
            0,
            1,
            "level1",
            StageMask::COMPUTE,
            StorageFormat::Rgba16Float,
            StorageTextureAccess::WriteOnly,
        )
        .storage_texture_2d(
            0,
            2,
            "level2",
            StageMask::COMPUTE,
            StorageFormat::Rgba16Float,
            StorageTextureAccess::WriteOnly,
        )
        .compute_entry("mip_blur_cs", [8, 8, 1])
        .compute_entry("mip_blur_linear_cs", [8, 8, 1])
}

/// Return the lighting shader contracts for this feature set.
pub fn all_lighting_contracts() -> Vec<ShaderContract> {
    let base = vec![
        forward_lit_contract(),
        depth_pyramid_contract(),
        occlusion_contract(),
        cluster_cull_contract(),
        dag_cull_contract(),
        cluster_compact_contract(),
        instance_cull_contract(),
        shadow_depth_contract(),
        prepass_contract(),
        tonemap_contract(),
        #[cfg(feature = "mip-blur")]
        mip_blur_contract(),
        #[cfg(feature = "crawlers")]
        crawlers_hdr_contract(),
        #[cfg(feature = "hdr-water")]
        water_hdr_contract(),
        #[cfg(feature = "decals")]
        decals_hdr_contract(),
        #[cfg(feature = "hdr-liquid")]
        liquid_hdr_contract(),
        gtao_contract(),
        contact_shadows_contract(),
        light_grid_contract(),
        god_rays_contract(),
        froxel_scatter_contract(),
        froxel_integrate_contract(),
    ];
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
    let mut all = base;
    for f in extra {
        all.extend(f());
    }
    all
}
