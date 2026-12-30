//! Build-time and runtime [`ShaderContract`] definitions for Vela's root GPU shaders
//! (`scene`, `instance_scatter`, `cloud_compute`, `cloud_render`, `hud`).
//!
//! Kept free of `wgpu` dependencies so both `build.rs` (via `#[path = "src/shader_contracts.rs"]`)
//! and the library crate (`pub mod shader_contracts;`) share a single source of truth.

#[cfg(any(
    feature = "hud",
    feature = "textures",
    feature = "debug-draw",
    all(feature = "gpu-skinning", feature = "post")
))]
use vela_shader::{AttrFormat, VertexAttrSpec, VertexStep};
use vela_shader::{ShaderContract, StageMask};

/// Canonical contract for `src/shaders/scene.glsl` (`depth`, `vertex`, `fragment`).
pub fn scene_contract() -> ShaderContract {
    vela_shader::scene_contract()
}

#[cfg(feature = "textures")]
pub fn scene_textured_contract() -> ShaderContract {
    use vela_shader::{BindingKind, BindingSpec, SampleKind, TextureDim};
    let mut contract = scene_contract();
    contract.name = "scene_textured".into();
    contract.bindings.push(BindingSpec {
        group: 1,
        binding: 0,
        name: "base_maps".into(),
        visibility: StageMask::FRAGMENT,
        kind: BindingKind::Texture {
            dim: TextureDim::D2Array,
            sample: SampleKind::Float { filterable: true },
            multisampled: false,
        },
    });
    contract
        .sampler(1, 1, "base_sampler", StageMask::FRAGMENT)
        .storage_ro(1, 2, "map_ids", StageMask::VERTEX, Some(4))
        .vertex_stream(
            2,
            8,
            VertexStep::Vertex,
            &[VertexAttrSpec {
                location: 3,
                offset: 0,
                format: AttrFormat::Float32x2,
            }],
        )
}

/// Built-in `scene_textured` contract including optional per-instance UV phase buffer (`binding = 21`).
#[cfg(feature = "textures")]
pub fn scene_textured_builtin_contract() -> ShaderContract {
    let contract = scene_textured_contract();
    #[cfg(feature = "instance-uv-phase")]
    let contract = contract.storage_ro(1, 21, "uv_phases", StageMask::VERTEX, Some(4));
    contract
}

#[cfg(feature = "pbr")]
pub fn scene_pbr_contract() -> ShaderContract {
    use vela_shader::{BindingKind, BindingSpec, SampleKind, TextureDim};
    let mut contract = scene_textured_builtin_contract()
        .storage_ro(1, 3, "materials", StageMask::FRAGMENT, Some(32))
        .fragment_entry("coverage");
    contract.name = "scene_pbr".into();
    contract.name = "scene_pbr".into();
    for (binding, name) in [
        (4, "normal_maps"),
        (5, "orm_maps"),
        (6, "emissive_maps"),
        #[cfg(feature = "texture-buckets")]
        (9, "base_extra"),
        #[cfg(feature = "texture-buckets")]
        (10, "normal_extra"),
        #[cfg(feature = "texture-buckets")]
        (11, "orm_extra"),
        #[cfg(feature = "texture-buckets")]
        (12, "emissive_extra"),
        #[cfg(feature = "texture-buckets-4")]
        (13, "base_b2"),
        #[cfg(feature = "texture-buckets-4")]
        (14, "normal_b2"),
        #[cfg(feature = "texture-buckets-4")]
        (15, "orm_b2"),
        #[cfg(feature = "texture-buckets-4")]
        (16, "emissive_b2"),
        #[cfg(feature = "texture-buckets-4")]
        (17, "base_b3"),
        #[cfg(feature = "texture-buckets-4")]
        (18, "normal_b3"),
        #[cfg(feature = "texture-buckets-4")]
        (19, "orm_b3"),
        #[cfg(feature = "texture-buckets-4")]
        (20, "emissive_b3"),
    ] {
        contract.bindings.push(BindingSpec {
            group: 1,
            binding,
            name: name.into(),
            visibility: StageMask::FRAGMENT,
            kind: BindingKind::Texture {
                dim: TextureDim::D2Array,
                sample: SampleKind::Float { filterable: true },
                multisampled: false,
            },
        });
    }
    contract
}

/// Contract for `src/shaders/instance_scatter.glsl` (`scatter` compute pass).
pub fn instance_scatter_contract() -> ShaderContract {
    ShaderContract::new("instance_scatter")
        .storage_ro(0, 0, "src", StageMask::COMPUTE, Some(16))
        .storage_rw(0, 1, "dst", StageMask::COMPUTE, Some(16))
        .compute_entry("scatter", [64, 1, 1])
}

/// Contract for `src/shaders/cloud_compute.glsl` (QAVR v3 compute pipeline).
#[cfg(feature = "clouds")]
pub fn cloud_compute_contract() -> ShaderContract {
    ShaderContract::new("cloud_compute")
        .uniform_dynamic(0, 0, "frame", StageMask::COMPUTE, 400)
        .storage_ro(0, 1, "template_spheres", StageMask::COMPUTE, Some(32))
        .storage_ro(0, 2, "instances", StageMask::COMPUTE, Some(32))
        .storage_atomic(0, 3, "state", StageMask::COMPUTE)
        .storage_rw(0, 4, "work_tiles", StageMask::COMPUTE, Some(16))
        .storage_rw(0, 5, "macro_spheres", StageMask::COMPUTE, Some(32))
        .storage_atomic(0, 6, "micro_vis", StageMask::COMPUTE)
        .storage_rw(0, 7, "orbital_spheres", StageMask::COMPUTE, Some(32))
        .compute_entry("reset_frame", [64, 1, 1])
        .compute_entry("reset_batch_tiles", [64, 1, 1])
        .compute_entry("classify_instances", [64, 1, 1])
        .compute_entry("prepare_work_dispatch", [64, 1, 1])
        .compute_entry("expand_cull_and_splat", [128, 1, 1])
        .compute_entry("expand_cull_and_splat_fog", [128, 1, 1])
        .compute_entry("expand_motion", [128, 1, 1])
        .compute_entry("expand_motion_fog", [128, 1, 1])
}

/// Contract for `src/shaders/cloud_render.glsl` (QAVR v3 macro, micro, and orbital passes).
#[cfg(feature = "clouds")]
pub fn cloud_render_contract() -> ShaderContract {
    let contract = ShaderContract::new("cloud_render")
        .uniform(0, 0, "frame", StageMask::VERTEX_FRAGMENT, Some(400))
        .storage_ro(0, 1, "macro_spheres", StageMask::VERTEX_FRAGMENT, Some(32))
        .storage_ro(0, 2, "micro_vis", StageMask::FRAGMENT, Some(4))
        .storage_ro(
            0,
            3,
            "orbital_spheres",
            StageMask::VERTEX_FRAGMENT,
            Some(32),
        )
        .vertex_entry("macro_vs")
        .fragment_entry("macro_fs")
        .fragment_entry("macro_fs_fog")
        .vertex_entry("micro_vs")
        .fragment_entry("micro_fs")
        .fragment_entry("micro_fs_fog")
        .vertex_entry("orbital_vs")
        .fragment_entry("orbital_fs")
        .fragment_entry("orbital_fs_fog");
    #[cfg(feature = "post")]
    let contract = contract
        .fragment_entry("macro_motion_fs")
        .fragment_entry("macro_motion_fs_fog")
        .fragment_entry("micro_motion_fs")
        .fragment_entry("micro_motion_fs_fog");
    contract
}

/// Contract for `src/shaders/hud.glsl` (instanced 8x8 bitmap glyph overlay, zero resource bindings).
#[cfg(feature = "hud")]
pub fn hud_contract() -> ShaderContract {
    ShaderContract::new("hud")
        .vertex_stream(
            0,
            28,
            VertexStep::Instance,
            &[
                VertexAttrSpec {
                    location: 0,
                    offset: 0,
                    format: AttrFormat::Float32x4,
                },
                VertexAttrSpec {
                    location: 1,
                    offset: 16,
                    format: AttrFormat::Unorm8x4,
                },
                VertexAttrSpec {
                    location: 2,
                    offset: 20,
                    format: AttrFormat::Uint32x2,
                },
            ],
        )
        .vertex_entry("vertex")
        .fragment_entry("fragment")
}

/// Contract for `src/shaders/hud_image.glsl` (`hud-images` textured HUD quad pass).
#[cfg(feature = "hud-images")]
pub fn hud_image_contract() -> ShaderContract {
    ShaderContract::new("hud_image")
        .texture_2d(0, 0, "hud_tex", StageMask::FRAGMENT, true)
        .sampler(0, 1, "hud_sampler", StageMask::FRAGMENT)
        .vertex_stream(
            0,
            36,
            VertexStep::Instance,
            &[
                VertexAttrSpec {
                    location: 0,
                    offset: 0,
                    format: AttrFormat::Float32x4,
                },
                VertexAttrSpec {
                    location: 1,
                    offset: 16,
                    format: AttrFormat::Float32x4,
                },
                VertexAttrSpec {
                    location: 2,
                    offset: 32,
                    format: AttrFormat::Unorm8x4,
                },
            ],
        )
        .vertex_entry("vertex")
        .fragment_entry("fragment")
}

#[cfg(feature = "gpu-skinning")]
pub fn skinning_contract() -> ShaderContract {
    ShaderContract::new("skinning")
        .storage_ro(0, 0, "source", StageMask::COMPUTE, Some(16))
        .storage_ro(0, 1, "pose", StageMask::COMPUTE, Some(16))
        .storage_rw(0, 2, "vertices", StageMask::COMPUTE, Some(4))
        .storage_rw(0, 3, "previous", StageMask::COMPUTE, Some(16))
        .compute_entry("skin", [64, 1, 1])
}

#[cfg(feature = "gpu-skinning")]
pub fn skinning_batch_contract() -> ShaderContract {
    ShaderContract::new("skinning_batch")
        .storage_ro(0, 0, "source", StageMask::COMPUTE, Some(16))
        .storage_ro(0, 1, "pose", StageMask::COMPUTE, Some(16))
        .storage_rw(0, 2, "vertices", StageMask::COMPUTE, Some(4))
        .storage_rw(0, 3, "previous", StageMask::COMPUTE, Some(16))
        .compute_entry("skin_batch", [64, 1, 1])
}

#[cfg(all(feature = "gpu-skinning", feature = "post"))]
pub fn deformation_contract() -> ShaderContract {
    let mut contract = ShaderContract::new("deformation")
        .uniform(0, 0, "prepass", StageMask::VERTEX, Some(96))
        .storage_ro(0, 1, "instances", StageMask::VERTEX, Some(80))
        .utexture_2d(0, 2, "visibility_tex", StageMask::FRAGMENT)
        .vertex_entry("deformation_vs")
        .fragment_entry("deformation_fs");
    for (location, stride, step, format) in [
        (0, 24, VertexStep::Vertex, AttrFormat::Float32x3),
        (1, 16, VertexStep::Vertex, AttrFormat::Float32x4),
        (2, 4, VertexStep::Instance, AttrFormat::Uint32),
    ] {
        contract = contract.vertex_stream(
            location,
            stride,
            step,
            &[VertexAttrSpec {
                location,
                offset: 0,
                format,
            }],
        );
    }
    contract
}

#[cfg(feature = "gpu-water")]
pub fn water_contract() -> ShaderContract {
    ShaderContract::new("water")
        .uniform(0, 0, "frame", StageMask::VERTEX_FRAGMENT, Some(432))
        .storage_ro(0, 1, "cells", StageMask::VERTEX, Some(16))
        .vertex_entry("vertex")
        .fragment_entry("fragment")
}

#[cfg(feature = "particle-sprites")]
pub fn sprites_contract() -> ShaderContract {
    ShaderContract::new("sprites")
        .uniform(0, 0, "frame", StageMask::VERTEX_FRAGMENT, Some(240))
        .storage_ro(0, 1, "sprites", StageMask::VERTEX, Some(48))
        .vertex_entry("vertex")
        .fragment_entry("fragment")
        .fragment_entry("fragment_alpha_lit")
}

#[cfg(feature = "gpu-sand")]
pub const SAND_FRAME_BYTES: u64 = (16 + 2 * 8) * 16;

#[cfg(feature = "gpu-sand")]
pub fn sand_contract() -> ShaderContract {
    ShaderContract::new("sand")
        .uniform(
            0,
            0,
            "frame",
            StageMask::VERTEX_FRAGMENT | StageMask::COMPUTE,
            Some(SAND_FRAME_BYTES),
        )
        .utexture_2d(0, 1, "cells", StageMask::VERTEX | StageMask::COMPUTE)
        .storage_ro(0, 2, "packets", StageMask::VERTEX, Some(32))
        .storage_ro(0, 3, "facets", StageMask::VERTEX, Some(4))
        .storage_rw(0, 4, "baked", StageMask::COMPUTE, Some(4))
        .compute_entry("bake", [8, 8, 1])
        .vertex_entry("surface_vs")
        .fragment_entry("surface_fs")
        .vertex_entry("grain_vs")
        .fragment_entry("grain_fs")
}

#[cfg(feature = "gpu-liquid")]
pub fn liquid_contract() -> ShaderContract {
    ShaderContract::new("liquid")
        .uniform(0, 0, "frame", StageMask::VERTEX_FRAGMENT, Some(48))
        .storage_ro(0, 1, "drops", StageMask::VERTEX, Some(64))
        .texture_2d(0, 2, "scene", StageMask::FRAGMENT, false)
        .texture_2d(0, 3, "front", StageMask::FRAGMENT, false)
        .texture_2d(0, 4, "column", StageMask::FRAGMENT, false)
        .vertex_entry("vertex")
        .fragment_entry("fragment")
        .vertex_entry("screen")
        .fragment_entry("resolve")
}

/// Maximum obstacle boxes supported by `crawlers.glsl` (`boxes` has two floor
/// slots plus two vectors per block).
pub const CRAWLERS_MAX_BLOCKS: usize = 32;

/// Contract for `src/shaders/crawlers.glsl` (`crawler-view` isolated preview).
#[cfg(feature = "crawler-view")]
pub fn crawlers_contract() -> ShaderContract {
    let uniform_bytes = ((13 + 2 * (CRAWLERS_MAX_BLOCKS + 1)) * 16) as u64;
    ShaderContract::new("crawlers")
        .uniform(
            0,
            0,
            "frame",
            StageMask::VERTEX_FRAGMENT,
            Some(uniform_bytes),
        )
        .storage_ro(0, 1, "spine", StageMask::VERTEX, Some(48))
        .depth_texture_2d(1, 0, "shadow_map", StageMask::FRAGMENT)
        .comparison_sampler(1, 1, "shadow_sampler", StageMask::FRAGMENT)
        .vertex_entry("skin_vs")
        .vertex_entry("skin_depth")
        .fragment_entry("skin_fs")
        .vertex_entry("room_vs")
        .vertex_entry("room_depth")
        .fragment_entry("room_fs")
}

/// Contract for `src/shaders/debug_lines.glsl` (`debug-draw` 3D gizmo line overlay).
#[cfg(feature = "debug-draw")]
pub fn debug_lines_contract() -> ShaderContract {
    ShaderContract::new("debug_lines")
        .uniform(0, 0, "debug_u", StageMask::VERTEX, Some(64))
        .vertex_stream(
            0,
            32,
            VertexStep::Vertex,
            &[
                VertexAttrSpec {
                    location: 0,
                    offset: 0,
                    format: AttrFormat::Float32x4,
                },
                VertexAttrSpec {
                    location: 1,
                    offset: 16,
                    format: AttrFormat::Float32x4,
                },
            ],
        )
        .vertex_entry("vs")
        .fragment_entry("fs")
}

/// Contract for `src/shaders/mip_gen.glsl` (`texture-render-target` dirty-layer GPU mip generator).
#[cfg(feature = "texture-render-target")]
pub fn mip_gen_contract() -> ShaderContract {
    use vela_shader::{BindingKind, BindingSpec, SampleKind, TextureDim};
    ShaderContract::new("mip_gen")
        .with_binding(BindingSpec {
            group: 0,
            binding: 0,
            name: "src_tex".into(),
            visibility: StageMask::FRAGMENT,
            kind: BindingKind::Texture {
                dim: TextureDim::D2,
                sample: SampleKind::Float { filterable: false },
                multisampled: false,
            },
        })
        .vertex_entry("vs")
        .fragment_entry("fs")
}

/// Contract for `src/shaders/forward_ao.glsl` (`forward-ao` screen-space contact AO from depth).
#[cfg(feature = "forward-ao")]
pub fn forward_ao_contract() -> ShaderContract {
    use vela_shader::{BindingKind, BindingSpec, SampleKind, TextureDim};
    ShaderContract::new("forward_ao")
        .uniform(0, 0, "ao_u", StageMask::FRAGMENT, Some(112))
        .with_binding(BindingSpec {
            group: 0,
            binding: 1,
            name: "depth_tex".into(),
            visibility: StageMask::FRAGMENT,
            kind: BindingKind::Texture {
                dim: TextureDim::D2,
                sample: SampleKind::Float { filterable: false },
                multisampled: false,
            },
        })
        .vertex_entry("vs")
        .fragment_entry("fs")
}

/// Contract for `src/shaders/scene_pbr_transmittance.glsl` (`forward-transmittance` planar atlas projector).
#[cfg(feature = "forward-transmittance")]
pub fn scene_pbr_transmittance_contract() -> ShaderContract {
    use vela_shader::{BindingKind, BindingSpec, SampleKind, TextureDim};
    let mut contract = scene_pbr_contract();
    contract.name = "scene_pbr_transmittance".into();
    contract
        .uniform(2, 0, "sun_trans", StageMask::FRAGMENT, Some(80))
        .with_binding(BindingSpec {
            group: 2,
            binding: 1,
            name: "sun_trans_map".into(),
            visibility: StageMask::FRAGMENT,
            kind: BindingKind::Texture {
                dim: TextureDim::D2,
                sample: SampleKind::Float { filterable: true },
                multisampled: false,
            },
        })
        .sampler(2, 2, "sun_trans_sampler", StageMask::FRAGMENT)
}

/// Contract for runtime-compiled `forward-hooks` PBR shaders (`app_forward_surface` /
/// `app_sun_transmittance` / `app_forward_lighting` on Group 2).
#[cfg(feature = "forward-hooks")]
pub fn forward_pbr_hook_contract() -> ShaderContract {
    use vela_shader::{BindingKind, BindingSpec, SampleKind, TextureDim};
    scene_pbr_contract()
        .pass("forward_pbr_hook", |_| true, |_| true)
        .uniform(2, 0, "app_params", StageMask::FRAGMENT, None)
        .with_binding(BindingSpec {
            group: 2,
            binding: 1,
            name: "app_maps".into(),
            visibility: StageMask::FRAGMENT,
            kind: BindingKind::Texture {
                dim: TextureDim::D2Array,
                sample: SampleKind::Float { filterable: true },
                multisampled: false,
            },
        })
        .sampler(2, 2, "app_sampler", StageMask::FRAGMENT)
}

#[cfg(feature = "vertex-colors")]
pub fn vertex_color_contract(textured: bool) -> ShaderContract {
    let mut contract = if textured {
        scene_textured_builtin_contract()
    } else {
        scene_contract()
    };
    contract.name = if textured {
        "scene_textured_vc"
    } else {
        "scene_vc"
    }
    .into();
    with_vertex_color_stream(contract, if textured { 3 } else { 2 })
}

#[cfg(feature = "vertex-colors")]
pub fn with_vertex_color_stream(contract: ShaderContract, slot: u32) -> ShaderContract {
    contract.vertex_stream(
        slot,
        4,
        VertexStep::Vertex,
        &[VertexAttrSpec {
            location: 4,
            offset: 0,
            format: AttrFormat::Unorm8x4,
        }],
    )
}

#[cfg(all(feature = "vertex-colors", feature = "pbr"))]
pub fn colored_pbr(mut contract: ShaderContract) -> ShaderContract {
    contract.name = format!("{}_vc", contract.name).into();
    with_vertex_color_stream(contract, 3)
}

/// Extra vertex interfaces for the built-in PBR passes. Custom hooks keep their own inputs.
#[cfg(all(feature = "vertex-colors", feature = "pbr"))]
pub fn pbr_color_contracts() -> impl Iterator<Item = ShaderContract> {
    [
        scene_pbr_contract(),
        #[cfg(feature = "forward-transmittance")]
        scene_pbr_transmittance_contract(),
    ]
    .into_iter()
    .map(colored_pbr)
}

/// Include every built-in variant when building shaders or translating them for other backends.
pub fn root_contracts_with_variants() -> impl Iterator<Item = ShaderContract> {
    let contracts = all_root_contracts().into_iter();
    #[cfg(all(feature = "vertex-colors", feature = "pbr"))]
    let contracts = contracts.chain(pbr_color_contracts());
    contracts
}

/// Root crate shader contracts before the optional PBR vertex variants.
pub fn all_root_contracts() -> Vec<ShaderContract> {
    vec![
        scene_contract(),
        #[cfg(feature = "gpu-water")]
        water_contract(),
        #[cfg(feature = "gpu-liquid")]
        liquid_contract(),
        #[cfg(feature = "gpu-sand")]
        sand_contract(),
        #[cfg(feature = "particle-sprites")]
        sprites_contract(),
        #[cfg(feature = "textures")]
        scene_textured_builtin_contract(),
        #[cfg(feature = "vertex-colors")]
        vertex_color_contract(false),
        #[cfg(feature = "vertex-colors")]
        vertex_color_contract(true),
        #[cfg(feature = "texture-render-target")]
        mip_gen_contract(),
        #[cfg(feature = "pbr")]
        scene_pbr_contract(),
        #[cfg(feature = "forward-transmittance")]
        scene_pbr_transmittance_contract(),
        #[cfg(feature = "forward-ao")]
        forward_ao_contract(),
        #[cfg(feature = "gpu-skinning")]
        skinning_contract(),
        #[cfg(feature = "gpu-skinning")]
        skinning_batch_contract(),
        #[cfg(all(feature = "gpu-skinning", feature = "post"))]
        deformation_contract(),
        instance_scatter_contract(),
        #[cfg(feature = "clouds")]
        cloud_compute_contract(),
        #[cfg(feature = "clouds")]
        cloud_render_contract(),
        #[cfg(feature = "crawler-view")]
        crawlers_contract(),
        #[cfg(feature = "hud")]
        hud_contract(),
        #[cfg(feature = "hud-images")]
        hud_image_contract(),
        #[cfg(feature = "debug-draw")]
        debug_lines_contract(),
    ]
}
