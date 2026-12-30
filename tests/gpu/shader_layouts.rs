//! Rust structs written to the GPU against the structs of the shipped WGSL, by name of the field,
//! on the CPU. Two fields of one size that change places keep the size of the block and every
//! contract, so nothing else notices them. Run with `--all-features` to cover every shader here.
#![cfg(all(feature = "gpu", feature = "hdr", not(target_arch = "wasm32")))]

use anyhow::{Result, anyhow, ensure};
use naga::{AddressSpace, Module, Type, TypeInner};
use std::mem::offset_of;
use vela::{
    gpu,
    lighting::{gpu_cull::*, gpu_layouts::*, gpu_occlusion::*, volumetric_layouts::*},
};

/// A Rust struct under its name in WGSL.
pub struct Mirror {
    pub name: &'static str,
    pub size: usize,
    /// Names in WGSL and offsets in Rust.
    pub fields: Vec<(&'static str, usize)>,
}

macro_rules! mirror {
    ($rust:ty as $wgsl:literal { $($(#[$gate:meta])* $field:ident $(as $name:literal)?),* $(,)? }) => {
        Mirror {
            name: $wgsl,
            size: size_of::<$rust>(),
            fields: [$($(#[$gate])* (mirror!(@name $field $($name)?), offset_of!($rust, $field))),*].into(),
        }
    };
    (@name $field:ident $name:literal) => { $name };
    (@name $field:ident) => { stringify!($field) };
}

/// A shipped shader and the structs that only it has.
pub type Shader = (&'static str, &'static str, Vec<Mirror>);

/// Structs that the GPU itself writes, or that Rust writes as plain numbers.
pub const NO_RUST_STRUCT: [&str; 6] = [
    "Box",
    "Draw",
    "DrawArgsAtomic",
    "Spine",
    "SurfaceMaps",
    "WorkTile",
];

/// `Renderer::prepare` fills this block by index.
pub fn scene_frame() -> Mirror {
    let fields = [
        ("clip", 0),
        ("shadow", 64),
        ("eye", 128),
        ("parallel", 144),
        ("sun", 160),
        ("radiance", 176),
        ("sky", 192),
        ("ground", 208),
    ];
    Mirror {
        name: "Frame",
        size: 224,
        fields: fields.into(),
    }
}

pub fn instance() -> Mirror {
    let mut mirror = mirror!(vela::view::Instance as "Instance" {
        rows as "a", color_metallic as "base", emission_roughness as "glow",
    });
    mirror.fields.extend([("b", 16), ("c", 32)]);
    mirror
}

pub fn lit_frame() -> Mirror {
    let mirror = mirror!(LitFrameUniform as "LitFrame" {
        clip, inv_clip_rel, cascade_vp, movable_vp, movable_texel, movable_depth_bias, cascade_end,
        cascade_fade_plane, cascade_fade_inv, cascade_texel, cascade_depth_bias, view_z_row, eye,
        parallel, sun, radiance, sky, ground, shadow_tuning, viewport, z_params, grid_dims, flags,
        environment,
        #[cfg(feature = "mip-blur")] mip_blur,
        #[cfg(feature = "sunset-clouds")] sunset,
        #[cfg(feature = "ssr")] ssr,
        #[cfg(feature = "ssr")] ssr_range,
        #[cfg(feature = "transmission-shadows")] shadows as "lens_count",
        origin,
    });
    #[cfg(feature = "transmission-shadows")]
    let mirror = {
        use vela::lighting::gpu::OpticalShadows;
        let mut mirror = mirror;
        let casters = offset_of!(LitFrameUniform, shadows) + offset_of!(OpticalShadows, casters);
        mirror.fields.push(("casters", casters));
        mirror
    };
    mirror
}

/// Structs that mean the same in every shader.
pub fn shared() -> Vec<Mirror> {
    [
        instance(),
        lit_frame(),
        #[cfg(feature = "clustered-lights")]
        mirror!(vela::lighting::GpuLocalLight as "GpuLocalLight" {
            world_pos_radius, color_falloff, spot_dir_cos, attenuation,
        }),
        mirror!(GpuFogVolume as "GpuFogVolume" {
            inv_row_x, inv_row_y, inv_row_z, density_params, albedo_phase, emissive_scale, meta,
        }),
        mirror!(GpuFogUniform as "FogUniform" {
            layer0, layer1, curve_and_sky_dissolve, inscatter_params, distance_params,
            sun_phase_a, sun_phase_b, clear_and_observer, froxel_z_params, froxel_uv_clamp,
            froxel_dims, lfv_dims, vol_flags, god_ray_params, camera_depth,
        }),
        mirror!(GpuFroxelUniform as "FroxelUniform" {
            inv_clip_rel, prev_clip_rel, cascade_vp, movable_vp, cascade_end, view_z_row,
            eye_and_near, sun_dir_max, sun_rad_hist, sky_ambient, ground_ambient, froxel_z_params,
            light_z_params, jitter_and_ms, ms_params, layer0, layer1, inscatter_and_sun, phase_a,
            phase_b, froxel_dims, light_grid_dims, lfv_dims, flags, camera_depth,
        }),
        #[cfg(feature = "local-shadows")]
        mirror!(vela::lighting::gpu_local_shadows::GpuLocalShadowsUniform as "LocalShadows" {
            counts, slots,
        }),
        #[cfg(feature = "local-shadows")]
        mirror!(vela::lighting::gpu_local_shadows::GpuLocalShadowSlot as "LocalShadowSlot" {
            view_proj, apex_inv_res, params,
        }),
        // Nine `vec4` of diffuse light, then yaw, intensity and levels.
        #[cfg(feature = "ibl")]
        Mirror {
            name: "Probe",
            size: vela::lighting::gpu_ibl::ENVIRONMENT_STRIDE as usize,
            fields: [("sh", 0), ("params", 144)].into(),
        },
        mirror!(gpu::GpuClusterMeta as "GpuClusterMeta" {
            center_radius, half_xy_f16, half_z_tris_flags, vert_offset, tri_offset, cone,
            self_error, parent_error, group_id,
        }),
        #[cfg(feature = "clouds")]
        mirror!(gpu::cloud::CloudFrame as "CloudFrame" {
            view, inv_view, proj_params, viewport, sun_view, radiance, sky, ground, config,
            batch_u, batch_bounds, tuning, extra_u, tile_u,
            fog_layer0, fog_layer1, fog_inscatter, fog_distance, fog_flags,
        }),
        #[cfg(feature = "clouds")]
        mirror!(vela::cloud::CloudInstance as "CloudInstance" { pos_scale, rotation }),
        #[cfg(feature = "clouds")]
        mirror!(vela::cloud::CloudSphere as "Sphere" {
            center as "center_radius", albedo_roughness, emission_rg, emission_b_metallic, orbital,
        }),
    ]
    .into()
}

/// Shaders of `gpu::Renderer`, of the clouds and of the culling.
pub fn scene_shaders() -> Vec<Shader> {
    let dag = mirror!(DagCullParams as "DagCullParams" {
        clip, hiz_clip, hiz_view, planes, eye_lod, hiz_proj_info, hiz_near_ortho, hiz_size, state,
        stream_info, tile_reject_info,
    });
    let clusters = mirror!(ClusterCullParams as "ClusterCullParams" {
        clip, hiz_clip, hiz_view, planes, eye_lod, hiz_proj_info, hiz_near_ortho, hiz_size, state,
    });
    let compact = mirror!(CompactParams as "CompactParams" { clip, viewport, limits });
    let instances = [
        mirror!(InstCullParams as "InstCullParams" { hiz_clip, hiz_size, state, planes }),
        mirror!(GpuWholeBatch as "GpuWholeBatch" {
            draw_base, count_prefix, local_center, local_half,
        }),
    ];
    let occlusion = mirror!(OcclusionParams as "Params" { clip, size, state });
    [
        ("scene", gpu::SHADER, [scene_frame()].into()),
        #[cfg(feature = "textures")]
        (
            "scene_textured",
            gpu::textures::SHADER,
            [scene_frame()].into(),
        ),
        #[cfg(feature = "pbr")]
        ("scene_pbr", gpu::pbr::SHADER, [scene_frame()].into()),
        #[cfg(feature = "clouds")]
        (
            "cloud_compute",
            gpu::cloud::CLOUD_COMPUTE_SHADER,
            Vec::new(),
        ),
        #[cfg(feature = "clouds")]
        ("cloud_render", gpu::cloud::CLOUD_RENDER_SHADER, Vec::new()),
        ("dag_cull", DAG_CULL_SHADER, [dag].into()),
        ("cluster_cull", CLUSTER_CULL_SHADER, [clusters].into()),
        ("cluster_compact", CLUSTER_COMPACT_SHADER, [compact].into()),
        ("instance_cull", INSTANCE_CULL_SHADER, instances.into()),
        ("occlusion", OCCLUSION_SHADER, [occlusion].into()),
    ]
    .into()
}

/// Shaders of `LightingPipeline` and of the post passes.
pub fn lighting_shaders() -> Vec<Shader> {
    let prepass =
        || [mirror!(PrepassUniform as "PrepassUniform" { clip, eye, parallel, grad_scale })].into();
    let resolve = mirror!(ResolveUniform as "ResolveUniform" {
        exposure, debug_view, stage_mask, edge_aa,
    });
    [
        ("forward_lit", FORWARD_LIT_SHADER, Vec::new()),
        ("prepass", PREPASS_SHADER, prepass()),
        ("tonemap", TONEMAP_SHADER, [resolve].into()),
        #[cfg(feature = "baked-light")]
        (
            "prepass_baked",
            vela::lighting::gpu_baked::PREPASS_BAKED_SHADER,
            prepass(),
        ),
        #[cfg(feature = "baked-light")]
        (
            "vis_resolve_baked",
            vela::lighting::gpu_baked::VIS_RESOLVE_BAKED_SHADER,
            Vec::new(),
        ),
        #[cfg(all(feature = "baked-light", feature = "hdr-transparency"))]
        (
            "blend_baked",
            vela::lighting::gpu_baked_blend::BLEND_BAKED_SHADER,
            Vec::new(),
        ),
        #[cfg(feature = "csm")]
        (
            "shadow_depth",
            SHADOW_DEPTH_SHADER,
            [mirror!(ShadowViewUniform as "ShadowView" { clip, origin })].into(),
        ),
        #[cfg(feature = "gtao")]
        (
            "gtao",
            GTAO_SHADER,
            [mirror!(GtaoUniform as "GtaoUniform" {
                view_rot_x, view_rot_y, view_rot_z, inv_view_x, inv_view_y, inv_view_z,
                proj_params, viewport, tuning, counts,
            })]
            .into(),
        ),
        #[cfg(feature = "contact-shadows")]
        (
            "contact_shadows",
            CONTACT_SHADER,
            [mirror!(ContactUniform as "ContactUniform" {
                view_proj, proj, inv_view, proj_params, viewport, sun_dir, params, intensities,
            })]
            .into(),
        ),
        #[cfg(feature = "clustered-lights")]
        (
            "light_grid",
            LIGHT_GRID_SHADER,
            [mirror!(GridUniform as "GridUniform" {
                view_rot_x, view_rot_y, view_rot_z, proj_params, viewport, z_params, grid_dims,
                counts,
            })]
            .into(),
        ),
        #[cfg(feature = "volumetric-fog")]
        (
            "god_rays",
            vela::lighting::gpu_volumetric::GOD_RAYS_SHADER,
            [mirror!(GpuGodRayUniform as "GodRayUniform" {
                inv_clip_rel, cascade_vp, movable_vp, cascade_end, view_z_row, eye_and_max,
                sun_dir_g, sun_rad_ext, half_viewport, light_z_params, light_grid_dims,
                counts_and_flags, phase_a, phase_b, camera_depth,
            })]
            .into(),
        ),
        #[cfg(feature = "volumetric-fog")]
        (
            "froxel_scatter",
            vela::lighting::gpu_volumetric::FROXEL_SCATTER_SHADER,
            Vec::new(),
        ),
        #[cfg(feature = "volumetric-fog")]
        (
            "froxel_integrate",
            vela::lighting::gpu_volumetric::FROXEL_INTEGRATE_SHADER,
            Vec::new(),
        ),
        #[cfg(feature = "hdr-water")]
        (
            "water_hdr",
            vela::lighting::gpu_water::WATER_HDR_SHADER,
            [
                mirror!(vela::lighting::gpu_water::WaterHdrUniform as "WaterHdrUniform" {
                    origin_size, height_params, absorption, scatter, reflection, ripple_params,
                    depth_params, ripple_rect, optical_knobs, ambient_ssr, wave_meta, waves_a,
                    waves_b, extra_spot_pos, extra_spot_dir, extra_spot_col,
                }),
            ]
            .into(),
        ),
        #[cfg(feature = "decals")]
        (
            "decals_hdr",
            vela::lighting::gpu_decals::DECALS_HDR_SHADER,
            [
                mirror!(vela::lighting::gpu_decals::DecalsHdrUniform as "DecalsHdrUniform" {
                    params, extra_spot_pos, extra_spot_dir, extra_spot_col,
                }),
                mirror!(vela::lighting::DecalInstance as "DecalInstance" {
                    model, inv_model, color_alpha, uv_rect, material, params,
                }),
            ]
            .into(),
        ),
        #[cfg(feature = "gpu-crawlers")]
        (
            "crawlers_hdr",
            vela::lighting::gpu_crawlers::CRAWLERS_HDR_SHADER,
            [
                mirror!(vela::lighting::gpu_crawlers::CrawlerHdrUniform as "CrawlerHdrUniform" {
                    params, color_a, color_b, extra, saddle_params, style_params, clitellum,
                    core_color, extra_spot_pos, extra_spot_dir, extra_spot_col, gore_params,
                }),
                mirror!(vela::lighting::CrawlerChunkMeta as "ChunkMeta" {
                    bead_offset, bead_count, cap_flags, u_start, wound_u, wound_severity, wetness,
                    total_beads, wound_angle,
                }),
            ]
            .into(),
        ),
        #[cfg(feature = "hdr-liquid")]
        (
            "liquid_hdr",
            vela::lighting::gpu_liquid::LIQUID_HDR_SHADER,
            [
                mirror!(vela::lighting::gpu_liquid::LiquidHdrUniform as "LiquidHdrUniform" {
                    inv_view, proj_xy_spacing_ior, absorption_rough, scatter_refract,
                    optical_params, extra_spot_pos, extra_spot_dir, extra_spot_col,
                }),
            ]
            .into(),
        ),
        #[cfg(feature = "post")]
        (
            "post",
            vela::post::graph::SHADER,
            [mirror!(vela::post::FrameUniform as "Frame" {
                previous_from_current, size, clock, temporal, shutter, meter, rates, bloom,
                response, lens, film, grade, world_from_clip, eye, sun, solar, glass, water,
                optics, motion_ids, percentiles, prior, agx, water_absorption, glass_tint,
                grain_params, user_params,
            })]
            .into(),
        ),
    ]
    .into()
}

/// Structs inside the buffers of a module, each once.
pub fn buffer_structs(module: &Module) -> Vec<&Type> {
    let mut open = Vec::with_capacity(module.types.len());
    open.extend(
        module
            .global_variables
            .iter()
            .filter(|(_, g)| {
                matches!(
                    g.space,
                    AddressSpace::Uniform | AddressSpace::Storage { .. }
                )
            })
            .map(|(_, g)| g.ty),
    );
    let mut found = Vec::with_capacity(module.types.len());
    while let Some(handle) = open.pop() {
        let ty = &module.types[handle];
        match &ty.inner {
            TypeInner::Struct { members, .. } if !found.contains(&ty) => {
                open.extend(members.iter().map(|m| m.ty));
                found.push(ty);
            }
            TypeInner::Array { base, .. } => open.push(*base),
            _ => {}
        }
    }
    found
}

/// The name an author gave: the writer adds `_` after a digit, and the compiler marks atomics.
pub fn authored(name: Option<&String>) -> &str {
    let name = name.map_or("", |name| name.trim_end_matches('_'));
    name.strip_suffix("_atomic").unwrap_or(name)
}

/// Count of the structs compared, and what differs.
pub fn differences(shader: &str, wgsl: &str, mirrors: &[&Mirror]) -> Result<(usize, Vec<String>)> {
    let module = naga::front::wgsl::parse_str(wgsl).map_err(|e| anyhow!("{shader}: {e}"))?;
    let (mut compared, mut wrong) = (0, Vec::with_capacity(4));
    for ty in buffer_structs(&module) {
        let TypeInner::Struct { members, span } = &ty.inner else {
            continue;
        };
        let name = authored(ty.name.as_ref());
        let wraps_an_array = matches!(members.as_slice(), [only]
            if matches!(module.types[only.ty].inner, TypeInner::Array { .. }));
        if wraps_an_array || NO_RUST_STRUCT.contains(&name) {
            continue;
        }
        let Some(mirror) = mirrors.iter().find(|m| m.name == name) else {
            wrong.push(format!("{shader}: no Rust struct is known for `{name}`"));
            continue;
        };
        compared += 1;
        if mirror.size != *span as usize {
            let size = mirror.size;
            wrong.push(format!("{shader}: `{name}` has {span} B, in Rust {size}"));
        }
        for member in members {
            let field = authored(member.name.as_ref());
            let rust = mirror.fields.iter().find(|(name, _)| *name == field);
            let rust = rust.map(|(_, offset)| *offset);
            if rust != Some(member.offset as usize) && !field.starts_with("pad") {
                let at = member.offset;
                wrong.push(format!(
                    "{shader}: `{name}.{field}` is at {at}, in Rust {rust:?}"
                ));
            }
        }
    }
    Ok((compared, wrong))
}

#[test]
fn rust_structs_have_the_layout_of_the_shipped_shaders() -> Result<()> {
    let shared = shared();
    let (mut compared, mut wrong) = (0, Vec::with_capacity(4));
    for (shader, wgsl, own) in scene_shaders().iter().chain(&lighting_shaders()) {
        let mirrors: Vec<_> = own.iter().chain(&shared).collect();
        let (structs, lines) = differences(shader, wgsl, &mirrors)?;
        compared += structs;
        wrong.extend(lines);
    }
    println!("{compared} structs");
    ensure!(wrong.is_empty(), "{}", wrong.join("\n"));

    // Two directions that change places are noticed.
    let swapped = gpu::SHADER
        .replacen(" sun: ", " swap: ", 1)
        .replacen(" radiance: ", " sun: ", 1)
        .replacen(" swap: ", " radiance: ", 1);
    let (_, lines) = differences("swapped", &swapped, &[&scene_frame(), &instance()])?;
    ensure!(lines.len() == 2, "a swap gave {lines:?}");
    Ok(())
}
