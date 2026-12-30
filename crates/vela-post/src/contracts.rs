//! Pure-data shader contracts and GLSL wrapper helpers for `vela-post`.
//! Has zero `wgpu` dependency so build scripts can compile custom post hooks offline.
#[cfg(feature = "glsl")]
use vela_shader::{CompiledShader, ShaderError, ShaderFeatures};
use vela_shader::{ShaderContract, StageMask, StorageFormat, StorageTextureAccess};

pub const FRAME_BYTES: u64 = 37 * 16;

/// Shared read-only frame inputs. Only the meter writes a storage texture.
pub fn post_contract() -> ShaderContract {
    let both = StageMask::COMPUTE | StageMask::FRAGMENT;
    let contract = ShaderContract::new("post")
        .uniform(0, 0, "f", both, Some(FRAME_BYTES))
        .sampler(0, 1, "bilinear", both)
        .texture_2d(0, 2, "source_tex", both, true)
        .texture_2d(0, 3, "depth_tex", both, false)
        .texture_2d(0, 4, "aux_tex", StageMask::FRAGMENT, true)
        .texture_2d(0, 5, "meter_tex", both, false)
        .texture_2d(0, 6, "velocity_tex", StageMask::FRAGMENT, false)
        .utexture_2d(0, 7, "visibility_tex", StageMask::FRAGMENT)
        .storage_ro(0, 8, "motion_words", StageMask::FRAGMENT, Some(16))
        .storage_texture_2d(
            1,
            0,
            "meter_out",
            StageMask::COMPUTE,
            StorageFormat::Rgba32Float,
            StorageTextureAccess::WriteOnly,
        )
        .compute_entry("meter_cs", [16, 16, 1])
        .vertex_entry("fullscreen_vs")
        .fragment_entry("shutter_fs")
        .fragment_entry("shutter_edges_fs")
        .fragment_entry("prefilter_fs")
        .fragment_entry("reduce_fs")
        .fragment_entry("expand_fs")
        .fragment_entry("composite_fs");
    #[cfg(feature = "taa")]
    let contract = contract.fragment_entry("taa_fs");
    #[cfg(feature = "motion-vectors")]
    let contract = contract.fragment_entry("velocity_fs");
    #[cfg(all(feature = "taa", feature = "motion-vectors"))]
    let contract = contract.fragment_entry("taa_velocity_fs");
    #[cfg(feature = "taa")]
    let contract = contract.fragment_entry("taa_cover_fs");
    #[cfg(all(feature = "taa", feature = "motion-vectors"))]
    let contract = contract.fragment_entry("taa_cover_velocity_fs");
    contract
}

/// Contract for a pre-tonemap hook shader (`fullscreen_vs` + `custom_fs`) compatible with
/// `PostProcessor::set_pre_tonemap_wgsl`. Excludes group 1 (`meter_out`) so callers may attach
/// custom per-frame user uniforms/textures at `set = 1`.
pub fn pre_tonemap_contract() -> ShaderContract {
    let mut contract = post_contract();
    contract.bindings.retain(|b| b.group == 0);
    contract.entry_points.clear();
    contract
        .vertex_entry("fullscreen_vs")
        .fragment_entry("custom_fs")
}

/// Contract for a display-transform hook shader (`fullscreen_vs` + `composite_fs`) compatible
/// with `PostProcessor::set_display_transform_wgsl`. Excludes group 1 (`meter_out`) so callers
/// may attach custom per-frame user uniforms/textures at `set = 1`.
pub fn display_transform_contract() -> ShaderContract {
    let mut contract = post_contract();
    contract.bindings.retain(|b| b.group == 0);
    contract.entry_points.clear();
    contract
        .vertex_entry("fullscreen_vs")
        .fragment_entry("composite_fs")
}

/// On-disk shader include directory containing `fullscreen.glsl`, `frame.glsl`, and `composite.glsl`
/// so build scripts can compile pre-tonemap and display-transform hooks via `vela-shader` without
/// pulling `wgpu` into `[build-dependencies]`.
pub const fn post_shader_include_dir() -> &'static str {
    concat!(env!("CARGO_MANIFEST_DIR"), "/src/shaders")
}

/// Wrap a GLSL function body (`vec3 radiance, vec2 uv` in scope) into a complete `#version 450`
/// pre-tonemap shader source for build-time compilation against [`pre_tonemap_contract`].
pub fn pre_tonemap_glsl_source(body: &str) -> String {
    format!(
        r#"#version 450
#include "fullscreen.glsl"
#ifdef STAGE_FRAGMENT
#include "frame.glsl"
vec3 custom_tonemap(vec3 radiance, vec2 uv) {{ {body} }}
void main() {{ o_color = vec4(clamp(custom_tonemap(source(v_uv),v_uv),vec3(-65504.0),vec3(65504.0)),1.0); }}
#endif"#
    )
}

/// Wrap a GLSL display-transform body (`vec3 color, vec2 uv` in scope) into a complete `#version 450`
/// composite shader source for build-time compilation against [`display_transform_contract`].
pub fn display_transform_glsl_source(body: &str) -> String {
    format!(
        r#"#version 450
#define VELA_DISPLAY_TRANSFORM
#include "fullscreen.glsl"
#ifdef STAGE_FRAGMENT
#include "frame.glsl"
vec3 display_transform(vec3 color, vec2 uv) {{ {body} }}
#include "composite.glsl"
#endif"#
    )
}

/// Compile a GLSL function body with `vec3 radiance` and `vec2 uv` in scope. Needs no GPU device.
#[cfg(feature = "glsl")]
pub fn custom_tonemap_shader(body: &str) -> Result<CompiledShader, ShaderError> {
    custom_tonemap_shader_with(body, ShaderFeatures::DEFAULT)
}

/// [`custom_tonemap_shader`] for a device with `features`.
#[cfg(feature = "glsl")]
pub fn custom_tonemap_shader_with(
    body: &str,
    features: ShaderFeatures,
) -> Result<CompiledShader, ShaderError> {
    let glsl = pre_tonemap_glsl_source(body);
    vela_shader::compile_glsl_str(
        &glsl,
        &[
            ("fullscreen.glsl", include_str!("shaders/fullscreen.glsl")),
            ("frame.glsl", include_str!("shaders/frame.glsl")),
        ],
        pre_tonemap_contract().features(features),
    )
}

/// Compile a GLSL display-transform body with exposed/bloomed/graded linear HDR
/// `vec3 color` and lens-warped `vec2 uv` in scope, replacing the built-in
/// filmic/AgX transform inside the final composite pass. Needs no GPU device.
#[cfg(feature = "glsl")]
pub fn display_transform_shader(body: &str) -> Result<CompiledShader, ShaderError> {
    display_transform_shader_with(body, ShaderFeatures::DEFAULT)
}

/// [`display_transform_shader`] for a device with `features`.
#[cfg(feature = "glsl")]
pub fn display_transform_shader_with(
    body: &str,
    features: ShaderFeatures,
) -> Result<CompiledShader, ShaderError> {
    let glsl = display_transform_glsl_source(body);
    vela_shader::compile_glsl_str(
        &glsl,
        &[
            ("fullscreen.glsl", include_str!("shaders/fullscreen.glsl")),
            ("frame.glsl", include_str!("shaders/frame.glsl")),
            ("composite.glsl", include_str!("shaders/composite.glsl")),
        ],
        display_transform_contract().features(features),
    )
}
