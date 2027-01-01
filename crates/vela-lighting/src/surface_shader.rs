//! A function of the application inside the visibility resolve: it changes a surface before
//! any light falls on it.
//!
//! # The function
//! ```glsl
//! layout(std140, set = 2, binding = 20) uniform AppParams { vec4 dirt; } app;   // optional
//! layout(set = 2, binding = 21) uniform texture2DArray app_maps;                // optional
//! layout(set = 2, binding = 22) uniform sampler app_sampler;                    // optional
//!
//! Surface app_surface(Surface s, uint id) {
//!     float mask = textureLod(sampler2DArray(app_maps, app_sampler), vec3(s.p.xz, 0.0), 0.0).r;
//!     s.base.rgb = mix(s.base.rgb, app.dirt.rgb, mask);
//!     s.glow.w = mix(s.glow.w, app.dirt.a, mask);
//!     return s;
//! }
//! ```
//! It is called for meshes whose `SurfaceDetail` is `App(id)`, whole or in clusters, also for
//! what a screen space reflection hits. `Surface` holds the position in the world `p` and in
//! the object `object_p`, the shading normal `n` with maps applied, the colour and metalness
//! `base`, emission and roughness `glow` and the occlusion `ao` of the maps. `frame` and every
//! helper of `common.glsl` can be used, and so can the visibility buffer: `utexture2D vis_tex`
//! (`x` is 0 for the sky) and `texture2D vis_depth_tex` at `ivec2(gl_FragCoord.xy)`. There are
//! no texture coordinates and no derivatives of the surface: neighbouring pixels may show
//! another one.
//!
//! Optional defines in that same source affect the entire resolve, not just `App`:
//! `VELA_APP_MATERIAL` applies `Surface app_material(Surface s)` to every resolved
//! surface after `app_surface`. `VELA_APP_SUN` multiplies cascade visibility by
//! `float app_sun(Surface s)` clamped to [0,1]; it cannot undo an existing shadow.
//! `VELA_APP_AIR` applies `vec3 app_air(vec3 ray, float distance, vec3 hdr)` once
//! after view fog, including the sky (distance 1e20), not to secondary hits.
//! `VELA_APP_INDIRECT` calls `vec3 app_indirect(Surface s, vec3 bent, vec3 hemi)`
//! on diffuse environment light before occlusion and baked sky replacement.
//! With `sunset-clouds`, `VELA_APP_CLOUD_LIGHT` calls `vec2 app_cloud_light(vec2 p, float bias)`
//! on the moving deck instead of procedural noise. Return density including the coverage
//! bias and light in 0..1. The solar disk, horizon, atmosphere and exposure remain live.
//!
//! It changes the colour of a pixel and nothing before that: shadows, ambient occlusion and
//! the depth are those of the mesh. Frames without the HDR stage, `RenderMethod::ForwardPlus`
//! and transparent surfaces do not call it. `RenderMethod::Hybrid` resolves in a fragment
//! shader while a function is set, also with `HybridResolve::Compute`.
use crate::passes::vis_resolve_contract;
use std::borrow::Cow;
use vela_shader::{BindingKind, BindingSpec, SampleKind, ShaderContract, StageMask, TextureDim};

/// Bind group of the bindings below, shared with the visibility buffer.
pub const SURFACE_GROUP: u32 = 2;
/// A uniform buffer of any layout.
pub const PARAMS: u32 = 20;
/// A filterable 2D array.
pub const MAPS: u32 = 21;
/// The sampler of the application for [`MAPS`].
pub const SAMPLER: u32 = 22;

/// `contract` of a resolve with the bindings of the application.
pub fn with_surface_bindings(name: &'static str, contract: ShaderContract) -> ShaderContract {
    contract
        .pass(name, |_| true, |_| true)
        .uniform(
            SURFACE_GROUP,
            PARAMS,
            "app_params",
            StageMask::FRAGMENT,
            None,
        )
        .with_binding(BindingSpec {
            group: SURFACE_GROUP,
            binding: MAPS,
            name: "app_maps".into(),
            visibility: StageMask::FRAGMENT,
            kind: BindingKind::Texture {
                dim: TextureDim::D2Array,
                sample: SampleKind::Float { filterable: true },
                multisampled: false,
            },
        })
        .sampler(SURFACE_GROUP, SAMPLER, "app_sampler", StageMask::FRAGMENT)
}

pub fn surface_resolve_contract() -> ShaderContract {
    with_surface_bindings("surface_resolve", vis_resolve_contract())
}

/// The same with baked light.
#[cfg(feature = "baked-light")]
pub fn surface_resolve_baked_contract() -> ShaderContract {
    with_surface_bindings(
        "surface_resolve_baked",
        crate::baked_contracts::vis_resolve_baked_contract(),
    )
}

/// The resolve with a function of the application, in WGSL. Made by [`Self::compile`] while
/// the program runs or in its build script, with the same Cargo features either way.
#[derive(Clone, Debug)]
pub struct SurfaceShader {
    pub resolve: Cow<'static, str>,
    /// For frames that see baked light.
    #[cfg(feature = "baked-light")]
    pub resolve_baked: Cow<'static, str>,
}

/// `forward_lit.glsl` with its includes, where the source of the application goes in at
/// [`SOURCE_MARK`].
#[cfg(feature = "glsl")]
pub const RESOLVE_GLSL: &str = include_str!(concat!(env!("OUT_DIR"), "/surface_resolve.glsl"));
#[cfg(feature = "glsl")]
pub const SOURCE_MARK: &str = "VELA_APP_SURFACE_SOURCE";

#[cfg(feature = "glsl")]
impl SurfaceShader {
    /// Compile `glsl`, which defines `app_surface` as described in the [module](self).
    pub fn compile(glsl: &str) -> Result<Self, vela_shader::ShaderError> {
        let source = RESOLVE_GLSL.replace(SOURCE_MARK, glsl);
        let compile = |contract, more: &[(bool, &str)]| {
            let mut source = vela_shader::glsl::PreprocessedGlsl {
                source: source.clone(),
                included_files: Vec::new(),
            };
            source.define_enabled(&crate::LitGroup0Flags::compiled().defines());
            source.define_enabled(more);
            vela_shader::compile_preprocessed(source, contract).map(|shader| shader.wgsl)
        };
        Ok(Self {
            resolve: compile(surface_resolve_contract(), &[(true, "VELA_APP_SURFACE")])?,
            #[cfg(feature = "baked-light")]
            resolve_baked: compile(
                surface_resolve_baked_contract(),
                &[(true, "VELA_APP_SURFACE"), (true, "VELA_BAKED")],
            )?,
        })
    }
}
