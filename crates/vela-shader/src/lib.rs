//! Vela shader compiler & common contract crate:
//!
//! ```text
//! GLSL (#version 450) ─┐
//!                      ├─→ ShaderContract (bindings, layout, entry points) → WGSL → wgpu
//! TSL  (Rust arena)   ─┘
//! ```
//!
//! Zero external dependencies under `--no-default-features` (Contract + TSL + `NodeMaterial` + WGSL).
//! Enable `glsl` for `#version 450` GLSL preprocessing, atomic upgrading, multi-entry IR linking,
//! and Naga validation; enable `wgpu` for direct `BindGroupLayout` and fast pipeline helpers.

/// Shared GLSL header bundled with `vela-shader` (`shaders/fog.glsl`): binding-free height-fog and Gaussian haze helpers.
#[cfg(feature = "glsl")]
pub const FOG_GLSL: &str = include_str!("../shaders/fog.glsl");
/// Shared GLSL header bundled with `vela-shader` (`shaders/lighting.glsl`): tone mapping and BRDF fits.
#[cfg(feature = "glsl")]
pub const LIGHTING_GLSL: &str = include_str!("../shaders/lighting.glsl");
/// Shared GLSL header bundled with `vela-shader` (`shaders/lod.glsl`): spatial noise and LOD helpers.
#[cfg(feature = "glsl")]
pub const LOD_GLSL: &str = include_str!("../shaders/lod.glsl");
/// Shared GLSL header bundled with `vela-shader` (`shaders/material_maps.glsl`): PBR material map bindings.
#[cfg(feature = "glsl")]
pub const MATERIAL_MAPS_GLSL: &str = include_str!("../shaders/material_maps.glsl");
/// Shared GLSL header bundled with `vela-shader` (`shaders/parallax.glsl`): binding-free height-ray & self-shadow helpers.
#[cfg(feature = "glsl")]
pub const PARALLAX_GLSL: &str = include_str!("../shaders/parallax.glsl");

#[cfg(feature = "glsl")]
pub mod ir_shadow;

pub mod background;
pub mod contract;
#[cfg(feature = "wgpu")]
pub mod dispatch;
pub mod error;
pub mod features;
pub mod ggx;
#[cfg(feature = "glsl")]
pub mod glsl;
#[cfg(feature = "glsl")]
pub mod glsl_arrays;
#[cfg(feature = "glsl")]
pub mod ir_atomic;
#[cfg(feature = "glsl")]
pub mod ir_atomic_parts;
#[cfg(feature = "glsl")]
pub mod ir_calls;
#[cfg(feature = "glsl")]
pub mod ir_interface;
#[cfg(feature = "glsl")]
pub mod ir_link;
#[cfg(feature = "glsl")]
pub mod ir_misread;
#[cfg(feature = "glsl")]
pub mod ir_remap;
#[cfg(feature = "glsl")]
pub mod ir_std140;
pub mod material;
pub mod needs;
#[cfg(feature = "wgpu")]
pub mod pipeline;
#[cfg(all(feature = "wgpu", target_arch = "wasm32"))]
pub mod pipeline_web;
pub mod reflect;
#[cfg(feature = "wgpu")]
pub mod retire;
#[cfg(feature = "wgpu")]
pub mod submission;
pub mod tsl;
pub mod tsl_ctrl;
pub mod tsl_flow;
pub mod tsl_ops;
pub mod tsl_place;
pub mod tsl_wgsl;
#[cfg(feature = "wgpu")]
pub mod wgpu_ext;

#[cfg(feature = "glsl")]
pub mod ir_globals;

pub use background::Background;
#[cfg(not(target_arch = "wasm32"))]
pub use background::Warming;
pub use contract::{
    AttrFormat, BindingKind, BindingSpec, CompiledShader, EntryPointSpec, OverrideSpec, SampleKind,
    SamplerKind, ScalarKind, ShaderContract, Stage, StageMask, StageResources, StorageFormat,
    StorageTextureAccess, TextureDim, VertexAttrSpec, VertexStep, VertexStreamSpec,
};
pub use error::ShaderError;
pub use features::ShaderFeatures;
#[cfg(feature = "glsl")]
pub use glsl::{
    compile_glsl_file, compile_glsl_str, compile_preprocessed, compile_with_needs, preprocess_file,
    preprocess_file_with_includes, preprocess_str, preprocess_str_with_includes,
    shared_include_dir,
};
pub use material::{MaterialContext, NodeMaterial, VertexContext, scene_contract};
pub use needs::ShaderNeed;
#[cfg(feature = "glsl")]
pub use needs::ShaderNeeds;
#[cfg(feature = "wgpu")]
pub use pipeline::{AnyPipeline, LazyCompute, LazyPipeline, LazyRender, PipelineKind, PipelineSet};
pub use reflect::{ReflectedBlock, ReflectedMember};
#[cfg(feature = "wgpu")]
pub use retire::{Hold, Renew, Retired, first_generation, when_done};
#[cfg(feature = "wgpu")]
pub use submission::{Journal, Readback, Submission};
#[cfg(feature = "wgpu")]
pub use wgpu_ext::{
    FAST_PIPELINE_OPTIONS, WRAP_PIPELINE_OPTIONS, create_checked_shader_module,
    create_trusted_shader_module,
};

#[cfg(feature = "pipeline-cache")]
pub mod cache;
#[cfg(feature = "pipeline-cache")]
#[macro_export]
macro_rules! pipeline_cache {
    ($device:expr) => {
        $crate::cache::PipelineLibrary::current($device).as_ref()
    };
}
#[cfg(not(feature = "pipeline-cache"))]
#[macro_export]
macro_rules! pipeline_cache {
    ($device:expr) => {
        None
    };
}
