//! Unified GLSL (`#version 450`) and TSL (Rust arena) shader pipeline targeting Vela's
//! common [`ShaderContract`] → WGSL → `wgpu` backend.

#[cfg(feature = "debug-draw")]
pub use crate::shader_contracts::debug_lines_contract;
#[cfg(all(feature = "gpu-skinning", feature = "post"))]
pub use crate::shader_contracts::deformation_contract;
#[cfg(feature = "forward-ao")]
pub use crate::shader_contracts::forward_ao_contract;
#[cfg(feature = "forward-hooks")]
pub use crate::shader_contracts::forward_pbr_hook_contract;
#[cfg(feature = "hud")]
pub use crate::shader_contracts::hud_contract;
#[cfg(feature = "texture-render-target")]
pub use crate::shader_contracts::mip_gen_contract;
#[cfg(feature = "pbr")]
pub use crate::shader_contracts::scene_pbr_contract;
#[cfg(feature = "forward-transmittance")]
pub use crate::shader_contracts::scene_pbr_transmittance_contract;
pub use crate::shader_contracts::{all_root_contracts, instance_scatter_contract, scene_contract};
#[cfg(feature = "clouds")]
pub use crate::shader_contracts::{cloud_compute_contract, cloud_render_contract};
#[cfg(feature = "textures")]
pub use crate::shader_contracts::{scene_textured_builtin_contract, scene_textured_contract};
#[cfg(feature = "gpu-skinning")]
pub use crate::shader_contracts::{skinning_batch_contract, skinning_contract};
pub use vela_shader::{
    AttrFormat, BindingKind, BindingSpec, CompiledShader, EntryPointSpec, MaterialContext,
    NodeMaterial, OverrideSpec, ReflectedBlock, ReflectedMember, SampleKind, SamplerKind,
    ScalarKind, ShaderContract, ShaderError, ShaderFeatures, ShaderNeed, Stage, StageMask,
    StageResources, StorageFormat, StorageTextureAccess, TextureDim, VertexAttrSpec, VertexContext,
    VertexStep, VertexStreamSpec, contract, error, features, ggx, material, needs, reflect, tsl,
    tsl_ctrl, tsl_ops, tsl_wgsl,
};
#[cfg(feature = "glsl")]
pub use vela_shader::{
    FOG_GLSL, LIGHTING_GLSL, LOD_GLSL, MATERIAL_MAPS_GLSL, PARALLAX_GLSL, ShaderNeeds,
    compile_glsl_file, compile_glsl_str, compile_preprocessed, compile_with_needs, glsl, ir_atomic,
    ir_calls, ir_link, ir_remap, preprocess_file, preprocess_file_with_includes, preprocess_str,
    preprocess_str_with_includes, shared_include_dir,
};

/// Direct `wgpu` helpers bridging [`ShaderContract`] and [`CompiledShader`] with fast pipeline defaults.
#[cfg(feature = "gpu")]
pub mod gpu_bridge {
    use crate::gpu::wgpu as w;
    use vela_shader::{CompiledShader, ShaderContract};

    pub use vela_shader::dispatch::{ROW_WORKGROUPS, dispatch_threads};
    pub use vela_shader::pipeline::{
        AnyPipeline, LazyCompute, LazyPipeline, LazyRender, PipelineKind, PipelineSet, stalls,
    };
    pub use vela_shader::wgpu_ext::{
        FAST_PIPELINE_OPTIONS, WRAP_PIPELINE_OPTIONS, create_checked_shader_module,
        create_trusted_shader_module, wgpu_attr_format, wgpu_binding_entry, wgpu_stages,
        wgpu_step_mode, wgpu_storage_format, wgpu_view_dim,
    };

    /// Build a `wgpu::BindGroupLayout` for `group` directly from `contract`.
    pub fn bind_group_layout_from_contract(
        device: &w::Device,
        contract: &ShaderContract,
        group: u32,
        label: Option<&str>,
    ) -> w::BindGroupLayout {
        contract.create_bind_group_layout(device, group, label)
    }

    /// Create a safely checked `wgpu::ShaderModule` from a [`CompiledShader`].
    pub fn create_shader_module(
        device: &w::Device,
        compiled: &CompiledShader,
        label: Option<&str>,
    ) -> w::ShaderModule {
        compiled.create_shader_module(device, label)
    }
}

#[cfg(feature = "gpu")]
pub use gpu_bridge::{
    FAST_PIPELINE_OPTIONS, WRAP_PIPELINE_OPTIONS, bind_group_layout_from_contract,
    create_checked_shader_module, create_shader_module, create_trusted_shader_module,
    wgpu_attr_format, wgpu_binding_entry, wgpu_stages, wgpu_step_mode, wgpu_storage_format,
    wgpu_view_dim,
};
