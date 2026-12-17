//! Unified GLSL (`#version 450`) and TSL (Rust arena) shader pipeline targeting Vela's
//! common [`ShaderContract`] → WGSL → `wgpu` backend.

#[cfg(all(feature = "gpu-skinning", feature = "post"))]
pub use crate::shader_contracts::deformation_contract;
#[cfg(feature = "pbr")]
pub use crate::shader_contracts::scene_pbr_contract;
#[cfg(feature = "textures")]
pub use crate::shader_contracts::scene_textured_contract;
#[cfg(feature = "gpu-skinning")]
pub use crate::shader_contracts::skinning_contract;
pub use crate::shader_contracts::{
    all_root_contracts, cloud_compute_contract, cloud_render_contract, hud_contract,
    instance_scatter_contract, scene_contract,
};
pub use vela_shader::{
    AttrFormat, BindingKind, BindingSpec, CompiledShader, EntryPointSpec, MaterialContext,
    NodeMaterial, OverrideSpec, SampleKind, SamplerKind, ScalarKind, ShaderContract, ShaderError,
    Stage, StageMask, StorageFormat, StorageTextureAccess, TextureDim, VertexAttrSpec,
    VertexContext, VertexStep, VertexStreamSpec, contract, error, material, tsl, tsl_ctrl, tsl_ops,
    tsl_wgsl,
};
#[cfg(feature = "glsl")]
pub use vela_shader::{
    compile_glsl_file, compile_glsl_str, glsl, ir_atomic, ir_calls, ir_link, ir_remap,
    preprocess_file, preprocess_str,
};

/// Direct `wgpu` helpers bridging [`ShaderContract`] and [`CompiledShader`] with fast pipeline defaults.
#[cfg(feature = "gpu")]
pub mod gpu_bridge {
    use crate::gpu::wgpu as w;
    use vela_shader::{
        AttrFormat, BindingKind, BindingSpec, CompiledShader, SampleKind, SamplerKind,
        ShaderContract, StageMask, StorageFormat, StorageTextureAccess, TextureDim, VertexStep,
    };

    /// High-performance pipeline compilation options disabling redundant workgroup zero-initialization.
    pub const FAST_PIPELINE_OPTIONS: w::PipelineCompilationOptions<'static> =
        w::PipelineCompilationOptions {
            constants: &[],
            zero_initialize_workgroup_memory: false,
        };

    /// Convert [`StageMask`] into `wgpu::ShaderStages`.
    #[inline]
    pub const fn wgpu_stages(mask: StageMask) -> w::ShaderStages {
        let mut s = w::ShaderStages::empty();
        if mask.contains(StageMask::VERTEX) {
            s = s.union(w::ShaderStages::VERTEX);
        }
        if mask.contains(StageMask::FRAGMENT) {
            s = s.union(w::ShaderStages::FRAGMENT);
        }
        if mask.contains(StageMask::COMPUTE) {
            s = s.union(w::ShaderStages::COMPUTE);
        }
        s
    }

    /// Convert [`TextureDim`] into `wgpu::TextureViewDimension`.
    #[inline]
    pub const fn wgpu_view_dim(dim: TextureDim) -> w::TextureViewDimension {
        match dim {
            TextureDim::D1 => w::TextureViewDimension::D1,
            TextureDim::D2 => w::TextureViewDimension::D2,
            TextureDim::D2Array => w::TextureViewDimension::D2Array,
            TextureDim::Cube => w::TextureViewDimension::Cube,
            TextureDim::D3 => w::TextureViewDimension::D3,
        }
    }

    /// Convert [`StorageFormat`] into `wgpu::TextureFormat`.
    #[inline]
    pub const fn wgpu_storage_format(fmt: StorageFormat) -> w::TextureFormat {
        match fmt {
            StorageFormat::R32Float => w::TextureFormat::R32Float,
            StorageFormat::R32Uint => w::TextureFormat::R32Uint,
            StorageFormat::Rg32Uint => w::TextureFormat::Rg32Uint,
            StorageFormat::Rgba8Unorm => w::TextureFormat::Rgba8Unorm,
            StorageFormat::Rgba16Float => w::TextureFormat::Rgba16Float,
            StorageFormat::Rgba32Float => w::TextureFormat::Rgba32Float,
        }
    }

    /// Convert [`AttrFormat`] into `wgpu::VertexFormat`.
    #[inline]
    pub const fn wgpu_attr_format(fmt: AttrFormat) -> w::VertexFormat {
        match fmt {
            AttrFormat::Float32 => w::VertexFormat::Float32,
            AttrFormat::Float32x2 => w::VertexFormat::Float32x2,
            AttrFormat::Float32x3 => w::VertexFormat::Float32x3,
            AttrFormat::Float32x4 => w::VertexFormat::Float32x4,
            AttrFormat::Uint32 => w::VertexFormat::Uint32,
            AttrFormat::Uint32x2 => w::VertexFormat::Uint32x2,
            AttrFormat::Uint32x4 => w::VertexFormat::Uint32x4,
            AttrFormat::Sint32 => w::VertexFormat::Sint32,
            AttrFormat::Unorm8x4 => w::VertexFormat::Unorm8x4,
        }
    }

    /// Convert [`VertexStep`] into `wgpu::VertexStepMode`.
    #[inline]
    pub const fn wgpu_step_mode(step: VertexStep) -> w::VertexStepMode {
        match step {
            VertexStep::Vertex => w::VertexStepMode::Vertex,
            VertexStep::Instance => w::VertexStepMode::Instance,
        }
    }

    /// Convert a contract [`BindingSpec`] into a `wgpu::BindGroupLayoutEntry`.
    pub fn wgpu_binding_entry(spec: &BindingSpec) -> w::BindGroupLayoutEntry {
        let ty = match &spec.kind {
            BindingKind::Uniform {
                dynamic_offset,
                min_binding_size,
                ..
            } => w::BindingType::Buffer {
                ty: w::BufferBindingType::Uniform,
                has_dynamic_offset: *dynamic_offset,
                min_binding_size: min_binding_size.and_then(w::BufferSize::new),
            },
            BindingKind::Storage {
                read_only,
                dynamic_offset,
                min_binding_size,
                ..
            } => w::BindingType::Buffer {
                ty: w::BufferBindingType::Storage {
                    read_only: *read_only,
                },
                has_dynamic_offset: *dynamic_offset,
                min_binding_size: min_binding_size.and_then(w::BufferSize::new),
            },
            BindingKind::Texture {
                dim,
                sample,
                multisampled,
            } => w::BindingType::Texture {
                sample_type: match sample {
                    SampleKind::Float { filterable } => w::TextureSampleType::Float {
                        filterable: *filterable,
                    },
                    SampleKind::Depth => w::TextureSampleType::Depth,
                    SampleKind::Uint => w::TextureSampleType::Uint,
                    SampleKind::Sint => w::TextureSampleType::Sint,
                },
                view_dimension: wgpu_view_dim(*dim),
                multisampled: *multisampled,
            },
            BindingKind::StorageTexture {
                dim,
                format,
                access,
            } => w::BindingType::StorageTexture {
                access: match access {
                    StorageTextureAccess::WriteOnly => w::StorageTextureAccess::WriteOnly,
                    StorageTextureAccess::ReadOnly => w::StorageTextureAccess::ReadOnly,
                    StorageTextureAccess::ReadWrite => w::StorageTextureAccess::ReadWrite,
                },
                format: wgpu_storage_format(*format),
                view_dimension: wgpu_view_dim(*dim),
            },
            BindingKind::Sampler(kind) => w::BindingType::Sampler(match kind {
                SamplerKind::Filtering => w::SamplerBindingType::Filtering,
                SamplerKind::NonFiltering => w::SamplerBindingType::NonFiltering,
                SamplerKind::Comparison => w::SamplerBindingType::Comparison,
            }),
        };
        w::BindGroupLayoutEntry {
            binding: spec.binding,
            visibility: wgpu_stages(spec.visibility),
            ty,
            count: None,
        }
    }

    /// Build a `wgpu::BindGroupLayout` for `group` directly from `contract`.
    pub fn bind_group_layout_from_contract(
        device: &w::Device,
        contract: &ShaderContract,
        group: u32,
        label: Option<&str>,
    ) -> w::BindGroupLayout {
        let mut entries = Vec::with_capacity(contract.bindings.len());
        for spec in &contract.bindings {
            if spec.group == group {
                entries.push(wgpu_binding_entry(spec));
            }
        }
        device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label,
            entries: &entries,
        })
    }

    /// Create a safely bounds-checked `wgpu::ShaderModule` (default for user-provided shaders).
    pub fn create_checked_shader_module(
        device: &w::Device,
        label: Option<&str>,
        wgsl: &str,
    ) -> w::ShaderModule {
        device.create_shader_module(w::ShaderModuleDescriptor {
            label,
            source: w::ShaderSource::Wgsl(wgsl.into()),
        })
    }

    /// Create an unchecked high-performance `wgpu::ShaderModule` omitting Naga's runtime bounds clamps.
    ///
    /// # Safety
    /// The caller must guarantee `wgsl` was validated against its [`ShaderContract`], every
    /// storage/texture index is explicitly bounds-checked, and every loop terminates.
    pub unsafe fn create_trusted_shader_module(
        device: &w::Device,
        label: Option<&str>,
        wgsl: &str,
    ) -> w::ShaderModule {
        // SAFETY: Caller upholds all `wgpu::ShaderRuntimeChecks::unchecked()` invariants above.
        unsafe {
            device.create_shader_module_trusted(
                w::ShaderModuleDescriptor {
                    label,
                    source: w::ShaderSource::Wgsl(wgsl.into()),
                },
                w::ShaderRuntimeChecks::unchecked(),
            )
        }
    }

    /// Create a safely checked `wgpu::ShaderModule` from a [`CompiledShader`].
    pub fn create_shader_module(
        device: &w::Device,
        compiled: &CompiledShader,
        label: Option<&str>,
    ) -> w::ShaderModule {
        create_checked_shader_module(device, label, &compiled.wgsl)
    }
}

#[cfg(feature = "gpu")]
pub use gpu_bridge::{
    FAST_PIPELINE_OPTIONS, bind_group_layout_from_contract, create_checked_shader_module,
    create_shader_module, create_trusted_shader_module, wgpu_attr_format, wgpu_binding_entry,
    wgpu_stages, wgpu_step_mode, wgpu_storage_format, wgpu_view_dim,
};
