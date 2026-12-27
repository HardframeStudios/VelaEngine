//! Direct `wgpu` 30 bridge for [`ShaderContract`] and [`CompiledShader`]:
//! - Zero-overhead bind-group-layout generation from [`ShaderContract`]
//! - [`FAST_PIPELINE_OPTIONS`] disabling redundant workgroup zero-initialization
//! - Safe checked shader creation and documented trusted shader creation (`ShaderRuntimeChecks::unchecked`).

use crate::contract::{
    AttrFormat, BindingKind, BindingSpec, CompiledShader, SampleKind, SamplerKind, ShaderContract,
    StageMask, StorageFormat, StorageTextureAccess, TextureDim, VertexStep,
};
use crate::error::ShaderError;
use crate::features::ShaderFeatures;
#[cfg(not(target_arch = "wasm32"))]
use std::task::{Context, Poll, Waker};
use wgpu as w;

/// High-performance pipeline compilation options for verified shaders that explicitly initialize
/// any `var<workgroup>` elements before reading them, eliminating Naga's injected workgroup
/// zero-fill loop and extra startup `workgroupBarrier()`.
pub const FAST_PIPELINE_OPTIONS: w::PipelineCompilationOptions<'static> =
    w::PipelineCompilationOptions {
        constants: &[],
        zero_initialize_workgroup_memory: false,
    };

/// [`FAST_PIPELINE_OPTIONS`] for shaders with `material_maps.glsl` whose table has maps that
/// mirror or hold their edge. Without it they repeat.
pub const WRAP_PIPELINE_OPTIONS: w::PipelineCompilationOptions<'static> =
    w::PipelineCompilationOptions {
        constants: &[("100", 1.)],
        zero_initialize_workgroup_memory: false,
    };

/// Convert [`StageMask`] to `wgpu::ShaderStages`.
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

/// Convert [`TextureDim`] to `wgpu::TextureViewDimension`.
#[inline]
pub const fn wgpu_view_dim(dim: TextureDim) -> w::TextureViewDimension {
    match dim {
        TextureDim::D1 => w::TextureViewDimension::D1,
        TextureDim::D2 => w::TextureViewDimension::D2,
        TextureDim::D2Array => w::TextureViewDimension::D2Array,
        TextureDim::Cube => w::TextureViewDimension::Cube,
        TextureDim::CubeArray => w::TextureViewDimension::CubeArray,
        TextureDim::D3 => w::TextureViewDimension::D3,
    }
}

/// Convert [`StorageFormat`] to `wgpu::TextureFormat`.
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

/// Convert [`AttrFormat`] to `wgpu::VertexFormat`.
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
        #[cfg(feature = "packed-vertices")]
        AttrFormat::Snorm8x4 => w::VertexFormat::Snorm8x4,
        #[cfg(feature = "packed-vertices")]
        AttrFormat::Uint16x4 => w::VertexFormat::Uint16x4,
        #[cfg(feature = "packed-vertices")]
        AttrFormat::Float16x2 => w::VertexFormat::Float16x2,
    }
}

/// Convert [`VertexStep`] to `wgpu::VertexStepMode`.
#[inline]
pub const fn wgpu_step_mode(step: VertexStep) -> w::VertexStepMode {
    match step {
        VertexStep::Vertex => w::VertexStepMode::Vertex,
        VertexStep::Instance => w::VertexStepMode::Instance,
    }
}

/// Convert one [`BindingSpec`] into a `wgpu::BindGroupLayoutEntry`.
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

/// The error of the innermost scope. Outside a browser the answer is there at once.
#[cfg(not(target_arch = "wasm32"))]
pub fn scope_error(scope: w::ErrorScopeGuard) -> Option<w::Error> {
    let answer = std::pin::pin!(scope.pop());
    match answer.poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(error) => error,
        Poll::Pending => None,
    }
}

/// The parts of [`ShaderFeatures::DEFAULT`] that `error` of a device names, in the words of naga.
pub fn missing_in(error: &str) -> ShaderFeatures {
    [
        (ShaderFeatures::MULTISAMPLED_SHADING, "MULTISAMPLED_SHADING"),
        (ShaderFeatures::CUBE_ARRAY_TEXTURES, "CUBE_ARRAY_TEXTURES"),
        (
            ShaderFeatures::SHADER_F16_IN_F32,
            "SHADER_FLOAT16_IN_FLOAT32",
        ),
    ]
    .into_iter()
    .filter(|(_, name)| error.contains(name))
    .fold(ShaderFeatures::NONE, |all, (one, _)| all.union(one))
}

/// Call `create` with `label`. If the device refuses the shader for want of a part of
/// [`ShaderFeatures::DEFAULT`], the label in the error, or in the panic without a handler, says
/// so: `wgpu` names the shader by its label only. The error goes where it went without this.
/// In a browser the answer comes later, and in the words of the browser.
pub fn create_named_module(
    device: &w::Device,
    label: Option<&str>,
    create: impl Fn(Option<&str>) -> w::ShaderModule,
) -> w::ShaderModule {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = device;
        create(label)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let scope = device.push_error_scope(w::ErrorFilter::Validation);
        let module = create(label);
        let Some(error) = scope_error(scope) else {
            return module;
        };
        // The scope has taken the error. Once more for whoever handles errors of the device.
        let missing = missing_in(&error.to_string());
        if missing.is_empty() {
            return create(label);
        }
        let label = label.unwrap_or("shader");
        create(Some(&format!(
            "{label} (needs {missing}, which this graphics card lacks: \
             see vela::gpu::check_adapter)"
        )))
    }
}

/// Create a `wgpu::ShaderModule` with standard WebGPU runtime bounds checks (safe for any WGSL).
pub fn create_checked_shader_module(
    device: &w::Device,
    label: Option<&str>,
    wgsl: &str,
) -> w::ShaderModule {
    create_named_module(device, label, |label| {
        device.create_shader_module(w::ShaderModuleDescriptor {
            label,
            source: w::ShaderSource::Wgsl(wgsl.into()),
        })
    })
}

/// Create a `wgpu::ShaderModule` with `wgpu::ShaderRuntimeChecks::unchecked()`, omitting Naga's
/// injected per-access storage/texture bounds-check clamps and loop-bounding wrappers.
///
/// # Safety
/// The caller must guarantee that:
/// 1. `wgsl` has already been validated by Naga (e.g. build-time compiled via `vela-shader`).
/// 2. Every buffer/storage/texture index in the shader is explicitly bounds-checked against
///    bound resource sizes and every loop terminates, so no out-of-bounds memory access or
///    infinite loop can occur on the GPU.
pub unsafe fn create_trusted_shader_module(
    device: &w::Device,
    label: Option<&str>,
    wgsl: &str,
) -> w::ShaderModule {
    create_named_module(device, label, |label| {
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
    })
}

impl ShaderContract {
    /// Collect all `wgpu::BindGroupLayoutEntry` definitions for bind group `group`.
    pub fn bind_group_layout_entries(&self, group: u32) -> Vec<w::BindGroupLayoutEntry> {
        let mut out = Vec::with_capacity(self.bindings.len());
        for spec in &self.bindings {
            if spec.group == group {
                out.push(wgpu_binding_entry(spec));
            }
        }
        out
    }

    /// Create a `wgpu::BindGroupLayout` for bind group `group` directly from this contract.
    pub fn create_bind_group_layout(
        &self,
        device: &w::Device,
        group: u32,
        label: Option<&str>,
    ) -> w::BindGroupLayout {
        let entries = self.bind_group_layout_entries(group);
        device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label,
            entries: &entries,
        })
    }
}

impl CompiledShader {
    /// Create a safely bounds-checked `wgpu::ShaderModule` from this compiled WGSL shader.
    pub fn create_shader_module(&self, device: &w::Device, label: Option<&str>) -> w::ShaderModule {
        create_checked_shader_module(device, label, &self.wgsl)
    }

    /// [`Self::create_shader_module`] with an error of ours if the device refuses the shader.
    /// Some devices lack even a part of [`ShaderFeatures::DEFAULT`] and do not tell. In a browser
    /// the answer comes later, to the error handler of the device.
    pub fn try_create_shader_module(
        &self,
        device: &w::Device,
        label: Option<&str>,
    ) -> Result<w::ShaderModule, ShaderError> {
        #[cfg(target_arch = "wasm32")]
        return Ok(self.create_shader_module(device, label));
        #[cfg(not(target_arch = "wasm32"))]
        {
            let scope = device.push_error_scope(w::ErrorFilter::Validation);
            let module = device.create_shader_module(w::ShaderModuleDescriptor {
                label,
                source: w::ShaderSource::Wgsl(self.wgsl.as_ref().into()),
            });
            match scope_error(scope) {
                Some(error) => Err(self.refused(&error)),
                None => Ok(module),
            }
        }
    }

    /// Says what `error` of a device means for this shader.
    pub fn refused(&self, error: &w::Error) -> ShaderError {
        let name = &self.contract.name;
        #[cfg(feature = "glsl")]
        {
            let allowed = self.contract.features.capabilities();
            let check = |capabilities| crate::features::parse_wgsl(&self.wgsl, capabilities);
            let needs = ShaderFeatures::needed(allowed, check);
            if !needs.is_empty() {
                return ShaderError::Validation(format!(
                    "the device refuses contract `{name}`, which needs {}: {error}",
                    needs.join(", ")
                ));
            }
        }
        ShaderError::Validation(format!("the device refuses contract `{name}`: {error}"))
    }

    /// Create an unchecked high-performance `wgpu::ShaderModule` for trusted pre-validated shaders.
    ///
    /// # Safety
    /// Every buffer/texture access in this shader must be explicitly bounds-guarded and all loops
    /// must terminate (see [`create_trusted_shader_module`]).
    pub unsafe fn create_shader_module_fast(
        &self,
        device: &w::Device,
        label: Option<&str>,
    ) -> w::ShaderModule {
        // SAFETY: Caller guarantees bounds safety and loop termination for this compiled shader.
        unsafe { create_trusted_shader_module(device, label, &self.wgsl) }
    }
}
