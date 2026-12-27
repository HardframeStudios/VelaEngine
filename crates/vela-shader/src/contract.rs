//! Common shader contract describing resource bindings, buffer/vertex layouts,
//! specialization overrides, and entry points shared by GLSL, TSL, WGSL, and `wgpu`.

use crate::{error::ShaderError, features::ShaderFeatures};
use std::{
    borrow::Cow,
    ops::{BitAnd, BitOr},
    path::{Path, PathBuf},
};

/// Bitmask of shader stages that may access a resource binding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct StageMask(pub u8);

impl StageMask {
    pub const NONE: Self = Self(0);
    pub const VERTEX: Self = Self(1);
    pub const FRAGMENT: Self = Self(2);
    pub const COMPUTE: Self = Self(4);
    pub const VERTEX_FRAGMENT: Self = Self(1 | 2);
    pub const ALL: Self = Self(1 | 2 | 4);

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl BitOr for StageMask {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitAnd for StageMask {
    type Output = Self;

    #[inline]
    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

/// Shader pipeline stage for an entry point.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    Vertex,
    Fragment,
    Compute([u32; 3]),
}

impl Stage {
    #[inline]
    pub const fn as_mask(self) -> StageMask {
        match self {
            Self::Vertex => StageMask::VERTEX,
            Self::Fragment => StageMask::FRAGMENT,
            Self::Compute(_) => StageMask::COMPUTE,
        }
    }

    #[inline]
    pub const fn macro_name(self) -> &'static str {
        match self {
            Self::Vertex => "STAGE_VERTEX",
            Self::Fragment => "STAGE_FRAGMENT",
            Self::Compute(_) => "STAGE_COMPUTE",
        }
    }
}

/// Texture view dimensionality for texture and storage-texture bindings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureDim {
    D1,
    D2,
    D2Array,
    Cube,
    CubeArray,
    D3,
}

/// Sampled texture value class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SampleKind {
    Float { filterable: bool },
    Depth,
    Uint,
    Sint,
}

/// Texel format of a storage texture binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StorageFormat {
    R32Float,
    R32Uint,
    Rg32Uint,
    Rgba8Unorm,
    Rgba16Float,
    Rgba32Float,
}

impl StorageFormat {
    pub const fn wgsl_name(self) -> &'static str {
        match self {
            Self::R32Float => "r32float",
            Self::R32Uint => "r32uint",
            Self::Rg32Uint => "rg32uint",
            Self::Rgba8Unorm => "rgba8unorm",
            Self::Rgba16Float => "rgba16float",
            Self::Rgba32Float => "rgba32float",
        }
    }
}

/// Access mode of a storage texture binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StorageTextureAccess {
    WriteOnly,
    ReadOnly,
    ReadWrite,
}

impl StorageTextureAccess {
    pub const fn wgsl_name(self) -> &'static str {
        match self {
            Self::WriteOnly => "write",
            Self::ReadOnly => "read",
            Self::ReadWrite => "read_write",
        }
    }
}

/// Sampler filtering / comparison kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SamplerKind {
    Filtering,
    NonFiltering,
    Comparison,
}

/// Scalar type for specialization overrides.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScalarKind {
    Bool,
    I32,
    U32,
    F32,
}

impl ScalarKind {
    pub const fn wgsl_name(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::I32 => "i32",
            Self::U32 => "u32",
            Self::F32 => "f32",
        }
    }
}

/// Vertex buffer stepping mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VertexStep {
    Vertex,
    Instance,
}

/// Vertex attribute format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttrFormat {
    Float32,
    Float32x2,
    Float32x3,
    Float32x4,
    Uint32,
    Uint32x2,
    Uint32x4,
    Sint32,
    Unorm8x4,
    /// Four signed normalized bytes fetched as `vec4`.
    #[cfg(feature = "packed-vertices")]
    Snorm8x4,
    /// Four unsigned 16-bit integers fetched as `uvec4`, without normalization.
    #[cfg(feature = "packed-vertices")]
    Uint16x4,
    /// Two binary16 values fetched as `vec2`; no shader f16 support needed.
    #[cfg(feature = "packed-vertices")]
    Float16x2,
}

/// One attribute within a [`VertexStreamSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VertexAttrSpec {
    pub location: u32,
    pub offset: u64,
    pub format: AttrFormat,
}

/// One vertex or instance buffer stream in a [`ShaderContract`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct VertexStreamSpec {
    pub slot: u32,
    pub stride: u64,
    pub step: VertexStep,
    pub attributes: Vec<VertexAttrSpec>,
}

/// Pipeline-overridable constant declaration (`override` in WGSL).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct OverrideSpec {
    pub name: Cow<'static, str>,
    pub id: Option<u16>,
    pub ty: ScalarKind,
}

/// Resource type and layout details for a single `@group(G) @binding(B)` slot.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum BindingKind {
    Uniform {
        size_bytes: Option<u64>,
        dynamic_offset: bool,
        min_binding_size: Option<u64>,
    },
    Storage {
        read_only: bool,
        stride_bytes: Option<u64>,
        /// Upgrade entire scalar/array element type to `atomic<u32|i32>` in GLSL IR.
        atomic: bool,
        /// Struct member indices inside an array-of-struct storage buffer to upgrade to atomic.
        atomic_fields: &'static [u32],
        dynamic_offset: bool,
        min_binding_size: Option<u64>,
    },
    Texture {
        dim: TextureDim,
        sample: SampleKind,
        multisampled: bool,
    },
    StorageTexture {
        dim: TextureDim,
        format: StorageFormat,
        access: StorageTextureAccess,
    },
    Sampler(SamplerKind),
}

/// One resource binding slot in a [`ShaderContract`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BindingSpec {
    pub group: u32,
    pub binding: u32,
    pub name: Cow<'static, str>,
    pub visibility: StageMask,
    pub kind: BindingKind,
}

/// One entry point declared by a [`ShaderContract`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EntryPointSpec {
    pub name: Cow<'static, str>,
    pub stage: Stage,
    /// Enforce `@invariant @builtin(position)` on vertex position output.
    pub invariant_position: bool,
}

/// How many resources one shader stage of a pipeline binds. A device limits each of them,
/// and WebGPU counts every binding of the layout, whether the shader reads it or not.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct StageResources {
    pub sampled_textures: u32,
    pub samplers: u32,
    pub storage_buffers: u32,
    pub storage_textures: u32,
    pub uniform_buffers: u32,
}

impl StageResources {
    /// Enough of each resource for both `self` and `other`, when they are different pipelines.
    pub fn max(self, other: Self) -> Self {
        Self {
            sampled_textures: self.sampled_textures.max(other.sampled_textures),
            samplers: self.samplers.max(other.samplers),
            storage_buffers: self.storage_buffers.max(other.storage_buffers),
            storage_textures: self.storage_textures.max(other.storage_textures),
            uniform_buffers: self.uniform_buffers.max(other.uniform_buffers),
        }
    }
}

/// Unified contract between CPU (`wgpu`) and GPU shaders authored in GLSL or TSL.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ShaderContract {
    pub name: Cow<'static, str>,
    pub bindings: Vec<BindingSpec>,
    pub vertex_buffers: Vec<VertexStreamSpec>,
    pub overrides: Vec<OverrideSpec>,
    pub entry_points: Vec<EntryPointSpec>,
    /// What the shader may use beyond plain WebGPU.
    pub features: ShaderFeatures,
}

impl ShaderContract {
    pub fn new(name: impl Into<Cow<'static, str>>) -> Self {
        Self {
            name: name.into(),
            bindings: Vec::with_capacity(12),
            vertex_buffers: Vec::with_capacity(2),
            overrides: Vec::with_capacity(4),
            entry_points: Vec::with_capacity(4),
            features: ShaderFeatures::DEFAULT,
        }
    }

    /// Let the shader use `features` in place of [`ShaderFeatures::DEFAULT`], for a device that
    /// has them: `device.features().into()` at run time, constants in a build script.
    pub fn features(mut self, features: ShaderFeatures) -> Self {
        self.features = features;
        self
    }

    pub fn with_binding(mut self, spec: BindingSpec) -> Self {
        self.bindings.push(spec);
        self
    }

    /// One pass of a shader that serves several: its entry points and the bindings its
    /// pipeline layout holds.
    pub fn pass(
        mut self,
        name: impl Into<Cow<'static, str>>,
        entries: impl Fn(&str) -> bool,
        binds: impl Fn(&BindingSpec) -> bool,
    ) -> Self {
        self.name = name.into();
        self.entry_points.retain(|entry| entries(&entry.name));
        self.bindings.retain(binds);
        self
    }

    /// Resources visible to `stage` when one pipeline layout holds every binding.
    pub fn stage_resources(&self, stage: StageMask) -> StageResources {
        let mut count = StageResources::default();
        for spec in &self.bindings {
            if spec.visibility.contains(stage) {
                *match spec.kind {
                    BindingKind::Uniform { .. } => &mut count.uniform_buffers,
                    BindingKind::Storage { .. } => &mut count.storage_buffers,
                    BindingKind::Texture { .. } => &mut count.sampled_textures,
                    BindingKind::StorageTexture { .. } => &mut count.storage_textures,
                    BindingKind::Sampler(_) => &mut count.samplers,
                } += 1;
            }
        }
        count
    }

    /// The most of each resource that any one stage binds.
    pub fn resources(&self) -> StageResources {
        [StageMask::VERTEX, StageMask::FRAGMENT, StageMask::COMPUTE]
            .into_iter()
            .map(|stage| self.stage_resources(stage))
            .fold(StageResources::default(), StageResources::max)
    }

    pub fn uniform(
        mut self,
        group: u32,
        binding: u32,
        name: impl Into<Cow<'static, str>>,
        visibility: StageMask,
        size_bytes: Option<u64>,
    ) -> Self {
        self.bindings.push(BindingSpec {
            group,
            binding,
            name: name.into(),
            visibility,
            kind: BindingKind::Uniform {
                size_bytes,
                dynamic_offset: false,
                min_binding_size: None,
            },
        });
        self
    }

    pub fn uniform_dynamic(
        mut self,
        group: u32,
        binding: u32,
        name: impl Into<Cow<'static, str>>,
        visibility: StageMask,
        size_bytes: u64,
    ) -> Self {
        self.bindings.push(BindingSpec {
            group,
            binding,
            name: name.into(),
            visibility,
            kind: BindingKind::Uniform {
                size_bytes: Some(size_bytes),
                dynamic_offset: true,
                min_binding_size: Some(size_bytes),
            },
        });
        self
    }

    pub fn storage_ro(
        mut self,
        group: u32,
        binding: u32,
        name: impl Into<Cow<'static, str>>,
        visibility: StageMask,
        stride_bytes: Option<u64>,
    ) -> Self {
        self.bindings.push(BindingSpec {
            group,
            binding,
            name: name.into(),
            visibility,
            kind: BindingKind::Storage {
                read_only: true,
                stride_bytes,
                atomic: false,
                atomic_fields: &[],
                dynamic_offset: false,
                min_binding_size: None,
            },
        });
        self
    }

    pub fn storage_rw(
        mut self,
        group: u32,
        binding: u32,
        name: impl Into<Cow<'static, str>>,
        visibility: StageMask,
        stride_bytes: Option<u64>,
    ) -> Self {
        self.bindings.push(BindingSpec {
            group,
            binding,
            name: name.into(),
            visibility,
            kind: BindingKind::Storage {
                read_only: false,
                stride_bytes,
                atomic: false,
                atomic_fields: &[],
                dynamic_offset: false,
                min_binding_size: None,
            },
        });
        self
    }

    pub fn storage_atomic(
        mut self,
        group: u32,
        binding: u32,
        name: impl Into<Cow<'static, str>>,
        visibility: StageMask,
    ) -> Self {
        self.bindings.push(BindingSpec {
            group,
            binding,
            name: name.into(),
            visibility,
            kind: BindingKind::Storage {
                read_only: false,
                stride_bytes: Some(4),
                atomic: true,
                atomic_fields: &[],
                dynamic_offset: false,
                min_binding_size: None,
            },
        });
        self
    }

    pub fn storage_atomic_fields(
        mut self,
        group: u32,
        binding: u32,
        name: impl Into<Cow<'static, str>>,
        visibility: StageMask,
        stride_bytes: u64,
        atomic_fields: &'static [u32],
    ) -> Self {
        self.bindings.push(BindingSpec {
            group,
            binding,
            name: name.into(),
            visibility,
            kind: BindingKind::Storage {
                read_only: false,
                stride_bytes: Some(stride_bytes),
                atomic: false,
                atomic_fields,
                dynamic_offset: false,
                min_binding_size: None,
            },
        });
        self
    }

    pub fn texture_2d(
        mut self,
        group: u32,
        binding: u32,
        name: impl Into<Cow<'static, str>>,
        visibility: StageMask,
        filterable: bool,
    ) -> Self {
        self.bindings.push(BindingSpec {
            group,
            binding,
            name: name.into(),
            visibility,
            kind: BindingKind::Texture {
                dim: TextureDim::D2,
                sample: SampleKind::Float { filterable },
                multisampled: false,
            },
        });
        self
    }

    pub fn texture_3d(
        mut self,
        group: u32,
        binding: u32,
        name: impl Into<Cow<'static, str>>,
        visibility: StageMask,
        filterable: bool,
    ) -> Self {
        self.bindings.push(BindingSpec {
            group,
            binding,
            name: name.into(),
            visibility,
            kind: BindingKind::Texture {
                dim: TextureDim::D3,
                sample: SampleKind::Float { filterable },
                multisampled: false,
            },
        });
        self
    }

    pub fn utexture_2d(
        mut self,
        group: u32,
        binding: u32,
        name: impl Into<Cow<'static, str>>,
        visibility: StageMask,
    ) -> Self {
        self.bindings.push(BindingSpec {
            group,
            binding,
            name: name.into(),
            visibility,
            kind: BindingKind::Texture {
                dim: TextureDim::D2,
                sample: SampleKind::Uint,
                multisampled: false,
            },
        });
        self
    }

    pub fn depth_texture_2d(
        mut self,
        group: u32,
        binding: u32,
        name: impl Into<Cow<'static, str>>,
        visibility: StageMask,
    ) -> Self {
        self.bindings.push(BindingSpec {
            group,
            binding,
            name: name.into(),
            visibility,
            kind: BindingKind::Texture {
                dim: TextureDim::D2,
                sample: SampleKind::Depth,
                multisampled: false,
            },
        });
        self
    }

    pub fn depth_texture_2d_array(
        mut self,
        group: u32,
        binding: u32,
        name: impl Into<Cow<'static, str>>,
        visibility: StageMask,
    ) -> Self {
        self.bindings.push(BindingSpec {
            group,
            binding,
            name: name.into(),
            visibility,
            kind: BindingKind::Texture {
                dim: TextureDim::D2Array,
                sample: SampleKind::Depth,
                multisampled: false,
            },
        });
        self
    }

    pub fn storage_texture_2d(
        mut self,
        group: u32,
        binding: u32,
        name: impl Into<Cow<'static, str>>,
        visibility: StageMask,
        format: StorageFormat,
        access: StorageTextureAccess,
    ) -> Self {
        self.bindings.push(BindingSpec {
            group,
            binding,
            name: name.into(),
            visibility,
            kind: BindingKind::StorageTexture {
                dim: TextureDim::D2,
                format,
                access,
            },
        });
        self
    }

    pub fn storage_texture_3d(
        mut self,
        group: u32,
        binding: u32,
        name: impl Into<Cow<'static, str>>,
        visibility: StageMask,
        format: StorageFormat,
        access: StorageTextureAccess,
    ) -> Self {
        self.bindings.push(BindingSpec {
            group,
            binding,
            name: name.into(),
            visibility,
            kind: BindingKind::StorageTexture {
                dim: TextureDim::D3,
                format,
                access,
            },
        });
        self
    }

    pub fn sampler(
        mut self,
        group: u32,
        binding: u32,
        name: impl Into<Cow<'static, str>>,
        visibility: StageMask,
    ) -> Self {
        self.bindings.push(BindingSpec {
            group,
            binding,
            name: name.into(),
            visibility,
            kind: BindingKind::Sampler(SamplerKind::Filtering),
        });
        self
    }

    pub fn comparison_sampler(
        mut self,
        group: u32,
        binding: u32,
        name: impl Into<Cow<'static, str>>,
        visibility: StageMask,
    ) -> Self {
        self.bindings.push(BindingSpec {
            group,
            binding,
            name: name.into(),
            visibility,
            kind: BindingKind::Sampler(SamplerKind::Comparison),
        });
        self
    }

    pub fn vertex_stream(
        mut self,
        slot: u32,
        stride: u64,
        step: VertexStep,
        attributes: &[VertexAttrSpec],
    ) -> Self {
        self.vertex_buffers.push(VertexStreamSpec {
            slot,
            stride,
            step,
            attributes: attributes.to_vec(),
        });
        self
    }

    pub fn override_const(
        mut self,
        name: impl Into<Cow<'static, str>>,
        id: Option<u16>,
        ty: ScalarKind,
    ) -> Self {
        self.overrides.push(OverrideSpec {
            name: name.into(),
            id,
            ty,
        });
        self
    }

    pub fn vertex_entry(mut self, name: impl Into<Cow<'static, str>>) -> Self {
        self.entry_points.push(EntryPointSpec {
            name: name.into(),
            stage: Stage::Vertex,
            invariant_position: false,
        });
        self
    }

    pub fn vertex_entry_invariant(mut self, name: impl Into<Cow<'static, str>>) -> Self {
        self.entry_points.push(EntryPointSpec {
            name: name.into(),
            stage: Stage::Vertex,
            invariant_position: true,
        });
        self
    }

    pub fn fragment_entry(mut self, name: impl Into<Cow<'static, str>>) -> Self {
        self.entry_points.push(EntryPointSpec {
            name: name.into(),
            stage: Stage::Fragment,
            invariant_position: false,
        });
        self
    }

    pub fn compute_entry(
        mut self,
        name: impl Into<Cow<'static, str>>,
        workgroup: [u32; 3],
    ) -> Self {
        self.entry_points.push(EntryPointSpec {
            name: name.into(),
            stage: Stage::Compute(workgroup),
            invariant_position: false,
        });
        self
    }

    /// Look up a binding specification by `(group, binding)`.
    #[inline]
    pub fn find_binding(&self, group: u32, binding: u32) -> Option<&BindingSpec> {
        self.bindings
            .iter()
            .find(|b| b.group == group && b.binding == binding)
    }

    /// Look up an entry point specification by name.
    #[inline]
    pub fn find_entry(&self, name: &str) -> Option<&EntryPointSpec> {
        self.entry_points.iter().find(|e| e.name == name)
    }

    /// Return all bindings belonging to bind group `group`.
    pub fn group_bindings(&self, group: u32) -> Vec<&BindingSpec> {
        let mut out = Vec::with_capacity(self.bindings.len());
        for b in &self.bindings {
            if b.group == group {
                out.push(b);
            }
        }
        out
    }

    /// Parse, validate, and verify that a WGSL source string satisfies this contract, returning
    /// the validated Naga module so callers can reflect buffer layouts without parsing WGSL twice.
    #[cfg(feature = "glsl")]
    pub fn validate_wgsl_module(&self, wgsl: &str) -> Result<naga::Module, ShaderError> {
        let (module, info) = self.features.check(
            || format!("contract `{}`", self.name),
            |capabilities| crate::features::parse_wgsl(wgsl, capabilities),
        )?;
        crate::ir_calls::check_pointer_arguments(&module, wgsl)?;
        crate::ir_link::validate_contract_with_info(&module, &info, self)?;
        Ok(module)
    }

    /// Verify that a WGSL source string satisfies this contract.
    ///
    /// When the `glsl` feature is enabled, performs full Naga WGSL parsing, validation,
    /// resource binding matching, struct size matching, and entry-point/workgroup verification.
    /// Rejects calls that only some backends can translate ([`crate::ir_calls`]), and what
    /// [`Self::features`] does not allow.
    /// Without `glsl`, performs lightweight structural verification of entry points and bindings.
    pub fn validate_wgsl(&self, wgsl: &str) -> Result<(), ShaderError> {
        #[cfg(feature = "glsl")]
        {
            self.validate_wgsl_module(wgsl).map(|_| ())
        }
        #[cfg(not(feature = "glsl"))]
        {
            for ep in &self.entry_points {
                let needle = format!("fn {}", ep.name);
                if !wgsl.contains(&needle) {
                    return Err(ShaderError::ContractMismatch(format!(
                        "contract `{}` missing entry point `{}` in WGSL",
                        self.name, ep.name
                    )));
                }
            }
            Ok(())
        }
    }
}

/// Output of compiling a GLSL or TSL shader against a [`ShaderContract`].
#[derive(Clone, Debug)]
pub struct CompiledShader {
    pub contract: ShaderContract,
    pub wgsl: Cow<'static, str>,
    pub included_files: Vec<PathBuf>,
    /// Reflected uniform/storage struct layouts (populated when compiled with `glsl` / Naga).
    /// Entries that declare different blocks at one binding have one item each, in entry order.
    pub layouts: Vec<crate::reflect::ReflectedBlock>,
}

impl CompiledShader {
    /// Wrap precompiled WGSL (for example from `include_str!(concat!(env!("OUT_DIR"), ...))`)
    /// together with its [`ShaderContract`].
    pub fn from_wgsl(
        contract: ShaderContract,
        wgsl: impl Into<Cow<'static, str>>,
    ) -> Result<Self, ShaderError> {
        let wgsl = wgsl.into();
        #[cfg(feature = "glsl")]
        let layouts = {
            let module = contract.validate_wgsl_module(&wgsl)?;
            crate::reflect::reflect_module_blocks(&module)
        };
        #[cfg(not(feature = "glsl"))]
        let layouts = {
            contract.validate_wgsl(&wgsl)?;
            Vec::new()
        };
        Ok(Self {
            contract,
            wgsl,
            included_files: Vec::new(),
            layouts,
        })
    }

    /// Look up the reflected uniform/storage struct layout bound at `@group(group) @binding(binding)`.
    /// If entries declare different blocks there, this is the block of the first one.
    #[inline]
    pub fn block(&self, group: u32, binding: u32) -> Option<&crate::reflect::ReflectedBlock> {
        self.layouts
            .iter()
            .find(|b| b.group == group && b.binding == binding)
    }

    /// Look up the byte offset of `member` inside the block bound at `(group, binding)`.
    #[inline]
    pub fn member_offset(&self, group: u32, binding: u32, member: &str) -> Option<u32> {
        self.block(group, binding)?.member_offset(member)
    }

    /// Look up the byte size of `member` inside the block bound at `(group, binding)`.
    #[inline]
    pub fn member_size(&self, group: u32, binding: u32, member: &str) -> Option<u32> {
        self.block(group, binding)?.member_size(member)
    }

    /// Verify that all `(member_name, expected_byte_offset)` pairs match the reflected layout
    /// at `(group, binding)`, catching field-order swaps even when total block byte size matches.
    pub fn assert_member_offsets(
        &self,
        group: u32,
        binding: u32,
        expected: &[(&str, u32)],
    ) -> Result<(), ShaderError> {
        let Some(block) = self.block(group, binding) else {
            return Err(ShaderError::ContractMismatch(format!(
                "contract `{}` has no reflected struct block at @group({group}) @binding({binding})",
                self.contract.name
            )));
        };
        block.assert_offsets(expected)
    }

    /// Verify that all `(member_name, expected_byte_offset, expected_byte_size)` triples match
    /// the reflected layout at `(group, binding)`, catching narrowed lanes such as `vec4` -> `vec3`
    /// even when offsets and total block byte size stay unchanged.
    pub fn assert_member_layouts(
        &self,
        group: u32,
        binding: u32,
        expected: &[(&str, u32, u32)],
    ) -> Result<(), ShaderError> {
        let Some(block) = self.block(group, binding) else {
            return Err(ShaderError::ContractMismatch(format!(
                "contract `{}` has no reflected struct block at @group({group}) @binding({binding})",
                self.contract.name
            )));
        };
        block.assert_member_layouts(expected)
    }

    /// Emit `cargo::rerun-if-changed=` lines for the root file and every `#include`d header.
    pub fn emit_rerun_if_changed(&self) {
        for path in &self.included_files {
            println!("cargo::rerun-if-changed={}", path.display());
        }
    }

    /// Write `{OUT_DIR}/{artifact_stem}.wgsl` during a Cargo `build.rs` run.
    pub fn write_to_out_dir(&self, artifact_stem: &str) -> Result<PathBuf, ShaderError> {
        let out_dir = std::env::var("OUT_DIR").map_err(|err| ShaderError::Io {
            path: "OUT_DIR".into(),
            message: err.to_string(),
        })?;
        let dest = Path::new(&out_dir).join(format!("{artifact_stem}.wgsl"));
        std::fs::write(&dest, self.wgsl.as_bytes()).map_err(|err| ShaderError::Io {
            path: dest.display().to_string(),
            message: err.to_string(),
        })?;
        Ok(dest)
    }
}
