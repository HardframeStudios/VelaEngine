//! What a shader may use beyond plain WebGPU.
//!
//! A shader is checked against the [`ShaderFeatures`] of its [`crate::ShaderContract`], in a
//! build script and at run time alike. [`ShaderFeatures::DEFAULT`] is what the device opened by
//! the engine has. More is one step, for a device opened with more:
//!
//! ```text
//! contract.features(ShaderFeatures::SHADER_F16)    // build.rs
//! contract.features(device.features().into())      // run time, with `wgpu`
//! ```

#[cfg(feature = "glsl")]
use crate::error::ShaderError;
#[cfg(feature = "glsl")]
use naga::{
    Module,
    valid::{Capabilities, ModuleInfo, ValidationFlags, Validator},
};
use std::fmt;

/// A set of features of a device that shaders depend on, named as in `wgpu::Features`.
/// The last three are in `wgpu::DownlevelFlags` instead: nearly every device has them.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShaderFeatures(pub u64);

macro_rules! names {
    ($($name:ident = $bit:literal,)+; $($downlevel:ident = $low:literal,)+) => {
        impl ShaderFeatures {
            $(pub const $name: Self = Self(1 << $bit);)+
            $(pub const $downlevel: Self = Self(1 << $low);)+

            pub const NAMES: &[(Self, &str)] = &[
                $((Self::$name, stringify!($name)),)+
                $((Self::$downlevel, stringify!($downlevel)),)+
            ];

            /// What shaders may use on a device with `features`, and [`Self::DEFAULT`]: a device
            /// does not tell if it lacks something of that. If it does,
            /// [`crate::CompiledShader::try_create_shader_module`] fails.
            /// Features that no shader depends on are left out.
            #[cfg(feature = "wgpu")]
            pub const fn from_wgpu(features: wgpu::Features) -> Self {
                let mut set = Self::DEFAULT;
                $(if features.contains(wgpu::Features::$name) {
                    set = set.union(Self::$name);
                })+
                set
            }

            /// What shaders may use on a device of `adapter`. It is the adapter that tells
            /// whether anything of [`Self::DEFAULT`] is missing, a device does not.
            #[cfg(feature = "wgpu")]
            pub fn from_adapter(adapter: &wgpu::Adapter) -> Self {
                let given = adapter.get_downlevel_capabilities().flags;
                let mut set = Self::from_wgpu(adapter.features()).difference(Self::DEFAULT);
                $(if given.contains(wgpu::DownlevelFlags::$downlevel) {
                    set = set.union(Self::$downlevel);
                })+
                set
            }
        }
    };
}

names! {
    SHADER_F16 = 0,
    SHADER_F64 = 1,
    SHADER_I16 = 2,
    SHADER_INT64 = 3,
    SHADER_INT64_ATOMIC_MIN_MAX = 4,
    SHADER_INT64_ATOMIC_ALL_OPS = 5,
    SHADER_FLOAT32_ATOMIC = 6,
    TEXTURE_ATOMIC = 7,
    TEXTURE_INT64_ATOMIC = 8,
    TEXTURE_FORMAT_16BIT_NORM = 9,
    PRIMITIVE_INDEX = 10,
    SHADER_BARYCENTRICS = 11,
    SHADER_PER_VERTEX = 12,
    SHADER_DRAW_INDEX = 13,
    SHADER_EARLY_DEPTH_TEST = 14,
    DUAL_SOURCE_BLENDING = 15,
    CLIP_DISTANCES = 16,
    MULTIVIEW = 17,
    IMMEDIATES = 18,
    SUBGROUP = 19,
    SUBGROUP_VERTEX = 20,
    SUBGROUP_BARRIER = 21,
    TEXTURE_BINDING_ARRAY = 22,
    BUFFER_BINDING_ARRAY = 23,
    STORAGE_RESOURCE_BINDING_ARRAY = 24,
    ACCELERATION_STRUCTURE_BINDING_ARRAY = 25,
    SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING = 26,
    STORAGE_TEXTURE_ARRAY_NON_UNIFORM_INDEXING = 27,
    UNIFORM_BUFFER_BINDING_ARRAYS = 28,
    EXTERNAL_TEXTURE = 29,
    MEMORY_DECORATION_COHERENT = 30,
    MEMORY_DECORATION_VOLATILE = 31,
    EXPERIMENTAL_RAY_QUERY = 32,
    EXPERIMENTAL_RAY_HIT_VERTEX_RETURN = 33,
    EXPERIMENTAL_RAY_TRACING_PIPELINES = 34,
    EXPERIMENTAL_MESH_SHADER = 35,
    EXPERIMENTAL_MESH_SHADER_POINTS = 36,
    EXPERIMENTAL_COOPERATIVE_MATRIX = 37,;
    MULTISAMPLED_SHADING = 38,
    CUBE_ARRAY_TEXTURES = 39,
    SHADER_F16_IN_F32 = 40,
}

impl ShaderFeatures {
    pub const NONE: Self = Self(0);

    /// What the device opened by the engine has, on the desktop and in a browser.
    pub const DEFAULT: Self = Self::MULTISAMPLED_SHADING
        .union(Self::CUBE_ARRAY_TEXTURES)
        .union(Self::SHADER_F16_IN_F32);

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Each feature of the set by itself.
    pub fn iter(self) -> impl Iterator<Item = Self> {
        let names = Self::NAMES.iter().map(|(one, _)| *one);
        names.filter(move |one| self.contains(*one))
    }
}

impl Default for ShaderFeatures {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[cfg(feature = "wgpu")]
impl From<wgpu::Features> for ShaderFeatures {
    fn from(features: wgpu::Features) -> Self {
        Self::from_wgpu(features)
    }
}

impl fmt::Display for ShaderFeatures {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut names = Self::NAMES.iter().filter(|(one, _)| self.contains(*one));
        match names.next() {
            Some((_, name)) => f.write_str(name)?,
            None => f.write_str("no features")?,
        }
        names.try_for_each(|(_, name)| write!(f, " | {name}"))
    }
}

impl fmt::Debug for ShaderFeatures {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ShaderFeatures({self})")
    }
}

/// What each set of features lets a shader do, as `wgpu` decides it. A capability with two
/// rows needs either of them.
#[cfg(feature = "glsl")]
pub const CAPABILITIES: &[(ShaderFeatures, Capabilities)] = {
    use Capabilities as C;
    use ShaderFeatures as F;
    &[
        (F::SHADER_F16, C::SHADER_FLOAT16),
        (F::SHADER_F64, C::FLOAT64),
        (F::SHADER_I16, C::SHADER_INT16),
        (F::SHADER_INT64, C::SHADER_INT64),
        (
            F::SHADER_INT64_ATOMIC_MIN_MAX,
            C::SHADER_INT64_ATOMIC_MIN_MAX,
        ),
        (
            F::SHADER_INT64_ATOMIC_ALL_OPS,
            C::SHADER_INT64_ATOMIC_MIN_MAX.union(C::SHADER_INT64_ATOMIC_ALL_OPS),
        ),
        (F::SHADER_FLOAT32_ATOMIC, C::SHADER_FLOAT32_ATOMIC),
        (F::TEXTURE_ATOMIC, C::TEXTURE_ATOMIC),
        (F::TEXTURE_INT64_ATOMIC, C::TEXTURE_INT64_ATOMIC),
        (
            F::TEXTURE_FORMAT_16BIT_NORM,
            C::STORAGE_TEXTURE_16BIT_NORM_FORMATS,
        ),
        (F::PRIMITIVE_INDEX, C::PRIMITIVE_INDEX),
        (F::SHADER_BARYCENTRICS, C::SHADER_BARYCENTRICS),
        (F::SHADER_PER_VERTEX, C::PER_VERTEX),
        (F::SHADER_DRAW_INDEX, C::DRAW_INDEX),
        (F::SHADER_EARLY_DEPTH_TEST, C::EARLY_DEPTH_TEST),
        (F::DUAL_SOURCE_BLENDING, C::DUAL_SOURCE_BLENDING),
        (F::CLIP_DISTANCES, C::CLIP_DISTANCES),
        (F::MULTIVIEW, C::MULTIVIEW),
        (F::IMMEDIATES, C::IMMEDIATES),
        (F::SUBGROUP, C::SUBGROUP),
        (
            F::SUBGROUP_VERTEX,
            C::SUBGROUP.union(C::SUBGROUP_VERTEX_STAGE),
        ),
        (F::SUBGROUP_BARRIER, C::SUBGROUP_BARRIER),
        (
            F::TEXTURE_BINDING_ARRAY,
            C::TEXTURE_AND_SAMPLER_BINDING_ARRAY,
        ),
        (F::BUFFER_BINDING_ARRAY, C::BUFFER_BINDING_ARRAY),
        (
            F::TEXTURE_BINDING_ARRAY.union(F::STORAGE_RESOURCE_BINDING_ARRAY),
            C::STORAGE_TEXTURE_BINDING_ARRAY,
        ),
        (
            F::BUFFER_BINDING_ARRAY.union(F::STORAGE_RESOURCE_BINDING_ARRAY),
            C::STORAGE_BUFFER_BINDING_ARRAY,
        ),
        (
            F::ACCELERATION_STRUCTURE_BINDING_ARRAY,
            C::ACCELERATION_STRUCTURE_BINDING_ARRAY,
        ),
        (
            F::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
            C::TEXTURE_AND_SAMPLER_BINDING_ARRAY_NON_UNIFORM_INDEXING
                .union(C::STORAGE_BUFFER_BINDING_ARRAY_NON_UNIFORM_INDEXING),
        ),
        (
            F::STORAGE_TEXTURE_ARRAY_NON_UNIFORM_INDEXING,
            C::STORAGE_TEXTURE_BINDING_ARRAY_NON_UNIFORM_INDEXING,
        ),
        (
            F::UNIFORM_BUFFER_BINDING_ARRAYS,
            C::BUFFER_BINDING_ARRAY_NON_UNIFORM_INDEXING,
        ),
        (F::EXTERNAL_TEXTURE, C::TEXTURE_EXTERNAL),
        (F::MEMORY_DECORATION_COHERENT, C::MEMORY_DECORATION_COHERENT),
        (F::MEMORY_DECORATION_VOLATILE, C::MEMORY_DECORATION_VOLATILE),
        (F::EXPERIMENTAL_RAY_QUERY, C::RAY_QUERY),
        (
            F::EXPERIMENTAL_RAY_HIT_VERTEX_RETURN,
            C::RAY_HIT_VERTEX_POSITION,
        ),
        (
            F::EXPERIMENTAL_RAY_TRACING_PIPELINES,
            C::RAY_TRACING_PIPELINE,
        ),
        (F::EXPERIMENTAL_MESH_SHADER, C::MESH_SHADER),
        (
            F::EXPERIMENTAL_MESH_SHADER_POINTS,
            C::MESH_SHADER_POINT_TOPOLOGY,
        ),
        (F::EXPERIMENTAL_COOPERATIVE_MATRIX, C::COOPERATIVE_MATRIX),
        (F::MULTISAMPLED_SHADING, C::MULTISAMPLED_SHADING),
        (F::CUBE_ARRAY_TEXTURES, C::CUBE_ARRAY_TEXTURES),
        (F::SHADER_F16_IN_F32, C::SHADER_FLOAT16_IN_FLOAT32),
    ]
};

#[cfg(feature = "glsl")]
impl ShaderFeatures {
    pub fn capabilities(self) -> Capabilities {
        CAPABILITIES
            .iter()
            .filter(|(features, _)| self.contains(*features))
            .fold(Capabilities::empty(), |all, (_, one)| all | *one)
    }

    /// Those of `capabilities` that `check` cannot do without, by the features that give them.
    pub fn needed<T, E>(
        capabilities: Capabilities,
        check: impl Fn(Capabilities) -> Result<T, E>,
    ) -> Vec<String> {
        capabilities
            .iter()
            .filter(|one| check(Capabilities::all().difference(*one)).is_err())
            .map(|one| {
                CAPABILITIES
                    .iter()
                    .find(|(_, given)| given.contains(one))
                    .map_or_else(
                        || format!("{one:?}, which wgpu does not offer"),
                        |(features, _)| features.to_string(),
                    )
            })
            .collect()
    }

    /// Those of these features that `module` cannot do without. An error if it is wrong on any
    /// device. `wgsl` is its text, for that error.
    ///
    /// To allow less never makes a module right. So a check that passes without several features
    /// tells that it needs none of them and that it is right: one is enough for most shaders.
    /// Features are asked for in halves only where a check without all of them fails.
    pub fn used_by(self, module: &Module, wgsl: &str) -> Result<Self, ShaderError> {
        let check = |without: Self| {
            let allowed = Capabilities::all().difference(without.capabilities());
            Validator::new(ValidationFlags::all(), allowed)
                .validate(module)
                .map_err(Box::new)
        };
        let (mut needs, mut right) = (Self::NONE, false);
        let mut asked = Vec::with_capacity(Self::NAMES.len());
        asked.push(self);
        while let Some(some) = asked.pop() {
            let count = some.iter().count();
            if check(some).is_ok() {
                right = true;
            } else if count > 1 {
                let half = some.iter().take(count.div_ceil(2));
                let half = half.fold(Self::NONE, Self::union);
                asked.extend([some.difference(half), half]);
            } else {
                needs = needs.union(some);
            }
        }
        if !right {
            check(Self::NONE).map_err(|err| ShaderError::Validation(err.emit_to_string(wgsl)))?;
        }
        Ok(needs)
    }

    /// Run `check` with what these features allow. If it fails for want of a feature, the
    /// error names the feature and says how to allow it. `shader` is asked for its name only then.
    pub fn check<T>(
        self,
        shader: impl FnOnce() -> String,
        check: impl Fn(Capabilities) -> Result<T, String>,
    ) -> Result<T, ShaderError> {
        let allowed = self.capabilities();
        let said = match check(allowed) {
            Ok(checked) => return Ok(checked),
            Err(said) => said,
        };
        // Wrong on any device.
        check(Capabilities::all()).map_err(ShaderError::Validation)?;
        let needs = Self::needed(Capabilities::all().difference(allowed), &check);
        if needs.is_empty() {
            return Err(ShaderError::Validation(said));
        }
        Err(ShaderError::Validation(format!(
            "{} needs {}, and its contract allows {self}. Allow it with \
             `ShaderContract::features`, and open the device with it.\n{said}",
            shader(),
            needs.join(", "),
        )))
    }
}

/// Validate `module` for a device with `capabilities`.
#[cfg(feature = "glsl")]
pub fn validate(module: &Module, capabilities: Capabilities) -> Result<ModuleInfo, String> {
    Validator::new(ValidationFlags::all(), capabilities)
        .validate(module)
        .map_err(|err| err.emit_to_string(""))
}

/// Parse and validate `wgsl` for a device with `capabilities`: `enable f16;` alone needs one.
#[cfg(feature = "glsl")]
pub fn parse_wgsl(wgsl: &str, capabilities: Capabilities) -> Result<(Module, ModuleInfo), String> {
    let mut options = naga::front::wgsl::Options::new();
    options.capabilities = capabilities;
    let module = naga::front::wgsl::Frontend::new_with_options(options)
        .parse(wgsl)
        .map_err(|err| err.emit_to_string(wgsl))?;
    let info = Validator::new(ValidationFlags::all(), capabilities)
        .validate(&module)
        .map_err(|err| err.emit_to_string(wgsl))?;
    Ok((module, info))
}

/// The entry points of `module` that reach something `capabilities` do not allow.
#[cfg(feature = "glsl")]
pub fn entries_beyond(module: &Module, capabilities: Capabilities) -> Vec<&str> {
    module
        .entry_points
        .iter()
        .map(|entry| entry.name.as_str())
        .filter(|name| {
            let mut one = module.clone();
            one.entry_points.retain(|entry| entry.name == *name);
            naga::compact::compact(&mut one, naga::compact::KeepUnused::No);
            validate(&one, capabilities).is_err()
        })
        .collect()
}
