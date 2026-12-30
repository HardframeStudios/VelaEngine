//! Opt-in forward PBR fragment shader hooks (`pbr-hooks`).
//!
//! Lets applications inject:
//! - `void app_forward_surface(inout ForwardSurface s)` (pre-BRDF material ID, world position,
//!   normal, UV, albedo, roughness, metallic, AO, emission, opacity — e.g. world-space weather
//!   grime affecting highlights directly or interior window lighting participating in tonemapping)
//! - `vec3 app_directional_transmittance(vec3 world_pos, vec3 normal, vec3 light_dir, float scalar_vis)`
//!   (RGB directional transmittance filtering direct sunlight before composition while preserving
//!   ambient fill and specular energy — e.g. Beer–Lambert colored glass shadows)
//!
//! Optional custom resources bind at `@group(2)` and are bound automatically on color passes.

use super::{PbrBindings, PbrPipelines, scene_pipeline};
use crate::gpu::wgpu as w;
use crate::shader::{
    BindingSpec, ShaderContract, ShaderError, bind_group_layout_from_contract,
    create_checked_shader_module, scene_pbr_contract,
};

/// Build-time preprocessed `scene_pbr.glsl` template containing [`HOOK_SOURCE_MARK`].
pub const TEMPLATE_GLSL: &str = include_str!(concat!(env!("OUT_DIR"), "/scene_pbr_template.glsl"));
pub const HOOK_SOURCE_MARK: &str = "VELA_FORWARD_HOOK_SOURCE";
/// Bind group slot reserved for application resources bound by forward PBR hooks.
pub const HOOK_APP_GROUP: u32 = 2;

/// Specification for compiling custom forward PBR hooks against Vela's built-in PBR shader.
#[derive(Clone, Copy, Debug)]
pub struct ForwardPbrHookSpec<'a> {
    /// GLSL snippet declaring optional `set = 2` resources and the enabled hook function(s).
    pub glsl: &'a str,
    /// Enable `void app_forward_surface(inout ForwardSurface s)` before BRDF evaluation.
    pub surface_hook: bool,
    /// Enable `vec3 app_directional_transmittance(vec3 p, vec3 n, vec3 l, float vis)` on direct sun.
    pub transmittance_hook: bool,
    /// Optional application bindings in `@group(2)` declared by `glsl`.
    pub app_bindings: &'a [BindingSpec],
}

/// Validated WGSL module + extended [`ShaderContract`] ready for [`PbrPipelines::with_hooks`].
#[derive(Clone, Debug)]
pub struct CompiledForwardPbrHooks {
    pub wgsl: String,
    pub contract: ShaderContract,
    pub has_app_group: bool,
}

/// Compile forward PBR hook GLSL against the active engine feature switches and contract.
pub fn compile_forward_pbr_hooks(
    spec: ForwardPbrHookSpec<'_>,
) -> Result<CompiledForwardPbrHooks, ShaderError> {
    for binding in spec.app_bindings {
        if binding.group != HOOK_APP_GROUP {
            return Err(ShaderError::Validation(format!(
                "forward PBR hook binding `{}` must use group {HOOK_APP_GROUP}, got group {}",
                binding.name, binding.group
            )));
        }
    }
    let mut contract = scene_pbr_contract();
    contract.name = "scene_pbr_hooks".into();
    for binding in spec.app_bindings {
        contract = contract.with_binding(binding.clone());
    }
    let mut source = vela_shader::glsl::PreprocessedGlsl {
        source: TEMPLATE_GLSL.replace(HOOK_SOURCE_MARK, spec.glsl),
        included_files: Vec::new(),
    };
    source.define_enabled(&[
        (cfg!(feature = "texture-buckets"), "VELA_BUCKETS"),
        (cfg!(feature = "texture-buckets-4"), "VELA_BUCKETS_4"),
        (cfg!(feature = "pbr-parallax"), "VELA_PARALLAX"),
        (cfg!(feature = "pbr-glass"), "VELA_FORWARD_GLASS"),
        (cfg!(feature = "instance-uv-phase"), "VELA_UV_PHASE"),
        (spec.surface_hook, "VELA_FORWARD_SURFACE_HOOK"),
        (spec.transmittance_hook, "VELA_FORWARD_TRANSMITTANCE_HOOK"),
    ]);
    let compiled = vela_shader::glsl::compile_preprocessed(source, contract.clone())?;
    Ok(CompiledForwardPbrHooks {
        wgsl: compiled.wgsl.into_owned(),
        contract,
        has_app_group: !spec.app_bindings.is_empty(),
    })
}

impl PbrPipelines {
    /// Compile forward PBR pipelines from [`CompiledForwardPbrHooks`], returning the pipelines
    /// along with the optional `@group(2)` [`w::BindGroupLayout`] when `hooks.has_app_group` is true.
    pub fn with_hooks(
        device: &w::Device,
        format: w::TextureFormat,
        wraps: bool,
        hooks: &CompiledForwardPbrHooks,
    ) -> (Self, Option<w::BindGroupLayout>) {
        let shader = create_checked_shader_module(device, Some("vela PBR hooks"), &hooks.wgsl);
        let maps =
            bind_group_layout_from_contract(device, &hooks.contract, 1, Some("vela PBR maps"));
        let frame =
            bind_group_layout_from_contract(device, &hooks.contract, 0, Some("vela PBR frame"));
        let app_layout = hooks.has_app_group.then(|| {
            bind_group_layout_from_contract(
                device,
                &hooks.contract,
                HOOK_APP_GROUP,
                Some("vela PBR app"),
            )
        });
        let layout = if let Some(app) = app_layout.as_ref() {
            device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some("vela PBR hooks"),
                bind_group_layouts: &[Some(&frame), Some(&maps), Some(app)],
                immediate_size: 0,
            })
        } else {
            device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some("vela PBR hooks"),
                bind_group_layouts: &[Some(&frame), Some(&maps)],
                immediate_size: 0,
            })
        };
        let mut depth_contract = hooks.contract.clone();
        depth_contract
            .bindings
            .retain(|b| b.group == 0 && matches!(b.binding, 0 | 3));
        let depth_frame = bind_group_layout_from_contract(
            device,
            &depth_contract,
            0,
            Some("vela PBR depth frame"),
        );
        let depth_layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela PBR hooks depth"),
            bind_group_layouts: &[Some(&depth_frame), Some(&maps)],
            immediate_size: 0,
        });
        let main = scene_pipeline(
            device,
            &shader,
            Some(format),
            true,
            Some(&layout),
            false,
            PbrBindings::map_options(wraps),
        );
        let shadow = scene_pipeline(
            device,
            &shader,
            None,
            true,
            Some(&depth_layout),
            false,
            PbrBindings::map_options(wraps),
        );
        (
            Self {
                format,
                wraps,
                shader,
                layout,
                depth_layout,
                main,
                shadow,
                blend: None,
            },
            app_layout,
        )
    }
}
