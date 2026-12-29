//! Opt-in Group 2 forward PBR extensions:
//! - `forward-transmittance`: built-in zero-GLSL planar RGB sun transmittance atlas projector
//!   (for grids of tinted glass blocks with open cells, filtering direct sunlight while
//!   preserving hemisphere fill and specular).
//! - `forward-hooks`: runtime-compiled GLSL hooks (`app_forward_surface`, `app_sun_transmittance`,
//!   `app_forward_lighting`) mirroring `vela-lighting::SurfaceShader` on Group 2.

use super::{
    Renderer, ScenePipelineSpec, pbr::PbrBindings, scene_pipeline, scene_pipeline_with, wgpu as w,
};
use crate::shader::{
    FAST_PIPELINE_OPTIONS, bind_group_layout_from_contract, create_checked_shader_module,
};
#[cfg(feature = "forward-hooks")]
use crate::shader::{ShaderError, forward_pbr_hook_contract};
#[cfg(feature = "forward-transmittance")]
use crate::{shader::scene_pbr_transmittance_contract, texture::Texture};
#[cfg(feature = "forward-transmittance")]
use glam::Vec3;

#[cfg(feature = "forward-transmittance")]
pub const TRANSMITTANCE_SHADER: &str =
    include_str!(concat!(env!("OUT_DIR"), "/scene_pbr_transmittance.wgsl"));

#[cfg(feature = "forward-hooks")]
pub const FORWARD_HOOK_GLSL: &str =
    include_str!(concat!(env!("OUT_DIR"), "/forward_pbr_hook.glsl"));

#[cfg(feature = "forward-hooks")]
pub const FORWARD_HOOK_MARK: &str = "VELA_FORWARD_HOOK_SOURCE";

/// Bind group slot shared by forward PBR extensions (`forward-transmittance` and `forward-hooks`).
pub const FORWARD_EXT_GROUP: u32 = 2;

/// Installed Group 2 forward PBR pipeline set inside [`PbrBindings`].
pub struct ForwardExtension {
    pub group2: w::BindGroup,
    #[cfg(all(feature = "vertex-colors", feature = "forward-transmittance"))]
    pub builtin_projector: bool,
    pub shader: w::ShaderModule,
    pub layout: w::PipelineLayout,
    pub wraps: bool,
    pub main: w::RenderPipeline,
    pub blend: Option<w::RenderPipeline>,
    #[cfg(feature = "instance-uv-phase")]
    pub phase_main: Option<w::RenderPipeline>,
    #[cfg(feature = "instance-uv-phase")]
    pub phase_blend: Option<w::RenderPipeline>,
}

impl ForwardExtension {
    pub fn new(
        device: &w::Device,
        format: w::TextureFormat,
        wraps: bool,
        shader: w::ShaderModule,
        layout: w::PipelineLayout,
        group2: w::BindGroup,
    ) -> Self {
        let main = scene_pipeline(
            device,
            &shader,
            Some(format),
            true,
            Some(&layout),
            false,
            PbrBindings::map_options(wraps),
        );
        Self {
            group2,
            #[cfg(all(feature = "vertex-colors", feature = "forward-transmittance"))]
            builtin_projector: false,
            shader,
            layout,
            wraps,
            main,
            blend: None,
            #[cfg(feature = "instance-uv-phase")]
            phase_main: None,
            #[cfg(feature = "instance-uv-phase")]
            phase_blend: None,
        }
    }

    pub fn ensure_blend_pipeline(
        &mut self,
        device: &w::Device,
        format: w::TextureFormat,
        has_uv_phases: bool,
    ) {
        let (blend_state, frag_options) = PbrBindings::blend_spec_for(self.wraps);
        #[cfg(feature = "instance-uv-phase")]
        if has_uv_phases {
            self.phase_blend.get_or_insert_with(|| {
                scene_pipeline_with(
                    device,
                    &self.shader,
                    ScenePipelineSpec {
                        format: Some(format),
                        textured: true,
                        layout: Some(&self.layout),
                        blend: Some(blend_state),
                        vertex_options: super::pbr::UV_PHASE_VERTEX_OPTIONS,
                        fragment_options: frag_options,
                        depth_compare: w::CompareFunction::Greater,
                        depth_write: None,
                    },
                )
            });
            return;
        }
        #[cfg(not(feature = "instance-uv-phase"))]
        let _ = has_uv_phases;
        self.blend.get_or_insert_with(|| {
            scene_pipeline_with(
                device,
                &self.shader,
                ScenePipelineSpec {
                    format: Some(format),
                    textured: true,
                    layout: Some(&self.layout),
                    blend: Some(blend_state),
                    vertex_options: FAST_PIPELINE_OPTIONS,
                    fragment_options: frag_options,
                    depth_compare: w::CompareFunction::Greater,
                    depth_write: None,
                },
            )
        });
    }

    #[cfg(feature = "instance-uv-phase")]
    pub fn ensure_phase_main(&mut self, device: &w::Device, format: w::TextureFormat) {
        let wraps = self.wraps;
        self.phase_main.get_or_insert_with(|| {
            scene_pipeline_with(
                device,
                &self.shader,
                ScenePipelineSpec {
                    format: Some(format),
                    textured: true,
                    layout: Some(&self.layout),
                    blend: None,
                    vertex_options: super::pbr::UV_PHASE_VERTEX_OPTIONS,
                    fragment_options: PbrBindings::map_options(wraps),
                    depth_compare: w::CompareFunction::Greater,
                    depth_write: None,
                },
            )
        });
    }

    pub fn active_main(&self, has_uv_phases: bool) -> &w::RenderPipeline {
        #[cfg(feature = "instance-uv-phase")]
        if has_uv_phases && let Some(pipe) = &self.phase_main {
            return pipe;
        }
        #[cfg(not(feature = "instance-uv-phase"))]
        let _ = has_uv_phases;
        &self.main
    }

    pub fn active_blend(&self, has_uv_phases: bool) -> Option<&w::RenderPipeline> {
        #[cfg(feature = "instance-uv-phase")]
        if has_uv_phases && let Some(pipe) = &self.phase_blend {
            return Some(pipe);
        }
        #[cfg(not(feature = "instance-uv-phase"))]
        let _ = has_uv_phases;
        self.blend.as_ref()
    }
}

/// Planar world-space rectangle describing a directional RGB transmittance atlas projector.
/// Rays cast from a shaded receiver toward the sun (`+frame.sun.xyz`) intersect this plane;
/// hits inside `[0, 1]^2` sample the bound 2D RGB transmittance atlas to tint direct sunlight
/// without affecting hemisphere fill or ambient specular.
#[cfg(feature = "forward-transmittance")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SunTransmittanceSpec {
    /// World-space corner corresponding to atlas UV `(0, 0)`.
    pub origin: Vec3,
    /// World-space vector from UV `(0, 0)` to `(1, 0)`.
    pub u_axis: Vec3,
    /// World-space vector from UV `(0, 0)` to `(0, 1)`.
    pub v_axis: Vec3,
    /// Blend strength `0.0..=1.0` (`0.0` = bypass, `1.0` = full atlas tint).
    pub strength: f32,
    /// Maximum ray distance downstream of the plane (`0.0` = unlimited).
    pub max_distance: f32,
    /// Linear RGB transmittance returned when rays fall outside `[0, 1]^2` (default `[1.0; 3]`).
    pub outside_rgb: [f32; 3],
}

#[cfg(feature = "forward-transmittance")]
impl Default for SunTransmittanceSpec {
    fn default() -> Self {
        Self {
            origin: Vec3::ZERO,
            u_axis: Vec3::X,
            v_axis: Vec3::Y,
            strength: 1.0,
            max_distance: 0.0,
            outside_rgb: [1.0; 3],
        }
    }
}

#[cfg(feature = "forward-transmittance")]
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SunTransmittanceUniform {
    pub origin_max_t: [f32; 4],
    pub u_dual_gain: [f32; 4],
    pub v_dual_pad: [f32; 4],
    pub normal_d: [f32; 4],
    pub outside_rgb: [f32; 4],
}

#[cfg(feature = "forward-transmittance")]
const _: () = assert!(size_of::<SunTransmittanceUniform>() == 80);

#[cfg(feature = "forward-transmittance")]
impl SunTransmittanceSpec {
    pub fn pack(&self) -> SunTransmittanceUniform {
        let normal = self.u_axis.cross(self.v_axis).normalize_or(Vec3::Z);
        // Dual basis (supports orthogonal and skewed rectangles): dot(u_dual, u) = 1, dot(u_dual, v) = 0.
        let uu = self.u_axis.length_squared();
        let vv = self.v_axis.length_squared();
        let uv = self.u_axis.dot(self.v_axis);
        // Scale the degeneracy guard with the squared area of the enclosing rectangle.
        let det = uu * vv - uv * uv;
        let inv_det = if det > f32::EPSILON * uu * vv {
            det.recip()
        } else {
            0.0
        };
        let u_dual = (self.u_axis * vv - self.v_axis * uv) * inv_det;
        let v_dual = (self.v_axis * uu - self.u_axis * uv) * inv_det;
        let d = self.origin.dot(normal);
        SunTransmittanceUniform {
            origin_max_t: [
                self.origin.x,
                self.origin.y,
                self.origin.z,
                self.max_distance.max(0.0),
            ],
            u_dual_gain: [u_dual.x, u_dual.y, u_dual.z, self.strength.clamp(0.0, 1.0)],
            v_dual_pad: [v_dual.x, v_dual.y, v_dual.z, 0.0],
            normal_d: [normal.x, normal.y, normal.z, d],
            outside_rgb: [
                self.outside_rgb[0].max(0.0),
                self.outside_rgb[1].max(0.0),
                self.outside_rgb[2].max(0.0),
                1.0,
            ],
        }
    }
}

/// GPU resources for a planar directional RGB sun transmittance atlas projector.
#[cfg(feature = "forward-transmittance")]
pub struct SunTransmittanceProjector {
    pub uniform: w::Buffer,
    pub bind_layout: w::BindGroupLayout,
    pub bind_group: w::BindGroup,
    pub spec: SunTransmittanceSpec,
}

#[cfg(feature = "forward-transmittance")]
impl SunTransmittanceProjector {
    /// Create a projector bound to a 2D `atlas_view` and `sampler` (e.g. a 1-layer `Texture`
    /// view created via `Texture::layer_view(0, 0)` or a standalone `D2` `TextureView`).
    pub fn from_view(
        device: &w::Device,
        spec: SunTransmittanceSpec,
        atlas_view: &w::TextureView,
        sampler: &w::Sampler,
    ) -> Self {
        use w::util::DeviceExt;
        let contract = scene_pbr_transmittance_contract();
        let bind_layout = bind_group_layout_from_contract(
            device,
            &contract,
            FORWARD_EXT_GROUP,
            Some("vela sun transmittance"),
        );
        let packed = spec.pack();
        let uniform = device.create_buffer_init(&w::util::BufferInitDescriptor {
            label: Some("vela sun transmittance"),
            contents: bytemuck::bytes_of(&packed),
            usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
        });
        let bind_group = device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela sun transmittance"),
            layout: &bind_layout,
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: w::BindingResource::TextureView(atlas_view),
                },
                w::BindGroupEntry {
                    binding: 2,
                    resource: w::BindingResource::Sampler(sampler),
                },
            ],
        });
        Self {
            uniform,
            bind_layout,
            bind_group,
            spec,
        }
    }

    /// Create a projector from layer 0 of a [`Texture`].
    pub fn from_texture(
        device: &w::Device,
        spec: SunTransmittanceSpec,
        atlas: &Texture,
    ) -> Result<Self, crate::texture::TextureError> {
        let view = atlas.layer_view(0, 0)?;
        Ok(Self::from_view(device, spec, &view, &atlas.sampler))
    }

    /// Update the planar geometry / strength without recreating bind groups or pipelines.
    pub fn update(&mut self, queue: &w::Queue, spec: SunTransmittanceSpec) {
        self.spec = spec;
        let packed = spec.pack();
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&packed));
    }
}

/// User GLSL hook snippets for [`ForwardPbrShader::compile`]. Any empty field automatically
/// receives a zero-overhead identity stub.
#[cfg(feature = "forward-hooks")]
#[derive(Clone, Debug, Default)]
pub struct ForwardHookSource {
    /// Optional Group 2 declarations (bindings 0 `app_params`, 1 `app_maps`, 2 `app_sampler`)
    /// and helper functions visible to all hooks.
    pub helpers: String,
    /// Body of `void app_forward_surface(inout ForwardSurface s)` (runs pre-BRDF).
    pub surface_body: String,
    /// Body of `vec3 app_sun_transmittance(vec3 p, vec3 n, vec3 l, float vis)` (default `return vec3(1.0);`).
    pub sun_transmittance_body: String,
    /// Body of `void app_forward_lighting(ForwardSurface s, vec3 albedo, vec3 f0, BrdfEnergy energy, inout vec3 direct, inout vec3 ambient)`.
    /// Glass passes direct and ambient light weighted by body opacity and specular retention.
    pub lighting_body: String,
}

#[cfg(feature = "forward-hooks")]
impl ForwardHookSource {
    pub fn assemble_glsl(&self) -> String {
        let mut out = String::with_capacity(
            self.helpers.len()
                + self.surface_body.len()
                + self.sun_transmittance_body.len()
                + self.lighting_body.len()
                + 512,
        );
        if !self.helpers.is_empty() {
            out.push_str(&self.helpers);
            out.push('\n');
        }
        out.push_str("void app_forward_surface(inout ForwardSurface s) {\n");
        out.push_str(&self.surface_body);
        out.push_str("\n}\nvec3 app_sun_transmittance(vec3 p, vec3 n, vec3 l, float vis) {\n");
        if self.sun_transmittance_body.trim().is_empty() {
            out.push_str("    return vec3(1.0);\n");
        } else {
            out.push_str(&self.sun_transmittance_body);
            out.push('\n');
        }
        out.push_str(
            "}\nvoid app_forward_lighting(ForwardSurface s, vec3 albedo, vec3 f0, BrdfEnergy energy, inout vec3 direct, inout vec3 ambient) {\n",
        );
        out.push_str(&self.lighting_body);
        out.push_str("\n}\n");
        out
    }
}

/// Compiled runtime forward PBR hook shader validated against [`forward_pbr_hook_contract`].
#[cfg(feature = "forward-hooks")]
#[derive(Clone, Debug)]
pub struct ForwardPbrShader {
    pub wgsl: std::borrow::Cow<'static, str>,
}

#[cfg(feature = "forward-hooks")]
impl ForwardPbrShader {
    /// Compile structured hook snippets into validated WGSL.
    pub fn compile(source: &ForwardHookSource) -> Result<Self, ShaderError> {
        Self::compile_raw(&source.assemble_glsl())
    }

    /// Compile raw GLSL defining `app_forward_surface`, `app_sun_transmittance`, and
    /// `app_forward_lighting` directly.
    pub fn compile_raw(glsl: &str) -> Result<Self, ShaderError> {
        let mut pre = vela_shader::glsl::PreprocessedGlsl {
            source: FORWARD_HOOK_GLSL.replace(FORWARD_HOOK_MARK, glsl),
            included_files: Vec::new(),
        };
        pre.define_enabled(&[
            (true, "VELA_FORWARD_HOOK"),
            (cfg!(feature = "texture-buckets"), "VELA_BUCKETS"),
            (cfg!(feature = "texture-buckets-4"), "VELA_BUCKETS_4"),
            (cfg!(feature = "pbr-parallax"), "VELA_PARALLAX"),
            (cfg!(feature = "pbr-glass"), "VELA_FORWARD_GLASS"),
            (cfg!(feature = "instance-uv-phase"), "VELA_UV_PHASE"),
        ]);
        let compiled = vela_shader::compile_preprocessed(pre, forward_pbr_hook_contract())?;
        Ok(Self {
            wgsl: compiled.wgsl,
        })
    }

    /// Canonical Group 2 bind-group layout matching `forward_pbr_hook_contract()`
    /// (binding 0 uniform, binding 1 `texture2DArray`, binding 2 `sampler`).
    pub fn bind_group_layout(device: &w::Device) -> w::BindGroupLayout {
        bind_group_layout_from_contract(
            device,
            &forward_pbr_hook_contract(),
            FORWARD_EXT_GROUP,
            Some("vela forward hook"),
        )
    }
}

impl PbrBindings {
    pub fn install_extension(
        &mut self,
        device: &w::Device,
        format: w::TextureFormat,
        shader: w::ShaderModule,
        layout: w::PipelineLayout,
        group: w::BindGroup,
    ) {
        let extension = ForwardExtension::new(device, format, self.wraps, shader, layout, group);
        self.forward_ext = Some(extension);
        // A static instance table can skip the next sync entirely.
        #[cfg(feature = "instance-uv-phase")]
        if self.has_uv_phases
            && let Some(ext) = &mut self.forward_ext
        {
            ext.ensure_phase_main(device, format);
        }
    }
}

impl Renderer {
    /// Attach or detach a planar directional RGB [`SunTransmittanceProjector`] on this
    /// forward PBR renderer. Passing `None` restores the base PBR pipelines.
    #[cfg(feature = "forward-transmittance")]
    pub fn set_sun_transmittance(&mut self, projector: Option<&SunTransmittanceProjector>) -> bool {
        let Some(pbr) = self.pbr.as_deref_mut() else {
            return false;
        };
        let Some(proj) = projector else {
            pbr.forward_ext = None;
            return true;
        };
        let contract = scene_pbr_transmittance_contract();
        let frame =
            bind_group_layout_from_contract(&self.device, &contract, 0, Some("vela PBR frame"));
        let maps =
            bind_group_layout_from_contract(&self.device, &contract, 1, Some("vela PBR maps"));
        let layout = self
            .device
            .create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some("vela PBR transmittance"),
                bind_group_layouts: &[Some(&frame), Some(&maps), Some(&proj.bind_layout)],
                immediate_size: 0,
            });
        let shader = create_checked_shader_module(
            &self.device,
            Some("vela PBR transmittance"),
            TRANSMITTANCE_SHADER,
        );
        pbr.install_extension(
            &self.device,
            self.surface_format,
            shader,
            layout,
            proj.bind_group.clone(),
        );
        #[cfg(feature = "vertex-colors")]
        if let Some(ext) = &mut pbr.forward_ext {
            ext.builtin_projector = true;
        }
        true
    }

    /// Attach or detach a runtime-compiled [`ForwardPbrShader`] and its Group 2 bind group
    /// (`layout` can be [`ForwardPbrShader::bind_group_layout`] or any custom subset matching
    /// the bindings declared in `shader`). Passing `None` restores the base PBR pipelines.
    #[cfg(feature = "forward-hooks")]
    pub fn set_forward_hook(
        &mut self,
        hook: Option<(&ForwardPbrShader, &w::BindGroupLayout, w::BindGroup)>,
    ) -> bool {
        let Some(pbr) = self.pbr.as_deref_mut() else {
            return false;
        };
        let Some((hook_shader, group2_layout, group2)) = hook else {
            pbr.forward_ext = None;
            return true;
        };
        let contract = forward_pbr_hook_contract();
        let frame =
            bind_group_layout_from_contract(&self.device, &contract, 0, Some("vela PBR frame"));
        let maps =
            bind_group_layout_from_contract(&self.device, &contract, 1, Some("vela PBR maps"));
        let layout = self
            .device
            .create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some("vela PBR hook"),
                bind_group_layouts: &[Some(&frame), Some(&maps), Some(group2_layout)],
                immediate_size: 0,
            });
        let shader = create_checked_shader_module(
            &self.device,
            Some("vela PBR hook"),
            hook_shader.wgsl.as_ref(),
        );
        pbr.install_extension(&self.device, self.surface_format, shader, layout, group2);
        true
    }
}
