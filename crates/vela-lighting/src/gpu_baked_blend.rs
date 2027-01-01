//! Transparent surfaces with baked light. They are drawn after the resolve, from the source
//! mesh, and read their light in that pass: no prepass knows them.
//!
//! Group 0 is the one of the ordinary transparent pass: see [`LitRenderer::prepare_blend`].
use crate::{
    baked_contracts::{BAKED_GROUP, blend_baked_contract},
    gpu::LitRenderer,
    gpu_baked::BakedState,
    gpu_layouts::{
        LitPipelineSpec, TRANSPARENT_BLEND, create_lit_pipeline_spec, create_trusted_shader_module,
    },
    gpu_targets::HDR_FORMAT,
};
use vela_shader::{LazyPipeline, LazyRender};
use wgpu as w;

pub const BLEND_BAKED_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/blend_baked.wgsl"));

pub struct BakedBlend {
    pub bgl: w::BindGroupLayout,
    pub pipeline: LazyRender,
    /// Group [`BAKED_GROUP`], made when the first transparent surface is drawn, and again
    /// after a change.
    pub group: Option<w::BindGroup>,
}

impl BakedBlend {
    pub fn new(renderer: &LitRenderer) -> Self {
        let device = &renderer.device;
        let contract = blend_baked_contract();
        let bgl = contract.create_bind_group_layout(
            device,
            BAKED_GROUP,
            Some("vela-lighting baked blend bgl"),
        );
        // SAFETY: Build-time Naga-validated GLSL shader matching `blend_baked_contract`.
        let module = unsafe {
            create_trusted_shader_module(
                device,
                Some("vela-lighting blend baked"),
                BLEND_BAKED_SHADER,
            )
        };
        #[cfg(feature = "ssr")]
        let screen = Some(&renderer.blend_ssr_bgl);
        #[cfg(not(feature = "ssr"))]
        let screen = None;
        #[cfg(feature = "materials")]
        let mesh_bgl = &renderer.mesh_bgl;
        #[cfg(not(feature = "materials"))]
        let mesh_bgl = &renderer.instances_bgl;
        let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting blend baked pl"),
            bind_group_layouts: &[
                Some(&renderer.blend_lit_bgl),
                Some(mesh_bgl),
                screen,
                Some(&bgl),
            ],
            immediate_size: 0,
        });
        let wraps = renderer.map_wraps.clone();
        Self {
            pipeline: LazyPipeline::slow(device, move |device| {
                create_lit_pipeline_spec(
                    device,
                    LitPipelineSpec {
                        layout: &layout,
                        shader: &module,
                        fragment_entry: "blend_fs",
                        format: HDR_FORMAT,
                        depth_write: false,
                        depth_compare: w::CompareFunction::Greater,
                        blend: Some(TRANSPARENT_BLEND),
                        options: wraps.surface_options(),
                    },
                )
            }),
            bgl,
            group: None,
        }
    }
}

impl BakedState {
    /// Pipeline and group [`BAKED_GROUP`] of transparent surfaces in a frame with baked light,
    /// after [`LitRenderer::prepare_blend`].
    pub fn blend(&self) -> Option<(&LazyRender, &w::BindGroup)> {
        let blend = self.active.then_some(&self.blend)?;
        Some((&blend.pipeline, blend.group.as_ref()?))
    }
}

impl LitRenderer {
    /// Make the bind groups that [`BakedState::blend`] gives, if the frame needs them.
    pub fn prepare_baked_blend(&mut self) {
        let Some(baked) = self.baked.get().filter(|baked| baked.active) else {
            return;
        };
        let Some(inputs) = &baked.inputs else { return };
        let blend = &baked.blend;
        let device = &self.device;
        let group = blend.group.is_none().then(|| {
            let maps = inputs.maps.as_ref().unwrap_or(&baked.no_maps);
            device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("vela-lighting baked blend bg"),
                layout: &blend.bgl,
                entries: &[
                    w::BindGroupEntry {
                        binding: 0,
                        resource: inputs.records.as_entire_binding(),
                    },
                    w::BindGroupEntry {
                        binding: 1,
                        resource: inputs.vertices.as_entire_binding(),
                    },
                    w::BindGroupEntry {
                        binding: 3,
                        resource: w::BindingResource::TextureView(maps),
                    },
                    w::BindGroupEntry {
                        binding: 4,
                        resource: w::BindingResource::Sampler(&baked.sampler),
                    },
                ],
            })
        });
        if group.is_some()
            && let Some(baked) = self.baked.get_mut()
        {
            baked.blend.group = group;
        }
    }
}
