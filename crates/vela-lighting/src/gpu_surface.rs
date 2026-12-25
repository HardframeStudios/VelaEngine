//! Draw with a [`SurfaceShader`]: resolve pipelines and a bind group of its own beside those
//! of [`crate::gpu_vis::VisResolveState`], which stay as they are.
use crate::{
    gpu::LitRenderer,
    gpu_targets::{HDR_FORMAT, ScreenTargets},
    surface_shader::{
        MAPS, PARAMS, SAMPLER, SURFACE_GROUP, SurfaceShader, surface_resolve_contract,
    },
};
use vela_shader::{LazyPipeline, LazyRender, PipelineSet, create_checked_shader_module};
use wgpu as w;

/// What the function of the application reads. Write new values into the buffer and the
/// texture at any time; [`LitRenderer::set_surface_shader`] is for new ones.
#[derive(Clone)]
pub struct SurfaceInputs {
    /// Uniform buffer of at least 16 bytes.
    pub params: w::Buffer,
    /// A `D2Array` view of a filterable format.
    pub maps: w::TextureView,
    pub sampler: w::Sampler,
}

pub struct SurfaceState {
    pub inputs: SurfaceInputs,
    pub bgl: w::BindGroupLayout,
    /// Group 2 and the [`ScreenTargets::generation`] it belongs to.
    pub group: Option<(u64, w::BindGroup)>,
    /// Into the target and into the HDR intermediate.
    pub pipelines: [LazyRender; 2],
    /// The same for frames with baked light.
    #[cfg(feature = "baked-light")]
    pub baked: [LazyRender; 2],
}

impl SurfaceState {
    pub fn new(renderer: &LitRenderer, shader: &SurfaceShader, inputs: SurfaceInputs) -> Self {
        let device = &renderer.device;
        let bgl = surface_resolve_contract().create_bind_group_layout(
            device,
            SURFACE_GROUP,
            Some("vela-lighting surface resolve bgl"),
        );
        let pipelines = |wgsl: &str, baked: Option<&w::BindGroupLayout>| {
            // Not a trusted module: the bounds of the application's code are its own affair.
            let module = create_checked_shader_module(device, Some("vela-lighting surface"), wgsl);
            let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some("vela-lighting surface resolve pl"),
                bind_group_layouts: &[
                    Some(&renderer.lit_bgl),
                    Some(&renderer.instances_bgl),
                    Some(&bgl),
                    baked,
                ][..3 + usize::from(baked.is_some())],
                immediate_size: 0,
            });
            [renderer.surface_format, HDR_FORMAT].map(|format| {
                let (layout, module) = (layout.clone(), module.clone());
                LazyPipeline::slow(device, move |device| {
                    crate::gpu_vis::create_resolve_pipeline(device, &layout, &module, format)
                })
            })
        };
        Self {
            pipelines: pipelines(&shader.resolve, None),
            #[cfg(feature = "baked-light")]
            baked: pipelines(
                &shader.resolve_baked,
                Some(
                    &crate::baked_contracts::vis_resolve_baked_contract().create_bind_group_layout(
                        device,
                        crate::baked_contracts::BAKED_GROUP,
                        Some("vela-lighting baked resolve bgl"),
                    ),
                ),
            ),
            bgl,
            group: None,
            inputs,
        }
    }

    pub fn add_pipelines(&self, set: &mut PipelineSet) {
        for pipeline in &self.pipelines {
            set.add(pipeline);
        }
        #[cfg(feature = "baked-light")]
        for pipeline in &self.baked {
            set.add(pipeline);
        }
    }

    /// The pipeline of a frame.
    pub fn pipeline(&self, intermediate: bool, baked: bool) -> &LazyRender {
        #[cfg(feature = "baked-light")]
        if baked {
            return &self.baked[usize::from(intermediate)];
        }
        let _ = baked;
        &self.pipelines[usize::from(intermediate)]
    }

    /// Group 2 for the targets of `screen`. Nothing is created while they stay the same.
    pub fn bind(&mut self, device: &w::Device, screen: &ScreenTargets) {
        if matches!(&self.group, Some((made, _)) if *made == screen.generation) {
            return;
        }
        let view = |binding, view| w::BindGroupEntry {
            binding,
            resource: w::BindingResource::TextureView(view),
        };
        let group = device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela-lighting surface resolve bg"),
            layout: &self.bgl,
            entries: &[
                view(10, &screen.vis_view),
                view(11, &screen.depth_view),
                #[cfg(feature = "materials")]
                view(12, &screen.surface_view),
                w::BindGroupEntry {
                    binding: PARAMS,
                    resource: self.inputs.params.as_entire_binding(),
                },
                view(MAPS, &self.inputs.maps),
                w::BindGroupEntry {
                    binding: SAMPLER,
                    resource: w::BindingResource::Sampler(&self.inputs.sampler),
                },
            ],
        });
        self.group = Some((screen.generation, group));
    }
}

impl LitRenderer {
    /// Resolve every following frame with a function of the application, or with `None` as
    /// before. The pipelines join [`Self::pipelines`]: where a pause is unwelcome, compile
    /// them before the next frame.
    pub fn set_surface_shader(&mut self, shader: Option<(&SurfaceShader, SurfaceInputs)>) {
        self.surface = shader.map(|(shader, inputs)| SurfaceState::new(self, shader, inputs));
    }
}
