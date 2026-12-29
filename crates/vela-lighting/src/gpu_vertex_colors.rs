//! Optional group 3 for opaque COLOR_0. Only bindings follow buffer replacements.
#[cfg(feature = "hdr")]
use crate::gpu_coverage::{PrepassKind, PrepassPipelines};
use crate::{
    contracts::{colored, prepass_contract},
    gpu::LitRenderer,
    gpu_layouts::{LitPipelineSpec, create_lit_pipeline_spec},
};
use vela_shader::{LazyPipeline, LazyRender};
use wgpu as w;

pub const FORWARD: &str = include_str!(concat!(env!("OUT_DIR"), "/forward_lit_vc.wgsl"));
#[cfg(feature = "hdr")]
pub const PREPASS: &str = include_str!(concat!(env!("OUT_DIR"), "/prepass_vc.wgsl"));

pub struct VertexColors {
    pub active: bool,
    pub buffer: w::Buffer,
    pub layout: w::BindGroupLayout,
    pub group: w::BindGroup,
    pub direct: LazyRender,
    pub clusters: LazyRender,
    #[cfg(feature = "hdr")]
    pub prepass: PrepassPipelines,
    #[cfg(feature = "hdr")]
    pub prepass_virtual: PrepassPipelines,
    #[cfg(all(feature = "hdr", not(feature = "materials")))]
    pub module: w::ShaderModule,
    #[cfg(all(feature = "hdr", not(feature = "materials")))]
    pub tint: Option<TintTarget>,
}

impl LitRenderer {
    pub fn active_colors(&self) -> Option<&VertexColors> {
        self.vertex_colors.as_deref().filter(|v| v.active)
    }

    pub fn set_vertex_colors(&mut self, buffer: Option<&w::Buffer>) {
        if let Some(colors) = self.vertex_colors.as_mut() {
            colors.active = false;
        }
        let Some(buffer) = buffer else { return };
        #[cfg(feature = "baked-light")]
        if self.baked.get().is_some_and(|b| b.active) {
            return;
        }
        #[cfg(all(feature = "surface-shader", not(feature = "materials")))]
        if self.surface.is_some() {
            return;
        }
        if self.vertex_colors.is_none() {
            self.vertex_colors = Some(Box::new(VertexColors::new(self, buffer)));
        }
        #[cfg(all(feature = "hdr", not(feature = "materials")))]
        if self.active_stages & crate::STAGE_HDR != 0 {
            self.prepare_tint();
        }
        if let Some(colors) = self.vertex_colors.as_mut() {
            colors.active = true;
            if &colors.buffer != buffer {
                colors.group = VertexColors::bind(&self.device, &colors.layout, buffer);
                colors.buffer = buffer.clone();
            }
        }
    }
}

impl VertexColors {
    #[cfg(all(feature = "hdr", not(feature = "materials")))]
    pub fn tint_view(&self) -> Option<&w::TextureView> {
        self.tint.as_ref().filter(|_| self.active).map(|t| &t.view)
    }

    pub fn bind(
        device: &w::Device,
        layout: &w::BindGroupLayout,
        buffer: &w::Buffer,
    ) -> w::BindGroup {
        device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela-lighting vertex colors"),
            layout,
            entries: &[w::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        })
    }

    pub fn new(renderer: &LitRenderer, buffer: &w::Buffer) -> Self {
        let device = &renderer.device;
        let layout =
            colored(prepass_contract()).create_bind_group_layout(device, 3, Some("vertex colors"));
        #[cfg(feature = "materials")]
        let mesh = &renderer.mesh_bgl;
        #[cfg(not(feature = "materials"))]
        let mesh = &renderer.instances_bgl;
        let pipeline_layout = |view: &w::BindGroupLayout, clusters: Option<&w::BindGroupLayout>| {
            device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some("vela-lighting vertex colors"),
                bind_group_layouts: &[Some(view), Some(mesh), clusters, Some(&layout)],
                immediate_size: 0,
            })
        };
        let virtual_bgl = Some(&renderer.culler.layouts.virtual_bgl);
        let module = device.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("forward_lit_vc"),
            source: w::ShaderSource::Wgsl(FORWARD.into()),
        });
        let format = renderer.surface_format;
        let forward = |clusters: Option<&w::BindGroupLayout>| {
            let layout = pipeline_layout(&renderer.lit_bgl, clusters);
            let virtual_mesh = clusters.is_some();
            let module = module.clone();
            let wraps = renderer.map_wraps.clone();
            LazyPipeline::slow(device, move |device| {
                if virtual_mesh {
                    return crate::gpu_cull::create_lit_pipeline_virtual(
                        device,
                        &layout,
                        &module,
                        format,
                        true,
                        w::CompareFunction::Greater,
                        wraps.options(),
                    );
                }
                create_lit_pipeline_spec(
                    device,
                    LitPipelineSpec {
                        layout: &layout,
                        shader: &module,
                        fragment_entry: "fragment",
                        format,
                        depth_write: true,
                        depth_compare: w::CompareFunction::Greater,
                        blend: None,
                        options: wraps.options(),
                    },
                )
            })
        };
        #[cfg(feature = "hdr")]
        let (prepass, prepass_virtual) = {
            let view = prepass_contract().create_bind_group_layout(device, 0, Some("prepass view"));
            let shader = device.create_shader_module(w::ShaderModuleDescriptor {
                label: Some("prepass_vc"),
                source: w::ShaderSource::Wgsl(PREPASS.into()),
            });
            let pair = |clusters: Option<&w::BindGroupLayout>| {
                let kind = PrepassKind {
                    clusters: clusters.is_some(),
                    #[cfg(not(feature = "materials"))]
                    tint: true,
                    ..Default::default()
                };
                PrepassPipelines::new(
                    device,
                    &pipeline_layout(&view, clusters),
                    &shader,
                    &renderer.map_wraps,
                    kind,
                )
            };
            (pair(None), pair(virtual_bgl))
        };
        Self {
            active: true,
            buffer: buffer.clone(),
            direct: forward(None),
            clusters: forward(virtual_bgl),
            group: Self::bind(device, &layout, buffer),
            layout,
            #[cfg(feature = "hdr")]
            prepass,
            #[cfg(feature = "hdr")]
            prepass_virtual,
            #[cfg(all(feature = "hdr", not(feature = "materials")))]
            module,
            #[cfg(all(feature = "hdr", not(feature = "materials")))]
            tint: None,
        }
    }
}

// Without material maps the ordinary visibility buffer stores only a normal and row.
// Keep interpolated linear RGB in a separate attachment until the visibility resolve.
#[cfg(all(feature = "hdr", not(feature = "materials")))]
pub struct TintTarget {
    pub view: w::TextureView,
    pub group: w::BindGroup,
    pub layout: w::BindGroupLayout,
    pub direct: LazyRender,
    pub filtered: LazyRender,
}

#[cfg(all(feature = "hdr", not(feature = "materials")))]
impl LitRenderer {
    pub fn prepare_tint(&mut self) {
        use crate::gpu_targets::{HDR_FORMAT, create_2d};
        use vela_shader::{ShaderContract, StageMask};

        let Some(colors) = self.vertex_colors.as_mut() else {
            return;
        };
        let (width, height) = (self.screen.width, self.screen.height);
        if colors.tint.as_ref().is_some_and(|t| {
            let tex = t.view.texture();
            (tex.width(), tex.height()) == (width, height)
        }) {
            return;
        }
        let device = &self.device;
        let view = create_2d(
            device,
            "vertex tint",
            width,
            height,
            w::TextureFormat::Rgba16Float,
            w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::TEXTURE_BINDING,
        )
        .create_view(&Default::default());
        let bind = |layout: &w::BindGroupLayout| {
            device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("vertex tint"),
                layout,
                entries: &[w::BindGroupEntry {
                    binding: 1,
                    resource: w::BindingResource::TextureView(&view),
                }],
            })
        };
        if let Some(tint) = colors.tint.as_mut() {
            tint.group = bind(&tint.layout);
            tint.view = view;
            return;
        }
        let layout = ShaderContract::new("vertex tint")
            .texture_2d(3, 1, "tint_tex", StageMask::FRAGMENT, false)
            .create_bind_group_layout(device, 3, Some("vertex tint"));
        let pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vertex tint resolve"),
            bind_group_layouts: &[
                Some(&self.lit_bgl),
                Some(&self.instances_bgl),
                Some(&self.vis_resolve.bgl),
                Some(&layout),
            ],
            immediate_size: 0,
        });
        let resolve = |format| {
            let (layout, module) = (pl.clone(), colors.module.clone());
            LazyPipeline::slow(device, move |device| {
                crate::gpu_vis::create_resolve_pipeline(device, &layout, &module, format)
            })
        };
        colors.tint = Some(TintTarget {
            group: bind(&layout),
            view,
            layout,
            direct: resolve(self.surface_format),
            filtered: resolve(HDR_FORMAT),
        });
    }
}
