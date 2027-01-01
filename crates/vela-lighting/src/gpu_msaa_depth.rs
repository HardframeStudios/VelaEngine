//! The depth of a 4x MSAA prepass at one sample, for passes that read depth coarsely.
use crate::{
    gpu::LitRenderer,
    gpu_forward_plus::{ForwardPlusState, FpPipeSpec, create_fp_pipeline, depth_att},
    gpu_layouts::FAST_PIPELINE_OPTIONS,
};
use vela_shader::{LazyPipeline, LazyRender};
use wgpu as w;

/// Copies the first sample of a multisampled depth into `screen.depth_view`.
pub struct DepthResolve {
    pub layout: w::BindGroupLayout,
    pub pipeline: LazyRender,
}

impl DepthResolve {
    /// `shader` is that of `src/shaders/z_prepass.glsl`.
    pub fn new(device: &w::Device, shader: &w::ShaderModule) -> Self {
        let layout = crate::forward_plus_contracts::z_prepass_contract()
            .pass(
                "fp_msaa_depth",
                |e| matches!(e, "fp_tonemap_vs" | "fp_msaa_depth_fs"),
                |b| b.group == 0 && b.binding == 3,
            )
            .create_bind_group_layout(device, 0, Some("vela-lighting fp msaa depth bgl"));
        let pipeline_layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("fp msaa depth pl"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let shader = shader.clone();
        let pipeline = LazyPipeline::new(device, move |device| {
            create_fp_pipeline(
                device,
                FpPipeSpec {
                    label: "vela-lighting fp msaa depth",
                    layout: &pipeline_layout,
                    shader: &shader,
                    vs_entry: "fp_tonemap_vs",
                    fs_entry: Some("fp_msaa_depth_fs"),
                    mesh_buffers: false,
                    color: None,
                    depth: Some((true, w::CompareFunction::Always)),
                    sample_count: 1,
                    fs_options: FAST_PIPELINE_OPTIONS,
                },
            )
        });
        Self { layout, pipeline }
    }
}

impl LitRenderer {
    pub fn encode_msaa_depth_resolve(
        &self,
        fp: &ForwardPlusState,
        encoder: &mut w::CommandEncoder,
    ) {
        let Some(msaa) = &fp.msaa else {
            return;
        };
        let group = msaa.depth_group.get_or_init(|| {
            self.device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("vela-lighting fp msaa depth bg"),
                layout: &fp.depth_resolve.layout,
                entries: &[w::BindGroupEntry {
                    binding: 3,
                    resource: w::BindingResource::TextureView(&msaa.depth_view),
                }],
            })
        });
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("vela-lighting fp msaa depth"),
            depth_stencil_attachment: depth_att(
                &self.screen.depth_view,
                w::LoadOp::Clear(0.0),
                w::StoreOp::Store,
            ),
            ..Default::default()
        });
        pass.set_pipeline(&fp.depth_resolve.pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.draw(0..3, 0..1);
    }
}
