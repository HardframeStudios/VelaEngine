//! The depth god rays end at where no prepass at one sample gives it: under 4x MSAA, and without a
//! prepass at all. Rays need it at half the size of the screen.
//!
//! A shader may take it from the multisampled depth, or the casters are drawn once more at half
//! the size: see [`ForwardPlusState::reads_msaa_depth`].
use crate::{
    gpu::{LitRenderer, MeshStreamRef},
    gpu_forward_plus::{
        ForwardPlusPlan, ForwardPlusState, FpPipeSpec, create_2d_view, create_fp_pipeline,
        depth_att,
    },
    gpu_layouts::FAST_PIPELINE_OPTIONS,
    gpu_pyramid::halved,
    gpu_targets::{DEPTH_FORMAT, NEXT_SCREEN_GEN},
    gpu_timers::SLOT_PREPASS_LATE,
};
use std::sync::atomic::Ordering;
use vela_shader::{LazyPipeline, LazyRender};
use wgpu as w;

/// PCI id of AMD.
pub const VENDOR_AMD: u32 = 0x1002;

/// Whether reading a multisampled depth is cheaper than drawing at half the size. AMD keeps one
/// that shaders can read in a slower form, which the prepass then pays for.
pub fn reads_msaa_depth(device: &w::Device) -> bool {
    device.adapter_info().vendor != VENDOR_AMD
}

/// Depth of the scene at half the size of the screen.
pub struct RaysDepth {
    /// Size of the screen.
    pub source: [u32; 2],
    pub view: w::TextureView,
    /// As `ScreenTargets::generation`, and never equal to one of those.
    pub generation: u64,
    /// The multisampled depth last read, and its bind group.
    pub msaa: Option<(w::TextureView, w::BindGroup)>,
}

impl RaysDepth {
    pub fn new(device: &w::Device, source: [u32; 2]) -> Self {
        let usage = w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::TEXTURE_BINDING;
        let size = halved(source);
        Self {
            source,
            view: create_2d_view(device, "fp rays depth", size, 1, DEPTH_FORMAT, usage),
            generation: NEXT_SCREEN_GEN.fetch_add(1, Ordering::Relaxed),
            msaa: None,
        }
    }
}

/// Halves a multisampled depth: the farthest of four pixels, each by its first sample.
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

    pub fn bind(&self, device: &w::Device, depth: &w::TextureView) -> w::BindGroup {
        device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela-lighting fp msaa depth bg"),
            layout: &self.layout,
            entries: &[w::BindGroupEntry {
                binding: 3,
                resource: w::BindingResource::TextureView(depth),
            }],
        })
    }
}

impl LitRenderer {
    /// Fill the half-size depth, then march the rays that end at it.
    pub fn encode_fp_rays(
        &mut self,
        fp: &mut ForwardPlusState,
        encoder: &mut w::CommandEncoder,
        stream: &MeshStreamRef<'_>,
        plan: ForwardPlusPlan,
    ) {
        let source = [self.screen.width.max(1), self.screen.height.max(1)];
        let mut depth = (fp.rays_depth.take())
            .filter(|d| d.source == source)
            .unwrap_or_else(|| RaysDepth::new(&self.device, source));
        if let Some(msaa) = fp.msaa.as_ref().filter(|_| plan.reads_msaa_depth) {
            if depth
                .msaa
                .as_ref()
                .is_none_or(|(v, _)| *v != msaa.depth_view)
            {
                let group = fp.depth_resolve.bind(&self.device, &msaa.depth_view);
                depth.msaa = Some((msaa.depth_view.clone(), group));
            }
            let ts = (self.timers.as_mut()).and_then(|t| t.render_writes(SLOT_PREPASS_LATE));
            let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                label: Some("vela-lighting fp msaa depth"),
                timestamp_writes: ts,
                depth_stencil_attachment: depth_att(
                    &depth.view,
                    w::LoadOp::Clear(0.0),
                    w::StoreOp::Store,
                ),
                ..Default::default()
            });
            pass.set_pipeline(&fp.depth_resolve.pipeline);
            pass.set_bind_group(0, depth.msaa.as_ref().map(|(_, group)| group), &[]);
            pass.draw(0..3, 0..1);
        } else {
            depth.msaa = None;
            self.encode_fp_single_prepass(fp, encoder, stream, plan, &depth.view);
        }
        self.encode_volumetrics_from(encoder, (&depth.view, source, depth.generation));
        fp.rays_depth = Some(depth);
    }
}
