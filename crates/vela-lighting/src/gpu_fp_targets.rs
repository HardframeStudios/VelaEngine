//! Targets, attachments and pipeline descriptors of Forward+.
use crate::{
    gpu_layouts::{FAST_PIPELINE_OPTIONS, mesh_vertex_buffers},
    gpu_targets::{DEPTH_FORMAT, HDR_FORMAT},
};
use wgpu as w;

pub fn create_2d_view(
    device: &w::Device,
    label: &str,
    size: [u32; 2],
    sample_count: u32,
    format: w::TextureFormat,
    usage: w::TextureUsages,
) -> w::TextureView {
    let extent = w::Extent3d {
        width: size[0].max(1),
        height: size[1].max(1),
        depth_or_array_layers: 1,
    };
    device
        .create_texture(&w::TextureDescriptor {
            label: Some(label),
            size: extent,
            mip_level_count: 1,
            sample_count,
            dimension: w::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

pub fn color_att<'a>(
    view: &'a w::TextureView,
    resolve_target: Option<&'a w::TextureView>,
    load: w::LoadOp<w::Color>,
    store: w::StoreOp,
) -> Option<w::RenderPassColorAttachment<'a>> {
    Some(w::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target,
        ops: w::Operations { load, store },
    })
}

pub fn depth_att<'a>(
    view: &'a w::TextureView,
    load: w::LoadOp<f32>,
    store: w::StoreOp,
) -> Option<w::RenderPassDepthStencilAttachment<'a>> {
    Some(w::RenderPassDepthStencilAttachment {
        view,
        depth_ops: Some(w::Operations { load, store }),
        stencil_ops: None,
    })
}

/// Multisampled (4x) depth and HDR color scratch targets for TBDR-friendly Forward+ MSAA.
pub struct MsaaTargets {
    pub width: u32,
    pub height: u32,
    pub depth_view: w::TextureView,
    pub hdr_view: w::TextureView,
}

impl MsaaTargets {
    pub fn new(device: &w::Device, width: u32, height: u32) -> Self {
        Self::with_depth_usage(device, [width, height], w::TextureUsages::empty())
    }

    /// `depth_usage` comes on top of use as an attachment. A driver may keep a depth that shaders
    /// can read in a slower form, so only frames that read it should ask for it.
    pub fn with_depth_usage(
        device: &w::Device,
        size: [u32; 2],
        depth_usage: w::TextureUsages,
    ) -> Self {
        let size = size.map(|n| n.max(1));
        let usage = w::TextureUsages::RENDER_ATTACHMENT;
        let depth_usage = usage | depth_usage;
        Self {
            width: size[0],
            height: size[1],
            depth_view: create_2d_view(device, "fp msaa depth", size, 4, DEPTH_FORMAT, depth_usage),
            hdr_view: create_2d_view(device, "fp msaa hdr", size, 4, HDR_FORMAT, usage),
        }
    }

    /// Whether a shader can read the depth.
    pub fn reads_depth(&self) -> bool {
        let usage = self.depth_view.texture().usage();
        usage.contains(w::TextureUsages::TEXTURE_BINDING)
    }
}

/// Unified descriptor for Forward+ mesh, virtual-cluster, sky, and tonemap render pipelines.
pub struct FpPipeSpec<'a> {
    pub label: &'static str,
    pub layout: &'a w::PipelineLayout,
    pub shader: &'a w::ShaderModule,
    pub vs_entry: &'static str,
    pub fs_entry: Option<&'static str>,
    pub mesh_buffers: bool,
    pub color: Option<w::ColorTargetState>,
    pub depth: Option<(bool, w::CompareFunction)>,
    pub sample_count: u32,
    pub fs_options: w::PipelineCompilationOptions<'static>,
}

pub fn create_fp_pipeline(device: &w::Device, spec: FpPipeSpec<'_>) -> w::RenderPipeline {
    let buffers = mesh_vertex_buffers();
    let target = [spec.color];
    let targets = if target[0].is_some() {
        &target[..]
    } else {
        &[]
    };
    device.create_render_pipeline(&w::RenderPipelineDescriptor {
        label: Some(spec.label),
        layout: Some(spec.layout),
        vertex: w::VertexState {
            module: spec.shader,
            entry_point: Some(spec.vs_entry),
            compilation_options: FAST_PIPELINE_OPTIONS,
            buffers: if spec.mesh_buffers { &buffers } else { &[] },
        },
        primitive: Default::default(),
        depth_stencil: spec.depth.map(|(write, cmp)| w::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(write),
            depth_compare: Some(cmp),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: w::MultisampleState {
            count: spec.sample_count,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        fragment: spec.fs_entry.map(|entry| w::FragmentState {
            module: spec.shader,
            entry_point: Some(entry),
            compilation_options: spec.fs_options,
            targets,
        }),
        multiview_mask: None,
        cache: vela_shader::pipeline_cache!(device),
    })
}
