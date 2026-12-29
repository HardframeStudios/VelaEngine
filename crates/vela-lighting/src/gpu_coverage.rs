//! Solid surfaces and surfaces with cutouts, apart.
//!
//! A fragment shader with a `discard` takes hidden surface removal from a tile-based GPU: it
//! shades every surface of a pixel, not the nearest one alone. The prepass therefore draws
//! what covers all of its pixels with a shader that cannot discard, and only the rest, masked
//! materials and what fades between two levels of detail, with the one that can.
#[cfg(feature = "hdr")]
use crate::{
    gpu_layouts::{FAST_PIPELINE_OPTIONS, mesh_vertex_buffers},
    gpu_targets::DEPTH_FORMAT,
};
#[cfg(feature = "hdr")]
use vela_shader::{LazyPipeline, LazyRender, PipelineSet};
#[cfg(feature = "hdr")]
use wgpu as w;

/// Set in the second word of a flat cluster job whose material may discard.
pub const CLUSTER_JOB_CUTOUT: u32 = 1 << 30;
/// Set in the last word of a DAG job whose material may discard.
pub const DAG_JOB_CUTOUT: u32 = 1 << 1;

/// Whether draws of a stream may discard pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Coverage {
    /// Nothing does.
    Solid,
    /// Some do, and the stream tells which: they get a draw of their own.
    Split,
    /// Any may.
    #[default]
    Cutout,
}

impl Coverage {
    /// Whether a frame has draws of this kind.
    pub fn has(self, cutout: bool) -> bool {
        match self {
            Self::Solid => !cutout,
            Self::Split => true,
            Self::Cutout => cutout,
        }
    }
}

/// The two pipelines of the prepass for one kind of geometry.
#[cfg(feature = "hdr")]
pub struct PrepassPipelines {
    pub solid: LazyRender,
    pub cutout: LazyRender,
}

/// Which prepass a pipeline is for.
#[cfg(feature = "hdr")]
#[derive(Clone, Copy, Debug, Default)]
pub struct PrepassKind {
    /// Pulls the vertices of culled clusters instead of drawing whole meshes.
    pub clusters: bool,
    /// Writes the target of baked light too.
    pub baked: bool,
    pub cutout: bool,
    #[cfg(all(feature = "vertex-colors", not(feature = "materials")))]
    pub tint: bool,
}

#[cfg(feature = "hdr")]
impl PrepassPipelines {
    /// Built at the first use. `kind.cutout` is not read.
    pub fn new(
        device: &w::Device,
        layout: &w::PipelineLayout,
        shader: &w::ShaderModule,
        wraps: &crate::gpu_map_wraps::MapWraps,
        kind: PrepassKind,
    ) -> Self {
        let pipeline = |cutout| {
            let (layout, shader, wraps) = (layout.clone(), shader.clone(), wraps.clone());
            LazyPipeline::new(device, move |device| {
                let kind = PrepassKind { cutout, ..kind };
                create_prepass_pipeline(device, &layout, &shader, kind, wraps.options())
            })
        };
        Self {
            solid: pipeline(false),
            cutout: pipeline(true),
        }
    }

    pub fn get(&self, cutout: bool) -> &LazyRender {
        if cutout { &self.cutout } else { &self.solid }
    }

    pub fn add_to(&self, set: &mut PipelineSet) {
        set.add(&self.solid).add(&self.cutout);
    }

    /// Whether every pipeline that `other` has is built here too.
    pub fn is_built_as(&self, other: &Self) -> bool {
        [false, true]
            .into_iter()
            .all(|cutout| self.get(cutout).is_built() || !other.get(cutout).is_built())
    }
}

#[cfg(feature = "hdr")]
pub fn create_prepass_pipeline(
    device: &w::Device,
    layout: &w::PipelineLayout,
    shader: &w::ShaderModule,
    kind: PrepassKind,
    options: w::PipelineCompilationOptions<'static>,
) -> w::RenderPipeline {
    let buffers = mesh_vertex_buffers();
    let targets = [
        Some(crate::gpu_targets::VIS_FORMAT.into()),
        #[cfg(feature = "materials")]
        Some(crate::gpu_targets::SURFACE_FORMAT.into()),
        #[cfg(feature = "baked-light")]
        Some(crate::gpu_baked::BAKED_FORMAT.into()),
    ];
    let without_light = targets.len() - usize::from(cfg!(feature = "baked-light"));
    let outputs = if kind.baked {
        &targets[..]
    } else {
        &targets[..without_light]
    };
    #[cfg(all(feature = "vertex-colors", not(feature = "materials")))]
    let tint = [
        Some(crate::gpu_targets::VIS_FORMAT.into()),
        Some(w::TextureFormat::Rgba16Float.into()),
    ];
    #[cfg(all(feature = "vertex-colors", not(feature = "materials")))]
    let outputs = if kind.tint { &tint[..] } else { outputs };
    device.create_render_pipeline(&w::RenderPipelineDescriptor {
        label: Some(match (kind.baked, kind.clusters) {
            (false, false) => "vela-lighting prepass",
            (false, true) => "vela-lighting prepass virtual",
            (true, false) => "vela-lighting prepass baked",
            (true, true) => "vela-lighting prepass baked virtual",
        }),
        layout: Some(layout),
        vertex: w::VertexState {
            module: shader,
            entry_point: Some(if kind.clusters {
                "prepass_vs_virtual"
            } else {
                "prepass_vs"
            }),
            compilation_options: FAST_PIPELINE_OPTIONS,
            buffers: if kind.clusters { &[] } else { &buffers },
        },
        primitive: Default::default(),
        depth_stencil: Some(w::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(w::CompareFunction::Greater),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(w::FragmentState {
            module: shader,
            entry_point: Some(if kind.cutout {
                "prepass_fs"
            } else {
                "prepass_solid_fs"
            }),
            compilation_options: options,
            targets: outputs,
        }),
        multiview_mask: None,
        cache: vela_shader::pipeline_cache!(device),
    })
}
