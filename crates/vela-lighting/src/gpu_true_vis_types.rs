//! Data structures and render-target wrappers for [`crate::gpu_true_vis`].

use crate::{
    gpu_targets::{VIS_FORMAT, create_2d},
    true_vis_contracts::TV_PARAMS_BYTES,
};
use wgpu as w;

pub const CS_PREP_VIRT: usize = 0;
pub const CS_PREP_WHOLE: usize = 1;
pub const CS_FILL_BATCH: usize = 2;
pub const CS_DECODE_WHOLE: usize = 3;
pub const CS_DECODE_VIRT: usize = 4;

/// Uniform payload matching `TvComputeParams` / `RenderTvParams` in `true_vis.glsl` (`128 B`).
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TvParamsUniform {
    pub clip: [[f32; 4]; 4],
    pub eye: [f32; 4],
    pub parallel: [f32; 4],
    pub inv_viewport: [f32; 4],
    pub state: [u32; 4],
}

const _: () = assert!(size_of::<TvParamsUniform>() == TV_PARAMS_BYTES as usize);

/// Generic handle-keyed bind-group cache storing `N` buffer keys and `M` bind groups.
pub struct CachedTvBgs<const N: usize, const M: usize> {
    pub keys: [w::Buffer; N],
    pub bgs: [w::BindGroup; M],
}

/// Screen-sized texture views owned by [`crate::gpu_true_vis::TrueVisState`] (`TextureView` retains its backing texture).
pub struct TrueVisTargets {
    pub width: u32,
    pub height: u32,
    pub vis_id_view: w::TextureView,
    pub decoded_vis_view: w::TextureView,
    #[cfg(all(feature = "materials", feature = "textured-geometry"))]
    pub decoded_dag_view: w::TextureView,
}

impl TrueVisTargets {
    pub fn new(d: &w::Device, width: u32, height: u32) -> Self {
        let (w_px, h_px) = (width.max(1), height.max(1));
        let mk = |l, f, u| create_2d(d, l, w_px, h_px, f, u).create_view(&Default::default());
        let st = w::TextureUsages::STORAGE_BINDING | w::TextureUsages::TEXTURE_BINDING;
        let rt = w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::TEXTURE_BINDING;
        Self {
            width: w_px,
            height: h_px,
            vis_id_view: mk("tv vis_id", VIS_FORMAT, rt),
            decoded_vis_view: mk("tv decoded_vis", w::TextureFormat::Rgba32Uint, st),
            #[cfg(all(feature = "materials", feature = "textured-geometry"))]
            decoded_dag_view: mk("tv decoded_dag", w::TextureFormat::Rgba32Uint, st),
        }
    }
}
