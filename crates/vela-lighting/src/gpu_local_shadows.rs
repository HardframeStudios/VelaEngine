//! Optional budgeted local shadow map GPU resources (`Depth32Float` 2D array + UBO)
//! and depth-only render pass encoding reusing `LitRenderer`'s shadow pipelines.

use crate::{
    cluster::MAX_LOCAL_SHADOWS,
    gpu::LitRenderer,
    gpu_layouts::{MeshStreamRef, ShadowViewUniform, uniform_buffer},
    gpu_passes::draw_shadow_stream,
    gpu_targets::DEPTH_FORMAT,
};
use vela_shader::Retired;
use wgpu as w;

/// Per-slot local shadow metadata uploaded in [`GpuLocalShadowsUniform`] (96 bytes, std140).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuLocalShadowSlot {
    /// World -> shadow clip matrix (Reverse-Z perspective: near = 1.0, far = 0.0).
    pub view_proj: [[f32; 4]; 4],
    /// `xyz` = shadow apex world position, `w` = `1.0 / resolution`.
    pub apex_inv_res: [f32; 4],
    /// `x` = depth bias and `y` = normal bias, both in meters per meter from apex, `z` = sampled
    /// layer, `w` = `near * far / (far - near)`.
    pub params: [f32; 4],
}

/// Uniform buffer bound at group 0 binding 21 (`forward_lit`, 3,088 bytes, zero storage buffers).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuLocalShadowsUniform {
    /// `x` = active slot count (`<= 32`), `y` = resolution, `zw` = 0.
    pub counts: [u32; 4],
    pub slots: [GpuLocalShadowSlot; MAX_LOCAL_SHADOWS],
}

impl Default for GpuLocalShadowsUniform {
    fn default() -> Self {
        Self {
            counts: [0; 4],
            slots: [GpuLocalShadowSlot::default(); MAX_LOCAL_SHADOWS],
        }
    }
}

const _: () = assert!(size_of::<GpuLocalShadowsUniform>() == 3088);

/// One local shadow map layer scheduled for depth re-rendering this frame.
#[derive(Clone, Copy)]
pub struct LocalShadowPassInput<'a> {
    /// Slot index (`0..budget`) selecting the dynamic view matrix uniform.
    pub slot: usize,
    /// Target array layer (`slot` for static cache, `slot + budget` for merged dynamic overlay).
    pub target_layer: u32,
    /// Optional source static layer to GPU-copy into `target_layer` before rendering movables.
    pub copy_from_layer: Option<u32>,
    /// Whether to clear `target_layer` to `0.0` (ignored when `copy_from_layer.is_some()`).
    pub clear: bool,
    pub stream: MeshStreamRef<'a>,
}

/// GPU allocations for budgeted local shadow maps. When `budget == 0`, holds only
/// a 1x1x1 placeholder depth texture so the bind-group layout stays invariant.
pub struct LocalShadowGpu {
    pub texture: w::Texture,
    pub array_view: w::TextureView,
    pub layer_views: Vec<w::TextureView>,
    pub uniform: w::Buffer,
    pub view_uniform: w::Buffer,
    pub view_stride: u32,
    pub view_bg: w::BindGroup,
    pub budget: u32,
    pub resolution: u32,
    /// Takes what others replace, see [`LitRenderer::free_replaced`].
    pub retired: Retired,
}

impl LocalShadowGpu {
    pub fn new(device: &w::Device, shadow_bgl: &w::BindGroupLayout) -> Self {
        let align = device.limits().min_uniform_buffer_offset_alignment.max(256);
        let view_stride = (size_of::<ShadowViewUniform>() as u32).next_multiple_of(align);
        let view_uniform = uniform_buffer(
            device,
            "vela-lighting local shadow views",
            (view_stride as usize * MAX_LOCAL_SHADOWS) as u64,
        );
        let view_bg = device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela-lighting local shadow view bg"),
            layout: shadow_bgl,
            entries: &[w::BindGroupEntry {
                binding: 0,
                resource: w::BindingResource::Buffer(w::BufferBinding {
                    buffer: &view_uniform,
                    offset: 0,
                    size: w::BufferSize::new(size_of::<ShadowViewUniform>() as u64),
                }),
            }],
        });
        let uniform = uniform_buffer(
            device,
            "vela-lighting local shadows ubo",
            size_of::<GpuLocalShadowsUniform>() as u64,
        );
        let (texture, array_view, layer_views) = create_depth_array(device, 1, 1);
        Self {
            texture,
            array_view,
            layer_views,
            uniform,
            view_uniform,
            view_stride,
            view_bg,
            budget: 0,
            resolution: 1,
            retired: Retired::default(),
        }
    }

    /// Ensure the 2D depth array matches `(budget, resolution)`. Returns `true` when
    /// reallocated so the caller rebuilds `lit_bg`.
    pub fn ensure(&mut self, device: &w::Device, budget: u32, resolution: u32) -> bool {
        let budget = budget.min(MAX_LOCAL_SHADOWS as u32);
        let res = if budget == 0 {
            1
        } else {
            resolution.clamp(64, device.limits().max_texture_dimension_2d.min(2048))
        };
        if self.budget == budget && self.resolution == res {
            return false;
        }
        // Dual-layer split: layers `0..budget` cache static geometry; `budget..2*budget`
        // store merged static+movable overlays without re-rasterizing static walls.
        let layers = if budget == 0 { 1 } else { budget * 2 };
        let (texture, array_view, layer_views) = create_depth_array(device, res, layers);
        self.retired.retire_after_next(&self.texture);
        self.texture = texture;
        self.array_view = array_view;
        self.layer_views = layer_views;
        self.budget = budget;
        self.resolution = res;
        true
    }

    pub fn upload_uniform(&self, queue: &w::Queue, data: &GpuLocalShadowsUniform) {
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(data));
    }

    pub fn upload_view(&self, queue: &w::Queue, slot: usize, view: &ShadowViewUniform) {
        if slot >= MAX_LOCAL_SHADOWS {
            return;
        }
        queue.write_buffer(
            &self.view_uniform,
            (slot as u64) * u64::from(self.view_stride),
            bytemuck::bytes_of(view),
        );
    }
}

pub fn create_depth_array(
    device: &w::Device,
    resolution: u32,
    layers: u32,
) -> (w::Texture, w::TextureView, Vec<w::TextureView>) {
    let texture = device.create_texture(&w::TextureDescriptor {
        label: Some("vela-lighting local shadow array"),
        size: w::Extent3d {
            width: resolution,
            height: resolution,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: w::TextureUsages::RENDER_ATTACHMENT
            | w::TextureUsages::TEXTURE_BINDING
            | w::TextureUsages::COPY_SRC
            | w::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let array_view = texture.create_view(&w::TextureViewDescriptor {
        dimension: Some(w::TextureViewDimension::D2Array),
        base_array_layer: 0,
        array_layer_count: Some(layers),
        ..Default::default()
    });
    let mut layer_views = Vec::with_capacity(layers as usize);
    for layer in 0..layers {
        layer_views.push(texture.create_view(&w::TextureViewDescriptor {
            dimension: Some(w::TextureViewDimension::D2),
            base_array_layer: layer,
            array_layer_count: Some(1),
            ..Default::default()
        }));
    }
    (texture, array_view, layer_views)
}

impl LitRenderer {
    /// Ensure local shadow depth array allocation matches `(budget, resolution)`.
    /// Rebuilds the lit bind group automatically when resized.
    pub fn prepare_local_shadows(&mut self, budget: u32, resolution: u32) {
        if self.local_shadows.ensure(&self.device, budget, resolution) {
            self.rebuild_bind_groups();
        }
    }

    /// Encode depth-only render passes for all dirty local shadow slots this frame.
    /// Cached slots are omitted from `passes` and retain their depth layers untouched.
    pub fn encode_local_shadows(
        &mut self,
        encoder: &mut w::CommandEncoder,
        passes: &[LocalShadowPassInput<'_>],
    ) {
        if self.local_shadows.budget == 0 || passes.is_empty() {
            return;
        }
        let res_u32 = self.local_shadows.resolution;
        let res = res_u32 as f32;
        for item in passes {
            if item.slot >= self.local_shadows.budget as usize {
                continue;
            }
            let Some(layer_view) = self
                .local_shadows
                .layer_views
                .get(item.target_layer as usize)
            else {
                continue;
            };
            if let Some(src_layer) = item.copy_from_layer {
                encoder.copy_texture_to_texture(
                    w::TexelCopyTextureInfo {
                        texture: &self.local_shadows.texture,
                        mip_level: 0,
                        origin: w::Origin3d {
                            x: 0,
                            y: 0,
                            z: src_layer,
                        },
                        aspect: w::TextureAspect::DepthOnly,
                    },
                    w::TexelCopyTextureInfo {
                        texture: &self.local_shadows.texture,
                        mip_level: 0,
                        origin: w::Origin3d {
                            x: 0,
                            y: 0,
                            z: item.target_layer,
                        },
                        aspect: w::TextureAspect::DepthOnly,
                    },
                    w::Extent3d {
                        width: res_u32,
                        height: res_u32,
                        depth_or_array_layers: 1,
                    },
                );
            }
            let load = if item.copy_from_layer.is_some() || !item.clear {
                w::LoadOp::Load
            } else {
                w::LoadOp::Clear(0.0)
            };
            let ts = self
                .timers
                .as_mut()
                .and_then(|t| t.render_writes(crate::gpu_timers::SLOT_LOCAL_SHADOWS));
            let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                label: Some("vela-lighting local shadow depth"),
                color_attachments: &[],
                depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                    view: layer_view,
                    depth_ops: Some(w::Operations {
                        load,
                        store: w::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: ts,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_viewport(0.0, 0.0, res, res, 0.0, 1.0);
            let dyn_off = (item.slot as u32) * self.local_shadows.view_stride;
            pass.set_bind_group(0, &self.local_shadows.view_bg, &[dyn_off]);
            draw_shadow_stream(
                &mut pass,
                &item.stream,
                &self.shadow_pipeline,
                &self.shadow_masked,
            );
        }
    }
}
