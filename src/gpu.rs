//! Optional wgpu backend. The caller owns the device, queue, command encoder,
//! main pass and presentation. No polling or CPU readback in the render path.
use crate::{
    geometry::{Data, Geometry, Vertex},
    view::{Instance, Light, RenderList},
};
use glam::{Mat4, Vec3};
use std::{
    collections::HashMap,
    ops::Range,
    sync::{Arc, Weak},
};
pub use wgpu;
use wgpu::{self as w, util::DeviceExt};

pub const DEPTH_FORMAT: w::TextureFormat = w::TextureFormat::Depth32Float;
pub const SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/scene.wgsl"));
pub const VERTEX_ATTRIBUTES: [w::VertexAttribute; 2] =
    w::vertex_attr_array![0=>Float32x3,1=>Float32x3];
pub const INSTANCE_ATTRIBUTES: [w::VertexAttribute; 5] =
    w::vertex_attr_array![2=>Float32x4,3=>Float32x4,4=>Float32x4,5=>Float32x4,6=>Float32x4];

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct BufferTooLarge {
    pub required: u64,
    pub limit: u64,
}
impl std::fmt::Display for BufferTooLarge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} bytes exceed GPU buffer limit {}",
            self.required, self.limit
        )
    }
}
impl std::error::Error for BufferTooLarge {}

/// Native buffers for custom pipelines. Geometry lives until all its owners
/// disappear, then is reclaimed on the next prepare (even if not visible).
pub struct Buffers {
    pub vertices: w::Buffer,
    pub indices: w::Buffer,
    /// Keeps the allocation behind the cache key from being reused while cached.
    pub owner: Weak<Data>,
}
impl Buffers {
    pub fn new(device: &w::Device, g: &Geometry) -> Self {
        let create = |label, usage, contents| {
            device.create_buffer_init(&w::util::BufferInitDescriptor {
                label: Some(label),
                usage,
                contents,
            })
        };
        Self {
            vertices: create(
                "vela vertices",
                w::BufferUsages::VERTEX,
                bytemuck::cast_slice(g.vertices()),
            ),
            indices: create(
                "vela indices",
                w::BufferUsages::INDEX,
                bytemuck::cast_slice(g.indices()),
            ),
            owner: Arc::downgrade(&g.0),
        }
    }
}
pub struct Draw {
    /// [`Geometry::key`] into the renderer's cache.
    pub key: usize,
    pub indices: u32,
    pub instances: Range<u32>,
}
/// One view's instance buffer and its draw calls.
#[derive(Default)]
pub struct Stream {
    pub buffer: Option<w::Buffer>,
    pub draws: Vec<Draw>,
    pub uploaded_scene: u32,
    pub uploaded_graph_epoch: u64,
    pub uploaded_mesh_epoch: u64,
    pub uploaded_clip: [[f32; 4]; 4],
    pub uploaded_count: usize,
}
impl Stream {
    pub fn upload(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        list: &RenderList,
        cache: &mut HashMap<usize, Buffers>,
    ) {
        let count = list.instances().len();
        if count == 0 {
            self.draws.clear();
            self.uploaded_count = 0;
            return;
        }
        let clip = list.view_projection().to_cols_array_2d();
        let unchanged = self.buffer.is_some()
            && self.uploaded_count == count
            && self.uploaded_scene == list.scene_id
            && self.uploaded_graph_epoch == list.graph_epoch
            && self.uploaded_mesh_epoch == list.mesh_epoch
            && self.uploaded_clip == clip
            && self.draws.len() == list.batches().len()
            && self
                .draws
                .iter()
                .zip(list.batches())
                .all(|(d, b)| d.key == b.geometry.key() && d.instances == b.instances);
        if unchanged {
            return;
        }
        self.draws.clear();
        let bytes = bytemuck::cast_slice(list.instances());
        let size = bytes.len() as u64;
        if self.buffer.as_ref().is_none_or(|b| b.size() < size) {
            self.buffer = Some(
                device.create_buffer(&w::BufferDescriptor {
                    label: Some("vela instances"),
                    size: size
                        .next_power_of_two()
                        .min(device.limits().max_buffer_size),
                    usage: w::BufferUsages::VERTEX | w::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
            );
        }
        let Some(buffer) = &self.buffer else {
            return;
        };
        queue.write_buffer(buffer, 0, bytes);
        for batch in list.batches() {
            let g = &batch.geometry;
            cache
                .entry(g.key())
                .or_insert_with(|| Buffers::new(device, g));
            self.draws.push(Draw {
                key: g.key(),
                indices: g.indices().len() as u32,
                instances: batch.instances.clone(),
            });
        }
        self.uploaded_scene = list.scene_id;
        self.uploaded_graph_epoch = list.graph_epoch;
        self.uploaded_mesh_epoch = list.mesh_epoch;
        self.uploaded_clip = clip;
        self.uploaded_count = count;
    }
    pub fn draw(&self, pass: &mut w::RenderPass<'_>, cache: &HashMap<usize, Buffers>) {
        let Some(instances) = &self.buffer else {
            return;
        };
        pass.set_vertex_buffer(1, instances.slice(..));
        for d in &self.draws {
            let Some(g) = cache.get(&d.key) else {
                continue;
            };
            pass.set_vertex_buffer(0, g.vertices.slice(..));
            pass.set_index_buffer(g.indices.slice(..), w::IndexFormat::Uint32);
            pass.draw_indexed(0..d.indices, 0, d.instances.clone());
        }
    }
}

pub struct Renderer {
    pub device: w::Device,
    /// The `Frame` uniform of `scene.wesl`: 14 `vec4f`.
    pub uniform: w::Buffer,
    pub main: w::RenderPipeline,
    pub group: w::BindGroup,
    pub shadow: w::RenderPipeline,
    pub shadow_group: w::BindGroup,
    pub map: w::TextureView,
    /// Uploaded geometry by [`Geometry::key`].
    pub cache: HashMap<usize, Buffers>,
    pub color: Stream,
    pub casters: Stream,
    /// Whether the last `prepare` received a light view.
    pub shadows: bool,
    /// Dimension of the square light depth texture in texels.
    pub shadow_size: u32,
    /// Reverse-Z depth offset, packed into `frame.sun.w`. Zero is a valid bias:
    /// shadows are switched by `frame.radiance.w`, not by this value.
    pub shadow_bias: f32,
    /// Application-controlled shader input, packed into `frame.eye.w`.
    pub time_seconds: f32,
}
impl Renderer {
    /// Use an sRGB render target. `shadow_size` is the dimension of the square
    /// light depth texture; set to 1 for a minimal placeholder without shadows.
    pub fn new(device: &w::Device, format: w::TextureFormat, shadow_size: u32) -> Self {
        Self::with_shader(device, format, shadow_size, SHADER)
    }
    /// Supply a compiled shader with the scene bindings, layouts and entry points.
    pub fn with_shader(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        source: &str,
    ) -> Self {
        let shader = device.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("vela scene"),
            source: w::ShaderSource::Wgsl(source.into()),
        });
        let main = pipeline(device, &shader, Some(format));
        let shadow = pipeline(device, &shader, None);
        let uniform = device.create_buffer(&w::BufferDescriptor {
            label: Some("vela view"),
            size: 14 * 16,
            usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let map = depth_texture(device, shadow_size, shadow_size);
        let sampler = device.create_sampler(&w::SamplerDescriptor {
            label: Some("vela shadows"),
            compare: Some(w::CompareFunction::GreaterEqual),
            min_filter: w::FilterMode::Linear,
            mag_filter: w::FilterMode::Linear,
            ..Default::default()
        });
        let entries = [
            w::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 1,
                resource: w::BindingResource::TextureView(&map),
            },
            w::BindGroupEntry {
                binding: 2,
                resource: w::BindingResource::Sampler(&sampler),
            },
        ];
        let group = device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela scene"),
            layout: &main.get_bind_group_layout(0),
            entries: &entries,
        });
        let shadow_group = device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela depth"),
            layout: &shadow.get_bind_group_layout(0),
            entries: &entries[..1],
        });
        Self {
            device: device.clone(),
            uniform,
            main,
            group,
            shadow,
            shadow_group,
            map,
            cache: HashMap::new(),
            color: Stream::default(),
            casters: Stream::default(),
            shadows: false,
            shadow_size: shadow_size.max(1),
            shadow_bias: 0.0008,
            time_seconds: 0.,
        }
    }
    /// Upload one frame. Submit the previous draws **before** calling again:
    /// queue writes precede the next submission. Use one renderer per in-flight view.
    pub fn prepare(
        &mut self,
        queue: &w::Queue,
        view: &RenderList,
        light: Light,
        shadow: Option<&RenderList>,
    ) -> Result<(), BufferTooLarge> {
        let limit = self.device.limits().max_buffer_size;
        for list in std::iter::once(view).chain(shadow) {
            let mut required = size_of_val(list.instances()) as u64;
            for b in list.batches() {
                required = required
                    .max(size_of_val(b.geometry.vertices()) as u64)
                    .max(size_of_val(b.geometry.indices()) as u64);
            }
            if required > limit {
                return Err(BufferTooLarge { required, limit });
            }
        }
        self.cache.retain(|_, g| g.owner.strong_count() > 0);
        self.color
            .upload(&self.device, queue, view, &mut self.cache);
        self.shadows = shadow.is_some();
        if let Some(s) = shadow {
            self.casters.upload(&self.device, queue, s, &mut self.cache)
        }
        let mut data = [[0_f32; 4]; 14];
        data[..4].copy_from_slice(&view.view_projection().to_cols_array_2d());
        data[4..8].copy_from_slice(
            &shadow
                .map_or(Mat4::IDENTITY, RenderList::view_projection)
                .to_cols_array_2d(),
        );
        data[8] = view.eye().extend(self.time_seconds).to_array();
        if let Some(dir) = view.parallel() {
            data[9] = dir.extend(1.).to_array()
        }
        data[10] = light
            .direction
            .normalize_or_zero()
            .extend(self.shadow_bias)
            .to_array();
        data[11] = light
            .radiance
            .extend(if self.shadows { 1. } else { 0. })
            .to_array();
        let shadow_texel_per_w = shadow.map_or(0.0, |s| {
            let p = s.projection_matrix();
            let scale = p.x_axis.x.abs().min(p.y_axis.y.abs()).max(1e-6);
            2.0 / (scale * self.shadow_size.max(1) as f32)
        });
        data[12] = light.sky.extend(shadow_texel_per_w).to_array();
        data[13] = light.ground.extend(0.).to_array();
        queue.write_buffer(&self.uniform, 0, bytemuck::cast_slice(&data));
        Ok(())
    }
    pub fn geometry_buffers(&self, g: &Geometry) -> Option<&Buffers> {
        self.cache.get(&g.key())
    }
    pub fn instance_buffer(&self) -> Option<&w::Buffer> {
        self.color.buffer.as_ref()
    }
    pub fn shadow_map(&self) -> &w::TextureView {
        &self.map
    }
    /// Encode before the main pass. This is a no-op without a light view.
    pub fn draw_shadows(&self, encoder: &mut w::CommandEncoder) {
        if !self.shadows {
            return;
        }
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("vela shadows"),
            depth_stencil_attachment: Some(depth_attachment(&self.map)),
            ..Default::default()
        });
        pass.set_pipeline(&self.shadow);
        pass.set_bind_group(0, &self.shadow_group, &[]);
        self.casters.draw(&mut pass, &self.cache);
    }
    /// Add scene draws to a caller-owned single-sample, reverse-Z pass.
    pub fn draw(&self, pass: &mut w::RenderPass<'_>) {
        pass.set_pipeline(&self.main);
        pass.set_bind_group(0, &self.group, &[]);
        self.color.draw(pass, &self.cache);
    }
}

pub fn depth_texture(device: &w::Device, width: u32, height: u32) -> w::TextureView {
    device
        .create_texture(&w::TextureDescriptor {
            label: Some("vela depth"),
            size: w::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
}
pub fn depth_attachment(view: &w::TextureView) -> w::RenderPassDepthStencilAttachment<'_> {
    w::RenderPassDepthStencilAttachment {
        view,
        depth_ops: Some(w::Operations {
            load: w::LoadOp::Clear(0.),
            store: w::StoreOp::Store,
        }),
        stencil_ops: None,
    }
}
/// Convenience for a standalone frame. The returned pass is still yours to extend.
pub fn begin_pass<'a>(
    encoder: &'a mut w::CommandEncoder,
    target: &w::TextureView,
    depth: &w::TextureView,
    clear: Vec3,
) -> w::RenderPass<'a> {
    begin_pass_timed(encoder, target, depth, clear, None)
}
/// Like `begin_pass`, with native pass-boundary timestamps.
pub fn begin_pass_timed<'a>(
    encoder: &'a mut w::CommandEncoder,
    target: &w::TextureView,
    depth: &w::TextureView,
    clear: Vec3,
    timestamp_writes: Option<w::RenderPassTimestampWrites<'_>>,
) -> w::RenderPass<'a> {
    begin_pass_opts(
        encoder,
        target,
        depth,
        clear,
        timestamp_writes,
        w::StoreOp::Store,
    )
}
/// TBDR-friendly pass that discards transient depth after rendering (avoids DRAM writeback).
pub fn begin_pass_fast<'a>(
    encoder: &'a mut w::CommandEncoder,
    target: &w::TextureView,
    depth: &w::TextureView,
    clear: Vec3,
    timestamp_writes: Option<w::RenderPassTimestampWrites<'_>>,
) -> w::RenderPass<'a> {
    begin_pass_opts(
        encoder,
        target,
        depth,
        clear,
        timestamp_writes,
        w::StoreOp::Discard,
    )
}
pub fn begin_pass_opts<'a>(
    encoder: &'a mut w::CommandEncoder,
    target: &w::TextureView,
    depth: &w::TextureView,
    clear: Vec3,
    timestamp_writes: Option<w::RenderPassTimestampWrites<'_>>,
    depth_store: w::StoreOp,
) -> w::RenderPass<'a> {
    let color = w::Color {
        r: clear.x as f64,
        g: clear.y as f64,
        b: clear.z as f64,
        a: 1.,
    };
    encoder.begin_render_pass(&w::RenderPassDescriptor {
        label: Some("vela color"),
        timestamp_writes,
        color_attachments: &[Some(w::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: w::Operations {
                load: w::LoadOp::Clear(color),
                store: w::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
            view: depth,
            depth_ops: Some(w::Operations {
                load: w::LoadOp::Clear(0.),
                store: depth_store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    })
}
/// The opaque pipeline for a color format, or the depth-only shadow pipeline for `None`.
pub fn pipeline(
    device: &w::Device,
    shader: &w::ShaderModule,
    format: Option<w::TextureFormat>,
) -> w::RenderPipeline {
    let targets = [format.map(Into::into)];
    device.create_render_pipeline(&w::RenderPipelineDescriptor {
        label: Some("vela opaque"),
        layout: None,
        vertex: w::VertexState {
            module: shader,
            entry_point: Some(if format.is_some() { "vertex" } else { "depth" }),
            compilation_options: Default::default(),
            buffers: &[
                Some(w::VertexBufferLayout {
                    array_stride: size_of::<Vertex>() as u64,
                    step_mode: w::VertexStepMode::Vertex,
                    attributes: &VERTEX_ATTRIBUTES,
                }),
                Some(w::VertexBufferLayout {
                    array_stride: size_of::<Instance>() as u64,
                    step_mode: w::VertexStepMode::Instance,
                    attributes: &INSTANCE_ATTRIBUTES,
                }),
            ],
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
        fragment: format.map(|_| w::FragmentState {
            module: shader,
            entry_point: Some("fragment"),
            compilation_options: Default::default(),
            targets: &targets,
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// Select a cross-platform surface present mode (`Fifo` with vsync, `Immediate`/`Mailbox`/`AutoNoVsync` unlocked).
pub fn pick_present_mode(modes: &[w::PresentMode], vsync: bool) -> w::PresentMode {
    if vsync {
        if modes.contains(&w::PresentMode::Fifo) {
            return w::PresentMode::Fifo;
        }
    } else {
        for pref in [
            w::PresentMode::Immediate,
            w::PresentMode::Mailbox,
            w::PresentMode::AutoNoVsync,
        ] {
            if modes.contains(&pref) {
                return pref;
            }
        }
    }
    modes.first().copied().unwrap_or(w::PresentMode::Fifo)
}

#[path = "gpu_cloud.rs"]
pub mod cloud;
#[path = "gpu_cloud_layouts.rs"]
pub mod cloud_layouts;
pub use cloud::{
    CLOUD_COMPUTE_SHADER, CLOUD_RENDER_SHADER, CloudBuffers, CloudEncode, CloudFrame,
    CloudRenderer, CloudStats,
};

#[cfg(feature = "diagnostics")]
#[path = "gpu_stats.rs"]
pub mod stats;
#[cfg(feature = "diagnostics")]
pub use stats::{BufferStats, PassTimer};
