//! QAVR v3 GPU renderer: `Arc`-shared instanced `SphereCloud` templates,
//! GPU frustum culling + stochastic prefix LOD via indirect `WorkTile` dispatch,
//! unlimited-particle RGB565 + 16-bit IEEE Reverse-Z compute micro-splatting,
//! and exact Mara-McGuire ray-sphere macro quads with analytical `frag_depth`.
use crate::{
    cloud::{CloudData, CloudInstance, Sphere},
    gpu::{BufferTooLarge, DEPTH_FORMAT, wgpu as w},
    view::{CloudBatch, Light, RenderList},
};
use glam::Mat4;
use std::{
    collections::HashMap,
    num::NonZeroU64,
    ops::Range,
    sync::{
        Arc, Weak,
        mpsc::{self, Receiver, SyncSender},
    },
};

pub const CLOUD_COMPUTE_SHADER: &str =
    include_str!(concat!(env!("OUT_DIR"), "/cloud_compute.wgsl"));
pub const CLOUD_RENDER_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/cloud_render.wgsl"));
pub const STATE_BYTES: u64 = 80;
pub const DEFAULT_MAX_TILES: u32 = 65_536;
pub const DEFAULT_MAX_MACRO: u32 = 262_144;

/// Uniform block shared by `cloud_compute.wesl` and `cloud_render.wesl` (288 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CloudFrame {
    pub view: [[f32; 4]; 4],
    pub inv_view: [[f32; 4]; 4],
    pub proj_params: [f32; 4],
    pub viewport: [f32; 4],
    pub sun_view: [f32; 4],
    pub radiance: [f32; 4],
    pub sky: [f32; 4],
    pub ground: [f32; 4],
    pub config: [u32; 4],
    pub batch_u: [u32; 4],
    pub batch_bounds: [f32; 4],
    pub tuning: [f32; 4],
}

/// Per-frame parameters for encoding QAVR v3 compute passes.
pub struct CloudEncode<'a> {
    pub list: &'a RenderList,
    pub light: Light,
    pub width: u32,
    pub height: u32,
}

/// Live asynchronous GPU telemetry reported by `CloudRenderer::poll_stats`.
#[derive(Clone, Copy, Default, Debug)]
pub struct CloudStats {
    pub instances_visible: u32,
    pub instances_culled: u32,
    pub particles_scheduled: u32,
    pub macro_spheres: u32,
    pub micro_splats: u32,
    pub work_tiles: u32,
    pub macro_overflow: u32,
}

/// Cached GPU template storage buffer & compute bind group for one `Arc<CloudData>`.
pub struct CloudBuffers {
    pub spheres: w::Buffer,
    pub comp_bg: Option<w::BindGroup>,
    pub bind_gen: u64,
    pub owner: Weak<CloudData>,
}

/// Part of an instance batch that fits the work buffer even at full detail.
pub struct CloudDispatch {
    pub batch: usize,
    pub instances: Range<u32>,
}

/// Instanced QAVR v3 analytical sphere-cloud renderer.
pub struct CloudRenderer {
    pub device: w::Device,
    pub uniform: w::Buffer,
    pub uniform_stride: u32,
    pub uniform_capacity: u32,
    pub instance_buffer: w::Buffer,
    pub instance_capacity: u32,
    pub state: w::Buffer,
    pub work_indirect: w::Buffer,
    pub work_tiles: w::Buffer,
    pub macro_spheres: w::Buffer,
    pub micro_vis: w::Buffer,
    pub templates: HashMap<usize, CloudBuffers>,
    pub pool: Vec<CloudBuffers>,
    pub generation: u64,
    pub comp_bgl: w::BindGroupLayout,
    pub rend_bgl: w::BindGroupLayout,
    pub rend_bg: Option<w::BindGroup>,
    pub reset_pipe: w::ComputePipeline,
    pub reset_batch_pipe: w::ComputePipeline,
    pub dispatches: Vec<CloudDispatch>,
    pub classify_pipe: w::ComputePipeline,
    pub prepare_pipe: w::ComputePipeline,
    pub expand_pipe: w::ComputePipeline,
    pub macro_pipe: w::RenderPipeline,
    pub micro_pipe: w::RenderPipeline,
    pub width: u32,
    pub height: u32,
    pub max_tiles: u32,
    pub max_macro: u32,
    /// Screen diameter threshold (px) separating compute micro-splats from exact ray-sphere quads.
    pub split_px: f32,
    /// Animation time in seconds.
    pub time_seconds: f32,
    pub active_batches: u32,
    pub stat_staging: w::Buffer,
    pub stat_tx: SyncSender<bool>,
    pub stat_rx: Receiver<bool>,
    pub stat_pending: bool,
    pub stats: CloudStats,
}

impl CloudRenderer {
    pub fn new(device: &w::Device, format: w::TextureFormat) -> Self {
        let comp_mod = device.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("vela cloud compute"),
            source: w::ShaderSource::Wgsl(CLOUD_COMPUTE_SHADER.into()),
        });
        let rend_mod = device.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("vela cloud render"),
            source: w::ShaderSource::Wgsl(CLOUD_RENDER_SHADER.into()),
        });

        let align = device.limits().min_uniform_buffer_offset_alignment.max(256);
        let uniform_stride = (size_of::<CloudFrame>() as u32).next_multiple_of(align);
        let uniform_capacity = 8u32;

        let comp_bgl = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label: Some("vela cloud comp bgl"),
            entries: &[
                buf_entry_dyn(
                    0,
                    w::ShaderStages::COMPUTE,
                    w::BufferBindingType::Uniform,
                    true,
                ),
                buf_entry(
                    1,
                    w::ShaderStages::COMPUTE,
                    w::BufferBindingType::Storage { read_only: true },
                ),
                buf_entry(
                    2,
                    w::ShaderStages::COMPUTE,
                    w::BufferBindingType::Storage { read_only: true },
                ),
                buf_entry(
                    3,
                    w::ShaderStages::COMPUTE,
                    w::BufferBindingType::Storage { read_only: false },
                ),
                buf_entry(
                    4,
                    w::ShaderStages::COMPUTE,
                    w::BufferBindingType::Storage { read_only: false },
                ),
                buf_entry(
                    5,
                    w::ShaderStages::COMPUTE,
                    w::BufferBindingType::Storage { read_only: false },
                ),
                buf_entry(
                    6,
                    w::ShaderStages::COMPUTE,
                    w::BufferBindingType::Storage { read_only: false },
                ),
            ],
        });
        let comp_pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela cloud comp pl"),
            bind_group_layouts: &[Some(&comp_bgl)],
            immediate_size: 0,
        });
        let mk_comp = |label, entry| {
            device.create_compute_pipeline(&w::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&comp_pl),
                module: &comp_mod,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let reset_pipe = mk_comp("vela cloud reset", "reset_frame");
        let reset_batch_pipe = mk_comp("vela cloud reset batch", "reset_batch_tiles");
        let classify_pipe = mk_comp("vela cloud classify", "classify_instances");
        let prepare_pipe = mk_comp("vela cloud prepare", "prepare_work_dispatch");
        let expand_pipe = mk_comp("vela cloud expand", "expand_cull_and_splat");

        let rend_bgl = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label: Some("vela cloud rend bgl"),
            entries: &[
                buf_entry(
                    0,
                    w::ShaderStages::VERTEX_FRAGMENT,
                    w::BufferBindingType::Uniform,
                ),
                buf_entry(
                    1,
                    w::ShaderStages::VERTEX_FRAGMENT,
                    w::BufferBindingType::Storage { read_only: true },
                ),
                buf_entry(
                    2,
                    w::ShaderStages::FRAGMENT,
                    w::BufferBindingType::Storage { read_only: true },
                ),
            ],
        });
        let rend_pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela cloud rend pl"),
            bind_group_layouts: &[Some(&rend_bgl)],
            immediate_size: 0,
        });

        let macro_pipe = device.create_render_pipeline(&w::RenderPipelineDescriptor {
            label: Some("vela cloud macro"),
            layout: Some(&rend_pl),
            vertex: w::VertexState {
                module: &rend_mod,
                entry_point: Some("macro_vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(w::FragmentState {
                module: &rend_mod,
                entry_point: Some("macro_fs"),
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            primitive: w::PrimitiveState {
                topology: w::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: Some(w::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(w::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let micro_pipe = device.create_render_pipeline(&w::RenderPipelineDescriptor {
            label: Some("vela cloud micro"),
            layout: Some(&rend_pl),
            vertex: w::VertexState {
                module: &rend_mod,
                entry_point: Some("micro_vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(w::FragmentState {
                module: &rend_mod,
                entry_point: Some("micro_fs"),
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            primitive: Default::default(),
            depth_stencil: Some(w::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(w::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let uniform = create_uniform_buffer(device, uniform_stride, uniform_capacity);
        let instance_capacity = 256u32;
        let instance_buffer = create_instance_buffer(device, instance_capacity);
        let state = device.create_buffer(&w::BufferDescriptor {
            label: Some("vela cloud state"),
            size: STATE_BYTES,
            usage: w::BufferUsages::STORAGE | w::BufferUsages::INDIRECT | w::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let work_indirect = device.create_buffer(&w::BufferDescriptor {
            label: Some("vela cloud work indirect"),
            size: 16,
            usage: w::BufferUsages::INDIRECT | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let max_tiles = DEFAULT_MAX_TILES;
        let max_macro = DEFAULT_MAX_MACRO;
        let work_tiles = create_work_tiles(device, max_tiles);
        let macro_spheres = create_macro_spheres(device, max_macro);
        let micro_vis = create_micro_vis(device, 64, 64);

        let stat_staging = device.create_buffer(&w::BufferDescriptor {
            label: Some("vela cloud stats"),
            size: STATE_BYTES,
            usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let (stat_tx, stat_rx) = mpsc::sync_channel(1);

        Self {
            device: device.clone(),
            uniform,
            uniform_stride,
            uniform_capacity,
            instance_buffer,
            instance_capacity,
            state,
            work_indirect,
            work_tiles,
            macro_spheres,
            micro_vis,
            templates: HashMap::new(),
            pool: Vec::with_capacity(4),
            generation: 1,
            comp_bgl,
            rend_bgl,
            rend_bg: None,
            reset_pipe,
            reset_batch_pipe,
            dispatches: Vec::with_capacity(uniform_capacity as usize),
            classify_pipe,
            prepare_pipe,
            expand_pipe,
            macro_pipe,
            micro_pipe,
            width: 64,
            height: 64,
            max_tiles,
            max_macro,
            split_px: 7.0,
            time_seconds: 0.0,
            active_batches: 0,
            stat_staging,
            stat_tx,
            stat_rx,
            stat_pending: false,
            stats: CloudStats::default(),
        }
    }

    /// Resize screen/instance/uniform buffers as needed, bumping `generation` on reallocation.
    pub fn ensure_resources(
        &mut self,
        width: u32,
        height: u32,
        instances: u32,
        batches: u32,
    ) -> Result<(), BufferTooLarge> {
        let w = width.max(1);
        let h = height.max(1);
        let limits = self.device.limits();
        let limit = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        let mut dirty = false;

        if w != self.width || h != self.height {
            let need = (u64::from(w) * u64::from(h)).saturating_mul(4);
            if need > limit {
                return Err(BufferTooLarge {
                    required: need,
                    limit,
                });
            }
            self.width = w;
            self.height = h;
            self.micro_vis = create_micro_vis(&self.device, w, h);
            dirty = true;
        }
        let need_inst = instances.max(1);
        if need_inst > self.instance_capacity {
            let cap = need_inst.next_power_of_two();
            let bytes = u64::from(cap) * size_of::<CloudInstance>() as u64;
            if bytes > limit {
                return Err(BufferTooLarge {
                    required: bytes,
                    limit,
                });
            }
            self.instance_capacity = cap;
            self.instance_buffer = create_instance_buffer(&self.device, cap);
            dirty = true;
        }
        let need_batches = batches.max(1);
        if need_batches > self.uniform_capacity {
            let limit = limits.max_buffer_size.min(u64::from(u32::MAX) + 1);
            let cap = need_batches.next_power_of_two();
            let bytes = u64::from(cap) * u64::from(self.uniform_stride);
            if bytes > limit {
                return Err(BufferTooLarge {
                    required: bytes,
                    limit,
                });
            }
            self.uniform_capacity = cap;
            self.uniform = create_uniform_buffer(&self.device, self.uniform_stride, cap);
            dirty = true;
        }
        if dirty {
            self.generation = self.generation.wrapping_add(1);
            self.rend_bg = None;
        }
        Ok(())
    }

    pub fn ensure_render_bg(&mut self) {
        if self.rend_bg.is_none() {
            let frame_size = NonZeroU64::new(size_of::<CloudFrame>() as u64);
            self.rend_bg = Some(self.device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("vela cloud rend bg"),
                layout: &self.rend_bgl,
                entries: &[
                    w::BindGroupEntry {
                        binding: 0,
                        resource: w::BindingResource::Buffer(w::BufferBinding {
                            buffer: &self.uniform,
                            offset: 0,
                            size: frame_size,
                        }),
                    },
                    w::BindGroupEntry {
                        binding: 1,
                        resource: self.macro_spheres.as_entire_binding(),
                    },
                    w::BindGroupEntry {
                        binding: 2,
                        resource: self.micro_vis.as_entire_binding(),
                    },
                ],
            }));
        }
    }

    pub fn reclaim_dead_templates(&mut self) {
        for (_, entry) in self
            .templates
            .extract_if(|_, v| v.owner.strong_count() == 0)
        {
            if self.pool.len() < 4 {
                self.pool.push(entry);
            }
        }
    }

    pub fn ensure_template(
        &mut self,
        queue: &w::Queue,
        key: usize,
        data: &Arc<CloudData>,
    ) -> Result<(), BufferTooLarge> {
        let limits = self.device.limits();
        let limit = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        let bytes = bytemuck::cast_slice(&data.spheres);
        let size = (bytes.len() as u64).max(size_of::<Sphere>() as u64);
        if size > limit {
            return Err(BufferTooLarge {
                required: size,
                limit,
            });
        }
        if !self.templates.contains_key(&key) {
            let recycled = self
                .pool
                .iter()
                .position(|p| p.spheres.size() >= size)
                .map(|idx| self.pool.swap_remove(idx));
            let entry = if let Some(mut old) = recycled {
                old.owner = Arc::downgrade(data);
                old
            } else {
                let buf = self.device.create_buffer(&w::BufferDescriptor {
                    label: Some("vela cloud template"),
                    size: size.next_power_of_two().min(limit),
                    usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                CloudBuffers {
                    spheres: buf,
                    comp_bg: None,
                    bind_gen: 0,
                    owner: Arc::downgrade(data),
                }
            };
            if !bytes.is_empty() {
                queue.write_buffer(&entry.spheres, 0, bytes);
            }
            self.templates.insert(key, entry);
        }
        let generation = self.generation;
        if let Some(entry) = self.templates.get_mut(&key)
            && (entry.comp_bg.is_none() || entry.bind_gen != generation)
        {
            let frame_size = NonZeroU64::new(size_of::<CloudFrame>() as u64);
            entry.comp_bg = Some(self.device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("vela cloud comp bg"),
                layout: &self.comp_bgl,
                entries: &[
                    w::BindGroupEntry {
                        binding: 0,
                        resource: w::BindingResource::Buffer(w::BufferBinding {
                            buffer: &self.uniform,
                            offset: 0,
                            size: frame_size,
                        }),
                    },
                    w::BindGroupEntry {
                        binding: 1,
                        resource: entry.spheres.as_entire_binding(),
                    },
                    w::BindGroupEntry {
                        binding: 2,
                        resource: self.instance_buffer.as_entire_binding(),
                    },
                    w::BindGroupEntry {
                        binding: 3,
                        resource: self.state.as_entire_binding(),
                    },
                    w::BindGroupEntry {
                        binding: 4,
                        resource: self.work_tiles.as_entire_binding(),
                    },
                    w::BindGroupEntry {
                        binding: 5,
                        resource: self.macro_spheres.as_entire_binding(),
                    },
                    w::BindGroupEntry {
                        binding: 6,
                        resource: self.micro_vis.as_entire_binding(),
                    },
                ],
            }));
            entry.bind_gen = generation;
        }
        Ok(())
    }

    /// The packed prefix and shell share one 256-lane stream per instance.
    /// Bound each indirect launch *before* culling, without reading GPU counts back.
    pub fn plan_dispatches(&mut self, batches: &[CloudBatch]) -> Result<u32, BufferTooLarge> {
        self.dispatches.clear();
        self.dispatches.reserve(batches.len());
        let limit = self
            .max_tiles
            .min(self.device.limits().max_compute_workgroups_per_dimension)
            .min((self.work_tiles.size() / 16) as u32);
        for (batch, b) in batches.iter().enumerate() {
            let tiles = b.cloud.spheres().len().div_ceil(256).max(1);
            if tiles > limit as usize {
                return Err(BufferTooLarge {
                    required: tiles as u64 * 16,
                    limit: u64::from(limit) * 16,
                });
            }
            let chunk = limit / tiles as u32;
            let mut start = b.instances.start;
            while start < b.instances.end {
                let end = start.saturating_add(chunk).min(b.instances.end);
                self.dispatches.push(CloudDispatch {
                    batch,
                    instances: start..end,
                });
                start = end;
            }
        }
        Ok(limit)
    }

    /// Upload visible `CloudInstance` transforms, sync any newly changed `Arc<CloudData>`
    /// templates, and encode the QAVR v3 indirect compute pipeline.
    pub fn encode(
        &mut self,
        queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
        pass: CloudEncode<'_>,
    ) -> Result<(), BufferTooLarge> {
        self.active_batches = 0;
        self.reclaim_dead_templates();
        let batches = pass.list.cloud_batches();
        let instances = pass.list.cloud_instances();
        if batches.is_empty() || instances.is_empty() || pass.width == 0 || pass.height == 0 {
            return Ok(());
        }

        let tile_limit = self.plan_dispatches(batches)?;
        self.ensure_resources(
            pass.width,
            pass.height,
            instances.len() as u32,
            self.dispatches.len() as u32,
        )?;
        self.ensure_render_bg();
        queue.write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(instances));

        let view_mat = Mat4::from(pass.list.view_matrix());
        let inv_view = Mat4::from(pass.list.view_matrix().inverse());
        let proj = pass.list.projection_matrix();
        let sun_dir = pass.light.direction.normalize_or_zero();
        let sun_view = view_mat.transform_vector3(sun_dir).normalize_or_zero();
        let ortho = if pass.list.parallel().is_some() {
            1.0
        } else {
            0.0
        };

        for b in batches {
            self.ensure_template(queue, b.cloud.key(), &b.cloud.data)?;
        }
        for (bi, dispatch) in self.dispatches.iter().enumerate() {
            let b = &batches[dispatch.batch];
            let bounds = b.cloud.bounds();
            let ubo = CloudFrame {
                view: view_mat.to_cols_array_2d(),
                inv_view: inv_view.to_cols_array_2d(),
                proj_params: [proj.x_axis.x, proj.y_axis.y, proj.z_axis.z, proj.w_axis.z],
                viewport: [
                    self.width as f32,
                    self.height as f32,
                    pass.list.near.max(1e-5),
                    pass.list.far.max(pass.list.near + 1e-4),
                ],
                sun_view: [sun_view.x, sun_view.y, sun_view.z, 0.0],
                radiance: pass.light.radiance.extend(0.0).to_array(),
                sky: pass.light.sky.extend(0.0).to_array(),
                ground: pass.light.ground.extend(0.0).to_array(),
                config: [self.width, self.height, tile_limit, self.max_macro],
                batch_u: [
                    dispatch.instances.start,
                    dispatch.instances.len() as u32,
                    b.cloud.spheres().len() as u32,
                    b.cloud.pinned_prefix(),
                ],
                batch_bounds: [
                    bounds.center.x,
                    bounds.center.y,
                    bounds.center.z,
                    b.cloud.radius(),
                ],
                tuning: [
                    self.split_px,
                    b.cloud.lod_density(),
                    self.time_seconds,
                    ortho,
                ],
            };
            let byte_off = u64::from(bi as u32) * u64::from(self.uniform_stride);
            queue.write_buffer(&self.uniform, byte_off, bytemuck::bytes_of(&ubo));
        }

        // Native fill avoids a screen-sized compute dispatch (and its 1D limit).
        encoder.clear_buffer(&self.micro_vis, 0, None);
        for (bi, dispatch) in self.dispatches.iter().enumerate() {
            let key = batches[dispatch.batch].cloud.key();
            let Some(bg) = self.templates.get(&key).and_then(|t| t.comp_bg.as_ref()) else {
                continue;
            };
            let inst_count = dispatch.instances.len() as u32;
            let dyn_off = (bi as u32) * self.uniform_stride;
            {
                let mut cp = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                    label: Some("vela cloud qavr classify"),
                    timestamp_writes: None,
                });
                cp.set_bind_group(0, bg, &[dyn_off]);
                // Only the tile queue is transient. Visibility, macro instances and
                // telemetry accumulate across all chunks and templates in a frame.
                cp.set_pipeline(if bi == 0 {
                    &self.reset_pipe
                } else {
                    &self.reset_batch_pipe
                });
                cp.dispatch_workgroups(1, 1, 1);
                cp.set_pipeline(&self.classify_pipe);
                cp.dispatch_workgroups(inst_count.div_ceil(64), 1, 1);
                cp.set_pipeline(&self.prepare_pipe);
                cp.dispatch_workgroups(1, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&self.state, 32, &self.work_indirect, 0, 16);
            {
                let mut cp = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                    label: Some("vela cloud qavr expand"),
                    timestamp_writes: None,
                });
                cp.set_bind_group(0, bg, &[dyn_off]);
                cp.set_pipeline(&self.expand_pipe);
                cp.dispatch_workgroups_indirect(&self.work_indirect, 0);
            }
        }
        self.active_batches = batches.len() as u32;
        Ok(())
    }

    /// Execute the 2 indirect draws (exact ray-sphere macro quads + RGB565 micro-splat resolve)
    /// inside a caller-owned Reverse-Z `wgpu::RenderPass`.
    pub fn draw(&self, pass: &mut w::RenderPass<'_>) {
        if self.active_batches == 0 {
            return;
        }
        let Some(rend_bg) = &self.rend_bg else {
            return;
        };
        pass.set_bind_group(0, rend_bg, &[]);
        pass.set_pipeline(&self.macro_pipe);
        pass.draw_indirect(&self.state, 0);
        pass.set_pipeline(&self.micro_pipe);
        pass.draw_indirect(&self.state, 16);
    }

    /// Schedule a non-blocking 80-byte counter copy after `encode`.
    pub fn request_stats(&mut self, encoder: &mut w::CommandEncoder) {
        if self.stat_pending || self.active_batches == 0 {
            return;
        }
        encoder.copy_buffer_to_buffer(&self.state, 0, &self.stat_staging, 0, STATE_BYTES);
        let tx = self.stat_tx.clone();
        encoder.map_buffer_on_submit(&self.stat_staging, w::MapMode::Read, .., move |r| {
            let _ = tx.try_send(r.is_ok());
        });
        self.stat_pending = true;
    }

    /// Consume any completed async counter readback without blocking.
    pub fn poll_stats(&mut self) -> CloudStats {
        if let Ok(mapped) = self.stat_rx.try_recv() {
            self.stat_pending = false;
            if mapped {
                if let Ok(bytes) = self.stat_staging.get_mapped_range(..) {
                    let st = bytemuck::pod_read_unaligned::<[u32; 20]>(&bytes);
                    self.stats = CloudStats {
                        instances_visible: st[14],
                        instances_culled: st[15],
                        particles_scheduled: st[16],
                        macro_spheres: st[1].min(self.max_macro),
                        micro_splats: st[13],
                        work_tiles: st[17],
                        macro_overflow: st[19],
                    };
                }
                self.stat_staging.unmap();
            }
        }
        self.stats
    }

    pub fn buffer_bytes(&self) -> u64 {
        let tmpl: u64 = self
            .templates
            .values()
            .chain(&self.pool)
            .map(|v| v.spheres.size())
            .sum();
        self.uniform.size()
            + self.instance_buffer.size()
            + self.state.size()
            + self.work_indirect.size()
            + self.work_tiles.size()
            + self.macro_spheres.size()
            + self.micro_vis.size()
            + tmpl
    }

    pub fn sphere_stride() -> u64 {
        size_of::<Sphere>() as u64
    }
}

pub fn buf_entry(
    binding: u32,
    visibility: w::ShaderStages,
    ty: w::BufferBindingType,
) -> w::BindGroupLayoutEntry {
    buf_entry_dyn(binding, visibility, ty, false)
}

pub fn buf_entry_dyn(
    binding: u32,
    visibility: w::ShaderStages,
    ty: w::BufferBindingType,
    has_dynamic_offset: bool,
) -> w::BindGroupLayoutEntry {
    w::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: w::BindingType::Buffer {
            ty,
            has_dynamic_offset,
            min_binding_size: None,
        },
        count: None,
    }
}

pub fn create_uniform_buffer(device: &w::Device, stride: u32, capacity: u32) -> w::Buffer {
    device.create_buffer(&w::BufferDescriptor {
        label: Some("vela cloud uniform"),
        size: u64::from(stride) * u64::from(capacity),
        usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

pub fn create_instance_buffer(device: &w::Device, capacity: u32) -> w::Buffer {
    device.create_buffer(&w::BufferDescriptor {
        label: Some("vela cloud instances"),
        size: u64::from(capacity) * size_of::<CloudInstance>() as u64,
        usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

pub fn create_work_tiles(device: &w::Device, max_tiles: u32) -> w::Buffer {
    device.create_buffer(&w::BufferDescriptor {
        label: Some("vela cloud work tiles"),
        size: u64::from(max_tiles) * 16,
        usage: w::BufferUsages::STORAGE,
        mapped_at_creation: false,
    })
}

pub fn create_macro_spheres(device: &w::Device, max_macro: u32) -> w::Buffer {
    device.create_buffer(&w::BufferDescriptor {
        label: Some("vela cloud macro spheres"),
        size: u64::from(max_macro) * size_of::<Sphere>() as u64,
        usage: w::BufferUsages::STORAGE,
        mapped_at_creation: false,
    })
}

pub fn create_micro_vis(device: &w::Device, width: u32, height: u32) -> w::Buffer {
    device.create_buffer(&w::BufferDescriptor {
        label: Some("vela cloud micro vis"),
        size: u64::from(width) * u64::from(height) * 4,
        usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}
