//! QAVR v3 GPU renderer: `Arc`-shared instanced `SphereCloud` templates,
//! GPU frustum culling + area-conserving stochastic prefix LOD via indirect `128`-lane `WorkTile` dispatch,
//! unlimited-particle RGB555 + 17-bit rounded IEEE Reverse-Z compute micro-splatting,
//! exact Mara-McGuire ray-sphere macro quads with analytical `frag_depth`, and additive GTO orbital glows.

pub use crate::gpu::cloud_layouts::{
    CloudPipelines, buf_entry, buf_entry_dyn, create_cloud_pipelines, create_instance_buffer,
    create_macro_spheres, create_micro_vis, create_orbital_spheres, create_uniform_buffer,
    create_work_tiles,
};
use crate::{
    cloud::{CloudData, CloudInstance, Sphere},
    gpu::{BufferTooLarge, NoRoom, Refused, refused::Refusals, wgpu as w},
    view::{CloudBatch, Light, RenderList},
};
use glam::Mat4;
use std::{
    collections::HashMap,
    num::NonZeroU64,
    ops::Range,
    sync::{Arc, Weak},
};
use vela_shader::Readback;

pub const CLOUD_COMPUTE_SHADER: &str =
    include_str!(concat!(env!("OUT_DIR"), "/cloud_compute.wgsl"));
pub const CLOUD_RENDER_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/cloud_render.wgsl"));
pub const STATE_BYTES: u64 = 112;
pub const DEFAULT_MAX_TILES: u32 = 65_536;
pub const DEFAULT_MAX_MACRO: u32 = 262_144;
pub const DEFAULT_MAX_ORBITAL: u32 = 32_768;
/// Instances that a micro pixel can name in the 15 bits below its depth.
pub const MAX_MICRO_OWNERS: usize = 0x7FFF;

/// Analytic height-fog and Gaussian distance-fog parameters for [`CloudRenderer`].
#[derive(Clone, Copy, Debug)]
pub struct CloudFog {
    /// `(density, height, falloff, curve_mode as f32)` for height-fog layer 0.
    pub layer0: [f32; 4],
    /// `(density, height, falloff, sky_dissolve)` for height-fog layer 1.
    pub layer1: [f32; 4],
    /// `(inscatter_rgb, min_transmittance = 1 - max_opacity)`.
    pub inscatter: [f32; 4],
    /// `(start_distance, cutoff_distance, max_observer_height, gaussian_density)`.
    pub distance: [f32; 4],
    /// Active fog stage flags (`STAGE_HEIGHT_FOG = 128`, `STAGE_FROXEL_FOG = 1024`).
    pub vol_flags: u32,
}

impl CloudFog {
    /// True when height fog, froxel fog, or Gaussian fallback fog is enabled.
    #[inline]
    pub fn is_active(&self) -> bool {
        (self.vol_flags & (128 | 1024)) != 0 || self.distance[3] > 0.0
    }
}

impl Default for CloudFog {
    fn default() -> Self {
        Self {
            layer0: [0.0; 4],
            layer1: [0.0; 4],
            inscatter: [0.0, 0.0, 0.0, 1.0],
            distance: [0.0, 0.0, 1.0e30, 0.0],
            vol_flags: 0,
        }
    }
}

/// Uniform block shared by `cloud_compute.glsl` and `cloud_render.glsl` (400 bytes).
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
    pub extra_u: [u32; 4],
    pub tile_u: [u32; 4],
    pub fog_layer0: [f32; 4],
    pub fog_layer1: [f32; 4],
    pub fog_inscatter: [f32; 4],
    pub fog_distance: [f32; 4],
    pub fog_flags: [u32; 4],
}

const _: () = assert!(size_of::<CloudFrame>() == 400);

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
    pub orbital_spheres: u32,
    pub orbital_overflow: u32,
    pub tile_overflow: u32,
}

/// Cached GPU template storage buffer & compute bind group for one `Arc<CloudData>`.
pub struct CloudBuffers {
    pub spheres: w::Buffer,
    pub comp_bg: Option<w::BindGroup>,
    pub bind_gen: u64,
    pub owner: Weak<CloudData>,
}

/// Part of an instance batch (and tile range for huge templates) that fits the work buffer.
pub struct CloudDispatch {
    pub batch: usize,
    pub instances: Range<u32>,
    pub tiles: Range<u32>,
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
    pub orbital_spheres: w::Buffer,
    pub micro_vis: w::Buffer,
    pub templates: HashMap<usize, CloudBuffers>,
    pub pool: Vec<CloudBuffers>,
    pub generation: u64,
    pub pipelines: CloudPipelines,
    pub rend_bg: Option<w::BindGroup>,
    pub dispatches: Vec<CloudDispatch>,
    pub width: u32,
    pub height: u32,
    pub max_tiles: u32,
    pub allocated_tiles: u32,
    pub max_macro: u32,
    pub allocated_macro: u32,
    pub max_orbital: u32,
    pub allocated_orbital: u32,
    /// Screen diameter threshold (px) separating compute micro-splats from exact ray-sphere quads.
    pub split_px: f32,
    /// Animation time in seconds.
    pub time_seconds: f32,
    /// Write linear HDR radiance instead of ACES-tonemapped output.
    pub linear_output: bool,
    /// Optional height-fog and Gaussian distance-fog parameters (disabled by default).
    pub fog: CloudFog,
    /// Whether the most recently encoded cloud frame enabled the fog shader variants.
    pub active_fog: bool,
    pub active_batches: u32,
    /// Clouds with more spheres than one pass or buffer takes, or all of them when a buffer that
    /// they share is too small. They are not drawn.
    pub refused: Refusals<CloudData, ()>,
    pub stat_staging: w::Buffer,
    pub stat_readback: Readback,
    pub stats: CloudStats,
}

impl CloudRenderer {
    pub fn new(device: &w::Device, format: w::TextureFormat) -> Self {
        Self::with_output(device, format, false)
    }

    /// The lighting HDR target also carries visibility when post is enabled.
    pub fn with_output(device: &w::Device, format: w::TextureFormat, linear_output: bool) -> Self {
        let pipelines = Self::pipelines(device, format, linear_output);
        // `micro_owners` is off here; its pass is built when first used.
        pipelines.frame(false).ahead();
        Self::with_pipelines(device, linear_output, pipelines)
    }

    /// The passes, described and not built.
    pub fn pipelines(
        device: &w::Device,
        format: w::TextureFormat,
        linear_output: bool,
    ) -> CloudPipelines {
        // SAFETY: The built-in cloud shaders are validated at build time. Their
        // bounded accesses and loops rely on the matching cloud buffer layouts.
        unsafe {
            crate::gpu::cloud_layouts::cloud_pipelines(
                device,
                format,
                CLOUD_COMPUTE_SHADER,
                CLOUD_RENDER_SHADER,
                linear_output,
            )
        }
    }

    /// `linear_output` must be what the pipelines were created for.
    pub fn with_pipelines(
        device: &w::Device,
        linear_output: bool,
        pipelines: CloudPipelines,
    ) -> Self {
        let align = device.limits().min_uniform_buffer_offset_alignment.max(256);
        let uniform_stride = (size_of::<CloudFrame>() as u32).next_multiple_of(align);
        let uniform_capacity = 8u32;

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
        let max_orbital = DEFAULT_MAX_ORBITAL;
        let work_tiles = create_work_tiles(device, max_tiles);
        let macro_spheres = create_macro_spheres(device, max_macro);
        let orbital_spheres = create_orbital_spheres(device, max_orbital);
        let micro_vis = create_micro_vis(device, 64, 64);

        let stat_staging = device.create_buffer(&w::BufferDescriptor {
            label: Some("vela cloud stats"),
            size: STATE_BYTES,
            usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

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
            orbital_spheres,
            micro_vis,
            templates: HashMap::new(),
            pool: Vec::with_capacity(4),
            generation: 1,
            pipelines,
            rend_bg: None,
            dispatches: Vec::with_capacity(uniform_capacity as usize),
            width: 64,
            height: 64,
            max_tiles,
            allocated_tiles: max_tiles,
            max_macro,
            allocated_macro: max_macro,
            max_orbital,
            allocated_orbital: max_orbital,
            split_px: 7.0,
            time_seconds: 0.0,
            linear_output,
            fog: CloudFog::default(),
            active_fog: false,
            active_batches: 0,
            refused: Refusals::default(),
            stat_staging,
            stat_readback: Readback::default(),
            stats: CloudStats::default(),
        }
    }

    /// How many clouds the instance buffer of `device` can hold.
    pub fn max_instances(device: &w::Device) -> usize {
        let limits = device.limits();
        let bytes = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        (bytes / size_of::<CloudInstance>() as u64).min(u64::from(u32::MAX)) as usize
    }

    /// Resize screen/instance/uniform/capacity buffers as needed, bumping `generation` on reallocation.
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
            self.rebind();
        }
        // Without room for the owners micro pixels move with the camera alone.
        let owned = 2 * self.micro_bytes();
        if self.micro_owners && instances > 1 && self.micro_vis.size() < owned && owned <= limit {
            self.micro_vis = create_micro_vis(&self.device, w, 2 * h);
            self.generation = self.generation.wrapping_add(1);
            self.rend_bg = None;
        }
        let target_tiles = self.max_tiles.max(1);
        if target_tiles != self.allocated_tiles {
            let bytes = u64::from(target_tiles) * 16;
            if bytes > limit {
                return Err(BufferTooLarge {
                    required: bytes,
                    limit,
                });
            }
            self.work_tiles = create_work_tiles(&self.device, target_tiles);
            self.allocated_tiles = target_tiles;
            self.rebind();
        }
        let target_macro = self.max_macro.max(1);
        if target_macro != self.allocated_macro {
            let bytes = u64::from(target_macro) * size_of::<Sphere>() as u64;
            if bytes > limit {
                return Err(BufferTooLarge {
                    required: bytes,
                    limit,
                });
            }
            self.macro_spheres = create_macro_spheres(&self.device, target_macro);
            self.allocated_macro = target_macro;
            self.rebind();
        }
        let target_orbital = self.max_orbital.max(1);
        if target_orbital != self.allocated_orbital {
            let bytes = u64::from(target_orbital) * size_of::<Sphere>() as u64;
            if bytes > limit {
                return Err(BufferTooLarge {
                    required: bytes,
                    limit,
                });
            }
            self.orbital_spheres = create_orbital_spheres(&self.device, target_orbital);
            self.allocated_orbital = target_orbital;
            self.rebind();
        }
        let need_inst = instances.max(1);
        if need_inst > self.instance_capacity {
            let most = Self::max_instances(&self.device) as u32;
            let cap = need_inst
                .checked_next_power_of_two()
                .unwrap_or(most)
                .min(most)
                .max(need_inst);
            let bytes = u64::from(cap) * size_of::<CloudInstance>() as u64;
            if bytes > limit {
                return Err(BufferTooLarge {
                    required: bytes,
                    limit,
                });
            }
            self.instance_capacity = cap;
            self.instance_buffer = create_instance_buffer(&self.device, cap);
            self.rebind();
        }
        let need_batches = batches.max(1);
        if need_batches > self.uniform_capacity {
            let ulimit = limits.max_buffer_size.min(u64::from(u32::MAX) + 1);
            let most = (ulimit / u64::from(self.uniform_stride)) as u32;
            let cap = need_batches
                .checked_next_power_of_two()
                .unwrap_or(most)
                .min(most)
                .max(need_batches);
            let bytes = u64::from(cap) * u64::from(self.uniform_stride);
            if bytes > ulimit {
                return Err(BufferTooLarge {
                    required: bytes,
                    limit: ulimit,
                });
            }
            self.uniform_capacity = cap;
            self.uniform = create_uniform_buffer(&self.device, self.uniform_stride, cap);
            self.rebind();
        }
        Ok(())
    }

    /// Bind the buffers anew. Call it for each one replaced: the next may be refused.
    pub fn rebind(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.rend_bg = None;
    }

    pub fn ensure_render_bg(&mut self) {
        if self.rend_bg.is_none() {
            let frame_size = NonZeroU64::new(size_of::<CloudFrame>() as u64);
            self.rend_bg = Some(self.device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("vela cloud rend bg"),
                layout: &self.pipelines.rend_bgl,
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
                    w::BindGroupEntry {
                        binding: 3,
                        resource: self.orbital_spheres.as_entire_binding(),
                    },
                ],
            }));
        }
    }

    pub fn reclaim_dead_templates(&mut self) {
        self.refused.drop_dead();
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
                layout: &self.pipelines.comp_bgl,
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
                    w::BindGroupEntry {
                        binding: 7,
                        resource: self.orbital_spheres.as_entire_binding(),
                    },
                ],
            }));
            entry.bind_gen = generation;
        }
        Ok(())
    }

    /// The packed prefix and shell share one 128-lane stream per instance.
    /// Bound each indirect launch *before* culling, without reading GPU counts back.
    /// A cloud that does not fit gets no dispatch and an entry in [`Self::refused`].
    pub fn plan_dispatches(&mut self, batches: &[CloudBatch]) -> Result<u32, BufferTooLarge> {
        self.dispatches.clear();
        self.dispatches.reserve(batches.len());
        let limits = self.device.limits();
        let limit = self
            .max_tiles
            .max(1)
            .min(self.device.limits().max_compute_workgroups_per_dimension);
        let limits = self.device.limits();
        let buf_limit = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        for (batch, b) in batches.iter().enumerate() {
            let spheres = b.cloud.spheres().len();
            let tiles_usize = spheres.div_ceil(128).max(1);
            let Ok(tiles) = u32::try_from(tiles_usize) else {
                return Err(BufferTooLarge {
                    required: (spheres as u64).saturating_mul(size_of::<Sphere>() as u64),
                    limit: buf_limit,
                });
            };
            if tiles <= limit {
                let chunk = limit / tiles;
                let mut start = b.instances.start;
                while start < b.instances.end {
                    let end = start.saturating_add(chunk).min(b.instances.end);
                    self.dispatches.push(CloudDispatch {
                        batch,
                        instances: start..end,
                        tiles: 0..tiles,
                    });
                    start = end;
                }
            } else {
                for inst in b.instances.start..b.instances.end {
                    let mut tile = 0u32;
                    while tile < tiles {
                        let end = tile.saturating_add(limit).min(tiles);
                        self.dispatches.push(CloudDispatch {
                            batch,
                            instances: inst..inst + 1,
                            tiles: tile..end,
                        });
                        tile = end;
                    }
                }
            }
        }
        Ok(limit)
    }

    /// Leave out every cloud that has a dispatch: a buffer that all of them share is too small.
    pub fn refuse_planned(&mut self, batches: &[CloudBatch], error: BufferTooLarge) {
        for dispatch in &self.dispatches {
            let cloud = &batches[dispatch.batch].cloud;
            let (key, len) = (cloud.key(), cloud.spheres().len());
            let what = Refused::Cloud(NoRoom { key, len, error });
            self.refused.add(key, &cloud.data, what, ());
        }
        self.dispatches.clear();
    }

    /// Upload visible `CloudInstance` transforms, sync any newly changed `Arc<CloudData>`
    /// templates, and encode the QAVR v3 indirect compute pipeline.
    ///
    /// Clouds that do not fit into the buffers of the GPU are left out and get an entry in
    /// [`Self::refused`]. That is all of them when there is no room for the pixels of the screen
    /// or for [`Self::max_tiles`], [`Self::max_macro`] or [`Self::max_orbital`].
    pub fn encode(
        &mut self,
        queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
        pass: CloudEncode<'_>,
    ) -> Result<(), BufferTooLarge> {
        self.encode_inner(queue, encoder, pass)
    }

    /// Encode QAVR v3 compute passes with optional GPU timestamp instrumentation covering
    /// the entire compute span from first `classify` to last `expand`.
    #[cfg(feature = "diagnostics")]
    pub fn encode_timed(
        &mut self,
        queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
        pass: CloudEncode<'_>,
        timer: Option<&mut crate::gpu::PassTimer>,
    ) -> Result<(), BufferTooLarge> {
        let has_work = !pass.list.cloud_batches().is_empty()
            && !pass.list.cloud_instances().is_empty()
            && pass.width > 0
            && pass.height > 0;
        let timestamps = if has_work {
            timer.map_or((None, None), crate::gpu::PassTimer::compute_span)
        } else {
            (None, None)
        };
        self.encode_passes(queue, encoder, pass, timestamps)
    }

    /// Encode QAVR v3 compute passes without GPU timestamp instrumentation.
    pub fn encode_inner(
        &mut self,
        queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
        pass: CloudEncode<'_>,
    ) -> Result<(), BufferTooLarge> {
        self.encode_passes(queue, encoder, pass, (None, None))
    }

    /// Shared QAVR v3 compute pass encoder used by [`Self::encode`], [`Self::encode_timed`],
    /// and [`Self::encode_inner`].
    pub fn encode_passes(
        &mut self,
        queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
        pass: CloudEncode<'_>,
        (mut first_ts, mut last_ts): (
            Option<w::ComputePassTimestampWrites<'_>>,
            Option<w::ComputePassTimestampWrites<'_>>,
        ),
    ) -> Result<(), BufferTooLarge> {
        self.active_batches = 0;
        self.reclaim_dead_templates();
        let batches = pass.list.cloud_batches();
        let instances = pass.list.cloud_instances();
        if batches.is_empty() || instances.is_empty() || pass.width == 0 || pass.height == 0 {
            return Ok(());
        }

        let tile_limit = self.plan_dispatches(batches)?;
        if self.dispatches.is_empty() {
            return Ok(());
        }
        let counts = (instances.len() as u32, self.dispatches.len() as u32);
        if let Err(error) = self.ensure_resources(pass.width, pass.height, counts.0, counts.1) {
            self.refuse_planned(batches, error);
            return Ok(());
        }
        self.ensure_render_bg();
        queue.write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(instances));

        let view_mat = Mat4::from(pass.list.view_matrix());
        let inv_view = Mat4::from(pass.list.view_matrix().inverse());
        let proj = pass.list.projection_matrix();
        let sun_dir = pass.light.direction.normalize_or_zero();
        let sun_view = view_mat.transform_vector3(sun_dir).normalize_or_zero();
        let owner = self.micro_owner_mode(instances.len());
        let ortho = if pass.list.parallel().is_some() {
            1.0
        } else {
            0.0
        };
        let ndc_shift = if ortho > 0.5 {
            [proj.w_axis.x, proj.w_axis.y]
        } else {
            [-proj.z_axis.x, -proj.z_axis.y]
        };

        let dispatches = std::mem::take(&mut self.dispatches);
        for drawn in dispatches.chunk_by(|a, b| a.batch == b.batch) {
            let cloud = &batches[drawn[0].batch].cloud;
            self.refused.lift(cloud.key());
            self.ensure_template(queue, cloud.key(), &cloud.data)?;
        }
        self.dispatches = dispatches;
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
                sun_view: [
                    sun_view.x,
                    sun_view.y,
                    sun_view.z,
                    f32::from(instances.len() == 1),
                ],
                radiance: pass.light.radiance.extend(sun_dir.y).to_array(),
                sky: pass.light.sky.extend(0.0).to_array(),
                ground: pass.light.ground.extend(0.0).to_array(),
                config: [self.width, self.height, tile_limit, self.allocated_macro],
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
                extra_u: [
                    self.allocated_orbital,
                    u32::from(self.linear_output),
                    ndc_shift[0].to_bits(),
                    ndc_shift[1].to_bits(),
                ],
                tile_u: [dispatch.tiles.start, dispatch.tiles.end, 0, 0],
                fog_layer0: self.fog.layer0,
                fog_layer1: self.fog.layer1,
                fog_inscatter: self.fog.inscatter,
                fog_distance: self.fog.distance,
                fog_flags: [self.fog.vol_flags, 0, 0, 0],
            };
            let byte_off = u64::from(bi as u32) * u64::from(self.uniform_stride);
            queue.write_buffer(&self.uniform, byte_off, bytemuck::bytes_of(&ubo));
        }

        // Native fill avoids a screen-sized compute dispatch (and its 1D limit).
        encoder.clear_buffer(&self.micro_vis, 0, None);
        let fog_active = self.fog.is_active();
        let expand_pipe = if fog_active {
            &self.pipelines.expand_fog_pipe
        } else {
            &self.pipelines.expand_pipe
        };
        let total_dispatches = self.dispatches.len();
        for (bi, dispatch) in self.dispatches.iter().enumerate() {
            let key = batches[dispatch.batch].cloud.key();
            let Some(bg) = self.templates.get(&key).and_then(|t| t.comp_bg.as_ref()) else {
                continue;
            };
            let inst_count = dispatch.instances.len() as u32;
            let dyn_off = (bi as u32) * self.uniform_stride;
            {
                let ts = if bi == 0 { first_ts.take() } else { None };
                let mut cp = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                    label: Some("vela cloud qavr classify"),
                    timestamp_writes: ts,
                });
                cp.set_bind_group(0, bg, &[dyn_off]);
                // Only the tile queue is transient. Visibility, macro/orbital instances and
                // telemetry accumulate across all chunks and templates in a frame.
                cp.set_pipeline(if bi == 0 {
                    &self.pipelines.reset_pipe
                } else {
                    &self.pipelines.reset_batch_pipe
                });
                cp.dispatch_workgroups(1, 1, 1);
                cp.set_pipeline(&self.pipelines.classify_pipe);
                cp.dispatch_workgroups(inst_count.div_ceil(64), 1, 1);
                cp.set_pipeline(&self.pipelines.prepare_pipe);
                cp.dispatch_workgroups(1, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&self.state, 32, &self.work_indirect, 0, 16);
            {
                let ts = if bi + 1 == total_dispatches {
                    last_ts.take()
                } else {
                    None
                };
                let mut cp = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                    label: Some("vela cloud qavr expand"),
                    timestamp_writes: ts,
                });
                cp.set_bind_group(0, bg, &[dyn_off]);
                cp.set_pipeline(expand_pipe);
                cp.dispatch_workgroups_indirect(&self.work_indirect, 0);
            }
        }
        self.active_fog = fog_active;
        self.active_batches = batches.len() as u32;
        Ok(())
    }

    /// Execute the 3 indirect draws (macro ray-sphere quads, micro-splat resolve, and additive
    /// GTO/volumetric orbital quads) inside a caller-owned Reverse-Z `wgpu::RenderPass`.
    pub fn draw(&self, pass: &mut w::RenderPass<'_>) {
        if self.active_batches == 0 {
            return;
        }
        let Some(rend_bg) = &self.rend_bg else {
            return;
        };
        pass.set_bind_group(0, rend_bg, &[]);
        if self.active_fog {
            pass.set_pipeline(&self.pipelines.macro_fog_pipe);
            pass.draw_indirect(&self.state, 0);
            pass.set_pipeline(&self.pipelines.micro_fog_pipe);
            pass.draw_indirect(&self.state, 16);
            pass.set_pipeline(&self.pipelines.orbital_fog_pipe);
            pass.draw_indirect(&self.state, 80);
        } else {
            pass.set_pipeline(&self.pipelines.macro_pipe);
            pass.draw_indirect(&self.state, 0);
            pass.set_pipeline(&self.pipelines.micro_pipe);
            pass.draw_indirect(&self.state, 16);
            pass.set_pipeline(&self.pipelines.orbital_pipe);
            pass.draw_indirect(&self.state, 80);
        }
    }

    /// Bytes of `micro_vis` for one word a pixel.
    pub fn micro_bytes(&self) -> u64 {
        u64::from(self.width) * u64::from(self.height) * 4
    }

    /// How the shaders learn the instance of a micro pixel: `CloudFrame::sun_view.w`.
    pub fn micro_owner_mode(&self, instances: usize) -> f32 {
        match instances {
            1 => 1.,
            2..=MAX_MICRO_OWNERS
                if self.micro_owners
                    && self.pipelines.owners_pipe.is_some()
                    && self.micro_vis.size() >= 2 * self.micro_bytes() =>
            {
                2.
            }
            _ => 0.,
        }
    }

    /// Composite over an existing reverse-Z target. Supply the visibility
    /// attachment for linear output with post enabled, matching `with_output`.
    pub fn composite(
        &self,
        encoder: &mut w::CommandEncoder,
        target: &w::TextureView,
        depth: &w::TextureView,
        visibility: Option<&w::TextureView>,
    ) {
        let color = w::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: w::Operations {
                load: w::LoadOp::Load,
                store: w::StoreOp::Store,
            },
        };
        let attachments = [
            Some(color.clone()),
            visibility.map(|view| w::RenderPassColorAttachment { view, ..color }),
        ];
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("vela-lighting clouds"),
            color_attachments: &attachments[..1 + usize::from(visibility.is_some())],
            depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(w::Operations {
                    load: w::LoadOp::Load,
                    store: w::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        self.draw(&mut pass);
    }

    /// Schedule a non-blocking 96-byte counter copy after `encode`.
    pub fn request_stats(&mut self, encoder: &mut w::CommandEncoder) {
        if self.stat_readback.is_pending() || self.active_batches == 0 {
            return;
        }
        encoder.copy_buffer_to_buffer(&self.state, 0, &self.stat_staging, 0, STATE_BYTES);
        self.stat_readback.map(encoder, &self.stat_staging, ..);
    }

    /// Consume any completed async counter readback without blocking.
    pub fn poll_stats(&mut self) -> CloudStats {
        if self.stat_readback.take() == Some(true) {
            if let Ok(bytes) = self.stat_staging.get_mapped_range(..) {
                let st = bytemuck::pod_read_unaligned::<[u32; 28]>(&bytes);
                self.stats = CloudStats {
                    instances_visible: st[14],
                    instances_culled: st[15],
                    particles_scheduled: st[16],
                    macro_spheres: st[1].min(self.allocated_macro),
                    micro_splats: st[13],
                    work_tiles: st[17],
                    macro_overflow: st[19],
                    orbital_spheres: st[21].min(self.allocated_orbital),
                    orbital_overflow: st[18],
                    tile_overflow: st[24],
                };
            }
            self.stat_staging.unmap();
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
            + self.orbital_spheres.size()
            + self.micro_vis.size()
            + tmpl
    }

    pub fn sphere_stride() -> u64 {
        size_of::<Sphere>() as u64
    }
}
