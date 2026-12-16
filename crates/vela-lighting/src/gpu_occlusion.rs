//! Two-phase GPU occlusion culling of indirect draws against the depth pyramid.
use crate::{OcclusionStats, gpu_pyramid::DepthPyramid};
use glam::Mat4;
use std::sync::mpsc::{self, Receiver, SyncSender};
use wgpu as w;

pub const OCCLUSION_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/occlusion.wgsl"));
pub const COUNTS_BYTES: u64 = 8;

/// Draw candidates of one frame: tightly packed `DrawIndexedIndirectArgs` with
/// instance count 1, and the world box of each as two `vec4f` (center, half size).
#[derive(Clone, Copy)]
pub struct Candidates<'a> {
    /// `STORAGE | INDIRECT`, 20 bytes per candidate.
    pub draws: &'a w::Buffer,
    /// `STORAGE`, 32 bytes per candidate.
    pub boxes: &'a w::Buffer,
    pub count: u32,
}
/// `Params` of `occlusion.glsl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct OcclusionParams {
    pub clip: [[f32; 4]; 4],
    pub size: [f32; 4],
    pub state: [u32; 4],
}

/// A whole buffer at a binding.
pub fn entry(binding: u32, buffer: &w::Buffer) -> w::BindGroupEntry<'_> {
    w::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// Culls draw candidates on the GPU and writes the surviving indirect draws.
/// The early phase tests against the pyramid of the previous frame; what it
/// holds back is tested again in the late phase against this frame's depth, so
/// nothing visible is ever missing, whatever the camera did.
pub struct Occlusion {
    pub pyramid: DepthPyramid,
    pub pipeline: w::ComputePipeline,
    pub layout: w::BindGroupLayout,
    /// Parameters of the early and the late phase.
    pub params: [w::Buffer; 2],
    /// Indirect draws written by the early and the late phase, and their capacity.
    pub draws: Option<[w::Buffer; 2]>,
    pub capacity: u32,
    /// Bind groups of the two phases for the candidates of the prepared frame.
    pub groups: Option<[w::BindGroup; 2]>,
    /// Candidates of the prepared frame. Zero skips every pass.
    pub count: u32,
    /// View-projection of the prepared frame.
    pub clip: Mat4,
    /// GPU atomic counters `[early_drawn, late_drawn]` and async readback staging buffer.
    pub counts: w::Buffer,
    pub counts_staging: w::Buffer,
    pub stats_tx: SyncSender<bool>,
    pub stats_rx: Receiver<bool>,
    pub stats_pending: bool,
    pub inflight_candidates: u32,
    pub frame_ran: bool,
    pub last_encoded_ran: bool,
    pub sample_seq: u64,
    pub latest_stats: OcclusionStats,
}
impl Occlusion {
    pub fn new(device: &w::Device) -> Self {
        // SAFETY: Build-time Naga-validated GLSL shader matching crate::contracts::occlusion_contract().
        let module = unsafe {
            crate::gpu_layouts::create_trusted_shader_module(
                device,
                Some("vela-lighting occlusion"),
                OCCLUSION_SHADER,
            )
        };
        let storage = |binding, read_only| w::BindGroupLayoutEntry {
            binding,
            visibility: w::ShaderStages::COMPUTE,
            ty: w::BindingType::Buffer {
                ty: w::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label: Some("vela-lighting occlusion"),
            entries: &[
                w::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: w::ShaderStages::COMPUTE,
                    ty: w::BindingType::Buffer {
                        ty: w::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage(1, true),
                storage(2, true),
                storage(3, true),
                storage(4, false),
                w::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: w::ShaderStages::COMPUTE,
                    ty: w::BindingType::Texture {
                        sample_type: w::TextureSampleType::Float { filterable: false },
                        view_dimension: w::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                storage(6, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting occlusion"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&w::ComputePipelineDescriptor {
            label: Some("vela-lighting occlusion"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("cull"),
            compilation_options: crate::gpu_layouts::FAST_PIPELINE_OPTIONS,
            cache: vela_shader::pipeline_cache!(device),
        });
        let params = [0, 1].map(|_| {
            device.create_buffer(&w::BufferDescriptor {
                label: Some("vela-lighting occlusion params"),
                size: size_of::<OcclusionParams>() as u64,
                usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let counts = device.create_buffer(&w::BufferDescriptor {
            label: Some("vela-lighting occlusion counts"),
            size: COUNTS_BYTES,
            usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_SRC | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let counts_staging = device.create_buffer(&w::BufferDescriptor {
            label: Some("vela-lighting occlusion counts staging"),
            size: COUNTS_BYTES,
            usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let (stats_tx, stats_rx) = mpsc::sync_channel(1);
        Self {
            pyramid: DepthPyramid::new(device),
            pipeline,
            layout,
            params,
            draws: None,
            capacity: 0,
            groups: None,
            count: 0,
            clip: Mat4::IDENTITY,
            counts,
            counts_staging,
            stats_tx,
            stats_rx,
            stats_pending: false,
            inflight_candidates: 0,
            frame_ran: false,
            last_encoded_ran: false,
            sample_seq: 0,
            latest_stats: OcclusionStats::default(),
        }
    }
    /// Set up both phases for the candidates of a frame drawn with `clip` into a
    /// depth target of `size` texels. Without candidates the frame runs no test.
    pub fn prepare(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        candidates: Option<Candidates<'_>>,
        (clip, size): (Mat4, [u32; 2]),
    ) {
        self.count = 0;
        self.groups = None;
        self.clip = clip;
        let Some(candidates) = candidates.filter(|c| c.count > 0 && !size.contains(&0)) else {
            return;
        };
        if self.pyramid.source != size || self.pyramid.texture.is_none() {
            self.pyramid.resize(device, size);
        }
        let Some(texture) = &self.pyramid.texture else {
            return;
        };
        if self.draws.is_none() || self.capacity < candidates.count {
            self.capacity = candidates.count.next_power_of_two().max(256);
            self.draws = Some([0, 1].map(|_| {
                device.create_buffer(&w::BufferDescriptor {
                    label: Some("vela-lighting occlusion draws"),
                    size: u64::from(self.capacity) * 20,
                    usage: w::BufferUsages::STORAGE
                        | w::BufferUsages::INDIRECT
                        | w::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                })
            }));
        }
        let Some([early, late]) = &self.draws else {
            return;
        };
        let size_f = [
            size[0] as f32,
            size[1] as f32,
            self.pyramid.levels.len() as f32,
            0.,
        ];
        // Early: the camera and depth of the previous frame. Late: this frame's.
        let phases = [
            (self.pyramid.clip, [0, u32::from(self.pyramid.valid)]),
            (clip, [1, 1]),
        ];
        for (buffer, (clip, [late, valid])) in self.params.iter().zip(phases) {
            let params = OcclusionParams {
                clip: clip.to_cols_array_2d(),
                size: size_f,
                state: [candidates.count, late, valid, 0],
            };
            queue.write_buffer(buffer, 0, bytemuck::bytes_of(&params));
        }
        let view = texture.create_view(&Default::default());
        let group = |params: &w::Buffer, earlier: &w::Buffer, result: &w::Buffer| {
            device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("vela-lighting occlusion"),
                layout: &self.layout,
                entries: &[
                    entry(0, params),
                    entry(1, candidates.boxes),
                    entry(2, candidates.draws),
                    entry(3, earlier),
                    entry(4, result),
                    w::BindGroupEntry {
                        binding: 5,
                        resource: w::BindingResource::TextureView(&view),
                    },
                    entry(6, &self.counts),
                ],
            })
        };
        // The early phase has no earlier result: it reads the candidates in that slot.
        self.groups = Some([
            group(&self.params[0], candidates.draws, early),
            group(&self.params[1], early, late),
        ]);
        self.count = candidates.count;
    }
    /// Whether the prepared frame has candidates to test.
    pub fn active(&self) -> bool {
        self.count > 0 && self.groups.is_some() && self.draws.is_some()
    }
    /// The indirect draws of a phase (0 early, 1 late) and their number.
    pub fn draws(&self, phase: usize) -> Option<(&w::Buffer, u32)> {
        let draws = self.draws.as_ref()?;
        self.active().then_some((&draws[phase], self.count))
    }
    /// Clear GPU drawn-range counters before encoding phase 0 of a frame.
    pub fn begin_frame(&mut self, encoder: &mut w::CommandEncoder) {
        self.frame_ran = true;
        encoder.clear_buffer(&self.counts, 0, None);
    }
    /// Run one phase: 0 early, 1 late.
    pub fn cull(&self, encoder: &mut w::CommandEncoder, phase: usize) {
        self.cull_timed(encoder, phase, None);
    }
    /// Run one phase with optional GPU timestamp writes: 0 early, 1 late.
    pub fn cull_timed(
        &self,
        encoder: &mut w::CommandEncoder,
        phase: usize,
        timestamp_writes: Option<w::ComputePassTimestampWrites<'_>>,
    ) {
        let Some(groups) = &self.groups else {
            return;
        };
        let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
            label: Some("vela-lighting occlusion"),
            timestamp_writes,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &groups[phase], &[]);
        pass.dispatch_workgroups(self.count.div_ceil(64), 1, 1);
    }
    /// Schedule non-blocking readback of the frame's early/late drawn range counts.
    pub fn finish_stats(&mut self, encoder: &mut w::CommandEncoder) {
        let ran = std::mem::replace(&mut self.frame_ran, false);
        self.last_encoded_ran = ran;
        if !ran {
            if !self.stats_pending {
                self.latest_stats = OcclusionStats::default();
            }
            return;
        }
        if self.stats_pending {
            return;
        }
        encoder.copy_buffer_to_buffer(&self.counts, 0, &self.counts_staging, 0, COUNTS_BYTES);
        let tx = self.stats_tx.clone();
        encoder.map_buffer_on_submit(&self.counts_staging, w::MapMode::Read, .., move |r| {
            let _ = tx.try_send(r.is_ok());
        });
        self.inflight_candidates = self.count;
        self.stats_pending = true;
    }
    /// Consume any completed async GPU readback of skipped/drawn range counts.
    pub fn poll_stats(&mut self) -> OcclusionStats {
        if let Ok(mapped) = self.stats_rx.try_recv() {
            self.stats_pending = false;
            if mapped {
                if let Ok(bytes) = self.counts_staging.get_mapped_range(..) {
                    let [early_drawn, late_drawn] =
                        bytemuck::pod_read_unaligned::<[u32; 2]>(&bytes);
                    let candidates = self.inflight_candidates;
                    let skipped = candidates.saturating_sub(early_drawn.saturating_add(late_drawn));
                    self.sample_seq = self.sample_seq.wrapping_add(1);
                    self.latest_stats = OcclusionStats {
                        sample_seq: self.sample_seq,
                        candidates,
                        early_drawn,
                        late_drawn,
                        skipped,
                    };
                }
                self.counts_staging.unmap();
            }
        }
        if !self.last_encoded_ran {
            self.latest_stats = OcclusionStats::default();
        }
        self.latest_stats
    }
}
