//! Batched GPU compute skinning for crowds sharing a [`SkinMesh`].
//!
//! Packs all active characters' poses into one shared storage buffer with a descriptor table and
//! skins the entire chunk in a single `dispatch_workgroups(vertex_count.div_ceil(64), active, 1)`
//! call — eliminating per-character compute passes, bind-group switches, and `write_buffer` calls.
//! Vertices of more workgroups than one dimension takes go in rows along the third.

use super::{BATCH_SHADER, SkinMesh, SkinningPipeline};
#[cfg(feature = "post")]
use super::{NEXT_DISPATCH, PreviousPositions};
use crate::{
    animation::{AnimationError, BonePalette, Result},
    geometry::{Bounds, Data, Geometry, Mesh},
    gpu::{GeometryPool, w},
    scene::{Object, Scene},
    shader::gpu_bridge::{LazyCompute, LazyPipeline, PipelineSet},
};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

/// Pose buffers of a chunk that need no growth of the list: frames on their way, and a spare.
pub const POSE_BUFFERS: usize = 4;

/// Monotonic batch identity so handles from one [`SkinBatch`] are rejected by another.
pub static NEXT_BATCH_ID: AtomicU64 = AtomicU64::new(1);

/// Generational handle identifying one live character inside a specific [`SkinBatch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SkinBatchId {
    pub batch: u64,
    pub index: u32,
    pub generation: u32,
}

/// Slot table entry mapping a [`SkinBatchId`] index to its fixed chunk/local storage and
/// current generation.
pub struct SkinBatchSlot {
    pub chunk: usize,
    pub local_index: usize,
    pub generation: u32,
    pub instance: Option<SkinBatchInstance>,
}

/// Per-character handle state inside a [`SkinBatch`].
pub struct SkinBatchInstance {
    pub chunk: usize,
    pub local_index: usize,
    pub geometry: Geometry,
    pub history: bool,
    pub pending: bool,
    /// Whether vertex deformation emits screen-space velocity for post shutter blur (default `true`).
    pub deformation_motion: bool,
    /// Minimum per-component bone/morph delta required before emitting deformation velocity.
    pub deformation_motion_threshold: f32,
}

/// Header, descriptors and poses of one dispatch. A queue write lands before everything in the
/// next submission, so two dispatches recorded for one submission may not share a buffer.
pub struct SkinBatchPose {
    pub buffer: w::Buffer,
    /// [`GeometryPool::vertices`] that the group was made for, and the group.
    pub binding: Option<(w::Buffer, w::BindGroup)>,
    /// A second owner is the command buffer that reads `buffer`. It lets go when the GPU has
    /// finished with it, or when it is dropped without a submission.
    pub reader: Arc<()>,
}

impl SkinBatchPose {
    pub fn new(device: &w::Device, bytes: u64) -> Self {
        Self {
            buffer: device.create_buffer(&w::BufferDescriptor {
                label: Some("skin batch poses"),
                size: bytes,
                usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            binding: None,
            reader: Arc::new(()),
        }
    }

    /// Whether no recorded or running dispatch reads this buffer.
    pub fn is_free(&self) -> bool {
        Arc::strong_count(&self.reader) == 1
    }

    /// Keep the buffer from being written again until the commands of `pass` are done.
    pub fn hold(&self, pass: &w::ComputePass<'_>) {
        let reader = Arc::clone(&self.reader);
        pass.on_submitted_work_done(move || drop(reader));
    }
}

/// Lazily created GPU buffers for one [`SkinBatchChunk`]. Once created, `previous` is immutable so
/// per-slot deformation velocity views remain valid for the chunk's lifetime.
pub struct SkinBatchChunkGpu {
    /// One for each dispatch the GPU has not finished: usually one per frame on its way. The
    /// list does not shrink: after a burst of dispatches its buffers stay for the next one.
    pub poses: Vec<SkinBatchPose>,
    pub previous: w::Buffer,
}

impl SkinBatchChunkGpu {
    /// A buffer of at least `bytes` that nothing reads. `full` is what the whole chunk needs:
    /// a new buffer grows in powers of two up to that.
    pub fn free_pose(&mut self, device: &w::Device, bytes: u64, full: u64) -> &mut SkinBatchPose {
        let fits = |pose: &SkinBatchPose| pose.is_free() && pose.buffer.size() >= bytes;
        let at = self.poses.iter().position(fits).unwrap_or_else(|| {
            let size = bytes.next_power_of_two().min(full).max(bytes);
            let pose = SkinBatchPose::new(device, size);
            // One that is free but too small would never be used again.
            if let Some(at) = self.poses.iter().position(SkinBatchPose::is_free) {
                self.poses[at] = pose;
                at
            } else {
                self.poses.push(pose);
                self.poses.len() - 1
            }
        });
        &mut self.poses[at]
    }
}

/// Contiguous storage chunk of characters sharing a [`SkinMesh`] and one GPU dispatch.
pub struct SkinBatchChunk {
    pub capacity: usize,
    pub slot_ids: Vec<u32>,
    /// Flat per-instance poses (`local_index * per_char .. (local_index + 1) * per_char`).
    pub poses_cpu: Vec<[f32; 4]>,
    /// Reusable descriptor header buffer (`[head, desc_0, ..., desc_{active-1}]`).
    pub header_cpu: Vec<[f32; 4]>,
    /// Reusable compacted upload buffer for sparse (< 50% active or single-instance) updates.
    pub sparse_cpu: Vec<[f32; 4]>,
    /// Scratch indices of active instances dispatched in the current frame.
    pub active_scratch: Vec<(u32, usize, u32)>,
    pub gpu: Option<SkinBatchChunkGpu>,
}

/// Batched GPU skinning manager for any number of characters sharing one [`Arc<SkinMesh>`].
///
/// Spawn character slots with [`Self::spawn`], retire them with [`Self::despawn`] (recycling
/// storage via a free list and rejecting stale/foreign handles), update poses via
/// [`Self::prepare`] or [`Self::stage`], then call [`Self::encode`] or [`Self::dispatch`] to skin
/// all pending characters in one compute dispatch per chunk. Several of these calls may go into
/// one submission, each with the poses of its own time: a view, new poses, another view.
pub struct SkinBatch {
    pub id: u64,
    pub mesh: Arc<SkinMesh>,
    pub pipeline: Arc<SkinningPipeline>,
    pub batch_pipeline: LazyCompute,
    pub per_char: usize,
    pub max_per_chunk: usize,
    pub initial_chunk_capacity: usize,
    pub slots: Vec<SkinBatchSlot>,
    pub free_slots: Vec<u32>,
    pub chunks: Vec<SkinBatchChunk>,
}

impl SkinningPipeline {
    /// Lazily create the batched compute pipeline on first [`SkinBatch::new`].
    /// On native targets compilation starts on a background thread immediately so callers that
    /// only use single-instance [`super::GpuSkin`] pay zero startup or binary-size cost; on
    /// `wasm32` it stays deferred for async prewarm (`SkinBatch::pipelines`) or first use.
    pub fn batch_pipeline(&self, device: &w::Device) -> &LazyCompute {
        self.batch_pipeline.get_or_init(|| {
            let pass = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some("Vela skinning batch"),
                bind_group_layouts: &[Some(&self.layout)],
                immediate_size: 0,
            });
            let lazy = LazyPipeline::new(device, move |device| {
                let module = device.create_shader_module(w::ShaderModuleDescriptor {
                    label: Some("Vela skinning batch"),
                    source: w::ShaderSource::Wgsl(BATCH_SHADER.into()),
                });
                device.create_compute_pipeline(&w::ComputePipelineDescriptor {
                    label: Some("Vela skinning batch"),
                    layout: Some(&pass),
                    module: &module,
                    entry_point: Some("skin_batch"),
                    compilation_options: Default::default(),
                    cache: vela_shader::pipeline_cache!(device),
                })
            });
            #[cfg(not(target_arch = "wasm32"))]
            {
                let lazy = lazy.clone();
                self.batch_warming.start("vela-skin-prewarm", move || {
                    lazy.build();
                });
            }
            lazy
        })
    }
}

/// True if any staged bone matrix row or morph weight in `pose` changed by more than `eps`.
#[inline]
pub fn pose_slice_moved(pose: &[[f32; 4]], bones: usize, eps: f32) -> bool {
    let eps = eps.max(0.0);
    let (bone_rows, morphs) = pose.split_at(bones * 6);
    for bone in bone_rows.as_chunks::<6>().0 {
        for r in 0..3 {
            for c in 0..4 {
                if (bone[r][c] - bone[r + 3][c]).abs() > eps {
                    return true;
                }
            }
        }
    }
    for w in morphs {
        if (w[0] - w[1]).abs() > eps {
            return true;
        }
    }
    false
}

/// Maximum number of characters sharing `mesh` that fit inside one storage-buffer chunk and one
/// 2D compute dispatch on `device`.
pub fn max_batch_chunk_instances(device: &w::Device, mesh: &SkinMesh) -> usize {
    let n = mesh.template.vertices().len().max(1);
    let per_char = mesh.bones * 6 + mesh.targets;
    let limit_vec4 = (device.limits().max_storage_buffer_binding_size as usize / 16).min(1 << 24);
    let by_prev = limit_vec4 / n;
    let by_pose = limit_vec4.saturating_sub(1) / (1 + per_char);
    let by_wg = device.limits().max_compute_workgroups_per_dimension as usize;
    by_prev.min(by_pose).min(by_wg).max(1)
}

impl SkinBatch {
    /// Create a batch skinner for `mesh`, pre-sized for `capacity` characters in chunk 0.
    /// Triggers background compilation of the batched compute pipeline on first call.
    pub fn new(device: &w::Device, mesh: Arc<SkinMesh>, capacity: usize) -> Self {
        let id = NEXT_BATCH_ID.fetch_add(1, Ordering::Relaxed);
        let per_char = mesh.bones * 6 + mesh.targets;
        let max_per_chunk = max_batch_chunk_instances(device, &mesh);
        let initial_chunk_capacity = capacity.clamp(1, max_per_chunk);
        let pipeline = Arc::clone(&mesh.pipeline);
        let batch_pipeline = pipeline.batch_pipeline(device).clone();
        let mut chunks = Vec::with_capacity(capacity.div_ceil(max_per_chunk).max(1));
        chunks.push(SkinBatchChunk {
            capacity: initial_chunk_capacity,
            slot_ids: Vec::with_capacity(initial_chunk_capacity),
            poses_cpu: Vec::with_capacity(initial_chunk_capacity * per_char),
            header_cpu: Vec::with_capacity(1 + initial_chunk_capacity),
            sparse_cpu: Vec::new(),
            active_scratch: Vec::with_capacity(initial_chunk_capacity),
            gpu: None,
        });
        Self {
            id,
            mesh,
            pipeline,
            batch_pipeline,
            per_char,
            max_per_chunk,
            initial_chunk_capacity,
            slots: Vec::with_capacity(capacity),
            free_slots: Vec::with_capacity(initial_chunk_capacity),
            chunks,
        }
    }

    /// Pipelines used by this batch, for browser async prewarming via [`PipelineSet::compile`].
    pub fn pipelines(&self) -> PipelineSet {
        let mut set = PipelineSet::with_capacity(1);
        set.add(&self.batch_pipeline);
        set
    }

    /// Resolve a live slot matching `id`, rejecting foreign batches and stale generations.
    #[inline]
    pub fn slot(&self, id: SkinBatchId) -> Option<&SkinBatchSlot> {
        if id.batch != self.id {
            return None;
        }
        let slot = self.slots.get(id.index as usize)?;
        (slot.generation == id.generation && slot.instance.is_some()).then_some(slot)
    }

    /// Resolve a mutable live slot matching `id`, rejecting foreign batches and stale generations.
    #[inline]
    pub fn slot_mut(&mut self, id: SkinBatchId) -> Option<&mut SkinBatchSlot> {
        if id.batch != self.id {
            return None;
        }
        let slot = self.slots.get_mut(id.index as usize)?;
        (slot.generation == id.generation && slot.instance.is_some()).then_some(slot)
    }

    /// Return the live instance state for `id`, or `None` if foreign or despawned.
    #[inline]
    pub fn instance(&self, id: SkinBatchId) -> Option<&SkinBatchInstance> {
        self.slot(id)?.instance.as_ref()
    }

    /// Return mutable live instance state for `id` (e.g. to toggle `history` or
    /// `deformation_motion`), or `None` if foreign or despawned.
    #[inline]
    pub fn instance_mut(&mut self, id: SkinBatchId) -> Option<&mut SkinBatchInstance> {
        self.slot_mut(id)?.instance.as_mut()
    }

    /// Return the deformable [`Geometry`] handle for live instance `id`.
    #[inline]
    pub fn geometry(&self, id: SkinBatchId) -> Option<&Geometry> {
        self.instance(id).map(|inst| &inst.geometry)
    }

    /// Number of currently live character instances.
    #[inline]
    pub fn len(&self) -> usize {
        self.slots.iter().filter(|s| s.instance.is_some()).count()
    }

    /// True if no character instances are currently live.
    #[inline]
    pub fn is_empty(&self) -> bool {
        !self.slots.iter().any(|s| s.instance.is_some())
    }

    /// Spawn one independent character instance sharing [`Self::mesh`] and return its generational
    /// handle. Reuses despawned slots from [`Self::free_slots`] with clean pose history before
    /// allocating new chunk storage.
    pub fn spawn(&mut self) -> SkinBatchId {
        let g = &self.mesh.template;
        let geometry = Geometry(Arc::new(Data {
            #[cfg(feature = "gpu-skinning")]
            pose_bounds: Some(Box::new(std::sync::RwLock::new(self.mesh.initial_bounds))),
            vertices: g.0.vertices.clone(),
            indices: g.0.indices.clone(),
            attributes: g.0.attributes.clone(),
            #[cfg(feature = "virtual-geometry")]
            clusters: None,
            bounds: self.mesh.initial_bounds,
        }));
        if let Some(slot_index) = self.free_slots.pop() {
            let slot = &mut self.slots[slot_index as usize];
            let chunk_idx = slot.chunk;
            let local_index = slot.local_index;
            let start = local_index * self.per_char;
            self.chunks[chunk_idx].poses_cpu[start..start + self.per_char].fill([0.; 4]);
            slot.instance = Some(SkinBatchInstance {
                chunk: chunk_idx,
                local_index,
                geometry,
                history: false,
                pending: false,
                deformation_motion: true,
                deformation_motion_threshold: 1e-4,
            });
            return SkinBatchId {
                batch: self.id,
                index: slot_index,
                generation: slot.generation,
            };
        }
        let need_new_chunk = match self.chunks.last() {
            None => true,
            Some(c) => {
                c.slot_ids.len() >= self.max_per_chunk
                    || (c.gpu.is_some() && c.slot_ids.len() >= c.capacity)
            }
        };
        if need_new_chunk {
            let cap = self
                .chunks
                .last()
                .map_or(self.initial_chunk_capacity, |c| {
                    (c.capacity * 2).max(self.initial_chunk_capacity)
                })
                .min(self.max_per_chunk);
            self.chunks.push(SkinBatchChunk {
                capacity: cap,
                slot_ids: Vec::with_capacity(cap),
                poses_cpu: Vec::with_capacity(cap * self.per_char),
                header_cpu: Vec::with_capacity(1 + cap),
                sparse_cpu: Vec::new(),
                active_scratch: Vec::with_capacity(cap),
                gpu: None,
            });
        }
        let chunk_idx = self.chunks.len() - 1;
        let chunk = &mut self.chunks[chunk_idx];
        let local_index = chunk.slot_ids.len();
        if local_index >= chunk.capacity {
            chunk.capacity = (chunk.capacity * 2).min(self.max_per_chunk);
        }
        let slot_index = self.slots.len() as u32;
        chunk.slot_ids.push(slot_index);
        chunk
            .poses_cpu
            .resize((local_index + 1) * self.per_char, [0.; 4]);
        self.slots.push(SkinBatchSlot {
            chunk: chunk_idx,
            local_index,
            generation: 0,
            instance: Some(SkinBatchInstance {
                chunk: chunk_idx,
                local_index,
                geometry,
                history: false,
                pending: false,
                deformation_motion: true,
                deformation_motion_threshold: 1e-4,
            }),
        });
        SkinBatchId {
            batch: self.id,
            index: slot_index,
            generation: 0,
        }
    }

    /// Despawn a live character instance and return its slot to [`Self::free_slots`] with a
    /// bumped generation so stale handles are rejected. Returns [`AnimationError::Target`] for
    /// foreign, out-of-range, or already-despawned handles without mutating any live character.
    pub fn despawn(&mut self, id: SkinBatchId) -> Result<()> {
        if id.batch != self.id {
            return Err(AnimationError::Target);
        }
        let slot = self
            .slots
            .get_mut(id.index as usize)
            .ok_or(AnimationError::Target)?;
        if slot.generation != id.generation || slot.instance.is_none() {
            return Err(AnimationError::Target);
        }
        let chunk_idx = slot.chunk;
        let local_index = slot.local_index;
        slot.instance = None;
        let start = local_index * self.per_char;
        self.chunks[chunk_idx].poses_cpu[start..start + self.per_char].fill([0.; 4]);
        if let Some(next_gen) = slot.generation.checked_add(1) {
            slot.generation = next_gen;
            self.free_slots.push(id.index);
        }
        Ok(())
    }

    /// Stage explicit current & previous palettes/weights for instance `id` without touching a
    /// [`Scene`]. Call [`Self::encode`] or [`Self::dispatch`] once after staging all characters.
    pub fn stage(
        &mut self,
        id: SkinBatchId,
        palette: &BonePalette,
        weights: [&[f32]; 2],
    ) -> Result<()> {
        let bones_count = self.mesh.bones;
        let targets_count = self.mesh.targets;
        if palette.current.len() != bones_count
            || palette.previous.len() != bones_count
            || weights.iter().any(|w| w.len() != targets_count)
        {
            return Err(AnimationError::Skin);
        }
        let (chunk_idx, local_index) = {
            let inst = self.instance_mut(id).ok_or(AnimationError::Target)?;
            inst.pending = true;
            (inst.chunk, inst.local_index)
        };
        let chunk = &mut self.chunks[chunk_idx];
        let start = local_index * self.per_char;
        let pose = &mut chunk.poses_cpu[start..start + self.per_char];
        let (bones, morphs) = pose.split_at_mut(bones_count * 6);
        for ((dst, now), old) in bones
            .as_chunks_mut::<6>()
            .0
            .iter_mut()
            .zip(&palette.current)
            .zip(&palette.previous)
        {
            dst[..3].copy_from_slice(&now.transpose().to_cols_array_2d()[..3]);
            dst[3..].copy_from_slice(&old.transpose().to_cols_array_2d()[..3]);
        }
        for ((dst, &now), &old) in morphs.iter_mut().zip(weights[0]).zip(weights[1]) {
            *dst = [now, old, 0., 0.];
        }
        Ok(())
    }

    /// Prepare instance `id` before capturing views, updating GPU/CPU bounds on `followers` and
    /// retaining the prior displayed pose identically to [`super::GpuSkin::prepare`].
    pub fn prepare(
        &mut self,
        id: SkinBatchId,
        scene: &mut Scene,
        followers: &[Object],
        palette: &BonePalette,
        weights: &[f32],
    ) -> Result<Bounds> {
        let bones_count = self.mesh.bones;
        let targets_count = self.mesh.targets;
        if palette.current.len() != bones_count || weights.len() != targets_count {
            return Err(AnimationError::Skin);
        }
        if id.batch != self.id {
            return Err(AnimationError::Target);
        }
        let slot = self
            .slots
            .get_mut(id.index as usize)
            .ok_or(AnimationError::Target)?;
        if slot.generation != id.generation {
            return Err(AnimationError::Target);
        }
        let inst = slot.instance.as_mut().ok_or(AnimationError::Target)?;
        let bounds = self.mesh.bounds.evaluate(&palette.current, weights)?;
        if followers.iter().any(|&obj| {
            scene
                .get::<Mesh>(obj)
                .is_none_or(|m| m.geometry.key() != inst.geometry.key())
        }) {
            return Err(AnimationError::Mesh);
        }
        if let Some(b) = &inst.geometry.0.pose_bounds {
            *b.write().unwrap_or_else(|e| e.into_inner()) = bounds;
        }
        for &obj in followers {
            let mesh = scene.get_mut::<Mesh>(obj).ok_or(AnimationError::Mesh)?;
            let mut b = bounds;
            if let Some(levels) = &mesh.levels {
                for l in levels.iter() {
                    b = b.union(l.geometry.bounds());
                }
            }
            mesh.bounds = b;
            mesh.radius = b.half_size.length();
            mesh.sphere = crate::simd::BoundingSphere::new(b.center, mesh.radius);
        }
        let chunk = &mut self.chunks[inst.chunk];
        let start = inst.local_index * self.per_char;
        let pose = &mut chunk.poses_cpu[start..start + self.per_char];
        let (bones, morphs) = pose.split_at_mut(bones_count * 6);
        for (dst, now) in bones
            .as_chunks_mut::<6>()
            .0
            .iter_mut()
            .zip(&palette.current)
        {
            let rows = now.transpose().to_cols_array_2d();
            if !inst.history {
                dst[3..].copy_from_slice(&rows[..3]);
            } else if !inst.pending {
                dst.copy_within(0..3, 3);
            }
            dst[..3].copy_from_slice(&rows[..3]);
        }
        for (dst, &w) in morphs.iter_mut().zip(weights) {
            if !inst.history {
                dst[1] = w;
            } else if !inst.pending {
                dst[1] = dst[0];
            }
            dst[0] = w;
        }
        if !inst.history || pose_slice_moved(pose, bones_count, 0.0) {
            inst.pending = true;
        }
        Ok(bounds)
    }

    /// Open one compute pass on `encoder` and dispatch all pending characters in this batch.
    /// Returns the number of characters dispatched.
    pub fn encode(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
        pool: &GeometryPool,
    ) -> Result<usize> {
        if !self
            .slots
            .iter()
            .any(|s| s.instance.as_ref().is_some_and(|i| i.pending))
        {
            return Ok(0);
        }
        let mut pass = encoder.begin_compute_pass(&Default::default());
        self.dispatch(device, queue, &mut pass, pool)
    }

    /// Upload all pending characters' poses in one batched write per chunk and record one
    /// `dispatch_workgroups(vertex_count.div_ceil(64), active, 1)` per chunk into `pass`, with
    /// more than one row of vertices where one dimension does not take them all.
    /// Returns the total number of characters dispatched.
    pub fn dispatch(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        pass: &mut w::ComputePass<'_>,
        pool: &GeometryPool,
    ) -> Result<usize> {
        let n = self.mesh.template.vertices().len();
        let bones = self.mesh.bones;
        let targets = self.mesh.targets;
        let per_char = self.per_char;
        let groups = (n as u32).div_ceil(64);
        // The shader takes the length of a row from the dispatch itself.
        let row = groups.min(device.limits().max_compute_workgroups_per_dimension);
        let rows = groups.div_ceil(row.max(1));
        let mut dispatched = 0usize;
        let mut pipeline_bound = false;

        for chunk in &mut self.chunks {
            let chunk_len = chunk.slot_ids.len();
            if chunk_len == 0 {
                continue;
            }
            chunk.active_scratch.clear();
            for (local_idx, &slot_id) in chunk.slot_ids.iter().enumerate() {
                let Some(inst) = self.slots[slot_id as usize].instance.as_mut() else {
                    continue;
                };
                if !inst.pending {
                    continue;
                }
                let Some(slot) = pool.slot(inst.geometry.key()) else {
                    if inst.history {
                        let start = local_idx * per_char;
                        let pose = &mut chunk.poses_cpu[start..start + per_char];
                        let (bone_rows, morphs) = pose.split_at_mut(bones * 6);
                        for bone in bone_rows.as_chunks_mut::<6>().0 {
                            bone.copy_within(0..3, 3);
                        }
                        for weight in morphs {
                            weight[1] = weight[0];
                        }
                        inst.history = false;
                    }
                    continue;
                };
                if slot.vertex_count as usize != n || slot.base_vertex > 1 << 24 {
                    return Err(AnimationError::Skin);
                }
                chunk
                    .active_scratch
                    .push((slot_id, local_idx, slot.base_vertex));
            }
            let active = chunk.active_scratch.len();
            if active == 0 {
                continue;
            }
            let prev_slots = chunk.capacity.max(chunk_len);
            // Small batches (<=2 active) pack into sparse_cpu so they issue 1 write_buffer
            // instead of 2 separate header+pose uploads, beating or matching standalone GpuSkin.
            let dense = active > 2 && active * 2 >= chunk_len;
            let upload_vec4s = if dense {
                1 + active + chunk_len * per_char
            } else {
                1 + active + active * per_char
            };
            let needed_pose_bytes = (upload_vec4s as u64) * 16;

            let gpu = chunk.gpu.get_or_insert_with(|| {
                let previous = device.create_buffer(&w::BufferDescriptor {
                    label: Some("skin batch previous"),
                    size: (prev_slots * n) as u64 * 16,
                    usage: w::BufferUsages::STORAGE
                        | w::BufferUsages::VERTEX
                        | w::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                SkinBatchChunkGpu {
                    poses: Vec::with_capacity(POSE_BUFFERS),
                    previous,
                }
            });
            let full_pose_bytes = ((1 + prev_slots + prev_slots * per_char) as u64) * 16;
            let previous = gpu.previous.clone();
            // After the pool has grown, spare buffers may never be taken again. All let go of the
            // old vertices, or those would stay in memory as long as the batch.
            for pose in &mut gpu.poses {
                pose.binding.take_if(|(buf, _)| buf != &pool.vertices);
            }
            let pose = gpu.free_pose(device, needed_pose_bytes, full_pose_bytes);

            if dense {
                chunk.header_cpu.clear();
                chunk
                    .header_cpu
                    .push([n as f32, bones as f32, targets as f32, active as f32]);
                let pose_data_base = 1 + active;
                for &(_, local_idx, dst_base) in &chunk.active_scratch {
                    let prev_base = (local_idx * n) as u32;
                    let pose_offset = (pose_data_base + local_idx * per_char) as u32;
                    chunk.header_cpu.push([
                        dst_base as f32,
                        prev_base as f32,
                        pose_offset as f32,
                        0.,
                    ]);
                }
                queue.write_buffer(&pose.buffer, 0, bytemuck::cast_slice(&chunk.header_cpu));
                if !chunk.poses_cpu.is_empty() {
                    queue.write_buffer(
                        &pose.buffer,
                        (pose_data_base as u64) * 16,
                        bytemuck::cast_slice(&chunk.poses_cpu),
                    );
                }
            } else {
                chunk.sparse_cpu.clear();
                chunk.sparse_cpu.reserve(upload_vec4s);
                chunk
                    .sparse_cpu
                    .push([n as f32, bones as f32, targets as f32, active as f32]);
                let pose_data_base = 1 + active;
                for (slot_i, &(_, local_idx, dst_base)) in chunk.active_scratch.iter().enumerate() {
                    let prev_base = (local_idx * n) as u32;
                    let pose_offset = (pose_data_base + slot_i * per_char) as u32;
                    chunk.sparse_cpu.push([
                        dst_base as f32,
                        prev_base as f32,
                        pose_offset as f32,
                        0.,
                    ]);
                }
                for &(_, local_idx, _) in &chunk.active_scratch {
                    let start = local_idx * per_char;
                    chunk
                        .sparse_cpu
                        .extend_from_slice(&chunk.poses_cpu[start..start + per_char]);
                }
                queue.write_buffer(&pose.buffer, 0, bytemuck::cast_slice(&chunk.sparse_cpu));
            }

            let (_, group) = pose.binding.get_or_insert_with(|| {
                let buffers = [&self.mesh.source, &pose.buffer, &pool.vertices, &previous];
                let entries: [_; 4] = std::array::from_fn(|i| w::BindGroupEntry {
                    binding: i as u32,
                    resource: buffers[i].as_entire_binding(),
                });
                (
                    pool.vertices.clone(),
                    device.create_bind_group(&w::BindGroupDescriptor {
                        label: Some("skin batch"),
                        layout: &self.pipeline.layout,
                        entries: &entries,
                    }),
                )
            });
            if !pipeline_bound {
                pass.set_pipeline(&self.batch_pipeline);
                pipeline_bound = true;
            }
            pass.set_bind_group(0, &*group, &[]);
            pass.dispatch_workgroups(row, active as u32, rows);
            pose.hold(pass);

            for &(slot_id, local_idx, _) in &chunk.active_scratch {
                let Some(inst) = self.slots[slot_id as usize].instance.as_mut() else {
                    continue;
                };
                #[cfg(feature = "post")]
                if let Some(slot) = pool.slot(inst.geometry.key()) {
                    let stream = slot.deformation.get_or_init(|| {
                        crate::gpu::GpuRef::new(PreviousPositions {
                            buffer: previous.clone(),
                            offset: (local_idx * n) as u64 * 16,
                            revision: AtomicU64::new(0),
                        })
                    });
                    let start = local_idx * per_char;
                    let pose = &chunk.poses_cpu[start..start + per_char];
                    if inst.history
                        && inst.deformation_motion
                        && pose_slice_moved(pose, bones, inst.deformation_motion_threshold)
                    {
                        stream.revision.store(
                            NEXT_DISPATCH.fetch_add(1, Ordering::Relaxed),
                            Ordering::Relaxed,
                        );
                    }
                }
                #[cfg(not(feature = "post"))]
                let _ = local_idx;
                inst.history = true;
                inst.pending = false;
            }
            dispatched += active;
        }
        Ok(dispatched)
    }
}
