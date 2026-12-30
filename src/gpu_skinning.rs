//! Compute skinning into an indexed pool slot. Prepare all draws first, then
//! encode once before shadows/color. Share `geometry` across followers of the
//! same pose, never across independent players. Shadow layers are drawn again only when a pose
//! changes, see [`PoseRevision`].
use super::{GeometryPool, w};
use crate::shader::gpu_bridge::{LazyCompute, LazyPipeline};
use crate::{
    animation::{AnimationError, BonePalette, Influence, Result},
    geometry::{Bounds, Data, Geometry},
};
use std::sync::{Arc, OnceLock};
use w::util::DeviceExt;

pub const SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/skinning.wgsl"));
pub const BATCH_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/skinning_batch.wgsl"));

/// First three rows of a `Mat4`, packed for GPU skinning palettes.
#[inline]
pub fn mat4_rows3(m: glam::Mat4) -> [[f32; 4]; 3] {
    let [x, y, z, _] = crate::simd::mat4_rows(m);
    [x.to_array(), y.to_array(), z.to_array()]
}

/// Exact integer ceiling of `f32` used for vertex counts and `base_vertex` in `pose[0]`.
pub const MAX_SKIN_VERTICES: usize = 1 << 24;

pub struct SkinningPipeline {
    pub pipeline: LazyCompute,
    pub batch_pipeline: OnceLock<LazyCompute>,
    /// The thread that builds `batch_pipeline` ahead.
    #[cfg(not(target_arch = "wasm32"))]
    pub batch_warming: vela_shader::Warming,
    pub layout: w::BindGroupLayout,
}
impl SkinningPipeline {
    pub fn new(device: &w::Device) -> Self {
        let module = device.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("Vela skinning"),
            source: w::ShaderSource::Wgsl(SHADER.into()),
        });
        let layout = crate::shader_contracts::skinning_contract().create_bind_group_layout(
            device,
            0,
            Some("Vela skinning"),
        );
        let pass = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("Vela skinning"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = LazyPipeline::new(device, move |device| {
            device.create_compute_pipeline(&w::ComputePipelineDescriptor {
                label: Some("Vela skinning"),
                layout: Some(&pass),
                module: &module,
                entry_point: Some("skin"),
                compilation_options: Default::default(),
                cache: vela_shader::pipeline_cache!(device),
            })
        })
        .ahead();
        Self {
            pipeline,
            batch_pipeline: OnceLock::new(),
            #[cfg(not(target_arch = "wasm32"))]
            batch_warming: Default::default(),
            layout,
        }
    }
}

pub struct SkinSource<'a> {
    pub geometry: &'a Geometry,
    /// Initial mesh-local envelope. Use `geometry.bounds()` with `GpuSkin::prepare`,
    /// or supply a conservative whole-animation envelope for manual `encode`.
    pub bounds: Bounds,
    pub influences: &'a [Influence],
    pub bones: usize,
    #[cfg(feature = "morph-targets")]
    pub morphs: Option<&'a crate::animation::MorphTargets>,
}

#[cfg(feature = "post")]
pub static NEXT_DISPATCH: AtomicU64 = AtomicU64::new(1);

pub static NEXT_POSE: AtomicU64 = AtomicU64::new(1);

/// Names the pose in the pooled vertices of a deformable geometry. Shadow layers are drawn again
/// when it changes. `0`, the start: not known, so they are drawn in every frame.
///
/// [`GpuSkin`] gives each new pose a new number and keeps the number of a held one. After writing
/// vertices that a `GpuSkin` wrote before, call [`Self::renew`].
#[derive(Debug, Default)]
pub struct PoseRevision(pub AtomicU64);

impl PoseRevision {
    pub fn get(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
    pub fn set(&self, revision: u64) {
        self.0.store(revision, Ordering::Relaxed);
    }
    /// The vertices have changed.
    pub fn renew(&self) {
        self.set(NEXT_POSE.fetch_add(1, Ordering::Relaxed));
    }
}

impl Clone for PoseRevision {
    fn clone(&self) -> Self {
        Self(self.get().into())
    }
}

#[cfg(feature = "post")]
#[derive(Debug)]
pub struct PreviousPositions {
    pub buffer: w::Buffer,
    /// Byte offset of this mesh's previous positions within `buffer` (`0` for standalone [`GpuSkin`]).
    pub offset: u64,
    pub revision: std::sync::atomic::AtomicU64,
}

#[path = "gpu_skinning_batch.rs"]
pub mod batch;
pub use batch::*;

#[path = "skin_bounds.rs"]
pub mod bounds;
pub use bounds::SkinBounds;

/// Immutable GPU bind-pose vertex/influence/morph buffer and bounds shared across any number
/// of animated character instances via [`GpuSkin::from_mesh`]. Avoids duplicating bind-vertex
/// VRAM and CPU packing when spawning multi-instance crowds from the same `.vanim` mesh.
pub struct SkinMesh {
    pub source: w::Buffer,
    pub bounds: SkinBounds,
    pub template: Geometry,
    pub initial_bounds: Bounds,
    pub bones: usize,
    pub targets: usize,
    pub pipeline: Arc<SkinningPipeline>,
}

impl SkinMesh {
    /// Pack and upload immutable bind-pose vertices, influences, and optional morph deltas once.
    pub fn new(
        device: &w::Device,
        pipeline: Arc<SkinningPipeline>,
        input: SkinSource<'_>,
    ) -> Result<Self> {
        let g = input.geometry;
        let n = g.vertices().len();
        let bones = input.bones;
        if !input.bounds.center.is_finite()
            || !input.bounds.half_size.is_finite()
            || input.bounds.half_size.min_element() < 0.
            || n == 0
            || input.influences.len() != if bones > 0 { n } else { 0 }
        {
            return Err(AnimationError::Mesh);
        }
        if n > MAX_SKIN_VERTICES {
            return Err(AnimationError::Limit {
                kind: "vertices",
                value: n as u64,
                limit: MAX_SKIN_VERTICES as u64,
            });
        }
        if bones > 65536 {
            return Err(AnimationError::Limit {
                kind: "bones",
                value: bones as u64,
                limit: 65536,
            });
        }
        #[cfg(feature = "morph-targets")]
        let deltas = match input.morphs {
            Some(m) if m.vertices == n && m.deltas.len().is_multiple_of(n) => m.deltas.as_slice(),
            Some(_) => return Err(AnimationError::Mesh),
            None => &[],
        };
        #[cfg(feature = "morph-targets")]
        let targets = deltas.len() / n;
        #[cfg(not(feature = "morph-targets"))]
        let targets = 0;
        if targets > MAX_SKIN_VERTICES {
            return Err(AnimationError::Limit {
                kind: "morph targets",
                value: targets as u64,
                limit: MAX_SKIN_VERTICES as u64,
            });
        }
        let limits = device.limits();
        let max_bytes = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        let source_bytes = (n as u64)
            .saturating_mul((4u64).saturating_add((targets as u64).saturating_mul(2)))
            .saturating_mul(16);
        if source_bytes > max_bytes {
            return Err(AnimationError::Limit {
                kind: "source buffer bytes",
                value: source_bytes,
                limit: max_bytes,
            });
        }
        let pose_bytes = (1u64)
            .saturating_add((bones as u64).saturating_mul(6))
            .saturating_add(targets as u64)
            .saturating_mul(16);
        if pose_bytes > max_bytes {
            return Err(AnimationError::Limit {
                kind: "pose buffer bytes",
                value: pose_bytes,
                limit: max_bytes,
            });
        }
        let size = (source_bytes / 16) as usize;
        let mut data = Vec::with_capacity(size);
        for (i, v) in g.vertices().iter().enumerate() {
            let [x, y, z] = v.position;
            let [a, b, c] = v.normal;
            data.extend([[x, y, z, 1.], [a, b, c, 0.]]);
            if bones > 0 {
                let j = input.influences[i].normalized(bones)?;
                data.extend([j.joints.map(f32::from), j.weights]);
            } else {
                data.extend([[0.; 4]; 2]);
            }
        }
        #[cfg(feature = "morph-targets")]
        for d in deltas {
            data.extend([
                d.position.extend(0.).to_array(),
                d.normal.extend(0.).to_array(),
            ]);
        }
        let source = device.create_buffer_init(&w::util::BufferInitDescriptor {
            label: Some("skin bind vertices"),
            contents: bytemuck::cast_slice(&data),
            usage: w::BufferUsages::STORAGE,
        });
        let bounds = SkinBounds::new(&input)?;
        Ok(Self {
            source,
            bounds,
            template: g.clone(),
            initial_bounds: input.bounds.union(g.bounds()),
            bones,
            targets,
            pipeline,
        })
    }
}

/// Alias emphasizing per-instance state when instancing a shared [`Arc<SkinMesh>`].
pub type GpuSkinInstance = GpuSkin;

pub struct GpuSkin {
    /// Shared immutable bind-pose mesh & GPU `source` buffer.
    pub mesh: Arc<SkinMesh>,
    pub bounds: SkinBounds,
    pub history: bool,
    pub pending: bool,
    /// Dispatches on their way, and `history` before each.
    pub dispatched: Journal<bool>,
    /// Whether vertex deformation emits screen-space velocity for post shutter blur (default `true`).
    /// Disable on subtly breathing viewmodels to avoid full-screen idle shutter blur passes.
    pub deformation_motion: bool,
    /// Minimum per-component bone/morph delta required before emitting deformation velocity.
    pub deformation_motion_threshold: f32,
    pub geometry: Geometry,
    /// Refcounted handle to [`SkinMesh::source`] (shares the same underlying GPU buffer across instances).
    pub source: w::Buffer,
    pub frame: w::Buffer,
    /// Previous mesh-local positions (vec4 with w=1). Multiply by the previous
    /// model/view/projection for per-vertex motion; indexed relative to this mesh.
    pub previous: w::Buffer,
    pub staging: Vec<[f32; 4]>,
    /// Bones and weights of the last dispatch, and the [`PoseRevision`] it wrote.
    pub posed: (Vec<[f32; 4]>, u64),
    pub bones: usize,
    pub targets: usize,
    pub binding: Option<(w::Buffer, w::BindGroup)>,
    pub pipeline: Arc<SkinningPipeline>,
}
impl GpuSkin {
    /// Build a standalone single-instance [`GpuSkin`]. For crowds sharing a character mesh,
    /// construct one [`Arc<SkinMesh>`] via [`SkinMesh::new`] and spawn instances with [`Self::from_mesh`].
    pub fn new(
        device: &w::Device,
        pipeline: Arc<SkinningPipeline>,
        input: SkinSource<'_>,
    ) -> Result<Self> {
        let mesh = Arc::new(SkinMesh::new(device, pipeline, input)?);
        Ok(Self::from_mesh(device, mesh))
    }

    /// Spawn a lightweight per-character skinning instance sharing `mesh`'s immutable bind-vertex
    /// GPU buffer (`source`) and static bounds without re-uploading bind vertices.
    pub fn from_mesh(device: &w::Device, mesh: Arc<SkinMesh>) -> Self {
        let g = &mesh.template;
        let n = g.vertices().len();
        let bones = mesh.bones;
        let targets = mesh.targets;
        let staging = vec![[0.; 4]; 1 + bones * 6 + targets];
        let posed = (vec![[0.; 4]; bones * 3 + targets], 0);
        let frame = device.create_buffer(&w::BufferDescriptor {
            label: Some("skin pose"),
            size: staging.len() as u64 * 16,
            usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let previous = device.create_buffer(&w::BufferDescriptor {
            label: Some("previous positions"),
            size: n as u64 * 16,
            usage: w::BufferUsages::STORAGE | w::BufferUsages::VERTEX | w::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let geometry = Geometry(Arc::new(Data {
            #[cfg(feature = "gpu-skinning")]
            pose_bounds: Some(Box::new(std::sync::RwLock::new(mesh.initial_bounds))),
            vertices: g.0.vertices.clone(),
            indices: g.0.indices.clone(),
            attributes: g.0.attributes.clone(),
            #[cfg(feature = "virtual-geometry")]
            clusters: None,
            bounds: mesh.initial_bounds,
        }));
        let source = mesh.source.clone();
        let pipeline = mesh.pipeline.clone();
        let bounds = mesh.bounds.clone();
        Self {
            mesh,
            bounds,
            history: false,
            pending: false,
            dispatched: Journal::default(),
            deformation_motion: true,
            deformation_motion_threshold: 1e-4,
            geometry,
            source,
            frame,
            previous,
            staging,
            posed,
            bones,
            targets,
            binding: None,
            pipeline,
        }
    }
    /// Queue writes precede submission: submit before reusing this instance.
    /// Pass current/previous weights, equal on the first frame or a camera cut.
    pub fn encode(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
        pool: &GeometryPool,
        palette: &BonePalette,
        weights: [&[f32]; 2],
    ) -> Result<()> {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        self.encode_pass(device, queue, &mut pass, pool, palette, weights)
    }

    /// Batch distinct characters in one compute pass. Submit before encoding
    /// another pose for the same character (the frame buffer is reused).
    pub fn encode_pass(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        pass: &mut w::ComputePass<'_>,
        pool: &GeometryPool,
        palette: &BonePalette,
        weights: [&[f32]; 2],
    ) -> Result<()> {
        if pool.slot(self.geometry.key()).is_none() {
            // Nothing to pose where the GPU has no room for the mesh.
            if pool.refused_meshes.map.contains_key(&self.geometry.key()) {
                return Ok(());
            }
            return Err(AnimationError::Mesh);
        }
        if palette.current.len() != self.bones
            || palette.previous.len() != self.bones
            || weights.iter().any(|w| w.len() != self.targets)
        {
            return Err(AnimationError::Skin);
        }
        let (bones, morphs) = self.staging[1..].split_at_mut(self.bones * 6);
        for ((dst, now), old) in bones
            .as_chunks_mut::<6>()
            .0
            .iter_mut()
            .zip(&palette.current)
            .zip(&palette.previous)
        {
            dst[..3].copy_from_slice(&mat4_rows3(*now));
            dst[3..].copy_from_slice(&mat4_rows3(*old));
        }
        for ((dst, &now), &old) in morphs.iter_mut().zip(weights[0]).zip(weights[1]) {
            *dst = [now, old, 0., 0.];
        }
        self.pending = true;
        self.dispatch(device, queue, pass, pool)
    }
    /// Publish each prepared pose once. Additional views and LOD holds reuse
    /// the shared pool without overwriting the prior positions or revision.
    pub fn dispatch(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        pass: &mut w::ComputePass<'_>,
        pool: &GeometryPool,
    ) -> Result<()> {
        self.redo_dropped();
        if !self.pending {
            return Ok(());
        }
        let Some(slot) = pool.slot(self.geometry.key()) else {
            // Keep the pose pending until first visible. There is no rendered
            // predecessor in this pool, so suppress motion on that first draw.
            if self.history {
                let (bones, morphs) = self.staging[1..].split_at_mut(self.bones * 6);
                for bone in bones.as_chunks_mut::<6>().0 {
                    bone.copy_within(0..3, 3);
                }
                for weight in morphs {
                    weight[1] = weight[0];
                }
                self.history = false;
            }
            return Ok(());
        };
        let n = self.geometry.vertices().len();
        if slot.vertex_count as usize != n {
            return Err(AnimationError::Skin);
        }
        if slot.base_vertex as usize > MAX_SKIN_VERTICES {
            return Err(AnimationError::Limit {
                kind: "base_vertex",
                value: u64::from(slot.base_vertex),
                limit: MAX_SKIN_VERTICES as u64,
            });
        }
        self.staging[0] = [
            n as f32,
            self.bones as f32,
            self.targets as f32,
            slot.base_vertex as f32,
        ];
        queue.write_buffer(&self.frame, 0, bytemuck::cast_slice(&self.staging));
        if self
            .binding
            .as_ref()
            .is_some_and(|(buf, _)| buf != &pool.vertices)
        {
            self.binding = None;
        }
        let (_, group) = self.binding.get_or_insert_with(|| {
            let buffers = [&self.source, &self.frame, &pool.vertices, &self.previous];
            let entries: [_; 4] = std::array::from_fn(|i| w::BindGroupEntry {
                binding: i as u32,
                resource: buffers[i].as_entire_binding(),
            });
            (
                pool.vertices.clone(),
                device.create_bind_group(&w::BindGroupDescriptor {
                    label: Some("skin"),
                    layout: &self.pipeline.layout,
                    entries: &entries,
                }),
            )
        });
        pass.set_pipeline(&self.pipeline.pipeline);
        pass.set_bind_group(0, &*group, &[]);
        vela_shader::dispatch::dispatch_threads(pass, n as u32);
        #[cfg(feature = "post")]
        {
            let stream = slot.deformation.get_or_init(|| {
                super::GpuRef::new(PreviousPositions {
                    buffer: self.previous.clone(),
                    offset: 0,
                    revision: AtomicU64::new(0),
                })
            });
            if self.history
                && self.deformation_motion
                && self.pose_moved(self.deformation_motion_threshold)
            {
                stream.revision.store(
                    NEXT_DISPATCH.fetch_add(1, Ordering::Relaxed),
                    Ordering::Relaxed,
                );
            }
        }
        self.history = true;
        self.pending = false;
        Ok(())
    }

    /// Stage the pose of the last dispatch again if its encoder was dropped.
    pub fn redo_dropped(&mut self) {
        while let Some(history) = self.dispatched.take_last_dropped() {
            self.pending = true;
            self.history = history;
            // The vertices are not of this pose: what was drawn with them is not either.
            self.posed.1 = 0;
        }
        // A later dispatch wrote every vertex again.
        while self.dispatched.take_dropped().is_some() {}
    }

    /// The revision of the staged pose: a new one unless it equals the last dispatched pose.
    pub fn revise_pose(&mut self) -> u64 {
        let (bones, weights) = self.staging[1..].split_at(self.bones * 6);
        let bones = bones.as_chunks::<6>().0;
        let (posed, revision) = &mut self.posed;
        let (rows, posed_weights) = posed.split_at_mut(self.bones * 3);
        let rows = rows.as_chunks_mut::<3>().0;
        // A moving character differs in one of its first bones.
        let held = *revision != 0
            && rows.iter().zip(bones).all(|(old, new)| old[..] == new[..3])
            && (posed_weights.iter().zip(weights)).all(|(old, new)| old[0] == new[0]);
        if !held {
            for (old, new) in rows.iter_mut().zip(bones) {
                old.copy_from_slice(&new[..3]);
            }
            posed_weights.copy_from_slice(weights);
            *revision = NEXT_POSE.fetch_add(1, Ordering::Relaxed);
        }
        *revision
    }

    /// True if any staged bone matrix row or morph weight changed by more than `eps`.
    pub fn pose_moved(&self, eps: f32) -> bool {
        let eps = eps.max(0.0);
        let (bones, morphs) = self.staging[1..].split_at(self.bones * 6);
        for bone in bones.as_chunks::<6>().0 {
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
}
