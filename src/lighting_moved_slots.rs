//! Bring a prepared frame up to date with a pool that has changed since.
use super::*;

/// The pool as [`LightingPipeline::prepare`] left it.
#[derive(Default)]
pub struct Prepared {
    /// [`GeometryPool::slot_layout`].
    pub layout: [u64; 3],
    /// Encoding gets no queue of its own. What it writes arrives before the frame is submitted.
    pub queue: Option<w::Queue>,
    /// The main view was culled against the depth pyramid.
    pub hiz: bool,
    /// Instance buffer pinned during `prepare` so another camera cannot overwrite its rows.
    pub instances: Option<(w::Buffer, u64, crate::gpu::GpuRef<()>)>,
}

/// What the GPU culling of clusters reads of the shared scene.
pub fn cluster_pool(gpu: &GpuScene) -> gpu::GpuClusterPoolRef<'_> {
    cluster_pool_with(gpu, (&gpu.instances.buffer, gpu.instances.generation))
}

/// Like [`cluster_pool`], binding an explicit instance buffer and generation.
pub fn cluster_pool_with<'a>(
    gpu: &'a GpuScene,
    (instances, instances_generation): (&'a w::Buffer, u64),
) -> gpu::GpuClusterPoolRef<'a> {
    let pool = &gpu.pool;
    gpu::GpuClusterPoolRef {
        vertices: &pool.vertices,
        cluster_meta: &pool.clusters,
        cluster_verts: &pool.cluster_verts,
        cluster_tris: &pool.cluster_tris,
        dag_hierarchy: &pool.dag_hierarchy,
        group_residency: &pool.group_residency,
        pool_generation: pool.generation,
        instances,
        instances_generation,
        frame_stamp: match pool.policy {
            crate::streaming::StreamingPolicy::Immediate => 0,
            _ => pool.streamer.frame_stamp,
        },
        frame_counter: pool.streamer.frame_counter as u32,
    }
}

/// The jobs of `stream`, resolved against `pool`.
pub fn moved_jobs<'a>(stream: &'a Stream, pool: gpu::GpuClusterPoolRef<'a>) -> gpu::MovedJobs<'a> {
    gpu::MovedJobs {
        pool,
        flat: gpu::GpuClusterJobsRef {
            jobs: &stream.cluster_jobs,
            total_clusters: stream.total_gpu_clusters,
            total_tris: stream.total_gpu_tris,
        },
        dag: &stream.dag_jobs,
        total_tiles: stream.total_dag_tiles,
        total_groups: stream.total_dag_groups,
    }
}

impl LightingPipeline {
    /// Another renderer of the shared scene may have pooled a mesh since [`Self::prepare`]:
    /// resolve again what points into the pool. Costs a comparison when nothing has moved.
    pub fn follow_moved_geometry(&mut self, gpu: &GpuScene, extracted: &SceneLightingExtractor) {
        let Some(queue) = self.prepared.queue.clone() else {
            return;
        };
        #[cfg(feature = "baked-light")]
        self.baked
            .follow_pool(&mut self.renderer, &queue, &gpu.pool, &extracted.baked);
        #[cfg(not(feature = "baked-light"))]
        let _ = extracted;
        let layout = gpu.pool.slot_layout();
        let moved = std::mem::replace(&mut self.prepared.layout, layout) != layout;
        // Keep the instance buffer pinned by our own `prepare`; do not follow another camera's
        // newly uploaded table into `gpu.instances`.
        let (inst_buf, inst_gen) = match &self.prepared.instances {
            Some((buf, generation, _)) => (buf.clone(), *generation),
            None => (gpu.instances.buffer.clone(), gpu.instances.generation),
        };
        if !moved && self.bound_instances == inst_gen {
            return;
        }
        if self.bound_instances != inst_gen {
            let device = &self.renderer.device;
            self.instances_group = instances_group_for(device, &self.renderer, &inst_buf);
            self.bound_instances = inst_gen;
        }
        #[cfg(feature = "advanced-lighting")]
        self.materials
            .bind_buffers_with(&self.renderer, &inst_buf, &gpu.pool);
        self.color.follow_moved_slots(&queue, &gpu.pool);
        #[cfg(feature = "csm")]
        for stream in (self.static_streams.iter_mut())
            .chain(&mut self.movable_streams)
            .chain(&mut self.combined_streams)
        {
            stream.follow_moved_slots(&queue, &gpu.pool);
        }
        if self.renderer.supports_gpu_cull {
            self.cull_moved_geometry(&queue, gpu, (&inst_buf, inst_gen));
        }
    }

    /// Give the culling slots of the frame the new places of their geometry.
    pub fn cull_moved_geometry(
        &mut self,
        queue: &w::Queue,
        gpu: &GpuScene,
        instances: (&w::Buffer, u64),
    ) {
        let device = &self.renderer.device;
        let culler = &mut self.renderer.culler;
        let pool = cluster_pool_with(gpu, instances);
        let occlusion = self.renderer.occlusion.as_ref();
        let pyramid = occlusion.map(|o| &o.pyramid).filter(|_| self.prepared.hiz);
        let parts = gpu::SlotParts {
            layouts: &culler.layouts,
            stats_buf: &culler.stats_buf,
            fallback_pyramid: &culler.fallback_pyramid,
            pyramid,
        };
        let jobs = moved_jobs(&self.color, pool);
        culler
            .main_clusters
            .prepare_again(device, queue, parts, jobs);
        #[cfg(feature = "csm")]
        {
            let slots = (culler.shadow_static_clusters.iter_mut())
                .chain(&mut culler.shadow_movable_clusters)
                .chain(&mut culler.shadow_combined_clusters);
            let streams = (self.static_streams.iter())
                .chain(&self.movable_streams)
                .chain(&self.combined_streams);
            let parts = gpu::SlotParts {
                pyramid: None,
                ..parts
            };
            for (slot, stream) in slots.zip(streams) {
                slot.prepare_again(device, queue, parts, moved_jobs(stream, pool));
            }
        }
        if culler.whole_insts.active_batches == 0 {
            return;
        }
        self.whole_batches
            .follow_moved_slots(&self.color, &gpu.pool);
        let whole = self
            .color
            .buffer
            .as_ref()
            .map(|rows| gpu::GpuWholeStreamRef {
                batches: &self.whole_batches.batches,
                solid_batches: self.whole_batches.solid,
                rows,
                rows_generation: self.color.buffer_generation,
                total_instances: self.whole_batches.instances,
            });
        let cam = self.renderer.frame_cam;
        culler.prepare_whole_instances(device, queue, pool, whole, cam, pyramid);
    }
}

impl material_runs::WholeBatches {
    /// Point the batches at where `pool` holds their meshes now. One whose mesh is gone stays
    /// and draws nothing.
    pub fn follow_moved_slots(&mut self, color: &Stream, pool: &GeometryPool) {
        for batch in &mut self.batches {
            let [first_index, index_count, base_vertex, row] = &mut batch.draw_base;
            let draw = color.draws.partition_point(|d| d.instances.end <= *row);
            let slot = color.draws.get(draw).and_then(|d| pool.slot(d.key));
            (*first_index, *index_count, *base_vertex) = slot.map_or((0, 0, 0), |slot| {
                (slot.first_index, slot.index_count, slot.base_vertex)
            });
        }
    }
}
