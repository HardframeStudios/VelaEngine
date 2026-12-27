//! How the buffers of a [`GeometryPool`] grow: in place with a copy, or with everything that
//! lives in them packed anew.
use super::{BufferTooLarge, GeometryPool, PoolReserve, Slot, w};
use crate::geometry::Geometry;

impl GeometryPool {
    /// Growing for a newly visible mesh LOD must not reset unrelated streamed
    /// cuts to their roots. Keep offsets (including flat cluster references)
    /// intact. Fall back to compaction if only packing can fit the new data.
    pub fn grow_base_buffers(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        extra_vertices: u64,
        extra_indices: u64,
    ) -> bool {
        let vertices = self.vertex_len + extra_vertices;
        let indices = self.index_len + extra_indices;
        let limit = Self::storage_limit(device);
        let max_vertices = limit / Self::VERTEX_BYTES;
        let max_indices = limit / 4;
        if vertices > max_vertices || indices > max_indices {
            return false;
        }
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut replaced = Vec::with_capacity(3);
        if vertices > self.vertex_capacity {
            self.vertex_capacity = vertices.next_power_of_two().min(max_vertices);
            let next = Self::vertex_buffer(device, self.vertex_capacity);
            if self.vertex_len > 0 {
                encoder.copy_buffer_to_buffer(
                    &self.vertices,
                    0,
                    &next,
                    0,
                    self.vertex_len * Self::VERTEX_BYTES,
                );
            }
            replaced.push(std::mem::replace(&mut self.vertices, next));
            #[cfg(feature = "textures")]
            if let Some(uvs) = &mut self.uvs {
                let next = Self::uv_buffer(device, self.vertex_capacity);
                if self.vertex_len > 0 {
                    encoder.copy_buffer_to_buffer(uvs, 0, &next, 0, self.vertex_len * 8);
                }
                replaced.push(std::mem::replace(uvs, next));
            }
        }
        if indices > self.index_capacity {
            self.index_capacity = indices.next_power_of_two().min(max_indices);
            let next = Self::index_buffer(device, self.index_capacity);
            if self.index_len > 0 {
                encoder.copy_buffer_to_buffer(&self.indices, 0, &next, 0, self.index_len * 4);
            }
            replaced.push(std::mem::replace(&mut self.indices, next));
        }
        queue.submit([encoder.finish()]);
        replaced.iter().for_each(|old| self.retired.retire(old));
        self.generation += 1;
        true
    }

    /// Preallocate pool capacities so subsequent uploads avoid incremental repacks.
    pub fn reserve(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        hint: PoolReserve,
    ) -> Result<(), BufferTooLarge> {
        let need_v = hint.vertices.saturating_sub(self.vertex_len);
        let need_i = hint.indices.saturating_sub(self.index_len);
        #[cfg(feature = "virtual-geometry")]
        let (need_c, need_cv, need_ct, cluster_ok) = (
            hint.clusters.saturating_sub(self.cluster_len),
            hint.cluster_verts.saturating_sub(self.cluster_vert_len),
            hint.cluster_tris.saturating_sub(self.cluster_tri_len),
            self.cluster_capacity >= hint.clusters
                && self.cluster_vert_capacity >= hint.cluster_verts
                && self.cluster_tri_capacity >= hint.cluster_tris,
        );
        #[cfg(not(feature = "virtual-geometry"))]
        let (need_c, need_cv, need_ct, cluster_ok) = (0, 0, 0, true);
        if self.vertex_capacity >= hint.vertices
            && self.index_capacity >= hint.indices
            && cluster_ok
        {
            return Ok(());
        }
        self.repack(device, queue, [need_v, need_i, need_c, need_cv, need_ct])
    }

    /// [`Self::reserve`] without rounding up to a power of two: for a scene whose size is
    /// known and that does not grow. The first mesh over it makes the buffer of that kind
    /// grow as usual. Buffers that are large enough stay as they are.
    pub fn reserve_exact(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        hint: PoolReserve,
    ) -> Result<(), BufferTooLarge> {
        #[cfg(feature = "virtual-geometry")]
        let clusters_fit = self.cluster_capacity >= hint.clusters
            && self.cluster_vert_capacity >= hint.cluster_verts
            && self.cluster_tri_capacity >= hint.cluster_tris;
        #[cfg(not(feature = "virtual-geometry"))]
        let clusters_fit = true;
        if self.vertex_capacity >= hint.vertices
            && self.index_capacity >= hint.indices
            && clusters_fit
        {
            return Ok(());
        }
        let least = [
            hint.vertices,
            hint.indices,
            hint.clusters,
            hint.cluster_verts,
            hint.cluster_tris,
        ];
        self.repack_into(device, queue, [0; 5], Some(least))
    }

    /// Compact all live geometries from offset 0, growing any buffer whose capacity is exceeded.
    pub fn repack(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        extra: [u64; 5],
    ) -> Result<(), BufferTooLarge> {
        self.repack_into(device, queue, extra, None)
    }

    /// [`Self::repack`]. With `least`, a buffer that is too small gets that size, or that of
    /// what lives in it, and no more.
    pub fn repack_into(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        extra: [u64; 5],
        least: Option<[u64; 5]>,
    ) -> Result<(), BufferTooLarge> {
        let mut live = Vec::with_capacity(self.slots.len());
        let mut need = extra;
        for slot in self.slots.values() {
            let Some(owner) = slot.owner.upgrade() else {
                continue;
            };
            let g = Geometry(owner);
            // Count only resident representations. In particular a CPU-only DAG
            // has base ranges but no pages, and a GPU-only DAG has the reverse.
            need[0] += u64::from(slot.vertex_count);
            need[1] += u64::from(slot.index_count);
            need[2] += u64::from(slot.cluster_count);
            need[3] += u64::from(slot.cluster_vert_count);
            need[4] += u64::from(slot.cluster_tri_count);
            #[cfg(feature = "virtual-geometry")]
            if slot.dag_group_count > 0
                && let Some(dag) = g.dag()
            {
                for (need, len) in need[2..].iter_mut().zip(self.initial_payload(dag)) {
                    *need += len;
                }
            }
            live.push((g, slot.clone()));
        }
        if let Some(least) = least {
            for (need, least) in need.iter_mut().zip(least) {
                *need = least.max(*need);
            }
        }
        let limit = Self::storage_limit(device);
        let bytes = [
            need[0] * Self::VERTEX_BYTES,
            need[1] * 4,
            need[2] * Self::CLUSTER_BYTES,
            need[3] * 4,
            need[4] * 4,
        ];
        for required in bytes {
            if required > limit || need[0] > u64::from(u32::MAX) {
                return Err(BufferTooLarge { required, limit });
            }
        }
        let grow = |need_el: u64, elem_bytes: u64| {
            if least.is_some() {
                return need_el.max(1);
            }
            need_el
                .max(1)
                .checked_next_power_of_two()
                .unwrap_or(limit / elem_bytes)
                .min(limit / elem_bytes)
        };
        #[cfg(feature = "virtual-geometry")]
        for (need, max, stride) in [
            (need[2], Self::MAX_CLUSTERS, Self::CLUSTER_BYTES),
            (need[3], Self::MAX_CLUSTER_VERT_WORDS, 4),
            (need[4], Self::MAX_CLUSTER_TRIS, 4),
        ] {
            if need > max {
                return Err(BufferTooLarge {
                    required: need * stride,
                    limit: max * stride,
                });
            }
        }
        let mut poses = live
            .iter()
            .any(|(g, slot)| g.deformable() && slot.vertex_count != 0)
            .then(|| {
                (
                    device.create_command_encoder(&Default::default()),
                    self.vertices.clone(),
                )
            });
        // All of it is written again from the CPU, except for poses. What was there can go
        // before its successor takes memory.
        if poses.is_some() || need[0] > self.vertex_capacity {
            if poses.is_none() {
                self.retired.retire(&self.vertices);
            }
            if need[0] > self.vertex_capacity {
                self.vertex_capacity = grow(need[0], Self::VERTEX_BYTES);
            }
            self.vertices = Self::vertex_buffer(device, self.vertex_capacity);
            #[cfg(feature = "textures")]
            if let Some(uvs) = &mut self.uvs {
                self.retired.retire(&*uvs);
                *uvs = Self::uv_buffer(device, self.vertex_capacity);
            }
        }
        if need[1] > self.index_capacity {
            self.retired.retire(&self.indices);
            self.index_capacity = grow(need[1], 4);
            self.indices = Self::index_buffer(device, self.index_capacity);
        }
        #[cfg(feature = "virtual-geometry")]
        {
            if need[2] > self.cluster_capacity {
                self.retired.retire(&self.clusters);
                self.cluster_capacity = grow(need[2], Self::CLUSTER_BYTES);
                self.clusters = Self::storage_buffer(
                    device,
                    "vela cluster meta pool",
                    self.cluster_capacity * Self::CLUSTER_BYTES,
                );
            }
            if need[3] > self.cluster_vert_capacity {
                self.retired.retire(&self.cluster_verts);
                self.cluster_vert_capacity = grow(need[3], 4);
                self.cluster_verts = Self::storage_buffer(
                    device,
                    "vela cluster vert pool",
                    self.cluster_vert_capacity * 4,
                );
            }
            if need[4] > self.cluster_tri_capacity {
                self.retired.retire(&self.cluster_tris);
                self.cluster_tri_capacity = grow(need[4], 4);
                self.cluster_tris = Self::storage_buffer(
                    device,
                    "vela cluster tri pool",
                    self.cluster_tri_capacity * 4,
                );
            }
        }
        self.slots.clear();
        self.free_vertices.clear();
        self.free_indices.clear();
        self.vertex_len = 0;
        self.index_len = 0;
        #[cfg(feature = "virtual-geometry")]
        {
            self.free_clusters.clear();
            self.free_cluster_verts.clear();
            self.free_cluster_tris.clear();
            self.free_dag_vec4s.clear();
            self.free_residency.clear();
            self.streamer.clear();
            self.cluster_len = 0;
            self.cluster_vert_len = 0;
            self.cluster_tri_len = 0;
            self.dag_vec4_len = 0;
            self.residency_len = 0;
        }
        self.generation += 1;
        let written = live
            .into_iter()
            .try_for_each(|(g, slot)| self.rewrite(device, queue, &g, slot, &mut poses));
        if let Some((encoder, old)) = poses {
            queue.submit([encoder.finish()]);
            self.retired.retire(&old);
        }
        written
    }

    /// Bring one geometry back into the empty buffers of [`Self::repack_into`]. `poses` holds
    /// the vertices from before, which alone know the pose of a skinned mesh.
    pub fn rewrite(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        g: &Geometry,
        slot: Slot,
        poses: &mut Option<(w::CommandEncoder, w::Buffer)>,
    ) -> Result<(), BufferTooLarge> {
        if slot.index_count > 0 {
            let pose = poses
                .as_mut()
                .filter(|_| g.deformable())
                .map(|(encoder, buffer)| (encoder, &*buffer, slot.base_vertex));
            self.write_base_from(device, queue, g, pose)?;
            #[cfg(feature = "gpu-skinning")]
            if let Some(next) = self.slots.get_mut(&g.key()) {
                next.pose = slot.pose;
                #[cfg(feature = "post")]
                {
                    next.deformation = slot.deformation;
                }
            }
        }
        if slot.dag_group_count > 0 {
            self.write(device, queue, g)?;
        }
        Ok(())
    }
}
