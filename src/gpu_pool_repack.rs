//! Capacity planning and compaction of live geometry buffers.
use super::{BufferTooLarge, Geometry, GeometryPool, PoolReserve, w};

impl GeometryPool {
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

    /// What the live slots and `extra` take in the order of [`Self::base_need`] with their first
    /// pages alone. An error if the device cannot hold that, whatever is evicted or packed.
    pub fn packed_need(
        &self,
        device: &w::Device,
        extra: [u64; 5],
    ) -> Result<[u64; 5], BufferTooLarge> {
        let mut need = extra;
        for slot in self.slots.values() {
            if slot.owner.strong_count() == 0 {
                continue;
            }
            // Count only resident representations. In particular a CPU-only DAG
            // has base ranges but no pages, and a GPU-only DAG has the reverse.
            need[0] += u64::from(slot.vertex_count);
            need[1] += u64::from(slot.index_count);
            need[2] += u64::from(slot.cluster_count);
            need[3] += u64::from(slot.cluster_vert_count);
            need[4] += u64::from(slot.cluster_tri_count);
            #[cfg(feature = "virtual-geometry")]
            if slot.dag_group_count > 0
                && let Some(g) = slot.owner.upgrade().map(Geometry)
                && let Some(dag) = g.dag()
            {
                let first = self.first_pages_need(dag);
                need.iter_mut().zip(first).for_each(|(n, f)| *n += f);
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
        Ok(need)
    }

    /// Compact all live geometries from offset 0, growing any buffer whose capacity is exceeded.
    pub fn repack(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        extra: [u64; 5],
    ) -> Result<(), BufferTooLarge> {
        let need = self.packed_need(device, extra)?;
        let limit = Self::storage_limit(device);
        let mut live = Vec::with_capacity(self.slots.len());
        live.extend(
            self.slots
                .values()
                .filter_map(|slot| Some((Geometry(slot.owner.upgrade()?), slot.clone()))),
        );
        let grow = |need_el: u64, elem_bytes: u64| {
            need_el
                .max(1)
                .checked_next_power_of_two()
                .unwrap_or(limit / elem_bytes)
                .min(limit / elem_bytes)
        };
        let mut poses = live
            .iter()
            .any(|(g, slot)| g.deformable() && slot.vertex_count != 0)
            .then(|| {
                (
                    device.create_command_encoder(&Default::default()),
                    self.vertices.clone(),
                )
            });
        if poses.is_some() && need[0] <= self.vertex_capacity {
            self.vertices = Self::vertex_buffer(device, self.vertex_capacity);
            #[cfg(feature = "textures")]
            if self.uvs.is_some() {
                self.uvs = Some(Self::uv_buffer(device, self.vertex_capacity));
            }
        }
        if need[0] > self.vertex_capacity {
            self.vertex_capacity = grow(need[0], Self::VERTEX_BYTES);
            self.vertices = Self::vertex_buffer(device, self.vertex_capacity);
            #[cfg(feature = "textures")]
            if self.uvs.is_some() {
                self.uvs = Some(Self::uv_buffer(device, self.vertex_capacity));
            }
        }
        if need[1] > self.index_capacity {
            self.index_capacity = grow(need[1], 4);
            self.indices = Self::index_buffer(device, self.index_capacity);
        }
        #[cfg(feature = "virtual-geometry")]
        {
            if need[2] > self.cluster_capacity {
                self.cluster_capacity = grow(need[2], Self::CLUSTER_BYTES);
                self.clusters = Self::storage_buffer(
                    device,
                    "vela cluster meta pool",
                    self.cluster_capacity * Self::CLUSTER_BYTES,
                );
            }
            if need[3] > self.cluster_vert_capacity {
                self.cluster_vert_capacity = grow(need[3], 4);
                self.cluster_verts = Self::storage_buffer(
                    device,
                    "vela cluster vert pool",
                    self.cluster_vert_capacity * 4,
                );
            }
            if need[4] > self.cluster_tri_capacity {
                self.cluster_tri_capacity = grow(need[4], 4);
                self.cluster_tris = Self::storage_buffer(
                    device,
                    "vela cluster tri pool",
                    self.cluster_tri_capacity * 4,
                );
            }
        }
        self.slots.clear();
        self.live = crate::gpu::PoolLive::default();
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
        for (g, slot) in live {
            if slot.index_count > 0 {
                let pose = poses
                    .as_mut()
                    .filter(|_| g.deformable())
                    .map(|(encoder, buffer)| (encoder, &*buffer, slot.base_vertex));
                self.write_base_from(device, queue, &g, pose)?;
                #[cfg(all(feature = "gpu-skinning", feature = "post"))]
                if let Some(next) = self.slots.get_mut(&g.key()) {
                    next.deformation = slot.deformation;
                }
            }
            if slot.dag_group_count > 0 {
                self.write(device, queue, &g)?;
            }
        }
        if let Some((encoder, _)) = poses {
            queue.submit([encoder.finish()]);
        }
        self.repacks = self.repacks.wrapping_add(1);
        Ok(())
    }
}
