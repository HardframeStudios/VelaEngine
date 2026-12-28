//! Stage 3 & Stage 4 [`GeometryPool`] extensions: DAG hierarchy upload (`GpuDagTile` +
//! `GpuDagGroup`), 32-bit `group_residency` buffer, hole-reusing group sub-allocation,
//! overflow virtual slabs, and per-frame budgeted streaming tick.

use crate::{
    dag::{ClusterDag, INVALID_GROUP},
    geometry::Geometry,
    gpu::{BufferTooLarge, GeometryPool, GpuClusterMeta, RangeFreeList, Slot, w},
    streaming::{
        CachedCut, PageRequest, ResidentGroupAlloc, StreamedAsset, StreamingPolicy, StreamingStats,
        VirtualSlab, VirtualStreamer, evict_dag_group, group_light_starts, upload_dag_group,
    },
};
use std::sync::Arc;
use vela_shader::Retired;

/// Size in `vec4u` units of one `GpuDagTile` in `dag_hierarchy` (`4 x vec4u = 64 B`).
pub const GPU_DAG_TILE_VEC4S: u32 = 4;
/// Size in `vec4u` units of one `GpuDagGroup` in `dag_hierarchy` (`2 x vec4u = 32 B`).
pub const GPU_DAG_GROUP_VEC4S: u32 = 2;

/// Shared grow-and-copy allocator for linear storage slabs with a free list.
pub struct SlabGrowth<'a> {
    pub label: &'static str,
    pub stride: u64,
    pub max_elems: u64,
    pub free: &'a mut crate::gpu::RangeFreeList,
    pub buffer: &'a mut w::Buffer,
    pub len: &'a mut u64,
    pub capacity: &'a mut u64,
    pub generation: &'a mut u64,
    pub retired: &'a Retired,
}

impl SlabGrowth<'_> {
    /// The most elements one binding can hold, or an error if `need` is more.
    pub fn limit_for(&self, device: &w::Device, need: u64) -> Result<u64, BufferTooLarge> {
        let limit = (GeometryPool::storage_limit(device) / self.stride).min(self.max_elems);
        if need > limit {
            return Err(BufferTooLarge {
                required: need * self.stride,
                limit: limit * self.stride,
            });
        }
        Ok(limit)
    }

    /// Refuse `count` elements that would not fit even if they filled every hole.
    pub fn check(&self, device: &w::Device, count: u64) -> Result<(), BufferTooLarge> {
        let holes: u64 = self.free.ranges.iter().map(|&[_, len]| len).sum();
        self.limit_for(device, *self.len - holes + count)?;
        Ok(())
    }

    pub fn alloc(
        self,
        device: &w::Device,
        queue: &w::Queue,
        count: u64,
    ) -> Result<u64, BufferTooLarge> {
        if let Some(off) = self.free.alloc(count) {
            return Ok(off);
        }
        let need = *self.len + count;
        let limit = self.limit_for(device, need)?;
        if need > *self.capacity {
            let cap = need.checked_next_power_of_two().unwrap_or(limit).min(limit);
            let old = std::mem::replace(
                self.buffer,
                GeometryPool::make_buffer(
                    device,
                    self.label,
                    cap * self.stride,
                    w::BufferUsages::STORAGE
                        | w::BufferUsages::COPY_SRC
                        | w::BufferUsages::COPY_DST,
                ),
            );
            if *self.len > 0 {
                let mut enc = device.create_command_encoder(&Default::default());
                enc.copy_buffer_to_buffer(&old, 0, self.buffer, 0, *self.len * self.stride);
                queue.submit([enc.finish()]);
            }
            self.retired.retire(&old);
            *self.capacity = cap;
            *self.generation += 1;
        }
        let off = *self.len;
        *self.len += count;
        Ok(off)
    }
}

impl GeometryPool {
    /// How [`Self::clusters`] is allocated.
    pub fn cluster_slab(&mut self) -> SlabGrowth<'_> {
        SlabGrowth {
            label: "vela clusters",
            stride: size_of::<GpuClusterMeta>() as u64,
            max_elems: Self::MAX_CLUSTERS,
            free: &mut self.free_clusters,
            buffer: &mut self.clusters,
            len: &mut self.cluster_len,
            capacity: &mut self.cluster_capacity,
            generation: &mut self.generation,
            retired: &self.retired,
        }
    }

    /// How the `u32` words of [`Self::cluster_verts`] are allocated.
    pub fn cluster_vert_slab(&mut self) -> SlabGrowth<'_> {
        SlabGrowth {
            label: "vela cluster verts",
            stride: 4,
            max_elems: Self::MAX_CLUSTER_VERT_WORDS,
            free: &mut self.free_cluster_verts,
            buffer: &mut self.cluster_verts,
            len: &mut self.cluster_vert_len,
            capacity: &mut self.cluster_vert_capacity,
            generation: &mut self.generation,
            retired: &self.retired,
        }
    }

    /// How the `u32` words of [`Self::cluster_tris`] are allocated.
    pub fn cluster_tri_slab(&mut self) -> SlabGrowth<'_> {
        SlabGrowth {
            label: "vela cluster tris",
            stride: 4,
            max_elems: Self::MAX_CLUSTER_TRIS,
            free: &mut self.free_cluster_tris,
            buffer: &mut self.cluster_tris,
            len: &mut self.cluster_tri_len,
            capacity: &mut self.cluster_tri_capacity,
            generation: &mut self.generation,
            retired: &self.retired,
        }
    }

    /// Allocate `count` elements in `clusters` (reusing `free_clusters` holes first).
    pub fn alloc_cluster_range(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        count: u64,
    ) -> Result<u64, BufferTooLarge> {
        self.cluster_slab().alloc(device, queue, count)
    }

    /// Allocate `count` `u32` words in `cluster_verts` (reusing `free_cluster_verts` holes first).
    pub fn alloc_cluster_vert_range(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        count: u64,
    ) -> Result<u64, BufferTooLarge> {
        self.cluster_vert_slab().alloc(device, queue, count)
    }

    /// Allocate `count` `u32` words in `cluster_tris` (reusing `free_cluster_tris` holes first).
    pub fn alloc_cluster_tri_range(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        count: u64,
    ) -> Result<u64, BufferTooLarge> {
        self.cluster_tri_slab().alloc(device, queue, count)
    }

    /// Allocate `[clusters, vertex words, triangles]`, all of them or none.
    pub fn alloc_payload(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        [clusters, verts, tris]: [u64; 3],
    ) -> Result<[u64; 3], BufferTooLarge> {
        let c = self.alloc_cluster_range(device, queue, clusters)?;
        let v = self
            .alloc_cluster_vert_range(device, queue, verts)
            .inspect_err(|_| self.free_payload([c, 0, 0], [clusters, 0, 0]))?;
        let t = self
            .alloc_cluster_tri_range(device, queue, tris)
            .inspect_err(|_| self.free_payload([c, v, 0], [clusters, verts, 0]))?;
        Ok([c, v, t])
    }

    /// Give back what [`Self::alloc_payload`] took.
    pub fn free_payload(&mut self, offsets: [u64; 3], lens: [u64; 3]) {
        self.free_clusters.free(offsets[0], lens[0]);
        self.free_clusters.trim_tail(&mut self.cluster_len);
        self.free_cluster_verts.free(offsets[1], lens[1]);
        self.free_cluster_verts
            .trim_tail(&mut self.cluster_vert_len);
        self.free_cluster_tris.free(offsets[2], lens[2]);
        self.free_cluster_tris.trim_tail(&mut self.cluster_tri_len);
    }

    /// `[clusters, vertex words, triangles]` of the groups that a DAG starts with.
    pub fn initial_payload(&self, dag: &ClusterDag) -> [u64; 3] {
        let count = self.policy.initial_group_count(dag);
        dag.groups.iter().take(count).fold([0; 3], |[c, v, t], g| {
            [
                c + u64::from(g.cluster_count),
                v + u64::from(self.streamer.light.vertex_words(g)),
                t + u64::from(g.tri_count),
            ]
        })
    }

    /// Give back the hierarchy and the residency words of a DAG.
    pub fn free_dag_metadata(&mut self, offsets: [u64; 2], lens: [u64; 2]) {
        self.free_dag_vec4s.free(offsets[0], lens[0]);
        self.free_dag_vec4s.trim_tail(&mut self.dag_vec4_len);
        self.free_residency.free(offsets[1], lens[1]);
        self.free_residency.trim_tail(&mut self.residency_len);
    }

    /// Allocate `vec4_count` `vec4u` slots in `dag_hierarchy` (reusing holes).
    pub fn alloc_dag_vec4s(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        vec4_count: u64,
    ) -> Result<u64, BufferTooLarge> {
        SlabGrowth {
            label: "vela dag hierarchy",
            stride: 16,
            max_elems: u64::MAX,
            free: &mut self.free_dag_vec4s,
            buffer: &mut self.dag_hierarchy,
            len: &mut self.dag_vec4_len,
            capacity: &mut self.dag_vec4_capacity,
            generation: &mut self.generation,
            retired: &self.retired,
        }
        .alloc(device, queue, vec4_count)
    }
    /// Allocate parallel residency and transient feedback planes in one binding.
    pub fn alloc_residency(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        count: u64,
    ) -> Result<u64, BufferTooLarge> {
        if let Some(off) = self.free_residency.alloc(count) {
            return Ok(off);
        }
        let need = self.residency_len + count;
        if need > self.residency_capacity {
            let limit = Self::storage_limit(device) / 8;
            if need > limit {
                return Err(BufferTooLarge {
                    required: need * 8,
                    limit: limit * 8,
                });
            }
            let cap = need.checked_next_power_of_two().unwrap_or(limit).min(limit);
            let old = std::mem::replace(
                &mut self.group_residency,
                Self::make_buffer(
                    device,
                    "vela group residency",
                    cap * 8,
                    w::BufferUsages::STORAGE
                        | w::BufferUsages::COPY_SRC
                        | w::BufferUsages::COPY_DST,
                ),
            );
            if self.residency_len > 0 {
                let mut enc = device.create_command_encoder(&Default::default());
                enc.copy_buffer_to_buffer(
                    &old,
                    0,
                    &self.group_residency,
                    0,
                    self.residency_len * 4,
                );
                enc.copy_buffer_to_buffer(
                    &old,
                    self.residency_capacity * 4,
                    &self.group_residency,
                    cap * 4,
                    self.residency_len * 4,
                );
                queue.submit([enc.finish()]);
            }
            self.retired.retire(&old);
            self.residency_capacity = cap;
            self.generation += 1;
        }
        let off = self.residency_len;
        self.residency_len += count;
        Ok(off)
    }

    /// Lazily provision an overflow [`VirtualSlab`] when resident data approaches `max_slab_bytes`.
    pub fn ensure_overflow_slab(&mut self, device: &w::Device) {
        let cap = self.max_slab_bytes.min(Self::storage_limit(device));
        self.streamer
            .overflow_slabs
            .push(VirtualSlab::new(device, cap));
    }

    /// Non-evictable DAG storage: hierarchy and two u32 words per group
    /// (residency and feedback). Streamed cluster payloads are tracked separately.
    pub fn dag_metadata_bytes(tiles: u32, groups: u32) -> u64 {
        u64::from(tiles) * u64::from(GPU_DAG_TILE_VEC4S) * 16
            + u64::from(groups) * (u64::from(GPU_DAG_GROUP_VEC4S) * 16 + 8)
    }

    /// Upload a [`ClusterDag`]'s hierarchy (`tiles + groups`), initialize `group_residency`,
    /// and upload either all groups (`StreamingPolicy::Immediate`) or only the pinned
    /// terminal cut (`StreamingPolicy::Budgeted`).
    pub fn upload_dag_for_slot(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        geometry: &Geometry,
        dag: &Arc<ClusterDag>,
        slot: &mut Slot,
    ) -> Result<(), BufferTooLarge> {
        let tile_vec4s = dag.tiles.len() as u64 * u64::from(GPU_DAG_TILE_VEC4S);
        let group_vec4s = dag.groups.len() as u64 * u64::from(GPU_DAG_GROUP_VEC4S);
        let total_vec4s = tile_vec4s + group_vec4s;
        // A caller may try again every frame: do not upload or grow anything in vain.
        let need = self.initial_payload(dag);
        let limits = self.payload_limits(device);
        let mut made_room = 0;
        if matches!(self.policy, StreamingPolicy::Budgeted { .. })
            && !self.payload_fits(limits, need)
        {
            // Without its first cut the mesh stops the whole frame. That outranks any detail.
            made_room = self.make_first_room(queue, limits, need);
        }
        let [clusters, verts, tris] = need;
        self.cluster_slab().check(device, clusters)?;
        self.cluster_vert_slab().check(device, verts)?;
        self.cluster_tri_slab().check(device, tris)?;
        let hier_off = self.alloc_dag_vec4s(device, queue, total_vec4s)?;
        let residency = dag.groups.len() as u64;
        let res_off = self
            .alloc_residency(device, queue, residency)
            .inspect_err(|_| self.free_dag_metadata([hier_off, 0], [total_vec4s, 0]))?;

        let mut packed = Vec::with_capacity(total_vec4s as usize);
        for t in &dag.tiles {
            packed.push([
                t.sphere.center[0].to_bits(),
                t.sphere.center[1].to_bits(),
                t.sphere.center[2].to_bits(),
                t.sphere.radius.to_bits(),
            ]);
            packed.push([
                t.aabb_center[0].to_bits(),
                t.aabb_center[1].to_bits(),
                t.aabb_center[2].to_bits(),
                t.max_group_error.to_bits(),
            ]);
            packed.push([
                t.aabb_half[0].to_bits(),
                t.aabb_half[1].to_bits(),
                t.aabb_half[2].to_bits(),
                0,
            ]);
            packed.push([t.group_start, t.group_count, 0, 0]);
        }
        for (gi, g) in dag.groups.iter().enumerate() {
            let extra = if gi == 0 {
                dag.max_child_error.to_bits()
            } else {
                0
            };
            packed.push([
                g.sphere.center[0].to_bits(),
                g.sphere.center[1].to_bits(),
                g.sphere.center[2].to_bits(),
                g.sphere.radius.to_bits(),
            ]);
            packed.push([
                g.error.to_bits(),
                u32::from(g.cluster_count),
                u32::from(g.lod_level),
                extra,
            ]);
        }
        if !packed.is_empty() {
            queue.write_buffer(
                &self.dag_hierarchy,
                hier_off * 16,
                bytemuck::cast_slice(&packed),
            );
        }

        // Recycled offsets may still contain feedback for a previous owner.
        self.streamer.clean_scratch.clear();
        self.streamer.clean_scratch.resize(dag.groups.len(), 0);
        for base in [0, self.residency_capacity] {
            queue.write_buffer(
                &self.group_residency,
                (base + res_off) * 4,
                bytemuck::cast_slice(&self.streamer.clean_scratch),
            );
        }

        let mut group_allocs = vec![ResidentGroupAlloc::default(); dag.groups.len()];
        let upload_count = self.policy.initial_group_count(dag);
        for gid in 0..upload_count {
            let lit = (geometry.key(), &**dag);
            match upload_dag_group(self, device, queue, lit, res_off as u32, gid) {
                Ok(alloc) => {
                    self.streamer.resident_bytes = self
                        .streamer
                        .resident_bytes
                        .saturating_add(alloc.payload_bytes);
                    group_allocs[gid] = alloc;
                }
                // The holes add up but are too small. Keep nothing.
                Err(error) => {
                    for (gid, alloc) in group_allocs.iter_mut().enumerate().take(gid) {
                        self.streamer.resident_bytes = self
                            .streamer
                            .resident_bytes
                            .saturating_sub(alloc.payload_bytes);
                        evict_dag_group(self, queue, res_off as u32, gid, alloc);
                    }
                    self.free_dag_metadata([hier_off, res_off], [total_vec4s, residency]);
                    return Err(error);
                }
            }
        }
        // Increment parent active_child_refs for eagerly uploaded groups.
        if upload_count > 1 {
            for g in dag.groups.iter().take(upload_count).skip(1) {
                for &p in &g.parents[..g.parent_count as usize] {
                    if p != INVALID_GROUP && (p as usize) < group_allocs.len() {
                        group_allocs[p as usize].active_child_refs =
                            group_allocs[p as usize].active_child_refs.saturating_add(1);
                    }
                }
            }
        }

        slot.dag_tile_offset = hier_off as u32;
        slot.dag_tile_count = dag.tiles.len() as u32;
        slot.dag_group_offset = (hier_off + tile_vec4s) as u32;
        slot.dag_group_count = dag.groups.len() as u32;
        slot.residency_offset = res_off as u32;
        slot.root_cluster_global = group_allocs.first().map_or(0, |a| a.cluster_offset);
        slot.dag_leaf_clusters = dag.leaf_clusters;
        slot.dag_leaf_tris = dag.leaf_triangles;

        // Register in streamer (replacing any stale entry for the same key).
        self.streamer.last_entry = Some(self.streamer.frame_counter);
        self.streamer.light.moves += 1;
        self.streamer.assets.retain(|a| a.key != geometry.key());
        self.streamer.assets.push(StreamedAsset {
            key: geometry.key(),
            owner: Arc::downgrade(&geometry.0),
            dag: Arc::clone(dag),
            residency_offset: res_off as u32,
            group_offset: slot.dag_group_offset,
            groups: group_allocs,
            light_starts: if self.streamer.light.enabled {
                group_light_starts(dag)
            } else {
                Vec::new()
            },
            changed_frame: self.streamer.frame_counter,
            admitted_frame: None,
            changes: Default::default(),
        });
        if self.streamer.resident_bytes > self.max_slab_bytes
            && self.streamer.overflow_slabs.is_empty()
        {
            self.ensure_overflow_slab(device);
        }
        // Camera motion can introduce a new DAG after this frame's tick.
        // Its fallback root outranks every refinement. Only a set of pinned
        // roots larger than the cap can exceed the requested payload budget.
        let stats = self.streamer.latest_stats;
        let mut evicted = stats.evicted_groups_frame + made_room;
        if let StreamingPolicy::Budgeted {
            max_resident_bytes, ..
        } = self.policy
        {
            while max_resident_bytes > 0 && self.streamer.resident_bytes > max_resident_bytes {
                let Some((ai, gid)) = self.find_lru_leaf_victim(
                    self.streamer.assets.len(),
                    0,
                    &[],
                    self.streamer.frame_counter,
                ) else {
                    break;
                };
                self.evict_leaf(queue, ai, gid);
                evicted += 1;
            }
        }
        self.refresh_streaming_stats(
            stats.uploaded_bytes_frame,
            evicted,
            stats.requested_groups_frame,
        );
        Ok(())
    }

    pub fn refresh_streaming_stats(&mut self, uploaded: u64, evicted: u32, requested: u32) {
        let refused = self.streamer.latest_stats.refused_groups_frame;
        let mut res_g = 0u32;
        let mut tot_g = 0u32;
        for a in &self.streamer.assets {
            tot_g += a.groups.len() as u32;
            res_g += a.groups.iter().filter(|g| g.resident).count() as u32;
        }
        self.streamer.latest_stats = StreamingStats {
            resident_groups: res_g,
            total_groups: tot_g,
            resident_bytes: self.streamer.resident_bytes,
            uploaded_bytes_frame: uploaded,
            evicted_groups_frame: evicted,
            requested_groups_frame: requested,
            refused_groups_frame: refused,
            slab_count: 1 + self.streamer.overflow_slabs.len() as u32,
        };
    }

    /// Process completed async GPU residency readback, admit top-down parent-first groups
    /// within `upload_bytes_per_frame`, and evict coldest leaf groups above `max_resident_bytes`.
    pub fn tick_streaming(&mut self, device: &w::Device, queue: &w::Queue) {
        self.tick_streaming_with(device, queue, &[]);
    }

    /// [`Self::tick_streaming`], keeping the pages of `cached` views as if they were asked for.
    pub fn tick_streaming_with(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        cached: &[CachedCut<'_>],
    ) {
        self.streamer.frame_counter = self.streamer.frame_counter.wrapping_add(1);
        self.streamer.frame_stamp = (self.streamer.frame_stamp % 32767) + 1;
        self.streamer.latest_stats.refused_groups_frame = 0;

        let StreamingPolicy::Budgeted {
            upload_bytes_per_frame,
            max_resident_bytes,
        } = self.policy
        else {
            self.refresh_streaming_stats(0, 0, 0);
            return;
        };

        self.streamer.keep_cuts(cached);
        let mut uploaded_bytes = 0u64;
        let mut evicted_count = 0u32;
        let mut requested_count = 0u32;

        if self.streamer.readback.take() == Some(true) {
            let mut reqs = std::mem::take(&mut self.streamer.req_scratch);
            reqs.clear();
            if let Some(staging) = &self.streamer.staging {
                let bytes_len = u64::from(self.streamer.readback_len) * 4;
                if bytes_len != 0
                    && let Ok(view) = staging.get_mapped_range(0..bytes_len)
                {
                    let words: &[u32] = bytemuck::cast_slice(&view);
                    let now_frame = self.streamer.frame_counter;
                    for (ai, asset) in self.streamer.assets.iter_mut().enumerate() {
                        let base = asset.residency_offset as usize;
                        let Some(demand) = words.get(base..base + asset.groups.len()) else {
                            continue;
                        };
                        for (gid, &priority) in demand
                            .iter()
                            .enumerate()
                            .skip(asset.dag.pinned_group_count())
                        {
                            if priority == 0 {
                                continue;
                            }
                            let alloc = &mut asset.groups[gid];
                            if alloc.resident {
                                alloc.last_used_frame = now_frame;
                                alloc.priority = priority as u16;
                            } else {
                                let depth = asset.dag.max_lod - asset.dag.groups[gid].lod_level;
                                reqs.push((depth, u16::MAX - priority as u16, ai, gid));
                            }
                        }
                    }
                }
                staging.unmap();
            }

            requested_count = reqs.len() as u32;
            // Fill each tier across assets before descending. Absolute LOD
            // would load a deep mountain before a two-level nearby mesh.
            reqs.sort_unstable();
            let mut chain = std::mem::take(&mut self.streamer.ancestor_chain);
            let mut stack = std::mem::take(&mut self.streamer.ancestor_stack);

            let strict = self.uses_strict_budget();
            let budget = upload_bytes_per_frame.max(u64::from(!strict));
            let whole = self.streamer.shared_upload_bytes.max(budget);
            self.streamer.deferred_bytes = 0;
            let limits = self.payload_limits(device);
            let mut ranked = false;
            let mut refused_count = 0;
            // The last request that found no room, as (score, need, missing bytes).
            let mut refused: Option<(u64, [u64; 3], u64)> = None;
            for &(_, inverse_priority, ai, req_gid) in &reqs {
                // Without bytes for any page, still find the one to keep some for next time.
                let ask = uploaded_bytes == 0 && self.streamer.deferred_bytes == 0 && whole > 0;
                if uploaded_bytes >= budget && !ask {
                    break;
                }
                // Missing parents may have been culled from the demand pass.
                chain.clear();
                stack.push(req_gid);
                while let Some(cur) = stack.pop() {
                    if self.streamer.assets[ai].groups[cur].resident || chain.contains(&cur) {
                        continue;
                    }
                    chain.push(cur);
                    let g = self.streamer.assets[ai].dag.groups[cur];
                    for &p in &g.parents[..g.parent_count as usize] {
                        if p != INVALID_GROUP
                            && !self.streamer.assets[ai].groups[p as usize].resident
                        {
                            stack.push(p as usize);
                        }
                    }
                }
                // Sort chain coarse-to-fine (lower gid = coarser!).
                chain.sort_unstable();
                let mut no_room = false;

                for &gid in &chain {
                    if self.streamer.assets[ai].groups[gid].resident {
                        continue;
                    }
                    // Confirm all parents are already resident before admitting `gid`.
                    let parents_ready = {
                        let asset = &self.streamer.assets[ai];
                        let g = &asset.dag.groups[gid];
                        g.parents[..g.parent_count as usize]
                            .iter()
                            .all(|&p| p == INVALID_GROUP || asset.groups[p as usize].resident)
                    };
                    if !parents_ready {
                        continue;
                    }
                    let (need_bytes, need) = {
                        let asset = &self.streamer.assets[ai];
                        let light = &self.streamer.light;
                        let g = &asset.dag.groups[gid];
                        (
                            light.page_bytes(asset.key, &asset.dag, gid),
                            [g.cluster_count.into(), light.vertex_words(g), g.tri_count]
                                .map(u64::from),
                        )
                    };
                    // A page cannot be split. One above the whole allowance goes alone, else
                    // neither it nor anything below it would ever come.
                    let alone = uploaded_bytes == 0 && (!strict || budget == whole);
                    let late = uploaded_bytes + need_bytes > budget && !alone;
                    if late && (!ask || uploaded_bytes > 0) {
                        break;
                    }

                    let missing = if max_resident_bytes == 0 {
                        0
                    } else {
                        (self.streamer.resident_bytes + need_bytes)
                            .saturating_sub(max_resident_bytes)
                    };
                    if missing > 0 || !self.payload_fits(limits, need) {
                        let group = self.streamer.assets[ai].dag.groups[gid];
                        let depth = self.streamer.assets[ai].dag.max_lod - group.lod_level;
                        let score = VirtualStreamer::retention_score(
                            depth,
                            u32::from(u16::MAX - inverse_priority),
                        );
                        // Less wanted and no smaller than one refused before.
                        let hopeless = refused.is_some_and(|(s, n, m)| {
                            score <= s && missing >= m && need.iter().zip(n).all(|(a, b)| *a >= b)
                        });
                        if !hopeless && !ranked {
                            self.streamer.rank_leaves_with(cached);
                            ranked = true;
                        }
                        let request = PageRequest {
                            need,
                            missing,
                            asset: ai,
                            parents: &group.parents[..group.parent_count as usize],
                            score,
                        };
                        // Keep drawing the parent if nothing less wanted makes room.
                        if hopeless || !self.find_room(limits, request) {
                            if !hopeless {
                                refused = Some((score, need, missing));
                            }
                            no_room = true;
                            continue;
                        }
                        if !late {
                            evicted_count += self.evict_victims(queue);
                        }
                    }
                    if late {
                        self.streamer.deferred_bytes = need_bytes;
                        break;
                    }
                    let dag = Arc::clone(&self.streamer.assets[ai].dag);
                    let res_off = self.streamer.assets[ai].residency_offset;
                    let key = self.streamer.assets[ai].key;
                    let lit = (key, &*dag);
                    if let Ok(alloc) = upload_dag_group(self, device, queue, lit, res_off, gid) {
                        self.streamer.light.changed(key, gid);
                        self.streamer.resident_bytes = self
                            .streamer
                            .resident_bytes
                            .saturating_add(alloc.payload_bytes);
                        uploaded_bytes = uploaded_bytes.saturating_add(alloc.payload_bytes);
                        // Non-root group word 7 is the admission frame. Eager pages
                        // start at full coverage (0); the root uses it for max error.
                        let base = u64::from(self.streamer.assets[ai].group_offset);
                        let word = base + gid as u64 * u64::from(GPU_DAG_GROUP_VEC4S);
                        queue.write_buffer(
                            &self.dag_hierarchy,
                            word * 16 + 28,
                            bytemuck::bytes_of(&(self.streamer.frame_counter as u32)),
                        );
                        self.streamer.assets[ai].groups[gid] = alloc;
                        self.streamer.last_entry = Some(self.streamer.frame_counter);
                        self.streamer.assets[ai].record_change(
                            self.streamer.frame_counter,
                            gid,
                            true,
                        );
                        let g = &dag.groups[gid];
                        for &p in &g.parents[..g.parent_count as usize] {
                            if p != INVALID_GROUP {
                                let pr = &mut self.streamer.assets[ai].groups[p as usize];
                                pr.active_child_refs = pr.active_child_refs.saturating_add(1);
                            }
                        }
                    }
                }
                refused_count += u32::from(no_room);
            }
            self.streamer.latest_stats.refused_groups_frame = refused_count;
            self.streamer.ancestor_chain = chain;
            self.streamer.ancestor_stack = stack;
            self.streamer.req_scratch = reqs;
        }
        self.refresh_streaming_stats(uploaded_bytes, evicted_count, requested_count);
    }

    /// The most clusters, vertex words and triangles that the device lets the buffers hold.
    pub fn payload_limits(&self, device: &w::Device) -> [u64; 3] {
        let bytes = Self::storage_limit(device);
        [
            (bytes / Self::CLUSTER_BYTES).min(Self::MAX_CLUSTERS),
            (bytes / 4).min(Self::MAX_CLUSTER_VERT_WORDS),
            (bytes / 4).min(Self::MAX_CLUSTER_TRIS),
        ]
    }

    /// Whether [`Self::alloc_payload`] finds room, growing the buffers up to `limits` if needed.
    pub fn payload_fits(&self, limits: [u64; 3], need: [u64; 3]) -> bool {
        self.payload_slabs()
            .into_iter()
            .zip(limits.into_iter().zip(need))
            .all(|((free, len), (limit, n))| {
                len + n <= limit || n == 0 || free.ranges.iter().any(|r| r[1] >= n)
            })
    }

    /// Holes and cursors of clusters, vertex words and triangles.
    pub fn payload_slabs(&self) -> [(&RangeFreeList, u64); 3] {
        [
            (&self.free_clusters, self.cluster_len),
            (&self.free_cluster_verts, self.cluster_vert_len),
            (&self.free_cluster_tris, self.cluster_tri_len),
        ]
    }

    /// Evict the leaves of the last ranking that a request may displace, if that is enough for it.
    /// Returns how many left, or `None` and leaves all of them alone.
    pub fn make_room(
        &mut self,
        queue: &w::Queue,
        limits: [u64; 3],
        request: PageRequest<'_>,
    ) -> Option<u32> {
        self.find_room(limits, request)
            .then(|| self.evict_victims(queue))
    }

    /// Whether the leaves of the last ranking that a request may displace are enough for it.
    /// They are then in [`VirtualStreamer::victims`], for [`Self::evict_victims`].
    ///
    /// [`VirtualStreamer::victims`]: crate::streaming::VirtualStreamer::victims
    pub fn find_room(&mut self, limits: [u64; 3], mut request: PageRequest<'_>) -> bool {
        let mut room = std::mem::take(&mut self.streamer.room_scratch);
        if self.payload_fits(limits, request.need) {
            // Only the budget is in the way: any leaves will do.
            request.need = [0; 3];
        } else {
            for ((room, (free, len)), limit) in
                room.iter_mut().zip(self.payload_slabs()).zip(limits)
            {
                room.copy_from(free, len, limit);
            }
        }
        let found = self.streamer.plan_room(request, &mut room);
        self.streamer.room_scratch = room;
        found
    }

    /// Evict what [`Self::find_room`] chose. Returns how many leaves left.
    pub fn evict_victims(&mut self, queue: &w::Queue) -> u32 {
        let count = self.streamer.victims.len() as u32;
        while let Some((ai, gid)) = self.streamer.victims.pop() {
            self.evict_leaf(queue, ai, gid);
        }
        count
    }

    /// Release a resident non-root leaf, updating its parents and shadow dependencies.
    pub fn evict_leaf(&mut self, queue: &w::Queue, v_ai: usize, v_gid: usize) {
        let alloc = &self.streamer.assets[v_ai].groups[v_gid];
        if !alloc.resident
            || alloc.active_child_refs != 0
            || v_gid < self.streamer.assets[v_ai].dag.pinned_group_count()
        {
            return;
        }
        let (res_off, freed_bytes, parents, pcnt) = {
            let asset = &self.streamer.assets[v_ai];
            let g = &asset.dag.groups[v_gid];
            (
                asset.residency_offset,
                asset.groups[v_gid].payload_bytes,
                g.parents,
                g.parent_count as usize,
            )
        };
        let mut alloc = self.streamer.assets[v_ai].groups[v_gid];
        evict_dag_group(self, queue, res_off, v_gid, &mut alloc);
        self.streamer.assets[v_ai].groups[v_gid] = alloc;
        self.streamer.assets[v_ai].record_change(self.streamer.frame_counter, v_gid, false);
        self.streamer.exits += 1;
        self.streamer
            .light
            .changed(self.streamer.assets[v_ai].key, v_gid);
        for &p in &parents[..pcnt] {
            if p != INVALID_GROUP {
                let pr = &mut self.streamer.assets[v_ai].groups[p as usize];
                pr.active_child_refs = pr.active_child_refs.saturating_sub(1);
            }
        }
        self.streamer.resident_bytes = self.streamer.resident_bytes.saturating_sub(freed_bytes);
    }

    /// Resident payload that [`Self::trim_resident_bytes`] never evicts: the initial cuts.
    pub fn pinned_bytes(&self) -> u64 {
        self.streamer
            .assets
            .iter()
            .flat_map(|a| a.groups.iter().take(a.dag.pinned_group_count()))
            .filter(|g| g.resident)
            .map(|g| g.payload_bytes)
            .sum()
    }

    /// Trim all assets in one LRU pass. A parent enters the heap only when
    /// its final resident child leaves, preserving DAG dependencies and the
    /// same (oldest, finest, asset, group) order as single-page eviction.
    pub fn trim_resident_bytes(&mut self, queue: &w::Queue, limit: u64) {
        use std::{cmp::Reverse, collections::BinaryHeap};
        if self.streamer.resident_bytes <= limit {
            return;
        }
        let count = self.streamer.assets.iter().map(|a| a.groups.len()).sum();
        let mut leaves = BinaryHeap::with_capacity(count);
        let key = |asset: &StreamedAsset, ai: usize, gid: usize| {
            let g = &asset.groups[gid];
            (g.resident && g.active_child_refs == 0 && gid >= asset.dag.pinned_group_count())
                .then(|| Reverse((g.last_used_frame, asset.dag.groups[gid].lod_level, ai, gid)))
        };
        for (ai, asset) in self.streamer.assets.iter().enumerate() {
            leaves.extend(
                (asset.dag.pinned_group_count()..asset.groups.len())
                    .filter_map(|gid| key(asset, ai, gid)),
            );
        }
        while self.streamer.resident_bytes > limit {
            let Some(Reverse((_, _, ai, gid))) = leaves.pop() else {
                break;
            };
            self.evict_leaf(queue, ai, gid);
            let asset = &self.streamer.assets[ai];
            let g = &asset.dag.groups[gid];
            for &parent in &g.parents[..g.parent_count as usize] {
                if parent != INVALID_GROUP
                    && let Some(rank) = key(asset, ai, parent as usize)
                {
                    leaves.push(rank);
                }
            }
        }
    }

    pub fn find_lru_leaf_victim(
        &self,
        protect_ai: usize,
        protect_gid: usize,
        protect_parents: &[u32],
        now_frame: u64,
    ) -> Option<(usize, usize)> {
        let mut best: Option<(u8, u64, u16, usize, usize)> = None;
        for (ai, asset) in self.streamer.assets.iter().enumerate() {
            for (gid, alloc) in asset
                .groups
                .iter()
                .enumerate()
                .skip(asset.dag.pinned_group_count())
            {
                if !alloc.resident || alloc.active_child_refs > 0 {
                    continue;
                }
                if ai == protect_ai
                    && (gid == protect_gid || protect_parents.contains(&(gid as u32)))
                {
                    continue;
                }
                let lod = asset.dag.groups[gid].lod_level;
                // Prefer cold leaves (>= 2 frames unused) before recently touched leaves, then oldest frame, then finest LOD.
                let hot = u8::from(alloc.last_used_frame.saturating_add(1) >= now_frame);
                let cand = (hot, alloc.last_used_frame, lod, ai, gid);
                if best.is_none_or(|b| (cand.0, cand.1, cand.2) < (b.0, b.1, b.2)) {
                    best = Some(cand);
                }
            }
        }
        best.map(|(_, _, _, ai, gid)| (ai, gid))
    }
}
