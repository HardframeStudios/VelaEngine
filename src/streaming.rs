//! Stage 4 LOD-driven cluster-group streaming manager, 32-bit `atomicMax` residency
//! state tracking, top-down parent-first admission, leaf-first hole-reuse eviction,
//! and multi-chunk virtual buffer slabs.

use crate::{
    dag::{ClusterDag, FULL_VERT_FLAG, INVALID_GROUP, QUANTIZED_VERT_FLAG, RESIDENT_GROUP_FLAG},
    geometry::Data,
    gpu::{BufferTooLarge, GeometryPool, GpuClusterMeta, RangeFreeList, wgpu as w},
};
use std::sync::{Arc, Weak};
use vela_shader::Readback;

#[path = "streaming_light.rs"]
pub mod light;
pub use light::{PAGE_LIGHT_WORDS, PageLight, group_light_starts, light_page};
#[path = "streaming_room.rs"]
pub mod room;
pub use room::{PageRequest, SlabRoom};

/// Controls how [`crate::dag::ClusterDag`] groups are uploaded and evicted in [`GeometryPool`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StreamingPolicy {
    /// Upload all DAG groups eagerly on `GeometryPool::ensure` (zero warmup latency; default).
    #[default]
    Immediate,
    /// Pin only the complete terminal cut on `ensure`; stream finer groups on GPU demand
    /// within `upload_bytes_per_frame` and evict coldest leaf groups above `max_resident_bytes`.
    ///
    /// A group is uploaded whole. One larger than `upload_bytes_per_frame` goes alone in its
    /// frame, the only case that exceeds the budget. For the size of a group see
    /// [`ClusterDag::group_payload_bytes`], for its baked light [`PageLight::page_bytes`].
    Budgeted {
        upload_bytes_per_frame: u64,
        max_resident_bytes: u64,
    },
}

impl StreamingPolicy {
    /// Number of leading pages to reserve and upload on first use or compaction.
    pub fn initial_group_count(self, dag: &ClusterDag) -> usize {
        match self {
            Self::Immediate => dag.groups.len(),
            Self::Budgeted { .. } => dag.pinned_group_count(),
        }
    }
}

/// Live streaming and residency counters exposed to DevTools, HUDs, and integration tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamingStats {
    pub resident_groups: u32,
    pub total_groups: u32,
    pub resident_bytes: u64,
    pub uploaded_bytes_frame: u64,
    pub evicted_groups_frame: u32,
    pub requested_groups_frame: u32,
    /// Requested groups that found no room, neither free nor held by less wanted ones. Their
    /// parents are drawn instead. A steady value means that the budget or a buffer is too small.
    pub refused_groups_frame: u32,
    pub slab_count: u32,
}

/// Per-group residency and sub-allocation offsets inside [`GeometryPool`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ResidentGroupAlloc {
    pub cluster_offset: u32,
    pub cluster_count: u32,
    pub vert_offset: u32,
    pub vert_count: u32,
    pub tri_offset: u32,
    pub tri_count: u32,
    pub payload_bytes: u64,
    pub last_used_frame: u64,
    /// GPU admission stamp (0 for eager pages); unlike last use this never changes on a hit.
    pub admission_stamp: u32,
    /// Maximum projected error / pass budget, in 1/64 units, at last use.
    pub priority: u16,
    pub active_child_refs: u16,
    pub resident: bool,
}

/// Number of frames including the first partially covered cut and the final full cut.
pub const ADMISSION_FRAMES: u64 = 8;

/// Maximum object-space error per frame: a cascade with a coarser cut
/// cannot see any of that frame's changes. Evictions do not crossfade.
#[derive(Clone, Copy, Default)]
pub struct PageChanges {
    pub frame: u64,
    pub admitted: f32,
    pub evicted: f32,
}

impl PageChanges {
    pub fn record(&mut self, frame: u64, error: f32, admitted: bool) {
        if self.frame != frame {
            *self = Self {
                frame,
                ..Self::default()
            };
        }
        let max_error = if admitted {
            &mut self.admitted
        } else {
            &mut self.evicted
        };
        *max_error = max_error.max(error);
    }
}

/// Tracked virtualized geometry managed by [`VirtualStreamer`].
pub struct StreamedAsset {
    pub key: usize,
    pub owner: Weak<Data>,
    pub dag: Arc<ClusterDag>,
    pub residency_offset: u32,
    /// Address of group zero in the GPU hierarchy, in vec4 words.
    pub group_offset: u32,
    pub groups: Vec<ResidentGroupAlloc>,
    /// [`group_light_starts`] while [`PageLight::enabled`], else empty.
    pub light_starts: Vec<u32>,
    /// Last change to a cut that may have been baked into a static shadow layer.
    pub changed_frame: u64,
    pub admitted_frame: Option<u64>,
    pub changes: [PageChanges; ADMISSION_FRAMES as usize],
}

impl StreamedAsset {
    /// The light of a group in the light of the clusters. Empty without [`Self::light_starts`].
    pub fn light_range(&self, gid: usize) -> std::ops::Range<usize> {
        match self.light_starts.get(gid..gid + 2) {
            Some(&[start, end]) => start as usize..end as usize,
            _ => 0..0,
        }
    }

    /// Bound a parallel view after all frame uploads. Only resident pages can
    /// emit a cluster. Its replacement hides it only once that page covers
    /// all pixel ranks, including the independent streaming admission fade.
    /// This mirrors `dag_cull.glsl` without a GPU readback or an overflow frame.
    pub fn resident_cut_bound(&self, lo: f32, hi: f32, frame: u32, fading: bool) -> (u32, u32) {
        let mut counts = (0, 0);
        for (page, group) in self.groups.iter().zip(&self.dag.groups) {
            if !page.resident || (group.error < 1e29 && group.error <= lo) {
                continue;
            }
            // No child can displace any of this page if none is resident.
            if page.active_child_refs == 0 {
                counts.0 += u32::from(group.cluster_count);
                counts.1 += group.tri_count;
                continue;
            }
            let start = group.first_cluster as usize;
            for c in &self.dag.clusters[start..start + usize::from(group.cluster_count)] {
                let child = c.generating_group as usize;
                if let Some(replacement) = self.groups.get(child)
                    && replacement.resident
                    && self.dag.groups[child].error > hi
                    && (!fading
                        || replacement.admission_stamp == 0
                        || frame.wrapping_sub(replacement.admission_stamp)
                            >= ADMISSION_FRAMES as u32)
                {
                    continue;
                }
                counts.0 += 1;
                counts.1 += u32::from(c.tri_count);
            }
        }
        counts
    }

    pub fn record_change(&mut self, frame: u64, gid: usize, admitted: bool) {
        self.changed_frame = frame;
        if admitted {
            self.admitted_frame = Some(frame);
            self.groups[gid].admission_stamp = frame as u32;
        }
        self.changes[(frame % ADMISSION_FRAMES) as usize].record(
            frame,
            self.dag.groups[gid].error,
            admitted,
        );
    }
}

/// A view that was drawn once and stays on screen, such as a cached shadow cascade. It asks for
/// no pages while it is reused, yet losing one of them draws it again.
#[derive(Clone, Copy, Debug, Default)]
pub struct CachedCut<'a> {
    /// [`VirtualStreamer::frame_counter`] when it was drawn.
    pub since: u64,
    /// `(geometry key, object-space error)`: it shows no change below that error.
    pub min_errors: &'a [(usize, f32)],
}

impl CachedCut<'_> {
    pub fn min_error(&self, key: usize) -> Option<f32> {
        self.min_errors
            .iter()
            .filter_map(|&(k, error)| (k == key).then_some(error))
            .reduce(f32::min)
    }
}

/// A [`CachedCut`] kept between frames, for a hierarchy that comes after
/// [`GeometryPool::tick_streaming_with`] and needs room.
#[derive(Clone, Debug, Default)]
pub struct KeptCut {
    pub since: u64,
    pub min_errors: Vec<(usize, f32)>,
}

/// Overflow virtual slab allocated when resident virtual pages exceed one `max_slab_bytes` buffer.
pub struct VirtualSlab {
    pub clusters: w::Buffer,
    pub cluster_verts: w::Buffer,
    pub cluster_tris: w::Buffer,
    pub free_clusters: RangeFreeList,
    pub free_verts: RangeFreeList,
    pub free_tris: RangeFreeList,
    pub cluster_len: u64,
    pub vert_len: u64,
    pub tri_len: u64,
    pub max_bytes: u64,
}

impl VirtualSlab {
    pub fn new(device: &w::Device, max_bytes: u64) -> Self {
        let storage = |label, bytes: u64| {
            device.create_buffer(&w::BufferDescriptor {
                label: Some(label),
                size: bytes.max(64).min(max_bytes.max(64)),
                usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            clusters: storage("vela virtual slab clusters", 4096),
            cluster_verts: storage("vela virtual slab verts", 16384),
            cluster_tris: storage("vela virtual slab tris", 8192),
            free_clusters: RangeFreeList::default(),
            free_verts: RangeFreeList::default(),
            free_tris: RangeFreeList::default(),
            cluster_len: 0,
            vert_len: 0,
            tri_len: 0,
            max_bytes: max_bytes.max(4096),
        }
    }
}

/// Non-blocking GPU-demand-driven LOD group streamer with top-down parent-first admission
/// and leaf-first hole-reuse eviction.
pub struct VirtualStreamer {
    pub assets: Vec<StreamedAsset>,
    pub staging: Option<w::Buffer>,
    pub staging_cap: u32,
    pub readback: Readback,
    pub readback_len: u32,
    pub readback_stamp: u32,
    pub frame_stamp: u32,
    pub frame_counter: u64,
    pub resident_bytes: u64,
    /// The whole upload allowance of a frame where pages get what other uploads leave of it, set
    /// by `ResidencyManager::begin_frame`. 0: the policy has it all.
    pub shared_upload_bytes: u64,
    /// The most wanted page, if the last feedback found too few bytes left in the frame for it
    /// and no page came. `ResidencyManager` keeps as many free in the next frame.
    pub deferred_bytes: u64,
    /// Pages evicted since creation.
    pub exits: u64,
    /// [`Self::frame_counter`] when pages last came. They may not leave in that frame.
    pub last_entry: Option<u64>,
    pub latest_stats: StreamingStats,
    pub overflow_slabs: Vec<VirtualSlab>,
    /// Reusable scratch queues, retained at the high-water mark.
    pub req_scratch: Vec<(u16, u16, usize, usize)>,
    pub evict_scratch: Vec<(u64, usize, usize)>,
    pub victims: Vec<(usize, usize)>,
    pub ancestor_chain: Vec<usize>,
    pub ancestor_stack: Vec<usize>,
    /// Readbacks in a row in which shadow views asked for groups and got none.
    pub shadow_waits: u32,
    /// Reused zero words for newly registered DAGs.
    pub clean_scratch: Vec<u32>,
    /// Copies of the free lists for [`Self::plan_room`].
    pub room_scratch: [SlabRoom; 3],
    pub light: PageLight,
    /// The cached views of the frame, see [`Self::keep_cuts`].
    pub kept_cuts: Vec<KeptCut>,
}

/// High bit of [`ResidentGroupAlloc::priority`]: set when a camera view demanded the group,
/// clear when only shadow views did.
pub const CAMERA_PRIORITY_BAND: u16 = 0x8000;
/// Lower 15 bits of [`ResidentGroupAlloc::priority`]: projected error / budget in 1/32 units.
pub const PRIORITY_ERROR_MASK: u16 = 0x7FFF;
/// After this many readbacks without a group for the shadow views, one lets them upload first.
/// A camera that always finds something new takes the whole upload budget, and the shadows of
/// what it sees would stay coarse for as long as it moves.
pub const SHADOW_WAITS: u32 = 7;

impl VirtualStreamer {
    pub fn new() -> Self {
        Self {
            assets: Vec::with_capacity(16),
            staging: None,
            staging_cap: 0,
            readback: Readback::default(),
            readback_len: 0,
            readback_stamp: 1,
            frame_stamp: 1,
            frame_counter: 0,
            resident_bytes: 0,
            shared_upload_bytes: 0,
            deferred_bytes: 0,
            exits: 0,
            last_entry: None,
            latest_stats: StreamingStats::default(),
            overflow_slabs: Vec::new(),
            req_scratch: Vec::with_capacity(256),
            evict_scratch: Vec::with_capacity(256),
            victims: Vec::with_capacity(16),
            ancestor_chain: Vec::with_capacity(32),
            ancestor_stack: Vec::with_capacity(32),
            shadow_waits: 0,
            clean_scratch: Vec::with_capacity(256),
            room_scratch: Default::default(),
            light: PageLight::default(),
            kept_cuts: Vec::with_capacity(4),
        }
    }

    pub fn clear(&mut self) {
        self.assets.clear();
        self.light.moves += 1;
        // A repack renumbers residency words. Drain an outstanding map, but
        // never apply its old cluster offsets to the new allocation.
        self.readback_len = 0;
        self.resident_bytes = 0;
        self.deferred_bytes = 0;
        self.latest_stats = StreamingStats::default();
    }

    /// Bytes of the resident pages that are never evicted, the coarsest of each hierarchy.
    pub fn pinned_bytes(&self) -> u64 {
        self.assets
            .iter()
            .flat_map(|a| a.groups.iter().take(a.dag.pinned_group_count()))
            .filter(|g| g.resident)
            .map(|g| g.payload_bytes)
            .sum()
    }

    /// Visible pages outrank cold leaves. Preserve the same coarse-to-fine
    /// order as admissions, then compare projected errors within a tier.
    pub fn retention_score(depth: u16, priority: u32) -> u64 {
        Self::retention_score_banded(false, depth, priority)
    }

    /// Banded retention score: camera views (`camera = true`) always outrank shadow-only views,
    /// above coarse-to-fine depth and projected error.
    pub fn retention_score_banded(camera: bool, depth: u16, error: u32) -> u64 {
        (1 << 63)
            | (u64::from(camera) << 62)
            | (u64::from(u16::MAX - depth) << 32)
            | u64::from(error)
    }

    /// Remember the cached views of this frame for [`Self::rank_leaves`]. One that was not drawn
    /// again is there already.
    pub fn keep_cuts(&mut self, cached: &[CachedCut<'_>]) {
        self.kept_cuts.resize_with(cached.len(), KeptCut::default);
        for (kept, cut) in self.kept_cuts.iter_mut().zip(cached) {
            if kept.since != cut.since || kept.min_errors.len() != cut.min_errors.len() {
                kept.since = cut.since;
                kept.min_errors.clear();
                kept.min_errors.extend_from_slice(cut.min_errors);
            }
        }
    }

    /// [`Self::rank_leaves_with`] the views of [`Self::keep_cuts`].
    pub fn rank_leaves(&mut self) {
        let kept = std::mem::take(&mut self.kept_cuts);
        let mut cuts = Vec::with_capacity(kept.len());
        cuts.extend(kept.iter().map(|cut| CachedCut {
            since: cut.since,
            min_errors: &cut.min_errors,
        }));
        self.rank_leaves_with(&cuts);
        self.kept_cuts = kept;
    }

    /// Build once on first pressure. Newly uploaded groups cannot themselves
    /// be evicted until a later readback, even if the frame has budget left.
    ///
    /// A page of a cached view counts as visible although that view no longer asks for it.
    /// Otherwise a camera that wants more than fits evicts it, the view is drawn again, asks
    /// for the page, and so on for as long as the camera rests.
    pub fn rank_leaves_with(&mut self, cached: &[CachedCut<'_>]) {
        let mut ranked = std::mem::take(&mut self.evict_scratch);
        ranked.clear();
        for (ai, asset) in self.assets.iter().enumerate() {
            let cut = |c: &CachedCut<'_>| Some((c.since, c.min_error(asset.key)?));
            for (gid, alloc) in asset
                .groups
                .iter()
                .enumerate()
                .skip(asset.dag.pinned_group_count())
            {
                if !self.is_evictable(alloc) {
                    continue;
                }
                let score = if self.frame_counter.wrapping_sub(alloc.last_used_frame) <= 1 {
                    let depth = asset.dag.max_lod - asset.dag.groups[gid].lod_level;
                    // Require a 25% improvement to displace visible detail within the same band.
                    let camera = (alloc.priority & CAMERA_PRIORITY_BAND) != 0;
                    let err = u32::from(alloc.priority & PRIORITY_ERROR_MASK);
                    Self::retention_score_banded(camera, depth, err + err / 4)
                } else {
                    alloc.last_used_frame
                };
                self.evict_scratch.push((score, ai, gid));
            }
        }
        ranked.sort_unstable_by(|a, b| b.cmp(a));
        self.evict_scratch = ranked;
    }

    /// Reserve enough eligible bytes before evicting anything. An oversize
    /// request must not degrade the current cut. [`Self::plan_room`] also minds the buffers.
    pub fn plan_evictions(
        &mut self,
        missing: u64,
        asset: usize,
        parents: &[u32],
        depth: u16,
        priority: u16,
    ) -> bool {
        self.victims.clear();
        let camera = (priority & CAMERA_PRIORITY_BAND) != 0;
        let err = u32::from(priority & PRIORITY_ERROR_MASK);
        let limit = Self::retention_score_banded(camera, depth, err);
        let protected = |ai, gid: usize| ai == asset && parents.contains(&(gid as u32));
        let mut start = self.evict_scratch.len();
        for &(score, ai, gid) in self.evict_scratch.iter().rev() {
            if score >= limit {
                break;
            }
            start -= 1;
            let leaf = &self.assets[ai].groups[gid];
            if leaf.active_child_refs == 0 && !protected(ai, gid) {
                missing = missing.saturating_sub(leaf.payload_bytes);
                if missing == 0 {
                    break;
                }
            }
        }
        if missing > 0 {
            return false;
        }
        for (_, ai, gid) in self
            .evict_scratch
            .extract_if(start.., |&mut (_, ai, gid)| !protected(ai, gid))
        {
            if self.assets[ai].groups[gid].active_child_refs == 0 {
                self.victims.push((ai, gid));
            }
        }
        true
    }

    /// Record async GPU -> CPU copy of just the demand plane (`4 B/group`).
    /// Clear it on the GPU after the copy, without modifying persistent offsets.
    /// Never stalls the render thread.
    pub fn record_readback(
        &mut self,
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        residency_buf: &w::Buffer,
        residency_len: u32,
        policy: StreamingPolicy,
        frame_stamp: u32,
    ) {
        if !matches!(policy, StreamingPolicy::Budgeted { .. })
            || residency_len == 0
            || self.readback.is_pending()
        {
            return;
        }
        if self.staging_cap < residency_len {
            let cap = residency_len
                .checked_next_power_of_two()
                .unwrap_or(residency_len)
                .max(64);
            self.staging = Some(device.create_buffer(&w::BufferDescriptor {
                label: Some("vela residency readback"),
                size: u64::from(cap) * 4,
                usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
            self.staging_cap = cap;
        }
        let Some(staging) = &self.staging else {
            return;
        };
        let bytes = u64::from(residency_len) * 4;
        let feedback = residency_buf.size() / 2;
        encoder.copy_buffer_to_buffer(residency_buf, feedback, staging, 0, bytes);
        encoder.clear_buffer(residency_buf, feedback, Some(bytes));
        self.readback.map(encoder, staging, 0..bytes);
        self.readback_len = residency_len;
        self.readback_stamp = frame_stamp;
    }

    /// Verify the strict Stage 4 top-down DAG residency invariant across all tracked assets:
    /// `is_resident(child) ==> ∀ parent ∈ child.parents: is_resident(parent)`.
    pub fn verify_top_down_invariant(&self) -> bool {
        for asset in &self.assets {
            for (gid, alloc) in asset.groups.iter().enumerate() {
                if !alloc.resident {
                    continue;
                }
                let g = &asset.dag.groups[gid];
                for &p in &g.parents[..g.parent_count as usize] {
                    if p != INVALID_GROUP && !asset.groups[p as usize].resident {
                        return false;
                    }
                }
            }
        }
        true
    }
}

impl Default for VirtualStreamer {
    fn default() -> Self {
        Self::new()
    }
}

/// Upload one [`ClusterDag`] group of the geometry `key` into [`GeometryPool`] (reusing `RangeFreeList` holes)
/// and flip `group_residency[residency_offset + local_gid] = RESIDENT_GROUP_FLAG | (cluster_offset << 1)`.
pub fn upload_dag_group(
    pool: &mut GeometryPool,
    device: &w::Device,
    queue: &w::Queue,
    (key, dag): (usize, &ClusterDag),
    residency_offset: u32,
    local_gid: usize,
) -> Result<ResidentGroupAlloc, BufferTooLarge> {
    let g = &dag.groups[local_gid];
    let c_cnt = u64::from(g.cluster_count);
    let v_cnt = u64::from(pool.streamer.light.vertex_words(g));
    let t_cnt = u64::from(g.tri_count);

    let [c_off, v_off, t_off] = pool.alloc_payload(device, queue, [c_cnt, v_cnt, t_cnt])?;

    // Upload self-contained vertex words and packed triangles for this group.
    let vw_s = g.vert_word_offset as usize;
    let vw_e = vw_s + g.vert_word_count as usize;
    if vw_s < vw_e {
        let words = if pool.streamer.light.enabled {
            let place = residency_offset + local_gid as u32;
            light_page(&mut pool.scratch_verts, dag, local_gid, place);
            &pool.scratch_verts
        } else {
            &dag.vert_words[vw_s..vw_e]
        };
        queue.write_buffer(&pool.cluster_verts, v_off * 4, bytemuck::cast_slice(words));
    }
    let lt_s = g.tri_offset as usize;
    let lt_e = lt_s + g.tri_count as usize;
    if lt_s < lt_e {
        queue.write_buffer(
            &pool.cluster_tris,
            t_off * 4,
            bytemuck::cast_slice(&dag.local_tris[lt_s..lt_e]),
        );
    }

    // Build and upload patched `GpuClusterMeta` entries for every cluster in this group.
    pool.scratch_meta.clear();
    let cs = g.first_cluster as usize;
    let ce = cs + g.cluster_count as usize;
    pool.scratch_meta.reserve(ce - cs);
    let mut light_words = 0;
    for dc in &dag.clusters[cs..ce] {
        if pool.streamer.light.enabled {
            light_words += PAGE_LIGHT_WORDS;
        }
        let [hx, hy, hz, _] =
            crate::simd::f32_to_f16_ceil_x4([dc.half[0], dc.half[1], dc.half[2], 0.0]);
        let rel_v = dc.vert_word_offset - g.vert_word_offset + light_words;
        let rel_t = dc.tri_offset - g.tri_offset;
        let format = if dc.quantized {
            QUANTIZED_VERT_FLAG
        } else {
            FULL_VERT_FLAG
        };
        // The fourth offset tag (11) denotes quantized positions + UNORM16x2.
        #[cfg(feature = "textured-geometry")]
        let format = format | if dc.packed_uvs() { FULL_VERT_FLAG } else { 0 };
        let vert_off_u = (v_off as u32 + rel_v) | format;
        let tri_off_u = t_off as u32 + rel_t;
        // `MAX_CLUSTER_TRIS` leaves the four high bits to flags; the other three
        // join in the visible-cluster list.
        #[cfg(feature = "textured-geometry")]
        let tri_off_u = tri_off_u | (u32::from(dc.has_uvs()) << 30);
        let gen_err = if dc.generating_group != INVALID_GROUP {
            dag.groups[dc.generating_group as usize].error
        } else {
            0.0
        };
        pool.scratch_meta.push(GpuClusterMeta {
            center_radius: [dc.center[0], dc.center[1], dc.center[2], dc.radius],
            half_xy_f16: u32::from(hx) | (u32::from(hy) << 16),
            half_z_tris_flags: GpuClusterMeta::pack_counts(
                hz,
                dc.tri_count.into(),
                dc.vert_count.into(),
            ),
            vert_offset: vert_off_u,
            tri_offset: tri_off_u,
            cone: dc.cone,
            self_error: gen_err,
            parent_error: g.error,
            group_id: dc.generating_group,
        });
    }
    if !pool.scratch_meta.is_empty() {
        queue.write_buffer(
            &pool.clusters,
            c_off * size_of::<GpuClusterMeta>() as u64,
            bytemuck::cast_slice(&pool.scratch_meta),
        );
    }

    // Keep the existing resident address layout. Demand is written separately.
    let res_word = RESIDENT_GROUP_FLAG | ((c_off as u32) << 1);
    queue.write_buffer(
        &pool.group_residency,
        u64::from(residency_offset + local_gid as u32) * 4,
        bytemuck::bytes_of(&res_word),
    );

    pool.live.add_clusters(c_cnt, v_cnt, t_cnt);

    Ok(ResidentGroupAlloc {
        cluster_offset: c_off as u32,
        cluster_count: g.cluster_count as u32,
        vert_offset: v_off as u32,
        vert_count: v_cnt as u32,
        tri_offset: t_off as u32,
        tri_count: g.tri_count,
        payload_bytes: pool.streamer.light.page_bytes(key, dag, local_gid),
        last_used_frame: pool.streamer.frame_counter,
        admission_stamp: 0,
        priority: 0,
        active_child_refs: 0,
        resident: true,
    })
}

/// Evict one unpinned resident leaf (`active_child_refs == 0`),
/// writing `0u` to `group_residency` and returning its ranges to [`GeometryPool`]'s free-lists.
pub fn evict_dag_group(
    pool: &mut GeometryPool,
    queue: &w::Queue,
    residency_offset: u32,
    local_gid: usize,
    alloc: &mut ResidentGroupAlloc,
) {
    if !alloc.resident {
        return;
    }
    let zero = 0u32;
    queue.write_buffer(
        &pool.group_residency,
        u64::from(residency_offset + local_gid as u32) * 4,
        bytemuck::bytes_of(&zero),
    );
    pool.free_payload(
        [alloc.cluster_offset, alloc.vert_offset, alloc.tri_offset].map(u64::from),
        [alloc.cluster_count, alloc.vert_count, alloc.tri_count].map(u64::from),
    );
    alloc.resident = false;
}
