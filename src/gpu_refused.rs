//! Geometries skipped during a frame because [`GeometryPool`] hit a device buffer limit.
//!
//! When a mesh does not fit into the pool, the renderer skips that mesh and keeps drawing
//! the rest of the frame. Skipped geometries are indexed in O(1) via [`KeyMap`] with a weak
//! owner handle so dropped geometries are pruned and freed addresses cannot alias new ones.
//!
//! [`PoolLive`] tracks live element counts in O(1) across pool operations. On pool changes,
//! [`PoolRefusals::refresh`] selectively clears only entries whose stored requirement now fits
//! within `live + need <= limit`, keeping unready entries (and their `reported` flag) intact
//! with zero retries and zero shadow-cache resets.

#[cfg(feature = "virtual-geometry")]
use super::pool::{GPU_DAG_GROUP_VEC4S, GPU_DAG_TILE_VEC4S};
use super::{BufferTooLarge, GeometryPool, Slot, w};
use crate::{
    geometry::{Data, Geometry},
    store::KeyMap,
};
use std::sync::{Arc, Weak};

const ABSENT: u32 = u32::MAX;

/// Live element counts across [`GeometryPool`] storage buffers, maintained in O(1) on
/// slot insertion, release, repack, and DAG page admission/eviction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolLive {
    pub vertices: u64,
    pub indices: u64,
    #[cfg(feature = "virtual-geometry")]
    pub clusters: u64,
    #[cfg(feature = "virtual-geometry")]
    pub cluster_verts: u64,
    #[cfg(feature = "virtual-geometry")]
    pub cluster_tris: u64,
    #[cfg(feature = "virtual-geometry")]
    pub dag_vec4s: u64,
    #[cfg(feature = "virtual-geometry")]
    pub residency: u64,
}

impl PoolLive {
    /// Element footprint required by `g`'s indexed (`Base`) representation.
    pub fn need_base(g: &Geometry) -> Self {
        #[cfg(feature = "virtual-geometry")]
        let (clusters, cluster_verts, cluster_tris) = g
            .clusters()
            .filter(|c| c.dag.is_none())
            .map_or((0, 0, 0), |c| {
                (
                    c.gpu_clusters.len() as u64,
                    c.local_verts.len() as u64,
                    c.local_tris.len() as u64,
                )
            });
        Self {
            vertices: g.vertices().len() as u64,
            indices: g.indices().len() as u64,
            #[cfg(feature = "virtual-geometry")]
            clusters,
            #[cfg(feature = "virtual-geometry")]
            cluster_verts,
            #[cfg(feature = "virtual-geometry")]
            cluster_tris,
            #[cfg(feature = "virtual-geometry")]
            dag_vec4s: 0,
            #[cfg(feature = "virtual-geometry")]
            residency: 0,
        }
    }

    /// Element footprint required by `g`'s streamed DAG (`Pages`) representation under `pool`'s policy.
    #[cfg(feature = "virtual-geometry")]
    pub fn need_pages(pool: &GeometryPool, g: &Geometry) -> Self {
        let Some(dag) = g.dag() else {
            return Self::need_base(g);
        };
        let upload_count = pool.policy.initial_group_count(dag);
        let (mut clusters, mut cluster_verts, mut cluster_tris) = (0u64, 0u64, 0u64);
        for grp in dag.groups.iter().take(upload_count) {
            clusters += u64::from(grp.cluster_count);
            cluster_verts += u64::from(pool.streamer.light.vertex_words(grp));
            cluster_tris += u64::from(grp.tri_count);
        }
        let dag_vec4s = dag.tiles.len() as u64 * u64::from(GPU_DAG_TILE_VEC4S)
            + dag.groups.len() as u64 * u64::from(GPU_DAG_GROUP_VEC4S);
        Self {
            vertices: 0,
            indices: 0,
            clusters,
            cluster_verts,
            cluster_tris,
            dag_vec4s,
            residency: dag.groups.len() as u64,
        }
    }

    pub fn add_base(&mut self, vertices: u64, indices: u64, clusters: [u32; 3]) {
        self.vertices += vertices;
        self.indices += indices;
        #[cfg(feature = "virtual-geometry")]
        {
            self.clusters += u64::from(clusters[0]);
            self.cluster_verts += u64::from(clusters[1]);
            self.cluster_tris += u64::from(clusters[2]);
        }
        #[cfg(not(feature = "virtual-geometry"))]
        let _ = clusters;
    }

    #[cfg(feature = "virtual-geometry")]
    pub fn add_clusters(&mut self, clusters: u64, cluster_verts: u64, cluster_tris: u64) {
        self.clusters += clusters;
        self.cluster_verts += cluster_verts;
        self.cluster_tris += cluster_tris;
    }

    #[cfg(feature = "virtual-geometry")]
    pub fn sub_clusters(&mut self, clusters: u64, cluster_verts: u64, cluster_tris: u64) {
        self.clusters = self.clusters.saturating_sub(clusters);
        self.cluster_verts = self.cluster_verts.saturating_sub(cluster_verts);
        self.cluster_tris = self.cluster_tris.saturating_sub(cluster_tris);
    }

    #[cfg(feature = "virtual-geometry")]
    pub fn add_dag_tables(&mut self, dag_vec4s: u64, residency: u64) {
        self.dag_vec4s += dag_vec4s;
        self.residency += residency;
    }

    pub fn sub_slot(&mut self, slot: &Slot) {
        self.vertices = self.vertices.saturating_sub(u64::from(slot.vertex_count));
        self.indices = self.indices.saturating_sub(u64::from(slot.index_count));
        #[cfg(feature = "virtual-geometry")]
        {
            self.sub_clusters(
                u64::from(slot.cluster_count),
                u64::from(slot.cluster_vert_count),
                u64::from(slot.cluster_tri_count),
            );
            if slot.dag_group_count > 0 {
                let total_vec4s = u64::from(slot.dag_tile_count) * u64::from(GPU_DAG_TILE_VEC4S)
                    + u64::from(slot.dag_group_count) * u64::from(GPU_DAG_GROUP_VEC4S);
                self.dag_vec4s = self.dag_vec4s.saturating_sub(total_vec4s);
                self.residency = self
                    .residency
                    .saturating_sub(u64::from(slot.dag_group_count));
            }
        }
    }

    /// True if `self + need` fits within `limit` for indexed (`Base`) buffers.
    pub fn can_fit_base(&self, need: &Self, limit: u64) -> bool {
        let verts = self.vertices.saturating_add(need.vertices);
        let inds = self.indices.saturating_add(need.indices);
        let base_ok = verts <= u64::from(u32::MAX)
            && verts.saturating_mul(GeometryPool::VERTEX_BYTES) <= limit
            && inds.saturating_mul(4) <= limit;
        #[cfg(feature = "virtual-geometry")]
        let clusters_ok = self.clusters_fit(need, limit);
        #[cfg(not(feature = "virtual-geometry"))]
        let clusters_ok = true;
        base_ok && clusters_ok
    }

    /// True if `self + need` fits within `limit` for streamed DAG (`Pages`) buffers.
    pub fn can_fit_pages(&self, need: &Self, limit: u64) -> bool {
        #[cfg(feature = "virtual-geometry")]
        {
            let vec4s = self.dag_vec4s.saturating_add(need.dag_vec4s);
            let res = self.residency.saturating_add(need.residency);
            if vec4s.saturating_mul(16) > limit || res.saturating_mul(8) > limit {
                return false;
            }
            self.clusters_fit(need, limit)
        }
        #[cfg(not(feature = "virtual-geometry"))]
        self.can_fit_base(need, limit)
    }

    #[cfg(feature = "virtual-geometry")]
    pub fn clusters_fit(&self, need: &Self, limit: u64) -> bool {
        let c = self.clusters.saturating_add(need.clusters);
        let cv = self.cluster_verts.saturating_add(need.cluster_verts);
        let ct = self.cluster_tris.saturating_add(need.cluster_tris);
        c.saturating_mul(GeometryPool::CLUSTER_BYTES) <= limit
            && cv <= GeometryPool::MAX_CLUSTER_VERT_WORDS
            && cv.saturating_mul(4) <= limit
            && ct <= (1u64 << 31)
            && ct.saturating_mul(4) <= limit
    }
}

/// Which representation of a [`Geometry`] did not fit into [`GeometryPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MeshKind {
    /// Indexed vertices and indices (whole meshes, CPU clusters, transparent draws).
    Base = 0,
    /// Streamed virtual-geometry cluster hierarchy pages.
    Pages = 1,
}

/// One geometry skipped because a device buffer limit was exceeded.
#[derive(Clone, Debug)]
pub struct RefusedMesh {
    /// [`Geometry::key`] of the skipped geometry.
    pub geometry: usize,
    pub kind: MeshKind,
    pub error: BufferTooLarge,
    /// Element footprint needed by this geometry when it was refused.
    pub need: PoolLive,
    /// Weak owner so dropped geometries are pruned and freed addresses cannot alias new ones.
    pub owner: Weak<Data>,
    /// `false` until drained/acknowledged via [`PoolRefusals::take_new`].
    pub reported: bool,
}

impl PartialEq for RefusedMesh {
    fn eq(&self, other: &Self) -> bool {
        self.geometry == other.geometry
            && self.kind == other.kind
            && self.error == other.error
            && Weak::ptr_eq(&self.owner, &other.owner)
    }
}
impl Eq for RefusedMesh {}

/// Snapshot of [`GeometryPool`] state that decides whether refused geometries may have more room.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolRoom {
    pub releases: u64,
    pub repacks: u64,
    #[cfg(feature = "virtual-geometry")]
    pub policy: crate::streaming::StreamingPolicy,
    #[cfg(feature = "virtual-geometry")]
    pub resident_bytes: u64,
}

impl PoolRoom {
    pub fn of(pool: &GeometryPool) -> Self {
        Self {
            releases: pool.releases,
            repacks: pool.repacks,
            #[cfg(feature = "virtual-geometry")]
            policy: pool.policy,
            #[cfg(feature = "virtual-geometry")]
            resident_bytes: pool.streamer.resident_bytes,
        }
    }

    /// True when the base vertex/index pool may have more room than when this snapshot was taken.
    pub fn base_has_more_room(&self, now: &Self) -> bool {
        now.releases != self.releases || now.repacks != self.repacks
    }

    /// True when streamed DAG pages may have more room than when this snapshot was taken.
    pub fn pages_has_more_room(&self, now: &Self) -> bool {
        #[cfg(feature = "virtual-geometry")]
        let pages = now.resident_bytes < self.resident_bytes || now.policy != self.policy;
        #[cfg(not(feature = "virtual-geometry"))]
        let pages = false;
        self.base_has_more_room(now) || pages
    }
}

/// Cache of geometries refused during rendering.
///
/// On a normal frame `entries` is empty and every check is a single length comparison.
#[derive(Clone, Debug, Default)]
pub struct PoolRefusals {
    pub entries: Vec<RefusedMesh>,
    /// O(1) index from [`Geometry::key`] to `[base_idx, pages_idx]` in `entries`.
    pub index: KeyMap<[u32; 2]>,
    pub room: Option<PoolRoom>,
    /// Set whenever a new refusal is added during the current frame so `finish_frame` refreshes `room`.
    pub dirty_room: bool,
}

impl PoolRefusals {
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.index.clear();
        self.room = None;
        self.dirty_room = false;
    }

    /// O(1) check whether `g`'s `kind` representation is already known to fail.
    /// Returns `false` if the previous entry belonged to a dropped geometry at the same address.
    pub fn contains(&self, g: &Geometry, kind: MeshKind) -> bool {
        if self.entries.is_empty() {
            return false;
        }
        let Some(pair) = self.index.get(&g.key()) else {
            return false;
        };
        let idx = pair[kind as usize];
        if idx == ABSENT {
            return false;
        }
        self.entries[idx as usize].owner.strong_count() > 0
    }

    /// Record a refusal for `(g, kind)` with its element footprint in O(1).
    pub fn record(&mut self, g: &Geometry, kind: MeshKind, error: BufferTooLarge, need: PoolLive) {
        let key = g.key();
        let slot = kind as usize;
        let owner = Arc::downgrade(&g.0);
        let pair = self.index.entry(key).or_insert([ABSENT; 2]);
        let idx = pair[slot];
        if idx != ABSENT {
            let entry = &mut self.entries[idx as usize];
            let same_owner = entry.owner.strong_count() > 0 && Weak::ptr_eq(&entry.owner, &owner);
            entry.error = error;
            entry.need = need;
            entry.owner = owner;
            if !same_owner {
                entry.reported = false;
                self.dirty_room = true;
            }
            return;
        }
        let new_idx = self.entries.len() as u32;
        pair[slot] = new_idx;
        self.entries.push(RefusedMesh {
            geometry: key,
            kind,
            error,
            need,
            owner,
            reported: false,
        });
        self.dirty_room = true;
    }

    /// Return each newly refused geometry once, marking it as reported.
    pub fn take_new(&mut self) -> Vec<RefusedMesh> {
        if self.entries.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for entry in &mut self.entries {
            if !entry.reported && entry.owner.strong_count() > 0 {
                entry.reported = true;
                out.push(entry.clone());
            }
        }
        out
    }

    /// Remove entry at `idx` using `swap_remove`, keeping `index` consistent in O(1).
    pub fn remove_at(&mut self, idx: usize) {
        let removed = self.entries.swap_remove(idx);
        if let Some(pair) = self.index.get_mut(&removed.geometry) {
            pair[removed.kind as usize] = ABSENT;
            if *pair == [ABSENT; 2] {
                self.index.remove(&removed.geometry);
            }
        }
        if let Some(moved) = self.entries.get(idx)
            && let Some(pair) = self.index.get_mut(&moved.geometry)
        {
            pair[moved.kind as usize] = idx as u32;
        }
    }

    /// Drop entries whose [`Geometry`] has been freed so they do not linger or alias new allocations.
    pub fn prune_dead(&mut self) {
        let mut i = 0;
        while i < self.entries.len() {
            if self.entries[i].owner.strong_count() == 0 {
                self.remove_at(i);
            } else {
                i += 1;
            }
        }
        if self.entries.is_empty() {
            self.index.clear();
            self.room = None;
            self.dirty_room = false;
        }
    }

    /// Selectively clear only refused geometries whose stored footprint now fits within
    /// `pool.live + need <= limit`. Entries that still cannot fit stay cached with their
    /// `reported` flag untouched, causing zero retries and zero shadow-cache invalidations.
    /// Returns `true` only when at least one live entry was cleared.
    pub fn refresh(&mut self, pool: &GeometryPool, limit: u64) -> bool {
        if self.entries.is_empty() {
            return false;
        }
        self.prune_dead();
        if self.entries.is_empty() {
            return false;
        }
        let Some(saved) = self.room else {
            return false;
        };
        let now = PoolRoom::of(pool);
        let check_base = saved.base_has_more_room(&now);
        let check_pages = saved.pages_has_more_room(&now);
        if !check_base && !check_pages {
            return false;
        }
        #[cfg(feature = "virtual-geometry")]
        let policy_changed = now.policy != saved.policy;
        let mut cleared_any = false;
        let mut i = 0;
        while i < self.entries.len() {
            let can_retry = match self.entries[i].kind {
                MeshKind::Base => {
                    check_base && pool.live.can_fit_base(&self.entries[i].need, limit)
                }
                MeshKind::Pages => {
                    if !check_pages {
                        false
                    } else {
                        #[cfg(feature = "virtual-geometry")]
                        if policy_changed && let Some(owner) = self.entries[i].owner.upgrade() {
                            self.entries[i].need = PoolLive::need_pages(pool, &Geometry(owner));
                        }
                        pool.live.can_fit_pages(&self.entries[i].need, limit)
                    }
                }
            };
            if can_retry {
                self.remove_at(i);
                cleared_any = true;
            } else {
                i += 1;
            }
        }
        if self.entries.is_empty() {
            self.index.clear();
            self.room = None;
            self.dirty_room = false;
        } else {
            self.room = Some(PoolRoom {
                releases: now.releases,
                repacks: now.repacks,
                #[cfg(feature = "virtual-geometry")]
                policy: now.policy,
                #[cfg(feature = "virtual-geometry")]
                resident_bytes: if policy_changed {
                    now.resident_bytes
                } else {
                    now.resident_bytes.min(saved.resident_bytes)
                },
            });
        }
        cleared_any
    }

    /// Stamp the pool state after all upload attempts of the frame have completed.
    /// Does not raise `resident_bytes` on later frames when no new refusal occurred.
    pub fn finish_frame(&mut self, pool: &GeometryPool) {
        if self.entries.is_empty() {
            self.room = None;
            self.dirty_room = false;
            return;
        }
        if self.room.is_none() || self.dirty_room {
            self.room = Some(PoolRoom::of(pool));
            self.dirty_room = false;
        }
    }

    /// Ensure the indexed representation of `g`, recording and skipping on [`BufferTooLarge`].
    pub fn ensure_base(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        pool: &mut GeometryPool,
        g: &Geometry,
    ) -> bool {
        if pool.slot(g.key()).is_some_and(|s| s.index_count > 0) {
            return true;
        }
        if self.contains(g, MeshKind::Base) {
            return false;
        }
        match pool.ensure_base(device, queue, g) {
            Ok(()) => true,
            Err(error) => {
                self.record(g, MeshKind::Base, error, PoolLive::need_base(g));
                false
            }
        }
    }

    /// Ensure the streamed DAG representation (or indexed mesh) of `g`, skipping on [`BufferTooLarge`].
    pub fn ensure_pages(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        pool: &mut GeometryPool,
        g: &Geometry,
    ) -> bool {
        #[cfg(feature = "virtual-geometry")]
        if g.dag().is_some() {
            if pool.slot(g.key()).is_some_and(|s| s.dag_group_count > 0) {
                return true;
            }
            if self.contains(g, MeshKind::Pages) {
                return false;
            }
            return match pool.ensure(device, queue, g) {
                Ok(()) => true,
                Err(error) => {
                    let need = PoolLive::need_pages(pool, g);
                    self.record(g, MeshKind::Pages, error, need);
                    false
                }
            };
        }
        self.ensure_base(device, queue, pool, g)
    }
}
