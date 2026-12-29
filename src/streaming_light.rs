//! What pages of a cluster hierarchy carry for baked light, and what they cost with it.
//!
//! The light of a page depends on the object that shows it, so it lies apart from the page,
//! with whoever draws (`lighting::baked_gpu`). The pool counts it into the budget of
//! [`StreamingPolicy::Budgeted`] and says which pages came and went.
use crate::{
    dag::{ClusterDag, DagCluster, DagGroup},
    gpu::{BufferTooLarge, GeometryPool, wgpu as w},
    store::KeyMap,
    streaming::StreamingPolicy,
};
use std::collections::VecDeque;

/// Words before the vertices of every cluster in the pool while [`PageLight::enabled`]: its
/// group, counted from [`crate::gpu::Slot::residency_offset`] zero; where its light starts in
/// the light of the group; where its light UVs start in the cluster, zero without any.
pub const PAGE_LIGHT_WORDS: u32 = 3;

pub struct PageLight {
    /// Set by [`GeometryPool::set_page_light`], and cleared only when the pages had no room for
    /// their first light. Without it pages hold nothing for light.
    pub enabled: bool,
    /// Planes of light by vertex that go with every resident group, by
    /// [`crate::geometry::Geometry::key`].
    pub planes: KeyMap<u32>,
    /// Incremented when a hierarchy gets a place in the pool, its first or another.
    pub moves: u64,
    /// The last pages that came or went, as key of the geometry and group. Look at the page
    /// itself for its state.
    pub changes: VecDeque<(usize, u32)>,
    /// All changes so far, those forgotten included.
    pub change_count: u64,
    /// Length of [`Self::changes`]. Who falls further behind looks at every page.
    pub change_limit: usize,
}

impl Default for PageLight {
    fn default() -> Self {
        Self {
            enabled: false,
            planes: KeyMap::default(),
            moves: 0,
            changes: VecDeque::new(),
            change_count: 0,
            change_limit: 4096,
        }
    }
}

impl PageLight {
    /// Vertex words of a group in the pool.
    pub fn vertex_words(&self, group: &DagGroup) -> u32 {
        let light = u32::from(self.enabled) * PAGE_LIGHT_WORDS;
        group.vert_word_count + light * u32::from(group.cluster_count)
    }

    /// Bytes of a group of the geometry `key` on the GPU, with its light.
    pub fn page_bytes(&self, key: usize, dag: &ClusterDag, gid: usize) -> u64 {
        let bytes = dag.group_payload_bytes(gid);
        let Some(group) = dag.groups.get(gid).filter(|_| self.enabled) else {
            return bytes;
        };
        let words = u64::from(self.vertex_words(group) - group.vert_word_count);
        let planes = self.planes.get(&key).copied().unwrap_or(0);
        let light = group_clusters(dag, group)
            .iter()
            .map(|c| u64::from(c.vert_count));
        bytes + 4 * (words + u64::from(planes) * light.sum::<u64>())
    }

    pub fn changed(&mut self, key: usize, gid: usize) {
        if !self.enabled {
            return;
        }
        while self.changes.len() >= self.change_limit.max(1) {
            self.changes.pop_front();
        }
        self.changes.push_back((key, gid as u32));
        self.change_count += 1;
    }

    /// What changed after the first `seen` changes, or `None` when some are forgotten.
    pub fn since(&self, seen: u64) -> Option<impl Iterator<Item = (usize, u32)> + '_> {
        let new = usize::try_from(self.change_count.checked_sub(seen)?).ok()?;
        let skip = self.changes.len().checked_sub(new)?;
        Some(self.changes.iter().skip(skip).copied())
    }
}

pub fn group_clusters<'a>(dag: &'a ClusterDag, group: &DagGroup) -> &'a [DagCluster] {
    let first = group.first_cluster as usize;
    &dag.clusters[first..first + usize::from(group.cluster_count)]
}

/// Where the light of every group starts in the light of the clusters, and its end.
pub fn group_light_starts(dag: &ClusterDag) -> Vec<u32> {
    let mut starts = Vec::with_capacity(dag.groups.len() + 1);
    let mut end = 0;
    starts.push(end);
    for group in &dag.groups {
        let vertices = |c: &DagCluster| u32::from(c.vert_count);
        end += group_clusters(dag, group).iter().map(vertices).sum::<u32>();
        starts.push(end);
    }
    starts
}

/// The vertex words of a group with [`PAGE_LIGHT_WORDS`] before every cluster. `place` is
/// that of the group among those of the pool.
pub fn light_page(words: &mut Vec<u32>, dag: &ClusterDag, gid: usize, place: u32) {
    let group = &dag.groups[gid];
    let clusters = group_clusters(dag, group);
    words.clear();
    words.reserve(group.vert_word_count as usize + clusters.len() * PAGE_LIGHT_WORDS as usize);
    let mut light = 0;
    for c in clusters {
        let uvs = u32::from(c.light_uvs) * c.attribute_words();
        words.extend([place, light, uvs]);
        let first = c.vert_word_offset as usize;
        words.extend(&dag.vert_words[first..first + c.vert_word_count as usize]);
        light += u32::from(c.vert_count);
    }
}

impl GeometryPool {
    /// Prepare pages for baked light. `planes` says how many planes of light by vertex the
    /// resident groups of a geometry have on the GPU; geometries lit by map are in it with
    /// zero. The first call uploads the pages again if there are any.
    pub fn set_page_light(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        planes: KeyMap<u32>,
    ) -> Result<(), BufferTooLarge> {
        let light = &mut self.streamer.light;
        if light.enabled && light.planes == planes {
            return Ok(());
        }
        let before = std::mem::replace(&mut light.planes, planes);
        if !std::mem::replace(&mut light.enabled, true) {
            if self.streamer.assets.is_empty() {
                return Ok(());
            }
            // Refused before anything moved: the pages are still without light, so ask again.
            return self.repack(device, queue, [0; 5]).inspect_err(|_| {
                self.streamer.light.enabled = false;
                self.streamer.light.planes = before;
            });
        }
        let streamer = &mut self.streamer;
        streamer.resident_bytes = 0;
        for asset in &mut streamer.assets {
            for (gid, page) in asset.groups.iter_mut().enumerate() {
                if page.resident {
                    page.payload_bytes = streamer.light.page_bytes(asset.key, &asset.dag, gid);
                    streamer.resident_bytes += page.payload_bytes;
                }
            }
        }
        if let StreamingPolicy::Budgeted {
            max_resident_bytes: limit @ 1..,
            ..
        } = self.policy
        {
            self.trim_resident_bytes(queue, limit);
        }
        Ok(())
    }
}
