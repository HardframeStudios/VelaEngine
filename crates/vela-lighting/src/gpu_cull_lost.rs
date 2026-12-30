//! Counts triangles that found no room in the cluster and index buffers of a slot.
//!
//! The shaders add them up in one word of the control block, and only where a write is
//! skipped. The counts come back with the occlusion statistics, and only from slots whose
//! buffers are smaller than the bound of what the view may draw.

use super::{CLUSTER_STATS_BYTES, ClusterSlotBuffers, GpuClusterCuller, INST_CTRL_BYTES};
use crate::LostTriangles;
use wgpu as w;

/// Static, movable and combined shadow layers of four cascades each.
pub const SHADOW_SLOTS: usize = 12;
/// Where the count is in the control block of a slot, after the three DAG statistics.
pub const LOST_OFFSET: u64 = 39 * 4;
/// Where the DAG statistics and the count of the camera are in the staging buffer.
pub const STAGED_DAG_OFFSET: u64 = CLUSTER_STATS_BYTES + INST_CTRL_BYTES;
/// Where the counts of the shadow layers are in the staging buffer.
pub const STAGED_SHADOW_OFFSET: u64 = STAGED_DAG_OFFSET + CLUSTER_STATS_BYTES;

/// First of the four slots of a kind of shadow layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ShadowLayers {
    Static = 0,
    Movable = 4,
    Combined = 8,
}

// More cascades need more slots, or the counts of two layers would share one.
#[cfg(feature = "csm")]
const _: () = {
    use crate::csm::MAX_CASCADES;
    assert!(ShadowLayers::Movable as usize == MAX_CASCADES);
    assert!(ShadowLayers::Combined as usize == 2 * MAX_CASCADES);
    assert!(SHADOW_SLOTS == 3 * MAX_CASCADES);
};

/// What each layer on screen lost, and which counts are still on their way.
#[derive(Clone, Copy, Debug, Default)]
pub struct LostReadback {
    pub camera: u32,
    pub camera_inflight: bool,
    pub shadows: [u32; SHADOW_SLOTS],
    /// Layers drawn since their count was last copied, one bit each. A cached layer is drawn
    /// once and shown for many frames, so its count waits here for a free staging buffer.
    pub unread: u16,
    pub inflight: u16,
}

impl LostReadback {
    /// A layer is drawn anew, or no longer shown. Only one that `may_overflow` is read.
    pub fn layer_changed(&mut self, kind: ShadowLayers, cascade: usize, may_overflow: bool) {
        let index = kind as usize + cascade;
        let bit = 1u16 << index;
        if may_overflow {
            // A count on its way still arrives: a layer drawn every frame would else never
            // be read by a device that answers later than the next frame.
            self.unread |= bit;
        } else {
            self.unread &= !bit;
            self.inflight &= !bit;
            self.shadows[index] = 0;
        }
    }

    pub fn is_unread(&self, kind: ShadowLayers, cascade: usize) -> bool {
        self.unread & (1 << (kind as usize + cascade)) != 0
    }

    /// No shadow layer is shown.
    pub fn clear_shadows(&mut self) {
        (self.unread, self.inflight) = (0, 0);
        self.shadows = [0; SHADOW_SLOTS];
    }

    pub fn total(&self) -> LostTriangles {
        LostTriangles {
            camera: self.camera,
            shadows: self.shadows.iter().fold(0, |sum, n| sum.saturating_add(*n)),
        }
    }
}

impl ClusterSlotBuffers {
    /// Remember whether the view may draw more than the buffers of this slot hold.
    pub fn note_bound(&mut self, clusters: u32, tris: u32, groups: u32, over_budget: bool) {
        self.may_overflow = over_budget
            || clusters > self.vis_cap
            || tris > self.indices_cap / 3
            || groups > self.dag_cand_cap;
    }
}

impl GpuClusterCuller {
    /// The slots of the shadow layers in the order of [`LostReadback::shadows`].
    pub fn shadow_slots(&self) -> impl Iterator<Item = &ClusterSlotBuffers> {
        #[cfg(feature = "csm")]
        return self
            .shadow_static_clusters
            .iter()
            .chain(&self.shadow_movable_clusters)
            .chain(&self.shadow_combined_clusters);
        #[cfg(not(feature = "csm"))]
        std::iter::empty()
    }

    /// Whether a count has to be copied that the occlusion statistics do not bring along.
    pub fn has_unread_losses(&self) -> bool {
        self.lost.unread != 0 || self.camera_may_overflow()
    }

    pub fn camera_may_overflow(&self) -> bool {
        self.main_clusters.has_any() && self.main_clusters.may_overflow
    }

    /// Copy the counts to the staging buffer that this frame maps. `with_dag`: the copy of the
    /// DAG statistics holds the count of the camera.
    pub fn copy_losses(&mut self, encoder: &mut w::CommandEncoder, with_dag: bool) {
        let camera = self.camera_may_overflow();
        if camera && !with_dag {
            encoder.copy_buffer_to_buffer(
                &self.main_clusters.ctrl_buf,
                LOST_OFFSET,
                &self.stats_staging,
                STAGED_DAG_OFFSET + 12,
                4,
            );
        }
        for (i, slot) in self.shadow_slots().enumerate() {
            if self.lost.unread & (1 << i) != 0 {
                encoder.copy_buffer_to_buffer(
                    &slot.ctrl_buf,
                    LOST_OFFSET,
                    &self.stats_staging,
                    STAGED_SHADOW_OFFSET + i as u64 * 4,
                    4,
                );
            }
        }
        self.lost.camera_inflight = camera || with_dag;
        self.lost.inflight = std::mem::take(&mut self.lost.unread);
    }

    /// Take the counts from the mapped staging buffer.
    pub fn read_losses(lost: &mut LostReadback, staged: &[u8]) {
        let word = |offset: u64| {
            let at = offset as usize;
            staged
                .get(at..at + 4)
                .map_or(0, bytemuck::pod_read_unaligned::<u32>)
        };
        lost.camera = if lost.camera_inflight {
            word(STAGED_DAG_OFFSET + 12)
        } else {
            0
        };
        for (i, n) in lost.shadows.iter_mut().enumerate() {
            if lost.inflight & (1 << i) != 0 {
                *n = word(STAGED_SHADOW_OFFSET + i as u64 * 4);
            }
        }
        (lost.camera_inflight, lost.inflight) = (false, 0);
    }
}
