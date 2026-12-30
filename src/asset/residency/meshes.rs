//! Admit geometry within the frame allowance and the resident cap. Geometry that can never
//! fit is set aside in [`ResidencyManager::rejected`] and does not hold up the rest.
use super::{CachedAsset, ResidencyManager};
use crate::{
    geometry::Geometry,
    gpu::{BufferTooLarge, GeometryPool},
};

impl ResidencyManager {
    /// Admit native flat meshlets before instantiating their nodes. Each flat
    /// mesh is atomic. False means retry next frame.
    ///
    /// # Errors
    /// The first mesh that no later frame can admit, after admitting the others. All of
    /// them are in [`Self::rejected`]: raise the budget or stop drawing them.
    pub fn prepare_geometry(
        &mut self,
        pool: &mut GeometryPool,
        asset: &CachedAsset,
    ) -> Result<bool, BufferTooLarge> {
        self.prepare_meshes(pool, &asset.geometries)
    }

    /// Upload only the LOD cuts selected by the existing visibility pass. Fails like
    /// [`Self::prepare_geometry`].
    pub fn prepare_meshes<'a>(
        &mut self,
        pool: &mut GeometryPool,
        meshes: impl IntoIterator<Item = &'a Geometry>,
    ) -> Result<bool, BufferTooLarge> {
        if pool.uvs.is_none() {
            let backfill = pool
                .slots
                .values()
                .map(|s| u64::from(s.vertex_count) * 8)
                .sum::<u64>();
            let limit = self.budget.upload_bytes_per_frame;
            if backfill > limit {
                return Err(BufferTooLarge {
                    required: backfill,
                    limit,
                });
            }
            if backfill > self.remaining_upload() {
                return Ok(false);
            }
            pool.enable_uvs(&self.device, &self.queue);
            self.stats.geometry_uploaded += backfill;
        }
        let mut first = None;
        let mut ready = true;
        for g in meshes {
            if pool.slot(g.key()).is_some_and(|s| s.index_count != 0) {
                continue;
            }
            match self.admit_mesh(pool, g) {
                Ok(true) => {}
                // Later meshes must not overtake one that waits for bandwidth.
                Ok(false) => {
                    ready = false;
                    break;
                }
                Err(error) => {
                    self.reject(g.key(), error);
                    first.get_or_insert(error);
                }
            }
        }
        first.map_or(Ok(ready), Err)
    }

    /// Upload one mesh that has no indexed ranges yet.
    pub fn admit_mesh(
        &mut self,
        pool: &mut GeometryPool,
        g: &Geometry,
    ) -> Result<bool, BufferTooLarge> {
        let bytes = Self::mesh_bytes(g);
        if !self.reserve_geometry(pool, bytes, bytes)? {
            return Ok(false);
        }
        pool.ensure_base(&self.device, &self.queue, g)?;
        self.flat_bytes += bytes;
        self.stats.geometry_uploaded += bytes;
        self.stats.geometry_bytes += bytes;
        Ok(true)
    }

    /// Host bytes of the indexed ranges and flat meshlets of `g`.
    pub fn mesh_bytes(g: &Geometry) -> u64 {
        g.vertices().len() as u64 * (GeometryPool::VERTEX_BYTES + 8)
            + g.indices().len() as u64 * 4
            + g.clusters().filter(|c| c.dag.is_none()).map_or(0, |c| {
                c.gpu_clusters.len() as u64 * GeometryPool::CLUSTER_BYTES
                    + (c.local_verts.len() + c.local_tris.len()) as u64 * 4
            })
    }

    /// Make room for `bytes` more geometry that takes `upload` bytes of the frame. False
    /// means retry next frame. Evicts no detail for geometry that would not fit without it.
    pub fn reserve_geometry(
        &mut self,
        pool: &mut GeometryPool,
        bytes: u64,
        upload: u64,
    ) -> Result<bool, BufferTooLarge> {
        let limit = self.budget.upload_bytes_per_frame;
        if upload > limit {
            return Err(BufferTooLarge {
                required: upload,
                limit,
            });
        }
        if upload > self.remaining_upload() {
            return Ok(false);
        }
        let limit = self.budget.geometry_bytes;
        let fixed = self.flat_bytes + bytes;
        if fixed + pool.streamer.resident_bytes > limit {
            let required = fixed + pool.pinned_bytes();
            if required > limit {
                return Err(BufferTooLarge { required, limit });
            }
        }
        self.trim_geometry(pool, fixed);
        Ok(true)
    }

    /// Set geometry aside once per frame, however many batches or views draw it.
    pub fn reject(&mut self, key: usize, error: BufferTooLarge) {
        if self.rejected.iter().all(|&(other, _)| other != key) {
            self.rejected.push((key, error));
            self.stats.failed += 1;
        }
    }
}
