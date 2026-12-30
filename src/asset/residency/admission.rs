//! Room in the geometry budget for what comes into the pool.
use super::ResidencyManager;
use crate::{
    geometry::Geometry,
    gpu::{BufferTooLarge, GeometryPool},
};

impl ResidencyManager {
    /// Evict pages until the `bytes` of `g` fit the budget, and give the total with them.
    /// `pages` tells that its hierarchy comes, not the indexed mesh. What does not fit beside
    /// the pinned pages alone, in the budget or on the device, is refused before any page
    /// leaves: a caller may ask again on every frame.
    pub fn reserve_geometry(
        &mut self,
        pool: &mut GeometryPool,
        g: &Geometry,
        pages: bool,
        bytes: u64,
    ) -> Result<u64, BufferTooLarge> {
        let limit = self.budget.geometry_bytes;
        let flat = self.flat_bytes + bytes;
        if flat + pool.streamer.resident_bytes > limit {
            let required = flat + pool.streamer.pinned_bytes();
            if required > limit {
                return Err(BufferTooLarge { required, limit });
            }
            pool.check_device(&self.device, g, pages)?;
            self.trim_geometry(pool, flat);
        }
        Ok(flat + pool.streamer.resident_bytes)
    }

    /// Upload one mesh that is not resident. False means retry next frame.
    pub fn admit_mesh(
        &mut self,
        pool: &mut GeometryPool,
        g: &Geometry,
    ) -> Result<bool, BufferTooLarge> {
        let bytes = g.vertices().len() as u64 * (GeometryPool::VERTEX_BYTES + 8)
            + g.indices().len() as u64 * 4
            + g.clusters().filter(|c| c.dag.is_none()).map_or(0, |c| {
                c.gpu_clusters.len() as u64 * GeometryPool::CLUSTER_BYTES
                    + (c.local_verts.len() + c.local_tris.len()) as u64 * 4
            });
        let limit = self.budget.upload_bytes_per_frame;
        if bytes > limit {
            return Err(BufferTooLarge {
                required: bytes,
                limit,
            });
        }
        if bytes > self.remaining_upload() {
            return Ok(false);
        }
        let resident = self.reserve_geometry(pool, g, false, bytes)?;
        pool.ensure_base(&self.device, &self.queue, g)?;
        self.flat_bytes += bytes;
        self.stats.geometry_uploaded += bytes;
        self.stats.geometry_bytes = resident;
        Ok(true)
    }
}
