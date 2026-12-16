//! Consume the final visible rows (including the engine's selected geometry LOD).
//! No second traversal, culling pass or per-object request allocation.
use super::{
    BUCKET, IMAGE_SLOTS, Slot,
    cache::{CachedAsset, SharedImage},
    residency::ResidencyManager,
};
use crate::view::RenderList;
use std::sync::Arc;

/// Four independent positive pixel diameters and nearest camera-space depths.
#[inline]
pub fn project4(diameter: [f32; 4], depth: [f32; 4]) -> [f32; 4] {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use std::arch::aarch64::*;
        let mut out = [0.; 4];
        // SAFETY: NEON is enabled at compile time; each unaligned load/store
        // spans exactly one live four-float array, and output is disjoint.
        unsafe {
            vst1q_f32(
                out.as_mut_ptr(),
                vdivq_f32(vld1q_f32(diameter.as_ptr()), vld1q_f32(depth.as_ptr())),
            );
        }
        out
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        (glam::Vec4::from_array(diameter) / glam::Vec4::from_array(depth)).to_array()
    }
}

/// Visit visible table rows and conservative longest screen dimensions. Include
/// the off-axis perspective term and clamp near-plane crossings to finite depth.
pub fn projected(view: &RenderList, height: u32, mut visit: impl FnMut(usize, u32)) {
    let scale = view.projection.y_axis.y.abs() * height as f32;
    let axes = view.view.matrix3.abs();
    for rows in view.visible.chunks(4) {
        let mut diameter = [0.; 4];
        let mut depth = [1.; 4];
        for (i, &(_, row)) in rows.iter().enumerate() {
            let b = view.table.bounds(row);
            let half = axes * glam::Vec3A::from(b.half_size);
            let mut span = half.x.max(half.y);
            if view.parallel.is_none() {
                let center = view.view.transform_point3(b.center);
                let z = (-center.z).max(view.near).max(f32::EPSILON);
                span = (half.x + center.x.abs() * half.z / z)
                    .max(half.y + center.y.abs() * half.z / z);
                depth[i] = (z - half.z).max(view.near).max(f32::EPSILON);
            }
            diameter[i] = span * scale;
        }
        for (&(_, row), pixels) in rows.iter().zip(project4(diameter, depth)) {
            visit(row, pixels.ceil() as u32);
        }
    }
}

impl SharedImage {
    /// Round up to an actual allocatable level. Hold the previous level until
    /// demand falls below 85% of the next coarser level's resolution.
    pub fn resolution(&self, pixels: u32, previous: Option<u32>) -> u32 {
        if pixels == 0 {
            return 0;
        }
        let h = self.header;
        let (block, _) = h.block();
        let mut side = h.width.max(h.height);
        for mip in 1..h.mip_count() {
            let (w, t) = ((h.width >> mip).max(1), (h.height >> mip).max(1));
            if !(w | t).is_multiple_of(block) {
                continue;
            }
            let next = w.max(t);
            if next < pixels
                || (previous == Some(side) && u64::from(pixels) * 100 > u64::from(next) * 85)
            {
                break;
            }
            side = next;
        }
        side
    }
}
impl ResidencyManager {
    pub fn request_projected(&mut self, source: &Arc<SharedImage>, pixels: u32) {
        let previous = self.entries.get(&Arc::as_ptr(source).addr()).and_then(|e| {
            let mip = e
                .pending
                .as_ref()
                .map(|p| p.allocation.tail.first)
                .or_else(|| e.active.as_ref().map(|a| a.tail.first))?;
            Some(source.header.width.max(source.header.height) >> mip)
        });
        self.request(source, source.resolution(pixels, previous), pixels);
    }
    /// Admit this view's selected geometry and request its material mips. Call
    /// between begin_frame and update. Retry on false before submitting the list.
    pub fn prepare_view(
        &mut self,
        pool: &mut crate::gpu::GeometryPool,
        asset: &CachedAsset,
        view: &RenderList,
        height: u32,
    ) -> Result<bool, crate::gpu::BufferTooLarge> {
        let ready = self.prepare_meshes(pool, view.batches().iter().map(|b| &b.geometry))?;
        self.request_view(asset, view, height);
        Ok(ready)
    }
    /// For a view using this asset's material table. Multiple cameras may
    /// contribute before update. For independent tables use `projected` directly.
    pub fn request_view(&mut self, asset: &CachedAsset, view: &RenderList, height: u32) {
        let mut demand = [0; IMAGE_SLOTS];
        projected(view, height, |row, pixels| {
            let key = view.table.kind_of(row).key;
            if let Some(surface) = key
                .material_id
                .and_then(|id| asset.materials.get(id as usize))
            {
                for (slot, &map) in surface.maps.iter().enumerate().filter(|(_, m)| **m != 0) {
                    if let Some(side) = demand.get_mut(slot + 5 * usize::from(map & BUCKET != 0)) {
                        *side = (*side).max(pixels);
                    }
                }
            } else if key.base_map.is_some() {
                demand[0] = demand[0].max(pixels);
            }
        });
        demand[Slot::Environment as usize] = height;
        for (image, pixels) in asset.images.iter().zip(demand) {
            if let Some(image) = image
                && pixels != 0
            {
                self.request_projected(image, pixels);
            }
        }
    }
}
