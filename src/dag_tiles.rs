//! Stage 3 & Stage 4 spatial macro-BVH [`DagTile`] builder and Morton coarse-to-fine group ordering.

use crate::{
    dag::{DagCluster, DagGroup, morton3d_10bit, radix_sort_morton},
    geometry::Bounds,
    simd::{BoundingSphere, merge_spheres},
};
use glam::Vec3;

/// Number of spatially localized coarse-to-fine groups covered by one macro-BVH [`DagTile`].
pub const DAG_TILE_GROUPS: usize = 32;

/// Spatial 32-group macro-BVH tile for O(1) frustum, Hi-Z subtree occlusion, and LOD-error pruning on the GPU.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DagTile {
    pub sphere: BoundingSphere,
    pub aabb_center: [f32; 3],
    pub aabb_half: [f32; 3],
    /// Maximum `DagGroup::error` across all groups in this tile (`f32::MAX` when tile holds root).
    pub max_group_error: f32,
    pub group_start: u32,
    pub group_count: u32,
}

/// Compute a coarse-to-fine permutation over bottom-up groups (`order[0]` = pinned 1-cluster root)
/// that sorts groups within every LOD level by 30-bit 3D Morton code of their sphere centers.
///
/// Because reordering is strictly intra-level, `parent_gid < child_gid` holds for every DAG edge,
/// while every contiguous [`DAG_TILE_GROUPS`] slice has tight 3D spatial bounds for GPU tile Hi-Z.
pub fn morton_coarse_to_fine_order(
    spheres: &[BoundingSphere],
    levels: &[u16],
    bounds: Bounds,
) -> (Vec<usize>, Vec<u32>) {
    let ng = spheres.len();
    if ng == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut order: Vec<usize> = (0..ng).rev().collect();
    let min = bounds.center - bounds.half_size;
    let extent = (bounds.half_size * 2.0).max(Vec3::splat(1e-5));
    let inv_extent = Vec3::ONE / extent;

    let mut keys: Vec<(u32, u32)> = Vec::with_capacity(ng);
    let mut band_start = 1usize;
    while band_start < ng {
        let lvl = levels[order[band_start]];
        let mut band_end = band_start + 1;
        while band_end < ng && levels[order[band_end]] == lvl {
            band_end += 1;
        }
        let len = band_end - band_start;
        if len > 1 {
            keys.clear();
            for &old_idx in &order[band_start..band_end] {
                let code = morton3d_10bit(Vec3::from(spheres[old_idx].center), min, inv_extent);
                keys.push((code, old_idx as u32));
            }
            radix_sort_morton(&mut keys);
            for (dst, &(_, old_idx)) in order[band_start..band_end].iter_mut().zip(&keys) {
                *dst = old_idx as usize;
            }
        }
        band_start = band_end;
    }

    let mut old_to_new = vec![0u32; ng];
    for (new_gid, &old_idx) in order.iter().enumerate() {
        old_to_new[old_idx] = new_gid as u32;
    }
    (order, old_to_new)
}

/// Build spatial 32-group macro-BVH [`DagTile`] records from finalized coarse-to-fine groups and clusters.
pub fn build_dag_tiles(groups: &[DagGroup], clusters: &[DagCluster]) -> Vec<DagTile> {
    let mut tiles = Vec::with_capacity(groups.len().div_ceil(DAG_TILE_GROUPS));
    let mut start = 0usize;
    while start < groups.len() {
        let end = (start + DAG_TILE_GROUPS).min(groups.len());
        let mut sphere = groups[start].sphere;
        let mut max_err = groups[start].error;
        let mut aabb_min = Vec3::INFINITY;
        let mut aabb_max = Vec3::NEG_INFINITY;
        for g in &groups[start..end] {
            sphere = merge_spheres(sphere, g.sphere);
            if g.error > max_err {
                max_err = g.error;
            }
            let cs = g.first_cluster as usize;
            let ce = cs + g.cluster_count as usize;
            for c in &clusters[cs..ce] {
                let cc = Vec3::from(c.center);
                let ch = Vec3::from(c.half);
                aabb_min = aabb_min.min(cc - ch);
                aabb_max = aabb_max.max(cc + ch);
            }
        }
        if !aabb_min.is_finite() {
            aabb_min = Vec3::ZERO;
            aabb_max = Vec3::ZERO;
        }
        let bounds = Bounds::from_min_max(aabb_min, aabb_max);
        tiles.push(DagTile {
            sphere,
            aabb_center: bounds.center.to_array(),
            aabb_half: bounds.half_size.to_array(),
            max_group_error: max_err,
            group_start: start as u32,
            group_count: (end - start) as u32,
        });
        start = end;
    }
    tiles
}
