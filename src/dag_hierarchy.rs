//! Parallel bottom-up watertight DAG construction, dynamic work-stealing level simplification
//! and packing, watertight multi-group fallback, and coarse-to-fine reversal with a pinned terminal cut.

#[path = "dag_group_simplify.rs"]
pub mod group_simplify;
pub use group_simplify::*;
#[path = "dag_prune.rs"]
pub mod prune;
pub use prune::*;
#[cfg(feature = "asset-light")]
#[path = "dag_light.rs"]
pub mod light;
#[cfg(feature = "asset-light")]
pub use light::*;
#[path = "dag_weld.rs"]
pub mod weld;
pub use weld::*;

use super::{
    ClusterCanon, SheetTally, SimplifyWorkspace, group_level_clusters, lock_group_boundaries,
};
use crate::{
    clusters::MAX_GPU_CLUSTER_TRIANGLES,
    dag::{
        ClusterDag, DAG_CUT_BUCKETS, DAG_GROUP_SIZE, DagBuildConfig, DagCluster, DagGroup,
        DyadicLattice, INVALID_GROUP, MeshletRaw, PageSource, build_dag_tiles, build_lod0_meshlets,
        morton_coarse_to_fine_order, pack_meshlet_attributes,
    },
    geometry::{Bounds, Vertex},
    simd::{self, BoundingSphere, merge_spheres},
};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Disjoint output slot pointer for lock-free dynamic work-stealing group simplification.
pub struct SimplifySlotPtr {
    pub ptr: *mut Option<GroupSimplifyOut>,
    pub len: usize,
}

// SAFETY: Each index `gi in 0..len` is claimed at most once via atomic `fetch_add`.
unsafe impl Sync for SimplifySlotPtr {}

impl SimplifySlotPtr {
    /// Store the simplified output for group `gi`.
    ///
    /// # Safety
    /// `gi < self.len` and no other thread accesses slot `gi`.
    #[inline]
    pub unsafe fn write_slot(&self, gi: usize, val: GroupSimplifyOut) {
        // SAFETY: Upheld by caller.
        unsafe {
            *self.ptr.add(gi) = Some(val);
        }
    }
}

/// Disjoint output slot pointer for lock-free parallel bottom-up group packing.
pub struct PackSlotPtr {
    pub ptr: *mut Option<BottomUpGroup>,
    pub len: usize,
}

// SAFETY: Each index `gi in 0..len` is claimed at most once via atomic `fetch_add`.
unsafe impl Sync for PackSlotPtr {}

impl PackSlotPtr {
    /// Store the packed [`BottomUpGroup`] for group `gi`.
    ///
    /// # Safety
    /// `gi < self.len` and no other thread accesses slot `gi`.
    #[inline]
    pub unsafe fn write_slot(&self, gi: usize, val: BottomUpGroup) {
        // SAFETY: Upheld by caller.
        unsafe {
            *self.ptr.add(gi) = Some(val);
        }
    }
}

/// Bundled level-wide simplification inputs shared across worker threads.
pub struct LevelSimplifyInputs<'a> {
    pub cur_clusters: &'a [MeshletRaw],
    pub level_verts: &'a [Vertex],
    #[cfg(feature = "dag-uv")]
    pub uvs: Option<&'a [[f32; 2]]>,
    #[cfg(feature = "asset-light")]
    pub light: Option<(&'a LightValues, &'a LightSource<'a>)>,
    pub pos_remap: &'a [u32],
    pub locked_canon: &'a [bool],
    pub open_canon: &'a [bool],
    pub lattice: &'a DyadicLattice,
    pub cfg: DagBuildConfig,
    pub workers: usize,
    pub max_t: usize,
    /// The axis along which the whole mesh is a sheet, if it is one.
    pub sheet: Option<usize>,
}

/// Run [`simplify_one_group`] over every group in `groups_idx` using dynamic atomic work stealing
/// on [`crate::workers::parallel_workers`].
pub fn simplify_level_groups(
    groups_idx: &[Vec<usize>],
    inp: &LevelSimplifyInputs<'_>,
    unlock_all: bool,
    force_target: Option<usize>,
) -> Vec<GroupSimplifyOut> {
    let n = groups_idx.len();
    if n == 0 {
        return Vec::new();
    }
    // A caller asking for root quality cannot bypass a multi-group seam.
    let unlock_all = unlock_all && n == 1;
    if inp.workers <= 1 || n < 2 {
        let mut results: Vec<GroupSimplifyOut> = Vec::with_capacity(n);
        let mut ws = SimplifyWorkspace::default();
        let mut refs: Vec<&MeshletRaw> = Vec::with_capacity(DAG_GROUP_SIZE);
        for g in groups_idx {
            refs.clear();
            for &ci in g {
                refs.push(&inp.cur_clusters[ci]);
            }
            let in_tris: usize = refs.iter().map(|c| c.tris.len()).sum();
            let target_tris = force_target.unwrap_or_else(|| {
                if unlock_all {
                    inp.max_t
                } else {
                    ((in_tris * 38) / 100).max(16)
                }
            });
            let ctx = GroupSimplifyCtx {
                vertices: inp.level_verts,
                #[cfg(feature = "dag-uv")]
                uvs: inp.uvs,
                #[cfg(feature = "asset-light")]
                light: inp.light,
                pos_remap: inp.pos_remap,
                locked_canon: inp.locked_canon,
                open_canon: inp.open_canon,
                lattice: inp.lattice,
                cfg: inp.cfg,
                unlock_all,
                target_tris,
                sheet: inp.sheet,
            };
            results.push(simplify_one_group(&mut ws, &refs, &ctx));
        }
        return results;
    }

    let mut slots: Vec<Option<GroupSimplifyOut>> = Vec::with_capacity(n);
    slots.resize_with(n, || None);
    let slot_ptr = SimplifySlotPtr {
        ptr: slots.as_mut_ptr(),
        len: n,
    };
    let cursor = AtomicUsize::new(0);
    let n_workers = inp.workers.min(n);

    crate::workers::parallel_workers(n_workers, |_wid| {
        let mut ws = SimplifyWorkspace::default();
        let mut refs: Vec<&MeshletRaw> = Vec::with_capacity(DAG_GROUP_SIZE);
        loop {
            let gi = cursor.fetch_add(1, Ordering::Relaxed);
            if gi >= n {
                break;
            }
            let g = &groups_idx[gi];
            refs.clear();
            for &ci in g {
                refs.push(&inp.cur_clusters[ci]);
            }
            let in_tris: usize = refs.iter().map(|c| c.tris.len()).sum();
            let target_tris = force_target.unwrap_or_else(|| {
                if unlock_all {
                    inp.max_t
                } else {
                    ((in_tris * 38) / 100).max(16)
                }
            });
            let ctx = GroupSimplifyCtx {
                vertices: inp.level_verts,
                #[cfg(feature = "dag-uv")]
                uvs: inp.uvs,
                #[cfg(feature = "asset-light")]
                light: inp.light,
                pos_remap: inp.pos_remap,
                locked_canon: inp.locked_canon,
                open_canon: inp.open_canon,
                lattice: inp.lattice,
                cfg: inp.cfg,
                unlock_all,
                target_tris,
                sheet: inp.sheet,
            };
            let out = simplify_one_group(&mut ws, &refs, &ctx);
            // SAFETY: `gi < n` and each index is uniquely claimed via atomic `fetch_add`.
            unsafe {
                slot_ptr.write_slot(gi, out);
            }
        }
    });

    let mut results = Vec::with_capacity(n);
    results.extend(slots.into_iter().flatten());
    results
}

/// Merge adjacent small groups up to `max_g` (or rotate boundaries by `max_g / 2`) so locked
/// cross-group seams become unlocked internal edges without breaking watertightness.
pub fn repartition_shifted_groups(groups_idx: &[Vec<usize>], max_g: usize) -> Vec<Vec<usize>> {
    let max_g = max_g.clamp(2, DAG_GROUP_SIZE);
    let mut merged: Vec<Vec<usize>> = Vec::with_capacity(groups_idx.len());
    for g in groups_idx {
        if let Some(last) = merged.last_mut()
            && last.len() + g.len() <= max_g
        {
            last.extend_from_slice(g);
        } else {
            merged.push(g.clone());
        }
    }
    if merged.len() < groups_idx.len() {
        return merged;
    }
    let total: usize = groups_idx.iter().map(Vec::len).sum();
    if total <= max_g {
        let mut all = Vec::with_capacity(total);
        for g in groups_idx {
            all.extend_from_slice(g);
        }
        return vec![all];
    }
    let mut flat = Vec::with_capacity(total);
    for g in groups_idx {
        flat.extend_from_slice(g);
    }
    let shift = (max_g / 2).min(total - 1);
    flat.rotate_left(shift);
    let mut shifted: Vec<Vec<usize>> = Vec::with_capacity(total.div_ceil(max_g));
    for chunk in flat.chunks(max_g) {
        shifted.push(chunk.to_vec());
    }
    shifted
}

impl ClusterDag {
    /// Number of leading pages required to draw the complete coarsest cut.
    /// Normally one meshlet; irreducible topology can require multiple pages.
    pub fn pinned_group_count(&self) -> usize {
        self.groups.partition_point(|g| g.error == f32::MAX)
    }
}

/// Do not commit identical copies of an irreducible level, empty parents, or
/// more outputs per group than its input (which also bounds the parent list).
pub fn reduced_cluster_count(
    groups: &[Vec<usize>],
    current: &[MeshletRaw],
    results: &[GroupSimplifyOut],
) -> Option<usize> {
    let mut count = 0;
    let mut fewer_triangles = false;
    if groups.len() != results.len() {
        return None;
    }
    for (group, output) in groups.iter().zip(results) {
        if output.clusters.is_empty() || output.clusters.len() > group.len() {
            return None;
        }
        count += output.clusters.len();
        let before: usize = group.iter().map(|&i| current[i].tris.len()).sum();
        let after: usize = output.clusters.iter().map(|c| c.tris.len()).sum();
        fewer_triangles |= after < before;
    }
    (count < current.len() && fewer_triangles).then_some(count)
}

/// Intermediate bottom-up group record prior to coarse-to-fine reversal.
pub struct BottomUpGroup {
    pub sphere: BoundingSphere,
    pub error: f32,
    pub lod_level: u16,
    pub clusters: Vec<DagCluster>,
    pub vert_words: Vec<u32>,
    pub local_tris: Vec<u32>,
    /// RGB9E5 of every plane, vertex by vertex.
    #[cfg(feature = "asset-light")]
    pub light: Vec<u32>,
    pub is_root: bool,
}

/// Build a full watertight multi-level [`ClusterDag`] alongside LOD-0 reordered indices and
/// flat [`crate::clusters::Clusters`] metadata.
pub fn build_cluster_dag(
    vertices: &[Vertex],
    indices: &[u32],
    bounds: Bounds,
    cfg: DagBuildConfig,
) -> (Vec<u32>, crate::clusters::Clusters, ClusterDag) {
    build_cluster_dag_attributes(
        vertices,
        indices,
        bounds,
        cfg,
        #[cfg(feature = "dag-uv")]
        None,
    )
}

pub fn build_cluster_dag_attributes(
    vertices: &[Vertex],
    indices: &[u32],
    bounds: Bounds,
    cfg: DagBuildConfig,
    #[cfg(feature = "dag-uv")] uvs: Option<&[[f32; 2]]>,
) -> (Vec<u32>, crate::clusters::Clusters, ClusterDag) {
    let (indices, clusters, dag, _) = build_cluster_dag_lit(
        vertices,
        indices,
        bounds,
        cfg,
        #[cfg(feature = "dag-uv")]
        uvs,
        #[cfg(feature = "asset-light")]
        None,
    );
    (indices, clusters, dag)
}

/// Build the hierarchy and carry baked light through it. Returns the planes of the light in
/// the order of [`ClusterDag::light_start`], as RGB9E5.
pub fn build_cluster_dag_lit(
    vertices: &[Vertex],
    indices: &[u32],
    bounds: Bounds,
    cfg: DagBuildConfig,
    #[cfg(feature = "dag-uv")] uvs: Option<&[[f32; 2]]>,
    #[cfg(feature = "asset-light")] light: Option<&DagLight<'_>>,
) -> (
    Vec<u32>,
    crate::clusters::Clusters,
    ClusterDag,
    Vec<Vec<u32>>,
) {
    #[cfg(feature = "asset-light")]
    let light_source =
        light.map(|light| LightSource::new(vertices, indices, light, cfg.light_metres_per_unit));
    #[cfg(feature = "asset-light")]
    let mut level_light = light_source.as_ref().map(|source| source.values.clone());
    #[cfg(feature = "dag-uv")]
    let mut level_uvs = uvs
        .filter(|u| u.len() == vertices.len())
        .map(std::borrow::Cow::Borrowed);
    let lattice = DyadicLattice::from_bounds(bounds);
    let (mut cur_clusters, reordered, flat_clusters) =
        build_lod0_meshlets(vertices, indices, bounds, cfg);
    #[cfg(feature = "asset-light")]
    if let Some(source) = &light_source {
        source.place(&mut cur_clusters);
    }

    let leaf_clusters = cur_clusters.len() as u32;
    let leaf_triangles = (indices.len() / 3) as u32;
    let mut level_verts: Vec<Vertex> = vertices.to_vec();
    let mut bu_groups: Vec<BottomUpGroup> = Vec::with_capacity(cur_clusters.len() / 4 + 4);
    let mut lod_level = 0u16;
    let max_t = (cfg.max_triangles as usize).clamp(1, MAX_GPU_CLUSTER_TRIANGLES);
    let group_limit = (cfg.group_size as usize).clamp(2, DAG_GROUP_SIZE);
    #[cfg(feature = "dag-uv")]
    let packed_uvs = cfg.quantize_vertices
        && level_uvs
            .as_ref()
            .is_some_and(|uvs| uvs.iter().flatten().all(|x| (0.0..=1.0).contains(x)));
    // Extra words per vertex: shrink coarse pages in proportion to the
    // geometry stride so a refinement still fits a typical upload budget.
    let extra = 0;
    #[cfg(feature = "dag-uv")]
    let extra = extra
        + match level_uvs {
            Some(_) if packed_uvs => 1,
            Some(_) => 2,
            None => 0,
        };
    #[cfg(feature = "asset-light")]
    let extra = extra + usize::from(level_light.as_ref().is_some_and(|light| light.uvs));
    let stride = if cfg.quantize_vertices { 3 } else { 6 };
    let group_limit = group_limit.min((DAG_GROUP_SIZE * stride).div_ceil(stride + extra));
    let workers = crate::workers::cpu_count();
    let err_floor = (lattice.quantum * 0.5).max(1e-9);
    let sheet = SheetTally::of_mesh(vertices, indices, workers).axis();

    while cur_clusters.len() > 1 {
        // Keep fine streaming pages and the first levels cache-local. On
        // coarse levels, larger groups unlock more of the inherited seams.
        let target_g = if lod_level < 2 {
            group_limit.min(8)
        } else {
            group_limit
        };
        let (pos_remap, canon_count) = if cfg.quantize_vertices {
            weld_positions(&level_verts, &lattice)
        } else {
            weld_positions_exact(&level_verts)
        };
        let canon = ClusterCanon::build(&cur_clusters, &pos_remap);
        let degrees = canon.degrees(canon_count as usize);
        let open_canon = detect_open_border_verts(&cur_clusters, &pos_remap, &degrees);
        let mut groups_idx =
            group_level_clusters(&cur_clusters, &canon, &degrees, bounds, target_g);
        let mut locked_canon = lock_group_boundaries(&groups_idx, &canon, canon_count as usize);

        // Strict `<= target_g` ensures every `DagGroup` has `cluster_count <= DAG_GROUP_SIZE`.
        let is_final_merge = groups_idx.len() == 1 && cur_clusters.len() <= target_g;
        let inp = LevelSimplifyInputs {
            cur_clusters: &cur_clusters,
            level_verts: &level_verts,
            #[cfg(feature = "dag-uv")]
            uvs: level_uvs.as_deref(),
            #[cfg(feature = "asset-light")]
            light: level_light.as_ref().zip(light_source.as_ref()),
            pos_remap: &pos_remap,
            locked_canon: &locked_canon,
            open_canon: &open_canon,
            lattice: &lattice,
            cfg,
            workers,
            max_t,
            sheet,
        };
        // A single group can still hold eight full meshlets. Don't collapse
        // that entire band straight into the pinned root: halve it while an
        // intermediate cut fits, retaining open borders until the last merge.
        let intermediate = is_final_merge && cur_clusters.len() > 2 && lod_level < 23;
        let half = intermediate.then(|| {
            cur_clusters
                .iter()
                .map(|c| c.tris.len())
                .sum::<usize>()
                .div_ceil(2)
        });
        let mut results =
            simplify_level_groups(&groups_idx, &inp, is_final_merge && !intermediate, half);

        let mut next_count = reduced_cluster_count(&groups_idx, &cur_clusters, &results);
        if next_count.is_none() && intermediate {
            results = simplify_level_groups(&groups_idx, &inp, true, None);
            next_count = reduced_cluster_count(&groups_idx, &cur_clusters, &results);
        }
        if next_count.is_none() && !is_final_merge {
            // Shift the partition, not the constraints. Only vertices internal
            // to the new partition can become unlocked.
            groups_idx = repartition_shifted_groups(&groups_idx, target_g);
            locked_canon = lock_group_boundaries(&groups_idx, &canon, canon_count as usize);
            let inp_shifted = LevelSimplifyInputs {
                cur_clusters: &cur_clusters,
                level_verts: &level_verts,
                #[cfg(feature = "dag-uv")]
                uvs: level_uvs.as_deref(),
                #[cfg(feature = "asset-light")]
                light: level_light.as_ref().zip(light_source.as_ref()),
                pos_remap: &pos_remap,
                locked_canon: &locked_canon,
                open_canon: &open_canon,
                lattice: &lattice,
                cfg,
                workers,
                max_t,
                sheet,
            };
            results =
                simplify_level_groups(&groups_idx, &inp_shifted, false, Some((max_t / 4).max(1)));
            next_count = reduced_cluster_count(&groups_idx, &cur_clusters, &results);
        }
        let Some(next_total_clusters) = next_count else {
            break;
        };

        // Pack member clusters into bottom-up groups via dynamic work stealing and assemble
        // the next level's vertex/cluster arrays in deterministic group order.
        let prev_bu_len = bu_groups.len();
        let source = PageSource {
            vertices: &level_verts,
            #[cfg(feature = "dag-uv")]
            uvs: level_uvs.as_deref().map(|uvs| (uvs, packed_uvs)),
            #[cfg(feature = "asset-light")]
            light: level_light.as_ref(),
        };
        let pack_one = |g_idx: &[usize], res: &GroupSimplifyOut| -> BottomUpGroup {
            let mut g_sphere = cur_clusters[g_idx[0]].sphere;
            let mut max_child_err = 0.0_f32;
            let mut vw = Vec::with_capacity(g_idx.len() * 256);
            let mut lt = Vec::with_capacity(g_idx.len() * max_t);
            let mut packed = Vec::with_capacity(g_idx.len());
            #[cfg(feature = "asset-light")]
            let mut light = Vec::new();
            for &ci in g_idx {
                let c = &cur_clusters[ci];
                g_sphere = merge_spheres(g_sphere, c.sphere);
                if c.generating_group != INVALID_GROUP {
                    let cg = &bu_groups[c.generating_group as usize];
                    g_sphere = merge_spheres(g_sphere, cg.sphere);
                    max_child_err = max_child_err.max(cg.error);
                }
                let mut dc = pack_meshlet_attributes(
                    &source,
                    c,
                    &lattice,
                    cfg.quantize_vertices,
                    &mut vw,
                    &mut lt,
                    #[cfg(feature = "asset-light")]
                    &mut light,
                );
                dc.generating_group = c.generating_group;
                dc.lod_level = lod_level;
                packed.push(dc);
            }
            for oc in &res.clusters {
                g_sphere = merge_spheres(g_sphere, oc.sphere);
            }
            let g_err =
                (max_child_err * 1.02 + res.local_error + err_floor).max(max_child_err + err_floor);
            #[cfg(feature = "asset-light")]
            let g_err = (res.clusters.iter().flat_map(|c| &c.samples))
                .fold(g_err, |worst, sample| worst.max(sample.error));
            BottomUpGroup {
                sphere: g_sphere,
                error: g_err,
                lod_level,
                clusters: packed,
                vert_words: vw,
                local_tris: lt,
                #[cfg(feature = "asset-light")]
                light,
                is_root: false,
            }
        };

        let ng_level = groups_idx.len();
        let mut packed_level: Vec<BottomUpGroup> = Vec::with_capacity(ng_level);
        if workers <= 1 || ng_level < 16 {
            for (g_idx, res) in groups_idx.iter().zip(&results) {
                packed_level.push(pack_one(g_idx, res));
            }
        } else {
            let mut slots: Vec<Option<BottomUpGroup>> = Vec::with_capacity(ng_level);
            slots.resize_with(ng_level, || None);
            let slot_ptr = PackSlotPtr {
                ptr: slots.as_mut_ptr(),
                len: ng_level,
            };
            let cursor = AtomicUsize::new(0);
            let pack_ref = &pack_one;
            let groups_ref = &groups_idx;
            let results_ref = &results;
            crate::workers::parallel_workers(workers.min(ng_level), |_wid| {
                loop {
                    let gi = cursor.fetch_add(1, Ordering::Relaxed);
                    if gi >= ng_level {
                        break;
                    }
                    let bu = pack_ref(&groups_ref[gi], &results_ref[gi]);
                    // SAFETY: `gi < ng_level` and each slot is uniquely claimed via `fetch_add`.
                    unsafe {
                        slot_ptr.write_slot(gi, bu);
                    }
                }
            });
            packed_level.extend(slots.into_iter().flatten());
        }
        bu_groups.append(&mut packed_level);

        let vert_parts: Vec<&[Vertex]> = results.iter().map(|r| r.vertices.as_slice()).collect();
        #[cfg(feature = "dag-uv")]
        if level_uvs.is_some() {
            let parts: Vec<_> = results.iter().map(|r| r.uvs.as_slice()).collect();
            level_uvs = Some(std::borrow::Cow::Owned(crate::workers::parallel_concat(
                &parts, workers,
            )));
        }
        #[cfg(feature = "asset-light")]
        if let Some(level) = &mut level_light {
            let parts: Vec<_> = results.iter().map(|r| r.light.values.as_slice()).collect();
            level.values = crate::workers::parallel_concat(&parts, workers);
        }
        let next_verts = crate::workers::parallel_concat(&vert_parts, workers);
        let mut next_clusters = Vec::with_capacity(next_total_clusters);
        let mut v_base = 0u32;
        for (idx, res) in results.into_iter().enumerate() {
            let bu_gid = (prev_bu_len + idx) as u32;
            let vert_count = res.vertices.len() as u32;
            for mut oc in res.clusters {
                for t in &mut oc.tris {
                    t[0] += v_base;
                    t[1] += v_base;
                    t[2] += v_base;
                }
                oc.generating_group = bu_gid;
                next_clusters.push(oc);
            }
            v_base += vert_count;
        }

        level_verts = next_verts;
        cur_clusters = next_clusters;
        lod_level += 1;
        if lod_level >= 24 {
            break;
        }
    }

    // Pin the entire last valid cut. In particular never truncate an oversized
    // root to a u16 cluster count, even when the depth cap stops construction.
    let source = PageSource {
        vertices: &level_verts,
        #[cfg(feature = "dag-uv")]
        uvs: level_uvs.as_deref().map(|uvs| (uvs, packed_uvs)),
        #[cfg(feature = "asset-light")]
        light: level_light.as_ref(),
    };
    let terminal_pages = cur_clusters.len().div_ceil(group_limit);
    for page in cur_clusters.chunks(group_limit) {
        let mut vw = Vec::with_capacity(page.len() * 256);
        let mut lt = Vec::with_capacity(page.len() * max_t);
        let mut packed = Vec::with_capacity(page.len());
        #[cfg(feature = "asset-light")]
        let mut light = Vec::new();
        let mut r_sphere = page.first().map_or(
            BoundingSphere::new(bounds.center, bounds.half_size.length()),
            |c| c.sphere,
        );
        for c in page {
            r_sphere = merge_spheres(r_sphere, c.sphere);
            if c.generating_group != INVALID_GROUP {
                r_sphere = merge_spheres(r_sphere, bu_groups[c.generating_group as usize].sphere);
            }
            let mut dc = pack_meshlet_attributes(
                &source,
                c,
                &lattice,
                cfg.quantize_vertices,
                &mut vw,
                &mut lt,
                #[cfg(feature = "asset-light")]
                &mut light,
            );
            dc.generating_group = c.generating_group;
            dc.lod_level = lod_level;
            packed.push(dc);
        }
        bu_groups.push(BottomUpGroup {
            sphere: r_sphere,
            error: f32::MAX,
            lod_level,
            clusters: packed,
            vert_words: vw,
            local_tris: lt,
            #[cfg(feature = "asset-light")]
            light,
            is_root: true,
        });
    }

    // Group zero also supplies the whole-object sphere for cut budgeting.
    if terminal_pages > 1 {
        let start = bu_groups.len() - terminal_pages;
        let mut root = bu_groups[start].sphere;
        for page in &bu_groups[start + 1..] {
            root = merge_spheres(root, page.sphere);
        }
        if let Some(last) = bu_groups.last_mut() {
            last.sphere = root;
        }
    }
    // Coarse-to-fine with intra-level Morton sorting preserves the terminal
    // prefix and parent_gid < child_gid on every edge.
    let ng = bu_groups.len();
    let bu_spheres: Vec<BoundingSphere> = bu_groups.iter().map(|g| g.sphere).collect();
    let bu_levels: Vec<u16> = bu_groups.iter().map(|g| g.lod_level).collect();
    let (order, old_to_new) = morton_coarse_to_fine_order(&bu_spheres, &bu_levels, bounds);
    let remap_gid = |old: u32| -> u32 {
        if old == INVALID_GROUP {
            INVALID_GROUP
        } else {
            old_to_new[old as usize]
        }
    };

    let total_clusters: usize = bu_groups.iter().map(|g| g.clusters.len()).sum();
    let ordered: Vec<&BottomUpGroup> = order.iter().map(|&old| &bu_groups[old]).collect();
    let vert_parts: Vec<&[u32]> = ordered.iter().map(|g| g.vert_words.as_slice()).collect();
    let tri_parts: Vec<&[u32]> = ordered.iter().map(|g| g.local_tris.as_slice()).collect();
    let final_vw = crate::workers::parallel_concat(&vert_parts, workers);
    let final_lt = crate::workers::parallel_concat(&tri_parts, workers);
    let mut final_groups = Vec::with_capacity(ng);
    let mut final_clusters = Vec::with_capacity(total_clusters);
    // The shader treats >= 1e29 as always refining. Disable its group-zero
    // shortcut when there are additional terminal pages, while keeping the
    // cut-table logarithmic range finite.
    let mut max_child_error = if terminal_pages > 1 { 1e29_f32 } else { 0.0 };
    let (mut vw_base, mut lt_base) = (0u32, 0u32);

    for (new_gid, bu) in (0u32..).zip(&ordered) {
        let first_cluster = final_clusters.len() as u32;
        final_clusters.extend(bu.clusters.iter().map(|c| DagCluster {
            storage_group: new_gid,
            generating_group: remap_gid(c.generating_group),
            vert_word_offset: c.vert_word_offset + vw_base,
            tri_offset: c.tri_offset + lt_base,
            ..*c
        }));
        if !bu.is_root && bu.error < 1e29 {
            max_child_error = max_child_error.max(bu.error);
        }
        final_groups.push(DagGroup {
            sphere: bu.sphere,
            error: bu.error,
            lod_level: bu.lod_level,
            cluster_count: bu.clusters.len() as u16,
            first_cluster,
            vert_word_offset: vw_base,
            vert_word_count: bu.vert_words.len() as u32,
            tri_offset: lt_base,
            tri_count: bu.local_tris.len() as u32,
            parents: [INVALID_GROUP; 16],
            parent_count: 0,
        });
        vw_base += bu.vert_words.len() as u32;
        lt_base += bu.local_tris.len() as u32;
    }

    // Populate `parents: [u32; 16]` on every child group from all coarser clusters referencing it.
    for c in &final_clusters {
        let child = c.generating_group;
        let parent = c.storage_group;
        if child != INVALID_GROUP && (child as usize) < final_groups.len() {
            let cg = &mut final_groups[child as usize];
            let pc = cg.parent_count as usize;
            // At most DAG_GROUP_SIZE output clusters were admitted above.
            if !cg.parents[..pc].contains(&parent) {
                cg.parents[pc] = parent;
                cg.parent_count = (pc + 1) as u8;
            }
        }
    }

    let tiles = build_dag_tiles(&final_groups, &final_clusters);
    let mut dag = ClusterDag {
        lattice,
        clusters: final_clusters,
        groups: final_groups,
        tiles,
        vert_words: final_vw,
        local_tris: final_lt,
        max_child_error,
        max_lod: lod_level,
        leaf_clusters,
        leaf_triangles,
        cut_events: Vec::with_capacity(order.len()),
        cut_thresholds: [0.0; DAG_CUT_BUCKETS],
        cut_band_clusters: [[0; DAG_CUT_BUCKETS]; DAG_CUT_BUCKETS],
        cut_band_tris: [[0; DAG_CUT_BUCKETS]; DAG_CUT_BUCKETS],
    };
    dag.build_cut_table();
    let _ = simd::level();
    #[cfg(not(feature = "asset-light"))]
    let planes = Vec::new();
    #[cfg(feature = "asset-light")]
    let planes = {
        let count = light.map_or(0, |light| light.planes.len());
        let vertices = dag.light_vertices();
        let plane = |plane| {
            let mut values = Vec::with_capacity(vertices);
            for group in &ordered {
                values.extend(group.light.iter().skip(plane).step_by(count));
            }
            values
        };
        (0..count).map(plane).collect()
    };
    (reordered, flat_clusters, dag, planes)
}

#[cfg(feature = "dag-uv")]
/// Pair the wedges of both ends by their faces. A smooth surface may share normals across
/// charts, so normals cannot tell. Junctions of more than two wedges stay.
pub fn wedge_pairs(
    ws: &crate::dag::SimplifyWorkspace,
    u: usize,
    v: usize,
) -> Option<([[usize; 2]; 2], usize)> {
    let a = ws.wedge_next[u] as usize;
    let b = ws.wedge_next[v] as usize;
    if a == u && b == v {
        return Some(([[u, v]; 2], 1));
    }
    if a == u || b == v || ws.wedge_next[a] as usize != u || ws.wedge_next[b] as usize != v {
        return None;
    }
    let adjacent = |i: usize, j: usize| {
        ws.local_vtris[i]
            .iter()
            .any(|&t| ws.tri_alive[t as usize] && ws.tris[t as usize].contains(&(j as u32)))
    };
    let (x, y) = if adjacent(u, v) { (v, b) } else { (b, v) };
    let paired = adjacent(u, x) && adjacent(a, y) && !adjacent(u, y) && !adjacent(a, x);
    paired.then_some(([[u, x], [a, y]], 2))
}

/// Move the UVs of the vertices or of both sides of a seam to `p`. Rejects the whole
/// collapse if either chart would fold.
#[cfg(feature = "dag-uv")]
pub fn collapse_uv(
    ws: &mut crate::dag::SimplifyWorkspace,
    uvs: &mut [[f32; 2]],
    u: usize,
    v: usize,
    p: glam::Vec3,
) -> bool {
    ws.uv_targets = None;
    let Some((pairs, count)) = wedge_pairs(ws, u, v) else {
        return false;
    };
    let mut next = [[0.; 2]; 2];
    for (next, [from, to]) in next.iter_mut().zip(pairs).take(count) {
        let Some(uv) = collapsed_uv(ws, uvs, from, to, p) else {
            return false;
        };
        *next = uv;
    }
    for (next, [_, to]) in next.into_iter().zip(pairs).take(count) {
        uvs[to] = next;
    }
    ws.uv_targets = (count == 2).then(|| pairs.map(|[_, to]| to as u32));
    true
}

#[cfg(feature = "dag-uv")]
pub fn collapsed_uv(
    ws: &crate::dag::SimplifyWorkspace,
    uvs: &[[f32; 2]],
    u: usize,
    v: usize,
    p: glam::Vec3,
) -> Option<[f32; 2]> {
    use glam::Vec2;
    let edge = ws.local_pos[u] - ws.local_pos[v];
    let t = if ws.local_locked[v] {
        0.
    } else {
        ((p - ws.local_pos[v]).dot(edge) / edge.length_squared().max(1e-30)).clamp(0., 1.)
    };
    let next = Vec2::from(uvs[v]).lerp(uvs[u].into(), t);
    if !next.is_finite() {
        return None;
    }
    let area = |[a, b, c]: [Vec2; 3]| (b - a).perp_dot(c - a);
    for &tri in ws.local_vtris[u].iter().chain(&ws.local_vtris[v]) {
        let i = tri as usize;
        if !ws.tri_alive[i] {
            continue;
        }
        let corners = ws.tris[i].map(|k| k as usize);
        if corners.contains(&u) && corners.contains(&v) {
            continue;
        }
        let old = area(corners.map(|k| Vec2::from(uvs[k])));
        let new = area(corners.map(|k| {
            if k == u || k == v {
                next
            } else {
                uvs[k].into()
            }
        }));
        if old != 0. && old * new <= 0. {
            return None;
        }
    }
    Some(next.to_array())
}
