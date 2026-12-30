//! Lazy static voxel `PlanePatch` cache for high-poly architectural `SpatialWorld` meshes.
//!
//! Lazily queries static BVH geometry (`Triangle`, `Box`, `OrientedBox`, `Sphere`, `Capsule`)
//! once per visited voxel, merges adjacent coplanar planar faces into 4-wide SIMD SoA
//! [`PatchBlock4`]s with unclamped `top_y` wall-crest metadata, resolves dynamic colliders
//! (`world.dynamic`) live on every query so moving doors never go stale, and provides both
//! rounded-edge sphere resolution and wall-over-floor support queries at zero steady-state allocs.

pub mod contact;
pub mod faces;
pub mod simd;
pub mod types;

pub use contact::*;
pub use faces::*;
pub use types::*;

use crate::{Filter, Shape, SpatialWorld};
use glam::{Vec3, Vec3A};

pub use simd::{
    DynamicBlock4, ResolveAcc, SphereSweep, SupportBest, query_support_blocks,
    resolve_blocks_scalar, resolve_blocks_with_limit, visit_dynamic_blocks,
};

/// Reusable lazy static-voxel `PlanePatch` cache with open-addressed hashing and SIMD resolution.
///
/// It pays off on flat walls and floors cut into small triangles: their pieces merge, so a sphere
/// costs the same however fine the mesh is. Elsewhere ask [`SpatialWorld`] directly. Nanoseconds per
/// [`Self::resolve_sphere`] against a walk of the world, for spheres of 5 cm near a surface:
///
/// | Scene | Cache | World | Memory of the cache |
/// |---|---|---|---|
/// | Room, 4 cm triangles | 117 | 267 | 0.3 MB |
/// | Turned room, 4 cm triangles | 131 | 499 | 0.4 MB |
/// | Room, 10 cm triangles | 117 | 135 | 0.3 MB |
/// | Room, 1 m triangles | 118 | 62 | 0.3 MB |
/// | 80 boxes on a floor | 152 | 62 | 0.3 MB |
/// | Bumpy ground, 4 cm triangles | 416 | 427 | 15.5 MB |
///
/// The first visit of a voxel costs 2 to 70 us in the rooms and 150 us on the bumpy ground.
#[derive(Debug)]
pub struct PlanePatchCache {
    pub config: PlanePatchConfig,
    pub world_epoch: u64,
    pub filter_layers: u32,
    pub filter_ignore: Option<u32>,
    pub mask: usize,
    pub occupied_count: usize,
    pub keys: Vec<[i32; 3]>,
    /// One more than the [`VoxelLevel::index`] of the voxel in a slot, zero in an empty one.
    pub occupied: Vec<u8>,
    pub ranges: Vec<VoxelRange>,
    pub blocks: Vec<PatchBlock4>,
    pub extras: Vec<NonPlanarStatic>,
    /// Outlines and triangles of the patches that do not fill their boxes.
    pub extents: Extents,
    pub scratch: Vec<PlanePatch>,
    pub extra_scratch: Vec<NonPlanarStatic>,
    /// Preallocated 4-wide SIMD dynamic AABB blocks reused across batch/synced queries.
    pub dynamic_blocks: Vec<DynamicBlock4>,
}

impl Default for PlanePatchCache {
    fn default() -> Self {
        Self::new(PlanePatchConfig::default())
    }
}

impl PlanePatchCache {
    pub fn new(config: PlanePatchConfig) -> Self {
        let cap = 2048usize;
        Self {
            config,
            world_epoch: u64::MAX,
            filter_layers: 0,
            filter_ignore: None,
            mask: cap - 1,
            occupied_count: 0,
            keys: vec![[0; 3]; cap],
            occupied: vec![0; cap],
            ranges: vec![VoxelRange::default(); cap],
            blocks: Vec::with_capacity(4096),
            extras: Vec::with_capacity(256),
            scratch: Vec::with_capacity(
                config
                    .max_scratch_patches
                    .max(config.max_patches_per_voxel.max(1) * 2),
            ),
            extents: Extents::with_capacity(256),
            extra_scratch: Vec::with_capacity(16),
            dynamic_blocks: Vec::with_capacity(16),
        }
    }

    /// Evict static patches without discarding the dynamic packets of an ongoing batch.
    pub fn clear_static(&mut self) {
        self.occupied.fill(0);
        self.occupied_count = 0;
        self.blocks.clear();
        self.extras.clear();
    }

    pub fn clear(&mut self) {
        self.clear_static();
        self.dynamic_blocks.clear();
    }

    #[inline]
    pub fn voxel_coord(&self, p: Vec3) -> [i32; 3] {
        self.config.level(0.).coord(p)
    }

    #[inline]
    pub fn sync_world(&mut self, world: &SpatialWorld, filter: Filter) {
        if self.world_epoch != world.epoch
            || self.filter_layers != filter.layers
            || self.filter_ignore != filter.ignore
        {
            self.clear_static();
            self.world_epoch = world.epoch;
            self.filter_layers = filter.layers;
            self.filter_ignore = filter.ignore;
        }
    }

    pub fn grow_table(&mut self) {
        let new_cap = (self.keys.len() * 2).max(2048);
        let new_mask = new_cap - 1;
        let mut new_keys = vec![[0; 3]; new_cap];
        let mut new_occ = vec![0u8; new_cap];
        let mut new_ranges = vec![VoxelRange::default(); new_cap];
        for i in 0..self.keys.len() {
            if self.occupied[i] != 0 {
                let k = self.keys[i];
                let mut slot = voxel_hash(k, new_mask);
                while new_occ[slot] != 0 {
                    slot = (slot + 1) & new_mask;
                }
                new_keys[slot] = k;
                new_occ[slot] = self.occupied[i];
                new_ranges[slot] = self.ranges[i];
            }
        }
        self.keys = new_keys;
        self.occupied = new_occ;
        self.ranges = new_ranges;
        self.mask = new_mask;
    }

    #[inline]
    pub fn lookup(&self, key: [i32; 3]) -> Option<VoxelRange> {
        self.lookup_in(0, key)
    }

    #[inline]
    pub fn lookup_in(&self, level: u8, key: [i32; 3]) -> Option<VoxelRange> {
        let mut slot = voxel_hash(key, self.mask);
        loop {
            if self.occupied[slot] == 0 {
                return None;
            }
            if self.keys[slot] == key && self.occupied[slot] == level + 1 {
                return Some(self.ranges[slot]);
            }
            slot = (slot + 1) & self.mask;
        }
    }

    pub fn insert_voxel(&mut self, key: [i32; 3], range: VoxelRange) {
        self.insert_in(0, key, range);
    }

    pub fn insert_in(&mut self, level: u8, key: [i32; 3], range: VoxelRange) {
        if (self.occupied_count + 1) * 10 >= self.keys.len() * 7 {
            self.grow_table();
        }
        let mut slot = voxel_hash(key, self.mask);
        while self.occupied[slot] != 0 {
            if self.keys[slot] == key && self.occupied[slot] == level + 1 {
                self.ranges[slot] = range;
                return;
            }
            slot = (slot + 1) & self.mask;
        }
        self.keys[slot] = key;
        self.occupied[slot] = level + 1;
        self.ranges[slot] = range;
        self.occupied_count += 1;
    }

    /// Merge a candidate planar face into `scratch` if coplanar AND within `cfg.merge_gap`.
    /// Preserves conservative outer plane offset `patch.d.max(face.d)` and unclamped `top_y`.
    pub fn merge_face(scratch: &mut Vec<PlanePatch>, face: PlanePatch, cfg: &PlanePatchConfig) {
        Self::merge_face_linked(scratch, &mut [], face, cfg);
    }

    /// [`Self::merge_face`] that also chains the triangles of merged patches in `links`.
    pub fn merge_face_linked(
        scratch: &mut Vec<PlanePatch>,
        links: &mut [u32],
        face: PlanePatch,
        cfg: &PlanePatchConfig,
    ) {
        let gap = cfg.merge_gap.max(0.0);
        let touches = |a: &PlanePatch, b: &PlanePatch| -> bool {
            a.normal.dot(b.normal) >= cfg.normal_cos
                && (a.d - b.d).abs() <= cfg.plane_epsilon
                && a.min.x <= b.max.x + gap
                && b.min.x <= a.max.x + gap
                && a.min.y <= b.max.y + gap
                && b.min.y <= a.max.y + gap
                && a.min.z <= b.max.z + gap
                && b.min.z <= a.max.z + gap
        };
        let limit = cfg
            .max_scratch_patches
            .max(cfg.max_patches_per_voxel.max(1) * 2);
        let mut target = None;
        for (idx, patch) in scratch.iter_mut().take(limit).enumerate() {
            if touches(patch, &face) {
                patch.fold(face, links);
                target = Some(idx);
                break;
            }
        }
        let Some(mut idx) = target else {
            scratch.push(face);
            return;
        };
        // Transitively merge any sibling patch now touching the expanded AABB (order-independent).
        let mut merged_any = true;
        while merged_any {
            merged_any = false;
            let mut j = 0;
            while j < scratch.len().min(limit) {
                if j != idx && touches(&scratch[idx], &scratch[j]) {
                    let other = scratch.swap_remove(j);
                    if idx == scratch.len() {
                        idx = j;
                    }
                    scratch[idx].fold(other, links);
                    merged_any = true;
                } else {
                    j += 1;
                }
            }
        }
    }

    /// Reduce `scratch` to `cap` patches without losing a face: the largest quarter stays as it is,
    /// the others join their neighbours.
    pub fn bundle(scratch: &mut Vec<PlanePatch>, links: &mut [u32], cap: usize) {
        let single = cap / 4;
        if scratch.len() <= cap.max(1) {
            return;
        }
        scratch.select_nth_unstable_by(single, |a, b| b.area.total_cmp(&a.area));
        let (_, rest) = scratch.split_at_mut(single);
        let lo = rest.iter().fold(Vec3::INFINITY, |lo, p| lo.min(p.min));
        let hi = rest.iter().fold(Vec3::NEG_INFINITY, |hi, p| hi.max(p.max));
        let scale = Vec3::splat(3.5) / (hi - lo).max(Vec3::splat(1e-6));
        // Along a Morton curve through 8 x 8 x 8 cells.
        rest.sort_unstable_by_key(|p| {
            let at = ((p.min + p.max - lo * 2.) * scale)
                .to_array()
                .map(|c| c as u32);
            (0..3).rev().fold(0, |key, bit| {
                at.iter().fold(key, |key, c| key << 1 | (c >> bit) & 1)
            })
        });
        let bundles = cap - single;
        let each = rest.len().div_ceil(bundles.max(1));
        let mut at = single;
        for from in (single..scratch.len()).step_by(each) {
            let mut bundle = scratch[from];
            for patch in scratch.iter().take(from + each).skip(from + 1) {
                bundle.fold(*patch, links);
            }
            scratch[at] = bundle;
            at += 1;
        }
        scratch.truncate(at);
    }

    /// Ensure `key` is populated in the cache and return its packed block & non-planar ranges.
    pub fn ensure_voxel(
        &mut self,
        world: &SpatialWorld,
        filter: Filter,
        key: [i32; 3],
    ) -> VoxelRange {
        self.ensure_in(self.config.level(0.), world, filter, key)
    }

    /// [`Self::ensure_voxel`] of any level, with a key from [`VoxelLevel::coord`].
    pub fn ensure_in(
        &mut self,
        level: VoxelLevel,
        world: &SpatialWorld,
        filter: Filter,
        key: [i32; 3],
    ) -> VoxelRange {
        self.sync_world(world, filter);
        if let Some(range) = self.lookup_in(level.index, key) {
            return range;
        }
        if self.occupied_count >= self.config.max_voxels.max(16)
            || self.blocks.len() >= self.config.max_cached_blocks.max(64)
            || self.extents.len() >= self.config.max_cached_blocks.max(64)
        {
            self.clear_static();
        }
        let VoxelLevel { cell, pad, .. } = level;
        let lo = Vec3::new(
            key[0] as f32 * cell,
            key[1] as f32 * cell,
            key[2] as f32 * cell,
        ) - Vec3::splat(pad);
        let hi = lo + Vec3::splat(cell + 2. * pad);

        self.scratch.clear();
        self.extra_scratch.clear();
        self.extents.gathered.clear();
        self.extents.links.clear();
        let cfg = self.config;
        if !world.nodes.is_empty() {
            world.traverse(0, lo, hi, filter, &mut |c| match c.shape {
                Shape::Triangle([a, b, c_pt]) => {
                    let cross = (b - a).cross(c_pt - a);
                    let len = cross.length();
                    if len <= 1e-10 || !len.is_finite() {
                        return;
                    }
                    let normal = cross / len;
                    let d = normal.dot(a);
                    let top_y = a.y.max(b.y).max(c_pt.y);
                    let tmin = a.min(b).min(c_pt).max(lo);
                    let tmax = a.max(b).max(c_pt).min(hi);
                    if tmin.x > tmax.x || tmin.y > tmax.y || tmin.z > tmax.z {
                        return;
                    }
                    let faces = PatchFace::gather(
                        &mut self.extents.gathered,
                        &mut self.extents.links,
                        &[PatchFace {
                            corners: [a, b, c_pt],
                            normal,
                        }],
                    );
                    Self::merge_face_linked(
                        &mut self.scratch,
                        &mut self.extents.links,
                        PlanePatch {
                            normal,
                            d,
                            min: tmin,
                            max: tmax,
                            area: len * 0.5,
                            top_y,
                            faces,
                        },
                        &cfg,
                    );
                }
                Shape::Box(b) => {
                    let bmin = b.center - b.half;
                    let bmax = b.center + b.half;
                    let top_y = bmax.y;
                    let faces = [
                        (Vec3::X, bmax.x, Vec3::new(bmax.x, bmin.y, bmin.z), bmax),
                        (
                            Vec3::NEG_X,
                            -bmin.x,
                            bmin,
                            Vec3::new(bmin.x, bmax.y, bmax.z),
                        ),
                        (Vec3::Y, bmax.y, Vec3::new(bmin.x, bmax.y, bmin.z), bmax),
                        (
                            Vec3::NEG_Y,
                            -bmin.y,
                            bmin,
                            Vec3::new(bmax.x, bmin.y, bmax.z),
                        ),
                        (Vec3::Z, bmax.z, Vec3::new(bmin.x, bmin.y, bmax.z), bmax),
                        (
                            Vec3::NEG_Z,
                            -bmin.z,
                            bmin,
                            Vec3::new(bmax.x, bmax.y, bmin.z),
                        ),
                    ];
                    for (normal, d, fmin, fmax) in faces {
                        let cmin = fmin.max(lo);
                        let cmax = fmax.min(hi);
                        if cmin.x <= cmax.x && cmin.y <= cmax.y && cmin.z <= cmax.z {
                            let ext = cmax - cmin;
                            let area = ext.x * ext.y + ext.y * ext.z + ext.z * ext.x;
                            let side = (fmax - fmin) * 0.5;
                            let u = Vec3::from_array(
                                [[0., side.y, 0.], [0., 0., side.z], [side.x, 0., 0.]]
                                    [normal.abs().max_position()],
                            );
                            let faces = PatchFace::gather(
                                &mut self.extents.gathered,
                                &mut self.extents.links,
                                &PatchFace::quad((fmin + fmax) * 0.5, normal, u, side - u),
                            );
                            Self::merge_face_linked(
                                &mut self.scratch,
                                &mut self.extents.links,
                                PlanePatch {
                                    normal,
                                    d,
                                    min: cmin,
                                    max: cmax,
                                    area: area.max(1e-4),
                                    top_y,
                                    faces,
                                },
                                &cfg,
                            );
                        }
                    }
                }
                Shape::OrientedBox(obb) => {
                    if !obb.valid() {
                        return;
                    }
                    let q = obb.rotation.normalize();
                    let axes = [q * Vec3::X, q * Vec3::Y, q * Vec3::Z];
                    let half = obb.half.to_array();
                    let obb_top_y = obb.center.y
                        + axes[0].y.abs() * half[0]
                        + axes[1].y.abs() * half[1]
                        + axes[2].y.abs() * half[2];
                    for axis in 0..3 {
                        let u = axes[(axis + 1) % 3] * half[(axis + 1) % 3];
                        let v = axes[(axis + 2) % 3] * half[(axis + 2) % 3];
                        let extent = u.abs() + v.abs();
                        let area = (4.0 * half[(axis + 1) % 3] * half[(axis + 2) % 3]).max(1e-4);
                        for sign in [-1.0f32, 1.0f32] {
                            let normal = axes[axis] * sign;
                            let fc = obb.center + normal * half[axis];
                            let fmin = (fc - extent).max(lo);
                            let fmax = (fc + extent).min(hi);
                            if fmin.x <= fmax.x && fmin.y <= fmax.y && fmin.z <= fmax.z {
                                let faces = PatchFace::gather(
                                    &mut self.extents.gathered,
                                    &mut self.extents.links,
                                    &PatchFace::quad(fc, normal, u, v),
                                );
                                Self::merge_face_linked(
                                    &mut self.scratch,
                                    &mut self.extents.links,
                                    PlanePatch {
                                        normal,
                                        d: normal.dot(fc),
                                        min: fmin,
                                        max: fmax,
                                        area,
                                        top_y: obb_top_y,
                                        faces,
                                    },
                                    &cfg,
                                );
                            }
                        }
                    }
                }
                Shape::Sphere(s) => {
                    self.extra_scratch.push(NonPlanarStatic {
                        shape: Shape::Sphere(s),
                        top_y: s.center.y + s.radius,
                    });
                }
                Shape::Capsule(cap) => {
                    self.extra_scratch.push(NonPlanarStatic {
                        shape: Shape::Capsule(cap),
                        top_y: cap.center.y + cap.half_segment + cap.radius,
                    });
                }
                Shape::OrientedCapsule(cap) => {
                    self.extra_scratch.push(NonPlanarStatic {
                        shape: Shape::OrientedCapsule(cap),
                        top_y: cap.a.y.max(cap.b.y) + cap.radius,
                    });
                }
            });
        }

        let cap = cfg.max_patches_per_voxel.max(1);
        Self::bundle(&mut self.scratch, &mut self.extents.links, cap);

        let start = self.blocks.len() as u32;
        for chunk in self.scratch.chunks(4) {
            let mut blk = PatchBlock4 {
                active_mask: (1u32 << chunk.len()) - 1,
                ..Default::default()
            };
            for (k, pa) in chunk.iter().enumerate() {
                let mut pa = *pa;
                (blk.extent_start[k], blk.extent_count[k]) =
                    match self.extents.measure(&mut pa, cell) {
                        Extent::Box => (0, 0),
                        Extent::Outline(start, count) | Extent::Triangles(start, count) => {
                            (start, count)
                        }
                    };
                blk.open_sides[k] = (pa.min.cmple(lo).bitmask() as u8 * OPEN_MIN)
                    | (pa.max.cmpge(hi).bitmask() as u8 * OPEN_MAX);
                blk.min_x[k] = pa.min.x;
                blk.max_x[k] = pa.max.x;
                blk.min_y[k] = pa.min.y;
                blk.max_y[k] = pa.max.y;
                blk.min_z[k] = pa.min.z;
                blk.max_z[k] = pa.max.z;
                blk.nx[k] = pa.normal.x;
                blk.ny[k] = pa.normal.y;
                blk.nz[k] = pa.normal.z;
                blk.d[k] = pa.d;
                blk.top_y[k] = pa.top_y;
            }
            self.blocks.push(blk);
        }
        let count = self.blocks.len() as u32 - start;
        let extra_start = self.extras.len() as u32;
        self.extras.extend_from_slice(&self.extra_scratch);
        let extra_count = self.extras.len() as u32 - extra_start;
        let range = VoxelRange {
            start,
            count,
            extra_start,
            extra_count,
        };
        self.insert_in(level.index, key, range);
        range
    }

    /// The patches of one voxel, ready to resolve `sphere`.
    #[inline]
    pub fn sweep(&self, range: VoxelRange, sphere: SphereSweep) -> PatchSweep<'_> {
        let start = range.start as usize;
        PatchSweep::new(
            &self.blocks[start..start + range.count as usize],
            &self.extents,
            sphere,
        )
    }

    /// Resolve a sphere against cached static patches, non-planar statics, and live `world.dynamic`
    /// colliders (with fast rotation-free broadphase reject).
    #[inline]
    pub fn resolve_sphere(
        &mut self,
        world: &SpatialWorld,
        filter: Filter,
        old_p: Vec3,
        p: Vec3,
        radius: f32,
    ) -> PatchResolve {
        self.resolve_sphere_core(world, filter, [old_p, p], radius, false)
    }

    /// Resolve a sphere using static voxel blocks plus pre-synced 4-wide SIMD [`Self::dynamic_blocks`].
    #[inline]
    pub fn resolve_sphere_synced(
        &mut self,
        world: &SpatialWorld,
        filter: Filter,
        old_p: Vec3,
        p: Vec3,
        radius: f32,
    ) -> PatchResolve {
        self.resolve_sphere_core(world, filter, [old_p, p], radius, true)
    }

    #[inline]
    pub fn resolve_sphere_core(
        &mut self,
        world: &SpatialWorld,
        filter: Filter,
        [old_p, p]: [Vec3; 2],
        radius: f32,
        use_synced_dynamic: bool,
    ) -> PatchResolve {
        if radius <= 0. || !radius.is_finite() || !p.is_finite() || !old_p.is_finite() {
            return PatchResolve {
                position: p,
                normal: None,
                hits: 0,
            };
        }
        let level = self.config.level(radius);
        let neg_tol = -radius * self.config.backside_tolerance_factor;
        let max_back_pen = self.config.max_back_pen.max(0.);
        let key = level.coord(p);
        let range = self.ensure_in(level, world, filter, key);
        let sphere = SphereSweep {
            old_p,
            radius,
            neg_tol,
            max_back_pen,
        };
        let mut res = if range.count > 0 {
            self.sweep(range, sphere).resolve(p)
        } else {
            PatchResolve {
                position: p,
                normal: None,
                hits: 0,
            }
        };
        let mut normal_sum = res.normal.unwrap_or(Vec3::ZERO) * res.hits as f32;
        if range.extra_count > 0 {
            let es = range.extra_start as usize;
            let ee = es + range.extra_count as usize;
            for np in &self.extras[es..ee] {
                if shape_within_sphere_bound(res.position, radius, np.shape)
                    && let Some((contact, _)) = sphere_contact_shape(res.position, radius, np.shape)
                    && contact.depth > 0.0
                {
                    res.position += contact.normal * contact.depth;
                    normal_sum += contact.normal;
                    res.hits += 1;
                }
            }
        }
        // Whatever the sphere went through within the padding of its voxel is already resolved.
        let step = (p - old_p).abs().max_element() - neg_tol;
        let old_key = level.coord(old_p);
        if old_key != key && step > level.pad {
            let old_range = self.ensure_in(level, world, filter, old_key);
            if old_range.count > 0 {
                let r2 = self.sweep(old_range, sphere).resolve(res.position);
                if r2.hits > 0 {
                    res.position = r2.position;
                    res.hits += r2.hits;
                    normal_sum += r2.normal.unwrap_or(Vec3::ZERO) * r2.hits as f32;
                }
            }
        }
        if use_synced_dynamic {
            visit_dynamic_blocks(&self.dynamic_blocks, res.position, radius, |di| {
                if let Some(c) = world.dynamic.get(di)
                    && let Some((contact, _)) = sphere_contact_shape(res.position, radius, c.shape)
                    && contact.depth > 0.0
                {
                    res.position += contact.normal * contact.depth;
                    normal_sum += contact.normal;
                    res.hits += 1;
                }
            });
        } else {
            for c in &world.dynamic {
                if !filter.accepts(c) || !shape_within_sphere_bound(res.position, radius, c.shape) {
                    continue;
                }
                if let Some((contact, _)) = sphere_contact_shape(res.position, radius, c.shape)
                    && contact.depth > 0.0
                {
                    res.position += contact.normal * contact.depth;
                    normal_sum += contact.normal;
                    res.hits += 1;
                }
            }
        }
        res.normal = (res.hits > 0).then(|| normal_sum.normalize_or(Vec3::Y));
        res
    }

    /// Build 4-wide SIMD [`DynamicBlock4`] AABB packets for all accepted `world.dynamic` colliders
    /// overlapping `[bmin, bmax]` (zero steady-state allocations).
    pub fn pack_dynamic_blocks(
        &mut self,
        world: &SpatialWorld,
        filter: Filter,
        bmin: Vec3,
        bmax: Vec3,
    ) {
        // Bind the epoch and filter before packing. The first static lookup must not
        // invalidate the packets just prepared for this batch.
        self.sync_world(world, filter);
        self.dynamic_blocks.clear();
        if world.dynamic.is_empty() {
            return;
        }
        let mut cur = DynamicBlock4::default();
        let mut lane = 0usize;
        for (idx, c) in world.dynamic.iter().enumerate() {
            if !filter.accepts(c) {
                continue;
            }
            let cb = c.shape.bounds();
            let mn = cb.center - cb.half;
            let mx = cb.center + cb.half;
            if mx.x < bmin.x
                || mn.x > bmax.x
                || mx.y < bmin.y
                || mn.y > bmax.y
                || mx.z < bmin.z
                || mn.z > bmax.z
            {
                continue;
            }
            cur.min_x[lane] = mn.x;
            cur.max_x[lane] = mx.x;
            cur.min_y[lane] = mn.y;
            cur.max_y[lane] = mx.y;
            cur.min_z[lane] = mn.z;
            cur.max_z[lane] = mx.z;
            cur.indices[lane] = idx as u32;
            cur.active_mask |= 1 << lane;
            lane += 1;
            if lane == 4 {
                self.dynamic_blocks.push(cur);
                cur = DynamicBlock4::default();
                lane = 0;
            }
        }
        if lane > 0 {
            self.dynamic_blocks.push(cur);
        }
    }

    /// Refresh [`Self::dynamic_blocks`] for all accepted `world.dynamic` colliders once per substep.
    pub fn sync_dynamic(&mut self, world: &SpatialWorld, filter: Filter) {
        self.pack_dynamic_blocks(
            world,
            filter,
            Vec3::splat(f32::NEG_INFINITY),
            Vec3::splat(f32::INFINITY),
        );
    }

    /// Non-pushing support query returning `(normal, rise)` with wall-over-floor priority.
    #[inline]
    pub fn support_for_sphere(
        &mut self,
        world: &SpatialWorld,
        filter: Filter,
        p: Vec3A,
        skin: f32,
        wall_normal_y: f32,
    ) -> Option<(Vec3A, f32)> {
        self.support_for_probe(
            world,
            filter,
            SupportProbe {
                p,
                skin,
                wall_normal_y,
                min_wall_rise: self.config.min_wall_rise,
            },
            false,
        )
    }

    /// Variant of [`Self::support_for_sphere`] with an explicit `min_wall_rise` override.
    #[inline]
    pub fn support_for_sphere_with_rise(
        &mut self,
        world: &SpatialWorld,
        filter: Filter,
        p: Vec3A,
        skin: f32,
        wall_normal_y: f32,
        min_wall_rise: f32,
    ) -> Option<(Vec3A, f32)> {
        self.support_for_probe(
            world,
            filter,
            SupportProbe {
                p,
                skin,
                wall_normal_y,
                min_wall_rise,
            },
            false,
        )
    }

    /// Support query using pre-synced SIMD [`Self::dynamic_blocks`] from [`Self::sync_dynamic`].
    #[inline]
    pub fn support_for_sphere_synced(
        &mut self,
        world: &SpatialWorld,
        filter: Filter,
        p: Vec3A,
        skin: f32,
        wall_normal_y: f32,
    ) -> Option<(Vec3A, f32)> {
        self.support_for_probe(
            world,
            filter,
            SupportProbe {
                p,
                skin,
                wall_normal_y,
                min_wall_rise: self.config.min_wall_rise,
            },
            true,
        )
    }

    #[inline]
    pub fn support_for_probe(
        &mut self,
        world: &SpatialWorld,
        filter: Filter,
        probe: SupportProbe,
        use_synced_dynamic: bool,
    ) -> Option<(Vec3A, f32)> {
        let SupportProbe {
            p,
            skin,
            wall_normal_y,
            min_wall_rise,
        } = probe;
        if skin <= 0. || !skin.is_finite() || !p.is_finite() {
            return None;
        }
        let p3 = Vec3::from(p);
        let level = self.config.level(skin);
        let range = self.ensure_in(level, world, filter, level.coord(p3));
        let mut best = SupportBest::with_min_wall_rise(min_wall_rise);
        if range.count > 0 {
            let sphere = SphereSweep {
                old_p: p3,
                radius: skin,
                neg_tol: -skin,
                max_back_pen: skin,
            };
            self.sweep(range, sphere)
                .support_blocks(p3, skin, wall_normal_y, &mut best);
        }
        if range.extra_count > 0 {
            let es = range.extra_start as usize;
            let ee = es + range.extra_count as usize;
            for np in &self.extras[es..ee] {
                if shape_within_sphere_bound(p3, skin, np.shape)
                    && let Some((contact, top_y)) = sphere_contact_shape(p3, skin, np.shape)
                {
                    let dist = (skin - contact.depth).max(0.0);
                    best.consider(contact.normal, dist * dist, top_y, p3.y, wall_normal_y);
                }
            }
        }
        if use_synced_dynamic {
            visit_dynamic_blocks(&self.dynamic_blocks, p3, skin, |di| {
                if let Some(c) = world.dynamic.get(di)
                    && let Some((contact, top_y)) = sphere_contact_shape(p3, skin, c.shape)
                {
                    let dist = (skin - contact.depth).max(0.0);
                    best.consider(contact.normal, dist * dist, top_y, p3.y, wall_normal_y);
                }
            });
        } else {
            for c in &world.dynamic {
                if !filter.accepts(c) || !shape_within_sphere_bound(p3, skin, c.shape) {
                    continue;
                }
                if let Some((contact, top_y)) = sphere_contact_shape(p3, skin, c.shape) {
                    let dist = (skin - contact.depth).max(0.0);
                    best.consider(contact.normal, dist * dist, top_y, p3.y, wall_normal_y);
                }
            }
        }
        best.finish()
    }

    /// Batch-resolve a swarm of `Vec3A` spheres (`previous[i]` -> `points[i]`) in place,
    /// pre-filtering `world.dynamic` once against the slice AABB into 4-wide SIMD [`DynamicBlock4`]s.
    pub fn resolve_spheres_a(
        &mut self,
        world: &SpatialWorld,
        filter: Filter,
        previous: &[Vec3A],
        points: &mut [Vec3A],
        radii: &[f32],
        mut supports: Option<&mut [Option<Vec3A>]>,
    ) -> usize {
        let n = points.len().min(previous.len());
        if n == 0 {
            return 0;
        }
        self.sync_world(world, filter);
        if !world.dynamic.is_empty() {
            let mut bmin = Vec3A::splat(f32::INFINITY);
            let mut bmax = Vec3A::splat(f32::NEG_INFINITY);
            let mut max_r = 0.0_f32;
            for (i, &pt) in points[..n].iter().enumerate() {
                bmin = bmin.min(pt);
                bmax = bmax.max(pt);
                let r = radii
                    .get(i)
                    .copied()
                    .or_else(|| radii.first().copied())
                    .unwrap_or(0.);
                if r.is_finite() {
                    max_r = max_r.max(r);
                }
            }
            let pad = Vec3::splat(2.0 * max_r + self.config.max_back_pen.max(0.));
            self.pack_dynamic_blocks(
                world,
                filter,
                Vec3::from(bmin) - pad,
                Vec3::from(bmax) + pad,
            );
        } else {
            self.dynamic_blocks.clear();
        }
        let mut total_hits = 0usize;
        for i in 0..n {
            let r = radii
                .get(i)
                .copied()
                .or_else(|| radii.first().copied())
                .unwrap_or(0.);
            let res = self.resolve_sphere_core(
                world,
                filter,
                [Vec3::from(previous[i]), Vec3::from(points[i])],
                r,
                true,
            );
            points[i] = Vec3A::from(res.position);
            if res.hits > 0 {
                total_hits += 1;
            }
            if let Some(ref mut sup) = supports
                && i < sup.len()
            {
                sup[i] = res.normal.map(Vec3A::from);
            }
        }
        total_hits
    }

    /// Batch wall-over-floor support query over `points[..n]` using one SIMD-prefiltered pass
    /// over `world.dynamic`, writing results into `out[..n]`.
    pub fn support_for_spheres_a(
        &mut self,
        world: &SpatialWorld,
        filter: Filter,
        points: &[Vec3A],
        skin: f32,
        wall_normal_y: f32,
        out: &mut [Option<(Vec3A, f32)>],
    ) {
        let n = points.len().min(out.len());
        if n == 0 {
            return;
        }
        self.sync_world(world, filter);
        if !world.dynamic.is_empty() && skin > 0. && skin.is_finite() {
            let mut bmin = Vec3A::splat(f32::INFINITY);
            let mut bmax = Vec3A::splat(f32::NEG_INFINITY);
            for &pt in &points[..n] {
                if pt.is_finite() {
                    bmin = bmin.min(pt);
                    bmax = bmax.max(pt);
                }
            }
            let pad = Vec3::splat(skin);
            self.pack_dynamic_blocks(
                world,
                filter,
                Vec3::from(bmin) - pad,
                Vec3::from(bmax) + pad,
            );
        } else {
            self.dynamic_blocks.clear();
        }
        let min_wall_rise = self.config.min_wall_rise;
        for i in 0..n {
            out[i] = self.support_for_probe(
                world,
                filter,
                SupportProbe {
                    p: points[i],
                    skin,
                    wall_normal_y,
                    min_wall_rise,
                },
                true,
            );
        }
    }
}

/// Backward-compatible wrapper around [`resolve_blocks_with_limit`] with default `max_back_pen = 0.25`.
#[inline]
pub fn resolve_blocks(
    blocks: &[PatchBlock4],
    old_p: Vec3,
    p: Vec3,
    r: f32,
    neg_tol: f32,
) -> PatchResolve {
    resolve_blocks_with_limit(blocks, old_p, p, r, neg_tol, 0.25)
}
