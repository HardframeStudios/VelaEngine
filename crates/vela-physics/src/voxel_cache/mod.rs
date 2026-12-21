//! Lazy static voxel `PlanePatch` cache for high-poly architectural `SpatialWorld` meshes.
//!
//! Lazily queries static BVH geometry (`Triangle`, `Box`, `OrientedBox`, `Sphere`, `Capsule`)
//! once per visited voxel, merges adjacent coplanar planar faces into 4-wide SIMD SoA
//! [`PatchBlock4`]s with unclamped `top_y` wall-crest metadata, resolves dynamic colliders
//! (`world.dynamic`) live on every query so moving doors never go stale, and provides both
//! rounded-edge sphere resolution and wall-over-floor support queries at zero steady-state allocs.

pub mod simd;

use crate::{Contact, Filter, Shape, SpatialWorld, Sphere};
use glam::{Vec3, Vec3A};

pub use simd::{
    SupportBest, query_support_blocks, resolve_blocks_scalar, resolve_blocks_with_limit,
};

/// Tunable parameters for [`PlanePatchCache`].
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct PlanePatchConfig {
    /// Edge length of each cubic cache voxel, in world units.
    pub cell_size: f32,
    /// Query padding around each voxel so border spheres see adjacent-edge planes.
    pub query_pad: f32,
    /// Minimum normal dot product required to merge two coplanar triangles into one patch.
    pub normal_cos: f32,
    /// Maximum plane-offset difference (world units) for merging coplanar triangles.
    pub plane_epsilon: f32,
    /// Maximum AABB gap (world units) allowed when merging coplanar faces (prevents bridging doorways).
    pub merge_gap: f32,
    /// Cap on merged patches retained per voxel (sorted by surface area / contact relevance).
    pub max_patches_per_voxel: usize,
    /// Back-side tolerance as a fraction of sphere radius (`d_old >= -radius * factor`).
    pub backside_tolerance_factor: f32,
    /// Maximum behind-plane penetration (`d_now >= -max_back_pen`) allowed for one-sided recovery.
    pub max_back_pen: f32,
    /// Soft cap on cached voxels before resetting table storage to bound memory.
    pub max_voxels: usize,
    /// Hard cap on total cached [`PatchBlock4`] entries (`blocks.len()`) before resetting storage.
    pub max_cached_blocks: usize,
}

impl Default for PlanePatchConfig {
    fn default() -> Self {
        Self {
            cell_size: 0.32,
            query_pad: 0.08,
            normal_cos: 0.985,
            plane_epsilon: 0.015,
            merge_gap: 0.02,
            max_patches_per_voxel: 32,
            backside_tolerance_factor: 0.5,
            max_back_pen: 0.25,
            max_voxels: 65_536,
            max_cached_blocks: 131_072,
        }
    }
}

/// Compact one-sided planar collision patch merged from coplanar static faces.
#[derive(Clone, Copy, Debug)]
pub struct PlanePatch {
    pub normal: Vec3,
    pub d: f32,
    pub min: Vec3,
    pub max: Vec3,
    pub area: f32,
    /// Unclamped top Y coordinate of the source geometry before voxel clipping (for wall crest rise).
    pub top_y: f32,
}

/// Four [`PlanePatch`]es laid out in 16-byte-aligned SoA form for SIMD AABB & plane early-reject.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(16))]
pub struct PatchBlock4 {
    pub min_x: [f32; 4],
    pub max_x: [f32; 4],
    pub min_y: [f32; 4],
    pub max_y: [f32; 4],
    pub min_z: [f32; 4],
    pub max_z: [f32; 4],
    pub nx: [f32; 4],
    pub ny: [f32; 4],
    pub nz: [f32; 4],
    pub d: [f32; 4],
    pub top_y: [f32; 4],
    pub active_mask: u32,
}

impl Default for PatchBlock4 {
    fn default() -> Self {
        Self {
            min_x: [f32::INFINITY; 4],
            max_x: [f32::NEG_INFINITY; 4],
            min_y: [f32::INFINITY; 4],
            max_y: [f32::NEG_INFINITY; 4],
            min_z: [f32::INFINITY; 4],
            max_z: [f32::NEG_INFINITY; 4],
            nx: [0.; 4],
            ny: [0.; 4],
            nz: [0.; 4],
            d: [0.; 4],
            top_y: [f32::NEG_INFINITY; 4],
            active_mask: 0,
        }
    }
}

/// Cached non-planar static collider (`Sphere` / `Capsule`) overlapping a voxel.
#[derive(Clone, Copy, Debug)]
pub struct NonPlanarStatic {
    pub shape: Shape,
    pub top_y: f32,
}

/// Slice range inside [`PlanePatchCache::blocks`] and [`PlanePatchCache::extras`] for one voxel.
#[derive(Clone, Copy, Debug, Default)]
pub struct VoxelRange {
    pub start: u32,
    pub count: u32,
    pub extra_start: u32,
    pub extra_count: u32,
}

/// Result of resolving a sphere against a [`PlanePatchCache`] voxel (plus live dynamic colliders).
#[derive(Clone, Copy, Debug)]
pub struct PatchResolve {
    pub position: Vec3,
    /// Accumulated normalized contact normal across all active patches/colliders (if any hit).
    pub normal: Option<Vec3>,
    /// Number of patches/colliders that pushed the sphere.
    pub hits: u32,
}

#[inline]
pub fn voxel_hash(key: [i32; 3], mask: usize) -> usize {
    let h = (key[0] as u32).wrapping_mul(73_856_093)
        ^ (key[1] as u32).wrapping_mul(19_349_663)
        ^ (key[2] as u32).wrapping_mul(83_492_791);
    let mixed = h ^ (h >> 16);
    (mixed as usize) & mask
}

/// Evaluate exact sphere contact against any [`Shape`] (used for non-planar static & live dynamic colliders).
#[inline]
pub fn sphere_contact_shape(p: Vec3, radius: f32, shape: Shape) -> Option<(Contact, f32)> {
    let sp = Sphere { center: p, radius };
    match shape {
        Shape::Box(b) => sp.contact_box(b).map(|c| (c, b.center.y + b.half.y)),
        Shape::OrientedBox(obb) => {
            let contact = sp.contact_oriented_box(obb)?;
            let q = obb.rotation.normalize();
            let ax = q * Vec3::X * obb.half.x;
            let ay = q * Vec3::Y * obb.half.y;
            let az = q * Vec3::Z * obb.half.z;
            let top_y = obb.center.y + ax.y.abs() + ay.y.abs() + az.y.abs();
            Some((contact, top_y))
        }
        Shape::Sphere(s) => sp.contact(s).map(|c| (c, s.center.y + s.radius)),
        Shape::Capsule(cap) => {
            let cy = p.y.clamp(
                cap.center.y - cap.half_segment,
                cap.center.y + cap.half_segment,
            );
            let clamped = Sphere {
                center: Vec3::new(cap.center.x, cy, cap.center.z),
                radius: cap.radius,
            };
            sp.contact(clamped)
                .map(|c| (c, cap.center.y + cap.half_segment + cap.radius))
        }
        Shape::Triangle(tri) => sp
            .contact_triangle(tri)
            .map(|c| (c, tri[0].y.max(tri[1].y).max(tri[2].y))),
    }
}

/// Reusable lazy static-voxel `PlanePatch` cache with open-addressed hashing and SIMD resolution.
#[derive(Debug)]
pub struct PlanePatchCache {
    pub config: PlanePatchConfig,
    pub world_epoch: u64,
    pub filter_layers: u32,
    pub filter_ignore: Option<u32>,
    pub mask: usize,
    pub occupied_count: usize,
    pub keys: Vec<[i32; 3]>,
    pub occupied: Vec<u8>,
    pub ranges: Vec<VoxelRange>,
    pub blocks: Vec<PatchBlock4>,
    pub extras: Vec<NonPlanarStatic>,
    pub scratch: Vec<PlanePatch>,
    pub extra_scratch: Vec<NonPlanarStatic>,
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
            scratch: Vec::with_capacity(64),
            extra_scratch: Vec::with_capacity(16),
        }
    }

    pub fn clear(&mut self) {
        self.occupied.fill(0);
        self.occupied_count = 0;
        self.blocks.clear();
        self.extras.clear();
    }

    #[inline]
    pub fn voxel_coord(&self, p: Vec3) -> [i32; 3] {
        let inv = 1. / self.config.cell_size.max(1e-4);
        [
            (p.x * inv).floor() as i32,
            (p.y * inv).floor() as i32,
            (p.z * inv).floor() as i32,
        ]
    }

    #[inline]
    pub fn sync_world(&mut self, world: &SpatialWorld, filter: Filter) {
        if self.world_epoch != world.epoch
            || self.filter_layers != filter.layers
            || self.filter_ignore != filter.ignore
        {
            self.clear();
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
                new_occ[slot] = 1;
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
        let mut slot = voxel_hash(key, self.mask);
        loop {
            if self.occupied[slot] == 0 {
                return None;
            }
            if self.keys[slot] == key {
                return Some(self.ranges[slot]);
            }
            slot = (slot + 1) & self.mask;
        }
    }

    pub fn insert_voxel(&mut self, key: [i32; 3], range: VoxelRange) {
        if (self.occupied_count + 1) * 10 >= self.keys.len() * 7 {
            self.grow_table();
        }
        let mut slot = voxel_hash(key, self.mask);
        while self.occupied[slot] != 0 {
            if self.keys[slot] == key {
                self.ranges[slot] = range;
                return;
            }
            slot = (slot + 1) & self.mask;
        }
        self.keys[slot] = key;
        self.occupied[slot] = 1;
        self.ranges[slot] = range;
        self.occupied_count += 1;
    }

    /// Merge a candidate planar face into `scratch` if coplanar AND within `cfg.merge_gap`.
    /// Preserves conservative outer plane offset `patch.d.max(face.d)` and unclamped `top_y`.
    pub fn merge_face(scratch: &mut Vec<PlanePatch>, face: PlanePatch, cfg: &PlanePatchConfig) {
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
        let fold = |dst: &mut PlanePatch, src: PlanePatch| {
            let total = dst.area + src.area;
            dst.normal = (dst.normal * dst.area + src.normal * src.area).normalize_or(dst.normal);
            // Keep strict conservative outer plane offset so thin floors never recess.
            dst.d = dst.d.max(src.d);
            dst.min = dst.min.min(src.min);
            dst.max = dst.max.max(src.max);
            dst.area = total;
            dst.top_y = dst.top_y.max(src.top_y);
        };
        let mut target = None;
        for (idx, patch) in scratch.iter_mut().enumerate() {
            if touches(patch, &face) {
                fold(patch, face);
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
            while j < scratch.len() {
                if j != idx && touches(&scratch[idx], &scratch[j]) {
                    let other = scratch.swap_remove(j);
                    if idx == scratch.len() {
                        idx = j;
                    }
                    fold(&mut scratch[idx], other);
                    merged_any = true;
                } else {
                    j += 1;
                }
            }
        }
    }

    /// Ensure `key` is populated in the cache and return its packed block & non-planar ranges.
    pub fn ensure_voxel(
        &mut self,
        world: &SpatialWorld,
        filter: Filter,
        key: [i32; 3],
    ) -> VoxelRange {
        self.sync_world(world, filter);
        if let Some(range) = self.lookup(key) {
            return range;
        }
        if self.occupied_count >= self.config.max_voxels.max(16)
            || self.blocks.len() >= self.config.max_cached_blocks.max(64)
        {
            self.clear();
        }
        let cell = self.config.cell_size.max(1e-4);
        let pad = self.config.query_pad.max(0.);
        let lo = Vec3::new(
            key[0] as f32 * cell,
            key[1] as f32 * cell,
            key[2] as f32 * cell,
        ) - Vec3::splat(pad);
        let hi = lo + Vec3::splat(cell + 2. * pad);

        self.scratch.clear();
        self.extra_scratch.clear();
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
                    Self::merge_face(
                        &mut self.scratch,
                        PlanePatch {
                            normal,
                            d,
                            min: tmin,
                            max: tmax,
                            area: len * 0.5,
                            top_y,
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
                            Self::merge_face(
                                &mut self.scratch,
                                PlanePatch {
                                    normal,
                                    d,
                                    min: cmin,
                                    max: cmax,
                                    area: area.max(1e-4),
                                    top_y,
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
                                Self::merge_face(
                                    &mut self.scratch,
                                    PlanePatch {
                                        normal,
                                        d: normal.dot(fc),
                                        min: fmin,
                                        max: fmax,
                                        area,
                                        top_y: obb_top_y,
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
            });
        }

        let cap = cfg.max_patches_per_voxel.max(1);
        if self.scratch.len() > cap {
            self.scratch
                .select_nth_unstable_by(cap - 1, |a, b| b.area.total_cmp(&a.area));
            self.scratch.truncate(cap);
        }

        let start = self.blocks.len() as u32;
        for chunk in self.scratch.chunks(4) {
            let mut blk = PatchBlock4 {
                active_mask: (1u32 << chunk.len()) - 1,
                ..Default::default()
            };
            for (k, pa) in chunk.iter().enumerate() {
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
        self.insert_voxel(key, range);
        range
    }

    /// Resolve a sphere against cached static patches (plus static non-planar & live `world.dynamic`).
    #[inline]
    pub fn resolve_sphere(
        &mut self,
        world: &SpatialWorld,
        filter: Filter,
        old_p: Vec3,
        p: Vec3,
        radius: f32,
    ) -> PatchResolve {
        if radius <= 0. || !radius.is_finite() || !p.is_finite() || !old_p.is_finite() {
            return PatchResolve {
                position: p,
                normal: None,
                hits: 0,
            };
        }
        let key = self.voxel_coord(p);
        let range = self.ensure_voxel(world, filter, key);
        let neg_tol = -radius * self.config.backside_tolerance_factor.max(0.);
        let max_back_pen = self.config.max_back_pen.max(0.);
        let mut res = if range.count > 0 {
            let start = range.start as usize;
            let end = start + range.count as usize;
            resolve_blocks_with_limit(
                &self.blocks[start..end],
                old_p,
                p,
                radius,
                neg_tol,
                max_back_pen,
            )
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
                if let Some((contact, _)) = sphere_contact_shape(res.position, radius, np.shape)
                    && contact.depth > 0.0
                {
                    res.position += contact.normal * contact.depth;
                    normal_sum += contact.normal;
                    res.hits += 1;
                }
            }
        }
        let old_key = self.voxel_coord(old_p);
        if old_key != key {
            let old_range = self.ensure_voxel(world, filter, old_key);
            if old_range.count > 0 {
                let start = old_range.start as usize;
                let end = start + old_range.count as usize;
                let r2 = resolve_blocks_with_limit(
                    &self.blocks[start..end],
                    old_p,
                    res.position,
                    radius,
                    neg_tol,
                    max_back_pen,
                );
                if r2.hits > 0 {
                    res.position = r2.position;
                    res.hits += r2.hits;
                    normal_sum += r2.normal.unwrap_or(Vec3::ZERO) * r2.hits as f32;
                }
            }
        }
        // Live dynamic colliders (e.g. hinged doors) are never cached in static voxels.
        for c in &world.dynamic {
            if !filter.accepts(c) {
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
        res.normal = (res.hits > 0).then(|| normal_sum.normalize_or(Vec3::Y));
        res
    }

    /// Non-pushing support query returning `(normal, rise)` with wall-over-floor priority,
    /// suitable for driving `crawlers::chain::step_chain_locomotion(..., supports, ...)`.
    ///
    /// `skin` is the probe reach radius (`bead_radius + support_skin`). Wall surfaces with
    /// `|normal.y| < wall_normal_y` are preferred over floors (`normal.y >= wall_normal_y`),
    /// returning `rise = (top_y - p.y).max(0.0)` from unclamped wall-crest heights.
    #[inline]
    pub fn support_for_sphere(
        &mut self,
        world: &SpatialWorld,
        filter: Filter,
        p: Vec3A,
        skin: f32,
        wall_normal_y: f32,
    ) -> Option<(Vec3A, f32)> {
        if skin <= 0. || !skin.is_finite() || !p.is_finite() {
            return None;
        }
        let p3 = Vec3::from(p);
        let key = self.voxel_coord(p3);
        let range = self.ensure_voxel(world, filter, key);
        let mut best = SupportBest::default();
        if range.count > 0 {
            let start = range.start as usize;
            let end = start + range.count as usize;
            query_support_blocks(&self.blocks[start..end], p3, skin, wall_normal_y, &mut best);
        }
        if range.extra_count > 0 {
            let es = range.extra_start as usize;
            let ee = es + range.extra_count as usize;
            for np in &self.extras[es..ee] {
                if let Some((contact, top_y)) = sphere_contact_shape(p3, skin, np.shape) {
                    let dist = (skin - contact.depth).max(0.0);
                    best.consider(contact.normal, dist * dist, top_y, p3.y, wall_normal_y);
                }
            }
        }
        for c in &world.dynamic {
            if !filter.accepts(c) {
                continue;
            }
            if let Some((contact, top_y)) = sphere_contact_shape(p3, skin, c.shape) {
                let dist = (skin - contact.depth).max(0.0);
                best.consider(contact.normal, dist * dist, top_y, p3.y, wall_normal_y);
            }
        }
        best.finish()
    }

    /// Batch-resolve a swarm of `Vec3A` spheres (`previous[i]` -> `points[i]`) in place,
    /// writing optional contact support normals into `supports` (if non-empty).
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
        let mut total_hits = 0usize;
        for i in 0..n {
            let r = radii
                .get(i)
                .copied()
                .or_else(|| radii.first().copied())
                .unwrap_or(0.);
            let res = self.resolve_sphere(
                world,
                filter,
                Vec3::from(previous[i]),
                Vec3::from(points[i]),
                r,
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
