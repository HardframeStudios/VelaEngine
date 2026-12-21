//! Lazy static voxel `PlanePatch` cache for high-poly architectural `SpatialWorld` meshes.
//!
//! Architectural meshes often pack thousands of micro-triangles (radiators, pipe clamps,
//! trims, doorframes) inside a single `0.3–0.5 m` cell. Querying raw `point_triangle`
//! across thousands of small spheres bottlenecks the CPU and lets heavy piles crush
//! spheres through zero-thickness floors.
//!
//! [`PlanePatchCache`] lazily queries `SpatialWorld::traverse` (static geometry only,
//! excluding `world.dynamic`) once per visited voxel, clusters coplanar static faces
//! into compact one-sided [`PlanePatch`]es packed in 4-wide SIMD SoA [`PatchBlock4`]s,
//! and resolves spheres using `old_p`-aware one-sided projection to prevent tunneling.
//! Steady-state queries perform zero heap allocations.

use crate::{Filter, Shape, SpatialWorld};
use glam::{Vec3, Vec3A};

/// Tunable parameters for [`PlanePatchCache`].
#[derive(Clone, Copy, Debug)]
pub struct PlanePatchConfig {
    /// Edge length of each cubic cache voxel, in world units.
    pub cell_size: f32,
    /// Query padding around each voxel so border spheres see adjacent-edge planes.
    pub query_pad: f32,
    /// Minimum normal dot product required to merge two coplanar triangles into one patch.
    pub normal_cos: f32,
    /// Maximum plane-offset difference (world units) for merging coplanar triangles.
    pub plane_epsilon: f32,
    /// Cap on merged patches retained per voxel (sorted by surface area / contact relevance).
    pub max_patches_per_voxel: usize,
    /// Back-side tolerance as a fraction of sphere radius (`d_old >= -radius * factor`).
    pub backside_tolerance_factor: f32,
    /// Soft cap on cached voxels before resetting table storage to bound memory.
    pub max_voxels: usize,
}

impl Default for PlanePatchConfig {
    fn default() -> Self {
        Self {
            cell_size: 0.32,
            query_pad: 0.08,
            normal_cos: 0.985,
            plane_epsilon: 0.015,
            max_patches_per_voxel: 32,
            backside_tolerance_factor: 0.5,
            max_voxels: 65_536,
        }
    }
}

/// Compact one-sided planar collision patch merged from coplanar static triangles.
#[derive(Clone, Copy, Debug)]
pub struct PlanePatch {
    pub normal: Vec3,
    pub d: f32,
    pub min: Vec3,
    pub max: Vec3,
    pub area: f32,
}

/// Four [`PlanePatch`]es laid out in 16-byte-aligned SoA form for SIMD AABB early-reject.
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
            active_mask: 0,
        }
    }
}

/// Slice range inside [`PlanePatchCache::blocks`] belonging to one cached voxel.
#[derive(Clone, Copy, Debug, Default)]
pub struct VoxelRange {
    pub start: u32,
    pub count: u32,
}

/// Result of resolving a sphere against a [`PlanePatchCache`] voxel.
#[derive(Clone, Copy, Debug)]
pub struct PatchResolve {
    pub position: Vec3,
    /// Accumulated normalized contact normal across all active patches (if any hit).
    pub normal: Option<Vec3>,
    /// Number of patches that pushed the sphere.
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
    pub scratch: Vec<PlanePatch>,
}

impl Default for PlanePatchCache {
    fn default() -> Self {
        Self::new(PlanePatchConfig::default())
    }
}

impl PlanePatchCache {
    pub fn new(config: PlanePatchConfig) -> Self {
        let cap = 256usize;
        Self {
            config,
            world_epoch: u64::MAX,
            filter_layers: u32::MAX,
            filter_ignore: None,
            mask: cap - 1,
            occupied_count: 0,
            keys: vec![[0; 3]; cap],
            occupied: vec![0; cap],
            ranges: vec![VoxelRange::default(); cap],
            blocks: Vec::with_capacity(512),
            scratch: Vec::with_capacity(64),
        }
    }

    /// Clear cached voxels while retaining allocated backing buffers.
    pub fn clear(&mut self) {
        self.occupied.fill(0);
        self.occupied_count = 0;
        self.blocks.clear();
        self.scratch.clear();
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

    #[inline]
    pub fn lookup(&self, key: [i32; 3]) -> Option<VoxelRange> {
        let mut slot = voxel_hash(key, self.mask);
        loop {
            // SAFETY: `slot <= self.mask == self.occupied.len() - 1`.
            let occ = unsafe { *self.occupied.get_unchecked(slot) };
            if occ == 0 {
                return None;
            }
            if unsafe { *self.keys.get_unchecked(slot) } == key {
                return Some(unsafe { *self.ranges.get_unchecked(slot) });
            }
            slot = (slot + 1) & self.mask;
        }
    }

    pub fn grow_table(&mut self) {
        let new_cap = (self.occupied.len() * 2).max(256);
        let new_mask = new_cap - 1;
        let mut new_keys = vec![[0; 3]; new_cap];
        let mut new_occ = vec![0u8; new_cap];
        let mut new_ranges = vec![VoxelRange::default(); new_cap];
        for i in 0..self.occupied.len() {
            if self.occupied[i] != 0 {
                let key = self.keys[i];
                let range = self.ranges[i];
                let mut slot = voxel_hash(key, new_mask);
                while new_occ[slot] != 0 {
                    slot = (slot + 1) & new_mask;
                }
                new_occ[slot] = 1;
                new_keys[slot] = key;
                new_ranges[slot] = range;
            }
        }
        self.mask = new_mask;
        self.keys = new_keys;
        self.occupied = new_occ;
        self.ranges = new_ranges;
    }

    pub fn insert_voxel(&mut self, key: [i32; 3], range: VoxelRange) {
        if (self.occupied_count + 1) * 10 >= self.occupied.len() * 7 {
            self.grow_table();
        }
        let mut slot = voxel_hash(key, self.mask);
        loop {
            // SAFETY: load factor < 0.7 guarantees an empty slot exists.
            let occ = unsafe { *self.occupied.get_unchecked(slot) };
            if occ == 0 {
                unsafe {
                    *self.occupied.get_unchecked_mut(slot) = 1;
                    *self.keys.get_unchecked_mut(slot) = key;
                    *self.ranges.get_unchecked_mut(slot) = range;
                }
                self.occupied_count += 1;
                return;
            }
            // SAFETY: `slot <= self.mask < self.keys.len() == self.ranges.len()`.
            if unsafe { *self.keys.get_unchecked(slot) } == key {
                // SAFETY: `slot < self.ranges.len()`.
                unsafe {
                    *self.ranges.get_unchecked_mut(slot) = range;
                }
                return;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    /// Merge a candidate planar face into `self.scratch`.
    pub fn merge_face(
        scratch: &mut Vec<PlanePatch>,
        normal: Vec3,
        d: f32,
        min: Vec3,
        max: Vec3,
        area: f32,
        cfg: &PlanePatchConfig,
    ) {
        for patch in scratch.iter_mut() {
            if patch.normal.dot(normal) >= cfg.normal_cos
                && (patch.d - d).abs() <= cfg.plane_epsilon
            {
                let total = patch.area + area;
                let blended =
                    (patch.normal * patch.area + normal * area).normalize_or(patch.normal);
                // Keep conservative outer plane offset so thin floors never recess.
                let new_d = (patch.d.max(d) * 0.5)
                    + ((patch.d * patch.area + d * area) / total.max(1e-12)) * 0.5;
                patch.normal = blended;
                patch.d = new_d.max(patch.d.min(d));
                patch.min = patch.min.min(min);
                patch.max = patch.max.max(max);
                patch.area = total;
                return;
            }
        }
        scratch.push(PlanePatch {
            normal,
            d,
            min,
            max,
            area,
        });
    }

    /// Ensure `key` is populated in the cache and return its packed [`PatchBlock4`] range.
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
        if self.occupied_count >= self.config.max_voxels.max(16) {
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
                    let tmin = a.min(b).min(c_pt).max(lo);
                    let tmax = a.max(b).max(c_pt).min(hi);
                    if tmin.x > tmax.x || tmin.y > tmax.y || tmin.z > tmax.z {
                        return;
                    }
                    Self::merge_face(&mut self.scratch, normal, d, tmin, tmax, len * 0.5, &cfg);
                }
                Shape::Box(b) => {
                    let bmin = b.center - b.half;
                    let bmax = b.center + b.half;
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
                    for (n, d, fmin, fmax) in faces {
                        let cmin = fmin.max(lo);
                        let cmax = fmax.min(hi);
                        if cmin.x <= cmax.x && cmin.y <= cmax.y && cmin.z <= cmax.z {
                            let ext = cmax - cmin;
                            let area = ext.x * ext.y + ext.y * ext.z + ext.z * ext.x;
                            Self::merge_face(
                                &mut self.scratch,
                                n,
                                d,
                                cmin,
                                cmax,
                                area.max(1e-4),
                                &cfg,
                            );
                        }
                    }
                }
                _ => {}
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
            }
            self.blocks.push(blk);
        }
        let count = self.blocks.len() as u32 - start;
        let range = VoxelRange { start, count };
        self.insert_voxel(key, range);
        range
    }

    /// Resolve a sphere moving from `old_p` to `p` against cached static patches in its voxel.
    ///
    /// Uses one-sided `old_p` gating (`n·old_p - d >= -radius * backside_tolerance_factor`) so
    /// even heavily crushed spheres pushed past a thin floor plane are recovered back to the
    /// front side instead of tunneling through.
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
        let mut res = if range.count > 0 {
            let start = range.start as usize;
            let end = start + range.count as usize;
            resolve_blocks(&self.blocks[start..end], old_p, p, radius, neg_tol)
        } else {
            PatchResolve {
                position: p,
                normal: None,
                hits: 0,
            }
        };
        let old_key = self.voxel_coord(old_p);
        if old_key != key {
            let old_range = self.ensure_voxel(world, filter, old_key);
            if old_range.count > 0 {
                let start = old_range.start as usize;
                let end = start + old_range.count as usize;
                let r2 = resolve_blocks(
                    &self.blocks[start..end],
                    old_p,
                    res.position,
                    radius,
                    neg_tol,
                );
                if r2.hits > 0 {
                    res.position = r2.position;
                    res.hits += r2.hits;
                    res.normal = match (res.normal, r2.normal) {
                        (Some(a), Some(b)) => Some((a + b).normalize_or(a)),
                        (a, b) => a.or(b),
                    };
                }
            }
        }
        res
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

/// Evaluate 4-wide SIMD AABB early-reject + exact one-sided plane projection over `blocks`.
#[inline]
pub fn resolve_blocks(
    blocks: &[PatchBlock4],
    old_p: Vec3,
    mut p: Vec3,
    r: f32,
    neg_tol: f32,
) -> PatchResolve {
    let mut normal_sum = Vec3::ZERO;
    let mut hits = 0u32;

    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::*;
        // SAFETY: NEON is mandatory on aarch64; every `PatchBlock4` field is 4 `f32`s and
        // `lane < 4` is guaranteed by `active_mask & 0b1111`.
        unsafe {
            let lane_bits = vld1q_u32([1u32, 2, 4, 8].as_ptr());
            for blk in blocks {
                let slo = p.min(old_p) - Vec3::splat(r);
                let shi = p.max(old_p) + Vec3::splat(r);
                let mx = vandq_u32(
                    vcgeq_f32(vdupq_n_f32(shi.x), vld1q_f32(blk.min_x.as_ptr())),
                    vcleq_f32(vdupq_n_f32(slo.x), vld1q_f32(blk.max_x.as_ptr())),
                );
                let my = vandq_u32(
                    vcgeq_f32(vdupq_n_f32(shi.y), vld1q_f32(blk.min_y.as_ptr())),
                    vcleq_f32(vdupq_n_f32(slo.y), vld1q_f32(blk.max_y.as_ptr())),
                );
                let mz = vandq_u32(
                    vcgeq_f32(vdupq_n_f32(shi.z), vld1q_f32(blk.min_z.as_ptr())),
                    vcleq_f32(vdupq_n_f32(slo.z), vld1q_f32(blk.max_z.as_ptr())),
                );
                let m = vandq_u32(vandq_u32(mx, my), mz);
                if vmaxvq_u32(m) == 0 {
                    continue;
                }
                let mut bits = vaddvq_u32(vandq_u32(m, lane_bits)) & blk.active_mask;
                while bits != 0 {
                    let k = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let lo = p.min(old_p);
                    let hi = p.max(old_p);
                    if hi.x + r < *blk.min_x.get_unchecked(k)
                        || lo.x - r > *blk.max_x.get_unchecked(k)
                        || hi.y + r < *blk.min_y.get_unchecked(k)
                        || lo.y - r > *blk.max_y.get_unchecked(k)
                        || hi.z + r < *blk.min_z.get_unchecked(k)
                        || lo.z - r > *blk.max_z.get_unchecked(k)
                    {
                        continue;
                    }
                    let nx = *blk.nx.get_unchecked(k);
                    let ny = *blk.ny.get_unchecked(k);
                    let nz = *blk.nz.get_unchecked(k);
                    let d = *blk.d.get_unchecked(k);
                    let d_old = nx * old_p.x + ny * old_p.y + nz * old_p.z - d;
                    if d_old < neg_tol {
                        continue;
                    }
                    let d_now = nx * p.x + ny * p.y + nz * p.z - d;
                    if d_now < r {
                        let push = r - d_now;
                        p.x += nx * push;
                        p.y += ny * push;
                        p.z += nz * push;
                        normal_sum += Vec3::new(nx, ny, nz);
                        hits += 1;
                    }
                }
            }
        }
        PatchResolve {
            position: p,
            normal: (hits > 0).then(|| normal_sum.normalize_or(Vec3::Y)),
            hits,
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        use core::arch::x86_64::*;
        // SAFETY: SSE2 is mandatory on x86_64; every `PatchBlock4` field holds 4 `f32`s.
        unsafe {
            for blk in blocks {
                let slo = p.min(old_p) - Vec3::splat(r);
                let shi = p.max(old_p) + Vec3::splat(r);
                let mx = _mm_and_ps(
                    _mm_cmpge_ps(_mm_set1_ps(shi.x), _mm_loadu_ps(blk.min_x.as_ptr())),
                    _mm_cmple_ps(_mm_set1_ps(slo.x), _mm_loadu_ps(blk.max_x.as_ptr())),
                );
                let my = _mm_and_ps(
                    _mm_cmpge_ps(_mm_set1_ps(shi.y), _mm_loadu_ps(blk.min_y.as_ptr())),
                    _mm_cmple_ps(_mm_set1_ps(slo.y), _mm_loadu_ps(blk.max_y.as_ptr())),
                );
                let mz = _mm_and_ps(
                    _mm_cmpge_ps(_mm_set1_ps(shi.z), _mm_loadu_ps(blk.min_z.as_ptr())),
                    _mm_cmple_ps(_mm_set1_ps(slo.z), _mm_loadu_ps(blk.max_z.as_ptr())),
                );
                let mut bits =
                    (_mm_movemask_ps(_mm_and_ps(_mm_and_ps(mx, my), mz)) as u32) & blk.active_mask;
                while bits != 0 {
                    let k = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let lo = p.min(old_p);
                    let hi = p.max(old_p);
                    if hi.x + r < *blk.min_x.get_unchecked(k)
                        || lo.x - r > *blk.max_x.get_unchecked(k)
                        || hi.y + r < *blk.min_y.get_unchecked(k)
                        || lo.y - r > *blk.max_y.get_unchecked(k)
                        || hi.z + r < *blk.min_z.get_unchecked(k)
                        || lo.z - r > *blk.max_z.get_unchecked(k)
                    {
                        continue;
                    }
                    let nx = *blk.nx.get_unchecked(k);
                    let ny = *blk.ny.get_unchecked(k);
                    let nz = *blk.nz.get_unchecked(k);
                    let d = *blk.d.get_unchecked(k);
                    let d_old = nx * old_p.x + ny * old_p.y + nz * old_p.z - d;
                    if d_old < neg_tol {
                        continue;
                    }
                    let d_now = nx * p.x + ny * p.y + nz * p.z - d;
                    if d_now < r {
                        let push = r - d_now;
                        p.x += nx * push;
                        p.y += ny * push;
                        p.z += nz * push;
                        normal_sum += Vec3::new(nx, ny, nz);
                        hits += 1;
                    }
                }
            }
        }
        PatchResolve {
            position: p,
            normal: (hits > 0).then(|| normal_sum.normalize_or(Vec3::Y)),
            hits,
        }
    }

    #[cfg(not(any(
        all(feature = "simd", target_arch = "aarch64", target_feature = "neon"),
        all(feature = "simd", target_arch = "x86_64", target_feature = "sse2")
    )))]
    {
        for blk in blocks {
            let mut bits = blk.active_mask;
            while bits != 0 {
                let k = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let lo = p.min(old_p);
                let hi = p.max(old_p);
                if hi.x + r < blk.min_x[k]
                    || lo.x - r > blk.max_x[k]
                    || hi.y + r < blk.min_y[k]
                    || lo.y - r > blk.max_y[k]
                    || hi.z + r < blk.min_z[k]
                    || lo.z - r > blk.max_z[k]
                {
                    continue;
                }
                let n = Vec3::new(blk.nx[k], blk.ny[k], blk.nz[k]);
                let d_old = n.dot(old_p) - blk.d[k];
                if d_old < neg_tol {
                    continue;
                }
                let d_now = n.dot(p) - blk.d[k];
                if d_now < r {
                    p += n * (r - d_now);
                    normal_sum += n;
                    hits += 1;
                }
            }
        }
        PatchResolve {
            position: p,
            normal: (hits > 0).then(|| normal_sum.normalize_or(Vec3::Y)),
            hits,
        }
    }
}
