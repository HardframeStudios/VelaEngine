//! Four-way median BVH. Immutable between rebuilds; keep small moving sets in
//! `dynamic`. Query visitors use only the bounded traversal stack, never a Vec.
use crate::{Aabb, Shape};
use glam::Vec3;

#[derive(Clone, Copy, Debug)]
pub struct Collider {
    pub id: u32,
    pub layers: u32,
    /// Optional caller-defined surface / material tag (occupies existing alignment padding).
    pub surface: u32,
    pub shape: Shape,
}
impl Collider {
    pub const fn new(id: u32, shape: Shape) -> Self {
        Self {
            id,
            shape,
            layers: u32::MAX,
            surface: 0,
        }
    }
    pub const fn with_layers(mut self, layers: u32) -> Self {
        self.layers = layers;
        self
    }
    pub const fn with_surface(mut self, surface: u32) -> Self {
        self.surface = surface;
        self
    }
}

/// Lightweight surface metadata extracted from a static triangle [`Collider`].
#[derive(Clone, Copy, Debug)]
pub struct TriangleSurface {
    pub id: u32,
    pub surface: u32,
    pub normal: Vec3,
    pub slope_y: f32,
}
impl TriangleSurface {
    /// Compute unit triangle normal, vertical slope component, and surface tag.
    /// Returns `None` for non-triangle or degenerate colliders.
    #[inline]
    pub fn from_collider(c: &Collider) -> Option<Self> {
        let Shape::Triangle([a, b, d]) = c.shape else {
            return None;
        };
        let n = (b - a).cross(d - a).try_normalize()?;
        Some(Self {
            id: c.id,
            surface: c.surface,
            normal: n,
            slope_y: n.y,
        })
    }
    #[inline]
    pub fn is_floor(self, min_normal_y: f32) -> bool {
        self.slope_y >= min_normal_y
    }
    #[inline]
    pub fn is_wall(self, max_abs_normal_y: f32) -> bool {
        self.slope_y.abs() < max_abs_normal_y
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Filter {
    pub layers: u32,
    pub ignore: Option<u32>,
}
impl Default for Filter {
    fn default() -> Self {
        Self {
            layers: u32::MAX,
            ignore: None,
        }
    }
}
impl Filter {
    pub fn accepts(self, c: &Collider) -> bool {
        self.layers & c.layers != 0 && self.ignore != Some(c.id)
    }
}

/// One four-lane packet of child bounds. Padded lanes are masked at traversal.
#[derive(Default, Clone, Debug)]
pub struct Packet {
    pub min: [[f32; 4]; 3],
    pub max: [[f32; 4]; 3],
}
impl Packet {
    pub fn set(&mut self, lane: usize, b: Aabb) {
        for axis in 0..3 {
            // A thin wall's near face may round past a ray's distance limit.
            // Pay for outward rounding at build time, not per visited lane.
            self.min[axis][lane] = (b.center[axis] - b.half[axis]).next_down();
            self.max[axis][lane] = (b.center[axis] + b.half[axis]).next_up();
        }
    }
    /// Reconstruct the conservative [`Aabb`] stored in `lane` (`0..4`) directly from this packet.
    #[inline(always)]
    pub fn bounds(&self, lane: usize) -> Aabb {
        let mn = Vec3::new(self.min[0][lane], self.min[1][lane], self.min[2][lane]);
        let mx = Vec3::new(self.max[0][lane], self.max[1][lane], self.max[2][lane]);
        let center = mn * 0.5 + mx * 0.5;
        let half = (mx * 0.5 - mn * 0.5).max(Vec3::ZERO);
        Aabb { center, half }
    }
    pub fn scalar(&self, min: Vec3, max: Vec3) -> u32 {
        let mut mask = 0;
        for i in 0..4 {
            if (0..3).all(|a| self.min[a][i] <= max[a] && self.max[a][i] >= min[a]) {
                mask |= 1 << i;
            }
        }
        mask
    }
    #[inline]
    pub fn mask(&self, min: Vec3, max: Vec3) -> u32 {
        #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
        {
            use std::arch::aarch64::*;
            // SAFETY: compile-time NEON; each unaligned load reads a complete,
            // initialized four-element row (including inactive lanes).
            unsafe {
                let axis = |a: usize| {
                    vandq_u32(
                        vcleq_f32(vld1q_f32(self.min[a].as_ptr()), vdupq_n_f32(max[a])),
                        vcgeq_f32(vld1q_f32(self.max[a].as_ptr()), vdupq_n_f32(min[a])),
                    )
                };
                let hits = vandq_u32(axis(0), vandq_u32(axis(1), axis(2)));
                vaddvq_u32(vandq_u32(hits, vld1q_u32([1, 2, 4, 8].as_ptr())))
            }
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        {
            use std::arch::x86_64::*;
            // SAFETY: SSE2 is enabled; loadu reads exactly four f32s per row.
            unsafe {
                let axis = |a: usize| {
                    _mm_and_ps(
                        _mm_cmple_ps(_mm_loadu_ps(self.min[a].as_ptr()), _mm_set1_ps(max[a])),
                        _mm_cmpge_ps(_mm_loadu_ps(self.max[a].as_ptr()), _mm_set1_ps(min[a])),
                    )
                };
                _mm_movemask_ps(_mm_and_ps(axis(0), _mm_and_ps(axis(1), axis(2)))) as u32
            }
        }
        #[cfg(not(all(
            feature = "simd",
            any(
                all(target_arch = "aarch64", target_feature = "neon"),
                all(target_arch = "x86_64", target_feature = "sse2")
            )
        )))]
        {
            self.scalar(min, max)
        }
    }
}
#[derive(Default, Debug)]
pub struct Node {
    pub bounds: Packet,
    pub links: [usize; 4],
    pub count: usize,
    pub leaf: bool,
}
#[derive(Default, Debug)]
pub struct SpatialWorld {
    pub nodes: Vec<Node>,
    pub colliders: Vec<Collider>,
    pub dynamic: Vec<Collider>,
    /// Monotonically incremented on every [`Self::rebuild`], allowing external caches to detect staleness.
    pub epoch: u64,
}
impl SpatialWorld {
    pub fn new(colliders: Vec<Collider>) -> Self {
        let mut world = Self {
            colliders,
            ..Default::default()
        };
        world.rebuild();
        world
    }
    /// Rebuild after modifying `colliders`. IDs survive reordering. Supply
    /// finite geometry, nonnegative extents and unique IDs for deterministic ties.
    ///
    /// Until then queries do not see a collider that was added, and skip the
    /// place of one that is gone. A world without colliders is never hit.
    pub fn rebuild(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        self.nodes.clear();
        if !self.colliders.is_empty() {
            // At level k, balanced partitions differ by at most one item.
            // Only the first n - 4*width excess items cause new child packets.
            let (mut capacity, mut width) = (1, 1);
            while self.colliders.len() > 4 * width {
                capacity += 4 * width.min(self.colliders.len() - 4 * width);
                width *= 4;
            }
            self.nodes.reserve(capacity);
            Self::build(&mut self.nodes, &mut self.colliders, 0);
        }
    }
    pub fn build(nodes: &mut Vec<Node>, items: &mut [Collider], start: usize) -> (usize, Aabb) {
        let index = nodes.len();
        nodes.push(Node::default());
        let mut node = Node {
            leaf: items.len() <= 4,
            ..Default::default()
        };
        let mut low = Vec3::splat(f32::INFINITY);
        let mut high = -low;
        for c in items.iter() {
            let b = c.shape.bounds();
            low = low.min(b.center - b.half);
            high = high.max(b.center + b.half);
        }
        let b = Aabb::from_min_max(low, high);
        if !node.leaf {
            let axis = b.half.max_position();
            let compare = |a: &Collider, c: &Collider| {
                a.shape.bounds().center[axis].total_cmp(&c.shape.bounds().center[axis])
            };
            let mid = items.len() / 2;
            items.select_nth_unstable_by(mid, compare);
            let (left, right) = items.split_at_mut(mid);
            for half in [left, right] {
                half.select_nth_unstable_by(half.len() / 2, compare);
            }
        }
        let n = items.len();
        let cuts = if node.leaf {
            [0, 1, 2, 3, 4]
        } else {
            [0, n / 4, n / 2, n / 2 + n.div_ceil(2) / 2, n]
        };
        for (lane, pair) in cuts.windows(2).take(n).enumerate() {
            let first = pair[0];
            let (link, b) = if node.leaf {
                (start + first, items[first].shape.bounds())
            } else {
                Self::build(nodes, &mut items[first..pair[1]], start + first)
            };
            node.bounds.set(lane, b);
            node.links[lane] = link;
            node.count += 1;
        }
        nodes[index] = node;
        (index, b)
    }
    /// Fast early-exit check: returns true iff any accepted collider AABB overlaps `b`.
    pub fn overlaps_aabb(&self, b: Aabb, filter: Filter) -> bool {
        for c in &self.dynamic {
            if filter.accepts(c) && b.overlaps(c.shape.bounds()) {
                return true;
            }
        }
        if self.nodes.is_empty() {
            return false;
        }
        let min = (b.center - b.half).map(f32::next_up);
        let max = (b.center + b.half).map(f32::next_down);
        const DEPTH: usize = usize::BITS.div_ceil(2) as usize;
        let mut stack = [std::mem::MaybeUninit::<usize>::uninit(); 1 + 3 * DEPTH];
        let mut len = 1;
        stack[0].write(0);
        while len != 0 {
            len -= 1;
            // SAFETY: every slot below `len` was written when it was pushed.
            let Some(node) = self.nodes.get(unsafe { stack[len].assume_init() }) else {
                continue;
            };
            let mut hits = node.bounds.mask(min, max) & ((1 << node.count) - 1);
            if node.leaf {
                while hits != 0 {
                    let lane = hits.trailing_zeros() as usize;
                    hits &= hits - 1;
                    let c = self.colliders.get(node.links[lane]);
                    if c.is_some_and(|c| filter.accepts(c)) {
                        return true;
                    }
                }
            } else {
                for (lane, &link) in node.links[..node.count].iter().enumerate().rev() {
                    if hits & (1 << lane) != 0 {
                        stack[len].write(link);
                        len += 1;
                    }
                }
            }
        }
        false
    }
    pub fn query(&self, b: Aabb, filter: Filter, mut visit: impl FnMut(&Collider)) {
        if !self.nodes.is_empty() {
            // Plain overlaps use the original closed intervals. Shift both
            // operands of each packet comparison equally: next_up(min) <=
            // next_up(child_max) iff min <= child_max (likewise next_down).
            // This also works for point queries; do not reorder these limits.
            let min = (b.center - b.half).map(f32::next_up);
            let max = (b.center + b.half).map(f32::next_down);
            self.traverse(0, min, max, filter, &mut visit);
        }
        for c in &self.dynamic {
            if filter.accepts(c) && b.overlaps(c.shape.bounds()) {
                visit(c);
            }
        }
    }
    /// Conservative candidates for casts. Keep outward-rounded endpoints
    /// intact all the way to the SIMD packets; the narrow phase decides hits.
    pub fn query_limits(
        &self,
        [min, max]: [Vec3; 2],
        filter: Filter,
        mut visit: impl FnMut(&Collider),
    ) {
        if !self.nodes.is_empty() {
            self.traverse(0, min, max, filter, &mut visit);
        }
        for c in &self.dynamic {
            if filter.accepts(c) {
                let b = c.shape.bounds();
                // Match Packet::set's outward rounding for moving candidates too.
                if (b.center - b.half).map(f32::next_down).cmple(max).all()
                    && (b.center + b.half).map(f32::next_up).cmpge(min).all()
                {
                    visit(c);
                }
            }
        }
    }
    /// Visit the accepted static colliders below node `index` (`0` is the root)
    /// whose bounds meet `min..=max`. Nothing if there is no such node.
    pub fn traverse(
        &self,
        index: usize,
        min: Vec3,
        max: Vec3,
        filter: Filter,
        visit: &mut impl FnMut(&Collider),
    ) {
        // At most 3 pending siblings per level of a balanced 4-way tree,
        // plus the current node. Avoid clearing the unused tail per query.
        const DEPTH: usize = usize::BITS.div_ceil(2) as usize;
        let mut stack = [std::mem::MaybeUninit::<usize>::uninit(); 1 + 3 * DEPTH];
        let mut len = 1;
        stack[0].write(index);
        while len != 0 {
            len -= 1;
            // SAFETY: every slot below `len` was written when it was pushed.
            let idx = unsafe { stack[len].assume_init() };
            let Some(node) = self.nodes.get(idx) else {
                continue;
            };
            let mut hits = node.bounds.mask(min, max) & ((1 << node.count) - 1);
            if node.leaf {
                while hits != 0 {
                    let lane = hits.trailing_zeros() as usize;
                    hits &= hits - 1;
                    if let Some(c) = self.colliders.get(node.links[lane])
                        && filter.accepts(c)
                    {
                        visit(c);
                    }
                }
            } else {
                // Push in reverse order to visit the lowest matching lane first.
                for (lane, &link) in node.links[..node.count].iter().enumerate().rev() {
                    if hits & (1 << lane) != 0 {
                        stack[len].write(link);
                        len += 1;
                    }
                }
            }
        }
    }

    /// Overlap query that yields each matching [`Collider`] together with its precomputed
    /// BVH leaf [`Aabb`] (avoiding recomputing triangle/OBB bounds in narrowphase callers).
    pub fn query_with_bounds(
        &self,
        b: Aabb,
        filter: Filter,
        mut visit: impl FnMut(&Collider, Aabb),
    ) {
        if !self.nodes.is_empty() {
            let min = (b.center - b.half).map(f32::next_up);
            let max = (b.center + b.half).map(f32::next_down);
            const DEPTH: usize = usize::BITS.div_ceil(2) as usize;
            let mut stack = [std::mem::MaybeUninit::<usize>::uninit(); 1 + 3 * DEPTH];
            let mut len = 1;
            stack[0].write(0);
            while len != 0 {
                len -= 1;
                // SAFETY: every slot below `len` was initialized when pushed.
                let idx = unsafe { stack[len].assume_init() };
                let Some(node) = self.nodes.get(idx) else {
                    continue;
                };
                let mut hits = node.bounds.mask(min, max) & ((1 << node.count) - 1);
                if node.leaf {
                    while hits != 0 {
                        let lane = hits.trailing_zeros() as usize;
                        hits &= hits - 1;
                        if let Some(&cid) = node.links.get(lane)
                            && let Some(c) = self.colliders.get(cid)
                            && filter.accepts(c)
                        {
                            visit(c, node.bounds.bounds(lane));
                        }
                    }
                } else {
                    for (lane, &link) in node.links[..node.count].iter().enumerate().rev() {
                        if hits & (1 << lane) != 0 {
                            stack[len].write(link);
                            len += 1;
                        }
                    }
                }
            }
        }
        for c in &self.dynamic {
            if filter.accepts(c) {
                let cb = c.shape.bounds();
                if b.overlaps(cb) {
                    visit(c, cb);
                }
            }
        }
    }

    /// Batched multi-AABB overlap query for multi-link articulated bodies or crowds.
    ///
    /// Traverses the BVH once per 64-box chunk using a zero-allocation `u64` active-query mask
    /// and hybrid 4-wide SIMD SoA box tests, invoking `visit(query_index, collider, leaf_bounds)`.
    pub fn query_batch(
        &self,
        boxes: &[Aabb],
        filter: Filter,
        mut visit: impl FnMut(usize, &Collider, Aabb),
    ) {
        if boxes.is_empty() {
            return;
        }
        for (chunk_idx, chunk) in boxes.chunks(64).enumerate() {
            let base = chunk_idx * 64;
            let count = chunk.len();
            let padded = count.next_multiple_of(4);
            let mut q_min_x = [f32::INFINITY; 64];
            let mut q_max_x = [f32::NEG_INFINITY; 64];
            let mut q_min_y = [f32::INFINITY; 64];
            let mut q_max_y = [f32::NEG_INFINITY; 64];
            let mut q_min_z = [f32::INFINITY; 64];
            let mut q_max_z = [f32::NEG_INFINITY; 64];
            let mut q_min_v = [Vec3::splat(f32::INFINITY); 64];
            let mut q_max_v = [Vec3::splat(f32::NEG_INFINITY); 64];

            for (i, &b) in chunk.iter().enumerate() {
                let mn = (b.center - b.half).map(f32::next_up);
                let mx = (b.center + b.half).map(f32::next_down);
                q_min_v[i] = mn;
                q_max_v[i] = mx;
                q_min_x[i] = mn.x;
                q_max_x[i] = mx.x;
                q_min_y[i] = mn.y;
                q_max_y[i] = mx.y;
                q_min_z[i] = mn.z;
                q_max_z[i] = mx.z;
            }
            let init_mask = lanes_below(count);

            if !self.nodes.is_empty() {
                const DEPTH: usize = usize::BITS.div_ceil(2) as usize;
                let mut stack = [std::mem::MaybeUninit::<(usize, u64)>::uninit(); 1 + 3 * DEPTH];
                let mut len = 1usize;
                stack[0].write((0, init_mask));
                while len != 0 {
                    len -= 1;
                    // SAFETY: slots below `len` were initialized when pushed.
                    let (idx, active) = unsafe { stack[len].assume_init() };
                    let Some(node) = self.nodes.get(idx) else {
                        continue;
                    };
                    let valid = (1u32 << node.count) - 1;
                    let mut child_masks = [0u64; 4];

                    if active.count_ones() <= 2 {
                        let mut m = active;
                        while m != 0 {
                            let qi = m.trailing_zeros() as usize;
                            m &= m - 1;
                            // SAFETY: `qi < count <= 64`.
                            let mn = unsafe { *q_min_v.get_unchecked(qi) };
                            let mx = unsafe { *q_max_v.get_unchecked(qi) };
                            let mut hits = node.bounds.mask(mn, mx) & valid;
                            let bit = 1u64 << qi;
                            while hits != 0 {
                                let lane = hits.trailing_zeros() as usize;
                                hits &= hits - 1;
                                child_masks[lane] |= bit;
                            }
                        }
                    } else {
                        for lane in 0..node.count {
                            let cmin = [
                                node.bounds.min[0][lane],
                                node.bounds.min[1][lane],
                                node.bounds.min[2][lane],
                            ];
                            let cmax = [
                                node.bounds.max[0][lane],
                                node.bounds.max[1][lane],
                                node.bounds.max[2][lane],
                            ];
                            child_masks[lane] = test_soa_queries_64(
                                cmin,
                                cmax,
                                active,
                                padded,
                                &SoaBoxes64 {
                                    min_x: &q_min_x,
                                    max_x: &q_max_x,
                                    min_y: &q_min_y,
                                    max_y: &q_max_y,
                                    min_z: &q_min_z,
                                    max_z: &q_max_z,
                                },
                            );
                        }
                    }

                    if node.leaf {
                        for (lane, &cm) in child_masks.iter().enumerate().take(node.count) {
                            if cm == 0 {
                                continue;
                            }
                            let Some(&cid) = node.links.get(lane) else {
                                continue;
                            };
                            let Some(c) = self.colliders.get(cid) else {
                                continue;
                            };
                            if !filter.accepts(c) {
                                continue;
                            }
                            let leaf_aabb = node.bounds.bounds(lane);
                            let mut m = cm;
                            while m != 0 {
                                let qi = m.trailing_zeros() as usize;
                                m &= m - 1;
                                visit(base + qi, c, leaf_aabb);
                            }
                        }
                    } else {
                        for lane in (0..node.count).rev() {
                            if child_masks[lane] != 0 {
                                stack[len].write((node.links[lane], child_masks[lane]));
                                len += 1;
                            }
                        }
                    }
                }
            }

            for c in &self.dynamic {
                if !filter.accepts(c) {
                    continue;
                }
                let cb = c.shape.bounds();
                let cmin = (cb.center - cb.half).map(f32::next_down).to_array();
                let cmax = (cb.center + cb.half).map(f32::next_up).to_array();
                let mut m = test_soa_queries_64(
                    cmin,
                    cmax,
                    init_mask,
                    padded,
                    &SoaBoxes64 {
                        min_x: &q_min_x,
                        max_x: &q_max_x,
                        min_y: &q_min_y,
                        max_y: &q_max_y,
                        min_z: &q_min_z,
                        max_z: &q_max_z,
                    },
                );
                while m != 0 {
                    let qi = m.trailing_zeros() as usize;
                    m &= m - 1;
                    visit(base + qi, c, cb);
                }
            }
        }
    }
}

/// Borrowed 64-box SoA view used by [`SpatialWorld::query_batch`].
pub struct SoaBoxes64<'a> {
    pub min_x: &'a [f32; 64],
    pub max_x: &'a [f32; 64],
    pub min_y: &'a [f32; 64],
    pub max_y: &'a [f32; 64],
    pub min_z: &'a [f32; 64],
    pub max_z: &'a [f32; 64],
}

/// Mask of the first `limit` lanes of a 64-lane batch; every lane for `limit >= 64`.
#[inline(always)]
pub const fn lanes_below(limit: usize) -> u64 {
    match limit {
        0..64 => (1u64 << limit) - 1,
        _ => u64::MAX,
    }
}

/// 8-wide AVX2 body of [`test_soa_queries_64`], which picks it at runtime.
///
/// # Safety
///
/// The CPU must support AVX2. Every load stays inside the 64-lane arrays for any `limit`.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
pub fn test_soa_queries_64_avx2(
    cmin: [f32; 3],
    cmax: [f32; 3],
    active: u64,
    limit: usize,
    q: &SoaBoxes64<'_>,
) -> u64 {
    use core::arch::x86_64::*;
    // Lanes past `limit` are masked off, so the last group needs no scalar tail.
    let active = active & lanes_below(limit);
    // SAFETY: AVX2 enabled by target_feature; `g <= 56` keeps every 8-lane load inside 64 lanes.
    unsafe {
        let cminx = _mm256_set1_ps(cmin[0]);
        let cmaxx = _mm256_set1_ps(cmax[0]);
        let cminy = _mm256_set1_ps(cmin[1]);
        let cmaxy = _mm256_set1_ps(cmax[1]);
        let cminz = _mm256_set1_ps(cmin[2]);
        let cmaxz = _mm256_set1_ps(cmax[2]);
        let mut out = 0u64;
        for g in (0..limit.min(64)).step_by(8) {
            let byte = (active >> g) & 0xFF;
            if byte != 0 {
                let mx = _mm256_and_ps(
                    _mm256_cmp_ps::<_CMP_LE_OQ>(cminx, _mm256_loadu_ps(q.max_x.as_ptr().add(g))),
                    _mm256_cmp_ps::<_CMP_GE_OQ>(cmaxx, _mm256_loadu_ps(q.min_x.as_ptr().add(g))),
                );
                let my = _mm256_and_ps(
                    _mm256_cmp_ps::<_CMP_LE_OQ>(cminy, _mm256_loadu_ps(q.max_y.as_ptr().add(g))),
                    _mm256_cmp_ps::<_CMP_GE_OQ>(cmaxy, _mm256_loadu_ps(q.min_y.as_ptr().add(g))),
                );
                let mz = _mm256_and_ps(
                    _mm256_cmp_ps::<_CMP_LE_OQ>(cminz, _mm256_loadu_ps(q.max_z.as_ptr().add(g))),
                    _mm256_cmp_ps::<_CMP_GE_OQ>(cmaxz, _mm256_loadu_ps(q.min_z.as_ptr().add(g))),
                );
                let hit8 = _mm256_movemask_ps(_mm256_and_ps(mx, _mm256_and_ps(my, mz))) as u64;
                out |= (hit8 & byte) << g;
            }
        }
        out
    }
}

/// SIMD 4-wide (NEON/SSE2) / 8-wide (AVX2) overlap test of one child AABB `[cmin, cmax]`
/// against up to 64 active query boxes in SoA layout.
#[inline(always)]
pub fn test_soa_queries_64(
    cmin: [f32; 3],
    cmax: [f32; 3],
    active: u64,
    padded: usize,
    q: &SoaBoxes64<'_>,
) -> u64 {
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::*;
        let limit = padded.min(64);
        let mut out = 0u64;
        let mut g = 0usize;
        // SAFETY: NEON is enabled; `g + 4 <= limit <= 64` guarantees every 4-lane load stays in bounds.
        unsafe {
            let lane_bits = vld1q_u32([1u32, 2, 4, 8].as_ptr());
            let cminx = vdupq_n_f32(cmin[0]);
            let cmaxx = vdupq_n_f32(cmax[0]);
            let cminy = vdupq_n_f32(cmin[1]);
            let cmaxy = vdupq_n_f32(cmax[1]);
            let cminz = vdupq_n_f32(cmin[2]);
            let cmaxz = vdupq_n_f32(cmax[2]);
            while g + 4 <= limit {
                let nib = (active >> g) & 0xF;
                if nib != 0 {
                    let mx = vandq_u32(
                        vcleq_f32(cminx, vld1q_f32(q.max_x.as_ptr().add(g))),
                        vcgeq_f32(cmaxx, vld1q_f32(q.min_x.as_ptr().add(g))),
                    );
                    let my = vandq_u32(
                        vcleq_f32(cminy, vld1q_f32(q.max_y.as_ptr().add(g))),
                        vcgeq_f32(cmaxy, vld1q_f32(q.min_y.as_ptr().add(g))),
                    );
                    let mz = vandq_u32(
                        vcleq_f32(cminz, vld1q_f32(q.max_z.as_ptr().add(g))),
                        vcgeq_f32(cmaxz, vld1q_f32(q.min_z.as_ptr().add(g))),
                    );
                    let hit4 = u64::from(vaddvq_u32(vandq_u32(
                        vandq_u32(mx, vandq_u32(my, mz)),
                        lane_bits,
                    )));
                    out |= (hit4 & nib) << g;
                }
                g += 4;
            }
        }
        while g < limit {
            if (active >> g) & 1 != 0
                && cmin[0] <= q.max_x[g]
                && cmax[0] >= q.min_x[g]
                && cmin[1] <= q.max_y[g]
                && cmax[1] >= q.min_y[g]
                && cmin[2] <= q.max_z[g]
                && cmax[2] >= q.min_z[g]
            {
                out |= 1u64 << g;
            }
            g += 1;
        }
        out
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        let limit = padded.min(64);
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime detection confirmed AVX2 support.
            return unsafe { test_soa_queries_64_avx2(cmin, cmax, active, limit, q) };
        }
        use core::arch::x86_64::*;
        let mut out = 0u64;
        let mut g = 0usize;
        // SAFETY: SSE2 is enabled; `g + 4 <= limit <= 64` guarantees every 4-lane load stays in bounds.
        unsafe {
            let cminx = _mm_set1_ps(cmin[0]);
            let cmaxx = _mm_set1_ps(cmax[0]);
            let cminy = _mm_set1_ps(cmin[1]);
            let cmaxy = _mm_set1_ps(cmax[1]);
            let cminz = _mm_set1_ps(cmin[2]);
            let cmaxz = _mm_set1_ps(cmax[2]);
            while g + 4 <= limit {
                let nib = (active >> g) & 0xF;
                if nib != 0 {
                    let mx = _mm_and_ps(
                        _mm_cmple_ps(cminx, _mm_loadu_ps(q.max_x.as_ptr().add(g))),
                        _mm_cmpge_ps(cmaxx, _mm_loadu_ps(q.min_x.as_ptr().add(g))),
                    );
                    let my = _mm_and_ps(
                        _mm_cmple_ps(cminy, _mm_loadu_ps(q.max_y.as_ptr().add(g))),
                        _mm_cmpge_ps(cmaxy, _mm_loadu_ps(q.min_y.as_ptr().add(g))),
                    );
                    let mz = _mm_and_ps(
                        _mm_cmple_ps(cminz, _mm_loadu_ps(q.max_z.as_ptr().add(g))),
                        _mm_cmpge_ps(cmaxz, _mm_loadu_ps(q.min_z.as_ptr().add(g))),
                    );
                    let hit4 = _mm_movemask_ps(_mm_and_ps(mx, _mm_and_ps(my, mz))) as u64;
                    out |= (hit4 & nib) << g;
                }
                g += 4;
            }
        }
        while g < limit {
            if (active >> g) & 1 != 0
                && cmin[0] <= q.max_x[g]
                && cmax[0] >= q.min_x[g]
                && cmin[1] <= q.max_y[g]
                && cmax[1] >= q.min_y[g]
                && cmin[2] <= q.max_z[g]
                && cmax[2] >= q.min_z[g]
            {
                out |= 1u64 << g;
            }
            g += 1;
        }
        out
    }
    #[cfg(not(all(
        feature = "simd",
        any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "x86_64", target_feature = "sse2")
        )
    )))]
    {
        let mut out = 0u64;
        let mut m = active & lanes_below(padded);
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            if cmin[0] <= q.max_x[i]
                && cmax[0] >= q.min_x[i]
                && cmin[1] <= q.max_y[i]
                && cmax[1] >= q.min_y[i]
                && cmin[2] <= q.max_z[i]
                && cmax[2] >= q.min_z[i]
            {
                out |= 1u64 << i;
            }
        }
        out
    }
}
