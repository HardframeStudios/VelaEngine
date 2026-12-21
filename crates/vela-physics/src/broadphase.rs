//! Four-way median BVH. Immutable between rebuilds; keep small moving sets in
//! `dynamic`. Query visitors use only the bounded traversal stack, never a Vec.
use crate::{Aabb, Shape};
use glam::Vec3;

#[derive(Clone, Copy, Debug)]
pub struct Collider {
    pub id: u32,
    pub layers: u32,
    pub shape: Shape,
}
impl Collider {
    pub fn new(id: u32, shape: Shape) -> Self {
        Self {
            id,
            shape,
            layers: u32::MAX,
        }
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
            let node = &self.nodes[unsafe { stack[len].assume_init() }];
            let mut hits = node.bounds.mask(min, max) & ((1 << node.count) - 1);
            if node.leaf {
                while hits != 0 {
                    let lane = hits.trailing_zeros() as usize;
                    hits &= hits - 1;
                    let c = &self.colliders[node.links[lane]];
                    if filter.accepts(c) {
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
            let node = &self.nodes[idx];
            let mut hits = node.bounds.mask(min, max) & ((1 << node.count) - 1);
            if node.leaf {
                while hits != 0 {
                    let lane = hits.trailing_zeros() as usize;
                    hits &= hits - 1;
                    let c = &self.colliders[node.links[lane]];
                    if filter.accepts(c) {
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
}
