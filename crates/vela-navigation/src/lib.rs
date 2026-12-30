//! Weighted, eight-way A* on the XZ plane. Zero is blocked; other bytes
//! multiply entry cost. Bake obstacle clearance for the agent's radius.
use glam::Vec2;
pub mod target;
pub use target::nearest;

/// Number of cyclic Dial buckets. Every edge raises `f = g + h` by at most
/// `14 * 255 + 14 = 3584 < 4096`, so all active frontier costs fit in one ring.
pub const BUCKET_COUNT: usize = 4096;
pub const BUCKET_MASK: usize = BUCKET_COUNT - 1;
pub const BUCKET_WORDS: usize = BUCKET_COUNT / 64;
/// Sentinel terminating a bucket's intrusive LIFO list.
pub const NONE: u32 = u32::MAX;
/// Grids up to this cell count cannot overflow `u32` path costs (`1_000_000 * 3584 < u32::MAX`).
pub const FAST_CELL_LIMIT: usize = 1_000_000;

pub type Cell = [u32; 2];
#[derive(Clone, Debug)]
pub struct NavGrid {
    pub size: Cell,
    pub origin: Vec2,
    pub spacing: f32,
    pub costs: Vec<u8>,
}
impl NavGrid {
    pub fn new(size: Cell, spacing: f32) -> Option<Self> {
        let count = size[0].checked_mul(size[1])?;
        if count == 0 || spacing <= 0. || !(size[0].max(size[1]) as f32 * spacing).is_finite() {
            return None;
        }
        Some(Self {
            size,
            spacing,
            origin: Vec2::ZERO,
            costs: vec![1; count as usize],
        })
    }
    pub fn index(&self, [x, y]: Cell) -> Option<usize> {
        (x < self.size[0] && y < self.size[1]).then(|| (y * self.size[0] + x) as usize)
    }
    #[inline]
    pub fn cell(&self, point: Vec2) -> Option<Cell> {
        // Widen before subtracting an offset or dividing by a non-unit
        // spacing: f32 can round the last point inside a cell into its neighbor.
        if !point.cmpge(self.origin).all() {
            return None;
        }
        let cell = if self.spacing == 1. && self.origin == Vec2::ZERO {
            [point.x as u32, point.y as u32]
        } else {
            #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
            {
                self.offset_cell_neon(point)
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            {
                if std::arch::is_x86_feature_detected!("sse4.1")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    // SAFETY: runtime detection established SSE4.1 and FMA.
                    unsafe { self.offset_cell_sse41_fma(point) }
                } else {
                    self.offset_cell_scalar(point)
                }
            }
            #[cfg(not(any(
                all(feature = "simd", target_arch = "aarch64", target_feature = "neon"),
                all(feature = "simd", target_arch = "x86_64")
            )))]
            {
                self.offset_cell_scalar(point)
            }
        };
        self.index(cell).map(|_| cell)
    }
    /// For points at or above the origin. Even f64 can lose a tiny negative
    /// coordinate when subtracting the origin. Keep the subtraction residual
    /// and test the side of the nearest grid line with one fused operation.
    #[inline]
    pub fn offset_cell_scalar(&self, point: Vec2) -> Cell {
        let step = f64::from(self.spacing);
        std::array::from_fn(|i| {
            let p = f64::from(point[i]);
            let o = f64::from(self.origin[i]);
            let high = p - o;
            let line = (high / step).round_ties_even();
            let low = if p.abs() >= o.abs() {
                (p - high) - o
            } else {
                p - (high + o)
            };
            let below = (-line).mul_add(step, high) + low < 0.;
            (line - f64::from(below)) as u32
        })
    }

    /// Classify both axes in parallel, with the same residual as the scalar path.
    ///
    /// # Safety
    /// The CPU must support SSE4.1 and FMA.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[target_feature(enable = "sse4.1,fma")]
    pub fn offset_cell_sse41_fma(&self, point: Vec2) -> Cell {
        use std::arch::x86_64::*;
        let p = _mm_set_pd(f64::from(point.y), f64::from(point.x));
        let o = _mm_set_pd(f64::from(self.origin.y), f64::from(self.origin.x));
        let step = _mm_set1_pd(f64::from(self.spacing));
        let high = _mm_sub_pd(p, o);
        let line = _mm_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm_div_pd(
            high, step,
        ));
        let abs_mask = _mm_castsi128_pd(_mm_set1_epi64x(i64::MAX));
        let ge = _mm_cmpge_pd(_mm_and_pd(p, abs_mask), _mm_and_pd(o, abs_mask));
        let near = _mm_sub_pd(_mm_sub_pd(p, high), o);
        let far = _mm_sub_pd(p, _mm_add_pd(high, o));
        let low = _mm_blendv_pd(far, near, ge);
        let residual = _mm_add_pd(_mm_fnmadd_pd(line, step, high), low);
        let below = _mm_cmplt_pd(residual, _mm_setzero_pd());
        let adjust = _mm_and_pd(below, _mm_set1_pd(1.));
        let cell = _mm_sub_pd(line, adjust);
        let mut out = [0f64; 2];
        // SAFETY: `out` holds exactly the two f64 lanes stored by this 128-bit write.
        unsafe {
            _mm_storeu_pd(out.as_mut_ptr(), cell);
        }
        [out[0] as u32, out[1] as u32]
    }

    /// Classify both axes in parallel, with the same residual as the scalar path.
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    #[inline]
    pub fn offset_cell_neon(&self, point: Vec2) -> Cell {
        use std::arch::aarch64::*;
        // SAFETY: NEON is enabled at compile time. Each unaligned load reads
        // exactly the two initialized f32s in its array.
        unsafe {
            let p = vcvt_f64_f32(vld1_f32(point.to_array().as_ptr()));
            let o = vcvt_f64_f32(vld1_f32(self.origin.to_array().as_ptr()));
            let step = vdupq_n_f64(f64::from(self.spacing));
            let high = vsubq_f64(p, o);
            let line = vrndnq_f64(vdivq_f64(high, step));
            let low = vbslq_f64(
                vcageq_f64(p, o),
                vsubq_f64(vsubq_f64(p, high), o),
                vsubq_f64(p, vaddq_f64(high, o)),
            );
            let residual = vaddq_f64(vfmsq_f64(high, line, step), low);
            let adjust = vbslq_f64(vcltzq_f64(residual), vdupq_n_f64(1.), vdupq_n_f64(0.));
            let cell = vqmovn_u64(vcvtq_u64_f64(vsubq_f64(line, adjust)));
            [vget_lane_u32::<0>(cell), vget_lane_u32::<1>(cell)]
        }
    }

    pub fn center(&self, [x, y]: Cell) -> Vec2 {
        self.origin + (Vec2::new(x as f32, y as f32) + Vec2::splat(0.5)) * self.spacing
    }
    pub fn set(&mut self, cell: Cell, cost: u8) -> bool {
        let Some(i) = self.index(cell) else {
            return false;
        };
        self.costs[i] = cost;
        true
    }
    pub fn open(&self, cell: Cell) -> bool {
        self.index(cell).is_some_and(|i| self.costs[i] != 0)
    }
}

/// One pushed frontier entry in a Dial bucket's intrusive LIFO list.
#[derive(Clone, Copy, Debug, Default)]
pub struct BucketNode {
    pub cell: u32,
    pub next: u32,
}

#[derive(Default, Clone, Copy)]
pub struct Visit {
    pub epoch: u32,
    pub cost: u64,
    pub parent: u32,
}
/// Integer cost representation (`u32` compact or `u64` wide) used by [`VisitTable`].
pub trait PathCost: Copy {
    const ZERO: Self;
    fn into_u64(self) -> u64;
    fn add_step(self, weight: u8, mult: u32) -> Self;
    fn octile(dx: u32, dy: u32) -> Self;
    fn bucket(self, h: Self) -> usize;
}

impl PathCost for u32 {
    const ZERO: Self = 0;
    #[inline(always)]
    fn into_u64(self) -> u64 {
        u64::from(self)
    }
    #[inline(always)]
    fn add_step(self, weight: u8, mult: u32) -> Self {
        self + u32::from(weight) * mult
    }
    #[inline(always)]
    fn octile(dx: u32, dy: u32) -> Self {
        10 * dx.max(dy) + 4 * dx.min(dy)
    }
    #[inline(always)]
    fn bucket(self, h: Self) -> usize {
        ((self + h) as usize) & BUCKET_MASK
    }
}

impl PathCost for u64 {
    const ZERO: Self = 0;
    #[inline(always)]
    fn into_u64(self) -> u64 {
        self
    }
    #[inline(always)]
    fn add_step(self, weight: u8, mult: u32) -> Self {
        self + u64::from(weight) * u64::from(mult)
    }
    #[inline(always)]
    fn octile(dx: u32, dy: u32) -> Self {
        let dx = u64::from(dx);
        let dy = u64::from(dy);
        10 * dx.max(dy) + 4 * dx.min(dy)
    }
    #[inline(always)]
    fn bucket(self, h: Self) -> usize {
        ((self + h) as usize) & BUCKET_MASK
    }
}

/// Epoch-keyed visit table backing [`search_buckets`].
pub trait VisitTable {
    type Cost: PathCost;
    fn mark_source(&mut self, source: u32);
    fn relax(&mut self, index: usize, cost: Self::Cost, parent: u32) -> bool;
    fn take_open(&mut self, index: usize) -> Option<Self::Cost>;
    fn parent(&self, index: usize) -> u32;
}

/// Compact `u32`-cost visit table (`8 B/cell` hot `(epoch << 32) | !cost` + `4 B/cell` cold parent).
pub struct CompactVisits<'a> {
    pub cells: &'a mut [u64],
    pub parents: &'a mut [u32],
    pub epoch_hi: u64,
    pub closed_key: u64,
}

impl VisitTable for CompactVisits<'_> {
    type Cost = u32;
    #[inline(always)]
    fn mark_source(&mut self, source: u32) {
        self.cells[source as usize] = self.closed_key;
        self.parents[source as usize] = source;
    }
    #[inline(always)]
    fn relax(&mut self, index: usize, cost: u32, parent: u32) -> bool {
        let key = self.epoch_hi | u64::from(!cost);
        if self.cells[index] >= key {
            return false;
        }
        self.cells[index] = key;
        self.parents[index] = parent;
        true
    }
    #[inline(always)]
    fn take_open(&mut self, index: usize) -> Option<u32> {
        let cost = !(self.cells[index] as u32);
        if cost == 0 {
            return None;
        }
        self.cells[index] = self.closed_key;
        Some(cost)
    }
    #[inline(always)]
    fn parent(&self, index: usize) -> u32 {
        self.parents[index]
    }
}

/// Wide `u64`-cost visit table used when a grid exceeds [`FAST_CELL_LIMIT`] cells.
pub struct WideVisits<'a> {
    pub visited: &'a mut [Visit],
    pub epoch: u32,
}

impl VisitTable for WideVisits<'_> {
    type Cost = u64;
    #[inline(always)]
    fn mark_source(&mut self, source: u32) {
        self.visited[source as usize] = Visit {
            epoch: self.epoch,
            cost: 0,
            parent: source,
        };
    }
    #[inline(always)]
    fn relax(&mut self, index: usize, cost: u64, parent: u32) -> bool {
        let visit = &mut self.visited[index];
        if visit.epoch == self.epoch && visit.cost <= cost {
            return false;
        }
        *visit = Visit {
            epoch: self.epoch,
            cost,
            parent,
        };
        true
    }
    #[inline(always)]
    fn take_open(&mut self, index: usize) -> Option<u64> {
        let cost = self.visited[index].cost;
        if cost == 0 {
            return None;
        }
        self.visited[index].cost = 0;
        Some(cost)
    }
    #[inline(always)]
    fn parent(&self, index: usize) -> u32 {
        self.visited[index].parent
    }
}

/// Validated query endpoints passed to [`search_buckets`].
#[derive(Clone, Copy, Debug)]
pub struct QueryEndpoints {
    pub start: Cell,
    pub goal: Cell,
    pub source: u32,
    pub dest: u32,
    pub total: usize,
}

/// Borrowed cyclic Dial-bucket workspace passed to [`search_buckets`].
pub struct BucketQueue<'a> {
    pub heads: &'a mut [u32; BUCKET_COUNT],
    pub used_mask: &'a mut [u64; BUCKET_WORDS],
    pub used_summary: &'a mut u64,
    pub nodes: &'a mut Vec<BucketNode>,
    pub expanded: &'a mut usize,
    pub inv_width: u64,
}

/// Decode a linear cell index into `(x, y)`.
/// On 64-bit targets uses Lemire's `u128` reciprocal multiply; on `wasm32`
/// (which has no native `u64 * u64 -> u128` instruction) uses native `u32` division.
#[inline(always)]
pub fn decode_cell(idx: u32, width: u32, inv_width: u64) -> (u32, u32) {
    if width <= 1 {
        return (0, idx);
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = inv_width;
        let y = idx / width;
        (idx - y * width, y)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let y = ((u128::from(idx) * u128::from(inv_width)) >> 64) as u32;
        (idx - y * width, y)
    }
}

/// Monomorphized cyclic Dial-bucket A* shared by compact (`u32`) and wide (`u64`) visit tables.
#[inline(never)]
pub fn search_buckets<V: VisitTable>(
    grid: &NavGrid,
    query: QueryEndpoints,
    queue: BucketQueue<'_>,
    mut visits: V,
    route: &mut Route,
) -> Option<u64> {
    let QueryEndpoints {
        start,
        goal,
        source,
        dest,
        total,
    } = query;
    let BucketQueue {
        heads,
        used_mask,
        used_summary: summary_out,
        nodes,
        expanded: expanded_out,
        inv_width,
    } = queue;
    let width = grid.size[0];
    let height = grid.size[1];
    let div_width = |idx: u32| decode_cell(idx, width, inv_width);
    let gx = goal[0];
    let gy = goal[1];

    let mut used_summary = 0u64;
    let costs = &grid.costs[..total];
    let w_usize = width as usize;

    // Expand `source` first so every pushed cell has strictly positive cost (>= 10);
    // closed cells then report `None` from `take_open` for O(1) stale-entry rejection.
    visits.mark_source(source);
    let mut expanded = 1usize;
    let mut cur_b = V::Cost::ZERO.bucket(V::Cost::octile(
        start[0].abs_diff(gx),
        start[1].abs_diff(gy),
    ));
    let mut index = source;
    let mut x = start[0];
    let mut y = start[1];
    let mut cost = V::Cost::ZERO;

    loop {
        let idx = index as usize;
        let mut relax = |ni: usize, next_cost: V::Cost, h: V::Cost| {
            if !visits.relax(ni, next_cost, index) {
                return;
            }
            let nb = next_cost.bucket(h);
            let nwi = nb >> 6;
            let nbit = 1u64 << (nb & 63);
            let push_idx = nodes.len() as u32;
            let word = used_mask[nwi];
            let next_ptr = if (word & nbit) != 0 {
                heads[nb]
            } else {
                used_mask[nwi] = word | nbit;
                used_summary |= 1u64 << nwi;
                NONE
            };
            heads[nb] = push_idx;
            nodes.push(BucketNode {
                cell: ni as u32,
                next: next_ptr,
            });
        };

        let c_e = if x + 1 < width { costs[idx + 1] } else { 0 };
        let c_w = if x > 0 { costs[idx - 1] } else { 0 };
        let c_s = if y + 1 < height {
            costs[idx + w_usize]
        } else {
            0
        };
        let c_n = if y > 0 { costs[idx - w_usize] } else { 0 };
        let dx0 = x.abs_diff(gx);
        let dy0 = y.abs_diff(gy);
        if c_e != 0 {
            let dx_e = (x + 1).abs_diff(gx);
            relax(idx + 1, cost.add_step(c_e, 10), V::Cost::octile(dx_e, dy0));
            if c_s != 0 {
                let c = costs[idx + w_usize + 1];
                if c != 0 {
                    let dy_s = (y + 1).abs_diff(gy);
                    relax(
                        idx + w_usize + 1,
                        cost.add_step(c, 14),
                        V::Cost::octile(dx_e, dy_s),
                    );
                }
            }
            if c_n != 0 {
                let c = costs[idx - w_usize + 1];
                if c != 0 {
                    let dy_n = (y - 1).abs_diff(gy);
                    relax(
                        idx - w_usize + 1,
                        cost.add_step(c, 14),
                        V::Cost::octile(dx_e, dy_n),
                    );
                }
            }
        }
        if c_w != 0 {
            let dx_w = (x - 1).abs_diff(gx);
            relax(idx - 1, cost.add_step(c_w, 10), V::Cost::octile(dx_w, dy0));
            if c_s != 0 {
                let c = costs[idx + w_usize - 1];
                if c != 0 {
                    let dy_s = (y + 1).abs_diff(gy);
                    relax(
                        idx + w_usize - 1,
                        cost.add_step(c, 14),
                        V::Cost::octile(dx_w, dy_s),
                    );
                }
            }
            if c_n != 0 {
                let c = costs[idx - w_usize - 1];
                if c != 0 {
                    let dy_n = (y - 1).abs_diff(gy);
                    relax(
                        idx - w_usize - 1,
                        cost.add_step(c, 14),
                        V::Cost::octile(dx_w, dy_n),
                    );
                }
            }
        }
        if c_s != 0 {
            let dy_s = (y + 1).abs_diff(gy);
            relax(
                idx + w_usize,
                cost.add_step(c_s, 10),
                V::Cost::octile(dx0, dy_s),
            );
        }
        if c_n != 0 {
            let dy_n = (y - 1).abs_diff(gy);
            relax(
                idx - w_usize,
                cost.add_step(c_n, 10),
                V::Cost::octile(dx0, dy_n),
            );
        }

        let (next_index, next_cost) = loop {
            if used_summary == 0 {
                *summary_out = 0;
                *expanded_out = expanded;
                return None;
            }
            let mut wi = cur_b >> 6;
            let mut bit_idx = cur_b & 63;
            let mut word = used_mask[wi];
            if (word & (1u64 << bit_idx)) == 0 {
                let masked = word & (!0u64 << bit_idx);
                if masked != 0 {
                    bit_idx = masked.trailing_zeros() as usize;
                    cur_b = (wi << 6) | bit_idx;
                } else {
                    let next_start = (wi + 1) & (BUCKET_WORDS - 1);
                    let rotated = used_summary.rotate_right(next_start as u32);
                    wi = (next_start + rotated.trailing_zeros() as usize) & (BUCKET_WORDS - 1);
                    word = used_mask[wi];
                    bit_idx = word.trailing_zeros() as usize;
                    cur_b = (wi << 6) | bit_idx;
                }
            }
            let node_idx = heads[cur_b];
            let node = nodes[node_idx as usize];
            if node.next == NONE {
                let next_word = word & !(1u64 << bit_idx);
                used_mask[wi] = next_word;
                if next_word == 0 {
                    used_summary &= !(1u64 << wi);
                }
            } else {
                heads[cur_b] = node.next;
            }

            let cand = node.cell;
            if let Some(cand_cost) = visits.take_open(cand as usize) {
                break (cand, cand_cost);
            }
        };

        expanded += 1;
        if next_index == dest {
            *summary_out = used_summary;
            *expanded_out = expanded;
            let mut i = next_index;
            while i != source {
                let (cx, cy) = div_width(i);
                route.cells.push([cx, cy]);
                i = visits.parent(i as usize);
            }
            route.cells.push(start);
            route.cells.reverse();
            route.next = 1;
            return Some(next_cost.into_u64());
        }
        index = next_index;
        cost = next_cost;
        (x, y) = div_width(index);
    }
}

/// Reuse one workspace for many agents. Epochs avoid clearing the map per query.
pub struct Pathfinder {
    /// Head index in [`Self::nodes`] for each cyclic `f`-cost bucket (`used_mask` gates validity).
    pub heads: Vec<u32>,
    /// Bitset of non-empty buckets (`1 << (b & 63)` in `used_mask[b >> 6]`).
    pub used_mask: [u64; BUCKET_WORDS],
    /// Summary bitset of non-zero words in [`Self::used_mask`] (`1 << wi`).
    pub used_summary: u64,
    /// Flat intrusive node arena reused across queries (zero per-bucket heap allocations).
    pub nodes: Vec<BucketNode>,
    /// Compact hot visit table for grids with `<= FAST_CELL_LIMIT` cells:
    /// `(epoch << 32) | !cost` so one `u64` comparison checks epoch, closed state, and cost.
    pub cells: Vec<u64>,
    /// Cold parent indices paired with [`Self::cells`], written only on relaxation.
    pub parents: Vec<u32>,
    /// Wide `u64`-cost fallback table used only when a grid exceeds [`FAST_CELL_LIMIT`] cells.
    pub visited: Vec<Visit>,
    pub epoch: u32,
    pub expanded: usize,
    pub cached_width: u32,
    pub cached_inv_width: u64,
}
impl Pathfinder {
    pub fn new(grid: &NavGrid) -> Self {
        let width = grid.size[0];
        let cached_inv_width = if width > 1 {
            (u64::MAX / u64::from(width)) + 1
        } else {
            0
        };
        let len = grid.costs.len();
        let (cells, parents, visited) = if len <= FAST_CELL_LIMIT {
            (vec![0; len], vec![0; len], Vec::new())
        } else {
            (Vec::new(), Vec::new(), vec![Visit::default(); len])
        };
        Self {
            heads: vec![NONE; BUCKET_COUNT],
            used_mask: [0; BUCKET_WORDS],
            used_summary: 0,
            nodes: Vec::with_capacity(len.min(4096)),
            cells,
            parents,
            visited,
            epoch: 0,
            expanded: 0,
            cached_width: width,
            cached_inv_width,
        }
    }
    /// Returns travel cost in tenths of a cell. Failure cancels the old route.
    pub fn find(
        &mut self,
        grid: &NavGrid,
        start: Cell,
        goal: Cell,
        route: &mut Route,
    ) -> Option<u64> {
        route.cells.clear();
        route.next = 0;
        self.expanded = 0;
        let width = grid.size[0];
        let height = grid.size[1];
        let total = width.checked_mul(height)? as usize;
        let source_usize = grid.index(start)?;
        let dest_usize = grid.index(goal)?;
        if grid.costs.len() < total || grid.costs[source_usize] == 0 || grid.costs[dest_usize] == 0
        {
            return None;
        }
        let source = source_usize as u32;
        let dest = dest_usize as u32;
        if source == dest {
            self.expanded = 1;
            route.cells.push(start);
            route.next = 1;
            return Some(0);
        }
        if self.heads.len() != BUCKET_COUNT {
            self.heads.resize(BUCKET_COUNT, NONE);
            self.used_mask.fill(0);
            self.used_summary = 0;
        } else {
            while self.used_summary != 0 {
                let wi = self.used_summary.trailing_zeros() as usize;
                self.used_summary &= self.used_summary - 1;
                self.used_mask[wi] = 0;
            }
        }
        self.nodes.clear();
        if width != self.cached_width {
            self.cached_width = width;
            self.cached_inv_width = if width > 1 {
                (u64::MAX / u64::from(width)) + 1
            } else {
                0
            };
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.cells.fill(0);
            self.visited.fill(Visit::default());
            self.epoch = 1;
        }
        let epoch = self.epoch;
        let query = QueryEndpoints {
            start,
            goal,
            source,
            dest,
            total,
        };
        if total <= FAST_CELL_LIMIT {
            if self.cells.len() < total {
                self.cells.resize(total, 0);
            }
            if self.parents.len() < total {
                self.parents.resize(total, 0);
            }
            let Ok(heads): Result<&mut [u32; BUCKET_COUNT], _> =
                self.heads.as_mut_slice().try_into()
            else {
                return None;
            };
            let epoch_hi = u64::from(epoch) << 32;
            let queue = BucketQueue {
                heads,
                used_mask: &mut self.used_mask,
                used_summary: &mut self.used_summary,
                nodes: &mut self.nodes,
                expanded: &mut self.expanded,
                inv_width: self.cached_inv_width,
            };
            let visits = CompactVisits {
                cells: &mut self.cells[..total],
                parents: &mut self.parents[..total],
                epoch_hi,
                closed_key: epoch_hi | u64::from(u32::MAX),
            };
            search_buckets(grid, query, queue, visits, route)
        } else {
            if self.visited.len() < total {
                self.visited.resize(total, Visit::default());
            }
            let Ok(heads): Result<&mut [u32; BUCKET_COUNT], _> =
                self.heads.as_mut_slice().try_into()
            else {
                return None;
            };
            let queue = BucketQueue {
                heads,
                used_mask: &mut self.used_mask,
                used_summary: &mut self.used_summary,
                nodes: &mut self.nodes,
                expanded: &mut self.expanded,
                inv_width: self.cached_inv_width,
            };
            let visits = WideVisits {
                visited: &mut self.visited[..total],
                epoch,
            };
            search_buckets(grid, query, queue, visits, route)
        }
    }
}

#[derive(Clone, Debug)]
pub struct Route {
    pub cells: Vec<Cell>,
    pub next: usize,
}
impl Default for Route {
    fn default() -> Self {
        Self {
            cells: Vec::with_capacity(32),
            next: 0,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Steering {
    Idle,
    Arrived,
    Blocked,
    Move(Vec2),
}
impl Route {
    /// Request at most one straight segment, not a shortcut through a corner.
    /// Feed the actual post-collision position back on the next tick. Replan
    /// if displacement puts the next waypoint more than one grid step away.
    #[inline(always)]
    pub fn steer(&mut self, grid: &NavGrid, position: Vec2, distance: f32) -> Steering {
        if self.cells.is_empty() {
            return Steering::Idle;
        }
        let Some([x, y]) = grid.cell(position) else {
            return Steering::Blocked;
        };
        if self.next == 0 || !(0. ..=f32::MAX).contains(&distance) || !grid.open([x, y]) {
            return Steering::Blocked;
        }
        while let Some(&cell) = self.cells.get(self.next) {
            let [tx, ty] = cell;
            // A one-step segment can touch only its endpoints and, for a
            // diagonal, the two adjoining cells. Match A*'s corner rule.
            if x.abs_diff(tx).max(y.abs_diff(ty)) > 1
                || !grid.open(cell)
                || (x != tx && y != ty && (!grid.open([x, ty]) || !grid.open([tx, y])))
            {
                return Steering::Blocked;
            }
            let delta = if grid.spacing == 1. && grid.origin == Vec2::ZERO && (tx | ty) < 1 << 23 {
                // Half-integer centers are exact here, with at most 1.5
                // units of travel per axis. No world-space conversion needed.
                Vec2::new(tx as f32, ty as f32) + Vec2::splat(0.5) - position
            } else {
                // Rounding can place the waypoint in a different cell. Check
                // the actual f32 landing; shorter steps remain in the same
                // checked rectangle by monotonicity.
                let delta = grid.center(cell) - position;
                if grid.cell(position + delta) != Some(cell) {
                    return Steering::Blocked;
                }
                delta
            };
            let squared = delta.length_squared();
            if !squared.is_normal() {
                // Finite world-space lengths can overflow or underflow when
                // squared. Widen both the arrival and travel comparisons.
                if !delta.is_finite() {
                    return Steering::Blocked;
                }
                let [dx, dy] = delta.to_array().map(f64::from);
                let length = (dx * dx + dy * dy).sqrt();
                if length > f64::from(grid.spacing) * 1e-5 {
                    let scale = (f64::from(distance) / length).min(1.);
                    return Steering::Move(Vec2::new((dx * scale) as f32, (dy * scale) as f32));
                }
            } else if squared > (grid.spacing * 1e-5).powi(2) {
                // Divide once for both axes, and land exactly on short steps.
                return Steering::Move(if squared > distance * distance {
                    delta * (distance / squared.sqrt())
                } else {
                    delta
                });
            }
            self.next += 1;
        }
        Steering::Arrived
    }
}
