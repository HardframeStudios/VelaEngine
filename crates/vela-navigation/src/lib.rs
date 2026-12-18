//! Weighted, eight-way A* on the XZ plane. Zero is blocked; other bytes
//! multiply entry cost. Bake obstacle clearance for the agent's radius.
use glam::Vec2;
use std::{cmp::Reverse, collections::BinaryHeap};
pub mod target;
pub use target::nearest;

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

#[derive(Default, Clone, Copy)]
pub struct Visit {
    pub epoch: u32,
    pub cost: u64,
    pub parent: u32,
}
/// Reuse one workspace for many agents. Epochs avoid clearing the map per query.
pub struct Pathfinder {
    pub frontier: BinaryHeap<Reverse<(u64, u64, u32)>>,
    pub visited: Vec<Visit>,
    pub epoch: u32,
    pub expanded: usize,
}
impl Pathfinder {
    pub fn new(grid: &NavGrid) -> Self {
        Self {
            frontier: BinaryHeap::with_capacity(grid.costs.len().min(1024)),
            visited: vec![Visit::default(); grid.costs.len()],
            epoch: 0,
            expanded: 0,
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
        self.frontier.clear();
        if !grid.open(start) || !grid.open(goal) {
            return None;
        }
        let source = grid.index(start)? as u32;
        let dest = grid.index(goal)? as u32;
        let width = grid.size[0];
        let cell = |i: u32| [i % width, i / width];
        let estimate = |[x, y]: Cell| {
            let dx = u64::from(x.abs_diff(goal[0]));
            let dy = u64::from(y.abs_diff(goal[1]));
            10 * dx.max(dy) + 4 * dx.min(dy)
        };
        self.visited.resize(grid.costs.len(), Visit::default());
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.visited.fill(Visit::default());
            self.epoch = 1;
        }
        let epoch = self.epoch;
        self.visited[source as usize] = Visit {
            epoch,
            cost: 0,
            parent: source,
        };
        let h = estimate(start);
        self.frontier.push(Reverse((h, h, source)));
        while let Some(Reverse((f, h, index))) = self.frontier.pop() {
            let cost = f - h;
            if self.visited[index as usize].cost != cost {
                continue;
            }
            self.expanded += 1;
            if index == dest {
                let mut i = index;
                while i != source {
                    route.cells.push(cell(i));
                    i = self.visited[i as usize].parent;
                }
                route.cells.push(start);
                route.cells.reverse();
                route.next = 1;
                return Some(cost);
            }
            let [x, y] = cell(index);
            for [dx, dy] in [
                [1, 0],
                [0, 1],
                [-1, 0],
                [0, -1],
                [1, 1],
                [1, -1],
                [-1, 1],
                [-1, -1],
            ] {
                let nx = x.wrapping_add_signed(dx);
                let ny = y.wrapping_add_signed(dy);
                let Some(i) = grid.index([nx, ny]) else {
                    continue;
                };
                let weight = grid.costs[i];
                let diagonal = dx != 0 && dy != 0;
                if weight == 0 || (diagonal && (!grid.open([x, ny]) || !grid.open([nx, y]))) {
                    continue;
                }
                let next = cost + u64::from(weight) * if diagonal { 14 } else { 10 };
                let visit = &mut self.visited[i];
                if visit.epoch == epoch && visit.cost <= next {
                    continue;
                }
                *visit = Visit {
                    epoch,
                    cost: next,
                    parent: index,
                };
                let h = estimate([nx, ny]);
                self.frontier.push(Reverse((next + h, h, i as u32)));
            }
        }
        None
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
