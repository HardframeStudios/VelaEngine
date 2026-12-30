use crate::{
    GranularMaterial, Kind, MATERIALS, MAX_HEIGHT, Mixture, SHADE_BITS, StaticSand, UNITS_PER_CELL,
};
use glam::Vec2;
use std::{collections::VecDeque, ops::Range};

/// Maximum stable rise and the gentler slope left behind an avalanche, in
/// quanta per axial / diagonal edge. Compute the tangents only at setup.
#[derive(Clone, Copy, Debug)]
pub struct Slopes {
    pub rest: [i32; 2],
    pub moving: [i32; 2],
}

impl Default for Slopes {
    fn default() -> Self {
        Self::degrees(34., 29.)
    }
}
impl Slopes {
    pub fn degrees(rest: f32, moving: f32) -> Self {
        let rise = |angle: f32| {
            let q = angle.to_radians().tan() * UNITS_PER_CELL as f32;
            [
                q.round() as i32,
                (q * std::f32::consts::SQRT_2).round() as i32,
            ]
        };
        Self {
            rest: rise(rest),
            moving: rise(moving),
        }
    }
    pub fn for_material(m: GranularMaterial, pitch: f32) -> Self {
        let mut slopes = Self::degrees(m.repose, m.sliding);
        let bond = (m.cohesion * m.mean_diameter() / pitch).min(1.);
        let step = (bond * UNITS_PER_CELL as f32).round() as i32;
        for edge in &mut slopes.rest {
            *edge = edge.saturating_add(step);
        }
        slopes
    }
    pub fn valid(self) -> bool {
        self.rest
            .into_iter()
            .zip(self.moving)
            .all(|(r, m)| r <= MAX_HEIGHT && (1..=r).contains(&m))
    }
}

/// A transfer in column coordinates. A renderer may sample these events for
/// rolling grains without reading back the surface or tracking every grain.
#[derive(Clone, Copy, Debug)]
pub struct Slide {
    pub from: u32,
    pub to: u32,
    pub units: u32,
    pub pigment: u8,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Step {
    pub visited: usize,
    pub transfers: usize,
    pub moved: u64,
}

/// Half-open sample rectangle. Upload directly out of the strided source
/// grid; a small drop should not upload or relight every longitude.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Patch {
    pub x: Range<u32>,
    pub z: Range<u32>,
}
impl Patch {
    pub fn full([w, h]: [u32; 2]) -> Self {
        Self { x: 0..w, z: 0..h }
    }
    pub fn is_empty(&self) -> bool {
        self.x.is_empty() || self.z.is_empty()
    }
    pub fn len(&self) -> usize {
        self.x.len() * self.z.len()
    }
    pub fn valid(&self, [w, h]: [u32; 2]) -> bool {
        self.x.start <= self.x.end
            && self.x.end <= w
            && self.z.start <= self.z.end
            && self.z.end <= h
    }
}
/// A fixed relief and a mobile layer. Each unsettled column appears in the
/// frontier at most once. Lowering a column can destabilise only its immediate
/// neighbours. Raising one cannot destabilise anything except itself.
pub struct DynamicSand {
    pub bed: StaticSand,
    pub surface: StaticSand,
    pub slopes: [Slopes; MATERIALS],
    pub frontier: VecDeque<u32>,
    pub scheduled: Vec<bool>,
    /// Union of all modified samples since the last drain, including deposits.
    pub dirty: Patch,
    /// Exact number of units deposited, excluding the fixed bed.
    pub units: u64,
}

impl DynamicSand {
    pub fn new(bed: StaticSand, mixture: Mixture) -> Option<Self> {
        let n = bed.grid.len_checked()?;
        if bed.cells.len() != n || !mixture.materials.into_iter().all(GranularMaterial::valid) {
            return None;
        }
        let slopes = mixture
            .materials
            .map(|m| Slopes::for_material(m, bed.grid.spacing));
        if !slopes.into_iter().all(Slopes::valid) {
            return None;
        }
        Some(Self {
            surface: bed.clone(),
            bed,
            slopes,
            frontier: VecDeque::with_capacity(n),
            scheduled: vec![false; n],
            dirty: Patch::default(),
            units: 0,
        })
    }
    /// Edit an entire material profile, not just a feed. Only weakening a
    /// profile can destabilise an existing pile; then wake its mobile cells.
    pub fn set_material(&mut self, kind: Kind, material: GranularMaterial) -> bool {
        let next = Slopes::for_material(material, self.surface.grid.spacing);
        if !material.valid() || !next.valid() {
            return false;
        }
        let old = std::mem::replace(&mut self.slopes[kind as usize], next);
        if next
            .rest
            .into_iter()
            .zip(old.rest)
            .any(|(new, old)| new < old)
        {
            for (i, (&top, &base)) in self.surface.cells.iter().zip(&self.bed.cells).enumerate() {
                if top >> 8 > base >> 8 && Kind::of(top as u8) == kind && !self.scheduled[i] {
                    self.scheduled[i] = true;
                    self.frontier.push_back(i as u32);
                }
            }
        }
        true
    }
    pub fn slopes_for(&self, pigment: u8) -> Slopes {
        self.slopes[(pigment >> SHADE_BITS) as usize]
    }
    /// Drop the relief, work queue and flags, keeping the very same allocation
    /// as a stand-alone surface. No baking, conversion or resampling.
    pub fn freeze(self) -> StaticSand {
        self.surface
    }
    pub fn volume(&self) -> f64 {
        self.units as f64 * self.surface.grid.unit_volume()
    }
    pub fn take_dirty(&mut self) -> Patch {
        std::mem::take(&mut self.dirty)
    }
    pub fn wake(&mut self, i: u32) {
        let bit = &mut self.scheduled[i as usize];
        if !*bit {
            *bit = true;
            self.frontier.push_back(i);
        }
    }
    pub fn mark_changed(&mut self, i: u32) {
        let w = self.surface.grid.size[0];
        let (x, z) = (i % w, i / w);
        let area = &mut self.dirty;
        if area.is_empty() {
            *area = Patch {
                x: x..x + 1,
                z: z..z + 1,
            };
        } else {
            area.x.start = area.x.start.min(x);
            area.x.end = area.x.end.max(x + 1);
            area.z.start = area.z.start.min(z);
            area.z.end = area.z.end.max(z + 1);
        }
    }
    /// Add material at a world-space point. Returns accepted units; points
    /// outside the closed patch collect at the rim. Zero never wakes a cell.
    pub fn deposit(&mut self, xz: Vec2, units: u32, pigment: u8) -> u32 {
        if !xz.is_finite() {
            return 0;
        }
        self.add(self.surface.grid.index(xz), units, pigment)
    }
    pub fn add(&mut self, i: u32, units: u32, pigment: u8) -> u32 {
        let Some(cell) = self.surface.cells.get_mut(i as usize) else {
            return 0;
        };
        let height = *cell >> 8;
        let accepted = units.min((MAX_HEIGHT - height) as u32);
        if accepted != 0 {
            *cell = ((height + accepted as i32) << 8) | i32::from(pigment);
            self.units += u64::from(accepted);
            self.mark_changed(i);
            self.wake(i);
        }
        accepted
    }
    /// Row-major neighbours; at a closed edge replicate the centre rather than
    /// wrapping a column onto the opposite bank. Axial edges come first.
    #[inline]
    pub fn neighbours(&self, i: u32) -> [u32; 8] {
        let [w, h] = self.surface.grid.size;
        let x = i % w;
        if self.surface.grid.topology == crate::Topology::Globe && (x == 0 || x + 1 == w) {
            let west = if x == 0 { w - 1 } else { x - 1 };
            let east = if x + 1 == w { 0 } else { x + 1 };
            let row = i - x;
            let back = row.saturating_sub(w);
            let front = (row + w).min(w * (h - 1));
            return [
                row + west,
                row + east,
                back + x,
                front + x,
                back + west,
                front + east,
                back + east,
                front + west,
            ];
        }
        let left = u32::from(x > 0);
        let right = u32::from(x + 1 < w);
        let back = if i >= w { i - w } else { i };
        let front = if i < w * (h - 1) { i + w } else { i };
        [
            i - left,
            i + right,
            back,
            front,
            back - left,
            front + right,
            back + right,
            front - left,
        ]
    }
    /// Cheapest outlet in each distance class. A reduction tree leaves the
    /// four independent comparisons available to the CPU at once. Vary the
    /// tie order by column so a flat bed has no global preferred direction.
    #[inline]
    pub fn outlets(&self, i: u32) -> [(u32, i32); 2] {
        let around = self.neighbours(i);
        let heights = &self.surface.cells;
        let lower = |a: (u32, i32), b: (u32, i32)| if a.1 < b.1 { a } else { b };
        let lowest = |k: usize| {
            let a = |slot| {
                let n = around[k + slot];
                (n, heights[n as usize] >> 8)
            };
            let flip = i.wrapping_mul(0x9e37_79b9) >> 30;
            let x = lower(a(0), a(1));
            let y = lower(a(2), a(3));
            let best = lower(x, y);
            let alternate = a(flip as usize);
            if best.1 == alternate.1 {
                alternate
            } else {
                best
            }
        };
        [lowest(0), lowest(4)]
    }
    #[inline]
    pub fn downhill(&self, i: u32, critical: [i32; 2]) -> Option<(u32, usize)> {
        let [(a, x), (b, y)] = self.outlets(i);
        let top = self.surface.cells[i as usize] >> 8;
        let axial = x + critical[0];
        let diagonal = y + critical[1];
        if axial <= diagonal {
            (top > axial).then_some((a, 0))
        } else {
            (top > diagonal).then_some((b, 1))
        }
    }
    /// Walk a rolling parcel to the toe, leaving only the volume needed to
    /// fill each local depression to the flowing gradient. This replaces many
    /// rounds of diffusion through the pile. The remaining material enters the
    /// regular frontier if the work cap is reached.
    pub fn land(
        &mut self,
        parcel: u32,
        units: u32,
        pigment: u8,
        runout: u32,
        mut trace: impl FnMut(Slide),
    ) -> u32 {
        if units == 0 || parcel as usize >= self.surface.cells.len() {
            return 0;
        }
        let mut i = parcel;
        let Slopes { rest, moving } = self.slopes_for(pigment);
        let axial = (rest[0] + moving[0]) / 2;
        let diagonal = (rest[1] + moving[1]) / 2;
        let mut left = units;
        let seed = (self.units as u32).wrapping_mul(0x9e37_79b9);
        for _ in 0..runout {
            let [(a, x), (b, y)] = self.outlets(i);
            // Interpolate between compass directions: rise² + transverse² =
            // slope². Dither the path in proportion to its transverse velocity;
            // always choosing the nearest octant cuts facets into round heaps.
            let across = x - y;
            let (j, limit) = if across <= 0 {
                (a, x + axial)
            } else if 2 * across >= diagonal {
                (b, y + diagonal)
            } else {
                let rise = ((axial as f32).powi(2) - (across as f32).powi(2)).sqrt();
                let turn = (seed ^ i.wrapping_mul(0x85eb_ca6b)) as f32 / 4294967296.;
                let next = if turn * rise < across as f32 { b } else { a };
                (next, (x + rise as i32).min(y + diagonal))
            };
            if j == i {
                break;
            }
            let top = self.surface.cells[i as usize] >> 8;
            let room = (limit.min(MAX_HEIGHT) - top).max(0) as u32;
            let fill = left.min(room);
            if fill != 0 {
                // Already stable against every neighbour; no frontier entry.
                self.surface.cells[i as usize] = ((top + fill as i32) << 8) | i32::from(pigment);
                self.mark_changed(i);
                self.units += u64::from(fill);
                left -= fill;
                if left == 0 {
                    return units;
                }
            }
            if top + fill as i32 <= self.surface.cells[j as usize] >> 8 {
                break;
            }
            trace(Slide {
                from: i,
                to: j,
                units: left,
                pigment,
            });
            i = j;
        }
        units - left + self.add(i, left, pigment)
    }
    /// One bounded work slice. Re-enqueued cells wait for the next sweep;
    /// unvisited cells retain priority. No allocation or scan when sleeping.
    pub fn step(&mut self, budget: usize, mut trace: impl FnMut(Slide)) -> Step {
        let mut stats = Step {
            visited: budget.min(self.frontier.len()),
            ..Step::default()
        };
        if stats.visited == 0 {
            return stats;
        }
        for _ in 0..stats.visited {
            let Some(i) = self.frontier.pop_front() else {
                break;
            };
            let src = i as usize;
            self.scheduled[src] = false;
            let cell = self.surface.cells[src];
            let slopes = self.slopes_for(cell as u8);
            let Some((j, kind)) = self.downhill(i, slopes.rest) else {
                continue;
            };
            let dst = j as usize;
            let top = cell >> 8;
            let floor = self.bed.cells[src] >> 8;
            let low = self.surface.cells[dst] >> 8;
            // Move half the excess: the source drops while the destination rises.
            // Even the last quantum moves downhill by >= 2, so potential strictly falls.
            let amount = (top - floor).min((top - low - slopes.moving[kind] + 1) / 2);
            if amount <= 0 {
                continue;
            }
            let pigment = cell as u8;
            let next = top - amount;
            self.surface.cells[src] = if next == floor {
                self.bed.cells[src]
            } else {
                (next << 8) | i32::from(pigment)
            };
            self.surface.cells[dst] = ((low + amount) << 8) | i32::from(pigment);
            self.mark_changed(i);
            self.mark_changed(j);
            if next != floor {
                self.wake(i);
            }
            self.wake(j);
            for (edge, n) in self.neighbours(i).into_iter().enumerate() {
                let neighbour = self.surface.cells[n as usize];
                let other = neighbour >> 8;
                if other - next > self.slopes_for(neighbour as u8).rest[edge >> 2]
                    && other > self.bed.cells[n as usize] >> 8
                {
                    self.wake(n);
                }
            }
            stats.moved += amount as u64;
            stats.transfers += 1;
            trace(Slide {
                from: i,
                to: j,
                units: amount as u32,
                pigment,
            });
        }
        stats
    }
}
