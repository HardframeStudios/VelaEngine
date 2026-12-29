//! Moving detail windows. The brush and skirt can move every frame, but the
//! grid moves in integral strips. Only new strips need procedural geology.
use super::{
    experiment::{Carry, Detail},
    planet::{Planet, noise, slip, smooth},
};
use std::ops::Range;
use vela::{
    glam::{Vec2, Vec3Swizzles},
    gpu::sand::SectorSkirt,
    sand::{DynamicSand, Grid, Kind, Patch, StaticSand},
};

/// Fractions of a window width. Leave a band wider than the scroll step
/// outside the visible rim, including the filter footprint for lighting.
pub const SCROLL: f32 = 0.10;
pub const ENTER: f32 = 1.2;
pub const EXIT: f32 = 1.65;
pub const LIFT: f32 = 0.009;

pub fn skirt(grid: Grid, focus: Vec2, range: f32) -> SectorSkirt {
    let span = grid.spacing * (grid.size[0] - 1) as f32;
    let depth = span * LIFT * 1.5;
    let outer = span * (0.47 - SCROLL);
    let p = Vec2::new(grid.longitude(focus.x), focus.y);
    SectorSkirt {
        center: p.clamp(grid.origin + outer, grid.end() - outer),
        inner: span * 0.24,
        outer,
        depth,
        sink: depth * smooth(0.9, ENTER, range / span),
    }
}

impl Planet {
    /// Stable in planet coordinates: shifting the window never changes the
    /// phase of a ridge, even when longitude wraps through the date line.
    pub fn refine(self, base: &StaticSand, grid: Grid, p: Vec2) -> (f32, u8) {
        let span = grid.spacing * (grid.size[0] - 1) as f32;
        let world = grid.world(p, 0.);
        let q = world / span;
        let p = if grid.chart() == base.grid.chart() {
            p
        } else {
            base.grid.local(world).xz()
        };
        let wobble = noise(q * 14.);
        let grit = noise(q * 63.);
        // Warp the inherited contacts to avoid magnifying rectangular cells.
        let drift = Vec2::new(wobble + 0.37 * grit, grit - 0.53 * wobble);
        let source = base.grid.index(p + drift * (0.54 * base.grid.spacing));
        let material = base.cells[source as usize] as u8;
        let phase = q.dot(self.wind) * 18. + wobble * 0.62 + grit * 0.063;
        let relief = match Kind::of(material) {
            Kind::Basalt | Kind::Loam => 0.45 + 0.21 * grit + 0.16 * wobble,
            _ => {
                let ridge = slip(phase, 0.71 + 0.08 * wobble);
                let secondary = slip(phase * 3.8 + grit * 0.48, 0.69);
                0.14 + 0.63 * ridge + 0.18 * secondary + 0.10 * grit
            }
        };
        (base.sample(p) + span * LIFT * relief, material)
    }
}

#[derive(Clone, Copy)]
pub struct Shift {
    pub grid: Grid,
    pub delta: [i32; 2],
}
impl Shift {
    pub fn new(old: Grid, offset: Vec2) -> Self {
        let cells = (offset / old.spacing).round();
        Self {
            grid: Grid {
                origin: old.origin + cells * old.spacing,
                ..old
            },
            delta: cells.to_array().map(|v| v as i32),
        }
    }
    pub fn remap(self, i: u32) -> Option<u32> {
        let [w, h] = self.grid.size;
        let [dx, dz] = self.delta;
        let x = (i % w).wrapping_add_signed(-dx);
        let z = (i / w).wrapping_add_signed(-dz);
        (x < w && z < h).then(|| z * w + x)
    }
    /// Corresponding contiguous runs in the old and new buffers.
    pub fn overlap(self) -> impl Iterator<Item = (Range<usize>, Range<usize>)> {
        let [w, h] = self.grid.size.map(|n| n as usize);
        let [dx, dz] = self.delta;
        let old = dz.max(0) as usize * w + dx.max(0) as usize;
        let new = (-dz).max(0) as usize * w + (-dx).max(0) as usize;
        let n = w.saturating_sub(dx.unsigned_abs() as usize);
        (0..h.saturating_sub(dz.unsigned_abs() as usize)).map(move |row| {
            let a = old + row * w;
            let b = new + row * w;
            (a..a + n, b..b + n)
        })
    }
    /// Stage first so a large change in elevation can fall back to a fresh
    /// datum without disturbing a single parcel or partially moving a grid.
    pub fn stage(
        self,
        staging: &mut Vec<i32>,
        bed: &StaticSand,
        base: &StaticSand,
        planet: Planet,
    ) -> Option<()> {
        staging.clear();
        let fill = |out: &mut Vec<i32>, end| {
            for i in out.len()..end {
                let (h, tag) = planet.refine(base, self.grid, self.grid.position(i as u32));
                out.push(self.grid.pack(h, tag)?);
            }
            Some(())
        };
        for (old, new) in self.overlap() {
            fill(staging, new.start)?;
            staging.extend_from_slice(&bed.cells[old]);
        }
        fill(staging, bed.cells.len())
    }
    pub fn apply(self, staging: &mut Vec<i32>, field: &mut DynamicSand) {
        // Rotate the three allocations. Keep both the locked bed and the
        // overlying material verbatim throughout the overlap.
        std::mem::swap(staging, &mut field.bed.cells);
        std::mem::swap(staging, &mut field.surface.cells);
        field.surface.cells.copy_from_slice(&field.bed.cells);
        for (old, new) in self.overlap() {
            field.surface.cells[new].copy_from_slice(&staging[old]);
        }
        field.scheduled.fill(false);
        field.frontier.retain_mut(|i| {
            let Some(j) = self.remap(*i) else {
                return false;
            };
            *i = j;
            field.scheduled[j as usize] = true;
            true
        });
        field.bed.grid = self.grid;
        field.surface.grid = self.grid;
        field.dirty = Patch::full(self.grid.size);
    }
}

/// Restrict only the mobile thickness leaving a window. Never fold the
/// procedural dunes or interpolation error into the coarse volume.
pub fn retire(
    child: &mut DynamicSand,
    parent: &mut DynamicSand,
    carry: &mut Carry,
    shift: Option<Shift>,
    unit: u64,
    detail: Detail,
    runout: u32,
) -> u64 {
    if child.units == 0 {
        return 0;
    }
    let coarse = unit * u64::from(detail.refinement).pow(3);
    let mut rejected = 0;
    let fine = &child.surface;
    for (i, (&top, &bed)) in fine.cells.iter().zip(&child.bed.cells).enumerate() {
        let units = (top >> 8) - (bed >> 8);
        if units == 0 || shift.is_some_and(|s| s.remap(i as u32).is_some()) {
            continue;
        }
        child.units -= units as u64;
        carry.deposited += units as u64 * unit;
        if carry.deposited >= coarse {
            let p = fine.grid.position(i as u32);
            let index = parent
                .surface
                .grid
                .index(fine.grid.reproject(p, parent.surface.grid.chart()));
            let n = (carry.deposited / coarse) as u32;
            carry.deposited %= coarse;
            let placed = parent.land(index, n, top as u8, runout, |_| {});
            rejected += u64::from(n - placed) * coarse;
        }
    }
    rejected
}
