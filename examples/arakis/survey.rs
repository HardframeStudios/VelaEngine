//! Nested local windows give the impact site much finer relief without a
//! finer global atlas. Parents sleep between shifts of their children.
use super::{
    experiment::{Detail, Experiment, Flow, Layer, Samples},
    planet::Planet,
    window::{self, Shift},
};
use std::f32::consts::FRAC_PI_2;
use vela::{
    glam::{Vec2, Vec3, Vec3Swizzles},
    sand::{Chart, DynamicSand, Grid, Patch, StaticSand, Topology},
};

impl Experiment {
    pub fn height(&self, p: Vec2) -> f32 {
        let root = self.surface();
        let mut h = root.sample(p);
        if let Layer::Live(f) = &self.layer {
            let p = root.grid.reproject(p, f.sand.surface.grid.chart());
            for layer in f.parents.iter().chain([&f.sand]).skip(1) {
                let g = layer.surface.grid;
                let q = Vec2::new(g.longitude(p.x), p.y);
                if q.cmpge(g.origin).all() && q.cmple(g.end()).all() {
                    let skirt = window::skirt(g, f.focus_point, self.range);
                    h = h.max(layer.surface.sample(q) - skirt.displacement(q));
                }
            }
        }
        h
    }
}

impl Flow {
    /// Count in finest-grid quanta even in orbit. Refining by N along
    /// each axis divides a column's volume quantum by N³.
    pub fn multiplier(&self, detail: Detail) -> u64 {
        if self.sand.surface.grid.topology == Topology::Plate {
            return 1;
        }
        u64::from(detail.refinement).pow(3 * (detail.levels - self.parents.len() as u32))
    }
    pub fn deposited(&self, detail: Detail) -> u64 {
        let ratio = u64::from(detail.refinement).pow(3);
        let mut factor = self.multiplier(detail);
        let mut sum =
            self.sand.units * factor + self.carries.iter().map(|c| c.deposited).sum::<u64>();
        for parent in self.parents.iter().rev() {
            factor *= ratio;
            sum += parent.units * factor;
        }
        sum
    }
    pub fn nozzle(&mut self, planet: Planet, scale: f32, p: Vec2) {
        let reach = planet.radius * scale;
        let source = &mut self.feeders[0];
        source.nozzle.y = self.sand.surface.sample(p) + planet.drop_height * reach;
        source.rate = planet.rate(scale);
        source.radius = planet.aperture * reach;
        // Accelerated time: the normalized ballistic arc lasts the same
        // number of ticks at a survey station and in high orbit.
        source.velocity = Vec3::NEG_Y * (1.4 * reach);
        source.spread = 0.12 * reach;
        self.rain.gravity = 41. * reach;
    }
    /// Keep parcels aloft through a continuous descent. A fast jump to a
    /// remote site lands outstanding volume on its original bed instead.
    pub fn change_chart(&mut self, child: Option<Grid>, ratio: u32) {
        let from = self.sand.surface.grid;
        self.rain.parcels.retain_mut(|p| {
            if let Some(grid) = child
                && let Some(units) = p.units.checked_mul(ratio)
            {
                let mut q = from.reproject(p.position.xz(), grid.chart());
                q.x = grid.longitude(q.x);
                if q.cmpge(grid.origin).all() && q.cmple(grid.end()).all() {
                    if from.chart() != grid.chart() {
                        // Project the horizontal displacement with the parcel.
                        let next = from.reproject((p.position + p.velocity).xz(), grid.chart());
                        p.velocity.x = grid.longitude(next.x) - q.x;
                        p.velocity.z = next.y - q.y;
                    }
                    p.position.x = q.x;
                    p.position.z = q.y;
                    p.units = units;
                    return true;
                }
            }
            let xz = Vec2::new(p.position.x, p.position.z);
            let index = self.sand.surface.grid.index(xz);
            let n = self
                .sand
                .land(index, p.units, p.pigment, self.rain.runout, |_| {});
            self.rejected += u64::from(p.units - n);
            false
        });
        if ratio != 1 || child.is_none() {
            self.traces.clear();
        }
    }
    pub fn restrict(&mut self, detail: Detail) {
        let unit = self.multiplier(detail);
        let Some(mut parent) = self.parents.pop() else {
            return;
        };
        self.change_chart(None, 1);
        let carry = &mut self.carries[self.parents.len()];
        std::mem::swap(&mut self.feeders[0].pending, &mut carry.pending);
        self.rejected += window::retire(
            &mut self.sand,
            &mut parent,
            carry,
            None,
            unit,
            detail,
            self.rain.runout,
        );
        self.sand = parent;
    }
    /// Retain airborne and sliding grains when moving within a level. A
    /// parent can also scroll while the active child is pouring below it.
    pub fn scroll(&mut self, detail: Detail, level: usize, shift: Shift) -> Option<()> {
        let child = self.parents.get(level + 1).unwrap_or(&self.sand);
        shift.stage(
            &mut self.staging,
            &child.bed,
            &self.parents[level].surface,
            detail.planet,
        )?;
        if level + 1 == self.parents.len() {
            self.change_chart(Some(shift.grid), 1);
            self.traces.retain_mut(|trace| {
                let e = &mut trace.event;
                let (Some(from), Some(to)) = (shift.remap(e.from), shift.remap(e.to)) else {
                    return false;
                };
                e.from = from;
                e.to = to;
                true
            });
        }
        let unit = u64::from(detail.refinement).pow(3 * (detail.levels - level as u32 - 1));
        let (parents, children) = self.parents.split_at_mut(level + 1);
        let child = children.first_mut().unwrap_or(&mut self.sand);
        self.rejected += window::retire(
            child,
            &mut parents[level],
            &mut self.carries[level],
            Some(shift),
            unit,
            detail,
            self.rain.runout,
        );
        shift.apply(&mut self.staging, child);
        Some(())
    }
    pub fn focus(&mut self, detail: Detail, samples: Samples, aim: Vec2, range: f32) -> Vec2 {
        let planet = detail.planet;
        let pole = FRAC_PI_2 * planet.radius;
        // Rotate all local levels together. Hysteresis keeps a hovering
        // probe from switching charts at every crossing of 45 degrees.
        let root = self.parents.first().unwrap_or(&self.sand).surface.grid;
        let previous = self.sand.surface.grid.chart();
        let threshold = match previous {
            Chart::Geographic => 0.5 + window::SCROLL,
            Chart::Polar => 0.5 - window::SCROLL,
        };
        let chart = if aim.y.abs() > threshold * pole {
            Chart::Polar
        } else {
            Chart::Geographic
        };
        let site = aim;
        let aim = root.reproject(site, chart);
        let center = |spacing: f32, span: f32, x: f32| {
            let limit = pole - span * 0.5 - spacing;
            Vec2::new(x, aim.y.clamp(-limit, limit))
        };
        self.focus_point = aim;
        // Restrict remote levels before scrolling the remaining charts
        // coarse-to-fine. A child must sample the new part of its parent.
        while !self.parents.is_empty() {
            let grid = self.sand.surface.grid;
            let span = grid.spacing * detail.window_cells as f32;
            let mid = (grid.origin + grid.end()) * 0.5;
            let offset = center(grid.spacing, span, grid.longitude(aim.x)) - mid;
            if previous == chart
                && range < span * window::EXIT
                && offset.abs().max_element() < span * 0.5
            {
                break;
            }
            self.restrict(detail);
        }
        for level in 0..self.parents.len() {
            let grid = self
                .parents
                .get(level + 1)
                .unwrap_or(&self.sand)
                .surface
                .grid;
            let span = grid.spacing * detail.window_cells as f32;
            let mid = (grid.origin + grid.end()) * 0.5;
            let offset = center(grid.spacing, span, grid.longitude(aim.x)) - mid;
            if offset.abs().max_element() < span * window::SCROLL {
                continue;
            }
            let shift = Shift::new(grid, offset);
            if self.scroll(detail, level, shift).is_none() {
                while self.parents.len() > level {
                    self.restrict(detail);
                }
                break;
            }
        }
        while self.parents.len() < detail.levels as usize {
            let base = &self.sand.surface;
            let spacing = base.grid.spacing / detail.refinement as f32;
            let span = spacing * detail.window_cells as f32;
            if range > span * window::ENTER || span + 2. * spacing >= 2. * pole {
                break;
            }
            let meridians = detail.meridians * detail.refinement.pow(self.parents.len() as u32 + 1);
            let mid = center(spacing, span, base.grid.longitude(aim.x));
            let grid = Grid {
                size: [detail.window_cells + 1; 2],
                origin: mid - span * 0.5,
                spacing,
                topology: Topology::Sector {
                    meridians,
                    chart,
                    datum: base.sample(if chart == base.grid.chart() {
                        mid
                    } else {
                        site
                    }),
                },
            };
            let build = StaticSand::new(grid, |p| planet.refine(base, grid, p))
                .and_then(|bed| DynamicSand::new(bed, samples.mixture()));
            let Some(mut local) = build else {
                break;
            };
            let ratio = detail.refinement.pow(3);
            self.change_chart(Some(grid), ratio);
            let carry = &mut self.carries[self.parents.len()];
            std::mem::swap(&mut self.feeders[0].pending, &mut carry.pending);
            local.dirty = Patch::full(grid.size);
            self.parents.push(std::mem::replace(&mut self.sand, local));
        }
        let grid = self.sand.surface.grid;
        if self.parents.is_empty() {
            site
        } else {
            Vec2::new(grid.longitude(aim.x), aim.y).clamp(grid.origin, grid.end())
        }
    }
}
