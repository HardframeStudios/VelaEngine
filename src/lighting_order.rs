//! Near instances first, so that depth rejects what they cover before it is shaded.
use crate::{
    gpu::{Draw, StreamInput},
    view::{Instance, RenderList},
};
use glam::Vec3;

/// Distance classes per batch: each is 1.19x farther than the one before.
pub const CLASSES: usize = 64;

/// Scratch of the per-batch counting sort. Rows keep their order within a class.
#[derive(Default)]
pub struct FrontToBack {
    pub classes: Vec<u8>,
    pub rows: Vec<u32>,
    pub order: Vec<(u8, u32)>,
}

impl FrontToBack {
    #[inline]
    pub fn class(instances: &[Instance], eye: Vec3, row: u32) -> u8 {
        let Some(instance) = instances.get((row & crate::view::lod::ROW_MASK) as usize) else {
            return 0;
        };
        let [a, b, c] = instance.rows;
        let d2 = Vec3::new(a[3], b[3], c[3]).distance_squared(eye);
        // Exponent and top mantissa bit of the squared distance, from 1/16 up.
        ((d2.max(0.0625).to_bits() >> 22) - (0.0625_f32.to_bits() >> 22)).min(63) as u8
    }

    pub fn sort(&mut self, view: &RenderList, input: &StreamInput<'_>) -> &[u32] {
        let eye = view.eye();
        let instances = &view.table.instances;
        self.rows.clear();
        self.rows.extend_from_slice(input.rows);
        for batch in input.batches {
            let (start, end) = (batch.instances.start as usize, batch.instances.end as usize);
            let whole = end - batch.clustered as usize;
            self.sort_range(instances, eye, input.rows, start..whole);
            // CPU cluster runs refer to their instance by position.
            if input.clusters.is_empty() {
                self.sort_range(instances, eye, input.rows, whole..end);
            }
        }
        &self.rows
    }

    fn sort_range(
        &mut self,
        instances: &[Instance],
        eye: Vec3,
        source: &[u32],
        range: std::ops::Range<usize>,
    ) {
        if range.len() < 2 {
            return;
        }
        let source = &source[range.clone()];
        let target = &mut self.rows[range];
        self.classes.clear();
        self.classes
            .extend(source.iter().map(|&row| Self::class(instances, eye, row)));
        let mut next = [0u32; CLASSES + 1];
        for &class in &self.classes {
            next[class as usize + 1] += 1;
        }
        for i in 1..=CLASSES {
            next[i] += next[i - 1];
        }
        for (&row, &class) in source.iter().zip(&self.classes) {
            let slot = &mut next[class as usize];
            target[*slot as usize] = row;
            *slot += 1;
        }
    }

    /// Order the batches of `draws` by their nearest instance.
    pub fn sort_draws(
        &mut self,
        view: &RenderList,
        draws: &mut Vec<Draw>,
        bounds: &mut Vec<([f32; 3], [f32; 3])>,
    ) {
        let eye = view.eye();
        self.order.clear();
        self.order.extend(draws.iter().enumerate().map(|(i, d)| {
            let class = self.rows.get(d.instances.start as usize);
            let class = class.map_or(63, |&row| Self::class(&view.table.instances, eye, row));
            (class, i as u32)
        }));
        self.order.sort_unstable();
        // Apply in place, following cycles would need a second table: the lists are short.
        let mut sorted = Vec::with_capacity(draws.len());
        let mut sorted_bounds = Vec::with_capacity(draws.len());
        for &(_, i) in &self.order {
            let d = &draws[i as usize];
            sorted.push(Draw {
                key: d.key,
                instances: d.instances.clone(),
            });
            sorted_bounds.push(bounds[i as usize]);
        }
        (*draws, *bounds) = (sorted, sorted_bounds);
    }
}
