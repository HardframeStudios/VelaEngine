//! Position-based self-contact for large sets of equal-radius, equal-mass beads.
use crate::Aabb;
use glam::{Vec3, Vec3A};
use std::num::NonZeroU32;

/// A dense grid with sparse clearing. Each cell spans one diameter. The extra
/// layer on all six faces lets every query scan all 27 cells without branches.
/// Positions outside the domain share the outer bins, not a wrapping seam.
#[derive(Debug)]
pub struct SphereGrid {
    pub origin: Vec3A,
    pub diameter: f32,
    /// Padded cell counts in XYZ order. Storage is X-fastest, then Z, then Y.
    pub size: [usize; 3],
    pub heads: Vec<Option<NonZeroU32>>,
    pub next: Vec<Option<NonZeroU32>>,
    pub occupied: Vec<usize>,
}

impl SphereGrid {
    /// Reserve for `capacity` positions. Reuse across ticks, including if the
    /// number of active particles changes. Returns `None` for invalid geometry,
    /// unrepresentable dimensions or an allocation failure.
    pub fn new(bounds: Aabb, radius: f32, capacity: usize) -> Option<Self> {
        let origin = bounds.center - bounds.half;
        let diameter = 2. * radius;
        if !origin.is_finite()
            || !bounds.half.cmpge(Vec3::ZERO).all()
            || !diameter.is_finite()
            || diameter <= 0.
            || capacity > u32::MAX as usize
        {
            return None;
        }
        let extents = (bounds.half / radius).ceil().max(Vec3::ONE);
        let mut size = [0; 3];
        for (n, extent) in size.iter_mut().zip(extents.to_array()) {
            *n = (extent as usize).checked_add(2)?;
        }
        let cells = size.into_iter().try_fold(1usize, usize::checked_mul)?;
        let mut heads = Vec::default();
        heads.try_reserve_exact(cells).ok()?;
        heads.resize(cells, None);
        let mut next = Vec::default();
        next.try_reserve_exact(capacity).ok()?;
        let mut occupied = Vec::default();
        occupied.try_reserve_exact(capacity.min(cells)).ok()?;
        Some(Self {
            origin: origin.into(),
            diameter,
            size,
            heads,
            next,
            occupied,
        })
    }

    #[inline]
    pub fn cell(&self, position: Vec3A) -> usize {
        let p = (position - self.origin) / self.diameter;
        let [width, height, depth] = self.size;
        let x = (p.x as usize).min(width - 3);
        let y = (p.y as usize).min(height - 3);
        let z = (p.z as usize).min(depth - 3);
        ((y + 1) * depth + z + 1) * width + x + 1
    }

    /// One in-place projection pass. Returns candidate pairs, not penetrations.
    /// A bead is inserted after its query: each unordered pair is visited at most
    /// once. Corrections can create new contacts, so rebuild on each solver pass.
    ///
    /// # Panics
    /// If there are more than `u32::MAX` positions.
    pub fn separate(&mut self, points: &mut [Vec3A]) -> usize {
        let diameter = self.diameter;
        self.project(points, |_, _, delta, _| {
            (delta.normalize_or(Vec3A::Y) * diameter - delta) * 0.5
        })
    }

    /// Custom equal-mass response for overlapping pairs. Receives `(i, j,
    /// p[i] - p[j], distance_squared)`; its return value is added to i and
    /// subtracted from j. Return zero to ignore a bonded pair.
    pub fn project(
        &mut self,
        points: &mut [Vec3A],
        mut correction: impl FnMut(usize, usize, Vec3A, f32) -> Vec3A,
    ) -> usize {
        assert!(u32::try_from(points.len()).is_ok());
        for cell in self.occupied.drain(..) {
            self.heads[cell] = None;
        }
        self.next.clear();
        self.next.reserve(points.len());
        self.occupied.reserve(points.len().min(self.heads.len()));
        let [width, _, depth] = self.size;
        let slice = width * depth;
        let mut pairs = 0;
        for i in 0..points.len() {
            let (earlier, rest) = points.split_at_mut(i);
            let mut p = rest[0];
            let cell = self.cell(p);
            let first = cell - slice - width - 1;
            for layer in [first, first + slice, first + 2 * slice] {
                for row in [layer, layer + width, layer + 2 * width] {
                    for &head in &self.heads[row..row + 3] {
                        let mut entry = head;
                        while let Some(id) = entry {
                            let j = id.get() as usize - 1;
                            entry = self.next[j];
                            pairs += 1;
                            let delta = p - earlier[j];
                            let squared = delta.length_squared();
                            if squared < self.diameter * self.diameter {
                                let push = correction(i, j, delta, squared);
                                p += push;
                                earlier[j] -= push;
                            }
                        }
                    }
                }
            }
            rest[0] = p;
            let old = self.heads[cell];
            self.next.push(old);
            if old.is_none() {
                self.occupied.push(cell);
            }
            self.heads[cell] = NonZeroU32::new(i as u32 + 1);
        }
        pairs
    }
}
