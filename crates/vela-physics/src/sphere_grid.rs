//! Position-based self-contact for large sets of equal-radius, equal-mass beads.
use crate::Aabb;
use glam::{Vec3, Vec3A};

/// A dense grid with sparse clearing. Each cell spans one diameter. The extra
/// layer on all six faces lets every query scan all 27 cells without branches.
/// Positions outside the domain share the outer bins, not a wrapping seam.
#[derive(Debug)]
pub struct SphereGrid {
    pub origin: Vec3A,
    pub diameter: f32,
    pub inv_diameter: f32,
    pub diameter_sq: f32,
    /// Padded cell counts in XYZ order. Storage is X-fastest, then Z, then Y.
    pub size: [usize; 3],
    /// 1-based bead indices (`0` = empty).
    pub heads: Vec<u32>,
    /// 1-based next links (`0` = end of list).
    pub next: Vec<u32>,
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
            || capacity >= u32::MAX as usize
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
        heads.resize(cells, 0);
        let mut next = Vec::default();
        next.try_reserve_exact(capacity).ok()?;
        let mut occupied = Vec::default();
        occupied.try_reserve_exact(capacity.min(cells)).ok()?;
        Some(Self {
            origin: origin.into(),
            diameter,
            inv_diameter: diameter.recip(),
            diameter_sq: diameter * diameter,
            size,
            heads,
            next,
            occupied,
        })
    }

    #[inline(always)]
    pub fn cell(&self, position: Vec3A) -> usize {
        let p = (position - self.origin) * self.inv_diameter;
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
    /// If there are more than `u32::MAX - 1` positions, or like [`Self::project`].
    pub fn separate(&mut self, points: &mut [Vec3A]) -> usize {
        let diameter = self.diameter;
        self.project(points, |_, _, delta, _| {
            (delta.normalize_or(Vec3A::Y) * diameter - delta) * 0.5
        })
    }

    /// Custom equal-mass response for overlapping pairs. Receives `(i, j,
    /// p[i] - p[j], distance_squared)`; its return value is added to i and
    /// subtracted from j. Return zero to ignore a bonded pair.
    ///
    /// # Panics
    /// If there are more than `u32::MAX - 1` positions, or if `size`, `heads` or
    /// `occupied` were changed so that they no longer fit each other.
    pub fn project(
        &mut self,
        points: &mut [Vec3A],
        mut correction: impl FnMut(usize, usize, Vec3A, f32) -> Vec3A,
    ) -> usize {
        assert!(points.len() < u32::MAX as usize);
        let heads = self.heads.as_mut_slice();
        let cells = self.size.into_iter().try_fold(1, usize::checked_mul);
        assert!(
            self.size.iter().all(|&n| n >= 3) && cells.is_some_and(|n| n <= heads.len()),
            "a sphere grid of {:?} cells has {} heads",
            self.size,
            heads.len()
        );
        for &cell in &self.occupied {
            heads[cell] = 0;
        }
        self.occupied.clear();
        self.next.clear();
        self.next.reserve(points.len());
        self.occupied.reserve(points.len().min(heads.len()));
        let [width, _, depth] = self.size;
        let slice = width * depth;
        let d2_limit = self.diameter_sq;
        let mut pairs = 0usize;

        for i in 0..points.len() {
            let (earlier, rest) = points.split_at_mut(i);
            let mut p = rest[0];
            let cell = self.cell(p);
            let first = cell - slice - width - 1;
            let heads_ptr = self.heads.as_ptr();
            let next_ptr = self.next.as_ptr();
            let earlier_ptr = earlier.as_mut_ptr();

            for layer in [first, first + slice, first + 2 * slice] {
                for row in [layer, layer + width, layer + 2 * width] {
                    // SAFETY: `cell` has a 1-cell border on all 6 faces of `size`, which fits in
                    // `heads`, so `row + 2 < heads.len()`.
                    let (h0, h1, h2) = unsafe {
                        (
                            *heads_ptr.add(row),
                            *heads_ptr.add(row + 1),
                            *heads_ptr.add(row + 2),
                        )
                    };
                    if (h0 | h1 | h2) == 0 {
                        continue;
                    }
                    // The one check of what `heads` holds: `next` is filled from it below.
                    assert!(
                        h0.max(h1).max(h2) as usize <= i,
                        "a sphere grid holds a bead that was not put in"
                    );
                    for mut entry in [h0, h1, h2] {
                        while entry != 0 {
                            let j = (entry - 1) as usize;
                            // SAFETY: `entry <= i` for a head, checked above, and for a link, which
                            // was a checked head when it was pushed: `j < i`, the length of `next`
                            // and `earlier`. A link names an earlier bead, so the list ends.
                            unsafe {
                                entry = *next_ptr.add(j);
                                pairs += 1;
                                let ej = &mut *earlier_ptr.add(j);
                                let delta = p - *ej;
                                let squared = delta.length_squared();
                                if squared < d2_limit {
                                    let push = correction(i, j, delta, squared);
                                    p += push;
                                    *ej -= push;
                                }
                            }
                        }
                    }
                }
            }
            rest[0] = p;
            // SAFETY: `cell < heads.len()` as above.
            let old =
                unsafe { std::mem::replace(self.heads.get_unchecked_mut(cell), i as u32 + 1) };
            self.next.push(old);
            if old == 0 {
                self.occupied.push(cell);
            }
        }
        pairs
    }
}
