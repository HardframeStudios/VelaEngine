//! Complementary screen-door coverage for adjacent mesh LODs. Only the GPU row
//! stream carries the fade; object IDs and retained instance records stay stable.
use super::RenderList;
use crate::geometry::{Geometry, Level, Mesh};
use crate::store::Column;

/// Default half-width as a fraction of a projected-error threshold.
pub const DEFAULT_FADE: f32 = 0.1;
/// The DAG shader moves from rank zero to full rank over [1, 1 + 2w].
/// Advance the entire demand test so *full* refinement, not the first fine
/// pixel, falls at the error budget. Apply before CPU sizing and GPU pruning.
#[inline]
pub fn dag_demand_scale(scale: f32, width: f32) -> f32 {
    scale * (1.0 + 2.0 * width)
}

/// 26 bits address more than 4 GiB of instance data. The other six encode
/// a 1..31 split and its polarity. Cluster jobs carry sidedness separately.
pub const ROW_BITS: u32 = 26;
pub const ROW_MASK: u32 = (1 << ROW_BITS) - 1;
pub const FADE_STEPS: u8 = 32;

/// Crossfade camera layers by distance to mesh bounds centers. Far meshes
/// enter over [start, end], near meshes leave over the same interval shifted
/// by `overlap` to cover differences in silhouettes and batch size.
/// Shadow views are independent. Zero `lod_fade` selects hard midpoint cuts.
#[cfg(feature = "mesh-fade")]
#[derive(Clone, Copy, Debug)]
pub struct MeshFade {
    pub near_layers: u32,
    pub far_layers: u32,
    pub start: f32,
    pub end: f32,
    pub overlap: f32,
}

#[cfg(feature = "mesh-fade")]
impl MeshFade {
    pub fn valid(self) -> bool {
        self.near_layers & self.far_layers == 0
            && self.start >= 0.
            && self.end > self.start
            && self.overlap >= 0.
            && (self.end + self.overlap).is_finite()
    }

    /// Partition the surviving ranks between adjacent levels. Each level
    /// keeps its polarity even as it goes from second to first draw across
    /// consecutive bands. Leave the unused ranks to the background.
    #[inline]
    pub fn coverage(self, distance: f32, near: bool, mut cut: LodCut) -> Option<(LodCut, u8)> {
        let span = self.end - self.start;
        let t = if near {
            self.end + self.overlap - distance
        } else {
            distance - self.start
        };
        let t = (t / span).clamp(0., 1.);
        let keep = (t * t * (3. - 2. * t) * f32::from(FADE_STEPS) + 0.5) as u8;
        if keep == 0 {
            return None;
        }
        if cut.first.is_multiple_of(2) != near {
            if let Some((rank, split)) = cut.second {
                cut.second = Some((cut.first, FADE_STEPS - split));
                cut.first = rank;
            } else if keep < FADE_STEPS {
                return Some((cut, keep | FADE_STEPS));
            }
        }
        let mut high = keep;
        if let Some((rank, split)) = cut.second {
            let steps = u16::from(FADE_STEPS);
            let low = ((u16::from(split) * u16::from(keep) + steps / 2) / steps) as u8;
            high -= low;
            if high == 0 {
                return Some((LodCut::single(rank), low | FADE_STEPS));
            }
            cut.second = (low > 0).then_some((rank, low));
        }
        Some((cut, FADE_STEPS - high))
    }
}

/// First draw owns the high ranks, second the low ranks. At the endpoints
/// emit just one unmasked draw, even when rounding hits an endpoint early.
pub struct LodDraws<'a> {
    pub first: &'a Geometry,
    pub second: Option<(&'a Geometry, u8)>,
}
impl<'a> LodDraws<'a> {
    pub fn single(first: &'a Geometry) -> Self {
        Self {
            first,
            second: None,
        }
    }
}

/// A level cut by rank: zero is the base geometry, `i + 1` is level `i`.
/// `second` is the coarser draw of a transition and its coverage split.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LodCut {
    pub first: u32,
    pub second: Option<(u32, u8)>,
}
impl LodCut {
    #[inline]
    pub fn single(first: u32) -> Self {
        Self {
            first,
            second: None,
        }
    }
}

/// Object-space error of one entry of a level list sorted by ascending error.
pub trait LodError {
    fn error(&self) -> f32;
}
impl LodError for Level {
    #[inline]
    fn error(&self) -> f32 {
        self.error
    }
}

/// Limit each side of the band to the midpoint between successive errors.
/// Equal errors are one boundary, using the same final level as `Mesh::select`.
pub fn blend_lod(mesh: &Mesh, budget: f32, width: f32) -> LodDraws<'_> {
    let Some(levels) = &mesh.levels else {
        return LodDraws::single(mesh.geometry());
    };
    let geometry = |rank: u32| {
        rank.checked_sub(1)
            .map_or(mesh.geometry(), |i| &levels[i as usize].geometry)
    };
    let cut = blend_cut(levels, budget, width);
    LodDraws {
        first: geometry(cut.first),
        second: cut.second.map(|(rank, split)| (geometry(rank), split)),
    }
}

/// [`blend_lod`] on the errors alone. Most budgets lie outside every band:
/// they leave after a branch-free count and two comparisons.
#[inline]
pub fn blend_cut<L: LodError>(levels: &[L], budget: f32, width: f32) -> LodCut {
    let i: usize = levels
        .iter()
        .map(|l| usize::from(l.error() <= budget))
        .sum();
    let below = i.checked_sub(1).map_or(0., |b| levels[b].error());
    let above = levels.get(i).map_or(f32::INFINITY, LodError::error);
    if (budget - below >= width * below) & (above - budget >= width * above) {
        return LodCut::single(i as u32);
    }
    blend_band(levels, budget, width, i)
}

/// The cut of a budget that may be in the band of the level next to `i`, the
/// count of levels with an error up to `budget`.
#[inline(never)]
pub fn blend_band<L: LodError>(levels: &[L], budget: f32, width: f32, i: usize) -> LodCut {
    let below = levels[..i].last();
    let above = levels.get(i);
    let index = match (below, above) {
        (None, None) => return LodCut::single(0),
        (Some(a), Some(b)) if budget - a.error() <= b.error() - budget => i - 1,
        (_, Some(_)) => i,
        (Some(_), None) => i - 1,
    };
    let error = levels[index].error();
    let delta = budget - error;
    if delta.abs() >= width * error {
        return LodCut::single(i as u32);
    }
    // The count already found one end of the equal-error run.
    // Unique thresholds (the common case) need no binary searches.
    let mut start = index;
    let mut end = index + 1;
    if index < i {
        if start > 0 && levels[start - 1].error() == error {
            start = levels[..start].partition_point(|l| l.error() < error);
        }
    } else if levels.get(end).is_some_and(|l| l.error() == error) {
        end += levels[end..].partition_point(|l| l.error() == error);
    }
    let prev = levels[..start].last().map_or(0., LodError::error);
    let next = levels.get(end).map_or(f32::INFINITY, LodError::error);
    let half = (width * error).min(0.5 * (error - prev).min(next - error));
    let (fine, coarse) = (start as u32, end as u32);
    if delta >= half {
        return LodCut::single(coarse);
    }
    if delta <= -half {
        return LodCut::single(fine);
    }
    let t = 0.5 + 0.5 * delta / half;
    // Round half away from zero without the libm call of the SSE2 baseline:
    // the fraction of a value below 2^23 is exact.
    let steps = t * t * (3. - 2. * t) * f32::from(FADE_STEPS);
    let whole = steps as u8;
    let split = whole + u8::from(steps - f32::from(whole) >= 0.5);
    match split {
        0 => LodCut::single(fine),
        FADE_STEPS => LodCut::single(coarse),
        _ => LodCut {
            first: fine,
            second: Some((coarse, split)),
        },
    }
}

impl RenderList {
    pub fn fade_width(&self) -> f32 {
        if self.lod_fade.is_finite() {
            self.lod_fade.clamp(0., 0.5)
        } else {
            0.
        }
    }
}

impl LodDraws<'_> {
    pub fn simplified(&self, mesh: &Mesh) -> bool {
        self.first.key() != mesh.geometry().key()
            || self
                .second
                .is_some_and(|(_, split)| split >= FADE_STEPS / 2)
    }
}

impl RenderList {
    /// GPU-only mesh columns need neither per-draw object lookup through
    /// InstancedMesh nor remapping CPU cluster ranges. Walk the whole-mesh
    /// runs between consecutive clustered draws without testing every row.
    pub fn place_gpu_fades(&mut self, meshes: &Column<Mesh>) {
        let mut start = 0;
        for stop in self
            .partial
            .iter()
            .map(|&v| v as usize)
            .chain([self.visible.len()])
        {
            for (&(batch, row), &tag) in self.visible[start..stop]
                .iter()
                .zip(&self.lod_tags[start..stop])
            {
                let end = &mut self.batches[batch].instances.end;
                let dst = *end as usize;
                *end += 1;
                self.objects[dst] = meshes.ids[row];
                self.rows[dst] = row as u32;
                self.lod_rows[dst] = row as u32 | (u32::from(tag) << ROW_BITS);
            }
            if stop == self.visible.len() {
                break;
            }
            let (batch, row) = self.visible[stop];
            let dst = self.tails[batch] as usize;
            self.tails[batch] += 1;
            self.objects[dst] = meshes.ids[row];
            self.rows[dst] = row as u32;
            self.lod_rows[dst] = row as u32 | (u32::from(self.lod_tags[stop]) << ROW_BITS);
            start = stop + 1;
        }
        for (batch, &tail) in self.batches.iter_mut().zip(&self.tails) {
            batch.instances.end = tail;
        }
    }
}
