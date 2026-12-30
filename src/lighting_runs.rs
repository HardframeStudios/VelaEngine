//! Preserve the uploaded instance order; the compute pass reorders only live commands.
use super::{
    coverage::{RowCoverage, RowCoverages},
    gpu,
};
use crate::{
    gpu::{GeometryPool, Stream},
    view::RenderList,
};

#[cfg(feature = "gpu-driven")]
#[inline]
pub fn material_key(kind: &crate::view::kinds::MeshKind) -> u32 {
    kind.key.material_id.or(kind.key.base_map).unwrap_or(0)
}

/// Check the interned kinds instead of gathering one key per instance. If there
/// are fewer visible rows, or keys disagree, let the run scan handle them.
#[cfg(feature = "gpu-driven")]
pub fn shared_material(view: &RenderList, rows: usize) -> Option<u32> {
    #[cfg(feature = "pbr")]
    if !view.table.material_ids.is_empty() {
        return None;
    }
    let kinds = &view.table.kinds.kinds;
    if kinds.len() >= rows {
        return None;
    }
    // Slot zero is the blank kind, never drawn.
    let (first, rest) = kinds.get(1..)?.split_first()?;
    let key = material_key(first);
    rest.iter()
        .all(|kind| material_key(kind) == key)
        .then_some(key)
}

/// Emit `(first, count, material)` of every run of instances with one material.
#[cfg(feature = "gpu-driven")]
pub fn split(
    view: &RenderList,
    instances: std::ops::Range<u32>,
    mut emit: impl FnMut(u32, u32, u32),
) {
    let material = |row: u32| {
        let row_idx = (row & crate::view::lod::ROW_MASK) as usize;
        #[cfg(feature = "pbr")]
        if let Some(id) = view.table.row_material_id(row_idx) {
            return id;
        }
        material_key(view.table.kind_of(row_idx))
    };
    let mut start = instances.start;
    let rows = &crate::gpu::StreamInput::from(view).rows[start as usize..instances.end as usize];
    for run in rows.chunk_by(|&a, &b| material(a) == material(b)) {
        emit(start, run.len() as u32, material(run[0]));
        start += run.len() as u32;
    }
}

/// The batches of a frame for the culling of whole instances.
#[derive(Default)]
pub struct WholeBatches {
    /// Batches that cover all of their pixels, then those that may discard.
    pub batches: Vec<gpu::GpuWholeBatch>,
    pub cutouts: Vec<gpu::GpuWholeBatch>,
    pub solid: u32,
    /// No row of the view can discard: see [`RowCoverages::all_solid`].
    pub all_solid: bool,
    pub instances: u32,
}

impl WholeBatches {
    pub fn with_capacity(count: usize) -> Self {
        Self {
            batches: Vec::with_capacity(count),
            cutouts: Vec::with_capacity(count),
            ..Default::default()
        }
    }

    pub fn build(
        &mut self,
        color: &Stream,
        pool: &GeometryPool,
        view: &RenderList,
        coverages: RowCoverages<'_>,
    ) {
        let (batches, cutouts) = (&mut self.batches, &mut self.cutouts);
        batches.clear();
        cutouts.clear();
        // With the levels of detail, which `view.rows()` does not have.
        let rows = crate::gpu::StreamInput::from(view).rows;
        #[cfg(feature = "gpu-driven")]
        let shared = shared_material(view, rows.len());
        #[cfg(not(feature = "gpu-driven"))]
        let shared = Some(0);
        let all_solid = self.all_solid && coverages.split && !coverages.by_material();
        let split_coverage = coverages.split && !all_solid;
        batches.reserve(if shared.is_some() && !split_coverage {
            color.draws.len()
        } else {
            rows.len()
        });
        if split_coverage {
            cutouts.reserve(color.draws.len());
        }
        for (d, &(lc, lh)) in color.draws.iter().zip(&color.draw_bounds) {
            let Some(slot) = pool.slot(d.key) else {
                continue;
            };
            let mut emit = |coverage, start, count, material| {
                let out = match coverage {
                    RowCoverage::Cutout if split_coverage => &mut *cutouts,
                    RowCoverage::Solid | RowCoverage::Cutout => &mut *batches,
                    RowCoverage::Nothing => return,
                };
                out.push(gpu::GpuWholeBatch {
                    draw_base: [slot.first_index, slot.index_count, slot.base_vertex, start],
                    count_prefix: [count, 0, material, 0],
                    local_center: [lc[0], lc[1], lc[2], 0.],
                    local_half: [lh[0], lh[1], lh[2], 0.],
                });
            };
            let mut by_coverage = |start: u32, count: u32, material| {
                if all_solid {
                    return emit(RowCoverage::Solid, start, count, material);
                }
                if !coverages.split {
                    return emit(RowCoverage::Cutout, start, count, material);
                }
                let mut first = start;
                let run = &rows[start as usize..(start + count) as usize];
                for run in run.chunk_by(|&a, &b| coverages.of(a) == coverages.of(b)) {
                    emit(coverages.of(run[0]), first, run.len() as u32, material);
                    first += run.len() as u32;
                }
            };
            if let Some(material) = shared {
                if !d.instances.is_empty() {
                    by_coverage(d.instances.start, d.instances.len() as u32, material);
                }
            } else {
                #[cfg(feature = "gpu-driven")]
                split(view, d.instances.clone(), &mut by_coverage);
            }
        }
        // A single coverage class can write straight to the final stream.
        self.solid = if coverages.split {
            batches.len() as u32
        } else {
            0
        };
        batches.append(cutouts);
        for batch in &mut batches[self.solid as usize..] {
            batch.count_prefix[3] = 1 + self.solid;
        }
        self.instances = 0;
        for batch in batches {
            self.instances += batch.count_prefix[0];
            batch.count_prefix[1] = self.instances;
        }
    }
}
