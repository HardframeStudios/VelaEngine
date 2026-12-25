//! Preserve the uploaded instance order; the compute pass reorders only live commands.
use super::{
    coverage::{RowCoverage, RowCoverages},
    gpu,
};
use crate::{
    gpu::{GeometryPool, Stream},
    view::RenderList,
};

/// Emit `(first, count, material)` of every run of instances with one material.
#[cfg(feature = "gpu-driven")]
pub fn split(
    view: &RenderList,
    instances: std::ops::Range<u32>,
    mut emit: impl FnMut(u32, u32, u32),
) {
    let material = |row: u32| {
        let key = view
            .table
            .kind_of((row & crate::view::lod::ROW_MASK) as usize)
            .key;
        key.material_id.or(key.base_map).unwrap_or(0)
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
        batches.reserve(if cfg!(feature = "gpu-driven") {
            rows.len()
        } else {
            color.draws.len()
        });
        let all_solid = self.all_solid;
        for (d, &(lc, lh)) in color.draws.iter().zip(&color.draw_bounds) {
            let Some(slot) = pool.slot(d.key) else {
                continue;
            };
            let mut emit = |coverage, start, count, material| {
                let out = match coverage {
                    RowCoverage::Solid => &mut *batches,
                    RowCoverage::Cutout => &mut *cutouts,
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
                let mut first = start;
                let run = &rows[start as usize..(start + count) as usize];
                for run in run.chunk_by(|&a, &b| coverages.of(a) == coverages.of(b)) {
                    emit(coverages.of(run[0]), first, run.len() as u32, material);
                    first += run.len() as u32;
                }
            };
            #[cfg(not(feature = "gpu-driven"))]
            if !d.instances.is_empty() {
                by_coverage(d.instances.start, d.instances.len() as u32, 0);
            }
            #[cfg(feature = "gpu-driven")]
            split(view, d.instances.clone(), &mut by_coverage);
        }
        self.solid = batches.len() as u32;
        for batch in &mut *cutouts {
            batch.count_prefix[3] = 1 + self.solid;
        }
        batches.append(cutouts);
        self.instances = 0;
        for batch in batches {
            self.instances += batch.count_prefix[0];
            batch.count_prefix[1] = self.instances;
        }
    }
}
