//! Preserve the uploaded instance order; the compute pass reorders only live commands.
use crate::view::RenderList;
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

use super::gpu;
use crate::gpu::{GeometryPool, Stream};
pub fn build(
    batches: &mut Vec<gpu::GpuWholeBatch>,
    color: &Stream,
    pool: &GeometryPool,
    view: &RenderList,
) -> u32 {
    let mut running = 0u32;
    batches.reserve(if cfg!(feature = "gpu-driven") {
        view.rows().len()
    } else {
        color.draws.len()
    });
    for (d, &(lc, lh)) in color.draws.iter().zip(&color.draw_bounds) {
        let Some(slot) = pool.slot(d.key) else {
            continue;
        };
        let emit = |start, count, material| {
            running += count;
            batches.push(gpu::GpuWholeBatch {
                draw_base: [slot.first_index, slot.index_count, slot.base_vertex, start],
                count_prefix: [count, running, material, 0],
                local_center: [lc[0], lc[1], lc[2], 0.],
                local_half: [lh[0], lh[1], lh[2], 0.],
            });
        };
        #[cfg(not(feature = "gpu-driven"))]
        if !d.instances.is_empty() {
            let mut emit = emit;
            emit(d.instances.start, d.instances.len() as u32, 0);
        }
        #[cfg(feature = "gpu-driven")]
        split(view, d.instances.clone(), emit);
    }
    running
}
