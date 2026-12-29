//! Follow the geometry pool when it moves after a frame was prepared.
//!
//! Renderers share one [`super::GpuScene`]. Between `prepare` and `encode` of one of them, another
//! may pool a mesh. The pool then moves its slots or replaces its buffers, and what the first has
//! resolved points at other geometry.
use super::*;

/// High bits of the second word of a flat cluster job, above [`GeometryPool::MAX_CLUSTERS`]:
/// single-sided, cutout and mirrored.
const FLAT_JOB_FLAGS: u32 = !(GeometryPool::MAX_CLUSTERS as u32 - 1);

impl GeometryPool {
    /// Changes whenever a slot may have moved or gone, or a buffer was replaced.
    pub fn slot_layout(&self) -> [u64; 3] {
        [self.generation, self.vertex_moves, self.slots.len() as u64]
    }
}

impl Stream {
    /// Indirect arguments of one cluster run. Empty when its geometry is gone, which keeps the
    /// arguments aligned with the boxes.
    pub fn run_args(&self, run: &ClusterDraw, pool: &GeometryPool) -> [u32; 5] {
        let key = self.keys.get(run.batch as usize);
        let slot = key.and_then(|&key| pool.slot(key));
        slot.filter(|slot| slot.index_count > 0)
            .map_or([0; 5], |slot| {
                [
                    run.index_count,
                    1,
                    slot.first_index + run.first_index,
                    slot.base_vertex,
                    run.instance,
                ]
            })
    }

    /// Point resolved cluster runs and jobs at where `pool` holds their geometry now. The jobs
    /// keep their order and their marks, those of geometry that is gone are left out.
    pub fn follow_moved_slots(&mut self, queue: &w::Queue, pool: &GeometryPool) {
        let layout = pool.slot_layout();
        if std::mem::replace(&mut self.layout, layout) == layout {
            return;
        }
        if !self.args.is_empty() {
            let mut args = std::mem::take(&mut self.args);
            for (args, run) in args.iter_mut().zip(&self.clusters) {
                *args = self.run_args(run, pool);
            }
            self.args = args;
            if let Some((buffer, _)) = self.multi_draw() {
                queue.write_buffer(buffer, 0, bytemuck::cast_slice(&self.args));
            }
        }
        let (mut flat, mut flat_kept, mut clusters) = (0, 0, 0);
        let (mut dag, mut dag_kept, mut tiles, mut groups) = (0, 0, 0, 0);
        let (dag_jobs, _) = self.dag_jobs.as_chunks_mut::<2>();
        // An instance without a job covers nothing, see `RowCoverages::mark`.
        for &(key, row) in &self.clustered_instances {
            if let Some(&[_, place, count, _]) =
                self.cluster_jobs.get(flat).filter(|job| job[0] == row)
            {
                flat += 1;
                if let Some(slot) = pool.slot(key) {
                    clusters += count;
                    let place = slot.cluster_offset | (place & FLAT_JOB_FLAGS);
                    self.cluster_jobs[flat_kept] = [row, place, count, clusters];
                    flat_kept += 1;
                }
            } else if let Some(&[[_, _, tile_count, _], [_, _, group_count, flags]]) =
                dag_jobs.get(dag).filter(|job| job[0][0] == row)
            {
                dag += 1;
                if let Some(slot) = pool.slot(key) {
                    tiles += tile_count;
                    groups += group_count;
                    dag_jobs[dag_kept] = [
                        [row, slot.dag_tile_offset, tile_count, tiles],
                        [
                            slot.dag_group_offset,
                            slot.residency_offset,
                            group_count,
                            flags,
                        ],
                    ];
                    dag_kept += 1;
                }
            }
        }
        self.cluster_jobs.truncate(flat_kept);
        self.dag_jobs.truncate(dag_kept * 2);
        self.total_gpu_clusters = clusters;
        (self.total_dag_tiles, self.total_dag_groups) = (tiles, groups);
    }
}
