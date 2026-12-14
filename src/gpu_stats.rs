use super::{Renderer, w};
use std::sync::mpsc::{self, Receiver, SyncSender};

/// Buffer capacities in bytes. These are not a driver or VRAM estimate.
#[derive(Default, Debug, Copy, Clone)]
pub struct BufferStats {
    pub geometries: usize,
    pub geometry_bytes: u64,
    pub instance_bytes: u64,
}
impl Renderer {
    /// Counts retained color and shadow streams and unique cached geometry.
    pub fn buffer_stats(&self) -> BufferStats {
        let gpu = super::lock_scene(&self.scene_gpu);
        BufferStats {
            geometries: gpu.pool.slots.len(),
            geometry_bytes: gpu.pool.vertices.size() + gpu.pool.indices.size(),
            instance_bytes: gpu.instances.buffer.size()
                + [&self.color, &self.casters]
                    .into_iter()
                    .filter_map(|s| s.buffer.as_ref())
                    .map(w::Buffer::size)
                    .sum::<u64>(),
        }
    }
}

/// Optional GPU timestamp timer covering one render pass (queries 0..2) plus an optional
/// compute pass span (queries 2..4). Skips samples while a previous readback is in flight.
/// Never polls the device or blocks submission.
pub struct PassTimer {
    pub queries: w::QuerySet,
    pub resolve: w::Buffer,
    pub staging: w::Buffer,
    pub tx: SyncSender<bool>,
    pub rx: Receiver<bool>,
    /// A readback is in flight; `writes` and `resolve` skip until `take_ms` sees it.
    pub pending: bool,
    pub has_compute: bool,
    pub pending_compute: bool,
    pub ms_per_tick: f64,
}
impl PassTimer {
    pub fn new(device: &w::Device, queue: &w::Queue) -> Option<Self> {
        if !device.features().contains(w::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let queries = device.create_query_set(&w::QuerySetDescriptor {
            label: Some("vela pass duration"),
            ty: w::QueryType::Timestamp,
            count: 4,
        });
        let buffer = |usage| {
            device.create_buffer(&w::BufferDescriptor {
                label: Some("vela timestamp quad"),
                size: 32,
                usage,
                mapped_at_creation: false,
            })
        };
        let (tx, rx) = mpsc::sync_channel(1);
        Some(Self {
            queries,
            resolve: buffer(w::BufferUsages::QUERY_RESOLVE | w::BufferUsages::COPY_SRC),
            staging: buffer(w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ),
            pending: false,
            has_compute: false,
            pending_compute: false,
            tx,
            rx,
            ms_per_tick: f64::from(queue.get_timestamp_period()) * 1e-6,
        })
    }
    /// Pass the result to `RenderPassDescriptor::timestamp_writes`.
    pub fn writes(&self) -> Option<w::RenderPassTimestampWrites<'_>> {
        (!self.pending).then_some(w::RenderPassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        })
    }
    /// Mark both endpoints of a multi-pass compute span (`beginning_of_pass = 2`, `end_of_pass = 3`).
    pub fn compute_span(
        &mut self,
    ) -> (
        Option<w::ComputePassTimestampWrites<'_>>,
        Option<w::ComputePassTimestampWrites<'_>>,
    ) {
        if self.pending {
            return (None, None);
        }
        self.has_compute = true;
        (
            Some(w::ComputePassTimestampWrites {
                query_set: &self.queries,
                beginning_of_pass_write_index: Some(2),
                end_of_pass_write_index: None,
            }),
            Some(w::ComputePassTimestampWrites {
                query_set: &self.queries,
                beginning_of_pass_write_index: None,
                end_of_pass_write_index: Some(3),
            }),
        )
    }
    /// Mark the start of a multi-pass compute span (`beginning_of_pass = 2`).
    pub fn compute_begin(&mut self) -> Option<w::ComputePassTimestampWrites<'_>> {
        if self.pending {
            return None;
        }
        self.has_compute = true;
        Some(w::ComputePassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(2),
            end_of_pass_write_index: None,
        })
    }
    /// Mark the end of a multi-pass compute span (`end_of_pass = 3`).
    pub fn compute_end(&self) -> Option<w::ComputePassTimestampWrites<'_>> {
        (!self.pending && self.has_compute).then_some(w::ComputePassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: None,
            end_of_pass_write_index: Some(3),
        })
    }
    /// Instrument a single compute pass (`beginning = 2, end = 3`).
    pub fn compute_writes(&mut self) -> Option<w::ComputePassTimestampWrites<'_>> {
        if self.pending {
            return None;
        }
        self.has_compute = true;
        Some(w::ComputePassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(2),
            end_of_pass_write_index: Some(3),
        })
    }
    /// Call after all instrumented passes on the same encoder, before submission.
    pub fn resolve(&mut self, encoder: &mut w::CommandEncoder) {
        if self.pending {
            return;
        }
        let count = if self.has_compute { 4u32 } else { 2u32 };
        encoder.resolve_query_set(&self.queries, 0..count, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.staging, 0, u64::from(count) * 8);
        let tx = self.tx.clone();
        encoder.map_buffer_on_submit(&self.staging, w::MapMode::Read, .., move |r| {
            let _ = tx.try_send(r.is_ok());
        });
        self.pending = true;
        self.pending_compute = self.has_compute;
        self.has_compute = false;
    }
    /// Consume a completed sample as `(compute_ms, render_ms)`.
    pub fn take_breakdown_ms(&mut self) -> Option<(f64, f64)> {
        let mapped = self.rx.try_recv().ok()?;
        let had_compute = self.pending_compute;
        self.pending = false;
        self.pending_compute = false;
        if !mapped {
            return None;
        }
        let ticks = self.staging.get_mapped_range(..).ok().and_then(|bytes| {
            let [r0, r1, c0, c1] = bytemuck::pod_read_unaligned::<[u64; 4]>(&bytes);
            let render = r1.checked_sub(r0)?;
            let compute = if had_compute {
                c1.saturating_sub(c0)
            } else {
                0
            };
            Some((compute, render))
        });
        self.staging.unmap();
        ticks.map(|(c, r)| (c as f64 * self.ms_per_tick, r as f64 * self.ms_per_tick))
    }
    /// Consume a completed total GPU sample (`compute_ms + render_ms`), if available.
    pub fn take_ms(&mut self) -> Option<f64> {
        self.take_breakdown_ms().map(|(c, r)| c + r)
    }
}
