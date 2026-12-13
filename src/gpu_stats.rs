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
        BufferStats {
            geometries: self.cache.len(),
            geometry_bytes: self
                .cache
                .values()
                .map(|b| b.vertices.size() + b.indices.size())
                .sum(),
            instance_bytes: [&self.color, &self.casters]
                .into_iter()
                .filter_map(|s| s.buffer.as_ref())
                .map(w::Buffer::size)
                .sum(),
        }
    }
}

/// Optional GPU timestamp pair for one render pass. Skips samples while a
/// previous readback is in flight. Never polls the device or blocks submission.
pub struct PassTimer {
    pub queries: w::QuerySet,
    pub resolve: w::Buffer,
    pub staging: w::Buffer,
    pub tx: SyncSender<bool>,
    pub rx: Receiver<bool>,
    /// A readback is in flight; `writes` and `resolve` skip until `take_ms` sees it.
    pub pending: bool,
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
            count: 2,
        });
        let buffer = |usage| {
            device.create_buffer(&w::BufferDescriptor {
                label: Some("vela timestamp pair"),
                size: 16,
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
    /// Call after the instrumented pass on the same encoder, before submission.
    pub fn resolve(&mut self, encoder: &mut w::CommandEncoder) {
        if self.pending {
            return;
        }
        encoder.resolve_query_set(&self.queries, 0..2, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.staging, 0, 16);
        let tx = self.tx.clone();
        encoder.map_buffer_on_submit(&self.staging, w::MapMode::Read, .., move |r| {
            let _ = tx.try_send(r.is_ok());
        });
        self.pending = true;
    }
    /// Consume a completed sample, if available, before starting another pass.
    pub fn take_ms(&mut self) -> Option<f64> {
        let mapped = self.rx.try_recv().ok()?;
        self.pending = false;
        if !mapped {
            return None;
        }
        let ticks = self.staging.get_mapped_range(..).ok().and_then(|bytes| {
            let [start, end] = bytemuck::pod_read_unaligned::<[u64; 2]>(&bytes);
            end.checked_sub(start)
        });
        self.staging.unmap();
        ticks.map(|n| n as f64 * self.ms_per_tick)
    }
}
