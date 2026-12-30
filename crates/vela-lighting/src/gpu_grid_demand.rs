//! How long the light lists of the grid want to be, read back without stopping the frame.
//!
//! A cell that finds the list full evaluates every light of the scene: the picture is right and
//! the frame several times slower. The allocator counts on past the end of the list, so one
//! sample tells the length that serves all cells.
use std::sync::mpsc::{self, Receiver, SyncSender};
use wgpu as w;

/// Bytes of the allocator that are read: the entries asked for and the cells turned away.
pub const DEMAND_BYTES: u64 = 8;

pub struct GridDemand {
    pub staging: w::Buffer,
    pub tx: SyncSender<bool>,
    pub rx: Receiver<bool>,
    pub pending: bool,
    /// Entries that all cells of the last sampled frame asked for.
    pub entries: u32,
    /// Cells of the last sampled frame that evaluated every light of the scene.
    pub full_cells: u32,
    /// The longest list that cells without room asked for so far, with an eighth to spare.
    pub grown: u32,
}

impl GridDemand {
    pub fn new(device: &w::Device) -> Self {
        let (tx, rx) = mpsc::sync_channel(1);
        Self {
            staging: device.create_buffer(&w::BufferDescriptor {
                label: Some("vela-lighting grid demand"),
                size: DEMAND_BYTES,
                usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            tx,
            rx,
            pending: false,
            entries: 0,
            full_cells: 0,
            grown: 0,
        }
    }

    /// Sample the allocator after the grid is built, unless the last sample is still on its way.
    pub fn sample(&mut self, encoder: &mut w::CommandEncoder, allocator: &w::Buffer) {
        if self.pending {
            return;
        }
        encoder.copy_buffer_to_buffer(allocator, 0, &self.staging, 0, DEMAND_BYTES);
        let tx = self.tx.clone();
        encoder.map_buffer_on_submit(&self.staging, w::MapMode::Read, .., move |result| {
            // The receiver is gone with the renderer.
            let _ = tx.try_send(result.is_ok());
        });
        self.pending = true;
    }

    /// Take a sample that has arrived.
    pub fn poll(&mut self) {
        let Ok(mapped) = self.rx.try_recv() else {
            return;
        };
        self.pending = false;
        if !mapped {
            return;
        }
        if let Ok(bytes) = self.staging.get_mapped_range(..) {
            [self.entries, self.full_cells] = bytemuck::pod_read_unaligned(&bytes);
            if self.full_cells > 0 {
                let asked = self.entries.saturating_add(self.entries / 8);
                self.grown = self.grown.max(asked);
            }
        }
        self.staging.unmap();
    }

    /// Length the list should have: `least`, or what the cells asked for, but no more than `most`.
    /// It stays in later frames that need less: the lights may come back into view.
    pub fn wanted(&self, least: u32, most: u32) -> u32 {
        least.max(self.grown.min(most))
    }
}
