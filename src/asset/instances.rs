//! Fixed-size instance pages in an immutable file. CPU reads share the mip LRU;
//! the storage buffer is a bounded cache, not a copy of the entire instance set.
use super::{ranges::Source, residency::ResidencyManager};
use std::{cmp::Reverse, collections::HashMap, io, sync::Arc};
use wgpu as w;

pub struct Slot {
    pub index: u32,
    pub written: usize,
    pub last_seen: u64,
}

pub struct InstanceStream {
    pub source: Arc<Source>,
    pub page_bytes: usize,
    pub buffer: w::Buffer,
    pub slots: HashMap<usize, Slot>,
    pub free: Vec<u32>,
    pub requests: HashMap<usize, u32>,
    /// Unique pages demanded before applying the GPU capacity limit.
    pub requested: usize,
    pub order: Vec<(Reverse<u32>, usize)>,
    pub victims: Vec<(Reverse<u64>, usize)>,
    /// Physical page indices for this view. Partial and cold pages never appear.
    pub active: Vec<u32>,
    /// Quarantined per-page read errors (`offset -> ErrorKind`) isolated from healthy slots.
    pub failed: HashMap<usize, io::ErrorKind>,
    pub evictions: u64,
}

impl InstanceStream {
    pub fn new(
        device: &w::Device,
        source: Arc<Source>,
        page_bytes: usize,
        capacity: u32,
    ) -> io::Result<Self> {
        let size = (page_bytes as u64)
            .checked_mul(u64::from(capacity))
            .filter(|&n| {
                n > 0
                    && n <= device.limits().max_storage_buffer_binding_size
                    && n <= device.limits().max_buffer_size
                    && page_bytes.is_multiple_of(4)
            })
            .ok_or(io::ErrorKind::InvalidInput)?;
        let buffer = device.create_buffer(&w::BufferDescriptor {
            label: Some("streamed instances"),
            size,
            usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let n = capacity as usize;
        Ok(Self {
            source,
            page_bytes,
            buffer,
            slots: HashMap::with_capacity(n),
            free: (0..capacity).rev().collect(),
            requests: HashMap::with_capacity(n),
            requested: 0,
            order: Vec::with_capacity(n),
            victims: Vec::with_capacity(n),
            active: Vec::with_capacity(n),
            failed: HashMap::with_capacity(4),
            evictions: 0,
        })
    }

    /// Absolute byte offset. Multiple observers share the highest priority.
    pub fn request(&mut self, offset: usize, priority: u32) -> io::Result<()> {
        if offset
            .checked_add(self.page_bytes)
            .is_none_or(|end| end as u64 > self.source.len)
        {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        let p = self.requests.entry(offset).or_default();
        *p = (*p).max(priority);
        Ok(())
    }
}

impl ResidencyManager {
    /// Call after mesh admission and before `update`. The caller can reserve a
    /// fraction of the remaining frame for textures by lowering `allowance`.
    pub fn stream_instances(
        &mut self,
        stream: &mut InstanceStream,
        allowance: u64,
    ) -> io::Result<()> {
        let InstanceStream {
            source,
            page_bytes,
            buffer,
            slots,
            free,
            requests,
            requested,
            order,
            victims,
            active,
            failed,
            evictions,
        } = stream;
        let size = *page_bytes;
        let limit = self.remaining_upload().min(allowance);
        let mut remaining = limit;
        active.clear();
        order.clear();
        *requested = requests.len();
        order.reserve(*requested);
        let capacity = free.len() + slots.len();
        let pressure = *requested > capacity;
        for (offset, priority) in requests.drain() {
            if failed.contains_key(&offset) {
                self.stats.failed += 1;
                continue;
            }
            // Keep a 12.5% margin around the capacity cutoff, including for
            // partially written slots. Bit 31 is a separate visibility tier.
            let rank = if pressure && slots.contains_key(&offset) {
                let mask = u32::MAX >> 1;
                let score = priority & mask;
                (priority & !mask) | (score + score / 8).min(mask)
            } else {
                priority
            };
            order.push((Reverse(rank), offset));
        }
        if order.len() > capacity {
            order.select_nth_unstable(capacity);
        }
        let keep = capacity.min(order.len());
        let (admitted, waiting) = order.split_at_mut(keep);
        admitted.sort_unstable();
        for &(_, offset) in admitted.iter() {
            if let Some(slot) = slots.get_mut(&offset) {
                slot.last_seen = self.frame;
            }
        }
        victims.clear();
        // Consume existing windows first: a burst of cold misses must not evict
        // the reads that just completed. Then queue a bounded read-ahead batch.
        let window = self.pages.budget.min(super::ranges::PageCache::WINDOW) & !15;
        let mut queued = 0;
        let mut fatal: Option<io::Error> = None;
        // A sub-block CPU budget pauses reads, not already resident draws.
        let batch = if window == 0 {
            0
        } else {
            (self.pages.budget / size.min(window) / 2)
                .clamp(1, 32)
                .min(limit.div_ceil(size as u64) as usize)
        };
        for &(_, offset) in admitted.iter() {
            let written = slots.get(&offset).map_or(0, |s| s.written);
            if written == size || remaining < 4 {
                continue;
            }
            let key = match self
                .pages
                .window_key(source, offset..offset + size, written)
            {
                Ok(Some(key)) => key,
                Ok(None) => continue,
                Err(err) => {
                    failed.insert(offset, err.kind());
                    if let Some(bad) = slots.remove(&offset) {
                        free.push(bad.index);
                    }
                    self.stats.failed += 1;
                    continue;
                }
            };
            if let Some(kind) = self.pages.failed_kind(key) {
                failed.insert(offset, kind);
                if let Some(bad) = slots.remove(&offset) {
                    free.push(bad.index);
                }
                self.stats.failed += 1;
                continue;
            }
            if !self.pages.pages.contains_key(&key) {
                continue;
            }
            let bytes = match self.pages.window(source, offset..offset + size, written) {
                Ok(Some(bytes)) => bytes,
                Ok(None) => continue,
                Err(err) => {
                    if err.kind() == io::ErrorKind::Unsupported {
                        fatal.get_or_insert(err);
                    } else {
                        failed.insert(offset, err.kind());
                        if let Some(bad) = slots.remove(&offset) {
                            free.push(bad.index);
                        }
                        self.stats.failed += 1;
                    }
                    continue;
                }
            };
            if !slots.contains_key(&offset) {
                if free.is_empty() {
                    if victims.is_empty() {
                        victims.extend(
                            slots
                                .iter()
                                .filter(|(_, s)| s.last_seen != self.frame)
                                .map(|(&k, s)| (Reverse(s.last_seen), k)),
                        );
                        victims.sort_unstable();
                    }
                    let (_, key) = victims.pop().ok_or(io::ErrorKind::InvalidData)?;
                    free.push(slots.remove(&key).ok_or(io::ErrorKind::InvalidData)?.index);
                    *evictions += 1;
                }
                slots.insert(
                    offset,
                    Slot {
                        index: free.pop().ok_or(io::ErrorKind::InvalidData)?,
                        written: 0,
                        last_seen: self.frame,
                    },
                );
            }
            let slot = slots.get_mut(&offset).ok_or(io::ErrorKind::InvalidData)?;
            let len = (bytes.len() as u64).min(remaining) & !3;
            self.queue.write_buffer(
                buffer,
                u64::from(slot.index) * size as u64 + written as u64,
                &bytes[..len as usize],
            );
            slot.written += len as usize;
            remaining -= len;
        }
        for &(_, offset) in admitted.iter() {
            if failed.contains_key(&offset) {
                continue;
            }
            let written = slots.get(&offset).map_or(0, |s| s.written);
            if written == size {
                active.push(slots[&offset].index);
            } else if queued < batch {
                let pending = self.pages.stats.pending;
                match self.pages.window(source, offset..offset + size, written) {
                    Ok(_) => queued += self.pages.stats.pending - pending,
                    Err(err) => {
                        if err.kind() == io::ErrorKind::Unsupported {
                            fatal.get_or_insert(err);
                        } else {
                            failed.insert(offset, err.kind());
                            if let Some(bad) = slots.remove(&offset) {
                                free.push(bad.index);
                            }
                            self.stats.failed += 1;
                        }
                    }
                }
            }
        }
        // Keep still-visible, complete pages while their replacements fault.
        // Recheck ownership after writes: never expose a recycled partial slot.
        if active.len() < capacity {
            active.extend(waiting.iter().filter_map(|&(_, offset)| {
                slots
                    .get(&offset)
                    .filter(|s| s.written == size)
                    .map(|s| s.index)
            }));
        }
        order.truncate(capacity);
        self.stats.instance_uploaded += limit - remaining;
        fatal.map_or(Ok(()), Err)
    }
}
