//! Per-device residency. Call begin_frame, request visible resources, then
//! update before rendering. The renderer spends the remaining upload allowance
//! on DAG refinement. Budgets count payload, not driver alignment, pool spare
//! capacity, fixed bindings or external clones. Replace old material snapshots
//! on generation changes; retaining them also retains their GPU allocations.
use super::cache::{CachedAsset, SharedImage};
use crate::{
    gpu::{BufferTooLarge, GeometryPool},
    streaming::StreamingPolicy,
    texture::{Texture, TextureError, TextureLayout},
};
use std::{cmp::Reverse, collections::HashMap, sync::Arc};
use wgpu as w;

#[derive(Debug, Clone, Copy)]
pub struct ResourceBudget {
    pub geometry_bytes: u64,
    pub texture_bytes: u64,
    pub upload_bytes_per_frame: u64,
}

impl Default for ResourceBudget {
    fn default() -> Self {
        Self {
            geometry_bytes: 128 << 20,
            texture_bytes: 256 << 20,
            upload_bytes_per_frame: 8 << 20,
        }
    }
}

#[derive(Default, Clone, Copy, Debug)]
pub struct ResourceStats {
    pub geometry_bytes: u64,
    /// Includes partially uploaded allocations and old versions during replacement.
    pub texture_bytes: u64,
    pub geometry_uploaded: u64,
    pub texture_uploaded: u64,
    pub evicted: usize,
    pub pending: usize,
    pub denied: usize,
    pub resident: usize,
    pub cache_hits: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tail {
    pub first: u32,
    pub bytes: u64,
}

impl SharedImage {
    /// Pick the largest valid BC suffix within the requested footprint, or
    /// the smallest representable one if even that exceeds the footprint.
    pub fn tail(&self, side: u32, budget: u64, limit: u32) -> Option<Tail> {
        let mut best = None;
        let mut bytes = 0;
        for (mip, level) in self.levels.iter().enumerate().rev() {
            bytes += level.len() as u64;
            let first = mip as u32;
            let w = self.header.width >> first;
            let h = self.header.height >> first;
            if bytes > budget || w.max(h) > limit || (best.is_some() && w.max(h) > side) {
                break;
            }
            if w >= 4 && h >= 4 && (w | h).is_multiple_of(4) {
                best = Some(Tail { first, bytes });
            }
        }
        best
    }
}

pub struct Resident {
    pub tail: Tail,
    pub texture: Texture,
}

pub struct Upload {
    pub allocation: Resident,
    pub layout: TextureLayout,
    pub mip: u32,
    pub offset: usize,
}

impl Upload {
    /// Write complete levels when possible, otherwise split at layer, row
    /// or individual BC block boundaries. Never expose a partially filled view.
    pub fn advance(
        &mut self,
        source: &SharedImage,
        queue: &w::Queue,
        remaining: &mut u64,
    ) -> Result<bool, TextureError> {
        while *remaining >= 16 {
            let level = self.layout.level(self.mip)?;
            let mip = self.allocation.tail.first + self.mip;
            let data = source
                .level(mip as usize)
                .ok_or(TextureError::InvalidMipCount)?;
            level.check(data.len() as u64)?;
            let texture = &self.allocation.texture;
            if self.offset == 0 && data.len() as u64 <= *remaining {
                texture.write(queue, level, data);
                *remaining -= data.len() as u64;
            } else {
                let pitch = level.bytes_per_row as usize;
                let rows = level.rows_per_image as usize;
                let x = self.offset % pitch;
                let y = self.offset / pitch % rows;
                let z = self.offset / pitch / rows;
                let available = (*remaining & !15).min(data.len() as u64) as usize;
                let width = available.min(pitch - x);
                let height = if width == pitch {
                    (available / pitch).min(rows - y)
                } else {
                    1
                };
                let len = width * height;
                queue.write_texture(
                    w::TexelCopyTextureInfo {
                        mip_level: self.mip,
                        origin: w::Origin3d {
                            x: (x / 16 * 4) as u32,
                            y: y as u32 * 4,
                            z: z as u32,
                        },
                        ..texture.texture.as_image_copy()
                    },
                    &data[self.offset..self.offset + len],
                    w::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(width as u32),
                        rows_per_image: Some(height as u32),
                    },
                    w::Extent3d {
                        width: (width / 16 * 4) as u32,
                        height: height as u32 * 4,
                        depth_or_array_layers: 1,
                    },
                );
                *remaining -= len as u64;
                self.offset += len;
                if self.offset < data.len() {
                    continue;
                }
                self.offset = 0;
            }
            if self.mip == 0 {
                return Ok(true);
            }
            self.mip -= 1;
        }
        Ok(false)
    }
}

pub struct Entry {
    pub source: Arc<SharedImage>,
    pub last_seen: u64,
    pub priority: u32,
    pub side: u32,
    pub target: Option<Tail>,
    pub preview: bool,
    pub active: Option<Resident>,
    pub pending: Option<Upload>,
    pub sequence: u64,
}

pub struct ResidencyManager {
    pub device: w::Device,
    pub queue: w::Queue,
    pub budget: ResourceBudget,
    pub stats: ResourceStats,
    pub entries: HashMap<usize, Entry>,
    pub order: Vec<usize>,
    pub frame: u64,
    pub generation: u64,
    pub sequence: u64,
    pub flat_bytes: u64,
    #[cfg(feature = "pbr")]
    pub fallback: Option<Texture>,
}

impl ResidencyManager {
    pub fn new(device: &w::Device, queue: &w::Queue, budget: ResourceBudget) -> Self {
        Self {
            device: device.clone(),
            queue: queue.clone(),
            budget,
            stats: ResourceStats::default(),
            entries: HashMap::with_capacity(32),
            order: Vec::with_capacity(32),
            frame: 0,
            generation: 0,
            sequence: 0,
            flat_bytes: 0,
            #[cfg(feature = "pbr")]
            fallback: None,
        }
    }

    pub fn begin_frame(&mut self, pool: &mut GeometryPool) {
        self.frame += 1;
        self.stats = ResourceStats::default();
        pool.release_dead();
        pool.strict_budget = true;
        pool.policy = StreamingPolicy::Budgeted {
            upload_bytes_per_frame: 0,
            max_resident_bytes: self.budget.geometry_bytes.max(1),
        };
        self.flat_bytes = pool
            .slots
            .values()
            .map(|s| {
                u64::from(s.vertex_count) * (GeometryPool::VERTEX_BYTES + 8)
                    + u64::from(s.index_count) * 4
                    + u64::from(s.cluster_count) * GeometryPool::CLUSTER_BYTES
                    + (u64::from(s.cluster_vert_count) + u64::from(s.cluster_tri_count)) * 4
            })
            .sum();
        self.trim_geometry(pool, self.flat_bytes);
    }

    /// Pinned roots and live indexed meshes cannot be evicted. Drop their
    /// owners to return those ranges to the geometry pool on the next frame.
    pub fn trim_geometry(&mut self, pool: &mut GeometryPool, flat: u64) {
        let limit = self.budget.geometry_bytes.saturating_sub(flat);
        while pool.streamer.resident_bytes > limit {
            let Some((ai, gid)) = pool.find_lru_leaf_victim(
                pool.streamer.assets.len(),
                0,
                &[],
                pool.streamer.frame_counter,
            ) else {
                break;
            };
            pool.evict_leaf(&self.queue, ai, gid);
        }
        self.stats.geometry_bytes = self.flat_bytes + pool.streamer.resident_bytes;
    }

    /// Admit native flat meshlets before instantiating their nodes. Each flat
    /// mesh is atomic. False means retry next frame; oversized meshes return
    /// the minimum required cap instead of bypassing the upload limit.
    pub fn prepare_geometry(
        &mut self,
        pool: &mut GeometryPool,
        asset: &CachedAsset,
    ) -> Result<bool, BufferTooLarge> {
        if pool.uvs.is_none() {
            let backfill = pool
                .slots
                .values()
                .map(|s| u64::from(s.vertex_count) * 8)
                .sum::<u64>();
            let limit = self.budget.upload_bytes_per_frame;
            if backfill > limit {
                return Err(BufferTooLarge {
                    required: backfill,
                    limit,
                });
            }
            pool.enable_uvs(&self.device, &self.queue);
            self.stats.geometry_uploaded += backfill;
        }
        for g in &asset.geometries {
            if pool.slot(g.key()).is_some_and(|s| s.index_count != 0) {
                continue;
            }
            let bytes = g.vertices().len() as u64 * (GeometryPool::VERTEX_BYTES + 8)
                + g.indices().len() as u64 * 4
                + g.clusters().map_or(0, |c| {
                    c.gpu_clusters.len() as u64 * GeometryPool::CLUSTER_BYTES
                        + (c.local_verts.len() + c.local_tris.len()) as u64 * 4
                });
            let limit = self.budget.upload_bytes_per_frame;
            if bytes > limit {
                return Err(BufferTooLarge {
                    required: bytes,
                    limit,
                });
            }
            if bytes + self.stats.geometry_uploaded > limit {
                return Ok(false);
            }
            self.trim_geometry(pool, self.flat_bytes + bytes);
            let required = self.stats.geometry_bytes + bytes;
            if required > self.budget.geometry_bytes {
                return Err(BufferTooLarge {
                    required,
                    limit: self.budget.geometry_bytes,
                });
            }
            pool.ensure_base(&self.device, &self.queue, g)?;
            self.flat_bytes += bytes;
            self.stats.geometry_uploaded += bytes;
            self.stats.geometry_bytes = required;
        }
        Ok(true)
    }

    /// Request the projected longest side in pixels. Higher priority wins;
    /// multiple views referencing the same content share the largest request.
    pub fn request(&mut self, source: &Arc<SharedImage>, side: u32, priority: u32) {
        if side == 0 {
            return;
        }
        let key = Arc::as_ptr(source).addr();
        let entry = self.entries.entry(key).or_insert_with(|| {
            self.sequence += 1;
            Entry {
                source: source.clone(),
                last_seen: self.frame,
                priority,
                side,
                target: None,
                preview: false,
                active: None,
                pending: None,
                sequence: self.sequence,
            }
        });
        if entry.last_seen != self.frame {
            entry.side = side;
            entry.priority = priority;
            entry.last_seen = self.frame;
        } else {
            entry.side = entry.side.max(side);
            entry.priority = entry.priority.max(priority);
        }
    }

    pub fn request_asset(&mut self, asset: &CachedAsset, side: u32, priority: u32) {
        for image in asset.images.iter().flatten() {
            self.request(image, side, priority);
        }
    }

    pub fn texture(&self, source: &Arc<SharedImage>) -> Option<&Texture> {
        self.entries
            .get(&Arc::as_ptr(source).addr())?
            .active
            .as_ref()
            .map(|r| &r.texture)
    }

    #[cfg(feature = "pbr")]
    pub fn materials(
        &mut self,
        asset: &CachedAsset,
    ) -> Result<crate::texture::MaterialTable, TextureError> {
        let mut maps = asset
            .images
            .each_ref()
            .map(|image| image.as_ref().and_then(|s| self.texture(s)).cloned());
        asset.material_table(
            |i| Ok(maps[i].take()),
            || {
                if let Some(fallback) = &self.fallback {
                    return Ok(fallback.clone());
                }
                let fallback = super::upload::scalar_binding(&self.device)?;
                self.fallback = Some(fallback.clone());
                Ok(fallback)
            },
        )
    }

    /// Reserve a minimum tail for visible arrays before spending on detail.
    /// Keep cold arrays in MRU order only with genuinely spare capacity.
    pub fn plan(&mut self) {
        self.order.clear();
        self.order.extend(self.entries.keys().copied());
        self.order.sort_unstable_by_key(|key| {
            let e = &self.entries[key];
            (Reverse(e.last_seen), Reverse(e.priority), e.sequence)
        });
        let limit = self.device.limits().max_texture_dimension_2d;
        let mut free = self.budget.texture_bytes;
        let visible = self
            .order
            .partition_point(|key| self.entries[key].last_seen == self.frame);
        let (hot, cold) = self.order.split_at(visible);
        for key in hot {
            if let Some(e) = self.entries.get_mut(key) {
                e.target = e.source.tail(1, free, limit);
                if let Some(tail) = e.target {
                    free -= tail.bytes;
                } else {
                    self.stats.denied += 1;
                }
            }
        }
        for key in hot {
            if let Some(e) = self.entries.get_mut(key)
                && let Some(minimum) = e.target
            {
                let available = free + minimum.bytes;
                let desired = e.source.tail(e.side, available, limit).unwrap_or(minimum);
                // Publish a small preview first on multi-frame uploads.
                let target = if e.active.is_none()
                    && e.pending.is_none()
                    && desired.bytes > self.budget.upload_bytes_per_frame
                {
                    minimum
                } else if let Some(p) = &e.pending
                    && p.allocation.tail.bytes <= desired.bytes
                {
                    p.allocation.tail
                } else {
                    desired
                };
                e.preview = target != desired;
                free = available - desired.bytes;
                e.target = Some(target);
            }
        }
        for key in cold {
            if let Some(e) = self.entries.get_mut(key) {
                e.preview = false;
                e.target = e
                    .active
                    .as_ref()
                    .map(|a| a.tail)
                    .filter(|t| t.bytes <= free);
                if let Some(t) = e.target {
                    free -= t.bytes;
                }
            }
        }
        // Reserve replacement headroom before any new allocation. If tight,
        // unbind the old version first and use scalar factors until complete.
        for key in &self.order {
            let Some(e) = self.entries.get_mut(key) else {
                continue;
            };
            if e.pending
                .as_ref()
                .is_some_and(|p| Some(p.allocation.tail) != e.target)
            {
                e.pending = None;
            }
            if let Some(active) = &e.active
                && Some(active.tail) != e.target
            {
                if e.target.is_some() && active.tail.bytes <= free {
                    free -= active.tail.bytes;
                } else {
                    e.active = None;
                    self.generation += 1;
                    self.stats.evicted += 1;
                }
            }
        }
    }

    /// Call once after submitting requests and before the renderer ticks DAG
    /// streaming. Stats describe native uploads; DAG counters live on the pool.
    pub fn update(&mut self, pool: &mut GeometryPool) -> Result<ResourceStats, TextureError> {
        self.plan();
        let budget = self
            .budget
            .upload_bytes_per_frame
            .saturating_sub(self.stats.geometry_uploaded);
        let mut remaining = budget;
        for key in &self.order {
            let Some(e) = self.entries.get_mut(key) else {
                continue;
            };
            let Some(tail) = e.target else {
                continue;
            };
            if e.active.as_ref().is_some_and(|a| a.tail == tail) {
                self.stats.cache_hits += usize::from(e.last_seen == self.frame);
            } else if remaining >= 16 {
                if e.pending.is_none() {
                    let layout = e.source.header.layout(tail.first)?;
                    let texture = Texture::allocate(&self.device, layout)?;
                    e.pending = Some(Upload {
                        allocation: Resident { texture, tail },
                        layout,
                        mip: layout.mip_count - 1,
                        offset: 0,
                    });
                }
                if let Some(upload) = &mut e.pending
                    && upload.advance(&e.source, &self.queue, &mut remaining)?
                {
                    e.active = e.pending.take().map(|p| p.allocation);
                    self.generation += 1;
                }
            }
            if e.preview || e.active.as_ref().is_none_or(|a| a.tail != tail) {
                self.stats.pending += 1;
            }
            if let Some(a) = &e.active {
                self.stats.texture_bytes += a.tail.bytes;
                self.stats.resident += 1;
            }
            if let Some(p) = &e.pending {
                self.stats.texture_bytes += p.allocation.tail.bytes;
            }
        }
        self.entries
            .retain(|_, e| e.active.is_some() || e.pending.is_some());
        self.stats.texture_uploaded = budget - remaining;
        pool.policy = StreamingPolicy::Budgeted {
            upload_bytes_per_frame: remaining,
            // Zero means unlimited for the legacy policy. A byte cannot fit a page.
            max_resident_bytes: self
                .budget
                .geometry_bytes
                .saturating_sub(self.flat_bytes)
                .max(1),
        };
        Ok(self.stats)
    }
}
