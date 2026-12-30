//! Per-device residency. Call begin_frame, request visible resources, then
//! update before rendering. The renderer spends the remaining upload allowance
//! on DAG refinement. Budgets count payload, not driver alignment, pool spare
//! capacity, fixed bindings or external clones. Replace old material snapshots
//! on generation changes; retaining them also retains their GPU allocations.
use super::cache::{CachedAsset, SharedImage};
use crate::{
    gpu::{BufferTooLarge, GeometryPool},
    store::KeyMap,
    streaming::StreamingPolicy,
    texture::{Texture, TextureError, TextureLayout},
};
use std::{cmp::Reverse, sync::Arc};
use wgpu as w;

pub mod admission;
pub mod handoff;
pub mod meshes;

#[derive(Debug, Clone, Copy)]
pub struct ResourceBudget {
    pub geometry_bytes: u64,
    pub texture_bytes: u64,
    /// Shared by meshes, cluster pages, instance pages and textures. Only a cluster page that is
    /// larger than all of it exceeds it: it goes alone in its frame. 0 pauses uploads.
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

impl ResourceBudget {
    /// Desktop 4K budget (512 MiB textures, 256 MiB geometry, 16 MiB/frame upload).
    pub fn high_vram() -> Self {
        Self {
            geometry_bytes: 256 << 20,
            texture_bytes: 512 << 20,
            upload_bytes_per_frame: 16 << 20,
        }
    }

    pub fn with_texture_cap(mut self, texture_bytes: u64) -> Self {
        self.texture_bytes = texture_bytes;
        self
    }
}

#[derive(Default, Clone, Copy, Debug)]
pub struct ResourceStats {
    pub created: usize,
    /// Requested this frame and skipped: images ([`Entry::error`]), geometry
    /// ([`ResidencyManager::rejected`]) and instance pages (`InstanceStream::failed`).
    pub failed: usize,
    pub geometry_bytes: u64,
    /// Includes partially uploaded allocations and old versions during replacement.
    pub texture_bytes: u64,
    pub geometry_uploaded: u64,
    pub instance_uploaded: u64,
    pub texture_uploaded: u64,
    /// Shared mip payload copied on-device, not charged to host bandwidth.
    pub texture_copied: u64,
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
    /// A no-overlap replacement must be uploadable in full right now. Disk
    /// uploads walk mips backwards; require the entire suffix in one ready
    /// page so no later window can fault after releasing the old allocation.
    pub fn can_replace(
        &self,
        tail: Tail,
        remaining: u64,
        #[cfg(feature = "range-streaming")] pages: &mut super::ranges::PageCache,
    ) -> Result<bool, TextureError> {
        if tail.bytes > remaining {
            return Ok(false);
        }
        let levels = self
            .levels
            .get(tail.first as usize..)
            .filter(|levels| !levels.is_empty())
            .ok_or(TextureError::InvalidMipCount)?;
        #[cfg(feature = "range-streaming")]
        if let Some(file) = &self.disk {
            if tail.bytes > (pages.budget.min(super::ranges::PageCache::WINDOW) & !15) as u64 {
                return Ok(false);
            }
            let start = levels[0].start;
            let end = self.levels.last().ok_or(TextureError::InvalidMipCount)?.end;
            return Ok(pages
                .window(file, start..end, 0)
                .map_err(|e| TextureError::Read(e.kind()))?
                .is_some_and(|data| data.len() as u64 == tail.bytes));
        }
        Ok(levels.iter().all(|r| self.file.get(r.clone()).is_some()))
    }
    /// Pick the largest valid texture suffix within the requested footprint, or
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
            let (block, _) = self.header.block();
            if w >= block && h >= block && (w | h).is_multiple_of(block) {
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
    /// Exclusive source mip index of the host transfer.
    pub end_mip: u32,
    pub offset: usize,
}

impl Upload {
    /// Write complete levels when possible, otherwise split at layer, row
    /// or individual block boundaries. Never expose a partially filled view.
    pub fn advance(
        &mut self,
        source: &SharedImage,
        queue: &w::Queue,
        remaining: &mut u64,
        #[cfg(feature = "range-streaming")] pages: &mut super::ranges::PageCache,
    ) -> Result<bool, TextureError> {
        let (block, bytes) = source.header.block();
        while *remaining >= bytes as u64 {
            let level = self.layout.level(self.mip)?;
            let mip = self.allocation.tail.first + self.mip;
            let range = source
                .levels
                .get(mip as usize)
                .ok_or(TextureError::InvalidMipCount)?;
            level.check(range.len() as u64)?;
            if self.offset >= range.len() || !self.offset.is_multiple_of(bytes) {
                return Err(TextureError::InvalidSize);
            }
            let memory = source
                .level(mip as usize)
                .and_then(|v| v.get(self.offset..));
            #[cfg(feature = "range-streaming")]
            let memory = if let Some(file) = &source.disk {
                // Combine the small, contiguous suffix into one read. Never read a
                // larger mip than requested; a partial page can also split a row.
                let first = source
                    .levels
                    .get(self.allocation.tail.first as usize)
                    .ok_or(TextureError::InvalidMipCount)?
                    .start;
                let end = source
                    .levels
                    .get(self.end_mip as usize - 1)
                    .ok_or(TextureError::InvalidMipCount)?
                    .end;
                let relative = range
                    .start
                    .checked_sub(first)
                    .and_then(|n| n.checked_add(self.offset))
                    .ok_or(TextureError::InvalidSize)?;
                let Some(data) = pages
                    .window(file, first..end, relative)
                    .map_err(|e| TextureError::Read(e.kind()))?
                else {
                    return Ok(false);
                };
                Some(&data[..data.len().min(range.len() - self.offset)])
            } else {
                memory
            };
            let data = memory.ok_or(TextureError::InvalidMipCount)?;
            let texture = &self.allocation.texture;
            if self.offset == 0 && data.len() == range.len() && data.len() as u64 <= *remaining {
                texture.write(queue, level, data);
                *remaining -= data.len() as u64;
            } else {
                let pitch = level.bytes_per_row as usize;
                let rows = level.rows_per_image as usize;
                let x = self.offset % pitch;
                let y = self.offset / pitch % rows;
                let z = self.offset / pitch / rows;
                let available = (*remaining).min(data.len() as u64) as usize / bytes * bytes;
                if available == 0 {
                    return Err(TextureError::InvalidSize);
                }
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
                            x: (x / bytes * block as usize) as u32,
                            y: y as u32 * block,
                            z: z as u32,
                        },
                        ..texture.texture.as_image_copy()
                    },
                    &data[..len],
                    w::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(width as u32),
                        rows_per_image: Some(height as u32),
                    },
                    w::Extent3d {
                        width: (width / bytes * block as usize) as u32,
                        height: height as u32 * block,
                        depth_or_array_layers: 1,
                    },
                );
                *remaining -= len as u64;
                self.offset += len;
                if self.offset < range.len() {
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
    /// A failed image is quarantined until cleared by the caller or released.
    pub error: Option<TextureError>,
    pub source: Arc<SharedImage>,
    pub last_seen: u64,
    pub priority: u32,
    pub side: u32,
    pub speculative: bool,
    pub target: Option<Tail>,
    pub preview: bool,
    /// Old and new tails cannot coexist. Only swap on a complete transfer.
    pub atomic_swap: bool,
    pub active: Option<Resident>,
    pub pending: Option<Box<Upload>>,
    pub sequence: u64,
}

/// Compute once per entry, not inside O(n log n) sorting comparisons.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
pub struct Retention {
    pub seen: Reverse<u64>,
    pub speculative: bool,
    pub score: Reverse<u64>,
    pub sequence: u64,
    pub key: usize,
}

pub struct ResidencyManager {
    pub device: w::Device,
    pub queue: w::Queue,
    pub budget: ResourceBudget,
    /// Persistent display storage sharing the texture cap. Set before planning.
    pub display_bytes: u64,
    /// Two-tier displays sample only the minimum tail and this detail side.
    /// None admits all intermediate mip levels.
    pub detail_side: Option<u32>,
    pub ranking: Vec<Retention>,
    /// Ordinary replacements per frame; a smaller hard byte cap takes precedence.
    pub eviction_limit: usize,
    pub creation_limit: usize,
    /// Worst-ranked unfunded residents are popped first, only on actual admission.
    pub victims: Vec<usize>,
    pub stats: ResourceStats,
    pub entries: KeyMap<Entry>,
    pub order: Vec<usize>,
    #[cfg(feature = "range-streaming")]
    pub refinements: Vec<usize>,
    pub frame: u64,
    pub generation: u64,
    pub sequence: u64,
    /// Fixed geometry payload: indexed ranges, flat clusters and DAG metadata.
    pub flat_bytes: u64,
    /// Upload kept free in this frame for [`VirtualStreamer::deferred_bytes`].
    ///
    /// [`VirtualStreamer::deferred_bytes`]: crate::streaming::VirtualStreamer::deferred_bytes
    pub page_reserve: u64,
    /// [`VirtualStreamer::frame_counter`] at the last [`Self::begin_frame`].
    ///
    /// [`VirtualStreamer::frame_counter`]: crate::streaming::VirtualStreamer::frame_counter
    pub page_tick: u64,
    /// Geometry ([`crate::geometry::Geometry::key`]) that no later frame can admit under
    /// this budget, and why. Cleared by [`Self::begin_frame`].
    pub rejected: Vec<(usize, BufferTooLarge)>,
    #[cfg(feature = "range-streaming")]
    pub pages: super::ranges::PageCache,
    #[cfg(feature = "pbr")]
    pub fallback: Option<Texture>,
}

impl ResidencyManager {
    pub fn new(device: &w::Device, queue: &w::Queue, budget: ResourceBudget) -> Self {
        Self {
            device: device.clone(),
            queue: queue.clone(),
            budget,
            display_bytes: 0,
            detail_side: None,
            ranking: Vec::with_capacity(32),
            eviction_limit: 64,
            creation_limit: 64,
            victims: Vec::with_capacity(64),
            stats: ResourceStats::default(),
            entries: KeyMap::with_capacity_and_hasher(32, Default::default()),
            order: Vec::with_capacity(32),
            #[cfg(feature = "range-streaming")]
            refinements: Vec::with_capacity(32),
            frame: 0,
            generation: 0,
            sequence: 0,
            flat_bytes: 0,
            page_reserve: 0,
            page_tick: 0,
            rejected: Vec::with_capacity(8),
            #[cfg(feature = "range-streaming")]
            pages: super::ranges::PageCache::new(32 << 20),
            #[cfg(feature = "pbr")]
            fallback: None,
        }
    }

    pub fn begin_frame(&mut self, pool: &mut GeometryPool) {
        self.frame += 1;
        #[cfg(feature = "range-streaming")]
        self.pages.poll();
        self.stats = ResourceStats::default();
        self.rejected.clear();
        pool.release_dead();
        pool.strict_budget = true;
        // Once per tick, so that textures go on where nothing is drawn, as in a loading screen.
        let streamer = &mut pool.streamer;
        let asked = streamer.readback.is_pending() && streamer.frame_counter != self.page_tick;
        self.page_reserve = if asked { streamer.deferred_bytes } else { 0 };
        self.page_tick = streamer.frame_counter;
        streamer.shared_upload_bytes = self.budget.upload_bytes_per_frame;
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
                    + GeometryPool::dag_metadata_bytes(s.dag_tile_count, s.dag_group_count)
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
        pool.trim_resident_bytes(&self.queue, limit);
        self.stats.geometry_bytes = self.flat_bytes + pool.streamer.resident_bytes;
    }

    /// Host transfers share one frame allowance, independent of submission order.
    pub fn remaining_upload(&self) -> u64 {
        self.budget
            .upload_bytes_per_frame
            .saturating_sub(self.stats.geometry_uploaded)
            .saturating_sub(self.stats.instance_uploaded)
            .saturating_sub(self.stats.texture_uploaded)
    }

    /// Admit native flat meshlets before instantiating their nodes. Each flat
    /// mesh is atomic. False means retry next frame. Oversized meshes return
    /// the minimum required cap instead of bypassing the upload limit, once all
    /// the others are resident.
    pub fn prepare_geometry(
        &mut self,
        pool: &mut GeometryPool,
        asset: &CachedAsset,
    ) -> Result<bool, BufferTooLarge> {
        self.prepare_meshes(pool, &asset.geometries)
    }
    /// Upload only the LOD cuts selected by the existing visibility pass.
    pub fn prepare_meshes<'a>(
        &mut self,
        pool: &mut GeometryPool,
        meshes: impl IntoIterator<Item = &'a crate::geometry::Geometry>,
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
            if backfill > self.remaining_upload() {
                return Ok(false);
            }
            pool.enable_uvs(&self.device, &self.queue);
            self.stats.geometry_uploaded += backfill;
        }
        let mut refused = None;
        for g in meshes {
            if pool.slot(g.key()).is_some_and(|s| s.index_count != 0) {
                continue;
            }
            match self.admit_mesh(pool, g) {
                Ok(true) => {}
                Ok(false) => return Ok(false),
                Err(error) => _ = refused.get_or_insert(error),
            }
        }
        refused.map_or(Ok(true), Err)
    }

    /// Request the projected longest side in pixels. Higher priority wins;
    /// multiple views referencing the same content share the largest request.
    pub fn request(&mut self, source: &Arc<SharedImage>, side: u32, priority: u32) {
        if side == 0 {
            return;
        }
        self.record_request(source, side, priority, false);
    }

    /// Speculative previews must not reduce visible detail or take its upload turn.
    pub fn prefetch(&mut self, source: &Arc<SharedImage>) {
        self.record_request(source, 1, 0, true);
    }

    pub fn record_request(
        &mut self,
        source: &Arc<SharedImage>,
        side: u32,
        priority: u32,
        speculative: bool,
    ) {
        let key = Arc::as_ptr(source).addr();
        let entry = self.entries.entry(key).or_insert_with(|| {
            self.sequence += 1;
            Entry {
                error: None,
                source: source.clone(),
                last_seen: self.frame,
                priority,
                side,
                speculative,
                target: None,
                preview: false,
                atomic_swap: false,
                active: None,
                pending: None,
                sequence: self.sequence,
            }
        });
        if entry.last_seen != self.frame {
            entry.side = side;
            entry.speculative = speculative;
            entry.priority = priority;
            entry.last_seen = self.frame;
        } else {
            entry.side = entry.side.max(side);
            entry.speculative &= speculative;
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

    /// Build a [`crate::texture::MaterialTable`] from currently resident streamed arrays
    /// while appending runtime [`super::upload::ExtraLayer`] entries (e.g. procedural decals
    /// or viewmodel maps). Returns `(table, extra_map_ids)` matching `Asset::upload_materials_with_extra`.
    #[cfg(feature = "pbr")]
    pub fn materials_with_extra(
        &mut self,
        asset: &CachedAsset,
        extra: &[super::upload::ExtraLayer<'_>],
    ) -> Result<(crate::texture::MaterialTable, Vec<u32>), TextureError> {
        if extra.is_empty() {
            return Ok((self.materials(asset)?, Vec::new()));
        }
        let mut existing: [Option<TextureLayout>; super::IMAGE_SLOTS] = [None; super::IMAGE_SLOTS];
        let mut base_counts = [0u32; super::IMAGE_SLOTS];
        for (i, img) in asset.images.iter().enumerate() {
            if let Some(img) = img {
                existing[i] = Some(img.header.layout(0)?);
                base_counts[i] = img.header.layers;
            }
        }
        let plan = super::upload::plan_extra_layers(&self.device, &existing, &base_counts, extra)?;
        let mut maps: [Option<Texture>; super::IMAGE_SLOTS] = [const { None }; super::IMAGE_SLOTS];
        for i in 0..super::IMAGE_SLOTS {
            if plan.per_binding[i].is_empty() {
                maps[i] = asset.images[i]
                    .as_ref()
                    .and_then(|s| self.texture(s))
                    .cloned();
            } else if let Some(img) = &asset.images[i] {
                let res = self
                    .entries
                    .get(&Arc::as_ptr(img).addr())
                    .and_then(|e| e.active.as_ref())
                    .map(|r| (&r.texture, r.tail.first));
                let full = existing[i].ok_or(TextureError::InvalidSize)?;
                maps[i] = Some(super::upload::combine_resident_with_extra(
                    &self.device,
                    &self.queue,
                    res,
                    img.header.layers,
                    full,
                    &plan.per_binding[i],
                )?);
            } else if let Some(layout) = plan.planned[i] {
                maps[i] = Some(Texture::upload_per_layer(
                    &self.device,
                    &self.queue,
                    layout,
                    &plan.per_binding[i],
                )?);
            }
        }
        let table = asset.material_table(
            |i| Ok(maps[i].take()),
            || {
                if let Some(fallback) = &self.fallback {
                    return Ok(fallback.clone());
                }
                let fallback = super::upload::scalar_binding(&self.device)?;
                self.fallback = Some(fallback.clone());
                Ok(fallback)
            },
        )?;
        Ok((table, plan.ids))
    }

    /// Reserve a minimum tail for visible arrays before spending on detail.
    /// Keep cold arrays in MRU order only with genuinely spare capacity.
    pub fn plan(&mut self) -> Result<(), TextureError> {
        self.ranking.clear();
        self.ranking.reserve(self.entries.len());
        self.ranking.extend(self.entries.iter().map(|(&key, e)| {
            // A challenger needs a meaningful improvement over a resident or
            // in-flight tail. Never put speculative work ahead of current demand.
            let priority = u64::from(e.priority);
            let bonus = if e.active.is_some() || e.pending.is_some() {
                let detail = e
                    .pending
                    .as_ref()
                    .map(|p| &p.allocation)
                    .or(e.active.as_ref())
                    .is_some_and(|r| {
                        (e.source.header.width.max(e.source.header.height) >> r.tail.first)
                            > e.source.header.block().0
                    });
                priority / if detail { 4 } else { 8 }
            } else {
                0
            };
            Retention {
                seen: Reverse(e.last_seen),
                speculative: e.speculative,
                score: Reverse(priority + bonus),
                sequence: e.sequence,
                key,
            }
        }));
        self.ranking.sort_unstable();
        self.order.clear();
        self.order.reserve(self.ranking.len());
        self.order.extend(self.ranking.iter().map(|r| r.key));
        let limit = self.device.limits().max_texture_dimension_2d;
        let bandwidth = self.divisible_upload();
        let mut free = self.budget.texture_bytes.saturating_sub(self.display_bytes);
        let visible = self
            .ranking
            .partition_point(|r| r.seen.0 == self.frame && !r.speculative);
        let (hot, cold) = self.order.split_at(visible);
        for key in hot {
            if let Some(e) = self.entries.get_mut(key) {
                if e.error.is_some() {
                    self.stats.failed += 1;
                    e.target = e
                        .active
                        .as_ref()
                        .map(|a| a.tail)
                        .filter(|t| t.bytes <= free);
                } else {
                    e.target = e.source.tail(1, free, limit);
                }
                if let Some(tail) = e.target {
                    free -= tail.bytes;
                } else {
                    self.stats.denied += 1;
                }
            }
        }
        for key in hot {
            if let Some(e) = self.entries.get_mut(key)
                && e.error.is_none()
                && let Some(minimum) = e.target
            {
                let available = free + minimum.bytes;
                let select = |bytes| {
                    if let Some(detail) = self.detail_side {
                        // Do not pay for a resolution the atlas cannot display.
                        if e.side < detail {
                            return minimum;
                        }
                        return e
                            .source
                            .tail(detail, bytes, limit)
                            .filter(|t| {
                                e.source.header.width.max(e.source.header.height) >> t.first
                                    == detail
                            })
                            .unwrap_or(minimum);
                    }
                    e.source.tail(e.side, bytes, limit).unwrap_or(minimum)
                };
                let desired = select(available);
                // Publish previews before detail on multi-frame transfers. A disk
                // miss always costs at least one frame, even for a small upload.
                let progressive = desired.bytes > bandwidth;
                #[cfg(feature = "range-streaming")]
                let progressive = progressive || e.source.disk.is_some();
                // If a single-frame swap is impossible, spend only what can
                // coexist with the preview. Leave the rest for other textures.
                let affordable = if let Some(old) = &e.active
                    && desired.bytes > old.tail.bytes
                    && available - desired.bytes < old.tail.bytes
                    // Don't demote lower-ranked residents for an atomic swap
                    // that is still waiting for host bandwidth or a disk page.
                    && !e.source.can_replace(
                        desired,
                        bandwidth,
                        #[cfg(feature = "range-streaming")]
                        &mut self.pages,
                    ).unwrap_or_else(|err| {e.error = Some(err); self.stats.failed += 1; false})
                {
                    let smaller = select(available - old.tail.bytes);
                    if smaller.bytes > old.tail.bytes {
                        smaller
                    } else {
                        old.tail
                    }
                } else {
                    desired
                };
                let target = if e.active.is_none() && e.pending.is_none() && progressive {
                    minimum
                } else if let Some(p) = &e.pending
                    && p.allocation.tail.bytes <= affordable.bytes
                {
                    p.allocation.tail
                } else {
                    affordable
                };
                e.preview = target != desired;
                e.target = Some(target);
                // Reserve only this frame's actual target, not a future refinement.
                free = available - target.bytes;
                e.atomic_swap = false;
                if let Some(old) = &e.active
                    && old.tail.bytes < target.bytes
                {
                    if old.tail.bytes <= free {
                        free -= old.tail.bytes;
                    } else {
                        // Reuse the larger reservation only for a complete transfer.
                        e.atomic_swap = true;
                    }
                }
            }
        }
        // Keep excess detail only after funding every requested visible tail.
        // A downshift with spare memory should cost no transfers or rebinds.
        for key in hot {
            if let Some(e) = self.entries.get_mut(key)
                && let (Some(old), Some(target)) = (&e.active, e.target)
                && old.tail.bytes > target.bytes
            {
                let extra = old.tail.bytes - target.bytes;
                if extra <= free {
                    free -= extra;
                    e.target = Some(old.tail);
                    e.preview = false;
                }
            }
        }
        for key in cold {
            if let Some(e) = self.entries.get_mut(key) {
                e.preview = false;
                e.atomic_swap = false;
                e.target = e
                    .active
                    .as_ref()
                    .map(|a| a.tail)
                    .filter(|t| t.bytes <= free);
                if e.last_seen == self.frame && e.active.is_none() {
                    if e.error.is_some() {
                        self.stats.failed += 1;
                        e.target = e
                            .active
                            .as_ref()
                            .map(|a| a.tail)
                            .filter(|t| t.bytes <= free);
                    } else {
                        e.target = e.source.tail(1, free, limit);
                    }
                }
                if let Some(t) = e.target {
                    free -= t.bytes;
                }
            }
        }
        self.stats.texture_bytes = self.display_bytes;
        self.victims.clear();
        for key in &self.order {
            let Some(e) = self.entries.get_mut(key) else {
                continue;
            };
            // Pause a single missing observation, without scheduling any I/O.
            if self.frame.wrapping_sub(e.last_seen) == 1
                && let Some(p) = &e.pending
                && p.allocation.tail.bytes <= free
                && (e.active.is_none() || e.target.is_some())
            {
                e.target = Some(p.allocation.tail);
                free -= p.allocation.tail.bytes;
            } else if e.atomic_swap
                || e.pending
                    .as_ref()
                    .is_some_and(|p| Some(p.allocation.tail) != e.target)
            {
                e.pending = None;
            }
            if let Some(old) = &e.active {
                self.stats.texture_bytes += old.tail.bytes;
                if e.target.is_none() {
                    self.victims.push(*key);
                }
            }
            if let Some(p) = &e.pending {
                self.stats.texture_bytes += p.allocation.tail.bytes;
            }
        }
        self.trim_residents();
        Ok(())
    }

    /// Call once after submitting requests and before the renderer ticks DAG
    /// streaming. Stats describe native uploads; DAG counters live on the pool.
    pub fn update(&mut self, pool: &mut GeometryPool) -> Result<ResourceStats, TextureError> {
        if self.display_bytes > self.budget.texture_bytes {
            return Err(TextureError::InvalidSize);
        }
        if let Some(stats) = self.try_idle_update(pool) {
            return Ok(stats);
        }
        self.plan()?;
        let budget = self.divisible_upload();
        let mut remaining = budget;
        #[cfg(feature = "mip-reuse")]
        let mut copies = None;
        let result = self.transfer(
            &mut remaining,
            #[cfg(feature = "mip-reuse")]
            &mut copies,
        );
        // Even if a later file failed, earlier published promotions need their suffix.
        #[cfg(feature = "mip-reuse")]
        if let Some(encoder) = copies {
            self.queue.submit([encoder.finish()]);
        }
        result?;
        self.entries.retain(|_, e| {
            self.stats.resident += usize::from(e.active.is_some());
            e.active.is_some()
                || e.pending.is_some()
                || (e.error.is_some() && e.last_seen == self.frame)
        });
        self.stats.texture_uploaded += budget - remaining;
        pool.policy = StreamingPolicy::Budgeted {
            upload_bytes_per_frame: self.remaining_upload(),
            // Zero means unlimited for the legacy policy. A byte cannot fit a page.
            max_resident_bytes: self
                .budget
                .geometry_bytes
                .saturating_sub(self.flat_bytes)
                .max(1),
        };
        Ok(self.stats)
    }

    pub fn transfer(
        &mut self,
        remaining: &mut u64,
        #[cfg(feature = "mip-reuse")] copies: &mut Option<w::CommandEncoder>,
    ) -> Result<(), TextureError> {
        // Let first-time disk previews claim worker slots before refinements.
        #[cfg(feature = "range-streaming")]
        if self
            .order
            .iter()
            .any(|key| self.entries[key].preview && self.entries[key].source.disk.is_some())
        {
            self.refinements.clear();
            self.refinements.reserve(self.order.len());
            self.order.retain(|key| {
                let e = &self.entries[key];
                let refine = e.speculative || (e.active.is_some() && e.source.disk.is_some());
                if refine {
                    self.refinements.push(*key);
                }
                !refine
            });
            self.order.append(&mut self.refinements);
        }
        for index in 0..self.order.len() {
            let key = self.order[index];
            if self.entries[&key].error.is_some() {
                continue;
            }
            if let Err(error) = self.transfer_one(
                key,
                remaining,
                #[cfg(feature = "mip-reuse")]
                copies,
            ) && let Some(e) = self.entries.get_mut(&key)
            {
                if let Some(pending) = e.pending.take() {
                    self.stats.texture_bytes -= pending.allocation.tail.bytes;
                }
                e.error = Some(error);
                self.stats.failed += 1;
            }
        }
        Ok(())
    }
    pub fn transfer_one(
        &mut self,
        key: usize,
        remaining: &mut u64,
        #[cfg(feature = "mip-reuse")] copies: &mut Option<w::CommandEncoder>,
    ) -> Result<(), TextureError> {
        let e = &self.entries[&key];
        let Some(tail) = e.target else {
            return Ok(());
        };
        if e.active.as_ref().is_some_and(|a| a.tail == tail) {
            self.stats.cache_hits += usize::from(e.last_seen == self.frame);
            self.stats.pending += usize::from(e.preview);
            return Ok(());
        }
        if e.last_seen != self.frame
            || (e.active.as_ref().is_none_or(|a| a.tail.bytes <= tail.bytes)
                && *remaining < e.source.header.block().1 as u64)
            || (e.pending.is_none() && self.stats.created >= self.creation_limit)
            || (e.pending.is_none() && !self.admit(key, tail, *remaining)?)
        {
            if self.entries[&key]
                .active
                .as_ref()
                .is_none_or(|a| a.tail != tail)
            {
                self.stats.pending += 1;
            }
            return Ok(());
        }
        let Some(e) = self.entries.get_mut(&key) else {
            return Ok(());
        };
        if let Some(upload) = &mut e.pending
            && upload.advance(
                &e.source,
                &self.queue,
                remaining,
                #[cfg(feature = "range-streaming")]
                &mut self.pages,
            )?
        {
            #[cfg(feature = "mip-reuse")]
            if let Some(old) = &e.active
                && let Some(start) = old.tail.first.checked_sub(tail.first)
            {
                let encoder = copies
                    .get_or_insert_with(|| self.device.create_command_encoder(&Default::default()));
                for mip in start..upload.layout.mip_count {
                    encoder.copy_texture_to_texture(
                        w::TexelCopyTextureInfo {
                            mip_level: mip - start,
                            ..old.texture.texture.as_image_copy()
                        },
                        w::TexelCopyTextureInfo {
                            mip_level: mip,
                            ..upload.allocation.texture.texture.as_image_copy()
                        },
                        upload.layout.level(mip)?.physical,
                    );
                }
                self.stats.texture_copied += old.tail.bytes;
            }
            if let Some(old) = &e.active {
                self.stats.texture_bytes -= old.tail.bytes;
            }
            e.active = e.pending.take().map(|p| p.allocation);
            self.generation += 1;
        }
        if e.preview || e.active.as_ref().is_none_or(|a| a.tail != tail) {
            self.stats.pending += 1;
        }
        Ok(())
    }
}
