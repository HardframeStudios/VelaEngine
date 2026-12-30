//! Interned mesh kinds: everything classification reads from a [`Mesh`], shared
//! by all rows with the same geometry, levels and flags. A view then walks the
//! compact `kind` and `lod_scale` streams of the [`InstanceTable`] instead of
//! the scene's `Mesh` column, whose rows span several cache lines each.
use super::{
    Batch, InstanceTable, MeshExtractCtx, RenderList,
    lod::{FADE_STEPS, LodCut, blend_cut},
    stretch,
};
use crate::{
    geometry::{Geometry, Level, Mesh},
    simd,
    store::{KeyHasher, KeyMap},
    workers,
};
use glam::Vec3;
use std::{
    collections::{HashMap, hash_map::Entry},
    hash::{BuildHasherDefault, Hash, Hasher},
    num::NonZeroU32,
    sync::{Arc, PoisonError},
};

/// Identity of a kind. The addresses stay unique while the kind holds its `Arc`s.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KindKey {
    #[cfg(feature = "textures")]
    pub base_map: Option<u32>,
    #[cfg(feature = "pbr")]
    pub material_id: Option<u32>,
    pub geometry: usize,
    /// Address of the level list, zero without levels.
    pub levels: usize,
    pub radius: u32,
    pub layers: u32,
    pub cast_shadows: bool,
    pub static_caster: bool,
    pub use_clusters: bool,
    pub max_distance: u32,
    pub min_screen_pixels: u32,
    pub lod_bias: u32,
}
impl KindKey {
    #[inline]
    pub fn of(mesh: &Mesh) -> Self {
        Self {
            #[cfg(feature = "textures")]
            base_map: mesh.base_map,
            #[cfg(feature = "pbr")]
            material_id: mesh.material_id,
            geometry: mesh.geometry.key(),
            levels: mesh
                .levels
                .as_ref()
                .map_or(0, |levels| Arc::as_ptr(levels) as usize),
            radius: mesh.radius.to_bits(),
            layers: mesh.layers,
            cast_shadows: mesh.cast_shadows,
            static_caster: mesh.static_caster,
            use_clusters: mesh.use_clusters,
            max_distance: if mesh.max_distance > 0.0 {
                mesh.max_distance.to_bits()
            } else {
                0
            },
            min_screen_pixels: if mesh.min_screen_pixels > 0.0 {
                mesh.min_screen_pixels.to_bits()
            } else {
                0
            },
            lod_bias: if mesh.lod_bias.is_finite() && mesh.lod_bias > 0.0 {
                mesh.lod_bias.max(1e-3).to_bits()
            } else {
                1.0f32.to_bits()
            },
        }
    }
}
impl Hash for KindKey {
    /// One word for [`KeyHasher`]: equality settles the rare folded collision.
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        let flags = u64::from(self.cast_shadows)
            | u64::from(self.static_caster) << 1
            | u64::from(self.use_clusters) << 2;
        #[cfg(feature = "textures")]
        let flags = flags ^ self.base_map.map_or(0, |id| (u64::from(id) + 1) << 3);
        #[cfg(feature = "pbr")]
        let flags = flags
            ^ self
                .material_id
                .map_or(0, |id| (u64::from(id) + 1).rotate_left(36));
        state.write_u64(
            self.geometry as u64
                ^ (self.levels as u64).rotate_left(21)
                ^ (u64::from(self.radius) << 32 | u64::from(self.layers)).rotate_left(7)
                ^ (u64::from(self.max_distance) << 32 | u64::from(self.min_screen_pixels))
                    .rotate_left(13)
                ^ u64::from(self.lod_bias).rotate_left(29)
                ^ flags,
        );
    }
}

/// One drawable geometry of a kind: the base mesh (error zero) or a level.
#[derive(Clone)]
pub struct KindLevel {
    pub geometry: Geometry,
    pub error: f32,
    /// Cluster count of a clustered geometry.
    pub clusters: Option<u32>,
}
impl super::lod::LodError for KindLevel {
    #[inline]
    fn error(&self) -> f32 {
        self.error
    }
}

pub struct MeshKind {
    pub deformable: bool,
    pub key: KindKey,
    /// The base geometry, then every level by ascending error. Empty once released.
    pub levels: Box<[KindLevel]>,
    /// Keeps the address in `key` from naming another list, and the list from
    /// changing in place: `Arc::make_mut` copies while this clone exists.
    pub owner: Option<Arc<Vec<Level>>>,
    /// Slot of the base geometry in a view's per-frame batch cache; the levels follow.
    pub first_slot: u32,
    /// Rows of the table using this kind.
    pub rows: u32,
    pub radius: f32,
    pub layers: u32,
    pub cast_shadows: bool,
    pub static_caster: bool,
    /// Whether the kind is drawn by clusters. `key` has what the mesh asks for.
    pub use_clusters: bool,
    /// The material whose maps the clusters would lose, see [`super::mapped`].
    #[cfg(feature = "advanced-lighting")]
    pub whole_for: Option<u32>,
    pub max_distance: f32,
    pub min_screen_pixels: f32,
    pub lod_bias: f32,
}

pub type KindMap = HashMap<KindKey, u32, BuildHasherDefault<KeyHasher>>;

/// The kinds of one [`InstanceTable`], counted by the rows that use them so a
/// replaced geometry is released as soon as its last row is rewritten.
#[derive(Default)]
pub struct MeshKinds {
    /// Entry zero is the blank kind of rows not written yet: on no layer, never drawn.
    pub kinds: Vec<MeshKind>,
    pub map: KindMap,
    /// Released entries of `kinds`, reused before the list grows.
    pub free: Vec<u32>,
    /// Kind of the previous lookup: rows of one kind tend to follow each other.
    pub last: Option<(KindKey, u32)>,
    /// Batch-cache slots handed out, including those of released kinds.
    pub slots: u32,
    /// Slots of the kinds in use.
    pub live_slots: u32,
    /// The materials with maps, if meshes that would lose them are to be drawn whole.
    #[cfg(feature = "advanced-lighting")]
    pub mapped: Option<std::sync::Arc<super::mapped::MappedMaterials>>,
    /// Kinds in use that are drawn whole for that reason.
    #[cfg(feature = "advanced-lighting")]
    pub whole: usize,
}
impl MeshKind {
    pub fn blank() -> Self {
        Self {
            key: KindKey::default(),
            levels: Box::default(),
            owner: None,
            first_slot: 0,
            rows: 0,
            radius: 0.,
            layers: 0,
            cast_shadows: false,
            static_caster: false,
            deformable: false,
            use_clusters: false,
            #[cfg(feature = "advanced-lighting")]
            whole_for: None,
            max_distance: 0.0,
            min_screen_pixels: 0.0,
            lod_bias: 1.0,
        }
    }
}
impl MeshKinds {
    #[inline]
    pub fn ensure_blank(&mut self) {
        if self.kinds.is_empty() {
            self.kinds.push(MeshKind::blank());
        }
    }
    pub fn clear(&mut self) {
        // Slot zero is never interned or released. Only its row count changes.
        self.kinds.truncate(1);
        if let Some(blank) = self.kinds.first_mut() {
            blank.rows = 0;
        } else if self.kinds.capacity() > 0 {
            self.kinds.push(MeshKind::blank());
        }
        self.map.clear();
        self.free.clear();
        self.last = None;
        self.slots = 0;
        self.live_slots = 0;
        #[cfg(feature = "advanced-lighting")]
        {
            self.whole = 0;
        }
    }
    /// Index of the kind of `mesh`, created on first sight. Does not count the row.
    #[inline]
    pub fn intern(&mut self, mesh: &Mesh) -> u32 {
        let key = KindKey::of(mesh);
        if let Some((last, index)) = self.last
            && last == key
        {
            return index;
        }
        let index = match self.map.get(&key) {
            Some(&index) => index,
            None => self.insert(key, mesh),
        };
        self.last = Some((key, index));
        index
    }
    pub fn insert(&mut self, key: KindKey, mesh: &Mesh) -> u32 {
        let level = |geometry: &Geometry, error: f32| KindLevel {
            geometry: geometry.clone(),
            error,
            #[cfg(feature = "virtual-geometry")]
            clusters: geometry.clusters().map(|c| c.len() as u32),
            #[cfg(not(feature = "virtual-geometry"))]
            clusters: None,
        };
        let lods = mesh.levels.as_deref().map_or(&[][..], Vec::as_slice);
        let base = level(&mesh.geometry, 0.);
        let levels = if lods.is_empty() {
            Box::new([base]) as Box<[KindLevel]>
        } else {
            let mut levels = Vec::with_capacity(1 + lods.len());
            levels.push(base);
            levels.extend(lods.iter().map(|l| level(&l.geometry, l.error)));
            levels.into_boxed_slice()
        };
        self.push(MeshKind {
            key,
            levels,
            owner: mesh.levels.clone(),
            first_slot: 0,
            rows: 0,
            radius: mesh.radius,
            layers: mesh.layers,
            cast_shadows: mesh.cast_shadows,
            static_caster: mesh.static_caster && !mesh.deformable(),
            deformable: mesh.deformable(),
            use_clusters: mesh.use_clusters,
            #[cfg(feature = "advanced-lighting")]
            whole_for: None,
            max_distance: f32::from_bits(key.max_distance),
            min_screen_pixels: f32::from_bits(key.min_screen_pixels),
            lod_bias: f32::from_bits(key.lod_bias),
        })
    }
    /// Store a kind that is not in the map yet and give it fresh batch slots.
    pub fn push(&mut self, mut kind: MeshKind) -> u32 {
        self.ensure_blank();
        let count = kind.levels.len() as u32;
        kind.first_slot = self.slots;
        self.slots += count;
        self.live_slots += count;
        #[cfg(feature = "advanced-lighting")]
        {
            Self::choose_clusters(self.mapped.as_deref(), &mut kind);
            self.whole += usize::from(kind.whole_for.is_some());
        }
        let key = kind.key;
        let index = match self.free.pop() {
            Some(index) => {
                self.kinds[index as usize] = kind;
                index
            }
            None => {
                self.kinds.push(kind);
                self.kinds.len() as u32 - 1
            }
        };
        self.map.insert(key, index);
        index
    }
    #[inline]
    pub fn retain(&mut self, index: u32) {
        self.kinds[index as usize].rows += 1;
    }
    /// Drop one row's use of a kind and release the geometry with the last one.
    pub fn release(&mut self, index: u32) {
        let kind = &mut self.kinds[index as usize];
        kind.rows = kind.rows.saturating_sub(1);
        if kind.rows > 0 || kind.levels.is_empty() {
            return;
        }
        self.live_slots -= kind.levels.len() as u32;
        #[cfg(feature = "advanced-lighting")]
        {
            self.whole -= usize::from(kind.whole_for.take().is_some());
        }
        kind.levels = Box::default();
        kind.owner = None;
        self.map.remove(&kind.key);
        self.free.push(index);
        self.last = None;
        // Released slots are never reused, so renumber once they outweigh the live ones.
        if self.slots > 2 * self.live_slots + 64 {
            self.slots = 0;
            for kind in self.kinds.iter_mut().filter(|k| !k.levels.is_empty()) {
                kind.first_slot = self.slots;
                self.slots += kind.levels.len() as u32;
            }
        }
    }
    /// Merge a worker's kinds and row counts into this set. `remap[i]` receives
    /// the index here of the worker's kind `i`.
    pub fn absorb(&mut self, worker: &mut MeshKinds, remap: &mut Vec<u32>) {
        remap.clear();
        remap.reserve(worker.kinds.len());
        remap.push(0);
        if worker.kinds.len() > 1 {
            for kind in worker.kinds.drain(1..) {
                let index = match self.map.get(&kind.key) {
                    Some(&index) => {
                        self.kinds[index as usize].rows += kind.rows;
                        index
                    }
                    None => self.push(kind),
                };
                remap.push(index);
            }
        }
        worker.clear();
    }
}

impl InstanceTable {
    /// Kind of a row. An unwritten row has the blank one: no levels, on no layer.
    #[inline]
    pub fn kind_of(&self, row: usize) -> &MeshKind {
        &self.kinds.kinds[self.kind[row] as usize]
    }
    /// The layers of all rows, or `None` if they differ. Looks at the kinds and not at the rows.
    pub fn shared_layers(&self) -> Option<u32> {
        // The first kind is the blank one of rows that are not drawn.
        let mut used = self.kinds.kinds.iter().skip(1).filter(|k| k.rows > 0);
        let first = used.next()?.layers;
        used.all(|kind| kind.layers == first).then_some(first)
    }
    /// Kind, level cut and first coverage tag, or `None` for a filtered row.
    #[inline]
    pub fn row_cut(
        &self,
        ctx: &MeshExtractCtx,
        row: usize,
        width: f32,
    ) -> Option<(&MeshKind, LodCut, u8)> {
        let kind = self.kind_of(row);
        if kind.layers & ctx.cam_layers == 0 || (ctx.casters_only && !kind.cast_shadows) {
            return None;
        }
        if kind.max_distance > 0.0 || kind.min_screen_pixels > 0.0 {
            let center = Vec3::new(self.cx[row], self.cy[row], self.cz[row]);
            let scale = if ctx.rigid {
                self.lod_scale[row]
            } else {
                stretch(ctx.view3 * self.instances[row].world().matrix3)
            };
            let world_radius = scale * kind.radius;
            let view_dist = ctx.view_affine.transform_point3(center).length();
            if kind.max_distance > 0.0 && (view_dist - world_radius) > kind.max_distance {
                return None;
            }
            if kind.min_screen_pixels > 0.0 && ctx.screen_px_per_unit > 0.0 {
                let diameter_px = if ctx.perspective {
                    (2.0 * world_radius * ctx.screen_px_per_unit) / view_dist.max(ctx.cam_near)
                } else {
                    2.0 * world_radius * ctx.screen_px_per_unit
                };
                if diameter_px < kind.min_screen_pixels {
                    return None;
                }
            }
        }
        #[cfg(feature = "mesh-fade")]
        let fade = if let Some(fade) = ctx
            .mesh_fade
            .filter(|f| (f.near_layers | f.far_layers) & kind.layers != 0)
        {
            let center = Vec3::new(self.cx[row], self.cy[row], self.cz[row]);
            let distance = ctx.view_affine.transform_point3(center).length();
            let near = fade.near_layers & kind.layers != 0;
            let d = if near {
                distance - fade.overlap
            } else {
                distance
            };
            let mid = fade.start.midpoint(fade.end);
            let (start, end) = if width > 0. {
                (fade.start, fade.end)
            } else {
                (mid, mid)
            };
            if (near && d >= end) || (!near && d < start) {
                return None;
            }
            (width > 0.).then_some((fade, distance, near, d >= start && d < end))
        } else {
            None
        };
        let cut = if kind.levels.len() > 1 && ctx.budget > 0. {
            self.cut(ctx, kind, row, width)
        } else {
            LodCut::single(0)
        };
        #[cfg(feature = "mesh-fade")]
        if let Some((fade, distance, near, partial)) = fade
            && (partial || cut.second.is_some())
        {
            let (cut, tag) = fade.coverage(distance, near, cut)?;
            return Some((kind, cut, tag));
        }
        Some((kind, cut, cut.second.map_or(0, |(_, split)| split)))
    }
    /// Recount the rows of every kind after all of `kind` was rewritten.
    pub fn count_kinds(&mut self) {
        for kind in &mut self.kinds.kinds {
            kind.rows = 0;
        }
        for &kind in &self.kind {
            self.kinds.kinds[kind as usize].rows += 1;
        }
    }
    /// Level cut of a row with levels: [`super::lod::blend_lod`] at the row's
    /// budget inside a fade band of `width`, the coarsest level within the
    /// budget ([`Mesh::select`]) without one.
    #[inline]
    pub fn cut(&self, ctx: &MeshExtractCtx, kind: &MeshKind, row: usize, width: f32) -> LodCut {
        let center = Vec3::new(self.cx[row], self.cy[row], self.cz[row]);
        // A rigid view keeps every length, so the stretch of the world matrix
        // stored with the row equals that of the view-space matrix.
        let scale = if ctx.rigid {
            self.lod_scale[row]
        } else {
            stretch(ctx.view3 * self.instances[row].world().matrix3)
        };
        let lods = &kind.levels[1..];
        let budget = ctx.budget * kind.lod_bias;
        let inv_budget = ctx.inv_budget / kind.lod_bias;
        if width > 0. {
            let scale = scale.max(1e-12);
            let distance = if ctx.perspective {
                let center = ctx.view_affine.transform_point3(center);
                (center.length() - scale * kind.radius).max(ctx.cam_near)
            } else {
                1.
            };
            return blend_cut(lods, budget * distance / scale, width);
        }
        let rank = if ctx.perspective {
            let center = Vec3::from(ctx.view_affine.transform_point3a(center.into()));
            let sphere = simd::BoundingSphere::new(center, scale * kind.radius);
            let err_scale = scale * inv_budget;
            lods.iter().rposition(|l| {
                !simd::lod_splits_perspective(sphere, Vec3::ZERO, l.error * err_scale, ctx.cam_near)
            })
        } else {
            let max_error = budget / scale;
            lods.iter().rposition(|l| l.error <= max_error)
        };
        LodCut::single(rank.map_or(0, |i| i as u32 + 1))
    }
}

/// Batch of the geometry in `slot`, created on its first draw of this extraction.
#[inline]
pub fn slot_batch(
    slot: &mut Option<NonZeroU32>,
    groups: &mut KeyMap<usize>,
    batches: &mut Vec<Batch>,
    geometry: &Geometry,
) -> usize {
    if let Some(batch) = *slot {
        return batch.get() as usize - 1;
    }
    let batch = *groups.entry(geometry.key()).or_insert_with(|| {
        batches.push(Batch {
            geometry: geometry.clone(),
            instances: 0..0,
            clustered: 0,
        });
        batches.len() - 1
    });
    *slot = NonZeroU32::new(batch as u32 + 1);
    batch
}

/// What one worker classified: its own batches in order of first appearance and
/// its draws in ascending row order, merged by [`RenderList::classify_parallel`].
/// Aligned so that neighbouring workers never write to one cache line.
#[derive(Default)]
#[repr(align(128))]
pub struct KindChunk {
    pub groups: KeyMap<usize>,
    pub batches: Vec<Batch>,
    pub slot_batches: Vec<Option<NonZeroU32>>,
    /// Index in the list's batches of every batch of this chunk.
    pub remap: Vec<usize>,
    /// `(batch, row)` of every draw, with its fade tag and whether the GPU culls its clusters.
    pub draws: Vec<(u32, u32, u8, bool)>,
    pub simplified: usize,
    pub fading: usize,
    pub masked: bool,
    pub clusters: usize,
}
impl KindChunk {
    /// Classify the rows set in `mask`, whose bit zero is row `first`.
    pub fn classify(
        &mut self,
        mask: &[u64],
        first: usize,
        table: &InstanceTable,
        ctx: &MeshExtractCtx,
        width: f32,
    ) {
        self.groups.clear();
        self.batches.clear();
        self.slot_batches.clear();
        self.slot_batches.resize(table.kinds.slots as usize, None);
        // The draw list and the counters stay on this worker's stack while it runs.
        let mut draws = std::mem::take(&mut self.draws);
        draws.clear();
        let found: usize = mask.iter().map(|word| word.count_ones() as usize).sum();
        draws.reserve(found * if width > 0. { 2 } else { 1 });
        let (mut simplified, mut fading, mut clustered) = (0, 0, 0);
        let mut masked = false;
        simd::for_each_bit(mask, |offset| {
            let row = first + offset;
            let Some((kind, cut, tag)) = table.row_cut(ctx, row, width) else {
                return;
            };
            simplified += usize::from(cut.simplified(kind));
            fading += usize::from(cut.second.is_some());
            masked |= tag != 0;
            for (rank, tag) in std::iter::once((cut.first, tag))
                .chain(cut.second.map(|(rank, split)| (rank, split | FADE_STEPS)))
            {
                let level = &kind.levels[rank as usize];
                let batch = slot_batch(
                    &mut self.slot_batches[(kind.first_slot + rank) as usize],
                    &mut self.groups,
                    &mut self.batches,
                    &level.geometry,
                );
                let clusters = level.clusters.filter(|_| kind.use_clusters);
                if let Some(count) = clusters {
                    clustered += count as usize;
                    self.batches[batch].clustered += 1;
                }
                self.batches[batch].instances.end += 1;
                draws.push((batch as u32, row as u32, tag, clusters.is_some()));
            }
        });
        self.draws = draws;
        self.masked = masked;
        (self.simplified, self.fading, self.clusters) = (simplified, fading, clustered);
    }
}

impl LodCut {
    /// Whether the cut draws mostly something else than the base geometry of `kind`.
    #[inline]
    pub fn simplified(&self, kind: &MeshKind) -> bool {
        let rank = match self.second {
            Some((rank, split)) if split >= FADE_STEPS / 2 => rank,
            _ => self.first,
        };
        kind.levels[rank as usize].geometry.key() != kind.levels[0].geometry.key()
    }
}

/// Visible rows from which a GPU-culled view classifies on several threads.
pub const PARALLEL_VISIBLE: usize = 8192;

impl RenderList {
    /// Filter the rows set in `mask` by layer and caster flag, select their level
    /// of detail and count them into `batches` in order of first appearance.
    /// `visible` receives `(batch, row)` in ascending row order. A clustered mesh
    /// is handed to the GPU culler, or, without one, culled cluster by cluster
    /// into `clusters` when its box crosses the frustum; the runs name the
    /// instance by its index in `visible` until instances are placed.
    pub fn classify(&mut self, ctx: &MeshExtractCtx, found: usize) {
        let width = if ctx.casters_only {
            0.
        } else {
            self.fade_width()
        };
        let threads = self
            .classify_workers
            .map_or(8, usize::from)
            .min(workers::cpu_count())
            .min(found.div_ceil(3072));
        if self.gpu_clusters && found >= PARALLEL_VISIBLE && threads > 1 && workers::admit() {
            return self.classify_parallel(ctx, threads, found, width);
        }
        let mask = std::mem::take(&mut self.mask);
        self.slot_batches.clear();
        self.slot_batches
            .resize(self.table.kinds.slots as usize, None);
        simd::for_each_bit(&mask, |row| {
            let Some((kind, cut, tag)) = self.table.row_cut(ctx, row, width) else {
                return;
            };
            self.stats.simplified += usize::from(cut.simplified(kind));
            if tag != 0 {
                self.lod_tags.resize(self.visible.len(), 0);
                self.lod_tags.push(tag);
                if let Some((_, split)) = cut.second {
                    self.stats.fading += 1;
                    self.lod_tags.push(split | FADE_STEPS);
                }
            }
            let (first_slot, use_clusters) = (kind.first_slot, kind.use_clusters);
            for rank in std::iter::once(cut.first).chain(cut.second.map(|(rank, _)| rank)) {
                let level = &self.table.kind_of(row).levels[rank as usize];
                let clusters = level.clusters.filter(|_| use_clusters);
                let batch = slot_batch(
                    &mut self.slot_batches[(first_slot + rank) as usize],
                    &mut self.groups,
                    &mut self.batches,
                    &level.geometry,
                );
                if let Some(count) = clusters {
                    if self.gpu_clusters {
                        self.stats.clusters += count as usize;
                        self.partial.push(self.visible.len() as u32);
                        self.batches[batch].clustered += 1;
                    } else {
                        #[cfg(feature = "virtual-geometry")]
                        self.classify_clusters(ctx, row, batch);
                    }
                }
                self.batches[batch].instances.end += 1;
                self.visible.push((batch, row));
            }
        });
        self.mask = mask;
    }

    /// [`Self::classify`] for a GPU-culled view in up to eight chunks of `count`
    /// workers. Each owns a contiguous range of visibility words; merging them in
    /// row order keeps the serial batch order and the complementary fade tags.
    pub fn classify_parallel(
        &mut self,
        ctx: &MeshExtractCtx,
        count: usize,
        found: usize,
        width: f32,
    ) {
        let count = count.clamp(1, 8);
        let (mask, table) = (&self.mask, &self.table);
        let mut ends = [0usize; 9];
        let (mut next, mut done) = (1, 0);
        let per_chunk = found.div_ceil(count);
        for (i, word) in mask.iter().enumerate() {
            done += word.count_ones() as usize;
            if next < count && done >= per_chunk * next {
                ends[next] = i + 1;
                next += 1;
            }
        }
        ends[next..].fill(mask.len());
        if self.kind_chunks.len() < count {
            self.kind_chunks.resize_with(count, Default::default);
        }
        let chunks = &mut self.kind_chunks[..count];
        workers::parallel_workers(count, |i| {
            chunks[i]
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .classify(&mask[ends[i]..ends[i + 1]], ends[i] * 64, table, ctx, width);
        });
        let fading = chunks
            .iter_mut()
            .any(|c| c.get_mut().unwrap_or_else(PoisonError::into_inner).masked);
        for chunk in chunks {
            let chunk = chunk.get_mut().unwrap_or_else(PoisonError::into_inner);
            self.stats.simplified += chunk.simplified;
            self.stats.fading += chunk.fading;
            self.stats.clusters += chunk.clusters;
            chunk.remap.clear();
            chunk.remap.reserve(chunk.batches.len());
            for batch in chunk.batches.drain(..) {
                let index = match self.groups.entry(batch.geometry.key()) {
                    Entry::Occupied(e) => {
                        let merged = &mut self.batches[*e.get()];
                        merged.instances.end += batch.instances.end;
                        merged.clustered += batch.clustered;
                        *e.get()
                    }
                    Entry::Vacant(e) => {
                        e.insert(self.batches.len());
                        self.batches.push(batch);
                        self.batches.len() - 1
                    }
                };
                chunk.remap.push(index);
            }
            self.partial.reserve(chunk.draws.len());
            for &(batch, row, tag, clustered) in &chunk.draws {
                if clustered {
                    self.partial.push(self.visible.len() as u32);
                }
                if fading {
                    self.lod_tags.push(tag);
                }
                self.visible
                    .push((chunk.remap[batch as usize], row as usize));
            }
        }
    }
}
