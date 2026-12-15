//! Complementary screen-door coverage for adjacent mesh LODs. Only the GPU row
//! stream carries the fade; object IDs and retained instance records stay stable.
use super::{Batch, InstanceTable, MeshExtractCtx, RenderList, select_mesh_lod, stretch};
use crate::geometry::{Bounds, Geometry, Mesh};
use crate::{
    simd,
    store::{Column, KeyMap},
    workers,
};
use glam::Affine3A;

/// Default half-width as a fraction of a projected-error threshold.
pub const DEFAULT_FADE: f32 = 0.1;
/// The DAG shader moves from rank zero to full rank over [1, 1 + 2w].
/// Advance the entire demand test so *full* refinement, not the first fine
/// pixel, falls at the error budget. Apply before CPU sizing and GPU pruning.
#[inline]
pub fn dag_demand_scale(scale: f32, width: f32) -> f32 {
    scale * (1.0 + 2.0 * width)
}

/// 26 bits address more than 4 GiB of instance data. The other six encode
/// a 1..31 split and its polarity. Cluster jobs carry sidedness separately.
pub const ROW_BITS: u32 = 26;
pub const ROW_MASK: u32 = (1 << ROW_BITS) - 1;
pub const FADE_STEPS: u8 = 32;

/// First draw owns the high ranks, second the low ranks. At the endpoints
/// emit just one unmasked draw, even when rounding hits an endpoint early.
pub struct LodDraws<'a> {
    pub first: &'a Geometry,
    pub second: Option<(&'a Geometry, u8)>,
}
impl<'a> LodDraws<'a> {
    pub fn single(first: &'a Geometry) -> Self {
        Self {
            first,
            second: None,
        }
    }
}

/// Limit each side of the band to the midpoint between successive errors.
/// Equal errors are one boundary, using the same final level as `Mesh::select`.
pub fn blend_lod(mesh: &Mesh, budget: f32, width: f32) -> LodDraws<'_> {
    let Some(levels) = &mesh.levels else {
        return LodDraws::single(mesh.geometry());
    };
    let i = levels.partition_point(|l| l.error <= budget);
    let below = levels[..i].last();
    let above = levels.get(i);
    let index = match (below, above) {
        (None, None) => return LodDraws::single(mesh.geometry()),
        (Some(a), Some(b)) if budget - a.error <= b.error - budget => i - 1,
        (_, Some(_)) => i,
        (Some(_), None) => i - 1,
    };
    let level = &levels[index];
    let delta = budget - level.error;
    if delta.abs() >= width * level.error {
        return LodDraws::single(below.map_or(mesh.geometry(), |l| &l.geometry));
    }
    // The first search already found one end of the equal-error run.
    // Unique thresholds (the common case) need no more binary searches.
    let mut start = index;
    let mut end = index + 1;
    if index < i {
        if start > 0 && levels[start - 1].error == level.error {
            start = levels[..start].partition_point(|l| l.error < level.error);
        }
    } else if levels.get(end).is_some_and(|l| l.error == level.error) {
        end += levels[end..].partition_point(|l| l.error == level.error);
    }
    let level = &levels[end - 1];
    let (prev, fine) = levels[..start]
        .last()
        .map_or((0., mesh.geometry()), |l| (l.error, &l.geometry));
    let next = levels.get(end).map_or(f32::INFINITY, |l| l.error);
    let half = (width * level.error).min(0.5 * (level.error - prev).min(next - level.error));
    if delta >= half {
        return LodDraws::single(&level.geometry);
    }
    if delta <= -half {
        return LodDraws::single(fine);
    }
    let t = 0.5 + 0.5 * delta / half;
    let split = (t * t * (3. - 2. * t) * f32::from(FADE_STEPS)).round() as u8;
    match split {
        0 => LodDraws::single(fine),
        FADE_STEPS => LodDraws::single(&level.geometry),
        _ => LodDraws {
            first: fine,
            second: Some((&level.geometry, split)),
        },
    }
}

/// Local-space equivalent of the hard screen-error test, including near clamp.
pub fn local_budget(ctx: &MeshExtractCtx<'_>, model: Affine3A, bounds: Bounds, radius: f32) -> f32 {
    let scale = stretch(ctx.view3 * model.matrix3).max(1e-12);
    let distance = if ctx.perspective {
        let center = ctx.view_affine.transform_point3(bounds.center);
        (center.length() - scale * radius).max(ctx.cam_near)
    } else {
        1.
    };
    ctx.budget * distance / scale
}

impl RenderList {
    pub fn fade_width(&self) -> f32 {
        if self.lod_fade.is_finite() {
            self.lod_fade.clamp(0., 0.5)
        } else {
            0.
        }
    }

    /// Classify both mesh column rows and expanded `InstancedMesh` rows.
    #[inline]
    pub fn classify_mesh(
        &mut self,
        ctx: &MeshExtractCtx<'_>,
        mesh: &Mesh,
        world: Option<Affine3A>,
        row: usize,
        last: &mut (usize, usize, bool),
    ) {
        let draws = self
            .table
            .select_draws(ctx, mesh, world, row, self.fade_width());
        if draws.simplified(mesh) {
            self.stats.simplified += 1;
        }
        if let Some((_, split)) = draws.second {
            self.stats.fading += 1;
            self.lod_tags.resize(self.visible.len(), 0);
            self.lod_tags.extend([split, split | FADE_STEPS]);
        }
        for g in std::iter::once(draws.first).chain(draws.second.map(|(g, _)| g)) {
            let (batch, clustered) = batch_for(g, &mut self.groups, &mut self.batches, last);
            if clustered
                && mesh.use_clusters
                && let Some(clusters) = g.clusters()
            {
                if self.gpu_clusters {
                    self.stats.clusters += clusters.len();
                    self.partial.push(self.visible.len() as u32);
                    self.batches[batch].clustered += 1;
                } else if let Some(model) = world {
                    self.classify_clusters(ctx, (clusters, &model), row, batch);
                }
            }
            self.batches[batch].instances.end += 1;
            self.visible.push((batch, row));
        }
    }
}

impl LodDraws<'_> {
    pub fn simplified(&self, mesh: &Mesh) -> bool {
        self.first.key() != mesh.geometry().key()
            || self
                .second
                .is_some_and(|(_, split)| split >= FADE_STEPS / 2)
    }
}

impl InstanceTable {
    #[inline]
    pub fn select_draws<'a>(
        &self,
        ctx: &MeshExtractCtx<'_>,
        mesh: &'a Mesh,
        world: Option<Affine3A>,
        row: usize,
        width: f32,
    ) -> LodDraws<'a> {
        if let Some(model) = world
            && mesh.has_lod()
            && ctx.budget > 0.
        {
            let bounds = self.bounds(row);
            if width > 0. && !ctx.casters_only {
                blend_lod(mesh, local_budget(ctx, model, bounds, mesh.radius()), width)
            } else {
                LodDraws::single(select_mesh_lod(ctx, mesh, model, bounds))
            }
        } else {
            LodDraws::single(mesh.geometry())
        }
    }
}

#[inline]
pub fn batch_for(
    g: &Geometry,
    groups: &mut KeyMap<usize>,
    batches: &mut Vec<Batch>,
    last: &mut (usize, usize, bool),
) -> (usize, bool) {
    let key = g.key();
    if last.0 != key {
        let batch = *groups.entry(key).or_insert_with(|| {
            batches.push(Batch {
                geometry: g.clone(),
                instances: 0..0,
                clustered: 0,
            });
            batches.len() - 1
        });
        *last = (key, batch, g.clusters().is_some());
    }
    (last.1, last.2)
}

/// Split on visible work, not total scene size: most rows may be behind the camera.
pub const PARALLEL_VISIBLE: usize = 8192;

#[derive(Default)]
pub struct LodChunk {
    pub groups: KeyMap<usize>,
    pub batches: Vec<Batch>,
    pub remap: Vec<usize>,
    pub draws: Vec<(usize, u32, u8, bool)>,
    pub simplified: usize,
    pub fading: usize,
    pub clusters: usize,
}

impl LodChunk {
    pub fn classify(
        &mut self,
        mask: &[u64],
        first: usize,
        meshes: &Column<Mesh>,
        table: &InstanceTable,
        ctx: &MeshExtractCtx<'_>,
        width: f32,
    ) {
        self.groups.clear();
        self.batches.clear();
        self.draws.clear();
        self.simplified = 0;
        self.fading = 0;
        self.clusters = 0;
        let found = mask
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum::<usize>();
        self.draws.reserve(found * if width > 0. { 2 } else { 1 });
        self.batches.reserve(found.min(256));
        self.groups.reserve(found.min(256));
        let mut last = (usize::MAX, 0, false);
        simd::for_each_bit(mask, |offset| {
            let row = first + offset;
            let mesh = &meshes.values[row];
            if mesh.layers & ctx.cam_layers == 0 || (ctx.casters_only && !mesh.cast_shadows) {
                return;
            }
            let model = ctx.worlds.get(meshes.ids[row].index()).copied();
            let draws = table.select_draws(ctx, mesh, model, row, width);
            self.simplified += usize::from(draws.simplified(mesh));
            self.fading += usize::from(draws.second.is_some());
            let tag = draws.second.map_or(0, |(_, split)| split);
            for (g, code) in std::iter::once((draws.first, tag))
                .chain(draws.second.map(|(g, split)| (g, split | FADE_STEPS)))
            {
                let (batch, clustered) =
                    batch_for(g, &mut self.groups, &mut self.batches, &mut last);
                let clustered = clustered && mesh.use_clusters;
                if clustered {
                    self.clusters += g.clusters().map_or(0, |c| c.len());
                    self.batches[batch].clustered += 1;
                }
                self.batches[batch].instances.end += 1;
                self.draws.push((batch, row as u32, code, clustered));
            }
        });
    }
}

impl RenderList {
    /// GPU-only mesh columns need neither per-draw object lookup through
    /// InstancedMesh nor remapping CPU cluster ranges. Walk the whole-mesh
    /// runs between consecutive clustered draws without testing every row.
    pub fn place_gpu_fades(&mut self, meshes: &Column<Mesh>) {
        let mut start = 0;
        for stop in self
            .partial
            .iter()
            .map(|&v| v as usize)
            .chain([self.visible.len()])
        {
            for (&(batch, row), &tag) in self.visible[start..stop]
                .iter()
                .zip(&self.lod_tags[start..stop])
            {
                let end = &mut self.batches[batch].instances.end;
                let dst = *end as usize;
                *end += 1;
                self.objects[dst] = meshes.ids[row];
                self.rows[dst] = row as u32;
                self.lod_rows[dst] = row as u32 | (u32::from(tag) << ROW_BITS);
            }
            if stop == self.visible.len() {
                break;
            }
            let (batch, row) = self.visible[stop];
            let dst = self.tails[batch] as usize;
            self.tails[batch] += 1;
            self.objects[dst] = meshes.ids[row];
            self.rows[dst] = row as u32;
            self.lod_rows[dst] = row as u32 | (u32::from(self.lod_tags[stop]) << ROW_BITS);
            start = stop + 1;
        }
        for (batch, &tail) in self.batches.iter_mut().zip(&self.tails) {
            batch.instances.end = tail;
        }
    }

    /// Each worker owns a contiguous range of visibility words. Merge in row
    /// order, retaining the serial batch order and the exact complementary tags.
    pub fn classify_gpu_parallel(
        &mut self,
        ctx: &MeshExtractCtx<'_>,
        meshes: &Column<Mesh>,
        found: usize,
    ) {
        let count = workers::cpu_count().min(8).min(found.div_ceil(3072)).max(1);
        let width = self.fade_width();
        let mask = &self.mask;
        let table = &self.table;
        let mut ends = [0usize; 9];
        let mut next = 1;
        let mut done = 0;
        let per_chunk = found.div_ceil(count);
        for (i, word) in mask.iter().enumerate() {
            done += word.count_ones() as usize;
            if next < count && done >= per_chunk * next {
                ends[next] = i + 1;
                next += 1;
            }
        }
        ends[next..].fill(mask.len());
        if self.lod_chunks.len() < count {
            self.lod_chunks.resize_with(count, Default::default);
        }
        let chunks = &mut self.lod_chunks[..count];
        workers::parallel_workers(count, |i| {
            let mut chunk = chunks[i]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            chunk.classify(
                &mask[ends[i]..ends[i + 1]],
                ends[i] * 64,
                meshes,
                table,
                ctx,
                width,
            );
        });
        let fading = chunks.iter_mut().any(|c| {
            c.get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .fading
                > 0
        });
        let max_draws = if fading { 2 * found } else { found };
        self.partial.reserve(max_draws);
        self.batches.reserve(found.min(256));
        self.groups.reserve(found.min(256));
        for chunk in chunks {
            let chunk = chunk
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.stats.simplified += chunk.simplified;
            self.stats.fading += chunk.fading;
            self.stats.clusters += chunk.clusters;
            chunk.remap.clear();
            chunk.remap.reserve(chunk.batches.len());
            for batch in chunk.batches.drain(..) {
                let entry = self.groups.entry(batch.geometry.key());
                let index = match entry {
                    std::collections::hash_map::Entry::Occupied(e) => {
                        let global = &mut self.batches[*e.get()];
                        global.instances.end += batch.instances.end;
                        global.clustered += batch.clustered;
                        *e.get()
                    }
                    std::collections::hash_map::Entry::Vacant(e) => {
                        let index = self.batches.len();
                        e.insert(index);
                        self.batches.push(batch);
                        index
                    }
                };
                chunk.remap.push(index);
            }
            for &(local, row, tag, clustered) in &chunk.draws {
                if clustered {
                    self.partial.push(self.visible.len() as u32);
                }
                if fading {
                    self.lod_tags.push(tag);
                }
                self.visible.push((chunk.remap[local], row as usize));
            }
        }
    }
}
