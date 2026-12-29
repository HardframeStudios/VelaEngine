//! Incremental and full synchronization of [`InstanceTable`] when [`InstancedMesh`] components
//! are present in the scene.
use super::{InstanceTable, Rows, pack_instance, rebuild_workers, row_bounds, sides};
use crate::{
    geometry::{Bounds, Mesh},
    scene::{Graph, Object, Scene},
    store::Column,
    three::InstancedMesh,
    view::{Instance, stretch},
};
use glam::Affine3A;
use std::{
    ops::Range,
    sync::{Mutex, PoisonError},
};

/// Table rows of one [`InstancedMesh`] and what they share beyond their packed instances.
#[derive(Clone, Copy, Debug)]
pub struct InstancedSpan {
    pub start: usize,
    pub len: usize,
    pub kind: u32,
    /// Object-space box the world boxes were made from.
    pub bounds: Bounds,
    /// Whether the mesh has per-instance UV phases.
    pub phased: bool,
    #[cfg(feature = "instance-materials")]
    pub has_material_ids: bool,
}

/// Most rows of an edited [`InstancedMesh`] looked at to guess whether most of them changed.
pub const SPAN_SAMPLES: usize = 4;
/// Rows per sample below that: a small mesh is written faster than it is examined.
pub const SAMPLED_ROWS: usize = 64;

impl InstancedSpan {
    #[inline]
    pub fn new(im: &InstancedMesh, start: usize, kind: u32) -> Self {
        Self {
            start,
            len: im.len(),
            kind,
            bounds: im.mesh.bounds,
            #[cfg(feature = "instance-uv-phase")]
            phased: im.uv_phases.is_some(),
            #[cfg(not(feature = "instance-uv-phase"))]
            phased: false,
            #[cfg(feature = "instance-materials")]
            has_material_ids: im.material_ids.is_some(),
        }
    }
    pub fn rows(&self) -> Range<usize> {
        self.start..self.start + self.len
    }
}

/// World matrix and visibility of a node.
#[inline]
pub fn node_pose(graph: &Graph, id: Object) -> (Affine3A, bool) {
    let slot = id.index();
    let world = graph.worlds.get(slot).copied();
    let visible = graph.inherited.get(slot).is_some_and(|&v| v != 0);
    (world.unwrap_or(Affine3A::IDENTITY), visible)
}

/// World matrix and packed row of instance `index`. `shared` is the packed mesh.
#[inline(always)]
pub fn pack_instanced(
    im: &InstancedMesh,
    shared: &Instance,
    parent: Affine3A,
    index: usize,
) -> (Affine3A, Instance) {
    let world = parent * im.transforms[index];
    let mut packed = Instance {
        rows: Instance::world_rows(world),
        ..*shared
    };
    if let Some(color) = im.colors.as_ref().and_then(|colors| colors.get(index)) {
        packed.color_metallic[..3].copy_from_slice(&color.to_array());
    }
    (world, packed)
}

pub fn same_bounds(a: &Bounds, b: &Bounds) -> bool {
    let bits = |b: &Bounds| [b.center, b.half_size].map(|v| v.to_array().map(f32::to_bits));
    bits(a) == bits(b)
}

/// Bitwise equality without a branch per lane.
#[inline(always)]
pub fn same_instance(a: &Instance, b: &Instance) -> bool {
    let differ = |a: &[f32; 4], b: &[f32; 4]| {
        a.iter()
            .zip(b)
            .fold(0, |bits, (a, b)| bits | (a.to_bits() ^ b.to_bits()))
    };
    let shared = differ(&a.color_metallic, &b.color_metallic)
        | differ(&a.emission_roughness, &b.emission_roughness);
    a.rows
        .iter()
        .zip(&b.rows)
        .fold(shared, |bits, (a, b)| bits | differ(a, b))
        == 0
}

/// Run `body(worker, rows)` over disjoint chunks of `rows`, on several workers when it pays.
#[inline]
pub fn for_row_chunks(rows: Range<usize>, body: impl Fn(usize, Range<usize>) + Sync) {
    let workers = rebuild_workers(rows.len());
    if workers <= 1 {
        return body(0, rows);
    }
    let chunk = rows.len().div_ceil(workers);
    crate::workers::parallel_workers(workers, |wid| {
        let first = rows.start + wid * chunk;
        if first < rows.end {
            body(wid, first..(first + chunk).min(rows.end));
        }
    });
}

impl Rows<'_> {
    /// [`Rows::fill_instanced`] for rows that keep their kind, sidedness and visibility: write
    /// only those that an edit changed, and append them to `dirty`.
    #[inline(always)]
    pub fn refresh_instanced(
        self,
        im: &InstancedMesh,
        base: usize,
        (parent, visible): (Affine3A, bool),
        dirty: &mut Vec<u32>,
    ) {
        let [cx, cy, cz, hx, hy, hz] = self.boxes;
        let start = self.first - base;
        let shared = pack_instance(&im.mesh, parent);
        for (i, instance) in self.instances.iter_mut().enumerate() {
            let (world, packed) = pack_instanced(im, &shared, parent, start + i);
            if same_instance(&packed, instance) {
                continue;
            }
            let bounds = row_bounds(&im.mesh, world, visible);
            [cx[i], cy[i], cz[i]] = bounds.center.to_array();
            [hx[i], hy[i], hz[i]] = bounds.half_size.to_array();
            *instance = packed;
            self.double_sided[i] = sides(&im.mesh, world);
            self.lod_scale[i] = stretch(world.matrix3);
            dirty.push((self.first + i) as u32);
        }
    }
}

/// Rows of a column logged as edited, oldest first: see [`Column::changed_since`].
pub type EditedRows<'a> = (&'a [u32], &'a [u32]);

impl InstanceTable {
    /// Sync path used when the scene contains [`InstancedMesh`] components (or previously did).
    /// Rewrites only the rows that moved or were edited; rows that were added, removed or
    /// reordered since the last sync rebuild the table.
    pub fn sync_with_instanced(
        &mut self,
        scene: &Scene,
        meshes: Option<&Column<Mesh>>,
        instanced: Option<&Column<InstancedMesh>>,
    ) -> usize {
        let mesh_epoch = meshes.map_or(0, |m| m.epoch);
        let inst_epoch = instanced.map_or(0, |c| c.epoch);
        let base_rows = meshes.map_or(0, |m| m.ids.len());
        let extra_rows: usize =
            instanced.map_or(0, |c| c.values.iter().map(InstancedMesh::len).sum());
        let same_layout = !self.force_rebuild
            && self.scene_id == scene.id.get()
            && self.base_mesh_rows == base_rows
            && self.len() == base_rows + extra_rows;
        if same_layout
            && self.graph_epoch == scene.graph.epoch
            && self.mesh_epoch == mesh_epoch
            && self.instanced_epoch == inst_epoch
        {
            self.refreshed = 0;
            return 0;
        }
        // Neither log reaches across a row that was added, removed or reordered.
        if same_layout
            && let Some(col) = instanced
            && self.instanced_spans.len() == col.ids.len()
            && let Some(moved) = scene.graph.moved_since(self.graph_epoch)
            && let Some(mesh_edited) = meshes.map_or(Some((&[][..], &[][..])), |m| {
                m.changed_since(self.mesh_epoch)
            })
            && let Some(inst_edited) = col.changed_since(self.instanced_epoch)
            && self.refresh_with_instanced(
                &scene.graph,
                meshes,
                col,
                mesh_edited,
                inst_edited,
                moved,
            )
        {
            self.instanced_epoch = inst_epoch;
            self.incremental_move_sync = false;
            self.moved_static_caster = false;
            self.stamp(scene, mesh_epoch);
            return self.refreshed;
        }
        self.rebuild_with_instanced(scene, meshes, instanced)
    }

    /// Rewrite the rows of the edited and moved objects in place. False when an edit needs a
    /// rebuild: an [`InstancedMesh`] changed its length.
    pub fn refresh_with_instanced(
        &mut self,
        graph: &Graph,
        meshes: Option<&Column<Mesh>>,
        col: &Column<InstancedMesh>,
        mesh_edited: EditedRows,
        inst_edited: EditedRows,
        moved: [&[u32]; 4],
    ) -> bool {
        // The last delta stays in place for readers one version behind until a row changes.
        std::mem::swap(&mut self.dirty, &mut self.prior_dirty);
        self.dirty.clear();
        let mut caster_changed = false;
        if let Some(meshes) = meshes {
            self.refresh_incremental(meshes, mesh_edited, moved, graph);
            caster_changed = !mesh_edited.0.is_empty()
                || !mesh_edited.1.is_empty()
                || self
                    .dirty
                    .iter()
                    .any(|&row| meshes.values[row as usize].cast_shadows);
        }
        // One bit per span: edits and moves repeat objects, and rows are best written in order.
        let mark = |words: &mut [u64], row: u32| {
            if let Some(word) = words.get_mut(row as usize >> 6) {
                *word |= 1 << (row & 63);
            }
        };
        for &row in inst_edited.0.iter().chain(inst_edited.1) {
            mark(&mut self.edited_spans, row);
        }
        for &slot in moved.into_iter().flatten() {
            // A slot without the component holds VACANT, which is past the last word.
            if let Some(&row) = col.sparse.get(slot as usize) {
                mark(&mut self.moved_spans, row);
            }
        }
        for word in 0..self.moved_spans.len() {
            let moved = std::mem::take(&mut self.moved_spans[word]);
            let edited = std::mem::take(&mut self.edited_spans[word]);
            let mut touched = moved | edited;
            while touched != 0 {
                let bit = touched.trailing_zeros();
                touched &= touched - 1;
                let how = (moved >> bit & 1 != 0, edited >> bit & 1 != 0);
                match self.refresh_span(col, (word << 6) + bit as usize, how, graph) {
                    Some(casts) => caster_changed |= casts,
                    None => return false,
                }
            }
        }
        self.fill_queued(col, graph);
        self.refreshed = self.dirty.len();
        if self.dirty.is_empty() {
            std::mem::swap(&mut self.dirty, &mut self.prior_dirty);
        } else {
            self.version = self.version.wrapping_add(1);
            if caster_changed {
                self.caster_version = self.version;
            }
        }
        true
    }

    /// Bring the rows of one [`InstancedMesh`] up to date or queue them for
    /// [`Self::fill_queued`]. Returns whether a shadow caster may have changed, or `None` when
    /// the table needs a rebuild.
    pub fn refresh_span(
        &mut self,
        col: &Column<InstancedMesh>,
        im_row: usize,
        (moved, edited): (bool, bool),
        graph: &Graph,
    ) -> Option<bool> {
        let old = *self.instanced_spans.get(im_row)?;
        let (&id, im) = (col.ids.get(im_row)?, col.values.get(im_row)?);
        let mut span = InstancedSpan::new(im, old.start, old.kind);
        if span.len != old.len {
            return None;
        }
        if span.len == 0 {
            return Some(false);
        }
        let mut whole = moved || !same_bounds(&span.bounds, &old.bounds);
        if edited {
            span.kind = self.kinds.intern(&im.mesh);
            if span.kind != old.kind {
                let rows = span.len as u32;
                self.kinds.kinds[span.kind as usize].rows += rows;
                self.kinds.kinds[old.kind as usize].rows -= rows - 1;
                self.kinds.release(old.kind);
            }
            self.any_clustered |= im.mesh.use_clusters && im.mesh.geometry.has_clusters();
            self.any_lod |= im.mesh.has_lod();
            whole |= span.kind != old.kind
                || (self.double_sided[span.start] == 1) != im.mesh.double_sided;
        }
        let first_dirty = self.dirty.len();
        let pose = node_pose(graph, id);
        self.instanced_spans[im_row] = span;
        if whole || self.mostly_changed(im, &span, pose.0) {
            self.queue_span(im_row);
            self.dirty.extend(span.start as u32..span.rows().end as u32);
        } else {
            self.refresh_span_rows(im, &span, pose);
        }
        #[cfg(any(feature = "instance-uv-phase", feature = "instance-materials"))]
        if edited {
            self.refresh_attributes(im, &old, &span, first_dirty);
        }
        Some(self.dirty.len() > first_dirty && (edited || im.mesh.cast_shadows))
    }

    /// Whether most of a few rows across the span changed. Then writing them all is faster
    /// than comparing each; a wrong guess costs time and writes rows that stay the same.
    #[inline]
    pub fn mostly_changed(
        &self,
        im: &InstancedMesh,
        span: &InstancedSpan,
        parent: Affine3A,
    ) -> bool {
        let shared = pack_instance(&im.mesh, parent);
        let count = span.len.div_ceil(SAMPLED_ROWS).min(SPAN_SAMPLES);
        // The odd stride keeps off patterns such as every tenth row.
        let samples = (0..span.len).step_by(span.len / count + 1);
        let changed = samples
            .filter(|&i| {
                let (_, packed) = pack_instanced(im, &shared, parent, i);
                !same_instance(&packed, &self.instances[span.start + i])
            })
            .count();
        2 * changed > count
    }

    /// Have the next [`Self::fill_queued`] write every row of a span.
    #[inline]
    pub fn queue_span(&mut self, im_row: usize) {
        let before = self.fill_queue.last().map_or(0, |&(_, end)| end);
        let end = before + self.instanced_spans[im_row].len;
        self.fill_queue.push((im_row, end));
    }

    /// Write the queued spans. Workers share the rows evenly, whether they belong to one
    /// large mesh or to thousands of small ones.
    pub fn fill_queued(&mut self, col: &Column<InstancedMesh>, graph: &Graph) {
        let ptrs = self.rebuild_ptrs();
        let (queue, spans) = (&self.fill_queue, &self.instanced_spans);
        let queued = queue.last().map_or(0, |&(_, end)| end);
        for_row_chunks(0..queued, |_, mut rows| {
            let first = queue.partition_point(|&(_, end)| end <= rows.start);
            for &(im_row, end) in &queue[first..] {
                if rows.is_empty() {
                    break;
                }
                let span = &spans[im_row];
                let count = end.min(rows.end) - rows.start;
                let row = span.rows().end - (end - rows.start);
                let (parent, visible) = node_pose(graph, col.ids[im_row]);
                // SAFETY: the table holds every row of the span, and a span is queued once.
                // Workers own disjoint chunks and join before the table is used again.
                let part = unsafe { ptrs.rows_mut(row, row + count) };
                part.fill_instanced(&col.values[im_row], span.start, parent, visible, span.kind);
                rows.start += count;
            }
        });
        self.fill_queue.clear();
    }

    /// Write the rows of a span that differ from the scene and append them to `dirty`.
    pub fn refresh_span_rows(
        &mut self,
        im: &InstancedMesh,
        span: &InstancedSpan,
        pose: (Affine3A, bool),
    ) {
        let workers = rebuild_workers(span.len);
        let ptrs = self.rebuild_ptrs();
        if workers <= 1 {
            // SAFETY: the table holds every row of the span, and nothing else uses them here.
            let part = unsafe { ptrs.rows_mut(span.start, span.rows().end) };
            return part.refresh_instanced(im, span.start, pose, &mut self.dirty);
        }
        if self.dirty_chunks.len() < workers {
            self.dirty_chunks.resize_with(workers, Mutex::default);
        }
        let chunks = &self.dirty_chunks;
        for_row_chunks(span.rows(), |wid, rows| {
            let mut dirty = chunks[wid].lock().unwrap_or_else(PoisonError::into_inner);
            dirty.clear();
            dirty.reserve(rows.len());
            // SAFETY: the table holds every row of the span. Workers own disjoint
            // chunks of it and join before the table is used again.
            let part = unsafe { ptrs.rows_mut(rows.start, rows.end) };
            part.refresh_instanced(im, span.start, pose, &mut dirty);
        });
        for chunk in &mut self.dirty_chunks[..workers] {
            let chunk = chunk.get_mut().unwrap_or_else(PoisonError::into_inner);
            self.dirty.append(chunk);
        }
    }

    /// Compare both attributes in the same pass. Only the transform edits in
    /// `dirty[first_dirty..known]` are sorted, so append each changed row once.
    #[cfg(any(feature = "instance-uv-phase", feature = "instance-materials"))]
    pub fn refresh_attributes(
        &mut self,
        im: &InstancedMesh,
        old: &InstancedSpan,
        span: &InstancedSpan,
        first_dirty: usize,
    ) {
        let known = self.dirty.len();
        let mut next = first_dirty;
        #[cfg(feature = "instance-uv-phase")]
        let phases = old.phased || span.phased;
        #[cfg(not(feature = "instance-uv-phase"))]
        let phases = false;
        #[cfg(feature = "instance-materials")]
        let materials = old.has_material_ids || span.has_material_ids;
        #[cfg(not(feature = "instance-materials"))]
        let materials = false;
        if !phases && !materials {
            return;
        }
        #[cfg(feature = "instance-uv-phase")]
        if phases && self.uv_phases.is_empty() {
            self.uv_phases.resize(self.len(), 0);
        }
        #[cfg(feature = "instance-materials")]
        if materials && self.material_ids.is_empty() {
            self.material_ids.resize(self.len(), u32::MAX);
        }
        for (i, row) in span.rows().enumerate() {
            let mut changed = false;
            #[cfg(feature = "instance-uv-phase")]
            if phases {
                let phase = im
                    .uv_phases
                    .as_ref()
                    .and_then(|v| v.get(i))
                    .map_or(0, |&p| crate::simd::pack::pack_uv_phase(p));
                if self.uv_phases[row] != phase {
                    self.uv_phases[row] = phase;
                    changed = true;
                }
            }
            #[cfg(feature = "instance-materials")]
            if materials {
                let id = im
                    .material_ids
                    .as_ref()
                    .and_then(|v| v.get(i))
                    .copied()
                    .unwrap_or(u32::MAX);
                if self.material_ids[row] != id {
                    self.material_ids[row] = id;
                    changed = true;
                }
            }
            if !changed {
                continue;
            }
            let row = row as u32;
            while next < known && self.dirty[next] < row {
                next += 1;
            }
            if next == known || self.dirty[next] != row {
                self.dirty.push(row);
            }
        }
        #[cfg(feature = "instance-uv-phase")]
        if old.phased
            && !span.phased
            && !self.instanced_spans.iter().any(|s| s.len != 0 && s.phased)
        {
            self.uv_phases.clear();
        }
        #[cfg(feature = "instance-materials")]
        if old.has_material_ids
            && !span.has_material_ids
            && !self
                .instanced_spans
                .iter()
                .any(|s| s.len != 0 && s.has_material_ids)
        {
            self.material_ids.clear();
        }
    }

    /// Full table rebuild when `InstancedMesh` components are present or were just removed.
    pub fn rebuild_with_instanced(
        &mut self,
        scene: &Scene,
        meshes: Option<&Column<Mesh>>,
        instanced: Option<&Column<InstancedMesh>>,
    ) -> usize {
        let graph = &scene.graph;
        let base_rows = meshes.map_or(0, |m| m.ids.len());
        let spans = instanced.map_or(0, |c| c.ids.len());
        let extra_rows: usize =
            instanced.map_or(0, |c| c.values.iter().map(InstancedMesh::len).sum());
        let total = base_rows + extra_rows;
        self.resize(total);
        self.kinds.clear();
        self.dirty.clear();
        self.instanced_meta.clear();
        self.instanced_meta.reserve(extra_rows);
        self.instanced_spans.clear();
        self.instanced_spans.reserve(spans);
        self.fill_queue.clear();
        self.fill_queue.reserve(spans);
        for words in [&mut self.moved_spans, &mut self.edited_spans] {
            words.clear();
            words.resize(spans.div_ceil(64), 0);
        }
        self.rebuilds += 1;
        self.version = self.version.wrapping_add(1);
        self.caster_version = self.version;
        let (mut any_clustered, mut any_lod) = (false, false);
        if let Some(meshes) = meshes {
            let part = Rows {
                first: 0,
                boxes: [
                    &mut self.cx[..base_rows],
                    &mut self.cy[..base_rows],
                    &mut self.cz[..base_rows],
                    &mut self.hx[..base_rows],
                    &mut self.hy[..base_rows],
                    &mut self.hz[..base_rows],
                ],
                instances: &mut self.instances[..base_rows],
                double_sided: &mut self.double_sided[..base_rows],
                kind: &mut self.kind[..base_rows],
                lod_scale: &mut self.lod_scale[..base_rows],
            };
            (any_clustered, any_lod) =
                part.fill(meshes, &graph.worlds, &graph.inherited, &mut self.kinds);
            for &kind in &self.kind[..base_rows] {
                self.kinds.retain(kind);
            }
        }
        #[cfg(feature = "instance-uv-phase")]
        let has_uv_phases = instanced.is_some_and(|col| {
            col.values
                .iter()
                .any(|im| !im.is_empty() && im.uv_phases.is_some())
        });
        #[cfg(feature = "instance-uv-phase")]
        if has_uv_phases {
            self.uv_phases.clear();
            self.uv_phases.resize(total, 0);
        } else {
            self.uv_phases.clear();
        }
        #[cfg(feature = "instance-materials")]
        let has_material_ids = instanced.is_some_and(|col| {
            col.values
                .iter()
                .any(|im| !im.is_empty() && im.material_ids.is_some())
        });
        #[cfg(feature = "instance-materials")]
        if has_material_ids {
            self.material_ids.clear();
            self.material_ids.resize(total, u32::MAX);
        } else {
            self.material_ids.clear();
        }
        let mut cursor = base_rows;
        if let Some(col) = instanced {
            for (im_row, (&id, im)) in col.ids.iter().zip(&col.values).enumerate() {
                let mut span = InstancedSpan::new(im, cursor, 0);
                if im.is_empty() {
                    self.instanced_spans.push(span);
                    continue;
                }
                #[cfg(feature = "instance-uv-phase")]
                if has_uv_phases && let Some(phases) = &im.uv_phases {
                    let count = im.transforms.len().min(phases.len());
                    crate::simd::pack::pack_uv_phases_unorm16x2(
                        &mut self.uv_phases[cursor..cursor + count],
                        &phases[..count],
                    );
                }
                #[cfg(feature = "instance-materials")]
                if has_material_ids && let Some(ids) = &im.material_ids {
                    let count = im.transforms.len().min(ids.len());
                    self.material_ids[cursor..cursor + count].copy_from_slice(&ids[..count]);
                }
                span.kind = self.kinds.intern(&im.mesh);
                // All transforms share this kind, including when the base
                // column or a previous instanced mesh already used it.
                self.kinds.kinds[span.kind as usize].rows += im.len() as u32;
                cursor = span.rows().end;
                self.instanced_meta.resize(cursor - base_rows, (id, im_row));
                any_clustered |= im.mesh.use_clusters && im.mesh.geometry.has_clusters();
                any_lod |= im.mesh.has_lod();
                self.instanced_spans.push(span);
                self.queue_span(im_row);
            }
            self.fill_queued(col, graph);
        }
        self.base_mesh_rows = base_rows;
        self.instanced_epoch = instanced.map_or(0, |c| c.epoch);
        self.any_clustered = any_clustered;
        self.any_lod = any_lod;
        self.incremental_move_sync = false;
        self.moved_static_caster = false;
        self.stamp(scene, meshes.map_or(0, |m| m.epoch));
        self.refreshed = total;
        total
    }
}
