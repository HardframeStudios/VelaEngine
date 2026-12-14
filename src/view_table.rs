//! Retained per-mesh render rows: world boxes as structure-of-arrays for the
//! SIMD culling kernels, and the packed [`Instance`] of every row.
//!
//! One row per row of the scene's `Mesh` column. A frame refreshes only the rows
//! whose nodes moved in the last [`crate::scene::Graph::sync`] and the rows the
//! column logged as edited (see [`Column::changed_since`]); added, removed or
//! reordered rows rebuild the table. Views and shadow passes then cull the same
//! streams and copy instances without touching the scene again.
use super::Instance;
use crate::{
    geometry::{Bounds, Mesh},
    scene::{Graph, Object, Scene},
    simd::Boxes,
    store::{Column, VACANT},
    three::InstancedMesh,
};
use glam::{Affine3A, Vec3};
use std::{
    sync::atomic::{AtomicU32, Ordering},
    thread,
};

/// Row count from which a full rebuild is split across scoped threads.
/// Measured for 56k rows: 0.29 ms on one thread, 0.14 ms on eight.
pub const PARALLEL_ROWS: usize = 32_768;

/// Id of the next table that syncs for the first time in this process.
pub static NEXT_TABLE: AtomicU32 = AtomicU32::new(1);

#[derive(Default)]
pub struct InstanceTable {
    /// Unique among the live tables of the process once synced; zero before.
    /// Readers that mirror a table (the GPU instance buffer) key their state on it.
    pub id: u32,
    /// When `false` (default), [`InstanceTable::sync`] refreshes only moved/edited rows.
    /// Set to `true` to force a full rebuild every sync (e.g. A/B benchmarking).
    pub force_rebuild: bool,
    /// Scene of the last sync. Zero before the first one.
    pub scene_id: u32,
    pub mesh_epoch: u64,
    pub graph_epoch: u64,
    pub instanced_epoch: u64,
    /// Number of rows belonging to the `Mesh` column; rows `base_mesh_rows..` belong to [`InstancedMesh`].
    pub base_mesh_rows: usize,
    /// `(object, instanced_column_row)` for each expanded [`InstancedMesh`] row (`len == len() - base_mesh_rows`).
    pub instanced_meta: Vec<(Object, usize)>,
    /// World box centers. NaN in `cx` marks a row that must never draw:
    /// hidden, non-finite or with a singular world matrix.
    pub cx: Vec<f32>,
    pub cy: Vec<f32>,
    pub cz: Vec<f32>,
    /// World box half sizes.
    pub hx: Vec<f32>,
    pub hy: Vec<f32>,
    pub hz: Vec<f32>,
    /// `Instance::new(world, material)` of every row, ready to copy.
    pub instances: Vec<Instance>,
    /// Per-row double-sided flag (`1` = two-sided default, `0` = single-sided backface cone culling).
    pub double_sided: Vec<u8>,
    /// Rows written by the last sync that changed anything, unless it was a rebuild.
    pub dirty: Vec<u32>,
    /// Bitset scratch deduplicating moved/edited rows during incremental [`InstanceTable::sync`].
    pub seen_words: Vec<u64>,
    /// True if any mesh in the table has clustered geometry with `use_clusters == true`.
    pub any_clustered: bool,
    /// True if any mesh in the table has discrete LOD levels.
    pub any_lod: bool,
    /// Incremented by every sync that wrote a row: a reader one step behind
    /// catches up from `dirty`, any other reader starts over.
    pub version: u64,
    /// Full rebuilds since creation.
    pub rebuilds: u64,
    /// Rows written by the last sync.
    pub refreshed: usize,
}
impl InstanceTable {
    /// Pre-allocate all row streams for `rows` meshes.
    pub fn with_capacity(rows: usize) -> Self {
        Self {
            id: 0,
            force_rebuild: false,
            scene_id: 0,
            mesh_epoch: 0,
            graph_epoch: 0,
            instanced_epoch: 0,
            base_mesh_rows: 0,
            instanced_meta: Vec::new(),
            cx: Vec::with_capacity(rows),
            cy: Vec::with_capacity(rows),
            cz: Vec::with_capacity(rows),
            hx: Vec::with_capacity(rows),
            hy: Vec::with_capacity(rows),
            hz: Vec::with_capacity(rows),
            instances: Vec::with_capacity(rows),
            double_sided: Vec::with_capacity(rows),
            dirty: Vec::with_capacity(rows.min(4096)),
            seen_words: Vec::with_capacity(rows.div_ceil(64)),
            any_clustered: false,
            any_lod: false,
            version: 0,
            rebuilds: 0,
            refreshed: 0,
        }
    }
}
/// Disjoint mutable row ranges of one table for a rebuild worker.
pub struct Rows<'a> {
    pub first: usize,
    pub boxes: [&'a mut [f32]; 6],
    pub instances: &'a mut [Instance],
    pub double_sided: &'a mut [u8],
}
impl Rows<'_> {
    /// `worlds` and `inherited` are the slot-indexed streams of the scene graph.
    /// Returns `(any_clustered, any_lod)` across this slice.
    pub fn fill(
        self,
        meshes: &Column<Mesh>,
        worlds: &[Affine3A],
        inherited: &[u8],
    ) -> (bool, bool) {
        let Rows {
            first,
            boxes: [cx, cy, cz, hx, hy, hz],
            instances,
            double_sided,
        } = self;
        let (mut any_clustered, mut any_lod) = (false, false);
        for (i, instance) in instances.iter_mut().enumerate() {
            let row = first + i;
            let slot = meshes.ids[row].index();
            let visible = inherited.get(slot).is_some_and(|&v| v != 0);
            let world = worlds.get(slot).copied().unwrap_or(Affine3A::IDENTITY);
            let mesh = &meshes.values[row];
            let (bounds, packed) = pack_row(mesh, world, visible);
            [cx[i], cy[i], cz[i]] = bounds.center.to_array();
            [hx[i], hy[i], hz[i]] = bounds.half_size.to_array();
            *instance = packed;
            double_sided[i] = u8::from(mesh.double_sided);
            any_clustered |= mesh.use_clusters && mesh.geometry.clusters().is_some();
            any_lod |= mesh.has_lod();
        }
        (any_clustered, any_lod)
    }
}
/// World box and instance of one mesh. The box is exactly
/// `mesh.bounds.transformed(world)`, with a NaN center if the row cannot draw.
/// The roughness of the instance is negative for a mesh that casts no contact
/// shadows: shading uses its magnitude.
#[inline]
pub fn pack_row(mesh: &Mesh, world: Affine3A, visible: bool) -> (Bounds, Instance) {
    let mut bounds = mesh.bounds.transformed(world);
    if !(visible && world.is_finite() && world.matrix3.determinant() != 0.) {
        bounds.center = Vec3::NAN;
    }
    let mut instance = Instance::new(world, mesh.material);
    if !mesh.cast_contact_shadows {
        instance.emission_roughness[3] = -instance.emission_roughness[3];
    }
    (bounds, instance)
}
impl InstanceTable {
    pub fn len(&self) -> usize {
        self.instances.len()
    }
    pub fn is_empty(&self) -> bool {
        self.instances.is_empty()
    }
    /// True when `row` is two-sided (default `true` for unknown rows).
    #[inline]
    pub fn is_double_sided(&self, row: u32) -> bool {
        self.double_sided.get(row as usize).copied().unwrap_or(1) != 0
    }
    pub fn boxes(&self) -> Boxes<'_> {
        Boxes {
            cx: &self.cx,
            cy: &self.cy,
            cz: &self.cz,
            hx: &self.hx,
            hy: &self.hy,
            hz: &self.hz,
        }
    }
    /// World box of a row. The center is NaN for a row that cannot draw.
    #[inline]
    pub fn bounds(&self, row: usize) -> Bounds {
        Bounds {
            center: Vec3::new(self.cx[row], self.cy[row], self.cz[row]),
            half_size: Vec3::new(self.hx[row], self.hy[row], self.hz[row]),
        }
    }
    /// Whether the table already mirrors the clean state of `scene`.
    pub fn is_current(&self, scene: &Scene) -> bool {
        let meshes = scene.components.get::<Mesh>();
        let instanced = scene.components.get::<InstancedMesh>();
        self.scene_id == scene.id.get()
            && self.graph_epoch == scene.graph.epoch
            && self.mesh_epoch == meshes.map_or(0, |m| m.epoch)
            && self.instanced_epoch == instanced.map_or(0, |c| c.epoch)
            && self.base_mesh_rows == meshes.map_or(0, |m| m.ids.len())
            && self.len()
                == meshes.map_or(0, |m| m.ids.len())
                    + instanced.map_or(0, |c| c.values.iter().map(InstancedMesh::len).sum())
    }
    /// Mirror a clean scene (see [`Scene::update_world`]). Returns the rows written.
    pub fn sync(&mut self, scene: &Scene) -> usize {
        while self.id == 0 {
            self.id = NEXT_TABLE.fetch_add(1, Ordering::Relaxed);
        }
        let meshes = scene.components.get::<Mesh>();
        let instanced = scene
            .components
            .get::<InstancedMesh>()
            .filter(|c| !c.ids.is_empty());
        if instanced.is_some() || !self.instanced_meta.is_empty() {
            return self.sync_with_instanced(scene, meshes, instanced);
        }
        let Some(meshes) = meshes else {
            if !self.is_empty() {
                self.dirty.clear();
                self.rebuilds += 1;
                self.version = self.version.wrapping_add(1);
            }
            self.resize(0);
            self.base_mesh_rows = 0;
            self.instanced_epoch = 0;
            self.any_clustered = false;
            self.any_lod = false;
            self.stamp(scene, 0);
            self.refreshed = 0;
            return 0;
        };
        let graph = &scene.graph;
        let same_rows = !self.force_rebuild
            && self.scene_id == scene.id.get()
            && self.len() == meshes.ids.len();
        let moved: Option<&[u32]> = if self.graph_epoch == graph.epoch {
            Some(&[])
        } else if graph.epoch == self.graph_epoch.wrapping_add(1) {
            Some(&graph.last_synced)
        } else {
            None
        };
        let edited = meshes.changed_since(self.mesh_epoch);
        self.refreshed = match (moved, edited) {
            (Some([]), Some(([], []))) if same_rows => 0,
            (Some(slots), Some(edited_runs)) if same_rows => {
                self.dirty.clear();
                self.version = self.version.wrapping_add(1);
                self.refresh_incremental(meshes, edited_runs, slots, graph)
            }
            _ => {
                self.version = self.version.wrapping_add(1);
                self.rebuild(meshes, &graph.worlds, &graph.inherited)
            }
        };
        self.base_mesh_rows = self.len();
        self.instanced_epoch = 0;
        self.stamp(scene, meshes.epoch);
        self.refreshed
    }
    /// Full-table sync path used only when the scene contains [`InstancedMesh`] components.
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
        let total = base_rows + extra_rows;
        if !self.force_rebuild
            && self.scene_id == scene.id.get()
            && self.graph_epoch == scene.graph.epoch
            && self.mesh_epoch == mesh_epoch
            && self.instanced_epoch == inst_epoch
            && self.base_mesh_rows == base_rows
            && self.len() == total
        {
            self.refreshed = 0;
            return 0;
        }
        let graph = &scene.graph;
        self.resize(total);
        self.dirty.clear();
        self.instanced_meta.clear();
        self.instanced_meta.reserve(extra_rows);
        self.rebuilds += 1;
        self.version = self.version.wrapping_add(1);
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
            };
            (any_clustered, any_lod) = part.fill(meshes, &graph.worlds, &graph.inherited);
        }
        let mut cursor = base_rows;
        if let Some(col) = instanced {
            for (im_row, (&id, im)) in col.ids.iter().zip(&col.values).enumerate() {
                let slot = id.index();
                let visible = graph.inherited.get(slot).is_some_and(|&v| v != 0);
                let parent_world = graph
                    .worlds
                    .get(slot)
                    .copied()
                    .unwrap_or(Affine3A::IDENTITY);
                let ds = u8::from(im.mesh.double_sided);
                any_clustered |= im.mesh.use_clusters && im.mesh.geometry.clusters().is_some();
                any_lod |= im.mesh.has_lod();
                for (inst_idx, &local) in im.transforms.iter().enumerate() {
                    let world = parent_world * local;
                    let (bounds, mut packed) = pack_row(&im.mesh, world, visible);
                    if let Some(colors) = &im.colors
                        && let Some(&c) = colors.get(inst_idx)
                    {
                        packed.color_metallic[0] = c.x;
                        packed.color_metallic[1] = c.y;
                        packed.color_metallic[2] = c.z;
                    }
                    [self.cx[cursor], self.cy[cursor], self.cz[cursor]] = bounds.center.to_array();
                    [self.hx[cursor], self.hy[cursor], self.hz[cursor]] =
                        bounds.half_size.to_array();
                    self.instances[cursor] = packed;
                    self.double_sided[cursor] = ds;
                    self.instanced_meta.push((id, im_row));
                    cursor += 1;
                }
            }
        }
        self.base_mesh_rows = base_rows;
        self.instanced_epoch = inst_epoch;
        self.any_clustered = any_clustered;
        self.any_lod = any_lod;
        self.stamp(scene, mesh_epoch);
        self.refreshed = total;
        total
    }
    pub fn stamp(&mut self, scene: &Scene, mesh_epoch: u64) {
        self.scene_id = scene.id.get();
        self.graph_epoch = scene.graph.epoch;
        self.mesh_epoch = mesh_epoch;
    }
    pub fn resize(&mut self, rows: usize) {
        for stream in [
            &mut self.cx,
            &mut self.cy,
            &mut self.cz,
            &mut self.hx,
            &mut self.hy,
            &mut self.hz,
        ] {
            stream.resize(rows, 0.);
        }
        self.instances.resize(rows, Instance::default());
        self.double_sided.resize(rows, 1);
        self.seen_words.resize(rows.div_ceil(64), 0);
    }
    /// Rewrite one row from the scene streams. False when the row or its node does not exist.
    pub fn write_row(
        &mut self,
        row: usize,
        meshes: &Column<Mesh>,
        worlds: &[Affine3A],
        inherited: &[u8],
    ) -> bool {
        let (Some(mesh), Some(id)) = (meshes.values.get(row), meshes.ids.get(row)) else {
            return false;
        };
        let slot = id.index();
        let Some(&world) = worlds.get(slot) else {
            return false;
        };
        if row >= self.len() {
            return false;
        }
        let visible = inherited.get(slot).is_some_and(|&v| v != 0);
        let (bounds, packed) = pack_row(mesh, world, visible);
        [self.cx[row], self.cy[row], self.cz[row]] = bounds.center.to_array();
        [self.hx[row], self.hy[row], self.hz[row]] = bounds.half_size.to_array();
        self.instances[row] = packed;
        self.double_sided[row] = u8::from(mesh.double_sided);
        self.any_clustered |= mesh.use_clusters && mesh.geometry.clusters().is_some();
        self.any_lod |= mesh.has_lod();
        self.dirty.push(row as u32);
        true
    }
    /// Deduplicated O(|edited| + |moved|) incremental refresh using [`Self::seen_words`].
    pub fn refresh_incremental(
        &mut self,
        meshes: &Column<Mesh>,
        edited: (&[u32], &[u32]),
        slots: &[u32],
        graph: &Graph,
    ) -> usize {
        let len = self.len();
        let need_words = len.div_ceil(64);
        if self.seen_words.len() < need_words {
            self.seen_words.resize(need_words, 0);
        }
        let mut written = 0usize;
        for &row_u32 in edited.0.iter().chain(edited.1.iter()) {
            let row = row_u32 as usize;
            if row >= len {
                continue;
            }
            let w = row >> 6;
            let bit = 1u64 << (row & 63);
            if (self.seen_words[w] & bit) != 0 {
                continue;
            }
            self.seen_words[w] |= bit;
            written += usize::from(self.write_row(row, meshes, &graph.worlds, &graph.inherited));
        }
        for &slot in slots {
            let row = meshes.sparse.get(slot as usize).copied().unwrap_or(VACANT) as usize;
            if row >= len {
                continue;
            }
            let w = row >> 6;
            let bit = 1u64 << (row & 63);
            if (self.seen_words[w] & bit) != 0 {
                continue;
            }
            self.seen_words[w] |= bit;
            written += usize::from(self.write_row(row, meshes, &graph.worlds, &graph.inherited));
        }
        for &row in &self.dirty {
            let w = (row as usize) >> 6;
            if let Some(word) = self.seen_words.get_mut(w) {
                *word = 0;
            }
        }
        written
    }
    /// Rewrite the rows of the given node slots. Slots without a mesh are skipped.
    pub fn refresh(
        &mut self,
        meshes: &Column<Mesh>,
        slots: &[u32],
        worlds: &[Affine3A],
        inherited: &[u8],
    ) -> usize {
        let mut written = 0;
        for &slot in slots {
            let row = meshes.sparse.get(slot as usize).copied().unwrap_or(VACANT);
            written += usize::from(self.write_row(row as usize, meshes, worlds, inherited));
        }
        written
    }
    /// Rewrite the given rows of the mesh column.
    pub fn refresh_rows(
        &mut self,
        meshes: &Column<Mesh>,
        rows: &[u32],
        worlds: &[Affine3A],
        inherited: &[u8],
    ) -> usize {
        let mut written = 0;
        for &row in rows {
            written += usize::from(self.write_row(row as usize, meshes, worlds, inherited));
        }
        written
    }
    /// Rewrite every row, on scoped threads from [`PARALLEL_ROWS`] rows.
    pub fn rebuild(
        &mut self,
        meshes: &Column<Mesh>,
        worlds: &[Affine3A],
        inherited: &[u8],
    ) -> usize {
        let rows = meshes.ids.len();
        self.resize(rows);
        self.dirty.clear();
        self.rebuilds += 1;
        let workers = if rows >= PARALLEL_ROWS {
            thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(8)
        } else {
            1
        };
        if workers <= 1 {
            let part = Rows {
                first: 0,
                boxes: [
                    &mut self.cx,
                    &mut self.cy,
                    &mut self.cz,
                    &mut self.hx,
                    &mut self.hy,
                    &mut self.hz,
                ],
                instances: &mut self.instances,
                double_sided: &mut self.double_sided,
            };
            (self.any_clustered, self.any_lod) = part.fill(meshes, worlds, inherited);
            return rows;
        }
        let chunk = rows.div_ceil(workers).max(1);
        let mut boxes = [
            self.cx.chunks_mut(chunk),
            self.cy.chunks_mut(chunk),
            self.cz.chunks_mut(chunk),
            self.hx.chunks_mut(chunk),
            self.hy.chunks_mut(chunk),
            self.hz.chunks_mut(chunk),
        ];
        let instances = self.instances.chunks_mut(chunk);
        let mut ds_chunks = self.double_sided.chunks_mut(chunk);
        let mut chunk_flags = [(false, false); 8];
        // A panicking worker propagates out of the scope: no rows are dropped silently.
        thread::scope(|scope| {
            for ((i, instances), flag_slot) in instances.enumerate().zip(chunk_flags.iter_mut()) {
                let [cx, cy, cz, hx, hy, hz] = boxes.each_mut().map(Iterator::next);
                let (Some(cx), Some(cy), Some(cz), Some(hx), Some(hy), Some(hz), Some(ds)) =
                    (cx, cy, cz, hx, hy, hz, ds_chunks.next())
                else {
                    break;
                };
                let part = Rows {
                    first: i * chunk,
                    boxes: [cx, cy, cz, hx, hy, hz],
                    instances,
                    double_sided: ds,
                };
                scope.spawn(move || {
                    *flag_slot = part.fill(meshes, worlds, inherited);
                });
            }
        });
        let (mut any_clustered, mut any_lod) = (false, false);
        for (c, l) in chunk_flags {
            any_clustered |= c;
            any_lod |= l;
        }
        self.any_clustered = any_clustered;
        self.any_lod = any_lod;
        rows
    }
}
