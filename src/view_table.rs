//! Retained per-mesh render rows: world boxes as structure-of-arrays for the
//! SIMD culling kernels, and the packed [`Instance`] of every row.
//!
//! One row per row of the scene's `Mesh` column. A frame refreshes only the rows
//! whose nodes moved in the last [`crate::scene::Graph::sync`] and the rows the
//! column logged as edited, added, removed or moved (see [`Column::rows_since`]);
//! only an edit of all rows rebuilds the table. Views and shadow passes then cull
//! the same streams and copy instances without touching the scene again.
use super::{Instance, kinds::MeshKinds, stretch};
use crate::{
    geometry::{Bounds, Mesh},
    scene::{Graph, Object, Scene},
    simd::Boxes,
    store::{Column, VACANT},
    three::InstancedMesh,
};
use glam::{Affine3A, Vec3};
use std::sync::{
    Mutex, PoisonError,
    atomic::{AtomicBool, AtomicU32, Ordering},
};

/// Disjoint slice pointers for parallel [`InstanceTable::rebuild`] across persistent workers.
pub struct RebuildPtrs {
    pub boxes: [*mut f32; 6],
    pub instances: *mut Instance,
    pub double_sided: *mut u8,
    pub kind: *mut u32,
    pub lod_scale: *mut f32,
    pub len: usize,
}

// SAFETY: Each worker `wid` writes exclusively to its disjoint `[r0..r1)` row sub-slice.
unsafe impl Sync for RebuildPtrs {}

impl RebuildPtrs {
    /// Borrow `[r0..r1)` as a disjoint [`Rows`] chunk.
    ///
    /// # Safety
    /// Caller must ensure `r0 <= r1 <= self.len` and no other thread accesses `[r0..r1)`.
    #[inline]
    pub unsafe fn rows_mut(&self, r0: usize, r1: usize) -> Rows<'_> {
        let count = r1 - r0;
        // SAFETY: Upheld by caller.
        unsafe {
            Rows {
                first: r0,
                boxes: [
                    core::slice::from_raw_parts_mut(self.boxes[0].add(r0), count),
                    core::slice::from_raw_parts_mut(self.boxes[1].add(r0), count),
                    core::slice::from_raw_parts_mut(self.boxes[2].add(r0), count),
                    core::slice::from_raw_parts_mut(self.boxes[3].add(r0), count),
                    core::slice::from_raw_parts_mut(self.boxes[4].add(r0), count),
                    core::slice::from_raw_parts_mut(self.boxes[5].add(r0), count),
                ],
                instances: core::slice::from_raw_parts_mut(self.instances.add(r0), count),
                double_sided: core::slice::from_raw_parts_mut(self.double_sided.add(r0), count),
                kind: core::slice::from_raw_parts_mut(self.kind.add(r0), count),
                lod_scale: core::slice::from_raw_parts_mut(self.lod_scale.add(r0), count),
            }
        }
    }
}

/// Row count from which a full rebuild is split across scoped threads.
/// Measured for 56k rows: 0.29 ms on one thread, 0.14 ms on eight.
pub const PARALLEL_ROWS: usize = 32_768;

/// Number of persistent workers for a contiguous range of render rows.
pub fn rebuild_workers(rows: usize) -> usize {
    if rows >= PARALLEL_ROWS {
        crate::workers::cpu_count().min(8)
    } else {
        1
    }
}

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
    /// `graph_epoch` before the latest incremental [`InstanceTable::sync`].
    pub prev_graph_epoch: u64,
    /// True when the latest sync incrementally inspected `scene.graph.last_synced`.
    pub incremental_move_sync: bool,
    /// True when any slot in `scene.graph.last_synced` had `mesh.static_caster == true`.
    pub moved_static_caster: bool,
    pub instanced_epoch: u64,
    /// Number of rows belonging to the `Mesh` column; rows `base_mesh_rows..` belong to [`InstancedMesh`].
    pub base_mesh_rows: usize,
    /// `(object, instanced_column_row)` for each expanded [`InstancedMesh`] row (`len == len() - base_mesh_rows`).
    pub instanced_meta: Vec<(Object, usize)>,
    /// First table row of each [`InstancedMesh`] column entry (`col_row -> start_row`), enabling
    /// O(1) [`Self::local_instance_index`] without per-instance overhead.
    pub instanced_row_starts: Vec<usize>,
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
    /// Packed `unorm16x2` per-row UV phases. Stays empty (zero bytes) when no `InstancedMesh`
    /// defines per-instance UV phases.
    #[cfg(feature = "instance-uv-phase")]
    pub uv_phases: Vec<u32>,
    /// Per-row material/array slot overrides (`u32::MAX` = inherit mesh material). Stays empty
    /// (zero bytes) when no `InstancedMesh` defines per-instance material indices.
    #[cfg(feature = "instance-materials")]
    pub material_ids: Vec<u32>,
    /// Per-row sides: `1` = two-sided (default), `0` = single-sided with backface culling,
    /// [`MIRRORED`] = single-sided under a transform that turns the winding over.
    pub double_sided: Vec<u8>,
    /// Index into `kinds` of every row: its geometry, levels, layers and flags.
    pub kind: Vec<u32>,
    /// [`stretch`] of every row's world matrix, the scale of its LOD errors.
    pub lod_scale: Vec<f32>,
    pub kinds: MeshKinds,
    /// Scratch of a parallel rebuild: a worker's kind indices in `kinds`.
    pub kind_remap: Vec<u32>,
    /// Worker-local kind storage, drained into `kinds` after each parallel rebuild.
    pub rebuild_kinds: Vec<Mutex<MeshKinds>>,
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
    /// Latest version that could change a caster. Camera-relative scenery
    /// with shadows disabled still uploads normally without dirtying depth.
    pub caster_version: u64,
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
            prev_graph_epoch: 0,
            incremental_move_sync: false,
            moved_static_caster: false,
            instanced_epoch: 0,
            base_mesh_rows: 0,
            instanced_meta: Vec::new(),
            instanced_row_starts: Vec::new(),
            cx: Vec::with_capacity(rows),
            cy: Vec::with_capacity(rows),
            cz: Vec::with_capacity(rows),
            hx: Vec::with_capacity(rows),
            hy: Vec::with_capacity(rows),
            hz: Vec::with_capacity(rows),
            instances: Vec::with_capacity(rows),
            #[cfg(feature = "instance-uv-phase")]
            uv_phases: Vec::new(),
            #[cfg(feature = "instance-materials")]
            material_ids: Vec::new(),
            double_sided: Vec::with_capacity(rows),
            kind: Vec::with_capacity(rows),
            lod_scale: Vec::with_capacity(rows),
            kinds: MeshKinds::default(),
            kind_remap: Vec::new(),
            rebuild_kinds: Vec::new(),
            dirty: Vec::with_capacity(rows.min(4096)),
            seen_words: Vec::with_capacity(rows.div_ceil(64)),
            any_clustered: false,
            any_lod: false,
            version: 0,
            caster_version: 0,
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
    pub kind: &'a mut [u32],
    pub lod_scale: &'a mut [f32],
}
impl Rows<'_> {
    /// `worlds` and `inherited` are the slot-indexed streams of the scene graph.
    /// Every row receives its index in `kinds`, uncounted. Returns
    /// `(any_clustered, any_lod)` across this slice.
    pub fn fill(
        self,
        meshes: &Column<Mesh>,
        worlds: &[Affine3A],
        inherited: &[u8],
        kinds: &mut MeshKinds,
    ) -> (bool, bool) {
        // Check all contiguous streams once per chunk, not once per mesh.
        let n = self.instances.len();
        let rows = self.first..self.first + n;
        let ids = &meshes.ids[rows.clone()];
        let values = &meshes.values[rows];
        let [cx, cy, cz, hx, hy, hz] = self.boxes.map(|s| &mut s[..n]);
        let double_sided = &mut self.double_sided[..n];
        let kind = &mut self.kind[..n];
        let lod_scale = &mut self.lod_scale[..n];
        let (mut any_clustered, mut any_lod) = (false, false);
        for (i, instance) in self.instances.iter_mut().enumerate() {
            let slot = ids[i].index();
            let visible = inherited.get(slot).is_some_and(|&v| v != 0);
            let world = worlds.get(slot).copied().unwrap_or(Affine3A::IDENTITY);
            let mesh = &values[i];
            let (bounds, packed) = pack_row(mesh, world, visible);
            [cx[i], cy[i], cz[i]] = bounds.center.to_array();
            [hx[i], hy[i], hz[i]] = bounds.half_size.to_array();
            *instance = packed;
            double_sided[i] = sides(mesh, world);
            kind[i] = kinds.intern(mesh);
            lod_scale[i] = stretch(world.matrix3);
            any_clustered |= mesh.use_clusters && mesh.geometry.has_clusters();
            any_lod |= mesh.has_lod();
        }
        (any_clustered, any_lod)
    }

    /// Expand a contiguous range of a single instanced mesh. `base` is the
    /// table row corresponding to its first local transform, not the chunk.
    #[inline(always)]
    pub fn fill_instanced(
        self,
        im: &InstancedMesh,
        base: usize,
        parent: Affine3A,
        visible: bool,
        kind: u32,
    ) {
        let [cx, cy, cz, hx, hy, hz] = self.boxes;
        let start = self.first - base;
        let transforms = &im.transforms[start..start + self.instances.len()];
        let material = pack_instance(&im.mesh, parent);
        for (i, (&local, instance)) in transforms.iter().zip(self.instances).enumerate() {
            let world = parent * local;
            let bounds = row_bounds(&im.mesh, world, visible);
            let mut packed = Instance {
                rows: Instance::world_rows(world),
                ..material
            };
            if let Some(color) = im.colors.as_ref().and_then(|colors| colors.get(start + i)) {
                packed.color_metallic[..3].copy_from_slice(&color.to_array());
            }
            [cx[i], cy[i], cz[i]] = bounds.center.to_array();
            [hx[i], hy[i], hz[i]] = bounds.half_size.to_array();
            *instance = packed;
            self.kind[i] = kind;
            self.double_sided[i] = sides(&im.mesh, world);
            self.lod_scale[i] = stretch(world.matrix3);
        }
    }
}
/// A single-sided row whose world matrix mirrors it: its front faces wind the other way.
pub const MIRRORED: u8 = 2;

/// Value of [`InstanceTable::double_sided`] for a mesh under `world`.
#[inline]
pub fn sides(mesh: &Mesh, world: Affine3A) -> u8 {
    if mesh.double_sided {
        1
    } else if world.matrix3.determinant() < 0. {
        MIRRORED
    } else {
        0
    }
}
/// World box and instance of one mesh. The box is exactly
/// `mesh.bounds.transformed(world)`, with a NaN center if the row cannot draw.
/// The roughness of the instance is negative for a mesh that casts no contact
/// shadows: shading uses its magnitude.
#[inline]
pub fn pack_row(mesh: &Mesh, world: Affine3A, visible: bool) -> (Bounds, Instance) {
    (row_bounds(mesh, world, visible), pack_instance(mesh, world))
}

#[inline]
pub fn row_bounds(mesh: &Mesh, world: Affine3A, visible: bool) -> Bounds {
    let mut bounds = mesh.bounds.transformed(world);
    if !(visible && world.is_finite() && world.matrix3.determinant() != 0.) {
        bounds.center = Vec3::NAN;
    }
    bounds
}

#[inline]
pub fn pack_instance(mesh: &Mesh, world: Affine3A) -> Instance {
    let mut instance = Instance::new(world, mesh.material);
    // Dielectrics have zero metalness, so their detail ID fits in the unused
    // negative range without another vertex stream or a larger instance row.
    if mesh.surface_detail != crate::geometry::SurfaceDetail::Standard
        && instance.color_metallic[3] == 0.
    {
        instance.color_metallic[3] = -mesh.surface_detail.code();
    }
    if mesh.environment != 0 {
        instance.set_environment(mesh.environment);
    }
    if !mesh.cast_contact_shadows {
        instance.emission_roughness[3] = -instance.emission_roughness[3];
    }
    instance
}
impl InstanceTable {
    pub fn len(&self) -> usize {
        self.instances.len()
    }
    pub fn is_empty(&self) -> bool {
        self.instances.is_empty()
    }

    /// Return the 0-based index within the owning [`InstancedMesh::transforms`] slice for `row`
    /// (`0` for single-mesh rows).
    #[inline]
    pub fn local_instance_index(&self, row: usize) -> Option<usize> {
        if row >= self.instances.len() {
            return None;
        }
        if row < self.base_mesh_rows {
            Some(0)
        } else {
            let &(_, col_row) = self.instanced_meta.get(row - self.base_mesh_rows)?;
            let start = *self.instanced_row_starts.get(col_row)?;
            row.checked_sub(start)
        }
    }

    /// Return the GPU-packed (`unorm16x2`) UV phase translation decoded to `[0.0, 1.0]` for `row`.
    /// Returns `Vec2::ZERO` when `instance-uv-phase` is disabled or no mesh uses UV phases.
    #[cfg(feature = "instance-uv-phase")]
    #[inline]
    pub fn uv_phase_at(&self, row: usize) -> glam::Vec2 {
        self.uv_phases
            .get(row)
            .copied()
            .map_or(glam::Vec2::ZERO, crate::simd::pack::unpack_uv_phase)
    }
    /// Per-instance material slot override for `row`, if set by an [`InstancedMesh`].
    #[inline]
    pub fn instance_material_id_at(&self, row: usize) -> Option<u32> {
        #[cfg(feature = "instance-materials")]
        if let Some(&id) = self.material_ids.get(row)
            && id != u32::MAX
        {
            return Some(id);
        }
        let _ = row;
        None
    }
    /// Effective PBR material ID for `row` (per-instance override if set, else mesh `material_id`).
    #[cfg(feature = "pbr")]
    #[inline]
    pub fn material_id_of(&self, row: usize) -> Option<u32> {
        self.instance_material_id_at(row)
            .or_else(|| self.kind_of(row).key.material_id)
    }
    /// True when `row` is two-sided (default `true` for unknown rows).
    #[inline]
    pub fn is_double_sided(&self, row: u32) -> bool {
        !matches!(self.double_sided.get(row as usize), Some(&(0 | MIRRORED)))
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
        // As in `sync`: a column that is left empty counts as none.
        let instanced = scene
            .components
            .get::<InstancedMesh>()
            .filter(|c| !c.ids.is_empty());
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
                self.caster_version = self.version;
            }
            self.resize(0);
            self.base_mesh_rows = 0;
            self.instanced_epoch = 0;
            #[cfg(feature = "instance-uv-phase")]
            self.uv_phases.clear();
            #[cfg(feature = "instance-materials")]
            self.material_ids.clear();
            self.any_clustered = false;
            self.any_lod = false;
            self.incremental_move_sync = false;
            self.moved_static_caster = false;
            self.stamp(scene, 0);
            self.refreshed = 0;
            return 0;
        };
        let graph = &scene.graph;
        let old_graph_epoch = self.graph_epoch;
        let same_scene = !self.force_rebuild && self.scene_id == scene.id.get();
        let moved = graph.moved_since(self.graph_epoch);
        let edited = meshes.rows_since(self.mesh_epoch);
        self.refreshed = match (moved, edited) {
            // A camera/light-only graph update changes no instance rows.
            // Preserve the last delta for GPU readers still one version behind.
            (Some(slots), Some(([], [])))
                if same_scene
                    && self.len() == meshes.ids.len()
                    && slots.iter().copied().flatten().all(|&slot| {
                        meshes
                            .sparse
                            .get(slot as usize)
                            .is_none_or(|&row| row == VACANT)
                    }) =>
            {
                self.prev_graph_epoch = old_graph_epoch;
                self.incremental_move_sync = true;
                self.moved_static_caster = false;
                0
            }
            (Some(slots), Some(edited_runs)) if same_scene => {
                self.fit_rows(meshes.ids.len());
                self.dirty.clear();
                self.version = self.version.wrapping_add(1);
                self.prev_graph_epoch = old_graph_epoch;
                self.incremental_move_sync = true;
                self.moved_static_caster = false;
                let written = self.refresh_incremental(meshes, edited_runs, slots, graph);
                // Any mesh edit may have turned casting off. For transforms
                // only, the current flag is sufficient.
                if !edited_runs.0.is_empty()
                    || !edited_runs.1.is_empty()
                    || self
                        .dirty
                        .iter()
                        .any(|&r| meshes.values[r as usize].cast_shadows)
                {
                    self.caster_version = self.version;
                }
                written
            }
            _ => {
                self.version = self.version.wrapping_add(1);
                self.caster_version = self.version;
                self.incremental_move_sync = false;
                self.moved_static_caster = false;
                self.rebuild(meshes, &graph.worlds, &graph.inherited)
            }
        };
        self.base_mesh_rows = self.len();
        self.instanced_epoch = 0;
        #[cfg(feature = "instance-uv-phase")]
        self.uv_phases.clear();
        #[cfg(feature = "instance-materials")]
        self.material_ids.clear();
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
        // A camera, light or empty node moved: no row of either column changes.
        let vacant =
            |sparse: &[u32], slot: u32| sparse.get(slot as usize).is_none_or(|&row| row == VACANT);
        if !self.force_rebuild
            && self.scene_id == scene.id.get()
            && self.mesh_epoch == mesh_epoch
            && self.instanced_epoch == inst_epoch
            && self.base_mesh_rows == base_rows
            && self.len() == total
            && let Some(moved) = graph.moved_since(self.graph_epoch)
            && moved.into_iter().flatten().all(|&slot| {
                meshes.is_none_or(|m| vacant(&m.sparse, slot))
                    && instanced.is_none_or(|c| vacant(&c.sparse, slot))
            })
        {
            self.stamp(scene, mesh_epoch);
            self.refreshed = 0;
            return 0;
        }
        self.resize(total);
        self.kinds.clear();
        self.dirty.clear();
        self.instanced_meta.clear();
        self.instanced_meta.reserve(extra_rows);
        self.instanced_row_starts.clear();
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
            self.instanced_row_starts.reserve(col.values.len());
            for (col_row, (&id, im)) in col.ids.iter().zip(&col.values).enumerate() {
                self.instanced_row_starts.push(cursor);
                if im.is_empty() {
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
                let slot = id.index();
                let visible = graph.inherited.get(slot).is_some_and(|&v| v != 0);
                let parent_world = graph
                    .worlds
                    .get(slot)
                    .copied()
                    .unwrap_or(Affine3A::IDENTITY);
                let kind = self.kinds.intern(&im.mesh);
                // All transforms share this kind, including when the base
                // column or a previous instanced mesh already used it.
                self.kinds.kinds[kind as usize].rows += im.len() as u32;
                let end = cursor + im.len();
                self.instanced_meta
                    .extend(std::iter::repeat_n((id, col_row), im.len()));
                any_clustered |= im.mesh.use_clusters && im.mesh.geometry.has_clusters();
                any_lod |= im.mesh.has_lod();
                let ptrs = self.rebuild_ptrs();
                let fill = |first, last| {
                    // SAFETY: the table was sized for all transforms. Workers own
                    // disjoint chunks of cursor..end and join before cursor advances.
                    let part = unsafe { ptrs.rows_mut(first, last) };
                    part.fill_instanced(im, cursor, parent_world, visible, kind);
                };
                let workers = rebuild_workers(im.len());
                if workers == 1 {
                    fill(cursor, end);
                } else {
                    let chunk = im.len().div_ceil(workers);
                    crate::workers::parallel_workers(workers, |wid| {
                        let first = cursor + wid * chunk;
                        if first < end {
                            fill(first, (first + chunk).min(end));
                        }
                    });
                }
                cursor = end;
            }
        }
        self.base_mesh_rows = base_rows;
        self.instanced_epoch = inst_epoch;
        self.any_clustered = any_clustered;
        self.any_lod = any_lod;
        self.incremental_move_sync = false;
        self.moved_static_caster = false;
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
        self.kind.resize(rows, 0);
        self.lod_scale.resize(rows, 1.);
        if rows == 0 {
            self.kinds.clear();
        } else {
            self.kinds.ensure_blank();
        }
        self.seen_words.resize(rows.div_ceil(64), 0);
    }
    /// Change the row count and keep the kinds counted. New rows are blank until written.
    pub fn fit_rows(&mut self, rows: usize) {
        for row in rows..self.len() {
            self.kinds.release(self.kind[row]);
        }
        if rows != self.len() {
            self.resize(rows);
        }
    }
    /// Rewrite one row from the scene streams. False when the row or its node does not exist.
    pub fn write_row(
        &mut self,
        row: usize,
        meshes: &Column<Mesh>,
        worlds: &[Affine3A],
        inherited: &[u8],
    ) -> bool {
        if !self.move_row(row, meshes, worlds, inherited) {
            return false;
        }
        let kind = self.kinds.intern(&meshes.values[row]);
        let old = std::mem::replace(&mut self.kind[row], kind);
        if old != kind {
            self.kinds.retain(kind);
            self.kinds.release(old);
        }
        true
    }
    /// [`Self::write_row`] for a row whose node moved but whose mesh was not
    /// edited: its kind stays.
    pub fn move_row(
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
        self.double_sided[row] = sides(mesh, world);
        self.lod_scale[row] = stretch(world.matrix3);
        self.any_clustered |= mesh.use_clusters && mesh.geometry.has_clusters();
        self.any_lod |= mesh.has_lod();
        self.dirty.push(row as u32);
        true
    }
    /// Deduplicated O(|edited| + |moved|) incremental refresh using [`Self::seen_words`].
    pub fn refresh_incremental(
        &mut self,
        meshes: &Column<Mesh>,
        edited: (&[u32], &[u32]),
        slots: [&[u32]; 4],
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
        for &slot in slots.into_iter().flatten() {
            let row = meshes.sparse.get(slot as usize).copied().unwrap_or(VACANT) as usize;
            if row >= len {
                continue;
            }
            if meshes
                .values
                .get(row)
                .is_some_and(|m| m.cast_shadows && m.static_caster && !m.deformable())
            {
                self.moved_static_caster = true;
            }
            let w = row >> 6;
            let bit = 1u64 << (row & 63);
            if (self.seen_words[w] & bit) != 0 {
                continue;
            }
            self.seen_words[w] |= bit;
            written += usize::from(self.move_row(row, meshes, &graph.worlds, &graph.inherited));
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
    /// Row streams for a rebuild. They must not be resized during the job.
    #[inline]
    pub fn rebuild_ptrs(&mut self) -> RebuildPtrs {
        let len = self.len();
        RebuildPtrs {
            boxes: [
                self.cx.as_mut_ptr(),
                self.cy.as_mut_ptr(),
                self.cz.as_mut_ptr(),
                self.hx.as_mut_ptr(),
                self.hy.as_mut_ptr(),
                self.hz.as_mut_ptr(),
            ],
            instances: self.instances.as_mut_ptr(),
            double_sided: self.double_sided.as_mut_ptr(),
            kind: self.kind.as_mut_ptr(),
            lod_scale: self.lod_scale.as_mut_ptr(),
            len,
        }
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
        self.kinds.clear();
        self.dirty.clear();
        self.rebuilds += 1;
        let workers = rebuild_workers(rows);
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
                kind: &mut self.kind,
                lod_scale: &mut self.lod_scale,
            };
            (self.any_clustered, self.any_lod) =
                part.fill(meshes, worlds, inherited, &mut self.kinds);
            self.count_kinds();
            return rows;
        }
        let chunk = rows.div_ceil(workers).max(1);
        let active = rows.div_ceil(chunk).min(workers);
        // Workers intern into their own sets; their indices are remapped below.
        self.rebuild_kinds.resize_with(active, Mutex::default);
        let ptrs = self.rebuild_ptrs();
        let found = &mut self.rebuild_kinds;
        let any_clustered = AtomicBool::new(false);
        let any_lod = AtomicBool::new(false);
        crate::workers::parallel_workers(active, |wid| {
            let r0 = wid * chunk;
            let r1 = (r0 + chunk).min(ptrs.len);
            if r0 >= r1 {
                return;
            }
            // SAFETY: `[r0..r1)` ranges are pairwise disjoint across `wid in 0..active`
            // and lie within `0..ptrs.len`.
            let part = unsafe { ptrs.rows_mut(r0, r1) };
            let mut scratch = found[wid].lock().unwrap_or_else(PoisonError::into_inner);
            let mut kinds = std::mem::take(&mut *scratch);
            kinds.clear();
            let (c, l) = Rows {
                kind: &mut *part.kind,
                ..part
            }
            .fill(meshes, worlds, inherited, &mut kinds);
            // Count on the worker while the row indices are still local.
            for &index in part.kind.iter() {
                kinds.retain(index);
            }
            *scratch = kinds;
            if c {
                any_clustered.store(true, Ordering::Relaxed);
            }
            if l {
                any_lod.store(true, Ordering::Relaxed);
            }
        });
        self.any_clustered = any_clustered.load(Ordering::Relaxed);
        self.any_lod = any_lod.load(Ordering::Relaxed);
        let mut remap = std::mem::take(&mut self.kind_remap);
        for (worker, part) in found.iter_mut().zip(self.kind.chunks_mut(chunk)) {
            let worker = worker.get_mut().unwrap_or_else(PoisonError::into_inner);
            self.kinds.absorb(worker, &mut remap);
            if remap.iter().enumerate().any(|(i, &dst)| i != dst as usize) {
                for kind in part {
                    *kind = remap[*kind as usize];
                }
            }
        }
        self.kind_remap = remap;
        rows
    }
}
