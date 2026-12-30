//! Optional local shadow slot prioritization, frustum construction, SIMD caster
//! culling, and per-slot static shadow caching.

use crate::{
    geometry::{Bounds, Mesh},
    lighting::extract::casters::{CasterList, CasterRoom, ShadowLod},
    lighting::{LightingSettings, LightingTelemetry},
    scene::{Object, Scene},
    simd,
    view::InstanceTable,
};
use glam::{Mat4, Vec3, Vec4};
use std::num::NonZeroU32;
pub use vela_lighting::cluster::MAX_LOCAL_SHADOWS;
use vela_lighting::{
    STAGE_CLUSTERED_LIGHTS,
    cluster::GpuLocalLight,
    gpu::ShadowViewUniform,
    gpu_local_shadows::{GpuLocalShadowSlot, GpuLocalShadowsUniform},
};

#[derive(Clone, Copy, Debug)]
pub enum ShadowLightKind {
    Spot {
        pos: Vec3,
        dir: Vec3,
        outer_angle: f32,
        radius: f32,
    },
    RectArea {
        pos: Vec3,
        dir: Vec3,
        half_w: f32,
        half_h: f32,
        radius: f32,
    },
    Point {
        pos: Vec3,
        radius: f32,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct ShadowLightCandidate {
    pub light_index: usize,
    pub key_id: u64,
    pub flux: f32,
    pub world_pos: Vec3,
    pub kind: ShadowLightKind,
}

/// Field of view of one face of a point light, in radians. The shader looks a receiver up
/// `bias_texels` along its normal, which near the edge of a face of 90 degrees would be past the
/// map and count as lit.
#[inline]
pub fn cube_face_fov(bias_texels: f32, inv_res: f32) -> f32 {
    /// A corner of the face is sqrt(1.5) times as sensitive to the offset as the middle of an edge.
    const CORNER: f32 = 1.2248;
    const WIDEST: f32 = 1.425;
    let step = 2.0 * CORNER * bias_texels.max(0.0) * inv_res;
    // The offset is in texels of the wider map, so close in on it.
    let half = (0..3).fold(std::f32::consts::FRAC_PI_4, |half: f32, _| {
        (std::f32::consts::FRAC_PI_4 + (step * half.tan()).atan()).min(WIDEST)
    });
    2.0 * half
}

impl ShadowLightCandidate {
    /// Slots without which this lamp has no shadow.
    #[inline]
    pub fn slot_count(&self) -> usize {
        match self.kind {
            ShadowLightKind::Spot { .. } | ShadowLightKind::RectArea { .. } => 1,
            ShadowLightKind::Point { .. } => 6,
        }
    }

    /// Slots on top of [`Self::slot_count`] that a wide spot takes when no other lamp needs them.
    #[inline]
    pub fn spare_slot_count(&self) -> usize {
        match self.kind {
            ShadowLightKind::Spot { outer_angle, .. } if outer_angle > MAX_SPOT_MAP_ANGLE => 5,
            _ => 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalShadowKey {
    pub light_id: u64,
    pub face: u8,
    pub apex_bits: [u32; 3],
    pub dir_bits: [u32; 3],
    pub frustum_bits: [u32; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalShadowSlotCache {
    pub key: LocalShadowKey,
    /// The caster version is meaningful only within the same synced table.
    pub table_id: u32,
    pub caster_version: u64,
    pub any_deformable: bool,
    pub budget: u32,
    pub resolution: u32,
    pub static_rev: u64,
    pub static_count: u32,
    /// Sum of [`caster_hash`] over the static casters in the map.
    pub static_digest: u64,
    /// The same sum over the casters that may move.
    pub movable_digest: u64,
    pub movable_count: u32,
    pub shadow_layers: u32,
    pub lod_texels_bits: u32,
    /// Digest of the poses drawn, see `lighting::pose`.
    pub pose: Option<u64>,
}

/// The maps of a lamp that has no shadow in this frame, still in their layers of the array.
#[derive(Clone, Copy, Debug)]
pub struct RestingLamp {
    pub key_id: u64,
    pub first: usize,
    pub count: usize,
    /// What `slot_cache` held. A lamp that returns is checked against it like one that stayed.
    pub maps: [Option<LocalShadowSlotCache>; 6],
}

impl RestingLamp {
    #[inline]
    pub fn overlaps(&self, first: usize, count: usize) -> bool {
        self.first < first + count && first < self.first + self.count
    }
}

pub struct LocalShadowExtractState {
    pub uniform: GpuLocalShadowsUniform,
    pub views: [ShadowViewUniform; MAX_LOCAL_SHADOWS],
    /// Static caster lists rendered into layers `0..budget` only when static geometry/light changes.
    pub static_lists: [CasterList; MAX_LOCAL_SHADOWS],
    /// Movable caster lists rendered into layers `budget..2*budget` over a copied static layer.
    pub movable_lists: [CasterList; MAX_LOCAL_SHADOWS],
    /// Room that every one of `static_lists` has, and of `movable_lists`.
    pub list_room: [CasterRoom; 2],
    pub slot_cache: [Option<LocalShadowSlotCache>; MAX_LOCAL_SHADOWS],
    /// Bitmask of slots needing static layer (`0..budget`) rasterization this frame.
    pub static_dirty_mask: u32,
    /// Bitmask of slots needing movable layer (`budget..2*budget`) rasterization this frame.
    pub movable_dirty_mask: u32,
    /// Bitmask of slots needing a GPU depth copy from static layer `slot` to `slot + budget`.
    pub copy_static_mask: u32,
    /// Union of `static_dirty_mask | movable_dirty_mask`.
    pub dirty_mask: u32,
    pub active_count: u32,
    pub allocated_budget: u32,
    pub allocated_resolution: u32,
    pub last_scene_id: Option<NonZeroU32>,
    pub last_origin_generation: u64,
    pub last_owners: Vec<(u64, u32, usize)>,
    /// Lamps that went out of view or lost their place, the longest away first. Their maps stay
    /// until another lamp needs the slots.
    pub resting: Vec<RestingLamp>,
    pub ranked: Vec<(f32, usize)>,
    /// Score, candidate and number of slots of the lamps that get a shadow.
    pub selected: Vec<(f32, usize, usize)>,
    /// Light and frames left to wait, for wide spots that have one map. See [`SPARE_SLOT_FRAMES`].
    pub spare_waits: Vec<(u64, u32)>,
    /// Candidate, first slot and number of slots.
    pub assigned: Vec<(usize, usize, usize)>,
    /// Candidate and number of slots.
    pub pending: Vec<(usize, usize)>,
    pub cull_bits: Vec<u64>,
    pub caster_hashes: CasterHashes,
    /// Slots whose `slot_cache` entry describes depth that is planned but not encoded yet.
    pub unconfirmed: u32,
    /// Slots of `movable_dirty_mask` that are drawn only if a pose in them has changed.
    pub pose_checks: u32,
}

impl Default for LocalShadowExtractState {
    fn default() -> Self {
        Self {
            uniform: GpuLocalShadowsUniform::default(),
            views: [ShadowViewUniform::default(); MAX_LOCAL_SHADOWS],
            static_lists: std::array::from_fn(|_| CasterList::default()),
            movable_lists: std::array::from_fn(|_| CasterList::default()),
            list_room: [CasterRoom::default(); 2],
            slot_cache: [None; MAX_LOCAL_SHADOWS],
            static_dirty_mask: 0,
            movable_dirty_mask: 0,
            copy_static_mask: 0,
            dirty_mask: 0,
            active_count: 0,
            allocated_budget: 0,
            allocated_resolution: 0,
            last_scene_id: None,
            last_origin_generation: 0,
            last_owners: Vec::new(),
            resting: Vec::new(),
            ranked: Vec::new(),
            selected: Vec::new(),
            spare_waits: Vec::new(),
            assigned: Vec::new(),
            pending: Vec::new(),
            cull_bits: Vec::new(),
            caster_hashes: CasterHashes::default(),
            unconfirmed: 0,
            pose_checks: 0,
        }
    }
}

/// Right-handed view matrix looking from `eye` along unit `dir` (`-Z` forward).
#[inline]
pub fn look_to_rh(eye: Vec3, dir: Vec3, up: Vec3) -> Mat4 {
    let f = dir.normalize_or(Vec3::NEG_Z);
    let s = f.cross(up).normalize_or(Vec3::X);
    let u = s.cross(f);
    Mat4::from_cols(
        Vec4::new(s.x, u.x, -f.x, 0.0),
        Vec4::new(s.y, u.y, -f.y, 0.0),
        Vec4::new(s.z, u.z, -f.z, 0.0),
        Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
    )
}

/// Right-handed Reverse-Z perspective matrix (`near -> 1.0`, `far -> 0.0`),
/// matching `Camera::projection_matrix` in `src/view.rs`.
#[inline]
pub fn reverse_z_perspective(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let y = (fov_y_rad * 0.5).tan().max(1e-5).recip();
    let inv_span = (far - near).max(1e-4).recip();
    Mat4::from_cols(
        Vec4::X * (y / aspect),
        Vec4::Y * y,
        Vec4::new(0.0, 0.0, near * inv_span, -1.0),
        Vec4::new(0.0, 0.0, near * far * inv_span, 0.0),
    )
}

#[inline]
pub fn frustum_planes_from_vp(vp: Mat4) -> [Vec4; 6] {
    crate::view::normalized_frustum_planes(vp)
}

const POINT_FACES: [(Vec3, Vec3); 6] = [
    (Vec3::X, Vec3::NEG_Y),
    (Vec3::NEG_X, Vec3::NEG_Y),
    (Vec3::Y, Vec3::Z),
    (Vec3::NEG_Y, Vec3::NEG_Z),
    (Vec3::Z, Vec3::NEG_Y),
    (Vec3::NEG_Z, Vec3::NEG_Y),
];

#[inline]
pub fn fnv_mix(mut h: u64, v: u64) -> u64 {
    h ^= v;
    h.wrapping_mul(0x100000001B3)
}

/// What one row leaves in the map of a lamp, as a number: whose row it is, its shape and its pose,
/// but not the pose of its bones. Summed over the casters of a map it does not change when rows
/// trade places. `ids` are the owners of the mesh rows.
#[inline]
pub fn caster_hash(table: &InstanceTable, ids: &[Object], row: usize) -> u64 {
    let pair = |a: u32, b: u32| u64::from(a) << 32 | u64::from(b);
    let floats = |a: f32, b: f32| pair(a.to_bits(), b.to_bits());
    // Two chains side by side: the processor works on both at once.
    let (mut left, mut right) = (0xCBF2_9CE4_8422_2325u64, 0x9AE1_6A3B_2F90_404Fu64);
    let mut mix = |a: u64, b: u64| {
        left = (left ^ a).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        right = (right ^ b).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        left ^= left >> 32;
        right ^= right >> 32;
    };
    let instanced = || table.instanced_meta.get(row.checked_sub(ids.len())?);
    let owner = ids.get(row).or_else(|| Some(&instanced()?.0));
    let key = &table.kind_of(row).key;
    mix(
        owner.map_or(u64::MAX, |id| pair(id.generation, id.slot)),
        key.geometry as u64,
    );
    let sides = u32::from(table.is_double_sided(row as u32));
    mix(key.levels as u64, pair(key.lod_bias, sides));
    // A cutout casts another shadow than the solid mesh.
    #[cfg(feature = "pbr")]
    mix(key.material_id.map_or(u64::MAX, u64::from), 0);
    #[cfg(feature = "textures")]
    mix(0, key.base_map.map_or(u64::MAX, u64::from));
    for &[a, b, c, d] in &table.instances[row].rows {
        mix(floats(a, b), floats(c, d));
    }
    // The level of detail goes by the box.
    let Bounds { center, half_size } = table.bounds(row);
    mix(floats(center.x, center.y), floats(center.z, half_size.x));
    mix(floats(half_size.y, half_size.z), 0);
    let hash = (left ^ right.rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    hash ^ hash >> 32
}

/// [`caster_hash`] of the rows of a table, kept until the scene changes the row, also when the
/// whole table is written again, as `InstancedMesh` makes it be.
#[derive(Default)]
pub struct CasterHashes {
    /// Zero for a row whose hash is not known.
    pub rows: Vec<u64>,
    pub base_mesh_rows: usize,
    pub scene_id: u32,
    pub graph_epoch: u64,
    pub mesh_epoch: u64,
    pub table_id: u32,
    pub version: u64,
    pub caster_version: u64,
    /// The `caster_version` of the last call if the table was synced at most once since then,
    /// else the current one. A geometry of that version has not passed its address to another.
    pub unbroken: u64,
    pub instanced_epoch: u64,
    /// Calls that found the table synced more than once since the last, or another table.
    pub gaps: u64,
    /// Goes into the hashes made in this call, of mesh rows and of expanded instances: `gaps` after
    /// such a gap, else zero. A geometry may have come and gone in it unseen, and the row may hold
    /// another now at the same address.
    pub marks: [u64; 2],
}

impl CasterHashes {
    /// Forget the rows changed since the last call. `table` mirrors `scene`.
    pub fn follow(&mut self, scene: &Scene, table: &InstanceTable) {
        let same_table = self.table_id == table.id && table.id != 0;
        let syncs = table.version.wrapping_sub(self.version);
        (self.unbroken, self.marks) = if same_table && syncs <= 1 {
            (self.caster_version, [0; 2])
        } else {
            // The first call follows no map that could go stale.
            self.gaps += u64::from(self.table_id != 0);
            let edited = u64::from(self.instanced_epoch != table.instanced_epoch);
            (table.caster_version, [self.gaps, self.gaps * edited])
        };
        self.instanced_epoch = table.instanced_epoch;
        if !same_table || syncs != 0 {
            // Expanded instances have no journal.
            let kept = self.base_mesh_rows.min(table.base_mesh_rows);
            self.rows.truncate(kept);
        }
        let meshes = scene.components.get::<Mesh>();
        let changed = meshes
            .filter(|_| self.scene_id == scene.id.get())
            .and_then(|meshes| {
                let edited = meshes.rows_since(self.mesh_epoch)?;
                Some((meshes, edited, scene.graph.moved_since(self.graph_epoch)?))
            });
        if let Some((meshes, (older, newer), moved)) = changed {
            let moved = moved.into_iter().flatten();
            let moved = moved.filter_map(|&slot| meshes.sparse.get(slot as usize));
            for &row in older.iter().chain(newer).chain(moved) {
                if let Some(hash) = self.rows.get_mut(row as usize) {
                    *hash = 0;
                }
            }
        } else {
            self.rows.clear();
        }
        self.rows.resize(table.len(), 0);
        self.base_mesh_rows = table.base_mesh_rows;
        self.scene_id = scene.id.get();
        self.graph_epoch = scene.graph.epoch;
        self.mesh_epoch = meshes.map_or(0, |meshes| meshes.epoch);
        (self.table_id, self.version) = (table.id, table.version);
        self.caster_version = table.caster_version;
    }

    #[inline]
    pub fn of(&mut self, table: &InstanceTable, ids: &[Object], row: usize) -> u64 {
        let hash = &mut self.rows[row];
        if *hash == 0 {
            let mark = self.marks[usize::from(row >= self.base_mesh_rows)];
            *hash = caster_hash(table, ids, row) ^ mark.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        *hash
    }
}

pub struct LocalShadowExtractInput<'a> {
    pub scene: &'a Scene,
    pub eye: Vec3,
    pub table: &'a InstanceTable,
    pub static_rev: u64,
    pub settings: &'a LightingSettings,
    pub candidates: &'a [ShadowLightCandidate],
    /// With no candidates: some lamp with a shadow is on, but out of view.
    pub lamps_out_of_view: bool,
    pub local_lights: &'a mut [GpuLocalLight],
    pub telemetry: &'a mut LightingTelemetry,
}

impl LocalShadowExtractState {
    pub fn invalidate(&mut self) {
        self.slot_cache = [None; MAX_LOCAL_SHADOWS];
        self.last_owners.clear();
        self.resting.clear();
        self.spare_waits.clear();
    }

    /// Give wide spots their other five faces out of the `free` slots that no lamp needs. The
    /// brightest comes first, and the one that has them keeps them within `hysteresis`. Returns
    /// what is left.
    pub fn share_spare_slots(
        &mut self,
        candidates: &[ShadowLightCandidate],
        mut free: usize,
        hysteresis: f32,
    ) -> usize {
        let owners = &self.last_owners;
        let held = |key: u64| owners.iter().find(|o| o.0 == key).map_or(0, |o| o.2);
        self.ranked.clear();
        for (index, &(score, ci, need)) in self.selected.iter().enumerate() {
            let light = &candidates[ci];
            if light.spare_slot_count() > 0 {
                let kept = held(light.key_id) > need;
                let score = score * if kept { hysteresis } else { 1.0 };
                self.ranked.push((score, index));
            }
        }
        self.ranked
            .sort_by(|(sa, ia), (sb, ib)| sb.total_cmp(sa).then(ia.cmp(ib)));
        let waits = &mut self.spare_waits;
        waits.retain(|w| candidates.iter().any(|c| c.key_id == w.0));
        for &(_, index) in &self.ranked {
            let (_, ci, need) = &mut self.selected[index];
            let light = &candidates[*ci];
            let spare = light.spare_slot_count();
            let wait = waits.iter().position(|w| w.0 == light.key_id);
            if spare > free {
                match wait {
                    Some(at) => waits[at].1 = SPARE_SLOT_FRAMES,
                    None => waits.push((light.key_id, SPARE_SLOT_FRAMES)),
                }
                continue;
            }
            if let Some(at) = wait {
                waits[at].1 = waits[at].1.saturating_sub(1);
                if waits[at].1 > 0 {
                    continue;
                }
                waits.swap_remove(at);
            }
            *need += spare;
            free -= spare;
        }
        free
    }

    /// Draw every map again, each lamp in the slots it has.
    pub fn forget_maps(&mut self) {
        self.slot_cache = [None; MAX_LOCAL_SHADOWS];
        self.resting.clear();
    }

    /// Set aside the maps of the owners of the last frame that are not among the selected.
    pub fn rest_owners(&mut self, candidates: &[ShadowLightCandidate], budget: usize) {
        for &(key_id, first, count) in &self.last_owners {
            let first = first as usize;
            let stays = (self.selected.iter()).any(|&(_, ci, _)| candidates[ci].key_id == key_id);
            if stays || first + count > budget {
                continue;
            }
            let mut maps = [None; 6];
            let slots = &mut self.slot_cache[first..first + count];
            for (map, slot) in maps.iter_mut().zip(slots) {
                *map = slot.take();
            }
            // Lamps at rest share no slot, so one allocation holds as many as there can be.
            if self.resting.capacity() == 0 {
                self.resting.reserve_exact(MAX_LOCAL_SHADOWS);
            }
            self.resting.push(RestingLamp {
                key_id,
                first,
                count,
                maps,
            });
        }
    }

    /// Give a lamp that comes back the maps it left, if it still wants as many. Returns the first
    /// slot. Its maps must be of this `static_rev`: while they rested, the address of a geometry
    /// in their digest may have passed to another.
    pub fn wake(&mut self, key_id: u64, need: usize, static_rev: u64) -> Option<usize> {
        let at = self.resting.iter().position(|r| r.key_id == key_id)?;
        let lamp = self.resting.remove(at);
        if lamp.count != need {
            return None;
        }
        let slots = &mut self.slot_cache[lamp.first..lamp.first + need];
        for (slot, map) in slots.iter_mut().zip(lamp.maps) {
            *slot = map.filter(|map| map.static_rev == static_rev);
        }
        Some(lamp.first)
    }

    /// Give the lists of all slots the room of the largest. A lamp that returns may get other slots
    /// than it had, and must not find lists there that have yet to grow.
    pub fn level_lists(&mut self, budget: usize) {
        let [static_room, movable_room] = &mut self.list_room;
        for (lists, room, drawn) in [
            (&mut self.static_lists, static_room, self.static_dirty_mask),
            (
                &mut self.movable_lists,
                movable_room,
                self.movable_dirty_mask,
            ),
        ] {
            let mut grew = false;
            for (slot, list) in lists.iter().enumerate() {
                grew |= drawn & (1 << slot) != 0 && room.grow(list.room());
            }
            if grew {
                lists[..budget].iter_mut().for_each(|l| l.make_room(*room));
            }
        }
    }

    /// Forget slots planned by an extraction that was never encoded: they still hold older depth.
    pub fn drop_unconfirmed(&mut self) {
        let mut lost = std::mem::take(&mut self.unconfirmed);
        while lost != 0 {
            if let Some(entry) = self.slot_cache.get_mut(lost.trailing_zeros() as usize) {
                *entry = None;
            }
            lost &= lost - 1;
        }
    }

    /// Plan the slots of one frame. After encoding them call
    /// [`SceneLightingExtractor::confirm_shadows_rendered`](super::SceneLightingExtractor::confirm_shadows_rendered);
    /// an unconfirmed slot is drawn again by the next extraction.
    pub fn extract(&mut self, input: LocalShadowExtractInput<'_>) {
        let LocalShadowExtractInput {
            scene,
            eye,
            table,
            static_rev,
            settings,
            candidates,
            lamps_out_of_view,
            local_lights,
            telemetry,
        } = input;
        self.drop_unconfirmed();
        self.pose_checks = 0;
        let cfg = settings.local_shadows;
        let budget = (cfg.budget as usize).min(MAX_LOCAL_SHADOWS);
        let enabled = budget > 0
            && settings.stage_enabled(STAGE_CLUSTERED_LIGHTS)
            && settings.light_grid.enabled
            && (!candidates.is_empty() || (lamps_out_of_view && self.allocated_budget > 0));

        if self.last_scene_id != Some(scene.id)
            || self.last_origin_generation != scene.origin_generation
        {
            self.invalidate();
            self.last_scene_id = Some(scene.id);
            self.last_origin_generation = scene.origin_generation;
        }

        if !enabled {
            self.uniform.counts = [0; 4];
            self.static_dirty_mask = 0;
            self.movable_dirty_mask = 0;
            self.copy_static_mask = 0;
            self.dirty_mask = 0;
            self.active_count = 0;
            self.allocated_budget = 0;
            telemetry.local_shadow_slots = 0;
            telemetry.local_shadow_renders = 0;
            telemetry.local_shadow_cache_hits = 0;
            // prepare_local_shadows(0) discards the backing array.
            self.invalidate();
            return;
        }

        let res = cfg.resolution.clamp(64, 2048);
        let inv_res = (res as f32).recip();
        if (self.allocated_budget, self.allocated_resolution) != (budget as u32, res) {
            // The array is made anew, and maps at rest must not outlive a change there and back.
            self.slot_cache = [None; MAX_LOCAL_SHADOWS];
            self.resting.clear();
            self.list_room = [CasterRoom::default(); 2];
        }

        let hysteresis = cfg.retention_hysteresis.max(1.0);
        let min_near = cfg.min_near.max(1e-3);
        let max_near = cfg.max_near.max(min_near);
        let near_fraction = cfg.near_fraction.max(0.0);
        let rect_fov = cfg.rect_fov_degrees.clamp(60.0, 165.0).to_radians();

        // Score candidates with deterministic tie-breaking + configured retention hysteresis.
        self.ranked.clear();
        self.ranked.reserve(candidates.len());
        for (i, c) in candidates.iter().enumerate() {
            if c.slot_count() > budget {
                continue;
            }
            let d2 = c.world_pos.distance_squared(eye).max(1.0);
            let retained = self.last_owners.iter().any(|&(k, _, _)| k == c.key_id);
            let score = (c.flux / d2) * if retained { hysteresis } else { 1.0 };
            self.ranked.push((score, i));
        }
        self.ranked.sort_unstable_by(|&(sa, ia), &(sb, ib)| {
            sb.total_cmp(&sa)
                .then_with(|| candidates[ia].key_id.cmp(&candidates[ib].key_id))
        });

        // Slot allocation: preserve existing layer indices for retained high-priority
        // lights so their static depth maps stay warm in place without re-rendering.
        let mut slot_used = [false; MAX_LOCAL_SHADOWS];
        self.assigned.clear();
        self.pending.clear();
        self.pending.reserve(self.ranked.len());
        let mut remaining_budget = budget;

        // Every lamp by rank gets what it cannot do without, then wide spots share the rest.
        self.selected.clear();
        self.selected.reserve(self.ranked.len());
        for &(score, ci) in &self.ranked {
            let need = candidates[ci].slot_count();
            if need > remaining_budget {
                continue;
            }
            // Reserve by rank before considering placement. A retained dim
            // light must not consume a brighter newcomer's pending slot.
            remaining_budget -= need;
            self.selected.push((score, ci, need));
        }
        remaining_budget = self.share_spare_slots(candidates, remaining_budget, hysteresis);

        self.rest_owners(candidates, budget);
        for index in 0..self.selected.len() {
            let (_, ci, need) = self.selected[index];
            let key_id = candidates[ci].key_id;
            let owned = self.last_owners.iter().find(|o| o.0 == key_id);
            let place = match owned {
                Some(&(_, base, count)) => (count == need).then_some(base as usize),
                None => self.wake(key_id, need, static_rev),
            };
            if let Some(base) = place
                && base + need <= budget
                && (base..base + need).all(|s| !slot_used[s])
            {
                for s in &mut slot_used[base..base + need] {
                    *s = true;
                }
                self.assigned.push((ci, base, need));
                continue;
            }
            self.pending.push((ci, need));
        }

        for (index, &(ci, need)) in self.pending.iter().enumerate() {
            // First a place where no maps rest, else the one whose maps rest the longest.
            let resting = &self.resting;
            let place = (0..=budget - need)
                .filter(|&b| (b..b + need).all(|s| !slot_used[s]))
                .min_by_key(|&b| {
                    (resting.iter())
                        .rposition(|r| r.overlaps(b, need))
                        .map_or(0, |i| i + 1)
                });
            if let Some(base) = place {
                for s in &mut slot_used[base..base + need] {
                    *s = true;
                }
                self.assigned.push((ci, base, need));
            } else {
                // Fragmentation only: a point light or a wide spot needs six
                // consecutive faces. Pack the already selected lights, not lower ranks.
                self.assigned
                    .extend(self.pending[index..].iter().map(|&(i, need)| (i, 0, need)));
                let mut cursor = 0;
                for (_, base, need) in &mut self.assigned {
                    *base = cursor;
                    cursor += *need;
                }
                slot_used.fill(false);
                slot_used[..cursor].fill(true);
                break;
            }
        }

        self.resting
            .retain(|r| !slot_used[r.first..r.first + r.count].contains(&true));

        self.last_owners.clear();
        self.static_dirty_mask = 0;
        self.movable_dirty_mask = 0;
        self.copy_static_mask = 0;
        self.dirty_mask = 0;
        let mut max_slot_end = 0usize;
        let mut renders = 0u32;
        let mut hits = 0u32;
        let shadow_layers = cfg.shadow_layers;
        let lod_texels = cfg.lod_texels.max(0.0);
        let budget_u32 = budget as u32;
        self.caster_hashes.follow(scene, table);
        let ids = (scene.components.get::<Mesh>()).map_or(&[][..], |meshes| &meshes.ids);

        for idx in 0..self.assigned.len() {
            let (ci, base_slot, need) = self.assigned[idx];
            let cand = candidates[ci];
            self.last_owners.push((cand.key_id, base_slot as u32, need));
            if let Some(gpu_light) = local_lights.get_mut(cand.light_index) {
                if need > 1 {
                    gpu_light.set_shadow_cube(base_slot as u32);
                } else {
                    gpu_light.set_shadow_slot(Some(base_slot as u32));
                }
            }
            max_slot_end = max_slot_end.max(base_slot + need);

            for (face, &(face_dir, face_up)) in POINT_FACES.iter().enumerate().take(need) {
                let slot = base_slot + face;
                let (apex, dir, up, fov, near, far) = match cand.kind {
                    ShadowLightKind::Spot {
                        pos,
                        dir,
                        outer_angle,
                        radius,
                    } if need == 1 => {
                        let d = dir.normalize_or(Vec3::NEG_Y);
                        let up = if d.y.abs() < 0.99 { Vec3::Y } else { Vec3::Z };
                        let fov = guarded_fov(outer_angle, cfg.normal_bias, inv_res);
                        let near = (radius * near_fraction).clamp(min_near, max_near);
                        let far = radius.max(near + 0.1);
                        (pos, d, up, fov, near, far)
                    }
                    ShadowLightKind::RectArea {
                        pos,
                        dir,
                        half_w,
                        half_h,
                        radius,
                    } => {
                        let d = dir.normalize_or(Vec3::NEG_Y);
                        let up = if d.y.abs() < 0.99 { Vec3::Y } else { Vec3::Z };
                        // Back-offset virtual perspective apex behind the rectangle so the emitting
                        // face sits just in front of the near plane and behind-emitter geometry is clipped.
                        let fov = rect_fov;
                        let half_tan = (fov * 0.5).tan();
                        let back = (half_w.max(half_h) / half_tan) + min_near;
                        let apex = pos - d * back;
                        let near = (back - min_near * 0.4).max(min_near);
                        let far = (radius + back).max(near + 0.1);
                        (apex, d, up, fov, near, far)
                    }
                    ShadowLightKind::Point { pos, radius }
                    | ShadowLightKind::Spot { pos, radius, .. } => {
                        let (d, up) = (face_dir, face_up);
                        let fov = cube_face_fov(cfg.normal_bias, inv_res);
                        let near = (radius * near_fraction).clamp(min_near, max_near);
                        let far = radius.max(near + 0.1);
                        (pos, d, up, fov, near, far)
                    }
                };

                let key = LocalShadowKey {
                    light_id: cand.key_id,
                    face: face as u8,
                    apex_bits: apex.to_array().map(f32::to_bits),
                    dir_bits: dir.to_array().map(f32::to_bits),
                    frustum_bits: [fov.to_bits(), near.to_bits(), far.to_bits()],
                };
                let matching = self.slot_cache[slot].filter(|prev| {
                    prev.key == key
                        && prev.budget == budget_u32
                        && prev.resolution == res
                        && prev.shadow_layers == shadow_layers
                        && prev.lod_texels_bits == lod_texels.to_bits()
                });
                let texel_per_m = 2.0 * (fov * 0.5).tan() * inv_res;
                let depth_bias_per_m = cfg.depth_bias_texels.max(0.0) * texel_per_m;
                let normal_bias_per_m = cfg.normal_bias.max(0.0) * texel_per_m;
                // Camera motion and receiver bias do not affect the depth layers, but for the
                // field of view in the key. Deformation, however, can bypass table updates.
                if matching.is_some_and(|prev| {
                    !prev.any_deformable
                        && prev.static_rev == static_rev
                        && table.id != 0
                        && prev.table_id == table.id
                        && prev.caster_version == table.caster_version
                }) {
                    let params = &mut self.uniform.slots[slot].params;
                    params[0] = depth_bias_per_m;
                    params[1] = normal_bias_per_m;
                    hits += 1;
                    continue;
                }

                let view_m = look_to_rh(apex, dir, up);
                let proj_m = reverse_z_perspective(fov, 1.0, near, far);
                let vp = proj_m * view_m;

                // SIMD frustum cull casters against this local shadow frustum.
                let planes = frustum_planes_from_vp(vp);
                simd::cull_boxes(&planes, table.boxes(), &mut self.cull_bits);

                // While nothing static changes in the scene, the digest of this map stays.
                let rested = matching.filter(|prev| {
                    prev.static_rev == static_rev && self.caster_hashes.marks[0] == 0
                });
                let mut static_digest = rested.map_or(0, |prev| prev.static_digest);
                let mut movable_digest = 0u64;
                let mut static_count = 0u32;
                let mut movable_count = 0u32;
                let mut any_deformable = false;
                let hashes = &mut self.caster_hashes;
                simd::for_each_bit(&self.cull_bits, |row| {
                    let kind = table.kind_of(row);
                    if !kind.cast_shadows || (kind.layers & shadow_layers) == 0 {
                        return;
                    }
                    // `static_rev` tracks Mesh rows, not expanded instances.
                    if row < table.base_mesh_rows && kind.static_caster && !kind.deformable {
                        static_count += 1;
                        if rested.is_none() {
                            static_digest = static_digest.wrapping_add(hashes.of(table, ids, row));
                        }
                    } else {
                        movable_count += 1;
                        if kind.deformable {
                            any_deformable = true;
                        }
                        movable_digest = fnv_mix(movable_digest, row as u64);
                        movable_digest = fnv_mix(movable_digest, kind.key.geometry as u64);
                        movable_digest = fnv_mix(movable_digest, kind.key.levels as u64);
                        movable_digest = fnv_mix(movable_digest, u64::from(kind.key.lod_bias));
                        // A cutout casts another shadow than the solid mesh.
                        #[cfg(feature = "advanced-lighting")]
                        {
                            let material = kind.key.material_id.map_or(u64::MAX, u64::from);
                            movable_digest = fnv_mix(movable_digest, material);
                        }
                        for v in &table.instances[row].rows {
                            for &f in v {
                                movable_digest = fnv_mix(movable_digest, u64::from(f.to_bits()));
                            }
                        }
                    }
                });

                // Dual-layer selection: static-only slots read layer `slot` directly;
                // slots with movables sample the merged layer `slot + budget`.
                let sample_layer = if movable_count == 0 {
                    slot as u32
                } else {
                    slot as u32 + budget_u32
                };
                self.uniform.slots[slot] = GpuLocalShadowSlot {
                    view_proj: vp.to_cols_array_2d(),
                    apex_inv_res: [apex.x, apex.y, apex.z, inv_res],
                    params: [
                        depth_bias_per_m,
                        normal_bias_per_m,
                        sample_layer as f32,
                        near * far / (far - near).max(1e-4),
                    ],
                };

                let next_cache = LocalShadowSlotCache {
                    key,
                    table_id: table.id,
                    caster_version: table.caster_version,
                    any_deformable,
                    budget: budget_u32,
                    resolution: res,
                    static_rev,
                    static_count,
                    static_digest,
                    movable_digest,
                    movable_count,
                    shadow_layers,
                    lod_texels_bits: lod_texels.to_bits(),
                    pose: None,
                };
                let static_hit = matching.is_some_and(|prev| {
                    prev.static_count == static_count && prev.static_digest == static_digest
                });
                let same_rows = matching.filter(|prev| {
                    static_hit
                        && prev.any_deformable == any_deformable
                        && prev.movable_count == movable_count
                        && prev.movable_digest == movable_digest
                });
                let full_hit = same_rows.is_some() && !any_deformable;
                let posed = same_rows.filter(|prev| {
                    any_deformable
                        && table.id != 0
                        && prev.table_id == table.id
                        && [table.caster_version, self.caster_hashes.unbroken]
                            .contains(&prev.caster_version)
                });
                self.pose_checks |= u32::from(posed.is_some()) << slot;
                self.slot_cache[slot] = Some(LocalShadowSlotCache {
                    pose: posed.and_then(|prev| prev.pose),
                    ..next_cache
                });

                let persp_err_per_m = texel_per_m * lod_texels;
                let push_persp = |list: &mut CasterList, row: usize| {
                    let kind = table.kind_of(row);
                    let error = if persp_err_per_m > 0.0 && kind.levels.len() > 1 {
                        let b = table.bounds(row);
                        let dist = (b.center.distance(apex) - b.half_size.length()).max(near);
                        persp_err_per_m * dist
                    } else {
                        0.0
                    };
                    let lod = ShadowLod {
                        receivers: None,
                        error,
                        penumbra: 0.0,
                        max_penumbra_error: 0.0,
                        width: 0.0,
                        clustered: false,
                    };
                    list.push_caster(kind, table, row, lod);
                };

                if full_hit {
                    hits += 1;
                } else {
                    if !static_hit {
                        let slist = &mut self.static_lists[slot];
                        slist.clear();
                        simd::for_each_bit(&self.cull_bits, |row| {
                            let kind = table.kind_of(row);
                            if kind.cast_shadows
                                && (kind.layers & shadow_layers) != 0
                                && row < table.base_mesh_rows
                                && kind.static_caster
                                && !kind.deformable
                            {
                                push_persp(slist, row);
                            }
                        });
                        slist.finalize();
                        self.static_dirty_mask |= 1u32 << slot;
                    }
                    if movable_count > 0 {
                        let mlist = &mut self.movable_lists[slot];
                        mlist.clear();
                        simd::for_each_bit(&self.cull_bits, |row| {
                            let kind = table.kind_of(row);
                            if kind.cast_shadows
                                && (kind.layers & shadow_layers) != 0
                                && (row >= table.base_mesh_rows
                                    || !kind.static_caster
                                    || kind.deformable)
                            {
                                push_persp(mlist, row);
                            }
                        });
                        mlist.finalize();
                        self.movable_dirty_mask |= 1u32 << slot;
                        if static_count > 0 {
                            self.copy_static_mask |= 1u32 << slot;
                        }
                    }
                    self.views[slot] = ShadowViewUniform {
                        clip: vp.to_cols_array_2d(),
                        origin: [0; 4],
                    };
                    self.dirty_mask |= 1u32 << slot;
                    renders += 1;
                }
            }
        }

        // Clear unused slot cache entries so evicted layers cleanly rebuild if reused later.
        for (s, used) in slot_used.iter().enumerate() {
            if !used {
                self.slot_cache[s] = None;
            }
        }

        self.level_lists(budget);
        self.unconfirmed = self.dirty_mask;
        self.active_count = max_slot_end as u32;
        let kept = max_slot_end > 0 || !self.resting.is_empty();
        self.allocated_budget = if kept { budget_u32 } else { 0 };
        self.allocated_resolution = res;
        self.uniform.counts = [self.active_count, res, 0, 0];
        telemetry.local_shadow_slots = (budget - remaining_budget) as u32;
        telemetry.local_shadow_renders = renders;
        telemetry.local_shadow_cache_hits = hits;
    }
}
