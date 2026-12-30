//! What the shadow maps of the sun hold of every mesh row, followed row by row. A birth, a
//! death or a move costs what it touches, and drops only the pages that show it.
#[cfg(feature = "shadow-cache")]
use vela_lighting::cache::{ShadowCache, slice_overlaps_box};

use crate::{
    geometry::{Bounds, Mesh},
    lighting::extract::SceneLightingExtractor,
    scene::{Object, Scene},
    store::{Column, VACANT},
    view::InstanceTable,
};

/// Layers of the shadow cache.
pub const PAGES: usize = 4;
pub const ALL_PAGES: u8 = (1 << PAGES) - 1;
/// Longest pause of baking after repeated evictions, in `settle_thrash_cooldown`.
pub const MAX_BACKOFF: u32 = 8;
/// Holds the place of a row until it is read.
pub const UNREAD: Object = Object {
    scene: std::num::NonZeroU32::MIN,
    slot: Object::NO_SLOT,
    generation: 0,
};

/// What of a mesh decides the depth it leaves in a shadow map, except its pose. Two equal ones
/// cast the same shadow: edits of the shading alone are not seen here.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowCasterMeta {
    #[cfg(feature = "advanced-lighting")]
    pub material_id: Option<u32>,
    #[cfg(feature = "textures")]
    pub base_map: Option<u32>,
    pub bounds: [[u32; 3]; 2],
    pub geometry_key: usize,
    pub radius_bits: u32,
    pub layers: u32,
    pub lod_bias_bits: u32,
    pub static_caster: bool,
    pub cast_shadows: bool,
    pub deformable: bool,
    pub use_clusters: bool,
    pub double_sided: bool,
}

impl RowCasterMeta {
    /// LOD edits can move a caster into or out of a transition without
    /// replacing its finest geometry. Ignore shading-only material edits.
    pub fn from_mesh(mesh: &Mesh) -> Self {
        let geometry_key = mesh
            .lods()
            .fold(mesh.geometry.key(), |key, (error, level)| {
                key.rotate_left(11) ^ level.key().rotate_left(5) ^ error.to_bits() as usize
            });
        Self {
            #[cfg(feature = "advanced-lighting")]
            material_id: mesh.material_id,
            #[cfg(feature = "textures")]
            base_map: mesh.base_map,
            bounds: [mesh.bounds.center, mesh.bounds.half_size]
                .map(|v| v.to_array().map(f32::to_bits)),
            geometry_key,
            radius_bits: mesh.radius.to_bits(),
            layers: mesh.layers,
            lod_bias_bits: mesh.lod_bias.to_bits(),
            static_caster: Self::is_static(mesh),
            cast_shadows: mesh.cast_shadows,
            deformable: mesh.deformable(),
            use_clusters: mesh.use_clusters,
            double_sided: mesh.double_sided,
        }
    }

    /// Whether the mesh belongs to static pages whatever moves around it.
    pub fn is_static(mesh: &Mesh) -> bool {
        mesh.cast_shadows && mesh.static_caster && !mesh.deformable()
    }

    /// Whether the mesh casts and may move: a page holds it only while it rests.
    pub fn is_mover(&self) -> bool {
        self.cast_shadows && !self.static_caster
    }
}

#[inline]
pub fn bit(bits: &[u64], row: usize) -> bool {
    bits.get(row >> 6)
        .is_some_and(|word| word & (1u64 << (row & 63)) != 0)
}

#[inline]
pub fn set_bit(bits: &mut [u64], row: usize, on: bool) {
    if let Some(word) = bits.get_mut(row >> 6) {
        let mask = 1u64 << (row & 63);
        *word = if on { *word | mask } else { *word & !mask };
    }
}

/// Everything known of one row, to carry it to another when the column moves its object.
#[derive(Clone, Copy, Debug)]
pub struct CasterRow {
    pub id: Object,
    pub meta: RowCasterMeta,
    pub hash: u64,
    /// Pages that hold it, a bit each.
    pub baked: u8,
    /// Pages that do not account for it, a bit each.
    pub loose: u8,
    pub moved: bool,
    /// Extraction that saw it first.
    pub born: u32,
    pub fresh: bool,
    /// A full [`InstanceTable`] had no place for it.
    pub left_out: bool,
}

/// The rows drawn into each static page: [`SceneLightingExtractor::static_pages`] and
/// [`SceneLightingExtractor::settled_pages`].
pub struct PageRows<'a> {
    pub statics: &'a mut [Vec<u64>; PAGES],
    /// Casters that may move.
    pub settled: &'a mut [Vec<u64>; PAGES],
}

impl PageRows<'_> {
    /// Pages that hold a row, a bit each.
    pub fn of(&self, row: usize) -> u8 {
        (self.statics.iter().zip(&*self.settled).enumerate())
            .filter(|(_, (statics, settled))| bit(statics, row) || bit(settled, row))
            .fold(0, |mask, (c, _)| mask | 1 << c)
    }

    pub fn set(&mut self, row: usize, pages: u8, is_static: bool) {
        for (c, (statics, settled)) in self.statics.iter_mut().zip(&mut *self.settled).enumerate() {
            let held = pages & (1 << c) != 0;
            set_bit(statics, row, held && is_static);
            set_bit(settled, row, held && !is_static);
        }
    }
}

/// What [`CasterRows::follow`] found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Followed {
    /// A static caster came, went, moved or changed.
    pub statics: bool,
    /// Pages that show something that is no longer so, or lack a static caster.
    pub pages: u8,
    /// Those of `pages` that held a caster at rest which woke up.
    pub woken: u8,
}

/// The casters of a scene by mesh row, and which shadow page holds which.
#[derive(Default)]
pub struct CasterRows {
    pub ids: Vec<Object>,
    pub meta: Vec<RowCasterMeta>,
    /// Pose and shape of a static caster in one word, zero for the others.
    pub hashes: Vec<u64>,
    pub statics: Vec<u64>,
    /// Casters that may move.
    pub movers: Vec<u64>,
    /// Those of `movers` whose shape changes without a move.
    pub deformable: Vec<u64>,
    /// Movers that a page neither holds nor had outside of it when it was drawn: only these
    /// can belong into the layer drawn over it. Any other has not moved since.
    pub loose: [Vec<u64>; PAGES],
    /// Movers that moved since the last extraction.
    pub moved: Vec<u64>,
    /// Words of `moved` that may be non-zero.
    pub moved_words: std::ops::Range<usize>,
    /// Extraction that saw each row first.
    pub born: Vec<u32>,
    /// Movers that came into a scene already followed, and have not moved since.
    pub fresh: Vec<u64>,
    /// Rows for which the table of the last extraction had no place: nothing draws them.
    pub left_out: Vec<u64>,
    pub any_left_out: bool,
    /// Draws of fresh movers over each page since it was drawn, and what it took to draw it.
    pub owed: [u32; PAGES],
    pub price: [u32; PAGES],
    /// Pages that lost a fresh mover, a bit each: they were drawn again for it. More may go as
    /// fast as they came, so these pages leave the fresh ones out until they are `ripe`.
    pub wary: u8,
    /// Pages that are to take in the fresh movers as well, a bit each.
    pub ripe: u8,
    /// Extractions so far.
    pub frame: u32,
    /// Scratch: rows to look at, and what left its row.
    pub changed: Vec<u32>,
    pub lifted: Vec<CasterRow>,
    /// Scratch: one past the index in `lifted` by node slot.
    pub lifted_at: Vec<u32>,
}

impl CasterRows {
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn resize(&mut self, rows: usize, pages: &mut PageRows) {
        self.ids.resize(rows, UNREAD);
        self.meta.resize(rows, RowCasterMeta::default());
        self.hashes.resize(rows, 0);
        self.born.resize(rows, 0);
        let words = rows.div_ceil(64);
        for bits in [
            &mut self.statics,
            &mut self.movers,
            &mut self.deformable,
            &mut self.moved,
            &mut self.fresh,
            &mut self.left_out,
        ]
        .into_iter()
        .chain(&mut *pages.statics)
        .chain(&mut *pages.settled)
        .chain(&mut self.loose)
        {
            bits.resize(words, 0);
            // Rows that are gone must not speak for what comes to stand there.
            if let (Some(last), rows @ 1..) = (bits.last_mut(), rows & 63) {
                *last &= (1u64 << rows) - 1;
            }
        }
    }

    pub fn row(&self, row: usize, pages: &PageRows) -> CasterRow {
        CasterRow {
            id: self.ids[row],
            meta: self.meta[row],
            hash: self.hashes[row],
            baked: pages.of(row),
            loose: (0..PAGES).fold(0, |mask, c| mask | u8::from(bit(&self.loose[c], row)) << c),
            moved: bit(&self.moved, row),
            born: self.born[row],
            fresh: bit(&self.fresh, row),
            left_out: bit(&self.left_out, row),
        }
    }

    pub fn set_row(&mut self, row: usize, to: CasterRow, pages: &mut PageRows) {
        self.ids[row] = to.id;
        self.meta[row] = to.meta;
        self.hashes[row] = to.hash;
        self.born[row] = to.born;
        set_bit(&mut self.statics, row, to.meta.static_caster);
        set_bit(&mut self.movers, row, to.meta.is_mover());
        let deformable = to.meta.is_mover() && to.meta.deformable;
        set_bit(&mut self.deformable, row, deformable);
        set_bit(&mut self.moved, row, to.moved);
        set_bit(&mut self.fresh, row, to.fresh);
        set_bit(&mut self.left_out, row, to.left_out);
        if to.moved {
            self.widen_moved(row >> 6);
        }
        pages.set(row, to.baked, to.meta.static_caster);
        for (c, loose) in self.loose.iter_mut().enumerate() {
            set_bit(loose, row, to.loose & (1 << c) != 0);
        }
    }

    pub fn widen_moved(&mut self, word: usize) {
        self.moved_words = if self.moved_words.is_empty() {
            word..word + 1
        } else {
            self.moved_words.start.min(word)..self.moved_words.end.max(word + 1)
        };
    }

    /// Forget the moved rows once an extraction has used them: they rest from here on.
    pub fn clear_moved(&mut self) {
        let words = std::mem::take(&mut self.moved_words);
        if let Some(words) = self.moved.get_mut(words) {
            words.fill(0);
        }
        self.frame = self.frame.wrapping_add(1);
    }

    /// Read every row anew. Nothing of it is in a page.
    pub fn start(&mut self, scene: &Scene, meshes: Option<&Column<Mesh>>, pages: &mut PageRows) {
        self.clear_moved();
        self.resize(0, pages);
        let Some(meshes) = meshes else {
            return;
        };
        self.resize(meshes.ids.len(), pages);
        for (row, (&id, mesh)) in meshes.ids.iter().zip(&meshes.values).enumerate() {
            let mut new = self.newcomer(scene, id, RowCasterMeta::from_mesh(mesh));
            new.fresh = false;
            self.set_row(row, new, pages);
        }
    }

    pub fn newcomer(&self, scene: &Scene, id: Object, meta: RowCasterMeta) -> CasterRow {
        CasterRow {
            id,
            meta,
            hash: if meta.static_caster {
                pose_hash(scene, id)
            } else {
                0
            },
            baked: 0,
            loose: if meta.is_mover() { ALL_PAGES } else { 0 },
            moved: false,
            born: self.frame,
            fresh: meta.is_mover(),
            left_out: false,
        }
    }

    /// Catch up with a scene. `rows` lists every row whose object or mesh may have changed
    /// (see [`Column::rows_since`]) and `moved` the rows of the nodes that may have moved;
    /// without them everything is compared. `touches` tells which pages a box reaches.
    pub fn follow(
        &mut self,
        scene: &Scene,
        meshes: Option<&Column<Mesh>>,
        rows: Option<(&[u32], &[u32])>,
        moved: Option<impl Iterator<Item = u32>>,
        pages: &mut PageRows,
        touches: impl Fn(Bounds) -> u8,
    ) -> Followed {
        let mut found = Followed::default();
        let (ids, values) = meshes.map_or((&[][..], &[][..]), |m| (&m.ids[..], &m.values[..]));
        if rows.is_none_or(|(a, b)| !a.is_empty() || !b.is_empty()) || ids.len() != self.len() {
            found = self.follow_rows(scene, ids, values, rows, pages, &touches);
        }
        // Statics whose pose is another one now.
        let mut restless = |rows: &mut Self, row: usize| {
            let hash = pose_hash(scene, rows.ids[row]);
            if std::mem::replace(&mut rows.hashes[row], hash) != hash {
                found.statics = true;
                found.pages |= pages.of(row);
                if found.pages != ALL_PAGES {
                    found.pages |=
                        world_bounds(scene, rows.ids[row], &values[row]).map_or(0, &touches);
                }
            }
        };
        match moved {
            Some(moved) => {
                let (mut start, mut end) = (usize::MAX, 0);
                for row in moved {
                    let word = row as usize >> 6;
                    if let Some(bits) = self.moved.get_mut(word) {
                        *bits |= 1u64 << (row & 63);
                        (start, end) = (start.min(word), end.max(word + 1));
                    }
                }
                for word in start..end {
                    let mut statics = self.moved[word] & self.statics[word];
                    while statics != 0 {
                        restless(self, word * 64 + statics.trailing_zeros() as usize);
                        statics &= statics - 1;
                    }
                }
                if end != 0 {
                    self.widen_moved(start);
                    self.widen_moved(end - 1);
                    found.woken |= self.loosen(start..end, pages);
                }
            }
            // Without a complete change log we cannot certify the poses that a page holds.
            None => {
                for row in 0..self.len() {
                    if self.meta[row].static_caster {
                        restless(self, row);
                    }
                }
                self.moved.copy_from_slice(&self.movers);
                self.moved_words = 0..self.moved.len();
                found.pages |= self.loosen(0..self.moved.len(), pages);
            }
        }
        found.pages |= found.woken;
        found
    }

    /// Only the first `shown` rows have a place in the table. Who lost it is still on its pages,
    /// and who got one is on none.
    pub fn show(
        &mut self,
        scene: &Scene,
        values: &[Mesh],
        shown: usize,
        pages: &mut PageRows,
        touches: impl Fn(Bounds) -> u8,
    ) -> Followed {
        let mut found = Followed::default();
        let rows = self.len();
        if shown >= rows && !self.any_left_out {
            return found;
        }
        self.any_left_out = shown < rows;
        for word in 0..self.left_out.len() {
            let below = |end: usize| match end.saturating_sub(word * 64) {
                n @ 0..64 => (1u64 << n) - 1,
                _ => u64::MAX,
            };
            let left_out = below(rows) & !below(shown);
            let mut crossed = self.left_out[word] ^ left_out;
            while crossed != 0 {
                let row = word * 64 + crossed.trailing_zeros() as usize;
                crossed &= crossed - 1;
                let old = self.row(row, pages);
                let left_out = bit(&[left_out], row & 63);
                found.pages |= old.baked;
                if old.meta.static_caster {
                    found.statics = true;
                    if !left_out {
                        found.pages |=
                            world_bounds(scene, old.id, &values[row]).map_or(0, &touches);
                    }
                }
                let new = CasterRow {
                    baked: 0,
                    loose: if old.meta.is_mover() { ALL_PAGES } else { 0 },
                    left_out,
                    ..old
                };
                self.set_row(row, new, pages);
            }
        }
        found
    }

    /// Take the moved rows of some words off their pages. Returns the pages that held one.
    pub fn loosen(&mut self, words: std::ops::Range<usize>, pages: &mut PageRows) -> u8 {
        let mut woken = 0;
        for word in words.clone() {
            self.moved[word] &= self.movers[word];
            // Who is born is put in its place, which is no move.
            let mut fresh = self.moved[word] & self.fresh[word];
            while fresh != 0 {
                let row = word * 64 + fresh.trailing_zeros() as usize;
                set_bit(&mut self.fresh, row, self.born[row] == self.frame);
                fresh &= fresh - 1;
            }
        }
        let moved = &self.moved[words.clone()];
        for (c, (loose, settled)) in self.loose.iter_mut().zip(&mut *pages.settled).enumerate() {
            for (loose, moved) in loose[words.clone()].iter_mut().zip(moved) {
                *loose |= moved;
            }
            let mut held = 0;
            for (settled, moved) in
                (settled.get_mut(words.clone()).into_iter().flatten()).zip(moved)
            {
                held |= *settled & moved;
                *settled &= !moved;
            }
            woken |= u8::from(held != 0) << c;
        }
        woken
    }

    /// Note which rows were just drawn into page `c`. The movers that it left out are in
    /// [`Self::loose`] already.
    pub fn remember(&mut self, c: usize, drawn: &[u32], pages: &mut PageRows) {
        let words = self.statics.len();
        for page in [&mut pages.statics[c], &mut pages.settled[c]] {
            page.clear();
            page.resize(words, 0);
        }
        self.price[c] = drawn.len() as u32;
        self.owed[c] = 0;
        self.wary &= !(self.ripe & (1 << c));
        self.ripe &= !(1 << c);
        for &draw in drawn {
            let row = (draw & crate::view::lod::ROW_MASK) as usize;
            let page = if bit(&self.statics, row) {
                &mut pages.statics[c]
            } else {
                &mut pages.settled[c]
            };
            set_bit(page, row, true);
            set_bit(&mut self.loose[c], row, false);
        }
    }

    /// Count the fresh movers drawn over page `c`. True once that took more than to draw the
    /// page anew, which then holds them.
    pub fn owe(&mut self, c: usize, drawn: &[u32]) -> bool {
        let fresh = |draw: &&u32| bit(&self.fresh, (**draw & crate::view::lod::ROW_MASK) as usize);
        let fresh = drawn.iter().filter(fresh).count() as u32;
        self.owed[c] = self.owed[c].saturating_add(fresh);
        let ripe = fresh != 0 && self.owed[c] > self.price[c];
        self.ripe |= u8::from(ripe) << c;
        ripe
    }

    /// Births, deaths, edits and objects that changed rows. An object that only changed its
    /// row takes along what is known of it.
    pub fn follow_rows(
        &mut self,
        scene: &Scene,
        ids: &[Object],
        values: &[Mesh],
        listed: Option<(&[u32], &[u32])>,
        pages: &mut PageRows,
        touches: &impl Fn(Bounds) -> u8,
    ) -> Followed {
        let mut found = Followed::default();
        let (before, after) = (self.len(), ids.len());
        let mut changed = std::mem::take(&mut self.changed);
        changed.clear();
        if let Some((a, b)) = listed {
            // The last rows go without being listed.
            let gone = after as u32..before as u32;
            changed.extend(a.iter().chain(b).copied().chain(gone));
            changed.sort_unstable();
            changed.dedup();
        } else {
            changed.extend(0..before.max(after) as u32);
        }
        self.lifted.clear();
        changed.retain(|&row| {
            let row = row as usize;
            if row < before && ids.get(row) != Some(&self.ids[row]) {
                let old = self.row(row, pages);
                let slot = old.id.index();
                if self.lifted_at.len() <= slot {
                    self.lifted_at.resize(slot + 1, 0);
                }
                self.lifted.push(old);
                self.lifted_at[slot] = self.lifted.len() as u32;
            }
            row < after
        });
        self.resize(after, pages);
        let mut woken = 0;
        let mut left = |row: &CasterRow| {
            found.statics |= row.meta.static_caster;
            found.pages |= row.baked;
        };
        for &row in &changed {
            let row = row as usize;
            let (id, mesh) = (ids[row], &values[row]);
            let meta = RowCasterMeta::from_mesh(mesh);
            let old = if row < before && self.ids[row] == id {
                Some(self.row(row, pages))
            } else {
                let at = self.lifted_at.get(id.index()).copied().unwrap_or(0) as usize;
                at.checked_sub(1)
                    .and_then(|at| self.lifted.get_mut(at))
                    .filter(|old| old.id == id)
                    .map(|old| {
                        let found = *old;
                        // It is not gone.
                        old.baked = 0;
                        old.meta.static_caster = false;
                        found
                    })
            };
            let mut new = self.newcomer(scene, id, meta);
            if let Some(old) = old {
                if old.meta == meta {
                    self.set_row(row, old, pages);
                    continue;
                }
                left(&old);
                // An edit is like a move: more of them may follow.
                new.moved = meta.is_mover();
                new.born = old.born;
                new.fresh = false;
                if old.meta.is_mover() {
                    woken |= old.baked;
                }
            }
            self.set_row(row, new, pages);
            if meta.static_caster {
                left(&CasterRow {
                    baked: world_bounds(scene, id, mesh).map_or(0, touches),
                    ..new
                });
            }
        }
        for old in &self.lifted {
            self.lifted_at[old.id.index()] = 0;
            if old.fresh {
                self.wary |= old.baked;
            }
            left(old);
        }
        self.changed = changed;
        found.woken = woken;
        found
    }
}

/// Pose and visibility of a node in one word.
pub fn pose_hash(scene: &Scene, id: Object) -> u64 {
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    let mut mix = |v: u64| hash = (hash ^ v).wrapping_mul(0x0000_0100_0000_01B3);
    let visible = scene.graph.inherited.get(id.index()).copied().unwrap_or(0);
    mix(u64::from(visible));
    if let Some(world) = scene.slot_world(id) {
        for column in [
            world.matrix3.x_axis.to_array(),
            world.matrix3.y_axis.to_array(),
            world.matrix3.z_axis.to_array(),
            world.translation.to_array(),
        ] {
            for v in column {
                mix(u64::from(v.to_bits()));
            }
        }
    }
    hash
}

/// The box of a mesh in the world, as shadow passes cull it. `None` if nothing is drawn.
pub fn world_bounds(scene: &Scene, id: Object, mesh: &Mesh) -> Option<Bounds> {
    let bounds = mesh.bounds.transformed(*scene.slot_visible_world(id)?);
    bounds.center.is_finite().then_some(bounds)
}

/// The drawn pages that a box in the world reaches, a bit each.
#[cfg(feature = "shadow-cache")]
pub fn pages_around(cache: &ShadowCache, bounds: Bounds) -> u8 {
    (cache.entries.iter().enumerate())
        .filter(|(_, page)| page.static_valid)
        .filter(|(_, page)| slice_overlaps_box(&page.cached_slice, bounds.center, bounds.half_size))
        .fold(0, |mask, (c, _)| mask | 1 << c)
}

impl SceneLightingExtractor {
    /// True when cascade `cascade`'s static page currently holds non-static row `row`.
    #[inline]
    pub fn page_settled(&self, cascade: usize, row: usize) -> bool {
        (self.settled_pages.get(cascade)).is_some_and(|page| bit(page, row))
    }

    /// True when cascade `cascade`'s static page currently holds static row `row`.
    #[inline]
    pub fn page_has_static(&self, cascade: usize, row: usize) -> bool {
        (self.static_pages.get(cascade)).is_some_and(|page| bit(page, row))
    }

    /// Forget every resting non-static caster baked into a static page and rebuild those pages.
    /// The pages are invalidated directly: `static_revision` may already have been read
    /// by local shadows on this frame.
    pub fn drop_settled_shadows(&mut self) {
        for cascade in 0..PAGES {
            let mut held = 0;
            for (settled, loose) in self.settled_pages[cascade]
                .iter_mut()
                .zip(&mut self.casters.loose[cascade])
            {
                held |= *settled;
                *loose |= std::mem::take(settled);
            }
            if held != 0 {
                self.invalidate_static_page(cascade);
            }
        }
    }

    /// Mark one cached static cascade layer stale without disturbing unrelated layers.
    pub fn invalidate_static_page(&mut self, cascade: usize) {
        #[cfg(feature = "shadow-cache")]
        if let Some(entry) = self.shadow_cache.entries.get_mut(cascade) {
            entry.static_valid = false;
            entry.pending_valid = false;
            entry.composite_clean = false;
        }
        if let Some(page) = self.static_pages.get_mut(cascade) {
            page.fill(0);
        }
    }

    /// A page that loses resting casters again and again pauses baking them, longer each time.
    pub fn note_woken_page(&mut self, cascade: usize) {
        if self.settle_thrash_cooldown == 0 {
            return;
        }
        if self.settle_evict_window[cascade] > 0 {
            let mult = self.settle_backoff[cascade].clamp(1, MAX_BACKOFF);
            let span = self.settle_thrash_cooldown.saturating_mul(mult);
            self.settle_cooldown[cascade] = span;
            self.settle_backoff[cascade] = (mult * 2).min(MAX_BACKOFF);
            self.settle_evict_window[cascade] = span.saturating_add(self.settle_thrash_cooldown);
        } else {
            self.settle_evict_window[cascade] = self.settle_thrash_cooldown;
        }
    }

    /// Detect whether any `static_caster` mesh came, went, moved or changed its shadow. Costs
    /// what was touched since the last call. Material-only edits do not bump `static_revision`.
    pub fn refresh_static_revision(&mut self, scene: &Scene) -> u64 {
        self.refresh_static_revision_with_table(scene, None)
    }

    /// Like [`Self::refresh_static_revision`], reusing the rows that `table` already found
    /// moved on this frame.
    pub fn refresh_static_revision_with_table(
        &mut self,
        scene: &Scene,
        table: Option<&InstanceTable>,
    ) -> u64 {
        let meshes = scene.components.get::<Mesh>();
        let mesh_epoch = meshes.map_or(0, |m| m.epoch);
        let same_scene = self.initialized
            && self.last_scene_id == Some(scene.id)
            && self.last_origin_generation == scene.origin_generation;
        let same_graph = self.last_graph_epoch == scene.graph.epoch;
        if same_scene && same_graph && self.last_mesh_epoch == mesh_epoch {
            return self.static_revision;
        }
        let mut pages = PageRows {
            statics: &mut self.static_pages,
            settled: &mut self.settled_pages,
        };
        let found = if same_scene {
            let rows = meshes.map_or(Some((&[][..], &[][..])), |m| {
                m.rows_since(self.last_mesh_epoch)
            });
            let slots = if same_graph {
                Some([&[][..]; 4])
            } else {
                scene.graph.moved_since(self.last_graph_epoch)
            };
            // The table's delta is ours only when its last sync spans exactly the gap since
            // our last look, and only moves are in it if no mesh changed.
            let moved = table.filter(|t| {
                t.incremental_move_sync
                    && self.last_mesh_epoch == mesh_epoch
                    && t.is_current(scene)
                    && t.prev_graph_epoch == self.last_graph_epoch
            });
            #[cfg(feature = "shadow-cache")]
            let touches = |bounds: Bounds| pages_around(&self.shadow_cache, bounds);
            #[cfg(not(feature = "shadow-cache"))]
            let touches = |_: Bounds| 0;
            if let Some(table) = moved {
                let dirty = if table.refreshed > 0 {
                    &table.dirty[..]
                } else {
                    &[]
                };
                let moved = Some(dirty.iter().copied());
                (self.casters).follow(scene, meshes, rows, moved, &mut pages, touches)
            } else {
                let moved = slots.map(|slots| {
                    (slots.into_iter().flatten())
                        .filter_map(|&slot| meshes?.sparse.get(slot as usize).copied())
                        .filter(|&row| row != VACANT)
                });
                (self.casters).follow(scene, meshes, rows, moved, &mut pages, touches)
            }
        } else {
            self.casters.start(scene, meshes, &mut pages);
            Followed {
                statics: self.initialized,
                pages: ALL_PAGES,
                woken: 0,
            }
        };
        self.redraw(found);
        self.last_scene_id = Some(scene.id);
        self.last_graph_epoch = scene.graph.epoch;
        self.last_mesh_epoch = mesh_epoch;
        self.last_origin_generation = scene.origin_generation;
        self.initialized = true;
        self.static_revision
    }

    /// Keep the pages to what `table` draws: a full one leaves the last meshes out. Returns
    /// true if [`Self::static_revision`] changed.
    pub fn follow_table(&mut self, scene: &Scene, table: &InstanceTable) -> bool {
        let Some(meshes) = scene.components.get::<Mesh>() else {
            return false;
        };
        if meshes.ids.len() != self.casters.len() {
            return false;
        }
        #[cfg(feature = "shadow-cache")]
        let touches = |bounds: Bounds| pages_around(&self.shadow_cache, bounds);
        #[cfg(not(feature = "shadow-cache"))]
        let touches = |_: Bounds| 0;
        let mut pages = PageRows {
            statics: &mut self.static_pages,
            settled: &mut self.settled_pages,
        };
        let shown = table.base_mesh_rows;
        let found = (self.casters).show(scene, &meshes.values, shown, &mut pages, touches);
        self.redraw(found);
        found.statics
    }

    /// Mark the pages stale that no longer show what is there.
    pub fn redraw(&mut self, found: Followed) {
        for cascade in 0..PAGES {
            if found.pages & (1 << cascade) != 0 {
                self.invalidate_static_page(cascade);
            }
            if found.woken & (1 << cascade) != 0 {
                self.note_woken_page(cascade);
            }
        }
        if found.statics {
            let before = self.static_revision;
            self.static_revision = before.wrapping_add(1);
            // A page without any of the changed casters shows what it did.
            #[cfg(feature = "shadow-cache")]
            self.shadow_cache.advance_unaffected_revision(
                found.pages,
                before,
                self.static_revision,
            );
        }
    }
}
