//! Shadow-space LOD selection and caster batching. Opaque and masked draws
//! use separate batches so only transitions pay for fragment coverage.
use crate::{
    geometry::Geometry,
    store::KeyMap,
    view::{Batch, InstanceTable, kinds::MeshKind, lod},
};

#[derive(Clone, Copy)]
pub struct ShadowLod<'a> {
    pub receivers: Option<&'a vela_lighting::receivers::ReceiverFootprint>,
    pub error: f32,
    /// World error allowed per metre between a caster and the nearest surface
    /// it can shadow: a fraction of the penumbra the sun's disk spreads there.
    pub penumbra: f32,
    /// Bound of that allowance: the widest penumbra the layer's filter resolves.
    pub max_penumbra_error: f32,
    pub width: f32,
    pub clustered: bool,
}

/// Extracted shadow caster list for one cascade bucket (static, movable, or combined).
pub struct CasterList {
    /// Mesh rows of the casters, grouped by `batches`: whole instances first, clustered tail last.
    pub rows: Vec<u32>,
    pub batches: Vec<Batch>,
    pub groups: KeyMap<usize>,
    pub masked_groups: KeyMap<usize>,
    /// Draw rows with complementary coverage. Empty for single-cut lists.
    pub lod_rows: Vec<u32>,
    pub fading: u32,
    /// Scratch pairs (batch, encoded draw row) awaiting placement.
    pub visible: Vec<(usize, u32)>,
    /// Indices into `visible` that should be GPU cluster-culled in this cascade.
    pub partial: Vec<u32>,
    pub tails: Vec<u32>,
    /// Geometry key and batch of the previous push: skips the hash for runs of one geometry.
    pub last: (usize, bool, usize),
    pub triangles: u64,
}

impl Default for CasterList {
    fn default() -> Self {
        Self {
            rows: Vec::new(),
            batches: Vec::new(),
            groups: KeyMap::default(),
            masked_groups: KeyMap::default(),
            lod_rows: Vec::new(),
            fading: 0,
            visible: Vec::new(),
            partial: Vec::new(),
            tails: Vec::new(),
            last: (usize::MAX, false, 0),
            triangles: 0,
        }
    }
}

/// Capacity of every buffer of a [`CasterList`], in the order of its fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CasterRoom(pub [usize; 8]);

impl CasterRoom {
    /// Take the larger of each capacity. Returns whether one of them grew.
    pub fn grow(&mut self, other: Self) -> bool {
        let old = *self;
        for (room, other) in self.0.iter_mut().zip(other.0) {
            *room = other.max(*room);
        }
        *self != old
    }
}

impl CasterList {
    pub fn room(&self) -> CasterRoom {
        CasterRoom([
            self.rows.capacity(),
            self.batches.capacity(),
            self.groups.capacity(),
            self.masked_groups.capacity(),
            self.lod_rows.capacity(),
            self.visible.capacity(),
            self.partial.capacity(),
            self.tails.capacity(),
        ])
    }

    /// Allocate what is missing to hold as much as a list with this `room`.
    pub fn make_room(&mut self, CasterRoom(room): CasterRoom) {
        fn fit<T>(list: &mut Vec<T>, room: usize) {
            list.reserve_exact(room.saturating_sub(list.len()));
        }
        let [
            rows,
            batches,
            groups,
            masked,
            lod_rows,
            visible,
            partial,
            tails,
        ] = room;
        fit(&mut self.rows, rows);
        fit(&mut self.batches, batches);
        fit(&mut self.lod_rows, lod_rows);
        fit(&mut self.visible, visible);
        fit(&mut self.partial, partial);
        fit(&mut self.tails, tails);
        for (map, room) in [
            (&mut self.groups, groups),
            (&mut self.masked_groups, masked),
        ] {
            map.reserve(room.saturating_sub(map.len()));
        }
    }

    pub fn clear(&mut self) {
        self.rows.clear();
        self.batches.clear();
        self.groups.clear();
        self.masked_groups.clear();
        self.lod_rows.clear();
        self.fading = 0;
        self.visible.clear();
        self.partial.clear();
        self.tails.clear();
        self.last = (usize::MAX, false, 0);
        self.triangles = 0;
    }

    pub fn push(&mut self, geometry: &Geometry, mesh_row: usize, use_clusters: bool) {
        self.push_draw(geometry, mesh_row as u32, use_clusters);
    }

    pub fn caster_count(&self) -> u32 {
        self.rows.len() as u32 - self.fading
    }

    pub fn draw_rows(&self) -> &[u32] {
        if self.lod_rows.is_empty() {
            &self.rows
        } else {
            &self.lod_rows
        }
    }

    /// Add one caster row of `table`, whose kind is `kind`, at the level (or the
    /// two levels of a transition) that the world error of the cascade allows.
    #[inline]
    pub fn push_caster(
        &mut self,
        kind: &MeshKind,
        table: &InstanceTable,
        row: usize,
        lod: ShadowLod<'_>,
    ) {
        let Some(base) = kind.levels.first() else {
            return;
        };
        let mut error = lod.error;
        if let Some(volume) = lod.receivers {
            let b = table.bounds(row);
            let Some(separation) = volume.sweep(b.center, b.half_size) else {
                return;
            };
            // Detail finer than the blur of its own shadow cannot be seen.
            error = error.max((lod.penumbra * separation).min(lod.max_penumbra_error));
        }
        let clustered = lod.clustered && kind.use_clusters;
        let instance = &table.instances[row];
        let lods = &kind.levels[1..];
        let cut = if lods.is_empty() {
            lod::LodCut::single(0)
        } else {
            let budget = (error * kind.lod_bias) / table.lod_scale[row].max(1e-6);
            if lod.width == 0. {
                let rank = lods.iter().rposition(|l| l.error <= budget);
                lod::LodCut::single(rank.map_or(0, |i| i as u32 + 1))
            } else {
                lod::blend_cut(lods, budget, lod.width)
            }
        };
        let draws = lod::LodDraws {
            first: kind
                .levels
                .get(cut.first as usize)
                .map_or(&base.geometry, |l| &l.geometry),
            second: cut.second.and_then(|(rank, split)| {
                kind.levels.get(rank as usize).map(|l| (&l.geometry, split))
            }),
        };
        // Dense whole draws amortize a second, tighter test. Keep both
        // polarities whenever either cut can touch the scissor. Never crop
        // persistent pages or rely on source bounds for virtualized cuts.
        if let Some(volume) = lod.receivers
            && !kind.deformable // the source box need not contain the current pose
            && draws.first.indices().len() >= 3 * 512
            && draws.first.dag().is_none()
        {
            let overlaps = |g: &Geometry| {
                let b = g.bounds();
                volume.overlaps_raster(&instance.rows, b.center, b.half_size)
            };
            if !overlaps(draws.first)
                && draws
                    .second
                    .is_none_or(|(g, _)| g.dag().is_none() && !overlaps(g))
            {
                return;
            }
        }
        if let Some((coarse, split)) = draws.second {
            let fine_row = row as u32 | (u32::from(split) << lod::ROW_BITS);
            self.push_draw(draws.first, fine_row, clustered);
            self.push_draw(coarse, fine_row | (1 << 31), clustered);
            self.fading += 1;
        } else {
            self.push(draws.first, row, clustered);
        }
    }

    pub fn push_draw(&mut self, geometry: &Geometry, draw: u32, use_clusters: bool) {
        let masked = draw > lod::ROW_MASK;
        let key = geometry.key();
        let batch = if self.last.0 == key && self.last.1 == masked {
            self.last.2
        } else {
            let batches = &mut self.batches;
            let groups = if masked {
                &mut self.masked_groups
            } else {
                &mut self.groups
            };
            let batch = *groups.entry(key).or_insert_with(|| {
                batches.push(Batch {
                    geometry: geometry.clone(),
                    instances: 0..0,
                    clustered: 0,
                });
                batches.len() - 1
            });
            self.last = (key, masked, batch);
            batch
        };
        if use_clusters && geometry.clusters().is_some() {
            self.partial.push(self.visible.len() as u32);
            self.batches[batch].clustered += 1;
        }
        self.batches[batch].instances.end += 1;
        self.visible.push((batch, draw));
    }

    /// Group pushed rows by batch into `rows`, placing whole instances first and clustered tail last.
    pub fn finalize(&mut self) {
        let mut offset = 0u32;
        self.triangles = 0;
        self.tails.clear();
        self.tails.reserve(self.batches.len());
        for b in &mut self.batches {
            let count = b.instances.end;
            let whole = count - b.clustered;
            self.triangles += count as u64 * (b.geometry.indices().len() / 3) as u64;
            b.instances = offset..offset;
            self.tails.push(offset + whole);
            offset += count;
        }
        self.rows.resize(self.visible.len(), 0);
        if self.partial.is_empty() {
            for &(batch, row) in &self.visible {
                let dst = self.batches[batch].instances.end as usize;
                self.batches[batch].instances.end += 1;
                self.rows[dst] = row;
            }
        } else {
            let mut partial = 0usize;
            for (v, &(batch, row)) in self.visible.iter().enumerate() {
                let dst = if self.partial.get(partial) == Some(&(v as u32)) {
                    partial += 1;
                    let slot = self.tails[batch];
                    self.tails[batch] += 1;
                    slot as usize
                } else {
                    let end = &mut self.batches[batch].instances.end;
                    let slot = *end as usize;
                    *end += 1;
                    slot
                };
                self.rows[dst] = row;
            }
            for (b, &tail) in self.batches.iter_mut().zip(&self.tails) {
                b.instances.end = tail;
            }
        }
        if self.fading > 0 {
            std::mem::swap(&mut self.rows, &mut self.lod_rows);
            self.rows.clear();
            self.rows.reserve(self.lod_rows.len());
            self.rows
                .extend(self.lod_rows.iter().map(|draw| draw & lod::ROW_MASK));
        }
    }
}
