//! What is drawn with the live light although its baked light is right: it has no room on the
//! GPU, or its map is not loaded yet.
use super::{BakedLighting, LEVEL, MapArray, PAGE, Plane};
use crate::{
    gpu::GeometryPool,
    lighting::baked::{BakedLightError, BakedScene, LevelLight, LitGroup, LitLevel, LitRecord},
    store::KeyMap,
    streaming::StreamedAsset,
};
use std::{
    collections::HashSet,
    sync::{Arc, Weak},
};

/// The records without baked light, and why.
#[derive(Default)]
pub struct Live {
    /// Groups, by their place in [`BakedScene::groups`], with a map that is not loaded. Their
    /// surfaces lit by map wait for it.
    pub waiting: Vec<usize>,
    /// By [`BakedScene::records`].
    pub records: Vec<bool>,
    /// One entry for each missing map, and one for all light that has no room.
    pub why: Vec<BakedLightError>,
    pub told: HashSet<BakedLightError>,
    /// Geometries that were not on the GPU when the light of their records found no room.
    pub absent: Vec<usize>,
    /// Objects without room as [`Self::take`] has returned them.
    pub told_objects: usize,
}
impl Live {
    pub fn clear(&mut self) {
        self.waiting.clear();
        self.records.clear();
        self.why.clear();
        self.told.clear();
        self.absent.clear();
        self.told_objects = 0;
    }

    /// Whether some light has no room.
    pub fn is_short(&self) -> bool {
        let short = |why: &BakedLightError| matches!(why, BakedLightError::NoRoom { .. });
        self.why.iter().any(short)
    }

    /// So many more objects have no room. The size is that of the first buffer that is full.
    pub fn refuse(&mut self, more: usize, required: u64, limit: u64) {
        if more == 0 {
            return;
        }
        for why in &mut self.why {
            if let BakedLightError::NoRoom { objects, .. } = why {
                *objects += more;
                return;
            }
        }
        self.why.push(BakedLightError::NoRoom {
            objects: more,
            required,
            limit,
        });
    }

    /// Whether geometry has come to `pool` whose light goes before that of others now.
    pub fn is_outdated(&self, pool: &GeometryPool) -> bool {
        self.absent.iter().any(|&key| pool.slot(key).is_some())
    }

    /// What no earlier call has returned. A map is told anew after it was there; light without
    /// room when more objects lose theirs.
    pub fn take(&mut self) -> impl Iterator<Item = BakedLightError> + '_ {
        let (told, told_objects) = (&mut self.told, &mut self.told_objects);
        self.why.iter().copied().filter(move |why| match why {
            BakedLightError::NoRoom { objects, .. } => {
                let more = *objects > *told_objects;
                *told_objects = (*objects).max(*told_objects);
                more
            }
            _ => told.insert(*why),
        })
    }
}

/// The layers of `group` that have a weight and no map in `maps`.
pub fn missing_maps<'a>(
    group: &'a LitGroup,
    maps: Option<&'a MapArray>,
) -> impl Iterator<Item = u32> + 'a {
    let there = move |layer| maps.is_some_and(|maps| maps.place(&group.light, layer).is_some());
    let layers = group.active.layers().filter(|_| group.mapped);
    layers.filter_map(move |(layer, weight)| (weight != 0. && !there(layer)).then_some(layer))
}

impl BakedLighting {
    /// Find the maps that are missing now. `true` when other groups wait than before, so that
    /// the records change.
    pub fn await_maps(&mut self, scene: &BakedScene) -> bool {
        let live = &mut self.live;
        let before = std::mem::take(&mut live.waiting);
        (live.why).retain(|why| !matches!(why, BakedLightError::Map { .. }));
        let mut maps: Vec<(*const _, u32)> = Vec::new();
        for (at, group) in scene.groups.iter().enumerate() {
            let light = Arc::as_ptr(&group.light);
            for layer in missing_maps(group, self.maps.as_ref()) {
                if live.waiting.last() != Some(&at) {
                    live.waiting.push(at);
                }
                if !maps.contains(&(light, layer)) {
                    maps.push((light, layer));
                    let group = group.object;
                    live.why.push(BakedLightError::Map { group, layer });
                }
            }
        }
        let why = &live.why;
        live.told.retain(|told| why.contains(told));
        live.waiting != before
    }

    /// Begin [`Live::records`] with the surfaces that wait for a map, and those drawn from
    /// pages while the pages have no room for light.
    pub fn begin_live(&mut self, scene: &BakedScene) {
        let live = &mut self.live;
        (live.why).retain(|why| !matches!(why, BakedLightError::NoRoom { .. }));
        live.records.clear();
        live.absent.clear();
        let waits = |record: &LitRecord| record.mapped && live.waiting.contains(&record.group);
        live.records.extend(scene.records.iter().map(waits));
        let Some((_, full)) = self.pages_full else {
            return;
        };
        let (mut objects, mut last) = (0, None);
        for (record, live) in scene.records.iter().zip(&mut live.records) {
            let mut levels = scene.levels[record.levels.clone()].iter();
            if !*live && levels.any(|level| level.paged) {
                *live = true;
                objects += usize::from(last.replace(record.object) != Some(record.object));
            }
        }
        live.refuse(objects, full.required, full.limit);
    }

    /// Name the light of all records that have some.
    pub fn require_planes(
        &mut self,
        pool: &GeometryPool,
        scene: &BakedScene,
        assets: &KeyMap<&StreamedAsset>,
    ) {
        self.planes.begin();
        for (record, _) in lit(scene, &self.live.records) {
            for level in &scene.levels[record.levels.clone()] {
                let asset = assets.get(&level.geometry).copied();
                level.for_planes(pool, asset, |plane| self.planes.require(plane));
            }
        }
    }

    /// The light does not fit into `limit` bytes. Go through the records in the order of the
    /// scene, those first whose geometry is on the GPU already, and leave out each whose light
    /// has no room beside that of those before. Light of [`super::Pins`] keeps its place.
    pub fn leave_out(
        &mut self,
        pool: &GeometryPool,
        scene: &BakedScene,
        assets: &KeyMap<&StreamedAsset>,
        limit: u64,
    ) {
        let pins: Vec<_> = self.planes.pins.iter().filter_map(Weak::upgrade).collect();
        let mut taken = KeyMap::<()>::default();
        let mut words = 0;
        for pins in &pins {
            for (&key, plane) in pins.planes().iter() {
                if self.planes.held.contains_key(&key) && taken.insert(key, ()).is_none() {
                    words += plane.words();
                }
            }
        }
        let mut own = Vec::<Plane>::new();
        // All that the scene asks for, each plane once.
        let (mut all, mut asked) = (words, taken.clone());
        let mut left = Vec::new();
        let (mut objects, mut first) = (0, None);
        let there = |record: &LitRecord| {
            let mut levels = scene.levels[record.levels.clone()].iter();
            levels.any(|level| pool.slot(level.geometry).is_some())
        };
        let (present, absent): (Vec<_>, Vec<_>) =
            lit(scene, &self.live.records).partition(|(record, _)| there(record));
        let shown = present.len();
        for (turn, (record, at)) in present.into_iter().chain(absent).enumerate() {
            own.clear();
            for level in &scene.levels[record.levels.clone()] {
                let asset = assets.get(&level.geometry).copied();
                level.for_planes(pool, asset, |plane| {
                    if !taken.contains_key(&plane.key()) {
                        own.push(plane);
                    }
                });
            }
            own.sort_unstable_by_key(Plane::key);
            own.dedup_by_key(|plane| plane.key());
            let need = own.iter().map(Plane::words).sum::<u64>();
            for plane in &own {
                if asked.insert(plane.key(), ()).is_none() {
                    all += plane.words();
                }
            }
            if words + need <= limit / 4 {
                words += need;
                taken.extend(own.iter().map(|plane| (plane.key(), ())));
                continue;
            }
            left.push(at);
            if turn >= shown {
                let levels = &scene.levels[record.levels.clone()];
                self.live
                    .absent
                    .extend(levels.iter().map(|level| level.geometry));
            }
            if first.replace(record.object) != Some(record.object) {
                objects += 1;
            }
        }
        for at in left {
            self.live.records[at] = true;
        }
        self.live.refuse(objects, all * 4, limit);
    }

    /// The records may not fit into `limit` bytes beside `fixed` words. Go through the objects
    /// in the order of the scene and leave out each whose records have no room.
    pub fn leave_out_records(
        &mut self,
        pool: &GeometryPool,
        scene: &BakedScene,
        assets: &KeyMap<&StreamedAsset>,
        (fixed, limit): (usize, u64),
    ) {
        let (mut words, mut all, mut objects) = (fixed, fixed, 0);
        let mut at = 0;
        for records in scene.records.chunk_by(|a, b| a.object == b.object) {
            let live = &mut self.live.records[at..at + records.len()];
            at += records.len();
            let lit = records.iter().zip(&*live).filter(|(_, live)| !**live);
            let need = lit
                .map(|(record, _)| record_words(record, pool, scene, assets))
                .sum::<usize>();
            all += need;
            if (words + need) as u64 <= limit / 4 {
                words += need;
            } else {
                live.fill(true);
                objects += 1;
            }
        }
        self.live.refuse(objects, all as u64 * 4, limit);
    }
}

/// Words of one record and its tables, as [`BakedLighting::build`] writes them.
pub fn record_words(
    record: &LitRecord,
    pool: &GeometryPool,
    scene: &BakedScene,
    assets: &KeyMap<&StreamedAsset>,
) -> usize {
    let level_words = |level: &LitLevel| {
        let whole = pool
            .slot(level.geometry)
            .is_some_and(|s| s.index_count != 0);
        let asset = assets.get(&level.geometry).filter(|_| level.paged);
        let table = asset.map_or(0, |asset| match level.light {
            LevelLight::Mapped { .. } => 0,
            LevelLight::Vertices(_) => asset.groups.len() * PAGE,
        });
        (usize::from(whole) + usize::from(asset.is_some())) * LEVEL + table
    };
    let levels = &scene.levels[record.levels.clone()];
    LEVEL + levels.iter().map(level_words).sum::<usize>()
}

/// The records that are not left to the live light, with their places.
pub fn lit<'a>(
    scene: &'a BakedScene,
    live: &'a [bool],
) -> impl Iterator<Item = (&'a LitRecord, usize)> {
    let records = scene.records.iter().zip(live).enumerate();
    records.filter_map(|(at, (record, live))| (!live).then_some((record, at)))
}
