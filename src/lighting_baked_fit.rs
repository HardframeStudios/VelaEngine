//! Fitting baked-light planes and GPU records within the device storage-buffer limit.
//!
//! Only called when the full scene's baked light exceeds `max_storage_buffer_binding_size`.
//! Objects whose light does not fit are left to live light as a whole in scene order,
//! while earlier objects keep their baked light and the frame draws without error.

use super::{BakedLighting, LEVEL, PAGE, Plane};
use crate::{
    gpu::{BufferTooLarge, GeometryPool, wgpu as w},
    lighting::baked::{BakedScene, LevelLight, LitLevel, LitRecord},
    store::KeyMap,
    streaming::StreamedAsset,
};
use std::sync::Arc;

/// Baked-light entries left to live light because their GPU buffer hit the device limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BakedRefusal {
    /// How many scene objects were drawn with live light instead of baked light.
    pub skipped: usize,
    pub error: BufferTooLarge,
}

impl BakedLighting {
    /// Select whole objects whose vertex-light / light-UV planes fit into `PlanePool`,
    /// commit only those planes, and return a per-record skip mask.
    pub fn fit_planes(
        &mut self,
        (device, queue): (&w::Device, &w::Queue),
        pool: &GeometryPool,
        scene: &BakedScene,
        assets: &KeyMap<&StreamedAsset>,
        places: u64,
        error: BufferTooLarge,
    ) -> Vec<bool> {
        let limit_words = GeometryPool::storage_limit(device) / 4;
        let dark = |level: &LitLevel| level.paged && !pool.streamer.light.enabled;
        let mut skip = vec![false; scene.records.len()];
        let mut accepted: KeyMap<u64> = KeyMap::default();
        let mut accepted_words = 0u64;
        let mut skipped_objects = 0usize;
        let mut scratch: Vec<(usize, u64)> = Vec::new();

        let mut at = 0usize;
        while at < scene.records.len() {
            let end = object_group_end(scene, at);
            let group = &scene.records[at..end];
            if group
                .iter()
                .all(|rec| scene.levels[rec.levels.clone()].iter().any(dark))
            {
                at = end;
                continue;
            }
            scratch.clear();
            let mut added = 0u64;
            for rec in group {
                let levels = &scene.levels[rec.levels.clone()];
                if levels.iter().any(dark) {
                    continue;
                }
                for level in levels {
                    visit_level_planes(pool, assets, level, &mut |plane| {
                        let key = plane.key();
                        if !accepted.contains_key(&key) && !scratch.iter().any(|&(k, _)| k == key) {
                            let w = plane.words();
                            scratch.push((key, w));
                            added += w;
                        }
                    });
                }
            }
            if accepted_words + added <= limit_words {
                accepted_words += added;
                for &(key, w) in &scratch {
                    accepted.insert(key, w);
                }
            } else {
                skip[at..end].fill(true);
                skipped_objects += 1;
            }
            at = end;
        }

        self.planes.begin();
        for (idx, rec) in scene.records.iter().enumerate() {
            if skip[idx] {
                continue;
            }
            let levels = &scene.levels[rec.levels.clone()];
            if levels.iter().any(dark) {
                continue;
            }
            for level in levels {
                visit_level_planes(pool, assets, level, &mut |plane| {
                    self.planes.require(plane);
                });
            }
        }
        if accepted_words > 0 {
            if let Err(err) = self.planes.commit(device, queue, places, &self.options) {
                skip.fill(true);
                skipped_objects = count_objects(scene);
                self.planes.release_unused();
                self.inputs = None;
                self.planes_full = Some(BakedRefusal {
                    skipped: skipped_objects,
                    error: err,
                });
                return skip;
            }
        } else {
            self.planes.release_unused();
            self.inputs = None;
        }
        self.planes_full = Some(BakedRefusal {
            skipped: skipped_objects.max(1),
            error,
        });
        skip
    }

    /// Leave out whole objects in scene order when the baked-light records buffer would
    /// exceed `limit` bytes. Updates `skip` in place and sets [`Self::records_full`].
    pub fn fit_records(
        &mut self,
        pool: &GeometryPool,
        scene: &BakedScene,
        assets: &KeyMap<&StreamedAsset>,
        skip: &mut Vec<bool>,
        (fixed, limit): (usize, u64),
    ) {
        if skip.len() != scene.records.len() {
            skip.resize(scene.records.len(), false);
        }
        let dark = |level: &LitLevel| level.paged && !pool.streamer.light.enabled;
        let limit_words = limit / 4;
        if fixed as u64 > limit_words {
            skip.fill(true);
            let skipped = count_objects(scene).max(1);
            self.records_full = Some(BakedRefusal {
                skipped,
                error: BufferTooLarge {
                    required: fixed as u64 * 4,
                    limit,
                },
            });
            return;
        }
        let mut used = fixed;
        let mut all = fixed;
        let mut skipped_objects = 0usize;
        let mut at = 0usize;
        while at < scene.records.len() {
            let end = object_group_end(scene, at);
            let mut need = 0usize;
            for (i, rec) in scene.records[at..end].iter().enumerate() {
                if skip[at + i] || scene.levels[rec.levels.clone()].iter().any(dark) {
                    continue;
                }
                need += record_words(rec, pool, scene, assets);
            }
            all += need;
            if (used + need) as u64 <= limit_words {
                used += need;
            } else {
                skip[at..end].fill(true);
                skipped_objects += 1;
            }
            at = end;
        }
        if skipped_objects > 0 {
            self.records_full = Some(BakedRefusal {
                skipped: skipped_objects,
                error: BufferTooLarge {
                    required: all as u64 * 4,
                    limit,
                },
            });
        }
    }
}

/// Exclusive end index of the contiguous slice of records belonging to the same scene object.
pub fn object_group_end(scene: &BakedScene, start: usize) -> usize {
    if let Some(&obj) = scene.record_objects.get(start) {
        let mut end = start + 1;
        while scene.record_objects.get(end) == Some(&obj) {
            end += 1;
        }
        end
    } else {
        (start + 1).min(scene.records.len())
    }
}

pub fn count_objects(scene: &BakedScene) -> usize {
    let mut n = 0usize;
    let mut at = 0usize;
    while at < scene.records.len() {
        at = object_group_end(scene, at);
        n += 1;
    }
    n
}

/// Visit every plane that `level` needs in `PlanePool`, matching [`BakedLighting::build`].
pub fn visit_level_planes(
    pool: &GeometryPool,
    assets: &KeyMap<&StreamedAsset>,
    level: &LitLevel,
    visit: &mut impl FnMut(Plane),
) {
    if level.whole(pool) {
        match &level.light {
            LevelLight::Mapped { light_uvs, .. } => {
                visit(Plane::LightUvs(Arc::clone(light_uvs)));
            }
            LevelLight::Vertices(planes) => planes.iter().flatten().for_each(|plane| {
                let part = 0..level.vertices;
                visit(Plane::Light(Arc::clone(plane), part));
            }),
        }
    }
    if let Some(asset) = assets.get(&level.geometry).filter(|_| level.paged) {
        for (gid, page) in asset.groups.iter().enumerate() {
            if page.resident {
                for plane in level.page_planes(asset, gid).into_iter().flatten() {
                    visit(plane);
                }
            }
        }
    }
}

/// Exact number of `u32` words that `record` and its page tables occupy in [`BakedLighting::words`].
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
