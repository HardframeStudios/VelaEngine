//! Baked light of the pages of cluster hierarchies: it comes and goes with their groups.
use super::{BakedLighting, NO_LIGHT, Plane};
use crate::{
    asset::light::MAX_ACTIVE_LAYERS,
    gpu::{GeometryPool, wgpu as w},
    lighting::baked::{BakedScene, LevelLight, LitLevel},
    store::KeyMap,
    streaming::StreamedAsset,
};
use std::sync::Arc;

/// Words of a group in the table of a level.
pub const PAGE: usize = MAX_ACTIVE_LAYERS;

/// A level of a record that is drawn from pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagedLevel {
    pub geometry: usize,
    /// In [`BakedScene::levels`].
    pub level: usize,
    /// Its table in [`BakedLighting::words`]: [`PAGE`] words for every group. `None` when it
    /// is lit by map and the pages hold all it needs.
    pub table: Option<usize>,
}

impl LitLevel {
    /// Whether the light of the whole mesh is needed: always without a hierarchy, else once
    /// something, such as a transparent instance, has put the mesh into the pool. Never while
    /// the pool has no room for the mesh.
    pub fn whole(&self, pool: &GeometryPool) -> bool {
        (!self.paged && !pool.refused_meshes.map.contains_key(&self.geometry))
            || pool
                .slot(self.geometry)
                .is_some_and(|slot| slot.index_count != 0)
    }

    /// All light that the level needs on the GPU as `pool` is now: `asset` is its hierarchy
    /// there.
    pub fn for_planes(
        &self,
        pool: &GeometryPool,
        asset: Option<&StreamedAsset>,
        mut need: impl FnMut(Plane),
    ) {
        if self.whole(pool) {
            match &self.light {
                LevelLight::Mapped { light_uvs, .. } => {
                    need(Plane::LightUvs(Arc::clone(light_uvs)));
                }
                LevelLight::Vertices(planes) => planes.iter().flatten().for_each(|plane| {
                    need(Plane::Light(Arc::clone(plane), 0..self.vertices));
                }),
            }
        }
        if let Some(asset) = asset.filter(|_| self.paged) {
            let pages = asset.groups.iter().enumerate();
            pages
                .filter(|(_, page)| page.resident)
                .flat_map(|(gid, _)| self.page_planes(asset, gid))
                .flatten()
                .for_each(need);
        }
    }

    /// The light by vertex of group `gid` in each place.
    pub fn page_planes(
        &self,
        asset: &StreamedAsset,
        gid: usize,
    ) -> [Option<Plane>; MAX_ACTIVE_LAYERS] {
        let LevelLight::Vertices(planes) = &self.light else {
            return Default::default();
        };
        let part = asset.light_range(gid);
        let part = self.vertices + part.start..self.vertices + part.end;
        planes.each_ref().map(|plane| {
            let plane = plane.as_ref().filter(|plane| plane.len() >= part.end)?;
            Some(Plane::Light(Arc::clone(plane), part.clone()))
        })
    }
}

impl BakedLighting {
    /// Tell the pool what light its pages carry. Call it before geometry goes there, with
    /// the scene of the frame. Without a lit hierarchy the pool stays as it is. So it does when
    /// its pages with light have no room: [`Self::pages_full`].
    pub fn prepare_pages(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        pool: &mut GeometryPool,
        scene: &BakedScene,
    ) {
        let lit = scene.paged_levels != 0 || self.pages_scene.is_some();
        if !lit || self.pages_scene == Some(scene.version) {
            return;
        }
        if (self.pages_full).is_some_and(|(room, _)| room.holds(pool.room())) {
            return;
        }
        let mut planes = Vec::with_capacity(scene.paged_levels * MAX_ACTIVE_LAYERS);
        let mut counts = KeyMap::default();
        counts.reserve(scene.paged_levels);
        for level in scene.levels.iter().filter(|level| level.paged) {
            counts.insert(level.geometry, 0);
            if let LevelLight::Vertices(layers) = &level.light {
                let keyed = |plane: &Arc<[u32]>| (level.geometry, plane.as_ptr() as usize);
                planes.extend(layers.iter().flatten().map(keyed));
            }
        }
        planes.sort_unstable();
        planes.dedup();
        for (geometry, _) in planes {
            *counts.entry(geometry).or_default() += 1;
        }
        let full = pool.set_page_light(device, queue, counts).err();
        if full.is_none() {
            self.pages_scene = Some(scene.version);
        }
        if full.is_some() != self.pages_full.is_some() {
            self.built = None;
        }
        self.pages_full = full.map(|error| (pool.room(), error));
    }

    /// Give groups that came their light and take back that of groups that went. `false`
    /// when only a rebuild can do it.
    pub fn follow_pages(
        &mut self,
        queue: &w::Queue,
        pool: &GeometryPool,
        scene: &BakedScene,
    ) -> bool {
        let light = &pool.streamer.light;
        if self.pages_seen == light.change_count {
            return true;
        }
        let Some(new) = light.since(self.pages_seen) else {
            return false;
        };
        let mut changes = Vec::with_capacity(light.changes.len());
        changes.extend(new);
        changes.sort_unstable();
        changes.dedup();
        let Some(inputs) = &self.inputs else {
            return false;
        };
        let mut came = Vec::with_capacity(changes.len());
        let mut wrote = Vec::with_capacity(changes.len());
        for of_one in changes.chunk_by(|a, b| a.0 == b.0) {
            let key = of_one[0].0;
            let first = self.paged.partition_point(|level| level.geometry < key);
            let levels = self.paged[first..].iter();
            let levels = levels.take_while(|level| level.geometry == key);
            let tables = levels.filter_map(|level| Some((level.level, level.table?)));
            let Some(asset) = pool.streamer.assets.iter().find(|asset| asset.key == key) else {
                continue;
            };
            for (level, table) in tables {
                for &(_, gid) in of_one {
                    let gid = gid as usize;
                    let at = table + gid * PAGE;
                    let shown = self.words[at..at + PAGE].iter().any(|&w| w != NO_LIGHT);
                    if asset.groups[gid].resident == shown {
                        continue;
                    }
                    let planes = scene.levels[level].page_planes(asset, gid);
                    if shown {
                        let gone = planes.iter().flatten().map(Plane::key);
                        gone.for_each(|key| self.planes.release(key));
                        self.words[at..at + PAGE].fill(NO_LIGHT);
                        wrote.push(at);
                    } else {
                        came.push((at, planes));
                    }
                }
            }
        }
        for (_, planes) in &came {
            let planes = planes.iter().flatten().cloned();
            planes.for_each(|plane| self.planes.require(plane));
        }
        if !self.planes.commit_in_place(queue) {
            return false;
        }
        for (at, planes) in came {
            let starts = planes.map(|plane| self.start(plane.as_ref().map(Plane::key)));
            self.words[at..at + PAGE].copy_from_slice(&starts);
            wrote.push(at);
        }
        wrote.sort_unstable();
        for run in wrote.chunk_by(|a, b| a + PAGE == *b) {
            let words = &self.words[run[0]..run[0] + run.len() * PAGE];
            queue.write_buffer(
                &inputs.records,
                run[0] as u64 * 4,
                bytemuck::cast_slice(words),
            );
        }
        self.page_writes += wrote.len() as u64;
        self.pages_seen = light.change_count;
        true
    }

    /// Where a plane starts in [`super::BakedInputs::vertices`].
    pub fn start(&self, plane: Option<usize>) -> u32 {
        let start = plane.and_then(|key| self.planes.start(key));
        start.unwrap_or(NO_LIGHT)
    }

    /// Append the tables of [`Self::paged`] and lead their levels there.
    pub fn build_tables(&mut self, scene: &BakedScene, assets: &KeyMap<&StreamedAsset>) {
        let mut tables = std::mem::take(&mut self.paged);
        for paged in &mut tables {
            // Until here `table` is the place of the level itself.
            let Some(at) = paged.table.take() else {
                continue;
            };
            let level = &scene.levels[paged.level];
            let Some(asset) = assets.get(&level.geometry) else {
                continue;
            };
            let table = self.words.len();
            self.words[at + 2] = table as u32;
            for (gid, page) in asset.groups.iter().enumerate() {
                let planes = page.resident.then(|| level.page_planes(asset, gid));
                let planes = planes.unwrap_or_default();
                let starts = planes.map(|plane| self.start(plane.as_ref().map(Plane::key)));
                self.words.extend(starts);
            }
            paged.table = Some(table);
        }
        tables.sort_unstable_by_key(|level| (level.geometry, level.level));
        self.paged = tables;
    }
}
