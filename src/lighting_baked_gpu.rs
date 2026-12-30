//! Baked light of a [`LightingPipeline`](super::LightingPipeline): the light by vertex and the
//! light maps on the GPU, and the records that lead the shaders to them.
//!
//! Buffers and the map array keep room for one more layer than is active. Changing to other
//! light writes into that room and creates nothing.
use super::{
    BakedLightSettings, LightingSettings, STAGE_HDR,
    baked::{BakedLightError, BakedScene, LevelLight, LitGroup, LitLevel},
    gpu::{BakedInputs, LitRenderer},
    gpu_baked::{GROUP, HEADER, LEVEL, MAPPED, NO_LIGHT, PAGED_SHIFT, header},
};
use crate::{
    asset::light::{AssetLight, MAX_ACTIVE_LAYERS},
    gpu::{BufferTooLarge, GeometryPool, RenderError, refused::Room, wgpu as w},
    store::KeyMap,
    texture::{Texture, TextureError, TextureLayout},
    view::{RenderList, lod},
};
use std::{
    collections::VecDeque,
    sync::{Arc, Weak},
};
use vela_shader::Retired;

#[path = "lighting_baked_fit.rs"]
pub mod fit;
#[path = "lighting_baked_pages.rs"]
pub mod pages;
#[path = "lighting_baked_planes.rs"]
pub mod planes;
pub use fit::BakedRefusal;
pub use pages::{PAGE, PagedLevel, PagesFull, PoolContent};
pub use planes::{HeldPlane, Plane, PlanePool};

/// Room for baked light on the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BakedLightOptions {
    /// Light maps that fit at the same time, over all groups. Read when the first is loaded.
    pub map_places: u32,
    /// Layers of light by vertex that fit besides the active ones before the buffer grows.
    pub spare_layers: u32,
}
impl Default for BakedLightOptions {
    fn default() -> Self {
        Self {
            map_places: MAX_ACTIVE_LAYERS as u32 + 1,
            spare_layers: 1,
        }
    }
}

/// Why a light map was not loaded.
#[derive(Debug)]
pub enum LightMapError {
    /// The asset has no such layer, or the layer has no map.
    Layer(u32),
    /// The size differs from [`crate::asset::light::LightMap::size`].
    Layout,
    /// It differs from the maps loaded before, with which it would share an array. See
    /// [`BakedLighting::unload_maps`].
    Array {
        loaded: MapShape,
        given: MapShape,
    },
    /// The device cannot filter this format.
    NotFilterable(w::TextureFormat),
    /// Every place holds a map that a group uses or a scene prepared ahead needs: raise
    /// [`BakedLightOptions::map_places`].
    Full,
    Texture(TextureError),
}
impl std::fmt::Display for LightMapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Layer(layer) => write!(f, "layer {layer} has no light map"),
            Self::Layout => write!(f, "light map has another size than its layer says"),
            Self::Array { loaded, given } => {
                write!(f, "light map of {given} cannot join those of {loaded}")
            }
            Self::NotFilterable(format) => write!(f, "{format:?} cannot be filtered here"),
            Self::Full => write!(f, "every place for a light map is in use"),
            Self::Texture(error) => write!(f, "light map: {error}"),
        }
    }
}
impl std::error::Error for LightMapError {}

/// What all maps of the array have in common.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MapShape {
    pub size: [u32; 2],
    pub format: w::TextureFormat,
    pub mip_count: u32,
    /// [`crate::asset::light::LightEncoding::is_square_root`]
    pub squared: bool,
}
impl std::fmt::Display for MapShape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let [width, height] = self.size;
        let (format, mips) = (self.format, self.mip_count);
        let encoding = if self.squared {
            "square root"
        } else {
            "linear"
        };
        write!(f, "{width}x{height} {format:?}, {mips} mips, {encoding}")
    }
}
impl From<TextureError> for LightMapError {
    fn from(error: TextureError) -> Self {
        Self::Texture(error)
    }
}

/// A light map in the array.
pub struct MapPlace {
    pub light: Arc<AssetLight>,
    /// One-based.
    pub layer: u32,
    /// A group of the last frame had this layer active.
    pub used: bool,
    /// Grows with every map loaded.
    pub age: u64,
}
impl MapPlace {
    pub fn holds(&self, light: &Arc<AssetLight>, layer: u32) -> bool {
        self.layer == layer && Arc::ptr_eq(&self.light, light)
    }
}

pub struct MapArray {
    pub texture: Texture,
    pub squared: bool,
    pub places: Vec<Option<MapPlace>>,
}
impl MapArray {
    pub fn shape(&self) -> MapShape {
        let raw = &self.texture.texture;
        MapShape {
            size: [raw.width(), raw.height()],
            format: raw.format(),
            mip_count: raw.mip_level_count(),
            squared: self.squared,
        }
    }

    pub fn place(&self, light: &Arc<AssetLight>, layer: u32) -> Option<usize> {
        let holds =
            |place: &Option<MapPlace>| place.as_ref().is_some_and(|p| p.holds(light, layer));
        self.places.iter().position(holds)
    }
}

/// What the records were last built from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuiltFrom {
    pub scene: u64,
    pub rows: usize,
    /// [`GeometryPool::vertex_moves`].
    pub vertices: u64,
    /// [`crate::streaming::PageLight::moves`].
    pub pages: u64,
}

/// Baked light of one pipeline. The scene says what is lit, see [`super::baked`].
#[derive(Default)]
pub struct BakedLighting {
    pub options: BakedLightOptions,
    pub planes: PlanePool,
    pub maps: Option<MapArray>,
    pub maps_version: u64,
    /// Mirror of the records on the GPU, see [`super::gpu_baked`].
    pub words: Vec<u32>,
    pub inputs: Option<BakedInputs>,
    pub built: Option<BuiltFrom>,
    /// Weights, maps and settings in the records.
    pub shown: Option<(u64, u64, BakedLightSettings)>,
    /// The last frame drew with the pipelines for baked light: it saw a surface that has some,
    /// or the others are not built yet.
    pub visible: bool,
    /// Levels drawn from pages, by geometry.
    pub paged: Vec<PagedLevel>,
    /// [`crate::streaming::PageLight::change_count`] that [`Self::words`] follow.
    pub pages_seen: u64,
    /// [`BakedScene::version`] that the pool knows the planes of.
    pub pages_scene: Option<u64>,
    /// Why the pages have no light now. Until there is room, objects drawn from pages take the
    /// live light, and frames are drawn as usual.
    pub pages_full: Option<PagesFull>,
    /// Objects drawn with live light because vertex-light / light-UV planes exceeded the buffer limit.
    pub planes_full: Option<BakedRefusal>,
    /// Objects drawn with live light because baked-light records exceeded the buffer limit.
    pub records_full: Option<BakedRefusal>,
    /// How often all records were written, how often only the groups, and how many groups of
    /// clusters got or lost their light in place.
    pub rebuilds: u64,
    pub group_writes: u64,
    pub page_writes: u64,
    /// Record buffers and map arrays since creation. See also [`PlanePool::buffers_created`].
    pub resources_created: u32,
    /// What takes the live light for want of room or of a map.
    pub live: Live,
    /// Takes record buffers and map arrays that are replaced or unloaded.
    pub retired: Retired,
}

impl BakedLighting {
    /// Destroy what is replaced or unloaded from now on by way of `retired`.
    pub fn free_replaced(&mut self, retired: &Retired) {
        self.retired = retired.clone();
        self.planes.retired = retired.clone();
    }

    /// Give the pipeline the map of `layer`, one-based, of `light`. `layout` describes one
    /// layer, `levels` its mips, the largest first. It takes a free place, or that of the
    /// oldest map that no group uses and no [`Pins`] keep; the array and the scene stay as
    /// they are.
    ///
    /// Load the map of a layer before the layer gets a weight. While it has none, the map may
    /// come later. With a weight and without the map, what the group lights by map is drawn with
    /// the live light, which is seen to change once the map is there.
    pub fn load_map(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        (light, layer): (&Arc<AssetLight>, u32),
        layout: TextureLayout,
        levels: &[impl AsRef<[u8]>],
    ) -> Result<(), LightMapError> {
        let map = (layer as usize)
            .checked_sub(1)
            .and_then(|i| light.layers.get(i)?.map.as_ref())
            .ok_or(LightMapError::Layer(layer))?;
        let squared = map.encoding.is_square_root();
        if [layout.size.width, layout.size.height] != [map.size; 2]
            || layout.size.depth_or_array_layers != 1
        {
            return Err(LightMapError::Layout);
        }
        let sampled = layout.format.sample_type(None, Some(device.features()));
        if sampled != Some(w::TextureSampleType::Float { filterable: true }) {
            return Err(LightMapError::NotFilterable(layout.format));
        }
        let maps = match &mut self.maps {
            Some(maps) => maps,
            maps => {
                let places = self.options.map_places.max(1);
                let mut size = layout.size;
                size.depth_or_array_layers = places;
                self.resources_created += 1;
                maps.insert(MapArray {
                    texture: Texture::allocate(device, TextureLayout { size, ..layout })?,
                    squared,
                    places: std::iter::repeat_with(|| None)
                        .take(places as usize)
                        .collect(),
                })
            }
        };
        let (loaded, given) = (
            maps.shape(),
            MapShape {
                size: [map.size; 2],
                format: layout.format,
                mip_count: layout.mip_count,
                squared,
            },
        );
        if loaded != given {
            return Err(LightMapError::Array { loaded, given });
        }
        let pins: Vec<_> = self.planes.pins.iter().filter_map(Weak::upgrade).collect();
        let pinned = |place: &MapPlace| {
            let holds = |(light, layer): &MapOf| place.holds(light, *layer);
            pins.iter().any(|pins| pins.maps().iter().any(holds))
        };
        let place = maps
            .place(light, layer)
            .or_else(|| maps.places.iter().position(Option::is_none))
            .or_else(|| {
                let unused = |(i, place): (usize, &Option<MapPlace>)| {
                    let place = place.as_ref().filter(|p| !p.used && !pinned(p));
                    place.map(|p| (p.age, i))
                };
                let oldest = maps.places.iter().enumerate().filter_map(unused).min();
                oldest.map(|(_, i)| i)
            })
            .ok_or(LightMapError::Full)?;
        maps.texture.write_layer(queue, place as u32, levels)?;
        self.maps_version += 1;
        maps.places[place] = Some(MapPlace {
            light: Arc::clone(light),
            layer,
            used: false,
            age: self.maps_version,
        });
        Ok(())
    }

    /// `new` took the place of `old` in the scene, which has gained or lost light. The maps of
    /// the layers that are the same in both are now those of `new` and need no second
    /// [`Self::load_map`].
    pub fn follow_light(&mut self, old: &Arc<AssetLight>, new: &Arc<AssetLight>) {
        let map = |light: &AssetLight, layer: u32| {
            let layer = (layer as usize).checked_sub(1)?;
            light.layers.get(layer)?.map.clone()
        };
        let places = self.maps.iter_mut().flat_map(|maps| &mut maps.places);
        for place in places.flatten() {
            if Arc::ptr_eq(&place.light, old) && map(old, place.layer) == map(new, place.layer) {
                place.light = Arc::clone(new);
            }
        }
        self.maps_version += 1;
    }

    /// Give up the light by vertex and the maps that no scene, no asset and no [`Pins`] have
    /// any longer. Happens by itself when the last of some pins is gone, and before more is
    /// prepared ahead.
    pub fn release_dead(&mut self) {
        if let Some(maps) = &mut self.maps {
            // A place holds the asset, and with it all its light by vertex.
            for i in 0..maps.places.len() {
                let Some(light) = maps.places[i].as_ref().map(|place| &place.light) else {
                    continue;
                };
                let own = maps.places.iter().flatten();
                let own = own.filter(|place| Arc::ptr_eq(&place.light, light));
                if own.count() == Arc::strong_count(light) {
                    maps.places[i] = None;
                }
            }
        }
        self.planes.release_dead();
    }

    /// Make the buffer of the light by vertex and the light UVs hold `bytes` and no more, for
    /// scenes whose size is known: four for every vertex and layer, and for the light UVs of
    /// one. What is there keeps its place.
    pub fn reserve_exact(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        bytes: u64,
    ) -> Result<(), BufferTooLarge> {
        self.planes
            .reserve_exact(device, queue, bytes.div_ceil(4))?;
        self.follow_buffer();
        Ok(())
    }

    /// Bind the buffer that took the place of a smaller one, with the same light in it.
    pub fn follow_buffer(&mut self) {
        if let (Some(inputs), Some(buffer)) = (&mut self.inputs, &self.planes.buffer)
            && inputs.vertices != *buffer
        {
            inputs.vertices = buffer.clone();
        }
    }

    /// Bring about `budget` bytes of `planes` to the GPU, a plane at least. Those that are
    /// there already cost nothing. Returns the bytes sent.
    pub fn send_ahead(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        planes: &mut VecDeque<Plane>,
        budget: u64,
    ) -> Result<u64, BufferTooLarge> {
        let (mut sent, mut placed) = (0, Vec::new());
        while sent < budget.max(1)
            && let Some(plane) = planes.pop_front()
        {
            if !self.planes.held.contains_key(&plane.key()) {
                sent += plane.words() * 4;
                placed.push(HeldPlane {
                    plane,
                    start: 0,
                    uses: 0,
                });
            }
        }
        if placed.is_empty() {
            return Ok(0);
        }
        if !self.planes.place(&mut placed) {
            // For the rest as well: the buffer grows once.
            let held = |plane: &&Plane| !self.planes.held.contains_key(&plane.key());
            let rest = planes.iter().filter(held).map(Plane::words).sum::<u64>();
            match self
                .planes
                .make_room(device, queue, rest + sent.div_ceil(4))
            {
                Ok(moved) => {
                    if moved {
                        self.built = None;
                    }
                    self.follow_buffer();
                    self.planes.place(&mut placed);
                }
                Err(error) => {
                    let again = placed.into_iter().rev().map(|held| held.plane);
                    again.for_each(|plane| planes.push_front(plane));
                    return Err(error);
                }
            }
        }
        self.planes.write(queue, placed);
        Ok(sent)
    }

    /// Forget all maps, to load others of another size or format.
    pub fn unload_maps(&mut self) {
        if let Some(maps) = self.maps.take() {
            self.retired.retire(&maps.texture.texture);
        }
        self.maps_version += 1;
    }

    /// Bring the records up to date and tell the renderer whether the frame needs them.
    /// Call it after the visible geometry is in `pool` and the screen has its size.
    pub fn prepare(
        &mut self,
        renderer: &mut LitRenderer,
        queue: &w::Queue,
        pool: &GeometryPool,
        (scene, view): (&BakedScene, &RenderList),
        settings: &LightingSettings,
    ) -> Result<(), RenderError> {
        self.visible = false;
        renderer.set_baked_frame(None);
        if (self.planes.pins.iter()).any(|pins| pins.strong_count() == 0) {
            self.release_dead();
            if self.live.is_short() {
                self.built = None;
            }
        }
        if scene.records.is_empty() {
            self.planes_full = None;
            self.records_full = None;
            return Ok(());
        }
        if !(settings.hdr.enabled && settings.stage_enabled(STAGE_HDR)) {
            return Err(BakedLightError::NeedsHdr.into());
        }
        let built = BuiltFrom {
            scene: scene.version,
            rows: view.table.len(),
            vertices: pool.vertex_moves,
            pages: pool.streamer.light.moves,
        };
        let shown = (scene.weights_version, self.maps_version, settings.baked);
        if (self.built != Some(built) || self.shown != Some(shown)) && self.await_maps(scene)
            || self.live.is_outdated(pool)
        {
            self.built = None;
        }
        if self.built != Some(built) || !self.follow_pages(queue, pool, scene) {
            self.rebuild(&renderer.device, queue, pool, scene, (built, shown))?;
        } else if self.shown != Some(shown) {
            self.show(scene, &settings.baked, built.rows);
            if let Some(inputs) = &self.inputs {
                let groups = HEADER + built.rows;
                let end = groups + scene.groups.len() * GROUP;
                let words = |range| bytemuck::cast_slice(&self.words[range]);
                queue.write_buffer(&inputs.records, 0, words(0..HEADER));
                queue.write_buffer(&inputs.records, groups as u64 * 4, words(groups..end));
            }
            self.group_writes += 1;
            self.shown = Some(shown);
        }
        if let Some(inputs) = &mut self.inputs {
            inputs.maps = self.maps.as_ref().map(|maps| maps.texture.view.clone());
        }
        let has_lit = self.words.len() >= HEADER + built.rows && {
            let rows = &self.words[HEADER..];
            let lit = |&row: &u32| rows[(row & lod::ROW_MASK) as usize] != 0;
            view.rows().iter().any(lit)
        };
        self.visible = self.inputs.is_some() && (has_lit || !renderer.draws_unbaked());
        renderer.set_baked_frame(self.inputs.as_ref().filter(|_| self.visible));
        Ok(())
    }

    /// Write all records.
    pub fn rebuild(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        pool: &GeometryPool,
        scene: &BakedScene,
        (built, shown): (BuiltFrom, (u64, u64, BakedLightSettings)),
    ) -> Result<(), RenderError> {
        self.built = None;
        self.build(device, queue, pool, scene, built.rows)?;
        self.show(scene, &shown.2, built.rows)?;
        self.upload(device, queue)?;
        self.rebuilds += 1;
        (self.built, self.shown) = (Some(built), Some(shown));
        Ok(())
    }

    /// The pool may have changed after [`Self::prepare`]: have the records of the frame follow.
    /// Without room for them the frame is drawn without baked light, and the next one reports it.
    pub fn follow_pool(
        &mut self,
        renderer: &mut LitRenderer,
        queue: &w::Queue,
        pool: &GeometryPool,
        scene: &BakedScene,
    ) {
        let (true, Some(was), Some(shown)) = (self.visible, self.built, self.shown) else {
            return;
        };
        let built = BuiltFrom {
            vertices: pool.vertex_moves,
            pages: pool.streamer.light.moves,
            ..was
        };
        if was.scene != scene.version || (was == built && self.follow_pages(queue, pool, scene)) {
            return;
        }
        let done = self.rebuild(&renderer.device, queue, pool, scene, (built, shown));
        self.visible = done.is_ok();
        if let Some(inputs) = &mut self.inputs {
            inputs.maps = self.maps.as_ref().map(|maps| maps.texture.view.clone());
        }
        renderer.set_baked_frame(self.inputs.as_ref().filter(|_| self.visible));
    }

    /// Lay out all words but those of [`Self::show`].
    pub fn build(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        pool: &GeometryPool,
        scene: &BakedScene,
        rows: usize,
    ) -> Result<(), BufferTooLarge> {
        self.planes_full = None;
        self.records_full = None;
        self.planes.begin();
        self.paged.clear();
        self.pages_seen = pool.streamer.light.change_count;
        let assets: KeyMap<_> = pool.streamer.assets.iter().map(|a| (a.key, a)).collect();
        // Refused in `prepare_pages`: the shader would take other words of a page for its light.
        let dark = |level: &LitLevel| level.paged && !pool.streamer.light.enabled;
        for level in scene.levels.iter().filter(|level| !dark(level)) {
            if level.whole(pool) {
                match &level.light {
                    LevelLight::Mapped { light_uvs, .. } => {
                        self.planes.require(Plane::LightUvs(Arc::clone(light_uvs)));
                    }
                    LevelLight::Vertices(planes) => planes.iter().flatten().for_each(|plane| {
                        let part = 0..level.vertices;
                        self.planes.require(Plane::Light(Arc::clone(plane), part));
                    }),
                }
            }
            if let Some(asset) = assets.get(&level.geometry).filter(|_| level.paged) {
                let pages = asset.groups.iter().enumerate();
                let pages = pages.filter(|(_, page)| page.resident);
                pages
                    .flat_map(|(gid, _)| level.page_planes(asset, gid))
                    .flatten()
                    .for_each(|plane| self.planes.require(plane));
            }
        }
        let places = scene.groups.iter().map(|g| g.active.layers().count()).max();
        let places = places.unwrap_or(0) as u64;
        let mut skip = match self.planes.commit(device, queue, places, &self.options) {
            Ok(()) => Vec::new(),
            Err(error) => self.fit_planes((device, queue), pool, scene, &assets, places, error),
        };

        let groups = HEADER + rows;
        let tables = scene.levels.iter().filter(|level| level.paged);
        let tables = tables.filter_map(|level| assets.get(&level.geometry));
        let tables = tables.map(|asset| asset.groups.len() * PAGE).sum::<usize>();
        let fixed = groups + scene.groups.len() * GROUP;
        let most = fixed + tables + (scene.records.len() + 2 * scene.levels.len()) * LEVEL;
        let limit = GeometryPool::storage_limit(device);
        if (most as u64) * 4 > limit {
            self.fit_records(pool, scene, &assets, &mut skip, (fixed, limit));
        }
        let mut words = std::mem::take(&mut self.words);
        words.clear();
        if (fixed as u64) * 4 > limit {
            self.words = words;
            return Ok(());
        }
        let reserve = most.min((limit / 4) as usize);
        words.reserve(reserve);
        words.resize(fixed, 0);
        for (idx, record) in scene.records.iter().enumerate() {
            if !skip.is_empty() && skip[idx] {
                continue;
            }
            let at = words.len();
            let levels = &scene.levels[record.levels.clone()];
            if levels.iter().any(dark) {
                continue;
            }
            // Interpolated places are stored in 16 bits: relative to what the levels cover.
            let rects = levels.iter().filter_map(|level| match level.light {
                LevelLight::Mapped { rect, .. } => Some(rect),
                LevelLight::Vertices(_) => None,
            });
            let union = rects.map(|rect| cover(rect, rect)).reduce(cover);
            let union = union.unwrap_or_default();
            words.extend([
                (groups + record.group * GROUP) as u32,
                0,
                record.texels_per_metre.to_bits(),
            ]);
            words.extend(union.map(f32::to_bits));
            let (mut whole, mut paged) = (0, 0);
            for level in levels {
                let slot = pool.slot(level.geometry);
                let Some(slot) = slot.filter(|slot| slot.index_count != 0) else {
                    continue;
                };
                whole += 1;
                words.extend([slot.base_vertex, slot.vertex_count]);
                match &level.light {
                    LevelLight::Mapped { light_uvs, rect } => {
                        words.push(self.start(Some(light_uvs.as_ptr() as usize)));
                        words.extend(within(*rect, union).map(f32::to_bits));
                    }
                    LevelLight::Vertices(planes) => {
                        let key = |plane: &Option<Arc<[u32]>>| {
                            plane.as_ref().map(|plane| plane.as_ptr() as usize)
                        };
                        words.extend(planes.each_ref().map(|plane| self.start(key(plane))));
                        words.push(0);
                    }
                }
            }
            for (i, level) in levels.iter().enumerate().filter(|(_, level)| level.paged) {
                let Some(asset) = assets.get(&level.geometry) else {
                    continue;
                };
                paged += 1;
                let table = words.len();
                words.extend([asset.residency_offset, asset.groups.len() as u32, 0]);
                let (rect, table) = match level.light {
                    LevelLight::Mapped { rect, .. } => (within(rect, union), None),
                    LevelLight::Vertices(_) => ([0.; 4], Some(table)),
                };
                words.extend(rect.map(f32::to_bits));
                self.paged.push(PagedLevel {
                    geometry: level.geometry,
                    level: record.levels.start + i,
                    table,
                });
            }
            let mapped = if record.mapped { MAPPED } else { 0 };
            words[at + 1] = whole | paged << PAGED_SHIFT | mapped;
            words[HEADER + record.rows.start..HEADER + record.rows.end].fill(at as u32);
        }
        self.words = words;
        self.build_tables(scene, &assets);
        Ok(())
    }

    /// Write the weights, places of maps and settings into [`Self::words`].
    pub fn show(
        &mut self,
        scene: &BakedScene,
        settings: &BakedLightSettings,
        rows: usize,
    ) -> Result<(), BakedLightError> {
        let fixed = HEADER + rows + scene.groups.len() * GROUP;
        if self.words.len() < fixed {
            return Ok(());
        }
        let squared = self.maps.as_ref().is_some_and(|maps| maps.squared);
        self.words[..HEADER].copy_from_slice(&header(squared, settings));
        if let Some(maps) = &mut self.maps {
            let places = maps.places.iter_mut().flatten();
            places.for_each(|place| place.used = false);
        }
        let (groups, _) = self.words[HEADER + rows..].as_chunks_mut::<GROUP>();
        for (words, group) in groups.iter_mut().zip(&scene.groups) {
            *words = group_words(group, self.maps.as_mut());
        }
    }

    pub fn upload(&mut self, device: &w::Device, queue: &w::Queue) -> Result<(), BufferTooLarge> {
        let planes = &mut self.planes;
        let vertices = planes.buffer.get_or_insert_with(|| {
            // Clusters lit by map alone have nothing in it, but it is bound with the records.
            planes.capacity = 4;
            planes.buffers_created += 1;
            GeometryPool::storage_buffer(device, "vela baked vertices", 4 * planes.capacity)
        });
        let bytes: &[u8] = bytemuck::cast_slice(&self.words);
        let required = bytes.len() as u64;
        let held = self.inputs.as_ref().map(|inputs| inputs.records.clone());
        let records = match held.filter(|held| held.size() >= required) {
            Some(held) => held,
            None => {
                let limit = GeometryPool::storage_limit(device);
                if required > limit {
                    return Err(BufferTooLarge { required, limit });
                }
                if let Some(old) = &self.inputs {
                    self.retired.retire(&old.records);
                }
                self.resources_created += 1;
                let size = required.next_power_of_two().min(limit);
                GeometryPool::storage_buffer(device, "vela baked records", size)
            }
        };
        queue.write_buffer(&records, 0, bytes);
        self.inputs = Some(BakedInputs {
            records,
            vertices: vertices.clone(),
            maps: None,
        });
        Ok(())
    }
}

/// The words of a group. Marks the maps it uses. A layer without its map is not read: either it
/// has no weight, or nothing is lit by the maps of the group, see [`Live::waiting`].
pub fn group_words(group: &LitGroup, maps: Option<&mut MapArray>) -> [u32; GROUP] {
    let mut words = [0; GROUP];
    let mut maps = maps.filter(|_| group.mapped);
    let mut count = 0;
    for (k, &(layer, weight)) in group.active.active.iter().enumerate() {
        if layer == 0 {
            continue;
        }
        count = k as u32 + 1;
        words[1 + k] = weight.to_bits();
        if !group.mapped {
            continue;
        }
        let place = maps.as_mut().and_then(|maps| {
            let place = maps.place(&group.light, layer)?;
            maps.places[place].as_mut()?.used = true;
            Some(place as u32)
        });
        let map = group.light.layers[layer as usize - 1].map.as_ref();
        let range = map.map_or(1., |map| map.encoding.range());
        words[5 + k] = place.unwrap_or(0);
        words[9 + k] = place.map_or(0, |_| (weight * range).to_bits());
    }
    words[0] = count | group.replaced.0 << 8;
    words
}

/// The smallest rectangle, as offset and scale, that holds both.
pub fn cover([ax, ay, aw, ah]: [f32; 4], [bx, by, bw, bh]: [f32; 4]) -> [f32; 4] {
    let low = [
        ax.min(ax + aw).min(bx).min(bx + bw),
        ay.min(ay + ah).min(by).min(by + bh),
    ];
    let high = [
        ax.max(ax + aw).max(bx).max(bx + bw),
        ay.max(ay + ah).max(by).max(by + bh),
    ];
    [low[0], low[1], high[0] - low[0], high[1] - low[1]]
}

/// `rect` in units of `outer`.
pub fn within([x, y, w, h]: [f32; 4], [ox, oy, ow, oh]: [f32; 4]) -> [f32; 4] {
    let (sx, sy) = (
        1. / ow.max(f32::MIN_POSITIVE),
        1. / oh.max(f32::MIN_POSITIVE),
    );
    [(x - ox) * sx, (y - oy) * sy, w * sx, h * sy]
}
