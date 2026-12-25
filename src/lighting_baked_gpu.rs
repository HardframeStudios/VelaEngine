//! Baked light of a [`LightingPipeline`](super::LightingPipeline): the light by vertex and the
//! light maps on the GPU, and the records that lead the shaders to them.
//!
//! Buffers and the map array keep room for one more layer than is active. Changing to other
//! light writes into that room and creates nothing.
use super::{
    BakedLightSettings, LightingSettings, STAGE_HDR,
    baked::{BakedLightError, BakedScene, LevelLight, LitGroup},
    gpu::{BakedInputs, LitRenderer},
    gpu_baked::{GROUP, HEADER, LEVEL, MAPPED, NO_LIGHT, header},
};
use crate::{
    asset::light::{AssetLight, MAX_ACTIVE_LAYERS},
    gpu::{BufferTooLarge, GeometryPool, RangeFreeList, RenderError, wgpu as w},
    store::KeyMap,
    texture::{Texture, TextureError, TextureLayout},
    view::{RenderList, lod},
};
use std::sync::Arc;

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

/// One word for every vertex of a geometry.
#[derive(Clone)]
pub enum Plane {
    LightUvs(Arc<[[u16; 2]]>),
    Light(Arc<[u32]>),
}
impl Plane {
    /// Unique while the plane is held.
    pub fn key(&self) -> usize {
        match self {
            Self::LightUvs(uvs) => uvs.as_ptr() as usize,
            Self::Light(light) => light.as_ptr() as usize,
        }
    }
    pub fn bytes(&self) -> &[u8] {
        match self {
            Self::LightUvs(uvs) => bytemuck::cast_slice(uvs),
            Self::Light(light) => bytemuck::cast_slice(light),
        }
    }
    pub fn words(&self) -> u64 {
        self.bytes().len() as u64 / 4
    }
}

pub struct HeldPlane {
    pub plane: Plane,
    pub start: u32,
    /// [`PlanePool::turn`] of its last use.
    pub used: u64,
}

/// Light UVs and light by vertex in one buffer. A plane that is not used any more stays
/// until its room is needed, so changing back is free.
#[derive(Default)]
pub struct PlanePool {
    pub buffer: Option<w::Buffer>,
    /// In words, as the lengths below.
    pub capacity: u64,
    pub len: u64,
    pub free: RangeFreeList,
    pub held: KeyMap<HeldPlane>,
    pub turn: u64,
    pub missing: Vec<Plane>,
    /// Since creation.
    pub written_bytes: u64,
    pub buffers_created: u32,
}

impl PlanePool {
    /// Start naming the planes that the scene uses now.
    pub fn begin(&mut self) {
        self.turn += 1;
        self.missing.clear();
    }

    pub fn require(&mut self, plane: Plane) {
        match self.held.get_mut(&plane.key()) {
            Some(held) => held.used = self.turn,
            None => self.missing.push(plane),
        }
    }

    pub fn start(&self, key: usize) -> Option<u32> {
        self.held.get(&key).map(|held| held.start)
    }

    /// Bring what is missing to the GPU. `places` says how many layers the light in use is
    /// made of, to size the spare room.
    pub fn commit(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        places: u64,
        options: &BakedLightOptions,
    ) -> Result<(), BufferTooLarge> {
        let mut missing = std::mem::take(&mut self.missing);
        missing.sort_unstable_by_key(Plane::key);
        missing.dedup_by_key(|plane| plane.key());
        let mut starts = Vec::with_capacity(missing.len());
        let fits = self.place(&missing, &mut starts) || {
            self.release_unused();
            self.place(&missing, &mut starts)
        };
        if !fits {
            // Pack everything in use, into a larger buffer if it has to be.
            missing.extend(self.held.drain().map(|(_, held)| held.plane));
            let (mut total, mut light) = (0, 0);
            for plane in &missing {
                total += plane.words();
                light += u64::from(matches!(plane, Plane::Light(_))) * plane.words();
            }
            self.free.clear();
            self.len = 0;
            let limit = GeometryPool::storage_limit(device) / 4;
            if total > limit {
                return Err(BufferTooLarge {
                    required: total * 4,
                    limit: limit * 4,
                });
            }
            let spare = light.div_ceil(places.max(1)) * u64::from(options.spare_layers);
            if total + spare > self.capacity || self.buffer.is_none() {
                let grown = self.capacity + self.capacity / 2;
                self.capacity = (total + spare).max(grown).clamp(4, limit.max(4));
                self.buffer = Some(GeometryPool::storage_buffer(
                    device,
                    "vela baked vertices",
                    self.capacity * 4,
                ));
                self.buffers_created += 1;
            }
            self.place(&missing, &mut starts);
        }
        self.write(queue, missing, &starts);
        Ok(())
    }

    /// Find room for all `planes` or for none.
    pub fn place(&mut self, planes: &[Plane], starts: &mut Vec<u32>) -> bool {
        starts.clear();
        for plane in planes {
            let words = plane.words();
            let (free, len) = (&mut self.free, &mut self.len);
            match GeometryPool::alloc_range(free, len, self.capacity, words) {
                Some(start) => starts.push(start as u32),
                None => {
                    for (plane, &start) in planes.iter().zip(&*starts) {
                        self.free.free(u64::from(start), plane.words());
                    }
                    self.free.trim_tail(&mut self.len);
                    return false;
                }
            }
        }
        self.buffer.is_some()
    }

    pub fn release_unused(&mut self) {
        let (turn, free) = (self.turn, &mut self.free);
        self.held.retain(|_, held| {
            let used = held.used == turn;
            if !used {
                free.free(u64::from(held.start), held.plane.words());
            }
            used
        });
        self.free.trim_tail(&mut self.len);
    }

    /// Neighbours in the buffer go up in one write.
    pub fn write(&mut self, queue: &w::Queue, planes: Vec<Plane>, starts: &[u32]) {
        let Some(buffer) = &self.buffer else { return };
        let mut placed = Vec::with_capacity(planes.len());
        placed.extend(starts.iter().copied().zip(planes));
        placed.sort_unstable_by_key(|(start, _)| *start);
        let end = |(start, plane): &(u32, Plane)| u64::from(*start) + plane.words();
        for run in placed.chunk_by(|a, b| end(a) == u64::from(b.0)) {
            let size = run.iter().map(|(_, plane)| plane.words() * 4).sum();
            let offset = u64::from(run[0].0) * 4;
            let Some(mut dst) = w::BufferSize::new(size)
                .and_then(|size| queue.write_buffer_with(buffer, offset, size))
            else {
                continue;
            };
            let mut at = 0;
            for (_, plane) in run {
                let bytes = plane.bytes();
                dst.slice(at..at + bytes.len()).copy_from_slice(bytes);
                at += bytes.len();
            }
            self.written_bytes += size;
        }
        for (start, plane) in placed {
            let used = self.turn;
            self.held
                .insert(plane.key(), HeldPlane { plane, start, used });
        }
    }
}

/// Why a light map was not loaded.
#[derive(Debug)]
pub enum LightMapError {
    /// The asset has no such layer, or the layer has no map.
    Layer(u32),
    /// The size differs from [`crate::asset::light::LightMap::size`], or format, size, mips or
    /// encoding from the maps loaded before.
    Layout,
    /// The device cannot filter this format.
    NotFilterable(w::TextureFormat),
    /// Every place holds a map that a group uses: raise [`BakedLightOptions::map_places`].
    Full,
    Texture(TextureError),
}
impl std::fmt::Display for LightMapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Layer(layer) => write!(f, "layer {layer} has no light map"),
            Self::Layout => write!(f, "light map differs in size, format, mips or encoding"),
            Self::NotFilterable(format) => write!(f, "{format:?} cannot be filtered here"),
            Self::Full => write!(f, "every place for a light map is in use"),
            Self::Texture(error) => write!(f, "light map: {error}"),
        }
    }
}
impl std::error::Error for LightMapError {}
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
    /// The last frame saw a surface with baked light.
    pub visible: bool,
    /// How often all records were written, and how often only the groups.
    pub rebuilds: u64,
    pub group_writes: u64,
    /// Record buffers and map arrays since creation. See also [`PlanePool::buffers_created`].
    pub resources_created: u32,
}

impl BakedLighting {
    /// Give the pipeline the map of `layer`, one-based, of `light`. `layout` describes one
    /// layer, `levels` its mips, the largest first. It takes a free place, or that of the
    /// oldest map no group uses; the array and the scene stay as they are.
    ///
    /// Before a layer gets a weight its map must be loaded. While it has none, the map may
    /// come later.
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
        let raw = &maps.texture.texture;
        if raw.format() != layout.format
            || raw.width() != layout.size.width
            || raw.mip_level_count() != layout.mip_count
            || maps.squared != squared
        {
            return Err(LightMapError::Layout);
        }
        let place = maps
            .place(light, layer)
            .or_else(|| maps.places.iter().position(Option::is_none))
            .or_else(|| {
                let unused = |(i, place): (usize, &Option<MapPlace>)| {
                    place.as_ref().filter(|p| !p.used).map(|p| (p.age, i))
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

    /// Forget all maps, to load others of another size or format.
    pub fn unload_maps(&mut self) {
        self.maps = None;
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
        if let Some(error) = scene.error {
            return Err(error.into());
        }
        if scene.records.is_empty() {
            return Ok(());
        }
        if !(settings.hdr.enabled && settings.stage_enabled(STAGE_HDR)) {
            return Err(BakedLightError::NeedsHdr.into());
        }
        let built = BuiltFrom {
            scene: scene.version,
            rows: view.table.len(),
            vertices: pool.vertex_moves,
        };
        let shown = (scene.weights_version, self.maps_version, settings.baked);
        if self.built != Some(built) {
            self.built = None;
            self.build(&renderer.device, queue, pool, scene, view.table.len())?;
            self.show(scene, &settings.baked, built.rows)?;
            self.upload(&renderer.device, queue)?;
            self.rebuilds += 1;
            (self.built, self.shown) = (Some(built), Some(shown));
        } else if self.shown != Some(shown) {
            self.show(scene, &settings.baked, built.rows)?;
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
        let rows = &self.words[HEADER..];
        let lit = |&row: &u32| rows[(row & lod::ROW_MASK) as usize] != 0;
        self.visible = view.rows().iter().any(lit);
        renderer.set_baked_frame(self.inputs.as_ref().filter(|_| self.visible));
        Ok(())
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
        self.planes.begin();
        for level in &scene.levels {
            match &level.light {
                LevelLight::Mapped { light_uvs, .. } => {
                    self.planes.require(Plane::LightUvs(Arc::clone(light_uvs)));
                }
                LevelLight::Vertices(planes) => planes
                    .iter()
                    .flatten()
                    .for_each(|plane| self.planes.require(Plane::Light(Arc::clone(plane)))),
            }
        }
        let places = scene.groups.iter().map(|g| g.active.layers().count()).max();
        let places = places.unwrap_or(0) as u64;
        self.planes.commit(device, queue, places, &self.options)?;

        let groups = HEADER + rows;
        let words = &mut self.words;
        words.clear();
        words.reserve(
            groups
                + scene.groups.len() * GROUP
                + (scene.records.len() + scene.levels.len()) * LEVEL,
        );
        words.resize(groups + scene.groups.len() * GROUP, 0);
        let start = |plane: Option<usize>| {
            let start = plane.and_then(|key| self.planes.start(key));
            start.unwrap_or(NO_LIGHT)
        };
        for record in &scene.records {
            let at = words.len();
            let levels = &scene.levels[record.levels.clone()];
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
            let mut resident = 0;
            for level in levels {
                let slot = pool.slot(level.geometry);
                let Some(slot) = slot.filter(|slot| slot.index_count != 0) else {
                    continue;
                };
                resident += 1;
                words.extend([slot.base_vertex, slot.vertex_count]);
                match &level.light {
                    LevelLight::Mapped { light_uvs, rect } => {
                        words.push(start(Some(light_uvs.as_ptr() as usize)));
                        words.extend(within(*rect, union).map(f32::to_bits));
                    }
                    LevelLight::Vertices(planes) => {
                        let key = |plane: &Option<Arc<[u32]>>| {
                            plane.as_ref().map(|plane| plane.as_ptr() as usize)
                        };
                        words.extend(planes.each_ref().map(|plane| start(key(plane))));
                        words.push(0);
                    }
                }
            }
            words[at + 1] = resident | if record.mapped { MAPPED } else { 0 };
            words[HEADER + record.rows.start..HEADER + record.rows.end].fill(at as u32);
        }
        Ok(())
    }

    /// Write the weights, places of maps and settings into [`Self::words`].
    pub fn show(
        &mut self,
        scene: &BakedScene,
        settings: &BakedLightSettings,
        rows: usize,
    ) -> Result<(), BakedLightError> {
        let squared = self.maps.as_ref().is_some_and(|maps| maps.squared);
        self.words[..HEADER].copy_from_slice(&header(squared, settings));
        if let Some(maps) = &mut self.maps {
            let places = maps.places.iter_mut().flatten();
            places.for_each(|place| place.used = false);
        }
        let (groups, _) = self.words[HEADER + rows..].as_chunks_mut::<GROUP>();
        for (words, group) in groups.iter_mut().zip(&scene.groups) {
            *words = group_words(group, self.maps.as_mut())?;
        }
        Ok(())
    }

    pub fn upload(&mut self, device: &w::Device, queue: &w::Queue) -> Result<(), BufferTooLarge> {
        let Some(vertices) = &self.planes.buffer else {
            return Ok(());
        };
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

/// The words of a group. Marks the maps it uses.
pub fn group_words(
    group: &LitGroup,
    maps: Option<&mut MapArray>,
) -> Result<[u32; GROUP], BakedLightError> {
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
        // Until its map is there, a layer without weight is not read.
        words[9 + k] = match place {
            Some(_) => (weight * range).to_bits(),
            None if weight == 0. => 0,
            None => {
                return Err(BakedLightError::Map {
                    group: group.object,
                    layer,
                });
            }
        };
    }
    words[0] = count | group.replaced.0 << 8;
    Ok(words)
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
