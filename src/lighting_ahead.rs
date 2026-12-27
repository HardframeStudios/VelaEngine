//! Bring a scene to the GPU in portions while another one is drawn, so that the first frame of
//! it does not have to.
use super::{LightingPipeline, RenderError};
#[cfg(feature = "baked-light")]
use super::{
    baked::{BakedGroup, BakedLight, BakedLightError, LevelLight, LitGroup, LitLevel},
    baked_gpu::{HeldPlane, MapOf, Pins, Plane},
};
#[cfg(feature = "baked-light")]
use crate::{
    asset::light::{LightGroup, MAX_ACTIVE_LAYERS},
    scene::Object,
};
use crate::{
    geometry::{Geometry, Mesh},
    gpu::{GeometryPool, PoolReserve, lock_scene, wgpu as w},
    scene::Scene,
    store::KeyMap,
    three::InstancedMesh,
};
use std::collections::VecDeque;
#[cfg(feature = "baked-light")]
use std::{collections::HashSet, sync::Arc};

/// What [`LightingPipeline::prepare_ahead`] did, and what is left for the next calls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Progress {
    pub sent_bytes: u64,
    /// At most: what turns out to be there already is not sent. Zero once the scene is ready.
    pub left_bytes: u64,
}
impl Progress {
    pub fn is_done(self) -> bool {
        self.left_bytes == 0
    }
}

/// A geometry of the scene that may not be on the GPU yet.
#[derive(Clone)]
pub struct AheadGeometry {
    pub geometry: Geometry,
    /// Drawn by clusters where the device can.
    pub clustered: bool,
    /// `Mesh::base_map` of the meshes with it that have no material and ask for clusters.
    #[cfg(feature = "advanced-lighting")]
    pub base_maps: Vec<Option<u32>>,
    /// Materials of the meshes with it: one that blends draws the whole mesh.
    pub materials: Vec<u32>,
    pub bytes: u64,
}
impl AheadGeometry {
    /// Whether the pages of its hierarchy are drawn, and whether the whole mesh is.
    pub fn parts(&self, pipe: &LightingPipeline) -> [bool; 2] {
        let paged =
            self.clustered && self.geometry.dag().is_some() && pipe.renderer.supports_gpu_cull;
        #[cfg(feature = "advanced-lighting")]
        let [paged, whole] = pipe.drawn_as(self).map(|part| paged && part);
        #[cfg(not(feature = "advanced-lighting"))]
        let whole = false;
        [paged, !paged || whole || pipe.blends(&self.materials)]
    }

    /// Which of [`Self::parts`] the pool lacks.
    pub fn missing(&self, pipe: &LightingPipeline, pool: &GeometryPool) -> [bool; 2] {
        let slot = pool.slot(self.geometry.key());
        let [paged, whole] = self.parts(pipe);
        [
            paged && slot.is_none_or(|slot| slot.dag_group_count == 0),
            whole && slot.is_none_or(|slot| slot.index_count == 0),
        ]
    }

    /// What it still takes in the pool. Under a streaming budget only the coarsest pages of a
    /// hierarchy come ahead.
    pub fn need(&self, pipe: &LightingPipeline, pool: &GeometryPool) -> PoolReserve {
        let [paged, whole] = self.missing(pipe, pool);
        let mut need = room(&self.geometry, [false, whole]);
        #[cfg(feature = "virtual-geometry")]
        if let Some(dag) = self.geometry.dag().filter(|_| paged) {
            let [clusters, verts, tris] = pool.initial_payload(dag);
            need.clusters += clusters;
            need.cluster_verts += verts;
            need.cluster_tris += tris;
        }
        need
    }
}

/// A scene, or a part of one, on its way to the GPU: geometry with all levels of detail, light
/// by vertex and light UVs. See [`LightingPipeline::prepare_ahead`].
///
/// While it is alive its light keeps its place on the GPU, also once everything is there and
/// while other scenes are drawn. Without it the light of a scene that is not drawn stays only
/// until its room is needed. Geometry stays as long as the application has it.
#[derive(Default)]
pub struct SceneAhead {
    pub geometries: VecDeque<AheadGeometry>,
    /// Prepare every layer of the light and not only those active in their [`BakedGroup`].
    /// Set it before [`Self::follow`].
    #[cfg(feature = "baked-light")]
    pub all_layers: bool,
    /// What of the light still has to be looked up once the geometry has its place.
    #[cfg(feature = "baked-light")]
    pub levels: Vec<LitLevel>,
    #[cfg(feature = "baked-light")]
    pub planes: VecDeque<Plane>,
    #[cfg(feature = "baked-light")]
    pub pins: Arc<Pins>,
    /// Mistakes in the baked light of the scene, known before it is drawn. The objects they are
    /// about are drawn with the live light, so no baked light is sent for them.
    #[cfg(feature = "baked-light")]
    pub wrong: Vec<BakedLightError>,
    /// The groups whose active layers need maps, with the light and the layer.
    #[cfg(feature = "baked-light")]
    pub weighed: Vec<(Object, MapOf)>,
    /// Maps that the first frame would miss, as [`BakedLightError::Map`]: load them, or what
    /// they light is drawn with the live light until they come. Brought up to date by
    /// [`LightingPipeline::prepare_ahead`].
    #[cfg(feature = "baked-light")]
    pub missing_maps: Vec<BakedLightError>,
}

impl SceneAhead {
    /// Everything that `scene` draws, hidden meshes included. Sends nothing yet.
    pub fn new(scene: &Scene) -> Result<Self, RenderError> {
        let mut ahead = Self::default();
        ahead.follow(scene)?;
        Ok(ahead)
    }

    /// Look at the scene again after it has changed, be it meshes or light. Only what is new
    /// will be sent, and what the scene no longer has loses its hold. Wrong baked light stops
    /// nothing, as in a frame: see [`Self::wrong`].
    pub fn follow(&mut self, scene: &Scene) -> Result<(), RenderError> {
        #[cfg(feature = "baked-light")]
        let LitScene {
            levels,
            maps,
            wrong,
            weighed,
            ..
        } = lit_levels(scene, self.all_layers);
        let mut known = KeyMap::<usize>::default();
        let mut found: Vec<AheadGeometry> = Vec::with_capacity(self.geometries.len());
        let single = scene.iter::<Mesh>().map(|(_, mesh)| mesh);
        let many = scene.iter::<InstancedMesh>().map(|(_, many)| &many.mesh);
        for mesh in single.chain(many) {
            let levels = std::iter::once(&mesh.geometry).chain(mesh.lods().map(|(_, g)| g));
            for geometry in levels {
                let at = *known.entry(geometry.key()).or_insert_with(|| {
                    found.push(AheadGeometry {
                        geometry: geometry.clone(),
                        clustered: false,
                        #[cfg(feature = "advanced-lighting")]
                        base_maps: Vec::new(),
                        materials: Vec::new(),
                        bytes: 0,
                    });
                    found.len() - 1
                });
                let known = &mut found[at];
                known.clustered |= mesh.use_clusters;
                #[cfg(feature = "advanced-lighting")]
                if mesh.use_clusters
                    && mesh.material_id.is_none()
                    && !known.base_maps.contains(&mesh.base_map)
                {
                    known.base_maps.push(mesh.base_map);
                }
                #[cfg(feature = "pbr")]
                if let Some(id) = mesh.material_id.filter(|id| !known.materials.contains(id)) {
                    known.materials.push(id);
                }
            }
        }
        for item in &mut found {
            let paged = item.clustered && item.geometry.dag().is_some();
            item.bytes = bytes(room(&item.geometry, [paged, !paged]));
        }
        self.geometries = found.into();
        #[cfg(feature = "baked-light")]
        {
            if levels.is_empty() {
                self.pins.planes().clear();
            }
            self.levels = levels;
            self.wrong = wrong;
            self.weighed = weighed;
            self.planes.clear();
            *self.pins.maps() = maps;
        }
        Ok(())
    }

    /// Bytes that may still have to be sent.
    pub fn left_bytes(&self) -> u64 {
        let geometry = self.geometries.iter().map(|item| item.bytes).sum::<u64>();
        #[cfg(feature = "baked-light")]
        let geometry = geometry + self.light_bytes(&KeyMap::default());
        geometry
    }

    /// The light in [`Self::left_bytes`], without what `held` has.
    #[cfg(feature = "baked-light")]
    pub fn light_bytes(&self, held: &KeyMap<HeldPlane>) -> u64 {
        let new = |plane: &&Plane| !held.contains_key(&plane.key());
        let known = self.planes.iter().filter(new);
        let known = known.map(Plane::words).sum::<u64>();
        let mut seen = KeyMap::<u64>::default();
        for level in &self.levels {
            match &level.light {
                LevelLight::Mapped { light_uvs, .. } => {
                    seen.insert(light_uvs.as_ptr() as usize, light_uvs.len() as u64);
                }
                LevelLight::Vertices(planes) => seen.extend(
                    (planes.iter().flatten())
                        .map(|plane| (plane.as_ptr() as usize, plane.len() as u64)),
                ),
            }
        }
        // The light of pages lies there in parts of their own.
        seen.retain(|key, _| !held.contains_key(key));
        4 * (known + seen.values().sum::<u64>())
    }

    /// Look up the light that the geometry needs where it is now, and keep it.
    #[cfg(feature = "baked-light")]
    pub fn plan_light(&mut self, pool: &GeometryPool) {
        let assets: KeyMap<_> = pool.streamer.assets.iter().map(|a| (a.key, a)).collect();
        let mut all = KeyMap::<Plane>::default();
        for level in std::mem::take(&mut self.levels) {
            let asset = assets.get(&level.geometry).copied();
            level.for_planes(pool, asset, |plane| {
                if let std::collections::hash_map::Entry::Vacant(new) = all.entry(plane.key()) {
                    self.planes.push_back(plane.clone());
                    new.insert(plane);
                }
            });
        }
        *self.pins.planes() = all;
    }
}

/// What a geometry takes in the pool: the pages of its hierarchy, the whole mesh, or both.
pub fn room(geometry: &Geometry, [paged, whole]: [bool; 2]) -> PoolReserve {
    let mut room = PoolReserve::default();
    if whole {
        room.vertices = geometry.vertices().len() as u64;
        room.indices = geometry.indices().len() as u64;
        if let Some(c) = geometry.clusters().filter(|c| c.dag.is_none()) {
            room.clusters = c.gpu_clusters.len() as u64;
            room.cluster_verts = c.local_verts.len() as u64;
            room.cluster_tris = c.local_tris.len() as u64;
        }
    }
    if let Some(dag) = geometry.dag().filter(|_| paged) {
        for group in &dag.groups {
            room.clusters += u64::from(group.cluster_count);
            room.cluster_verts += u64::from(group.vert_word_count);
            room.cluster_tris += u64::from(group.tri_count);
        }
    }
    room
}

pub fn bytes(room: PoolReserve) -> u64 {
    room.vertices * GeometryPool::VERTEX_BYTES
        + room.clusters * GeometryPool::CLUSTER_BYTES
        + 4 * (room.indices + room.cluster_verts + room.cluster_tris)
}

/// The light of a scene as [`lit_levels`] finds it.
#[cfg(feature = "baked-light")]
#[derive(Default)]
pub struct LitScene {
    pub levels: Vec<LitLevel>,
    /// The maps that belong to them.
    pub maps: Vec<MapOf>,
    /// Those of the active layers that have a weight, each with one of its groups.
    pub weighed: Vec<(Object, MapOf)>,
    /// Why objects have no part in it, each reason once.
    pub wrong: Vec<BakedLightError>,
    /// [`ClusterDag::light_vertices`](crate::dag::ClusterDag::light_vertices) by geometry.
    pub clusters: KeyMap<usize>,
}

/// The light of every lit level in `scene`, without that of the objects that a frame would
/// refuse.
#[cfg(feature = "baked-light")]
pub fn lit_levels(scene: &Scene, all_layers: bool) -> LitScene {
    let mut out = LitScene::default();
    for (id, lit) in scene.iter::<BakedLight>() {
        let (mesh, rows) = match (scene.get::<Mesh>(id), scene.get::<InstancedMesh>(id)) {
            (Some(mesh), _) => (mesh, 1),
            (None, Some(many)) => (&many.mesh, many.transforms.len()),
            (None, None) => continue,
        };
        let (levels, maps, weighed) = (out.levels.len(), out.maps.len(), out.weighed.len());
        if let Err(error) = out.add(scene, all_layers, (id, lit, mesh, rows)) {
            out.wrong.push(error);
            out.levels.truncate(levels);
            out.maps.truncate(maps);
            out.weighed.truncate(weighed);
        }
    }
    let mut seen = HashSet::new();
    out.wrong.retain(|error| seen.insert(*error));
    out
}

#[cfg(feature = "baked-light")]
impl LitScene {
    /// Take note of the layers of `group` that have a weight in `active`.
    pub fn weigh(&mut self, group: &LitGroup, active: &LightGroup) {
        for (layer, _) in active.layers().filter(|(_, weight)| *weight != 0.) {
            let same = |(_, (light, known)): &(Object, MapOf)| {
                *known == layer && Arc::ptr_eq(light, &group.light)
            };
            if !self.weighed.iter().any(same) {
                let map = (Arc::clone(&group.light), layer);
                self.weighed.push((group.object, map));
            }
        }
    }

    /// Add one object, which has so many rows. The rules are those of
    /// [`BakedScene::add`](super::baked::BakedScene::add).
    pub fn add(
        &mut self,
        scene: &Scene,
        all_layers: bool,
        (id, lit, mesh, rows): (Object, &BakedLight, &Mesh, usize),
    ) -> Result<(), BakedLightError> {
        let group = scene.get::<BakedGroup>(lit.group);
        let group = group.ok_or(BakedLightError::Group(id))?;
        let layers = &group.light.layers;
        let replaced =
            (group.active.replaced(layers)).map_err(|_| BakedLightError::Layers(lit.group))?;
        let each = 1 + mesh.lods().count();
        if lit.surfaces.len() != each && lit.surfaces.len() != each * rows {
            return Err(BakedLightError::Surfaces(id));
        }
        let mut group = LitGroup {
            object: lit.group,
            light: Arc::clone(&group.light),
            active: group.active,
            replaced,
            mapped: false,
        };
        let weights = group.active;
        let mut sets = vec![group.active];
        if all_layers {
            let ids: Vec<u32> = (1..=layers.len() as u32).collect();
            sets = Vec::with_capacity(ids.len().div_ceil(MAX_ACTIVE_LAYERS));
            for some in ids.chunks(MAX_ACTIVE_LAYERS) {
                let mut set = LightGroup::default();
                for (place, &id) in set.active.iter_mut().zip(some) {
                    place.0 = id;
                }
                sets.push(set);
            }
        }
        for surfaces in lit.surfaces.chunks(each) {
            let first = self.levels.len();
            let geometries = std::iter::once(&mesh.geometry).chain(mesh.lods().map(|(_, g)| g));
            for (geometry, surface) in geometries.zip(surfaces) {
                let Some(surface) = surface else { continue };
                let paged = mesh.use_clusters && geometry.dag().is_some();
                let clusters = geometry.dag().map(|dag| {
                    let known = self.clusters.entry(geometry.key());
                    *known.or_insert_with(|| dag.light_vertices())
                });
                for &set in &sets {
                    group.active = set;
                    let light = (group.level(geometry, (paged, clusters), surface))
                        .ok_or(BakedLightError::Geometry(id))?;
                    let mapped = matches!(light, LevelLight::Mapped { .. });
                    if mapped {
                        self.weigh(&group, &weights);
                    }
                    self.levels.push(LitLevel {
                        geometry: geometry.key(),
                        vertices: geometry.vertices().len(),
                        paged,
                        light,
                    });
                    for (layer, _) in set.layers().filter(|_| mapped) {
                        let holds = |(light, known): &MapOf| {
                            *known == layer && Arc::ptr_eq(light, &group.light)
                        };
                        if !self.maps.iter().any(holds) {
                            self.maps.push((Arc::clone(&group.light), layer));
                        }
                    }
                }
            }
            let mapped = |level: &LitLevel| matches!(level.light, LevelLight::Mapped { .. });
            if (self.levels[first..].windows(2)).any(|pair| mapped(&pair[0]) != mapped(&pair[1])) {
                return Err(BakedLightError::Surfaces(id));
            }
        }
        Ok(())
    }
}

impl LightingPipeline {
    /// Send about `budget_bytes` of `ahead` to the GPU, at least one mesh or plane of light,
    /// and never a part of one. Call it once a frame, before or after drawing but not between
    /// `prepare` and `encode`, until [`Progress::is_done`]. Drawing the scene earlier is fine:
    /// that frame sends the rest.
    ///
    /// The buffers grow as usual, which takes long. [`Self::reserve_ahead`] does it once.
    /// Light maps come by [`super::baked_gpu::BakedLighting::load_map`], also ahead.
    ///
    /// # Errors
    ///
    /// When the device has no room for it besides what is used, drawn and prepared. What
    /// was sent stays, and the call can be made again once there is room. Drop another
    /// [`SceneAhead`] for that.
    pub fn prepare_ahead(
        &mut self,
        queue: &w::Queue,
        ahead: &mut SceneAhead,
        budget_bytes: u64,
    ) -> Result<Progress, RenderError> {
        let device = self.renderer.device.clone();
        let shared = self.scene_gpu.clone();
        let mut gpu = lock_scene(&shared);
        let pool = &mut gpu.pool;
        let budget = budget_bytes.max(1);
        let mut sent = 0;
        #[cfg(feature = "baked-light")]
        self.hold_ahead(&device, queue, pool, ahead)?;
        if !ahead.geometries.is_empty() {
            pool.release_dead();
        }
        while sent < budget
            && let Some(item) = ahead.geometries.front()
        {
            let [paged, whole] = item.missing(self, pool);
            let need = bytes(item.need(self, pool));
            if paged {
                pool.ensure(&device, queue, &item.geometry)?;
            }
            if whole {
                pool.ensure_base(&device, queue, &item.geometry)?;
            }
            sent += need;
            ahead.geometries.pop_front();
        }
        #[cfg(feature = "baked-light")]
        {
            ahead.missing_maps = self.missing_ahead(ahead);
            if ahead.geometries.is_empty() && !ahead.levels.is_empty() {
                ahead.plan_light(pool);
            }
            if sent < budget {
                sent +=
                    (self.baked).send_ahead(&device, queue, &mut ahead.planes, budget - sent)?;
            }
        }
        Ok(Progress {
            sent_bytes: sent,
            left_bytes: ahead.left_bytes(),
        })
    }

    /// Make room for what of `ahead` is not on the GPU yet, besides all that is there, and no
    /// more than that. For several scenes to come add up their sizes and call
    /// [`GeometryPool::reserve_exact`] and [`super::baked_gpu::BakedLighting::reserve_exact`]
    /// once, as every call that makes a buffer grow copies it.
    pub fn reserve_ahead(
        &mut self,
        queue: &w::Queue,
        ahead: &mut SceneAhead,
    ) -> Result<(), RenderError> {
        let device = self.renderer.device.clone();
        let shared = self.scene_gpu.clone();
        let mut gpu = lock_scene(&shared);
        let pool = &mut gpu.pool;
        #[cfg(feature = "baked-light")]
        self.hold_ahead(&device, queue, pool, ahead)?;
        pool.release_dead();
        let mut need = PoolReserve::default();
        for item in &ahead.geometries {
            let more = item.need(self, pool);
            need.vertices += more.vertices;
            need.indices += more.indices;
            need.clusters += more.clusters;
            need.cluster_verts += more.cluster_verts;
            need.cluster_tris += more.cluster_tris;
        }
        if need != PoolReserve::default() {
            need.vertices += pool.vertex_len;
            need.indices += pool.index_len;
            #[cfg(feature = "virtual-geometry")]
            {
                need.clusters += pool.cluster_len;
                need.cluster_verts += pool.cluster_vert_len;
                need.cluster_tris += pool.cluster_tri_len;
            }
            pool.reserve_exact(&device, queue, need)?;
        }
        #[cfg(feature = "baked-light")]
        let words = ahead.light_bytes(&self.baked.planes.held) / 4;
        #[cfg(feature = "baked-light")]
        if words != 0 {
            if self.baked.planes.make_room(&device, queue, words)? {
                self.baked.built = None;
            }
            self.baked.follow_buffer();
        }
        Ok(())
    }

    /// The maps that `ahead` needs at once and the pipeline does not have.
    #[cfg(feature = "baked-light")]
    pub fn missing_ahead(&self, ahead: &SceneAhead) -> Vec<BakedLightError> {
        let maps = self.baked.maps.as_ref();
        let missing = ahead.weighed.iter().filter(|(_, (light, layer))| {
            maps.is_none_or(|maps| maps.place(light, *layer).is_none())
        });
        let name = |&(group, (_, layer)): &(Object, MapOf)| BakedLightError::Map { group, layer };
        missing.map(name).collect()
    }

    /// Whether some of the meshes with it are drawn by clusters, and whether some are drawn
    /// whole to keep their maps, see [`UntexturedClusters`](super::materials::UntexturedClusters).
    #[cfg(feature = "advanced-lighting")]
    pub fn drawn_as(&self, item: &AheadGeometry) -> [bool; 2] {
        let lossy = |_: &&_| crate::view::mapped::loses_uvs(&item.geometry);
        let Some(mapped) = self.materials.mapped.as_ref().filter(lossy) else {
            return [true, false];
        };
        let by_material = item.materials.iter().map(|&id| (Some(id), None));
        let by_layer = item.base_maps.iter().map(|&layer| (None, layer));
        let mut reads = by_material
            .chain(by_layer)
            .map(|(id, layer)| mapped.read_by(id, layer).is_some());
        let whole = reads.clone().any(|reads| reads);
        [reads.any(|reads| !reads), whole]
    }

    /// Whether the table has a material among `ids` that blends.
    pub fn blends(&self, ids: &[u32]) -> bool {
        #[cfg(feature = "hdr-transparency")]
        if let Some(table) = &self.materials.table {
            let blends = |&id: &u32| table.entries.get(id as usize).map(|m| m.alpha.blends());
            return ids.iter().filter_map(blends).any(|blends| blends);
        }
        let _ = ids;
        false
    }

    /// Have the pools know of `ahead`: its light is kept, and its pages come with what baked
    /// light needs in them.
    #[cfg(feature = "baked-light")]
    pub fn hold_ahead(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        pool: &mut GeometryPool,
        ahead: &SceneAhead,
    ) -> Result<(), RenderError> {
        let pins = &mut self.baked.planes.pins;
        let own = Arc::downgrade(&ahead.pins);
        if !pins.iter().any(|known| known.ptr_eq(&own)) {
            pins.push(own);
            self.baked.release_dead();
        }
        let light = &pool.streamer.light;
        if !light.enabled && ahead.levels.iter().any(|level| level.paged) {
            let planes = light.planes.clone();
            pool.set_page_light(device, queue, planes)?;
        }
        Ok(())
    }
}
