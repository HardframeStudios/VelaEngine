//! Baked light of a scene: which objects have it, and with which weights.
//!
//! A [`BakedGroup`] holds the layers that light its objects now, and their weights. A
//! [`BakedLight`] names the group of an object and where its light comes from. Both are
//! components: changing a weight or the layers of a group is an edit of the scene, and every
//! pipeline that draws the scene follows. The pixels of light maps are the only thing a
//! pipeline has to be given, see [`super::baked_gpu::BakedLighting::load_map`].
use crate::{
    asset::{
        AssetData,
        light::{
            AssetLight, BakedSurface, LightContent, LightGroup, LightSurface, MAX_ACTIVE_LAYERS,
        },
        lod::LodPlan,
    },
    dag::ClusterDag,
    geometry::{Geometry, Mesh},
    scene::{Object, Scene, SceneError},
    store::{Column, KeyMap},
    three::InstancedMesh,
    view::InstanceTable,
};
use std::{
    collections::{HashMap, HashSet},
    ops::Range,
    sync::Arc,
};

/// Layers and weights that the objects of a group share. A component of any object.
///
/// To change to other light without a gap, put its layers into free places with weight zero,
/// then move the weights. A layer that is active has its light by vertex on the GPU.
#[derive(Clone, Debug)]
pub struct BakedGroup {
    pub light: Arc<AssetLight>,
    pub active: LightGroup,
}

impl BakedGroup {
    /// The group `id`, one-based, with the weights of the asset.
    pub fn new(light: &Arc<AssetLight>, id: u32) -> Option<Self> {
        Some(Self {
            active: *light.groups.get((id as usize).checked_sub(1)?)?,
            light: Arc::clone(light),
        })
    }

    /// Set the weight of an active layer, one-based. `false` when it is not active.
    pub fn set_weight(&mut self, layer: u32, weight: f32) -> bool {
        let place = self.active.active.iter_mut().find(|(id, _)| *id == layer);
        place
            .filter(|_| layer != 0)
            .map(|(_, w)| *w = weight)
            .is_some()
    }
}

/// Baked light of an object with a [`Mesh`] or an [`InstancedMesh`].
#[derive(Clone, Debug, PartialEq)]
pub struct BakedLight {
    /// The object with the [`BakedGroup`].
    pub group: Object,
    /// Of the mesh, then of every level of detail by ascending error. `None`: that level
    /// takes the live light. Instances share one such list, or each has its own, one after
    /// the other. Maps and light by vertex do not mix in one list.
    pub surfaces: Vec<Option<BakedSurface>>,
}

impl BakedLight {
    /// Of an object without levels of detail.
    pub fn new(group: Object, surface: BakedSurface) -> Self {
        Self {
            group,
            surfaces: vec![Some(surface)],
        }
    }
}

/// Why there is no baked light. [`Self::NeedsHdr`] stops the frame. With any other the objects
/// it is about take the live light, see [`BakedScene::wrong`] and
/// [`Live`](super::baked_gpu::Live).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BakedLightError {
    /// Baked light needs `STAGE_HDR` and `HdrConfig::enabled`: the forward pass does not know it.
    NeedsHdr,
    /// The [`BakedLight::group`] of this object has no [`BakedGroup`].
    Group(Object),
    /// This [`BakedGroup`] has a missing layer, a wrong weight, or layers that replace
    /// different live light.
    Layers(Object),
    /// [`BakedLight::surfaces`] of this object has the wrong length, or mixes maps and vertices.
    Surfaces(Object),
    /// A stream does not exist or belongs to another geometry, or a mesh lit by map has no
    /// light UVs. A mesh drawn from pages needs either for its clusters too, see
    /// [`Geometry::virtualized_lit`].
    Geometry(Object),
    /// This layer of the group has a weight, but the pipeline was not given its map. What the
    /// group lights by map takes the live light until then.
    Map { group: Object, layer: u32 },
    /// The light by vertex and the light UVs of the scene, `required` bytes, do not fit into
    /// `limit`. So many objects go without, those first whose mesh is not on the GPU.
    NoRoom {
        objects: usize,
        required: u64,
        limit: u64,
    },
}
impl std::fmt::Display for BakedLightError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NeedsHdr => write!(f, "baked light needs the HDR stage"),
            Self::Group(id) => write!(f, "the light group of {id:?} does not exist"),
            Self::Layers(id) => write!(f, "light group {id:?} has invalid layers or weights"),
            Self::Surfaces(id) => write!(f, "baked surfaces of {id:?} do not fit its levels"),
            Self::Geometry(id) => write!(f, "baked light of {id:?} belongs to another geometry"),
            Self::Map { group, layer } => {
                write!(
                    f,
                    "light map of layer {layer} in group {group:?} is not loaded"
                )
            }
            Self::NoRoom {
                objects,
                required,
                limit,
            } => {
                write!(
                    f,
                    "no room for that of {objects} objects: the scene needs {required} bytes, \
                     the GPU holds {limit}"
                )
            }
        }
    }
}
impl std::error::Error for BakedLightError {}

/// Light of one level of detail.
#[derive(Clone)]
pub enum LevelLight {
    Mapped {
        light_uvs: Arc<[[u16; 2]]>,
        rect: [f32; 4],
    },
    /// The plane of each place of the group.
    Vertices([Option<Arc<[u32]>>; MAX_ACTIVE_LAYERS]),
}

#[derive(Clone)]
pub struct LitLevel {
    /// [`Geometry::key`].
    pub geometry: usize,
    /// Of the whole mesh. The light of the clusters follows theirs in every plane.
    pub vertices: usize,
    /// Drawn from the pages of a cluster hierarchy, unless the surface is transparent.
    pub paged: bool,
    pub light: LevelLight,
}

/// Rows of the instance table with the same light.
#[derive(Clone)]
pub struct LitRecord {
    pub object: Object,
    /// In [`BakedScene::groups`].
    pub group: usize,
    pub rows: Range<usize>,
    /// In [`BakedScene::levels`].
    pub levels: Range<usize>,
    pub mapped: bool,
    /// The finest of the levels.
    pub texels_per_metre: f32,
}

#[derive(Clone)]
pub struct LitGroup {
    pub object: Object,
    pub light: Arc<AssetLight>,
    pub active: LightGroup,
    pub replaced: LightContent,
    /// Some surface of it is lit by map.
    pub mapped: bool,
}

/// What of the scene decides about [`BakedScene`], apart from the groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BakedStamp {
    pub scene: u32,
    pub meshes: u64,
    pub instanced: u64,
    pub rows: usize,
    pub row_changes: u64,
    pub lights: u64,
}

/// Baked light of the scene by rows of its instance table, kept between frames.
#[derive(Default)]
pub struct BakedScene {
    pub stamp: Option<BakedStamp>,
    pub groups_epoch: u64,
    pub groups: Vec<LitGroup>,
    pub records: Vec<LitRecord>,
    /// Scene [`Object`] owning each entry in [`Self::records`].
    pub record_objects: Vec<Object>,
    pub levels: Vec<LitLevel>,
    /// [`ClusterDag::light_vertices`] of the geometries seen so far, by [`Geometry::key`].
    pub cluster_light: KeyMap<usize>,
    /// How many of [`Self::levels`] are drawn from the pages of a cluster hierarchy.
    pub paged_levels: usize,
    /// Incremented when anything but a weight changes.
    pub version: u64,
    /// Incremented when only weights change.
    pub weights_version: u64,
    /// The first of [`Self::wrong`].
    pub error: Option<BakedLightError>,
    /// Why objects are drawn without their baked light, each reason once. The others have theirs.
    pub wrong: Vec<BakedLightError>,
    /// Those of [`Self::wrong`] that [`Self::take_wrong`] has returned.
    pub told: HashSet<BakedLightError>,
}

impl BakedScene {
    /// Follow the edits since the last call. A scene without [`BakedLight`] costs one lookup.
    pub fn extract(&mut self, scene: &Scene, table: &InstanceTable) {
        let lights = scene.components.get::<BakedLight>();
        let Some(lights) = lights.filter(|lights| !lights.ids.is_empty()) else {
            if self.stamp.take().is_some() {
                self.clear();
                self.told.clear();
                self.version += 1;
            }
            return;
        };
        let groups = scene.components.get::<BakedGroup>();
        let groups_epoch = groups.map_or(0, |groups| groups.epoch);
        let stamp = BakedStamp {
            scene: table.scene_id,
            meshes: table.mesh_epoch,
            instanced: table.instanced_epoch,
            rows: table.len(),
            row_changes: table.left_out.changes,
            lights: lights.epoch,
        };
        if self.stamp == Some(stamp) {
            if self.groups_epoch == groups_epoch {
                return;
            }
            if let Some(groups) = groups
                && self.follow_weights(groups)
                && self.stay_wrong(groups, lights)
            {
                self.groups_epoch = groups_epoch;
                self.weights_version += 1;
                return;
            }
        }
        self.clear();
        self.error = self.rebuild(scene, table, lights).err();
        if self.error.is_some() {
            self.records.clear();
            self.record_objects.clear();
        }
        self.stamp = Some(stamp);
        self.groups_epoch = groups_epoch;
        self.version += 1;
    }

    pub fn clear(&mut self) {
        self.groups.clear();
        self.records.clear();
        self.record_objects.clear();
        self.levels.clear();
        self.cluster_light.clear();
        self.paged_levels = 0;
        self.error = None;
        self.wrong.clear();
    }

    /// What is wrong and no earlier call has returned. A mistake that comes back after it was
    /// put right is new.
    pub fn take_wrong(&mut self) -> Vec<BakedLightError> {
        let (wrong, told) = (&self.wrong, &mut self.told);
        wrong.iter().copied().filter(|e| told.insert(*e)).collect()
    }

    /// Whether no change of a group, apart from those that [`Self::follow_weights`] sees, has
    /// put anything right.
    pub fn stay_wrong(&self, groups: &Column<BakedGroup>, lights: &Column<BakedLight>) -> bool {
        self.wrong.iter().all(|error| match *error {
            BakedLightError::Group(id) => {
                let lit = lights.get(id);
                lit.is_some_and(|lit| groups.get(lit.group).is_none())
            }
            BakedLightError::Layers(id) => groups
                .get(id)
                .is_some_and(|group| group.active.replaced(&group.light.layers).is_err()),
            _ => true,
        })
    }

    /// Take over new weights. `false` when a group changed in any other way.
    pub fn follow_weights(&mut self, groups: &Column<BakedGroup>) -> bool {
        self.groups.iter_mut().all(|lit| {
            let Some(group) = groups.get(lit.object) else {
                return false;
            };
            let same = |(a, b): (&(u32, f32), &(u32, f32))| a.0 == b.0;
            let follows = Arc::ptr_eq(&group.light, &lit.light)
                && group.active.active.iter().zip(&lit.active.active).all(same)
                && group.active.replaced(&lit.light.layers).is_ok();
            lit.active = group.active;
            follows
        })
    }

    /// Light of every object. One that is wrong gets none and an entry in [`Self::wrong`]. The
    /// first of them is returned after all others are in place.
    pub fn rebuild(
        &mut self,
        scene: &Scene,
        table: &InstanceTable,
        lights: &Column<BakedLight>,
    ) -> Result<(), BakedLightError> {
        self.records.reserve(lights.ids.len());
        self.record_objects.reserve(lights.ids.len());
        self.levels.reserve(lights.ids.len());
        let mut known = HashMap::with_capacity(16);
        if let Some(meshes) = scene.components.get::<Mesh>() {
            for (&id, lit) in lights.ids.iter().zip(&lights.values) {
                if let Some(row) = meshes.index(id).filter(|&row| row < table.base_mesh_rows) {
                    let object = (id, lit, &meshes.values[row], row..row + 1);
                    self.add_or_skip(scene, &mut known, object);
                }
            }
        }
        let mut first = table.base_mesh_rows;
        for run in table.instanced_meta.chunk_by(|a, b| a.0 == b.0) {
            let id = run[0].0;
            let rows = first..first + run.len();
            first = rows.end;
            if let Some(lit) = lights.get(id)
                && let Some(instanced) = scene.get::<InstancedMesh>(id)
            {
                let object = (id, lit, &instanced.mesh, rows);
                self.add_or_skip(scene, &mut known, object);
            }
        }
        let mut seen = HashSet::new();
        self.wrong.retain(|error| seen.insert(*error));
        self.told.retain(|error| seen.contains(error));
        self.wrong.first().copied().map_or(Ok(()), Err)
    }

    /// [`Self::add`], leaving nothing behind of an object that is wrong.
    pub fn add_or_skip(
        &mut self,
        scene: &Scene,
        known: &mut HashMap<Object, usize>,
        (id, lit, mesh, rows): (Object, &BakedLight, &Mesh, Range<usize>),
    ) {
        let (records, levels) = (self.records.len(), self.levels.len());
        let paged = self.paged_levels;
        let added = self.group(scene, known, id, lit).and_then(|group| {
            let mapped = self.groups[group].mapped;
            self.add(id, lit, group, mesh, rows)
                .inspect_err(|_| self.groups[group].mapped = mapped)
        });
        if let Err(error) = added {
            self.wrong.push(error);
            self.records.truncate(records);
            self.levels.truncate(levels);
            self.paged_levels = paged;
        }
    }

    /// The index of the group of `lit`, added when it is new.
    pub fn group(
        &mut self,
        scene: &Scene,
        known: &mut HashMap<Object, usize>,
        id: Object,
        lit: &BakedLight,
    ) -> Result<usize, BakedLightError> {
        if let Some(&index) = known.get(&lit.group) {
            return Ok(index);
        }
        let group = scene
            .get::<BakedGroup>(lit.group)
            .ok_or(BakedLightError::Group(id))?;
        let replaced = group
            .active
            .replaced(&group.light.layers)
            .map_err(|_| BakedLightError::Layers(lit.group))?;
        self.groups.push(LitGroup {
            object: lit.group,
            light: Arc::clone(&group.light),
            active: group.active,
            replaced,
            mapped: false,
        });
        known.insert(lit.group, self.groups.len() - 1);
        Ok(self.groups.len() - 1)
    }

    /// Add the light of one object, which has `rows` in the instance table.
    pub fn add(
        &mut self,
        id: Object,
        lit: &BakedLight,
        group: usize,
        mesh: &Mesh,
        rows: Range<usize>,
    ) -> Result<(), BakedLightError> {
        let levels = 1 + mesh.levels.as_ref().map_or(0, |levels| levels.len());
        let each = lit.surfaces.len() != levels;
        if each && lit.surfaces.len() != levels * rows.len() {
            return Err(BakedLightError::Surfaces(id));
        }
        for (i, surfaces) in lit.surfaces.chunks(levels).enumerate() {
            let start = self.levels.len();
            let mut texels = 0f32;
            let geometries = std::iter::once(&mesh.geometry).chain(mesh.lods().map(|(_, g)| g));
            for (geometry, surface) in geometries.zip(surfaces) {
                let Some(surface) = surface else { continue };
                if let BakedSurface::Maps {
                    texels_per_metre, ..
                } = surface
                {
                    texels = texels.max(*texels_per_metre);
                }
                let paged = mesh.use_clusters && geometry.dag().is_some();
                let clusters = geometry.dag().map(|dag| {
                    let known = self.cluster_light.entry(geometry.key());
                    *known.or_insert_with(|| dag.light_vertices())
                });
                let light = self.groups[group]
                    .level(geometry, (paged, clusters), surface)
                    .ok_or(BakedLightError::Geometry(id))?;
                self.levels.push(LitLevel {
                    geometry: geometry.key(),
                    vertices: geometry.vertices().len(),
                    paged,
                    light,
                });
                self.paged_levels += usize::from(paged);
            }
            let mut kinds = self.levels[start..]
                .iter()
                .map(|level| matches!(level.light, LevelLight::Mapped { .. }));
            let Some(mapped) = kinds.next() else { continue };
            if kinds.any(|kind| kind != mapped) {
                return Err(BakedLightError::Surfaces(id));
            }
            self.groups[group].mapped |= mapped;
            self.records.push(LitRecord {
                object: id,
                group,
                rows: if each {
                    rows.start + i..rows.start + i + 1
                } else {
                    rows.clone()
                },
                levels: start..self.levels.len(),
                mapped,
                texels_per_metre: texels,
            });
            self.record_objects.push(id);
        }
        Ok(())
    }
}

impl LitGroup {
    /// Light of `geometry`, or `None` when it does not belong to it. `paged` geometry needs
    /// it for its `clusters` as well, which have so many vertices in all.
    pub fn level(
        &self,
        geometry: &Geometry,
        (paged, clusters): (bool, Option<usize>),
        surface: &BakedSurface,
    ) -> Option<LevelLight> {
        let stream = match surface {
            BakedSurface::Maps { rect, .. } => {
                let light_uvs = geometry.0.attributes.light_uvs.clone()?;
                // All clusters of a hierarchy have light UVs or none.
                let lit = |dag: &ClusterDag| dag.clusters.first().is_none_or(|c| c.light_uvs);
                return (!paged || geometry.dag().is_none_or(lit)).then_some(LevelLight::Mapped {
                    light_uvs,
                    rect: *rect,
                });
            }
            BakedSurface::Vertices { stream } => *stream,
        };
        let stream = self.light.streams.get((stream as usize).checked_sub(1)?)?;
        let vertices = geometry.vertices().len();
        // With a hierarchy the light of the cluster vertices follows.
        let clusters = clusters.map(|clusters| vertices + clusters);
        let fits = |plane: &Arc<[u32]>| {
            Some(plane.len()) == clusters || (!paged && plane.len() == vertices)
        };
        let mut planes = [const { None }; MAX_ACTIVE_LAYERS];
        for (plane, (layer, _)) in planes.iter_mut().zip(self.active.active) {
            let Some(layer) = (layer as usize).checked_sub(1) else {
                continue;
            };
            plane.clone_from(stream.planes.get(layer)?);
            if !plane.as_ref().is_none_or(fits) {
                return None;
            }
        }
        Some(LevelLight::Vertices(planes))
    }
}

impl<N, I> AssetData<N, I> {
    /// Give the instantiated nodes the baked light of the asset: one new object with a
    /// [`BakedGroup`] for every group, returned in their order, and a [`BakedLight`] for every
    /// lit mesh. `objects` holds the object of every node, and `plan` what became of the
    /// levels of detail:
    /// - after [`AssetData::instantiate`], its result and an empty plan;
    /// - after [`AssetData::instantiate_with_lod_options`], `resolved` and `plan` of its result.
    ///
    /// `light` is [`AssetData::light`], taken out of the asset or cloned.
    pub fn attach_light(
        &self,
        scene: &mut Scene,
        light: &Arc<AssetLight>,
        objects: &[Object],
        plan: &LodPlan,
    ) -> Result<Vec<Object>, SceneError> {
        let mut groups = Vec::with_capacity(light.groups.len());
        groups.extend(light.groups.iter().enumerate().map(|(i, &active)| {
            let light = Arc::clone(light);
            let name = format!("baked light {}", i + 1);
            scene.add(name).with(BakedGroup { light, active }).id()
        }));
        let hidden = |node| plan.hidden.iter().any(|fold| fold.node == node);
        // The surfaces of an object by geometry. A folded node is a level of its base.
        let mut lit: Vec<(Object, Vec<(usize, &LightSurface)>)> =
            Vec::with_capacity(light.surfaces.len());
        let mut known = HashMap::with_capacity(light.surfaces.len());
        for surface in &light.surfaces {
            let node = (surface.node as usize).wrapping_sub(1);
            let Some((&object, (source, _))) = objects.get(node).zip(self.nodes.get(node)) else {
                continue;
            };
            let geometry = (source.geometry as usize).wrapping_sub(1);
            if let Some(geometry) = self.geometries.get(geometry).filter(|_| !hidden(node)) {
                let i = *known.entry(object).or_insert_with(|| {
                    lit.push((object, Vec::with_capacity(1)));
                    lit.len() - 1
                });
                lit[i].1.push((geometry.key(), surface));
            }
        }
        for (object, levels) in lit {
            let Some(mesh) = scene.get::<Mesh>(object) else {
                continue;
            };
            let of = |geometry: &Geometry| {
                let level = levels.iter().find(|(key, _)| *key == geometry.key());
                level.map(|(_, surface)| *surface)
            };
            // All levels change together, with the group of the finest one.
            let finest = of(&mesh.geometry).unwrap_or(levels[0].1);
            let Some(&group) = groups.get((finest.group as usize).wrapping_sub(1)) else {
                continue;
            };
            let geometries = std::iter::once(&mesh.geometry).chain(mesh.lods().map(|(_, g)| g));
            let mut surfaces = Vec::with_capacity(levels.len());
            surfaces.extend(geometries.map(|geometry| of(geometry).map(|s| s.light)));
            scene.insert(object, BakedLight { group, surfaces })?;
        }
        Ok(groups)
    }
}
