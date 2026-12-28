//! Meshes, instances and clouds that the GPU has no room for. The picture is drawn without them.
#[cfg(feature = "clouds")]
use crate::gpu::CloudRenderer;
#[cfg(feature = "virtual-geometry")]
use crate::{dag::ClusterDag, streaming::StreamingPolicy};
use crate::{
    geometry::{Data, Geometry},
    gpu::{BufferTooLarge, GeometryPool, InstanceBuffer, Renderer, lock_scene, wgpu as w},
    store::KeyMap,
    view::{RenderList, rows::NoRows},
};
use std::sync::{Arc, Weak};

/// Something that the picture is drawn without.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// A whole mesh: its vertices and indices.
    Mesh(NoRoom),
    /// The cluster hierarchy of a mesh.
    Clusters(NoRoom),
    Cloud(NoRoom),
    /// All instances of an `InstancedMesh`, or the last `Mesh` objects of a scene with more of
    /// them than the instance buffer holds.
    Instances(NoRows),
    /// All clouds of one shape. The object is the first of them.
    Clouds(NoRows),
    /// The object of the error is drawn with the live light, for its baked light is wrong.
    #[cfg(feature = "baked-light")]
    BakedLight(crate::lighting::baked::BakedLightError),
    /// The mesh is drawn whole and not by clusters, which can be slow.
    #[cfg(feature = "advanced-lighting")]
    UntexturedClusters(crate::lighting::materials::UntexturedClusters),
}
impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (what, NoRoom { len, error, .. }, parts) = match self {
            Self::Mesh(room) => ("a mesh", room, "vertices"),
            Self::Clusters(room) => ("the cluster hierarchy of a mesh", room, "vertices"),
            Self::Cloud(room) => ("a cloud", room, "spheres"),
            Self::Instances(rows) => return rows.fmt(f),
            Self::Clouds(NoRows {
                rows, free, limit, ..
            }) => {
                return write!(
                    f,
                    "{rows} clouds of one shape are not drawn: the GPU has room for {limit}, \
                     {free} of them free; use fewer SphereCloud objects"
                );
            }
            #[cfg(feature = "baked-light")]
            Self::BakedLight(error) => return write!(f, "drawn without baked light: {error}"),
            #[cfg(feature = "advanced-lighting")]
            Self::UntexturedClusters(why) => return write!(f, "drawn without clusters: {why}"),
        };
        write!(f, "{what} of {len} {parts} is not drawn: {error}")
    }
}

/// A buffer of the GPU cannot take it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoRoom {
    /// [`Geometry::key`] or [`SphereCloud::key`](crate::cloud::SphereCloud::key).
    pub key: usize,
    /// Vertices of the mesh or spheres of the cloud.
    pub len: usize,
    /// The size that the buffer would need, together with what lives in it. For a cloud it may be
    /// one that all clouds share: 4 bytes for every pixel of the screen, or what the `max_*` of
    /// [`CloudRenderer`](crate::gpu::CloudRenderer) ask for.
    pub error: BufferTooLarge,
}

/// One entry of [`Refusals`]. `R` tells when another try is worth it.
#[derive(Clone, Debug)]
pub struct Refusal<T, R> {
    /// Keeps the allocation behind the key from being reused.
    pub owner: Weak<T>,
    pub what: Refused,
    pub told: bool,
    pub room: R,
}

/// What was refused and still is, by its key.
#[derive(Clone, Debug)]
pub struct Refusals<T, R> {
    pub map: KeyMap<Refusal<T, R>>,
    /// How many found room after all.
    pub lifted: u64,
}
impl<T, R> Default for Refusals<T, R> {
    fn default() -> Self {
        Self {
            map: KeyMap::default(),
            lifted: 0,
        }
    }
}
impl<T, R> Refusals<T, R> {
    pub fn add(&mut self, key: usize, owner: &Arc<T>, what: Refused, room: R) {
        let told = self.map.get(&key).is_some_and(|known| known.told);
        let owner = Arc::downgrade(owner);
        let refusal = Refusal {
            owner,
            what,
            told,
            room,
        };
        self.map.insert(key, refusal);
    }

    /// It has a place now.
    pub fn lift(&mut self, key: usize) {
        if !self.map.is_empty() && self.map.remove(&key).is_some() {
            self.lifted += 1;
        }
    }

    pub fn drop_dead(&mut self) {
        if !self.map.is_empty() {
            self.map
                .retain(|_, refusal| refusal.owner.strong_count() > 0);
        }
    }

    /// Everything that is refused and that somebody still has.
    pub fn iter(&self) -> impl Iterator<Item = Refused> {
        let alive = |refusal: &&Refusal<T, R>| refusal.owner.strong_count() > 0;
        self.map.values().filter(alive).map(|refusal| refusal.what)
    }

    /// What no earlier call has returned.
    pub fn take(&mut self) -> impl Iterator<Item = Refused> {
        self.map.values_mut().filter_map(|refusal| {
            let new = !std::mem::replace(&mut refusal.told, true);
            (new && refusal.owner.strong_count() > 0).then_some(refusal.what)
        })
    }
}

/// The state of a [`GeometryPool`] in which a mesh found no room.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Room {
    /// [`GeometryPool::frees`] and [`GeometryPool::generation`]. `None`: the mesh alone is
    /// over the limit, so nothing that others give back is enough.
    pub changes: Option<[u64; 2]>,
    #[cfg(feature = "virtual-geometry")]
    pub policy: StreamingPolicy,
    /// For a cluster hierarchy, whose first cut may displace streamed pages. A whole mesh packs
    /// the pool anew without them, so it gains nothing when they go.
    #[cfg(feature = "virtual-geometry")]
    pub pages: Option<PageRoom>,
}

/// The state of the streamed pages when a cluster hierarchy found no room.
#[cfg(feature = "virtual-geometry")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageRoom {
    /// [`VirtualStreamer::exits`](crate::streaming::VirtualStreamer::exits).
    pub exits: u64,
    pub frame: u64,
    /// Pages came in this very frame. They may leave from the next one on.
    pub just_came: bool,
    /// [`GeometryPool::first_need`] of the refused hierarchy, for [`GeometryPool::is_crowded`].
    pub need: [u64; 5],
}
#[cfg(feature = "virtual-geometry")]
impl PageRoom {
    /// Whether no page has left or may leave now that could not then.
    pub fn holds(self, now: Self) -> bool {
        self.exits == now.exits && (!self.just_came || self.frame == now.frame)
    }
}

/// The smallest cluster hierarchy that found no room in one state of the pool. A larger one
/// finds none either, so it need not look through the pages again.
#[cfg(feature = "virtual-geometry")]
#[derive(Clone, Copy, Debug)]
pub struct Crowded {
    pub room: Room,
    /// [`GeometryPool::first_need`].
    pub need: [u64; 5],
}
#[cfg(feature = "virtual-geometry")]
impl Crowded {
    pub fn covers(&self, room: Room, need: [u64; 5]) -> bool {
        self.room == room
            && self
                .need
                .iter()
                .zip(need)
                .all(|(&least, need)| least <= need)
    }
}

impl Room {
    /// Whether the refusal still holds in the state `now`.
    pub fn holds(self, now: Self) -> bool {
        #[cfg(feature = "virtual-geometry")]
        if self.policy != now.policy {
            return false;
        }
        if self.changes.is_none() {
            return true;
        }
        #[cfg(feature = "virtual-geometry")]
        if let (Some(then), Some(now)) = (self.pages, now.pages)
            && !then.holds(now)
        {
            return false;
        }
        self.changes == now.changes
    }
}

impl GeometryPool {
    pub fn room(&self) -> Room {
        Room {
            changes: Some([self.frees, self.generation]),
            #[cfg(feature = "virtual-geometry")]
            policy: self.policy,
            #[cfg(feature = "virtual-geometry")]
            pages: None,
        }
    }

    /// [`Self::room`] for a cluster hierarchy if `paged`.
    pub fn room_for(&self, paged: bool) -> Room {
        #[cfg(feature = "virtual-geometry")]
        if paged {
            let frame = self.streamer.frame_counter;
            let pages = PageRoom {
                exits: self.streamer.exits,
                frame,
                just_came: self.streamer.last_entry == Some(frame),
                need: [0; 5],
            };
            return Room {
                pages: Some(pages),
                ..self.room()
            };
        }
        let _ = paged;
        self.room()
    }

    /// Pool the geometry for a draw: with `whole` like [`Self::ensure_base`], else like
    /// [`Self::ensure`]. `false`: there is no room, and it has to be left out. That is kept in
    /// [`Self::refused_meshes`] or [`Self::refused_clusters`], and the next try waits until
    /// geometry was freed, a buffer was replaced or the streaming policy changed; for a cluster
    /// hierarchy also until pages leave, or may leave that had only just come.
    pub fn admit(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        g: &Geometry,
        whole: bool,
    ) -> bool {
        #[cfg(feature = "virtual-geometry")]
        let paged = !whole && g.dag().is_some();
        #[cfg(not(feature = "virtual-geometry"))]
        let paged = {
            let _ = whole;
            false
        };
        let there = |slot: &super::Slot| match paged {
            true => slot.dag_group_count > 0,
            false => slot.index_count > 0,
        };
        if self.slot(g.key()).is_some_and(there) {
            return true;
        }
        self.admit_new(device, queue, g, paged)
    }

    /// [`Self::admit`] for what has no place yet.
    pub fn admit_new(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        g: &Geometry,
        paged: bool,
    ) -> bool {
        let now = self.room_for(paged);
        let known = self.refusals(paged).map.get(&g.key());
        if known.is_some_and(|refusal| refusal.room.holds(now)) {
            return false;
        }
        #[cfg(feature = "virtual-geometry")]
        if paged && self.is_crowded(g.key(), now) {
            return false;
        }
        let result = if paged {
            self.write(device, queue, g)
        } else {
            self.ensure_base(device, queue, g)
        };
        let Err(error) = result else {
            self.refusals(paged).lift(g.key());
            return true;
        };
        let mut room = self.room_for(paged);
        #[cfg(feature = "virtual-geometry")]
        if let (Some(dag), Some(pages)) = (g.dag(), room.pages) {
            let need = self.first_need(dag);
            if !self.crowded.is_some_and(|c| c.covers(room, need)) {
                self.crowded = Some(Crowded { room, need });
            }
            room.pages = Some(PageRoom { need, ..pages });
        }
        if self.outgrows(device, g, paged) {
            room.changes = None;
        }
        let why = NoRoom {
            key: g.key(),
            len: g.vertices().len(),
            error,
        };
        let what = if paged {
            Refused::Clusters(why)
        } else {
            Refused::Mesh(why)
        };
        self.refusals(paged).add(g.key(), &g.0, what, room);
        false
    }

    /// Whether a hierarchy that was refused before is no smaller than one that found no room in
    /// the state `now`. Its refusal then holds for that state too.
    #[cfg(feature = "virtual-geometry")]
    pub fn is_crowded(&mut self, key: usize, now: Room) -> bool {
        let Some(crowded) = self.crowded.filter(|crowded| crowded.room == now) else {
            return false;
        };
        let Some(known) = self.refused_clusters.map.get_mut(&key) else {
            return false;
        };
        let (Some(then), Some(pages)) = (known.room.pages, now.pages) else {
            return false;
        };
        // Light in the pages may have come since. It only adds to the need.
        if known.room.policy != now.policy || !crowded.covers(now, then.need) {
            return false;
        }
        known.room = Room {
            pages: Some(PageRoom {
                need: then.need,
                ..pages
            }),
            ..now
        };
        true
    }

    /// What the first upload of a hierarchy takes: clusters, vertex words, triangles, and the
    /// words and groups of its description.
    #[cfg(feature = "virtual-geometry")]
    pub fn first_need(&self, dag: &ClusterDag) -> [u64; 5] {
        let [clusters, verts, tris] = self.initial_payload(dag);
        let (tiles, groups) = (dag.tiles.len() as u32, dag.groups.len() as u32);
        let bytes = Self::dag_metadata_bytes(tiles, groups);
        [clusters, verts, tris, bytes, u64::from(groups)]
    }

    /// Refused cluster hierarchies if `paged`, else whole meshes.
    pub fn refusals(&mut self, paged: bool) -> &mut Refusals<Data, Room> {
        if paged {
            &mut self.refused_clusters
        } else {
            &mut self.refused_meshes
        }
    }

    /// Whether the geometry does not even fit into an empty pool.
    pub fn outgrows(&self, device: &w::Device, g: &Geometry, paged: bool) -> bool {
        let limit = Self::storage_limit(device);
        #[cfg(feature = "virtual-geometry")]
        {
            let flat = g.clusters().filter(|c| c.dag.is_none()).map(|c| {
                [
                    c.gpu_clusters.len(),
                    c.local_verts.len(),
                    c.local_tris.len(),
                ]
                .map(|n| n as u64)
            });
            let payload = match g.dag().filter(|_| paged) {
                Some(dag) => {
                    let (tiles, groups) = (dag.tiles.len() as u32, dag.groups.len() as u32);
                    let words = Self::dag_metadata_bytes(tiles, groups) - 8 * u64::from(groups);
                    if words > limit || 8 * u64::from(groups) > limit {
                        return true;
                    }
                    self.initial_payload(dag)
                }
                None => flat.unwrap_or_default(),
            };
            let limits = self.payload_limits(device);
            if payload
                .iter()
                .zip(limits)
                .any(|(&need, limit)| need > limit)
            {
                return true;
            }
        }
        !paged
            && (g.vertices().len() as u64 * Self::VERTEX_BYTES > limit
                || g.indices().len() as u64 * 4 > limit)
    }

    /// Every mesh that is left out now.
    pub fn refused(&self) -> impl Iterator<Item = Refused> {
        self.refused_meshes
            .iter()
            .chain(self.refused_clusters.iter())
    }

    /// Meshes left out since the last call, each once.
    pub fn take_refused(&mut self) -> impl Iterator<Item = Refused> {
        let meshes = self.refused_meshes.take();
        meshes.chain(self.refused_clusters.take())
    }
}

impl RenderList {
    /// Let captures leave out what `device` has no room for, see [`crate::view::rows`]. The
    /// pipelines do it with their own lists. Call it for a list that you capture yourself:
    /// `prepare` returns an error for one that holds too much.
    pub fn fit_device(&mut self, device: &w::Device) {
        self.table.row_limit = Some(InstanceBuffer::max_rows(device));
        #[cfg(feature = "clouds")]
        {
            self.cloud_rows.limit = Some(CloudRenderer::max_instances(device));
        }
    }

    /// Begin [`Self::refused`] with what found no rows.
    pub fn note_rows(&mut self) {
        self.refused.clear();
        let left = self.table.left_out.objects.iter().copied();
        self.refused.extend(left.map(Refused::Instances));
        #[cfg(feature = "clouds")]
        {
            let left = self.cloud_rows.left_out.objects.iter().copied();
            self.refused.extend(left.map(Refused::Clouds));
        }
    }

    /// What no earlier call has returned of [`Self::note_rows`].
    pub fn take_rows(&mut self) -> impl Iterator<Item = Refused> {
        let rows = self.table.left_out.take().map(Refused::Instances);
        #[cfg(feature = "clouds")]
        let rows = rows.chain(self.cloud_rows.left_out.take().map(Refused::Clouds));
        rows
    }
}

impl Renderer {
    /// What has been left out since the last call because the GPU has no room for it, each
    /// mesh, instanced mesh and cloud once. `render` draws everything else and returns `Ok`.
    /// [`RenderList::refused`] of [`Self::list`] has all that is left out now.
    pub fn take_refused(&mut self) -> Vec<Refused> {
        #[cfg(feature = "clouds")]
        let clouds = self.cloud.iter_mut().flat_map(|c| c.refused.take());
        #[cfg(not(feature = "clouds"))]
        let clouds = std::iter::empty();
        clouds
            .chain(self.list.take_rows())
            .chain(lock_scene(&self.scene_gpu).pool.take_refused())
            .collect()
    }

    /// Write into `list` what is left out of the picture, for DevTools.
    pub fn note_refused(&self, list: &mut RenderList) {
        list.note_rows();
        list.refused
            .extend(lock_scene(&self.scene_gpu).pool.refused());
        #[cfg(feature = "clouds")]
        list.refused
            .extend(self.cloud.iter().flat_map(|c| c.refused.iter()));
    }
}

#[cfg(any(feature = "csm", feature = "hdr"))]
impl crate::lighting::LightingPipeline {
    /// What has been left out since the last call, each once: meshes, instances and clouds that
    /// the GPU has no room for, and wrong baked light. Also the meshes that are drawn whole for
    /// want of texture coordinates in their clusters. `render` draws everything else and returns `Ok`.
    /// [`RenderList::refused`] of [`Self::list`] has all that is left out now.
    pub fn take_refused(&mut self) -> Vec<Refused> {
        #[cfg(feature = "clouds")]
        let clouds = self.cloud.iter_mut().flat_map(|c| c.refused.take());
        #[cfg(not(feature = "clouds"))]
        let clouds = std::iter::empty();
        let shared = self.scene_gpu.clone();
        let mut gpu = lock_scene(&shared);
        #[cfg(feature = "advanced-lighting")]
        let whole = self.list.table.take_whole(&gpu.pool);
        let refused = clouds
            .chain(self.list.take_rows())
            .chain(gpu.pool.take_refused());
        #[cfg(feature = "advanced-lighting")]
        let refused = refused.chain(whole.into_iter().map(Refused::UntexturedClusters));
        #[cfg(feature = "baked-light")]
        let refused = {
            let wrong = self.extractor.baked.take_wrong().into_iter();
            refused.chain(wrong.chain(self.baked.live.take()).map(Refused::BakedLight))
        };
        refused.collect()
    }

    /// Write into `list` what is left out of the picture, for DevTools. Shadows kept from
    /// earlier frames are drawn again once something of it has found room.
    pub fn note_refused(
        &mut self,
        list: &mut RenderList,
        extractor: &mut crate::lighting::SceneLightingExtractor,
    ) {
        list.note_rows();
        let shared = self.scene_gpu.clone();
        let gpu = lock_scene(&shared);
        list.refused.extend(gpu.pool.refused());
        #[cfg(feature = "advanced-lighting")]
        {
            let whole = list.table.whole_in(&gpu.pool);
            list.refused.extend(whole.map(Refused::UntexturedClusters));
        }
        #[cfg(feature = "clouds")]
        list.refused
            .extend(self.cloud.iter().flat_map(|c| c.refused.iter()));
        #[cfg(feature = "baked-light")]
        list.refused.extend(
            extractor
                .baked
                .wrong
                .iter()
                .chain(&self.baked.live.why)
                .copied()
                .map(Refused::BakedLight),
        );
        extractor.telemetry.refused = list.refused.len() as u32;
        let lifted = gpu.pool.refused_meshes.lifted
            + gpu.pool.refused_clusters.lifted
            + list.table.left_out.lifted;
        if extractor.lifted != lifted {
            extractor.lifted = lifted;
            extractor.invalidate_static_shadows();
            #[cfg(feature = "local-shadows")]
            extractor.local_shadows.invalidate();
            #[cfg(feature = "csm")]
            {
                self.movable_layer_valid.fill(false);
            }
        }
    }
}
