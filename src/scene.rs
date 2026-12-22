//! Object hierarchy and open-ended, dense component columns.
use crate::store::Stores;
use glam::{Affine3A, Mat3, Quat, Vec3};
use std::{
    fmt,
    num::NonZeroU32,
    sync::atomic::{AtomicU32, Ordering},
};

/// An opaque identity scoped to one scene. Safe to keep across despawns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Object {
    pub scene: NonZeroU32,
    pub slot: u32,
    pub generation: u32,
}
impl Object {
    /// Slot reserved for handles that never name a node (see [`Scene::spawn`]).
    pub const NO_SLOT: u32 = u32::MAX;
    /// Stable across frames and unique across slot reuse and scene replacement.
    pub fn debug_id(self) -> String {
        format!("{}:{}:{}", self.scene, self.slot, self.generation)
    }
    pub fn index(self) -> usize {
        self.slot as usize
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SceneError {
    Missing(Object),
    Cycle,
    ParentedAnchor,
    /// Every object slot of the scene is in use or retired.
    Full,
}
impl fmt::Display for SceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing(id) => write!(f, "stale or foreign object {id:?}"),
            Self::ParentedAnchor => write!(f, "world anchors must be scene roots"),
            Self::Cycle => write!(f, "parenting would create a cycle"),
            Self::Full => write!(f, "object slots exhausted"),
        }
    }
}
impl std::error::Error for SceneError {}

/// World-axis half extents around the owner's world position. Keeping this
/// data separate from sensors lets level tools edit it without running events.
#[cfg(any(feature = "events", feature = "prefab"))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trigger {
    pub half: Vec3,
    pub interactive: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    pub position: Vec3,
    /// Unit quaternion. Use radians with `Quat::from_rotation_y`, etc.
    pub rotation: Quat,
    pub scale: Vec3,
}
impl Default for Transform {
    fn default() -> Self {
        Self::IDENTITY
    }
}
impl Transform {
    pub const IDENTITY: Self = Self {
        position: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
    };
    pub fn from_xyz(x: f32, y: f32, z: f32) -> Self {
        Self {
            position: Vec3::new(x, y, z),
            ..Self::IDENTITY
        }
    }
    pub const fn from_position(position: Vec3) -> Self {
        Self {
            position,
            ..Self::IDENTITY
        }
    }
    pub const fn from_rotation(rotation: Quat) -> Self {
        Self {
            rotation,
            ..Self::IDENTITY
        }
    }
    pub const fn from_scale(scale: Vec3) -> Self {
        Self {
            scale,
            ..Self::IDENTITY
        }
    }
    pub const fn from_position_rotation(position: Vec3, rotation: Quat) -> Self {
        Self {
            position,
            rotation,
            ..Self::IDENTITY
        }
    }
    /// Aim local -Z at a target in parent space. Coincident points leave rotation unchanged.
    pub fn look_at(&mut self, target: Vec3, up: Vec3) {
        let Some(back) = (self.position - target).try_normalize() else {
            return;
        };
        let right = up
            .cross(back)
            .try_normalize()
            .unwrap_or_else(|| back.any_orthonormal_vector());
        self.rotation =
            Quat::from_mat3(&Mat3::from_cols(right, back.cross(right), back)).normalize();
    }
    pub fn affine(self) -> Affine3A {
        Affine3A::from_scale_rotation_translation(self.scale, self.rotation, self.position)
    }
}

/// Cold hierarchy metadata split out of [`Node`] so hot transform sync stays <= 80 bytes/node.
#[derive(Default)]
pub struct NodeMeta {
    pub name: Box<str>,
    pub children: Vec<Object>,
    /// Index of this node in its parent's `children`.
    pub sibling: usize,
}

/// One hot slot of the hierarchy (`<= 80` bytes). World matrices live in [`Graph::worlds`],
/// inherited visibility in [`Graph::inherited`], and cold name/children links in [`Graph::meta`].
/// Public for tools; edit through [`Scene`] so dirty queues and generations stay consistent.
pub struct Node {
    pub generation: u32,
    pub live: bool,
    pub visible: bool,
    pub dirty: bool,
    pub parent: Option<Object>,
    pub local: Transform,
    /// Monotonic [`Graph::epoch`] at which this node was last synchronized.
    pub epoch: u64,
}
const _: () = assert!(size_of::<Node>() <= 80);

#[derive(Default)]
pub struct Graph {
    pub nodes: Vec<Node>,
    /// Slot-indexed cold metadata (`name`, `children`, `sibling`), 1:1 with `nodes`.
    pub meta: Vec<NodeMeta>,
    /// Slot-indexed dense world transforms (64 B = 1 cache line per slot) for fast extraction.
    pub worlds: Vec<Affine3A>,
    /// Slot-indexed inherited visibility flags (`1` visible, `0` hidden or dead).
    pub inherited: Vec<u8>,
    /// Slots updated during the most recent non-empty [`Graph::sync`] call.
    pub last_synced: Vec<u32>,
    /// Slots of the syncs before the last one, newest first, so a reader a few syncs behind can catch up.
    pub older_synced: [Vec<u32>; 3],
    pub dirty: Vec<Object>,
    pub stack: Vec<Object>,
    /// Incremented whenever [`Graph::sync`] updates one or more nodes.
    pub epoch: u64,
    /// Incremented whenever [`Scene::remove`] despawns any subtree.
    pub removals: u64,
}
impl Graph {
    #[inline]
    pub fn node(&self, id: Object) -> Option<&Node> {
        self.nodes
            .get(id.index())
            .filter(|n| n.live && n.generation == id.generation)
    }
    /// Set visibility of a live handle belonging to this graph.
    #[inline]
    pub fn set_visible(&mut self, id: Object, visible: bool) {
        if self.nodes[id.index()].visible != visible {
            self.nodes[id.index()].visible = visible;
            self.mark(id);
        }
    }
    /// Invariant: if a node is dirty its entire subtree is already queued.
    /// Traversing just the newly appended tail makes overlapping edits cheap.
    /// `id` and the handles below must be live: they index `nodes` directly.
    #[inline]
    pub fn mark(&mut self, id: Object) {
        if self.nodes[id.index()].dirty {
            return;
        }
        let mut cursor = self.dirty.len();
        self.dirty.push(id);
        while cursor < self.dirty.len() {
            let index = self.dirty[cursor].index();
            self.nodes[index].dirty = true;
            for &child in &self.meta[index].children {
                if !self.nodes[child.index()].dirty {
                    self.dirty.push(child)
                }
            }
            cursor += 1;
        }
    }
    /// Slots updated after `epoch`, possibly repeated. `None` when the history is too short.
    pub fn moved_since(&self, epoch: u64) -> Option<[&[u32]; 4]> {
        let lag = self.epoch.wrapping_sub(epoch);
        let all = [
            &self.last_synced,
            &self.older_synced[0],
            &self.older_synced[1],
            &self.older_synced[2],
        ];
        (lag <= 4).then(|| {
            std::array::from_fn(|i| {
                if (i as u64) < lag {
                    all[i].as_slice()
                } else {
                    &[]
                }
            })
        })
    }
    pub fn detach(&mut self, id: Object) {
        let idx = id.index();
        let Some(parent) = self.nodes[idx].parent.take() else {
            return;
        };
        let slot = self.meta[idx].sibling;
        let siblings = &mut self.meta[parent.index()].children;
        siblings.swap_remove(slot);
        if let Some(&other) = siblings.get(slot) {
            self.meta[other.index()].sibling = slot;
        }
    }
    pub fn attach(&mut self, id: Object, parent: Object) {
        let children = &mut self.meta[parent.index()].children;
        let slot = children.len();
        children.push(id);
        let idx = id.index();
        self.nodes[idx].parent = Some(parent);
        self.meta[idx].sibling = slot;
    }
    pub fn sync(&mut self) -> usize {
        if self.dirty.is_empty() {
            return 0;
        }
        self.epoch = self.epoch.wrapping_add(1);
        let epoch = self.epoch;
        self.older_synced.rotate_right(1);
        std::mem::swap(&mut self.older_synced[0], &mut self.last_synced);
        self.last_synced.clear();
        let mut count = 0;
        for i in 0..self.dirty.len() {
            let id = self.dirty[i];
            let idx = id.index();
            let Some(n) = self.nodes.get_mut(idx) else {
                continue;
            };
            if !n.live || n.generation != id.generation || !n.dirty {
                continue;
            }
            // Fast path for flat root nodes: no ancestor walk or stack push/pop.
            if n.parent.is_none() {
                let world = n.local.affine();
                let visible = n.visible;
                n.dirty = false;
                n.epoch = epoch;
                if let Some(slot_world) = self.worlds.get_mut(idx) {
                    *slot_world = world;
                }
                if let Some(slot_vis) = self.inherited.get_mut(idx) {
                    *slot_vis = u8::from(visible);
                }
                self.last_synced.push(id.slot);
                count += 1;
                continue;
            }
            // A child may have been edited before its parent. Resolve the chain once.
            let mut next = n.parent;
            self.stack.push(id);
            while let Some(anc) = next {
                let Some(an) = self.node(anc).filter(|an| an.dirty) else {
                    break;
                };
                next = an.parent;
                self.stack.push(anc);
            }
            while let Some(cur_id) = self.stack.pop() {
                let cur_idx = cur_id.index();
                let cn = &self.nodes[cur_idx];
                let mut world = cn.local.affine();
                let mut visible = cn.visible;
                if let Some(parent) = cn.parent {
                    let p_idx = parent.index();
                    world = self.worlds[p_idx] * world;
                    visible &= self.inherited[p_idx] != 0;
                }
                let cn = &mut self.nodes[cur_idx];
                cn.dirty = false;
                cn.epoch = epoch;
                if let Some(slot_world) = self.worlds.get_mut(cur_idx) {
                    *slot_world = world;
                }
                if let Some(slot_vis) = self.inherited.get_mut(cur_idx) {
                    *slot_vis = u8::from(visible);
                }
                self.last_synced.push(cur_id.slot);
                count += 1;
            }
        }
        self.dirty.clear();
        count
    }
}

/// Id of the next scene created in this process.
pub static NEXT_SCENE: AtomicU32 = AtomicU32::new(1);

pub struct Scene {
    /// Linear RGB behind everything `render(scene, camera)` draws, like three.js `scene.background`.
    pub background: Vec3,
    /// Double-precision floating world origin (`[0.0; 3]` by default; see [`crate::large_world`]).
    pub origin: [f64; 3],
    /// Incremented whenever [`Scene::rebase_origin`] shifts [`Scene::origin`].
    pub origin_generation: u64,
    pub id: NonZeroU32,
    pub graph: Graph,
    /// Retired slots ready for reuse.
    pub free: Vec<u32>,
    pub len: usize,
    pub components: Stores,
}
impl Default for Scene {
    fn default() -> Self {
        Self::new()
    }
}
impl Scene {
    /// Scene ids are unique among the last 2³²−1 scenes of the process: the
    /// counter wraps past zero instead of failing.
    pub fn new() -> Self {
        let id = loop {
            if let Some(id) = NonZeroU32::new(NEXT_SCENE.fetch_add(1, Ordering::Relaxed)) {
                break id;
            }
        };
        Self {
            background: Vec3::ZERO,
            origin: [0.0; 3],
            origin_generation: 0,
            id,
            graph: Graph::default(),
            free: vec![],
            len: 0,
            components: Stores::default(),
        }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn reserve(&mut self, additional: usize) {
        let grow = additional.saturating_sub(self.free.len());
        self.graph.nodes.reserve(grow);
        self.graph.meta.reserve(grow);
        self.graph.worlds.reserve(grow);
        self.graph.inherited.reserve(grow);
        self.graph.dirty.reserve(additional);
    }
    #[inline]
    pub fn contains(&self, id: Object) -> bool {
        id.scene == self.id && self.graph.node(id).is_some()
    }
    #[inline]
    pub fn node(&self, id: Object) -> Result<&Node, SceneError> {
        if id.scene == self.id
            && let Some(n) = self.graph.node(id)
        {
            return Ok(n);
        }
        Err(SceneError::Missing(id))
    }
    /// Creation cannot fail in practice. Should all 2³²−1 slots be taken, the
    /// result is a dead handle (`contains` is false, every edit reports
    /// `Missing`) and the scene is unchanged.
    pub fn spawn(&mut self, name: impl Into<String>) -> Object {
        let name: Box<str> = name.into().into_boxed_str();
        let slot = if let Some(slot) = self.free.pop() {
            let idx = slot as usize;
            let n = &mut self.graph.nodes[idx];
            n.live = true;
            n.visible = true;
            n.local = Transform::IDENTITY;
            n.dirty = true;
            self.graph.meta[idx].name = name;
            self.graph.worlds[idx] = Affine3A::IDENTITY;
            self.graph.inherited[idx] = 1;
            slot
        } else {
            let slot = match u32::try_from(self.graph.nodes.len()) {
                Ok(slot) if slot != Object::NO_SLOT => slot,
                _ => {
                    return Object {
                        scene: self.id,
                        slot: Object::NO_SLOT,
                        generation: 0,
                    };
                }
            };
            self.graph.nodes.push(Node {
                generation: 0,
                live: true,
                visible: true,
                dirty: true,
                parent: None,
                local: Transform::IDENTITY,
                epoch: 0,
            });
            self.graph.meta.push(NodeMeta {
                name,
                children: vec![],
                sibling: 0,
            });
            self.graph.worlds.push(Affine3A::IDENTITY);
            self.graph.inherited.push(1);
            slot
        };
        let id = Object {
            scene: self.id,
            slot,
            generation: self.graph.nodes[slot as usize].generation,
        };
        self.graph.dirty.push(id);
        self.len += 1;
        id
    }
    pub fn add(&mut self, name: impl Into<String>) -> Builder<'_> {
        let id = self.spawn(name);
        Builder { scene: self, id }
    }
    /// Validate first, then create and attach in O(1), even for deep hierarchies.
    pub fn child(
        &mut self,
        parent: Object,
        name: impl Into<String>,
    ) -> Result<Builder<'_>, SceneError> {
        self.node(parent)?;
        let id = self.spawn(name);
        if id.slot == Object::NO_SLOT {
            return Err(SceneError::Full);
        }
        self.graph.attach(id, parent);
        Ok(Builder { scene: self, id })
    }
    pub fn name(&self, id: Object) -> Option<&str> {
        self.node(id).ok()?;
        Some(self.graph.meta[id.index()].name.as_ref())
    }
    /// All live handles in slot order, including nodes without any components.
    pub fn objects(&self) -> impl Iterator<Item = Object> + '_ {
        self.graph
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.live)
            .map(|(slot, n)| Object {
                scene: self.id,
                slot: slot as u32,
                generation: n.generation,
            })
    }
    pub fn resolve_debug_id(&self, key: &str) -> Option<Object> {
        let slot = key.split(':').nth(1)?.parse::<u32>().ok()?;
        let node = self.graph.nodes.get(slot as usize)?;
        let id = Object {
            scene: self.id,
            slot,
            generation: node.generation,
        };
        (node.live && id.debug_id() == key).then_some(id)
    }
    pub fn local_visibility(&self, id: Object) -> Result<bool, SceneError> {
        Ok(self.node(id)?.visible)
    }
    pub fn component_names(&self, id: Object) -> impl Iterator<Item = &'static str> {
        self.components.component_names(id)
    }
    /// The first live object with this name, in slot order, like three.js `getObjectByName`.
    pub fn get_object_by_name(&self, name: &str) -> Option<Object> {
        self.graph
            .nodes
            .iter()
            .zip(&self.graph.meta)
            .enumerate()
            .find(|(_, (n, m))| n.live && m.name.as_ref() == name)
            .map(|(slot, (n, _))| Object {
                slot: slot as u32,
                generation: n.generation,
                scene: self.id,
            })
    }
    /// Visit `id` and then all of its descendants, parents first, like three.js `traverse`.
    pub fn traverse(&self, id: Object, mut visit: impl FnMut(Object)) -> Result<(), SceneError> {
        self.node(id)?;
        let mut inline = [id; 32];
        let mut inline_len = 1usize;
        let mut overflow = Vec::new();
        while inline_len > 0 || !overflow.is_empty() {
            let cur = if let Some(top) = overflow.pop() {
                top
            } else {
                inline_len -= 1;
                inline[inline_len]
            };
            visit(cur);
            if self.graph.node(cur).is_some() {
                for &child in self.graph.meta[cur.index()].children.iter().rev() {
                    if overflow.is_empty() && inline_len < inline.len() {
                        inline[inline_len] = child;
                        inline_len += 1;
                    } else {
                        overflow.push(child);
                    }
                }
            }
        }
        Ok(())
    }
    pub fn parent(&self, id: Object) -> Result<Option<Object>, SceneError> {
        Ok(self.node(id)?.parent)
    }
    pub fn children(&self, id: Object) -> Result<&[Object], SceneError> {
        self.node(id)?;
        Ok(&self.graph.meta[id.index()].children)
    }
    /// Keep local TRS. No mutation on error. `None` moves to the scene root.
    pub fn set_parent(&mut self, id: Object, parent: Option<Object>) -> Result<(), SceneError> {
        if self.node(id)?.parent == parent {
            return Ok(());
        }
        if parent.is_some() && self.get::<crate::large_world::WorldPos>(id).is_some() {
            return Err(SceneError::ParentedAnchor);
        }
        let mut p = parent;
        while let Some(a) = p {
            if a == id {
                return Err(SceneError::Cycle);
            }
            p = self.node(a)?.parent;
        }
        self.graph.detach(id);
        if let Some(p) = parent {
            self.graph.attach(id, p)
        }
        self.graph.mark(id);
        Ok(())
    }
    /// Despawn the entire subtree. Slot generations never wrap.
    pub fn remove(&mut self, id: Object) -> Result<usize, SceneError> {
        self.node(id)?;
        self.graph.detach(id);
        let before = self.len;
        self.graph.stack.push(id);
        while let Some(id) = self.graph.stack.pop() {
            let idx = id.index();
            let n = &mut self.graph.nodes[idx];
            let m = &mut self.graph.meta[idx];
            self.graph.stack.append(&mut m.children);
            n.parent = None;
            m.name = Box::from("");
            n.live = false;
            if let Some(vis) = self.graph.inherited.get_mut(idx) {
                *vis = 0;
            }
            self.len -= 1;
            if let Some(g) = n.generation.checked_add(1) {
                n.generation = g;
                self.free.push(id.slot)
            }
            self.components.erase(id);
        }
        self.graph.removals = self.graph.removals.wrapping_add(1);
        Ok(before - self.len)
    }
    #[inline]
    pub fn transform(&self, id: Object) -> Result<&Transform, SceneError> {
        Ok(&self.node(id)?.local)
    }
    #[inline]
    pub fn transform_mut(&mut self, id: Object) -> Result<&mut Transform, SceneError> {
        self.node(id)?;
        self.graph.mark(id);
        Ok(&mut self.graph.nodes[id.index()].local)
    }
    #[inline]
    pub fn set_visible(&mut self, id: Object, visible: bool) -> Result<(), SceneError> {
        self.node(id)?;
        self.graph.set_visible(id, visible);
        Ok(())
    }
    /// Refresh inherited visibility, matrices, and slot-ordered component compaction.
    /// Returns number of recomputed nodes.
    pub fn update_world(&mut self) -> usize {
        self.components.compact();
        self.graph.sync()
    }
    #[inline]
    pub fn is_dirty(&self) -> bool {
        !self.graph.dirty.is_empty()
    }
    /// Returns `None` for stale, foreign or not-yet-updated objects.
    #[inline]
    pub fn world_matrix(&self, id: Object) -> Option<Affine3A> {
        let n = self.node(id).ok()?;
        (!n.dirty).then(|| self.graph.worlds[id.index()])
    }
    /// Extraction fast path: the world matrix of the node in `id`'s slot, without
    /// checking scene, generation, liveness or dirtiness. Only meaningful for ids
    /// taken from a component column of a clean scene (those are always live).
    #[inline]
    pub fn slot_world(&self, id: Object) -> Option<&Affine3A> {
        self.graph.worlds.get(id.index())
    }
    /// Like [`Scene::slot_world`], but `None` for an invisible node.
    #[inline]
    pub fn slot_visible_world(&self, id: Object) -> Option<&Affine3A> {
        let idx = id.index();
        (*self.graph.inherited.get(idx)? != 0)
            .then(|| self.graph.worlds.get(idx))
            .flatten()
    }
    #[inline]
    pub fn is_visible(&self, id: Object) -> bool {
        self.node(id)
            .is_ok_and(|n| !n.dirty && self.graph.inherited[id.index()] != 0)
    }
    pub fn insert<T: Send + Sync + 'static>(
        &mut self,
        id: Object,
        value: T,
    ) -> Result<Option<T>, SceneError> {
        let node = self.node(id)?;
        if let Some(wp) =
            (&value as &dyn std::any::Any).downcast_ref::<crate::large_world::WorldPos>()
        {
            if node.parent.is_some() {
                return Err(SceneError::ParentedAnchor);
            }
            self.transform_mut(id)?.position = wp.relative_to(self.origin);
        }
        Ok(self.components.insert(id, value))
    }
    pub fn take<T: 'static>(&mut self, id: Object) -> Option<T> {
        self.components.get_mut::<T>()?.remove(id)
    }
    #[inline]
    pub fn get<T: 'static>(&self, id: Object) -> Option<&T> {
        self.components.get::<T>()?.get(id)
    }
    #[inline]
    pub fn get_mut<T: 'static>(&mut self, id: Object) -> Option<&mut T> {
        self.components.get_mut::<T>()?.get_mut(id)
    }
    pub fn iter<T: 'static>(&self) -> impl Iterator<Item = (Object, &T)> {
        self.components
            .get::<T>()
            .into_iter()
            .flat_map(|c| c.ids.iter().copied().zip(&c.values))
    }
    pub fn iter_mut<T: 'static>(&mut self) -> impl Iterator<Item = (Object, &mut T)> {
        self.components.get_mut::<T>().into_iter().flat_map(|c| {
            c.bump_epoch();
            c.ids.iter().copied().zip(&mut c.values)
        })
    }
    /// One type lookup for the entire loop; no per-object hash probes.
    pub fn animate<T: 'static>(&mut self, mut visit: impl FnMut(Object, &mut Transform, &mut T)) {
        if let Some(col) = self.components.get_mut::<T>() {
            if !col.ids.is_empty() {
                col.bump_epoch();
            }
            for (&id, value) in col.ids.iter().zip(&mut col.values) {
                self.graph.mark(id);
                visit(id, &mut self.graph.nodes[id.index()].local, value);
            }
        }
    }
}

/// Fluent edits on a freshly created object. Creation is immediate, not deferred.
pub struct Builder<'a> {
    pub scene: &'a mut Scene,
    pub id: Object,
}
impl Builder<'_> {
    /// The fresh node is still queued as dirty, so no marking is needed.
    /// `None` only for the dead handle of an exhausted scene.
    pub fn local(&mut self) -> Option<&mut Transform> {
        let node = self.scene.graph.nodes.get_mut(self.id.index())?;
        Some(&mut node.local)
    }
    pub fn at(mut self, x: f32, y: f32, z: f32) -> Self {
        if let Some(t) = self.local() {
            t.position = Vec3::new(x, y, z);
        }
        self
    }
    pub fn at_position(mut self, position: Vec3) -> Self {
        if let Some(t) = self.local() {
            t.position = position;
        }
        self
    }
    pub fn transform(mut self, transform: Transform) -> Self {
        if let Some(t) = self.local() {
            *t = transform;
        }
        self
    }
    pub fn scale(mut self, v: Vec3) -> Self {
        if let Some(t) = self.local() {
            t.scale = v;
        }
        self
    }
    pub fn rotate(mut self, q: Quat) -> Self {
        if let Some(t) = self.local() {
            t.rotation = q;
        }
        self
    }
    pub fn look_at(mut self, target: Vec3) -> Self {
        if let Some(t) = self.local() {
            t.look_at(target, Vec3::Y);
        }
        self
    }
    pub fn with<T: Send + Sync + 'static>(self, component: T) -> Self {
        if self.id.slot != Object::NO_SLOT {
            let _ = self.scene.insert(self.id, component);
        }
        self
    }
    pub fn id(self) -> Object {
        self.id
    }
}
