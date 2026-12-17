//! Portable parent-first scene documents. A prefab captures hierarchy, local
//! transforms, visibility, world anchors, cameras, triggers, meshes and `Props`. Other runtime
//! components are deliberately not reflected: encode application state in
//! `Props` and rebuild it using the returned document-index → Object table.
//! Mesh geometry stays in the asset library; `MeshKey` identifies a complete
//! mesh prototype on disk, never a process-local pointer or object slot.
use crate::{
    geometry::Mesh,
    large_world::WorldPos,
    scene::{Object, Scene, SceneError, Transform, Trigger},
    view::{Camera, Projection},
};
use glam::{Quat, Vec3};
use std::{fmt, io::Read};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MeshKey(pub u64);
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Props(pub Vec<u8>);
#[derive(Clone)]
pub struct Node {
    pub parent: Option<usize>,
    pub name: String,
    pub local: Transform,
    pub visible: bool,
    pub anchor: Option<WorldPos>,
    pub camera: Option<Camera>,
    pub trigger: Option<Trigger>,
    pub mesh: Option<Mesh>,
    pub key: Option<MeshKey>,
    pub props: Option<Props>,
}
impl WorldPos {
    /// Check the edit before replacing its local baseline with the rounded
    /// projection. Afterwards a lost edit is indistinguishable from no edit.
    pub fn prefab_anchor(self, local: Vec3, origin: [f64; 3]) -> Result<Self, Error> {
        let previous = self.relative_to(origin);
        let resolved = self.with_local(local, origin);
        if !resolved.relative_to(origin).is_finite()
            || (0..3).any(|i| {
                // Undo the edit against the original baseline, not the scene
                // origin: a legitimate sub-f32 remainder can now be visible.
                let baseline = self.0[i] - f64::from(previous[i]);
                local[i] != previous[i]
                    && (resolved.0[i] == self.0[i] || (resolved.0[i] - baseline) as f32 != local[i])
            })
        {
            return Err(Error::Invalid);
        }
        Ok(resolved)
    }
}
impl Node {
    /// Local edits are relative to the prefab origin, not the destination scene.
    /// Keep the anchor's sub-f32 remainder on each axis.
    pub fn resolved_anchor(&self, origin: [f64; 3]) -> Option<WorldPos> {
        self.anchor
            .map(|wp| wp.with_local(self.local.position, origin))
    }
}
#[derive(Clone, Default)]
pub struct Prefab {
    pub background: Vec3,
    pub origin: [f64; 3],
    pub nodes: Vec<Node>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Scene(SceneError),
    Invalid,
    MissingKey,
    MissingMesh(MeshKey),
}
impl From<SceneError> for Error {
    fn from(value: SceneError) -> Self {
        Self::Scene(value)
    }
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "scene document: {self:?}")
    }
}
impl std::error::Error for Error {}

impl Prefab {
    /// `None` captures the entire level. Subtree roots keep their local TRS.
    pub fn capture(scene: &Scene, root: Option<Object>) -> Result<Self, Error> {
        let mut stack = Vec::with_capacity(32);
        let mut nodes = Vec::with_capacity(if root.is_some() { 16 } else { scene.len() });
        if let Some(id) = root {
            stack.push((id, None));
        } else {
            stack.reserve(scene.len());
            stack.extend(
                scene
                    .objects()
                    .filter(|&id| scene.graph.nodes[id.index()].parent.is_none())
                    .map(|id| (id, None)),
            );
            stack.reverse();
        }
        while let Some((id, parent)) = stack.pop() {
            let node = scene.node(id)?;
            let index = nodes.len();
            stack.extend(
                scene
                    .children(id)?
                    .iter()
                    .rev()
                    .map(|&child| (child, Some(index))),
            );
            let mut local = node.local;
            let anchor = if let Some(wp) = scene.get::<WorldPos>(id) {
                let resolved = wp.prefab_anchor(local.position, scene.origin)?;
                // A large edit can make the old rounding remainder visible
                // in f32. Store the new baseline so it isn't an edit again.
                local.position = resolved.relative_to(scene.origin);
                Some(resolved)
            } else {
                None
            };
            nodes.push(Node {
                parent,
                name: scene.graph.meta[id.index()].name.to_string(),
                local,
                visible: node.visible,
                anchor,
                camera: scene.get::<Camera>(id).copied(),
                trigger: scene.get::<Trigger>(id).copied(),
                mesh: scene.get::<Mesh>(id).cloned(),
                key: scene.get::<MeshKey>(id).copied(),
                props: scene.get::<Props>(id).cloned(),
            });
        }
        let doc = Self {
            background: scene.background,
            origin: scene.origin,
            nodes,
        };
        doc.validate()?;
        Ok(doc)
    }
    pub fn validate(&self) -> Result<(), Error> {
        if !self.background.is_finite()
            || !self.origin.into_iter().all(f64::is_finite)
            || self.nodes.len() > u32::MAX as usize
        {
            return Err(Error::Invalid);
        }
        for (i, n) in self.nodes.iter().enumerate() {
            if n.parent.is_some_and(|p| p >= i)
                || !n.local.position.is_finite()
                || !n.local.rotation.is_normalized()
                || !n.local.scale.is_finite()
                || n.camera.is_some_and(|c| c.projection_matrix(1.).is_err())
                || n.trigger
                    .is_some_and(|t| !t.half.is_finite() || t.half.min_element() < 0.)
                || (n.anchor.is_some() && n.parent.is_some())
            {
                return Err(Error::Invalid);
            }
            if let Some(anchor) = n.anchor {
                anchor.prefab_anchor(n.local.position, self.origin)?;
            }
        }
        Ok(())
    }
    /// Validate before changing the destination. Batch multiple instances then
    /// call `Scene::update_world` once. The destination keeps its own origin.
    pub fn instantiate(
        &self,
        scene: &mut Scene,
        parent: Option<Object>,
    ) -> Result<Vec<Object>, Error> {
        self.validate()?;
        if let Some(id) = parent {
            scene.node(id)?;
        }
        for n in &self.nodes {
            if let Some(wp) = n.resolved_anchor(self.origin) {
                if parent.is_some() {
                    return Err(SceneError::ParentedAnchor.into());
                }
                if !wp.relative_to(scene.origin).is_finite() {
                    return Err(Error::Invalid);
                }
            }
            if let Some(key) = n.key
                && n.mesh.is_none()
            {
                return Err(Error::MissingMesh(key));
            }
        }
        let grow = self.nodes.len().saturating_sub(scene.free.len());
        if grow > (Object::NO_SLOT as usize).saturating_sub(scene.graph.nodes.len()) {
            return Err(SceneError::Full.into());
        }
        scene.reserve(self.nodes.len());
        let mut ids = Vec::with_capacity(self.nodes.len());
        for n in &self.nodes {
            let id = match n.parent.map(|index| ids[index]).or(parent) {
                Some(p) => scene.child(p, &n.name)?.id(),
                None => scene.spawn(&n.name),
            };
            *scene.transform_mut(id)? = n.local;
            scene.set_visible(id, n.visible)?;
            if let Some(wp) = n.resolved_anchor(self.origin) {
                scene.insert(id, wp)?;
            }
            if let Some(camera) = n.camera {
                scene.insert(id, camera)?;
            }
            if let Some(trigger) = n.trigger {
                scene.insert(id, trigger)?;
            }
            if let Some(mesh) = &n.mesh {
                scene.insert(id, mesh.clone())?;
            }
            if let Some(key) = n.key {
                scene.insert(id, key)?;
            }
            if let Some(props) = &n.props {
                scene.insert(id, props.clone())?;
            }
            ids.push(id);
        }
        Ok(ids)
    }
    pub fn level(&self) -> Result<Scene, Error> {
        let mut scene = Scene::new();
        scene.origin = self.origin;
        scene.background = self.background;
        self.instantiate(&mut scene, None)?;
        scene.update_world();
        Ok(scene)
    }
    /// Little endian, fixed-width values, length-delimited UTF-8 and payloads.
    pub fn encode(&self) -> Result<Vec<u8>, Error> {
        self.validate()?;
        let mut size = 44;
        for n in &self.nodes {
            if n.mesh.is_some() && n.key.is_none() {
                return Err(Error::MissingKey);
            }
            size += 49
                + n.name.len()
                + 24 * usize::from(n.anchor.is_some())
                + 8 * usize::from(n.key.is_some())
                + 13 * usize::from(n.trigger.is_some())
                + n.camera.map_or(0, |c| match c.projection {
                    Projection::OrthographicOffCenter { .. } => 33,
                    _ => 21,
                })
                + n.props.as_ref().map_or(0, |p| 4 + p.0.len());
        }
        let mut out = Vec::with_capacity(size);
        out.extend(*b"VSC1");
        out.extend((self.nodes.len() as u32).to_le_bytes());
        for f in self.origin {
            out.extend(f.to_le_bytes());
        }
        for f in self.background.to_array() {
            out.extend(f.to_le_bytes());
        }
        for n in &self.nodes {
            out.extend(n.parent.map_or(0, |p| p as u32 + 1).to_le_bytes());
            out.push(
                u8::from(n.visible)
                    | (u8::from(n.anchor.is_some()) << 1)
                    | (u8::from(n.key.is_some()) << 2)
                    | (u8::from(n.props.is_some()) << 3)
                    | (u8::from(n.trigger.is_some()) << 4)
                    | (u8::from(n.camera.is_some()) << 5),
            );
            // Serialize the edited anchor and its matching baseline together.
            // The old anchor's remainder can change the nearest f32 position.
            let anchor = n.resolved_anchor(self.origin);
            let position = anchor.map_or(n.local.position, |wp| wp.relative_to(self.origin));
            for f in position
                .to_array()
                .into_iter()
                .chain(n.local.rotation.to_array())
                .chain(n.local.scale.to_array())
            {
                out.extend(f.to_le_bytes());
            }
            if let Some(wp) = anchor {
                for f in wp.0 {
                    out.extend(f.to_le_bytes());
                }
            }
            if let Some(key) = n.key {
                out.extend(key.0.to_le_bytes());
            }
            if let Some(trigger) = n.trigger {
                out.push(u8::from(trigger.interactive));
                for f in trigger.half.to_array() {
                    out.extend(f.to_le_bytes());
                }
            }
            if let Some(camera) = n.camera {
                out.extend(camera.layers.to_le_bytes());
                for f in [camera.near, camera.far, camera.lod_pixels] {
                    out.extend(f.to_le_bytes());
                }
                match camera.projection {
                    Projection::Perspective { fov } => {
                        out.push(0);
                        out.extend(fov.to_le_bytes());
                    }
                    Projection::Orthographic { height } => {
                        out.push(1);
                        out.extend(height.to_le_bytes());
                    }
                    Projection::OrthographicOffCenter {
                        left,
                        right,
                        top,
                        bottom,
                    } => {
                        out.push(2);
                        for f in [left, right, top, bottom] {
                            out.extend(f.to_le_bytes());
                        }
                    }
                }
            }
            for bytes in [
                Some(n.name.as_bytes()),
                n.props.as_ref().map(|p| p.0.as_slice()),
            ]
            .into_iter()
            .flatten()
            {
                out.extend(
                    u32::try_from(bytes.len())
                        .map_err(|_| Error::Invalid)?
                        .to_le_bytes(),
                );
                out.extend_from_slice(bytes);
            }
        }
        Ok(out)
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, Error> {
        Self::decode_with(bytes, |_| None)
    }
    pub fn decode_with(
        mut bytes: &[u8],
        mut resolve: impl FnMut(MeshKey) -> Option<Mesh>,
    ) -> Result<Self, Error> {
        if read(&mut bytes)? != *b"VSC1" {
            return Err(Error::Invalid);
        }
        let count = u32::from_le_bytes(read(&mut bytes)?) as usize;
        let origin = doubles(&mut bytes)?;
        let background = Vec3::from_array(floats(&mut bytes)?);
        if count > bytes.len() / 49 {
            return Err(Error::Invalid);
        }
        let mut nodes = Vec::with_capacity(count);
        for _ in 0..count {
            let parent = (u32::from_le_bytes(read(&mut bytes)?) as usize).checked_sub(1);
            let [flags] = read(&mut bytes)?;
            if flags > 63 {
                return Err(Error::Invalid);
            }
            let local = Transform {
                position: Vec3::from_array(floats(&mut bytes)?),
                rotation: Quat::from_array(floats(&mut bytes)?),
                scale: Vec3::from_array(floats(&mut bytes)?),
            };
            let anchor = if flags & 2 != 0 {
                Some(WorldPos(doubles(&mut bytes)?))
            } else {
                None
            };
            let key = if flags & 4 != 0 {
                Some(MeshKey(u64::from_le_bytes(read(&mut bytes)?)))
            } else {
                None
            };
            let trigger = if flags & 16 != 0 {
                let [interactive] = read(&mut bytes)?;
                if interactive > 1 {
                    return Err(Error::Invalid);
                }
                Some(Trigger {
                    interactive: interactive == 1,
                    half: Vec3::from_array(floats(&mut bytes)?),
                })
            } else {
                None
            };
            let camera = if flags & 32 != 0 {
                let layers = u32::from_le_bytes(read(&mut bytes)?);
                let [near, far, lod_pixels] = floats(&mut bytes)?;
                let projection = match read(&mut bytes)? {
                    [0] => Projection::Perspective {
                        fov: f32::from_le_bytes(read(&mut bytes)?),
                    },
                    [1] => Projection::Orthographic {
                        height: f32::from_le_bytes(read(&mut bytes)?),
                    },
                    [2] => {
                        let [left, right, top, bottom] = floats(&mut bytes)?;
                        Projection::OrthographicOffCenter {
                            left,
                            right,
                            top,
                            bottom,
                        }
                    }
                    _ => return Err(Error::Invalid),
                };
                Some(Camera {
                    projection,
                    near,
                    far,
                    layers,
                    lod_pixels,
                })
            } else {
                None
            };
            let name = std::str::from_utf8(blob(&mut bytes)?)
                .map_err(|_| Error::Invalid)?
                .to_owned();
            let props = if flags & 8 != 0 {
                Some(Props(blob(&mut bytes)?.to_vec()))
            } else {
                None
            };
            nodes.push(Node {
                parent,
                local,
                visible: flags & 1 != 0,
                anchor,
                key,
                name,
                props,
                mesh: None,
                trigger,
                camera,
            });
        }
        if !bytes.is_empty() {
            return Err(Error::Invalid);
        }
        let mut doc = Self {
            background,
            origin,
            nodes,
        };
        doc.validate()?;
        for node in &mut doc.nodes {
            if let Some(key) = node.key {
                node.mesh = Some(resolve(key).ok_or(Error::MissingMesh(key))?);
            }
        }
        Ok(doc)
    }
}
pub fn read<const N: usize>(input: &mut &[u8]) -> Result<[u8; N], Error> {
    let mut bytes = [0; N];
    input.read_exact(&mut bytes).map_err(|_| Error::Invalid)?;
    Ok(bytes)
}
pub fn floats<const N: usize>(input: &mut &[u8]) -> Result<[f32; N], Error> {
    let mut values = [0.; N];
    for f in &mut values {
        *f = f32::from_le_bytes(read(input)?);
    }
    Ok(values)
}
pub fn doubles(input: &mut &[u8]) -> Result<[f64; 3], Error> {
    let mut values = [0.; 3];
    for f in &mut values {
        *f = f64::from_le_bytes(read(input)?);
    }
    Ok(values)
}
pub fn blob<'a>(input: &mut &'a [u8]) -> Result<&'a [u8], Error> {
    let count = u32::from_le_bytes(read(input)?) as usize;
    input.split_off(..count).ok_or(Error::Invalid)
}
