//! Stage 4 camera-relative large-world coordinates (`f64` [`WorldPos`] + quantized
//! floating-origin [`Scene::rebase_origin`]) eliminating `f32` jitter at planetary scales
//! while preserving zero per-frame instance uploads inside each origin cell.

use crate::{
    lights::{DirectionalLight, SpotLight},
    scene::{Builder, Object, Scene, SceneError},
    view::{Hit, RenderList},
};
use glam::Vec3;

/// Double-precision absolute world coordinate `[x, y, z]` for large-world entities.
/// When [`Scene::rebase_origin`] shifts [`Scene::origin`], every live entity carrying
/// [`WorldPos`] automatically updates its local `f32` [`crate::scene::Transform::position`]
/// to `(world_pos - scene.origin)` in `f64` before narrowing to `f32`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WorldPos(pub [f64; 3]);

impl WorldPos {
    /// Fold only local edits into the anchor, preserving its sub-f32 remainder.
    pub fn with_local(self, local: Vec3, origin: [f64; 3]) -> Self {
        let previous = self.relative_to(origin);
        Self(std::array::from_fn(|i| {
            let old = f64::from(previous[i]);
            let new = f64::from(local[i]);
            // When moving from far away to near the origin, subtract the
            // large old offset first so the small new offset isn't rounded out.
            if new.abs() < old.abs() * 0.5 {
                (self.0[i] - old) + new
            } else {
                self.0[i] + (new - old)
            }
        }))
    }

    pub fn new(x: f64, y: f64, z: f64) -> Self {
        Self([x, y, z])
    }

    #[inline]
    pub fn relative_to(self, origin: [f64; 3]) -> Vec3 {
        Vec3::new(
            (self.0[0] - origin[0]) as f32,
            (self.0[1] - origin[1]) as f32,
            (self.0[2] - origin[2]) as f32,
        )
    }
}

impl Scene {
    /// Spawn a node anchored at high-precision double-precision world coordinates `world_pos`.
    pub fn spawn_at_world(&mut self, name: impl Into<String>, world_pos: [f64; 3]) -> Builder<'_> {
        let wp = WorldPos(world_pos);
        let local = wp.relative_to(self.origin);
        self.add(name).at(local.x, local.y, local.z).with(wp)
    }

    /// Assign or update an entity's double-precision world coordinate and sync its local `Transform`.
    pub fn set_world_pos(&mut self, id: Object, world_pos: [f64; 3]) -> Result<(), SceneError> {
        self.insert(id, WorldPos(world_pos))?;
        Ok(())
    }

    /// Query an entity's double-precision world position (exact [`WorldPos`] if attached,
    /// otherwise `scene.origin + world_matrix.translation`).
    pub fn world_pos(&self, id: Object) -> Option<[f64; 3]> {
        if let Some(wp) = self.get::<WorldPos>(id) {
            let actual = self.graph.nodes.get(id.index())?.local.position;
            return Some(wp.with_local(actual, self.origin).0);
        }
        self.world_matrix(id).map(|w| {
            let t = Vec3::from(w.translation);
            [
                self.origin[0] + f64::from(t.x),
                self.origin[1] + f64::from(t.y),
                self.origin[2] + f64::from(t.z),
            ]
        })
    }

    /// Snap [`Scene::origin`] to a `quantum`-sized grid around `anchor` (e.g. `1024.0` m).
    ///
    /// Returns `false` with zero work and zero dirty nodes when `anchor` stays within the
    /// active origin cell. When crossing into a new cell, shifts [`Scene::origin`], increments
    /// [`Scene::origin_generation`] (triggering automatic shadow cache invalidation), and
    /// rebases every live [`WorldPos`] entity's `Transform::position` in `f64`. Targets of
    /// spot lights shift too: they are points of the world. The target of a directional light
    /// shifts only if the light does (see [`Scene::is_anchored`]), so its direction stays.
    pub fn rebase_origin(&mut self, anchor: [f64; 3], quantum: f64) -> bool {
        if !quantum.is_finite() || !anchor.into_iter().all(f64::is_finite) {
            return false;
        }
        let snap = |v: f64| {
            if quantum > 0.0 && quantum.is_finite() {
                (v / quantum).round() * quantum
            } else {
                v
            }
        };
        // Keep a dead band around half-cell boundaries to avoid rebase thrash.
        let snapped = std::array::from_fn(|i| {
            if (anchor[i] - self.origin[i]).abs() <= quantum * 0.6 {
                self.origin[i]
            } else {
                snap(anchor[i])
            }
        });
        if snapped == self.origin || !snapped.into_iter().all(f64::is_finite) {
            return false;
        }
        let old = self.origin;
        self.origin = snapped;
        self.origin_generation = self.origin_generation.wrapping_add(1);
        if let Some(col) = self.components.get_mut::<WorldPos>() {
            for (&id, wp) in col.ids.iter().zip(&mut col.values) {
                if let Some(node) = self.graph.nodes.get_mut(id.index())
                    && node.live
                    && node.generation == id.generation
                {
                    if node.parent.is_some() {
                        continue;
                    }
                    *wp = wp.with_local(node.local.position, old);
                    node.local.position = wp.relative_to(snapped);
                    self.graph.mark(id);
                }
            }
        }
        let delta = Vec3::new(
            (snapped[0] - old[0]) as f32,
            (snapped[1] - old[1]) as f32,
            (snapped[2] - old[2]) as f32,
        );
        if delta.is_finite() && delta != Vec3::ZERO {
            // A sun that stays keeps its target, or its light would turn.
            let suns = self.components.get::<DirectionalLight>();
            for row in 0..suns.map_or(0, |col| col.ids.len()) {
                let suns = self.components.get::<DirectionalLight>();
                if let Some(&id) = suns.and_then(|col| col.ids.get(row))
                    && self.is_anchored(id)
                    && let Some(light) = self.get_mut::<DirectionalLight>(id)
                {
                    light.target -= delta;
                }
            }
            if let Some(col) = self.components.get_mut::<SpotLight>() {
                let mut touched = false;
                for (&id, light) in col.ids.iter().zip(&mut col.values) {
                    if let Some(node) = self.graph.nodes.get(id.index())
                        && node.live
                        && node.generation == id.generation
                        && let Some(target) = &mut light.target
                    {
                        *target -= delta;
                        touched = true;
                    }
                }
                if touched {
                    col.bump_epoch();
                }
            }
        }
        true
    }

    /// Whether [`Scene::rebase_origin`] moves the object: its root has a [`WorldPos`].
    pub fn is_anchored(&self, id: Object) -> bool {
        let mut root = id;
        while let Ok(Some(parent)) = self.parent(root) {
            root = parent;
        }
        self.get::<WorldPos>(root).is_some()
    }
}

impl RenderList {
    /// Convert a local/origin-relative [`Hit`] position back to absolute double-precision world space.
    #[inline]
    pub fn world_hit_position(&self, hit: &Hit, scene: &Scene) -> [f64; 3] {
        [
            scene.origin[0] + f64::from(hit.position.x),
            scene.origin[1] + f64::from(hit.position.y),
            scene.origin[2] + f64::from(hit.position.z),
        ]
    }
}
