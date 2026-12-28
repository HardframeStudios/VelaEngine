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

/// `point` moved by `shift`, rounded once.
pub fn shifted(point: Vec3, shift: [f64; 3]) -> Vec3 {
    Vec3::from_array(std::array::from_fn(|i| {
        (f64::from(point[i]) + shift[i]) as f32
    }))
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

    /// Whether [`Scene::rebase_origin`] moves this object: its topmost parent, or it itself, has a
    /// [`WorldPos`].
    pub fn is_anchored(&self, mut id: Object) -> bool {
        while let Ok(node) = self.node(id) {
            match node.parent {
                Some(parent) => id = parent,
                None => return self.get::<WorldPos>(id).is_some(),
            }
        }
        false
    }

    /// Snap [`Scene::origin`] to a `quantum`-sized grid around `anchor` (e.g. `1024.0` m).
    ///
    /// Returns `false` with zero work and zero dirty nodes when `anchor` stays within the
    /// active origin cell. When crossing into a new cell, shifts [`Scene::origin`], increments
    /// [`Scene::origin_generation`] (triggering automatic shadow cache invalidation), and
    /// rebases every live [`WorldPos`] entity's `Transform::position` in `f64`. The targets of
    /// lights that move with it ([`Scene::is_anchored`]) move along, so they shine the same way.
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
        let shift = std::array::from_fn(|i| old[i] - snapped[i]);
        self.shift_targets(shift, |sun: &mut DirectionalLight| Some(&mut sun.target));
        self.shift_targets(shift, |spot: &mut SpotLight| spot.target.as_mut());
        true
    }

    /// Move the point that `target` finds in every anchored `T` by `shift`.
    pub fn shift_targets<T: 'static>(
        &mut self,
        shift: [f64; 3],
        target: impl Fn(&mut T) -> Option<&mut Vec3>,
    ) {
        let count = self.components.get::<T>().map_or(0, |col| col.ids.len());
        for row in 0..count {
            let id = self.components.get::<T>().map(|col| col.ids[row]);
            if let Some(id) = id.filter(|&id| self.is_anchored(id))
                && let Some(point) = self.get_mut::<T>(id).and_then(&target)
            {
                *point = shifted(*point, shift);
            }
        }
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
