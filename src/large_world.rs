//! Stage 4 camera-relative large-world coordinates (`f64` [`WorldPos`] + quantized
//! floating-origin [`Scene::rebase_origin`]) eliminating `f32` jitter at planetary scales
//! while preserving zero per-frame instance uploads inside each origin cell.

use crate::{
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
        let wp = WorldPos(world_pos);
        let local = wp.relative_to(self.origin);
        self.transform_mut(id)?.position = local;
        self.insert(id, wp)?;
        Ok(())
    }

    /// Query an entity's double-precision world position (exact [`WorldPos`] if attached,
    /// otherwise `scene.origin + world_matrix.translation`).
    pub fn world_pos(&self, id: Object) -> Option<[f64; 3]> {
        if let Some(wp) = self.get::<WorldPos>(id) {
            return Some(wp.0);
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
    /// rebases every live [`WorldPos`] entity's `Transform::position` in `f64`.
    pub fn rebase_origin(&mut self, anchor: [f64; 3], quantum: f64) -> bool {
        let snap = |v: f64| {
            if quantum > 0.0 && quantum.is_finite() {
                (v / quantum).round() * quantum
            } else {
                v
            }
        };
        let snapped = [snap(anchor[0]), snap(anchor[1]), snap(anchor[2])];
        if snapped == self.origin {
            return false;
        }
        self.origin = snapped;
        self.origin_generation = self.origin_generation.wrapping_add(1);
        if let Some(col) = self.components.get::<WorldPos>() {
            let ids = col.ids.clone();
            let vals = col.values.clone();
            for (id, wp) in ids.into_iter().zip(vals) {
                if let Some(node) = self.graph.nodes.get_mut(id.index())
                    && node.live
                    && node.generation == id.generation
                {
                    node.local.position = wp.relative_to(snapped);
                    self.graph.mark(id);
                }
            }
        }
        true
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
