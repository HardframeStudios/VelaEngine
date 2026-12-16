//! Per-view motion history for the lighting visibility buffer. The normal path
//! visits only rows in the instance table's most recent change log.
use crate::{
    geometry::Mesh,
    post::{MotionTransform, PostFrame},
    scene::{Object, Scene},
    view::{Instance, InstanceTable},
};
use glam::{Affine3A, Mat4};

#[derive(Clone, Copy)]
pub struct Pose {
    pub object: Object,
    pub rows: [[f32; 4]; 3],
}

#[derive(Default)]
pub struct MotionHistory {
    pub table_id: u32,
    pub version: u64,
    pub poses: Vec<Pose>,
    pub transforms: Vec<MotionTransform>,
}

impl MotionHistory {
    /// A row can change owner after swap-removal. Never interpret that as a
    /// high-velocity move; compare the complete generational object handle.
    pub fn capture(
        &mut self,
        scene: &Scene,
        table: &InstanceTable,
        frame: PostFrame,
        previous: Option<PostFrame>,
    ) {
        self.transforms.clear();
        let same_table = self.table_id == table.id && self.poses.len() == table.len();
        if same_table && self.version == table.version {
            return;
        }
        let incremental =
            same_table && self.version.wrapping_add(1) == table.version && !table.dirty.is_empty();
        self.table_id = table.id;
        self.version = table.version;
        let ids = scene
            .components
            .get::<Mesh>()
            .map_or(&[][..], |column| column.ids.as_slice());
        let pose = |row: usize| Pose {
            object: if row < table.base_mesh_rows {
                ids[row]
            } else {
                table.instanced_meta[row - table.base_mesh_rows].0
            },
            rows: table.instances[row].rows,
        };
        let Some(old) = previous.filter(|_| same_table) else {
            self.poses.clear();
            self.poses.reserve(table.len());
            self.poses.extend((0..table.len()).map(pose));
            return;
        };
        // glam uses SIMD on NEON/SSE2 and a portable scalar implementation elsewhere.
        let prev_clip = old.projection * old.view;
        let inv_clip = frame.view.inverse() * frame.projection.inverse();
        // A full table refresh need not mean the whole world moved. On a
        // rebuild, avoid reserving a second matrix for every stationary mesh.
        let candidates = if incremental {
            table.dirty.len()
        } else {
            table.len()
        };
        self.transforms.reserve(candidates.min(64));
        let mut update = |row: usize| {
            let current = pose(row);
            let prior = std::mem::replace(&mut self.poses[row], current);
            if prior.object != current.object
                || prior.rows == current.rows
                || !table.cx[row].is_finite()
            {
                return;
            }
            let old_world = Instance::world_from_rows(prior.rows);
            let world = table.instances[row].world();
            // Translation-only animation needs no per-object matrix inverse.
            let delta = if old_world.matrix3 == world.matrix3 {
                Affine3A::from_translation((old_world.translation - world.translation).into())
            } else {
                if world.matrix3.determinant() == 0. || old_world.matrix3.determinant() == 0. {
                    return;
                }
                old_world * world.inverse()
            };
            let previous_from_current = prev_clip * Mat4::from(delta) * inv_clip;
            if previous_from_current.is_finite() {
                self.transforms.push(MotionTransform {
                    row: row as u32,
                    previous_from_current,
                });
            }
        };
        if incremental {
            table.dirty.iter().for_each(|&row| update(row as usize));
        } else {
            (0..table.len()).for_each(update);
        }
    }
}
