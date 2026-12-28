//! Which objects get rows of an [`InstanceTable`] that may hold only so many.
//!
//! The choice depends on the scene and the limit alone, never on a camera or on earlier
//! frames, so views, shadows and culling, which all read the table, agree on it.
use super::InstanceTable;
#[cfg(feature = "clouds")]
use crate::cloud::SphereCloud;
use crate::{
    geometry::Mesh,
    scene::{Object, Scene},
    store::Column,
    three::InstancedMesh,
};
#[cfg(feature = "clouds")]
use std::collections::{HashMap, HashSet};

/// Objects without rows: the picture is drawn without them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoRows {
    /// The [`InstancedMesh`], or `None` for the last [`Mesh`] objects of the scene.
    pub object: Option<Object>,
    /// Rows that it needs: one for each instance or mesh.
    pub rows: usize,
    /// Rows that were free when its turn came.
    pub free: usize,
    /// Rows that the instance buffer of the GPU can hold.
    pub limit: usize,
}
impl std::fmt::Display for NoRows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            object,
            rows,
            free,
            limit,
        } = self;
        match object {
            Some(_) => write!(
                f,
                "an InstancedMesh of {rows} instances is not drawn: the GPU has room for {limit}, \
                 {free} of them free; split it into several InstancedMesh objects"
            ),
            None => write!(
                f,
                "{rows} meshes are not drawn: the GPU has room for {limit} instances; use fewer \
                 Mesh objects"
            ),
        }
    }
}

/// What a full [`InstanceTable`] leaves out.
#[derive(Clone, Debug, Default)]
pub struct LeftOut {
    pub objects: Vec<NoRows>,
    /// Rows of the `InstancedMesh` column without rows of the table, in order: too large ones
    /// and, while the scene has no room, hidden ones.
    pub skipped: Vec<u32>,
    /// How often [`Self::skipped`] changed. Showing or hiding an object can move the rows of
    /// others and keep their number.
    pub changes: u64,
    /// What [`Self::take`] has returned and what still is left out.
    pub told: Vec<Object>,
    pub told_meshes: usize,
    /// How often some of the last meshes got rows after all.
    pub lifted: u64,
}
impl LeftOut {
    /// What has a place again is told anew when it loses it.
    pub fn forget(&mut self) {
        let objects = &self.objects;
        self.told
            .retain(|told| objects.iter().any(|left| left.object == Some(*told)));
    }

    /// What no earlier call has returned. The last meshes come again only when they are more.
    pub fn take(&mut self) -> impl Iterator<Item = NoRows> + '_ {
        let (told, told_meshes) = (&mut self.told, &mut self.told_meshes);
        self.objects.iter().copied().filter(move |left| {
            let new = match left.object {
                Some(object) => !told.contains(&object),
                None => left.rows > *told_meshes,
            };
            if new {
                match left.object {
                    Some(object) => told.push(object),
                    None => *told_meshes = left.rows,
                }
            }
            new
        })
    }
}

/// What decides which object has which row. Whatever is stored by row is good for as long as
/// this stays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowStamp {
    pub scene: u32,
    pub meshes: u64,
    pub instanced: u64,
    pub rows: usize,
    /// [`LeftOut::changes`].
    pub changes: u64,
}

/// How the rows of a table are given out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowPlan {
    /// Rows of the `Mesh` column. They come first.
    pub base: usize,
    /// Rows of all placed [`InstancedMesh`] objects.
    pub instanced: usize,
    /// Rows for everything in the scene.
    pub wanted: usize,
    /// [`InstanceTable::row_limit`] at that time.
    pub limit: Option<usize>,
}

impl InstanceTable {
    pub fn row_stamp(&self) -> RowStamp {
        RowStamp {
            scene: self.scene_id,
            meshes: self.mesh_epoch,
            instanced: self.instanced_epoch,
            rows: self.len(),
            changes: self.left_out.changes,
        }
    }

    /// What the scene asks for: rows of `Mesh`, and of everything.
    pub fn wanted_rows(
        meshes: Option<&Column<Mesh>>,
        instanced: Option<&Column<InstancedMesh>>,
    ) -> [usize; 2] {
        let base = meshes.map_or(0, |m| m.ids.len());
        let extra = instanced.map_or(0, |c| c.values.iter().map(InstancedMesh::len).sum());
        [base, base + extra]
    }

    /// Whether the rows were given out for as many objects under the same limit.
    pub fn is_planned(&self, [base, wanted]: [usize; 2]) -> bool {
        let limit = self.row_limit;
        self.plan.limit == limit
            && self.plan.wanted == wanted
            && self.plan.base == limit.map_or(base, |limit| base.min(limit))
    }

    /// Give out the rows: to `Mesh` objects first, then to every [`InstancedMesh`] in the
    /// order of its column, whole or not at all. One that has no room does not keep a smaller
    /// one after it from being drawn. Hidden ones wait while there is not room for everything.
    pub fn plan_rows(
        &mut self,
        scene: &Scene,
        instanced: Option<&Column<InstancedMesh>>,
        [meshes, wanted]: [usize; 2],
    ) -> RowPlan {
        let left = &mut self.left_out;
        let before = left.objects.iter().find(|left| left.object.is_none());
        let before = before.map_or(0, |left| left.rows);
        left.objects.clear();
        let skipped = std::mem::take(&mut left.skipped);
        let mut plan = RowPlan {
            base: meshes,
            instanced: wanted - meshes,
            wanted,
            limit: self.row_limit,
        };
        if let Some(limit) = self.row_limit.filter(|&limit| wanted > limit) {
            plan.base = meshes.min(limit);
            plan.instanced = 0;
            if meshes > limit {
                left.objects.push(NoRows {
                    object: None,
                    rows: meshes - limit,
                    free: 0,
                    limit,
                });
            }
            let columns = instanced.map(|c| c.ids.iter().zip(&c.values));
            for (row, (&id, many)) in columns.into_iter().flatten().enumerate() {
                let (rows, free) = (many.len(), limit - plan.base - plan.instanced);
                let inherited = scene.graph.inherited.get(id.index());
                let shown = inherited.is_some_and(|&shown| shown != 0);
                if shown && rows <= free {
                    plan.instanced += rows;
                    continue;
                }
                left.skipped.push(row as u32);
                if shown {
                    left.objects.push(NoRows {
                        object: Some(id),
                        rows,
                        free,
                        limit,
                    });
                }
            }
        }
        left.forget();
        left.changes += u64::from(left.skipped != skipped);
        if plan.base == meshes {
            left.told_meshes = 0;
        }
        left.lifted += u64::from(meshes - plan.base < before);
        self.plan = plan;
        plan
    }
}

/// The clouds of a scene that a list may hold. All clouds of one shape have a place or none.
#[cfg(feature = "clouds")]
#[derive(Clone, Debug, Default)]
pub struct CloudRows {
    /// The most clouds that the list may have. `None`: as many as the scene needs.
    pub limit: Option<usize>,
    /// The keys of shapes without a place.
    pub refused: HashSet<usize>,
    /// Each with its first cloud as the object.
    pub left_out: LeftOut,
}
#[cfg(feature = "clouds")]
impl CloudRows {
    /// Nothing is left out any longer.
    pub fn clear(&mut self) {
        self.refused.clear();
        self.left_out.objects.clear();
        self.left_out.told.clear();
    }

    /// Give out the places in the order in which the shapes come in the scene, whatever a
    /// camera sees of them. Hidden and empty clouds need none.
    pub fn plan(&mut self, scene: &Scene, clouds: &Column<SphereCloud>) {
        self.refused.clear();
        self.left_out.objects.clear();
        if let Some(limit) = self.limit.filter(|&limit| clouds.ids.len() > limit) {
            let mut places = HashMap::with_capacity(16);
            let mut shapes: Vec<(usize, Object, usize)> = Vec::with_capacity(16);
            for (&id, cloud) in clouds.ids.iter().zip(&clouds.values) {
                if cloud.spheres().is_empty() || scene.slot_visible_world(id).is_none() {
                    continue;
                }
                let place = *places.entry(cloud.key()).or_insert_with(|| {
                    shapes.push((cloud.key(), id, 0));
                    shapes.len() - 1
                });
                shapes[place].2 += 1;
            }
            let mut free = limit;
            for (key, object, rows) in shapes {
                if rows <= free {
                    free -= rows;
                    continue;
                }
                self.refused.insert(key);
                self.left_out.objects.push(NoRows {
                    object: Some(object),
                    rows,
                    free,
                    limit,
                });
            }
        }
        self.left_out.forget();
    }
}
