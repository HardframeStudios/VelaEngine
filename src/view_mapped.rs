//! Meshes that a material with maps draws whole, for the clusters of their hierarchy have no
//! texture coordinates.
use super::{
    InstanceTable, RenderList,
    kinds::{MeshKind, MeshKinds},
    rows::RowStamp,
};
use crate::{
    geometry::{Geometry, Mesh},
    gpu::GeometryPool,
    scene::Object,
    store::Column,
    texture::MaterialTable,
    three::InstancedMesh,
};
use std::{collections::HashMap, sync::Arc};

/// A mesh whose material has maps cannot be drawn from the pages of its cluster hierarchy: they
/// have no texture coordinates, and every map would be read at one point. A build without the
/// Cargo feature `textured-geometry` does not read them, and a hierarchy made before
/// [`Geometry::with_uvs`] has none. The whole mesh is drawn, with its maps.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct UntexturedClusters {
    /// The first of the objects with this mesh and material.
    pub object: Option<Object>,
    /// `Mesh::material_id`, or `Mesh::base_map` of a mesh without one.
    pub material: u32,
    /// Triangles of the most detailed level in all objects and instances with this mesh and
    /// material: what every frame draws when all of them are in view and near.
    pub triangles: u64,
}
impl std::fmt::Display for UntexturedClusters {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let fix = if cfg!(feature = "textured-geometry") {
            "build the clusters after `Geometry::with_uvs`"
        } else {
            "enable the Cargo feature `textured-geometry`"
        };
        let Self {
            material,
            triangles,
            ..
        } = self;
        write!(
            f,
            "material {material} has maps, but the clusters of the mesh have no texture \
             coordinates: only the whole mesh shows the maps, up to {triangles} triangles in \
             every frame; {fix}"
        )
    }
}
impl std::error::Error for UntexturedClusters {}

/// Which materials read maps from the texture coordinates of the mesh.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MappedMaterials {
    /// By `Mesh::material_id`. `false` for one that blends: it draws the whole mesh anyway.
    pub entries: Vec<bool>,
    /// Layers for `Mesh::base_map` of meshes without a material.
    pub layers: u32,
}
impl MappedMaterials {
    pub fn new(table: &MaterialTable) -> Self {
        let reads = |m: &crate::texture::PbrMaterial| m.has_maps() && !m.alpha.blends();
        Self {
            entries: table.entries.iter().map(reads).collect(),
            layers: table.base.texture.depth_or_array_layers(),
        }
    }

    /// The material or layer that a mesh with these ids reads maps of.
    #[inline]
    pub fn read_by(&self, material_id: Option<u32>, base_map: Option<u32>) -> Option<u32> {
        match material_id {
            Some(id) => self.entries.get(id as usize)?.then_some(id),
            None => base_map.filter(|&layer| layer < self.layers),
        }
    }

    /// Whether `mesh` is drawn whole although it asks for clusters.
    pub fn draws_whole(&self, mesh: &Mesh) -> bool {
        mesh.use_clusters
            && self.read_by(mesh.material_id, mesh.base_map).is_some()
            && (loses_uvs(&mesh.geometry) || mesh.lods().any(|(_, level)| loses_uvs(level)))
    }
}

/// Whether the geometry has texture coordinates and the pages of its hierarchy do not.
pub fn loses_uvs(geometry: &Geometry) -> bool {
    geometry.uvs().is_some()
        && geometry.dag().is_some_and(|dag| {
            #[cfg(feature = "textured-geometry")]
            let kept = dag.clusters.first().is_none_or(|c| c.has_uvs());
            #[cfg(not(feature = "textured-geometry"))]
            let kept = dag.clusters.is_empty();
            !kept
        })
}

/// What [`InstanceTable`] knows of the meshes that are drawn whole.
#[derive(Clone, Debug, Default)]
pub struct DrawnWhole {
    /// The rows that [`Self::meshes`] was made from.
    pub stamp: Option<RowStamp>,
    pub meshes: Vec<WholeMesh>,
    /// What [`InstanceTable::take_whole`] has returned and what is still there.
    pub told: Vec<(usize, u32)>,
}

#[derive(Clone, Copy, Debug)]
pub struct WholeMesh {
    /// [`Geometry::key`] of the most detailed level.
    pub geometry: usize,
    /// Index of the first kind with this geometry and material.
    pub kind: u32,
    pub why: UntexturedClusters,
}
impl WholeMesh {
    /// Whether `pool` has it. One that it has no room for is a
    /// [`Refused::Mesh`](crate::gpu::Refused::Mesh), and one that was never in view costs nothing.
    pub fn is_in(&self, kinds: &MeshKinds, pool: &GeometryPool) -> bool {
        let Some(kind) = kinds.kinds.get(self.kind as usize) else {
            return false;
        };
        let mut keys = kind.levels.iter().map(|level| level.geometry.key());
        let there = |key| pool.slot(key).is_some_and(|slot| slot.index_count > 0);
        let refused = |key| pool.refused_meshes.map.contains_key(&key);
        keys.clone().any(there) && !keys.any(refused)
    }
}

impl MeshKinds {
    /// Decide whether `kind` is drawn by clusters.
    pub fn choose_clusters(mapped: Option<&MappedMaterials>, kind: &mut MeshKind) {
        let key = &kind.key;
        kind.whole_for = mapped
            .filter(|_| key.use_clusters)
            .and_then(|mapped| mapped.read_by(key.material_id, key.base_map))
            .filter(|_| kind.levels.iter().any(|level| loses_uvs(&level.geometry)));
        kind.use_clusters = key.use_clusters && kind.whole_for.is_none();
    }
}

impl InstanceTable {
    /// Draw what loses its maps by clusters whole from now on. `None`: draw all by clusters.
    pub fn set_mapped(&mut self, mapped: Option<&Arc<MappedMaterials>>) {
        let kinds = &mut self.kinds;
        if kinds.mapped.as_ref().map(Arc::as_ptr) == mapped.map(Arc::as_ptr) {
            return;
        }
        kinds.mapped = mapped.cloned();
        kinds.whole = 0;
        for kind in &mut kinds.kinds {
            MeshKinds::choose_clusters(mapped.map(Arc::as_ref), kind);
            kinds.whole += usize::from(kind.whole_for.is_some());
        }
        self.drawn_whole.stamp = None;
    }

    /// Bring [`Self::drawn_whole`] up to date with the rows. The columns are those of the scene.
    #[inline]
    pub fn note_whole(
        &mut self,
        meshes: Option<&Column<Mesh>>,
        instanced: Option<&Column<InstancedMesh>>,
    ) {
        if self.kinds.whole > 0 || !self.drawn_whole.meshes.is_empty() {
            self.find_whole(meshes, instanced);
        }
    }

    pub fn find_whole(
        &mut self,
        meshes: Option<&Column<Mesh>>,
        instanced: Option<&Column<InstancedMesh>>,
    ) {
        let stamp = Some(self.row_stamp());
        let found = &mut self.drawn_whole;
        if found.stamp == stamp {
            return;
        }
        found.stamp = stamp;
        found.meshes.clear();
        let kinds = &self.kinds.kinds;
        let mut known = HashMap::with_capacity(self.kinds.whole);
        for (index, kind) in kinds.iter().enumerate() {
            let (Some(material), Some(base)) = (kind.whole_for, kind.levels.first()) else {
                continue;
            };
            let geometry = base.geometry.key();
            let at = *known.entry((geometry, material)).or_insert_with(|| {
                found.meshes.push(WholeMesh {
                    geometry,
                    kind: index as u32,
                    why: UntexturedClusters {
                        object: None,
                        material,
                        triangles: 0,
                    },
                });
                found.meshes.len() - 1
            });
            found.meshes[at].why.triangles +=
                u64::from(kind.rows) * (base.geometry.indices().len() / 3) as u64;
        }
        found
            .told
            .retain(|&(geometry, material)| known.contains_key(&(geometry, material)));
        let mut left = found.meshes.len();
        for (row, &kind) in self.kind.iter().enumerate() {
            if left == 0 {
                break;
            }
            let kind = &kinds[kind as usize];
            let (Some(material), Some(base)) = (kind.whole_for, kind.levels.first()) else {
                continue;
            };
            let Some(&at) = known.get(&(base.geometry.key(), material)) else {
                continue;
            };
            let object = &mut found.meshes[at].why.object;
            if object.is_none() {
                *object = match row.checked_sub(self.base_mesh_rows) {
                    Some(at) if instanced.is_some() => {
                        self.instanced_meta.get(at).map(|&(id, _)| id)
                    }
                    _ => meshes.and_then(|meshes| meshes.ids.get(row).copied()),
                };
                left -= 1;
            }
        }
    }

    /// The meshes that `pool` has whole for want of texture coordinates in their clusters.
    pub fn whole_in(&self, pool: &GeometryPool) -> impl Iterator<Item = UntexturedClusters> {
        let meshes = self.drawn_whole.meshes.iter();
        meshes
            .filter(|mesh| mesh.is_in(&self.kinds, pool))
            .map(|mesh| mesh.why)
    }

    /// Those of [`Self::whole_in`] that no earlier call has returned.
    pub fn take_whole(&mut self, pool: &GeometryPool) -> Vec<UntexturedClusters> {
        let DrawnWhole { meshes, told, .. } = &mut self.drawn_whole;
        let new = meshes.iter().filter(|mesh| {
            let key = (mesh.geometry, mesh.why.material);
            let new = !told.contains(&key) && mesh.is_in(&self.kinds, pool);
            if new {
                told.push(key);
            }
            new
        });
        new.map(|mesh| mesh.why).collect()
    }
}

impl RenderList {
    /// The first mesh in the list that would lose its maps, for a list that was captured without
    /// [`LightingMaterials::fit_clusters`](crate::lighting::materials::LightingMaterials::fit_clusters).
    pub fn find_untextured(&self, mapped: &MappedMaterials) -> Option<UntexturedClusters> {
        let table = &self.table;
        table.kinds.kinds.iter().enumerate().find_map(|(i, kind)| {
            let material = mapped
                .read_by(kind.key.material_id, kind.key.base_map)
                .filter(|_| kind.use_clusters)?;
            if !kind.levels.iter().any(|level| loses_uvs(&level.geometry)) {
                return None;
            }
            let of_kind = |row: &u32| table.kind[(row & super::lod::ROW_MASK) as usize] == i as u32;
            let shown = self.rows().iter().position(of_kind);
            let triangles = kind.levels[0].geometry.indices().len() / 3;
            Some(UntexturedClusters {
                object: shown.and_then(|at| self.objects().get(at).copied()),
                material,
                triangles: u64::from(kind.rows) * triangles as u64,
            })
        })
    }
}
