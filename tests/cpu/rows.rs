//! Rows that follow single spawns and despawns: the column, the instance table and the
//! motion history against their full rebuilds.
use crate::scene::lcg;
use anyhow::{Context, Result, ensure};
use vela::{
    prelude::*,
    store::{Column, SORTED_ROWS},
    view::InstanceTable,
};

/// An index below `n`, or zero.
pub fn pick(state: &mut u64, n: usize) -> usize {
    ((lcg(state) * 0.5 + 0.5) * n as f32) as usize
}

/// Everything a view or a shadow pass reads from one row.
pub fn row_bits(table: &InstanceTable, row: usize) -> (Vec<u32>, usize, u32, bool) {
    let instance = &table.instances[row];
    let bounds = [
        &table.cx, &table.cy, &table.cz, &table.hx, &table.hy, &table.hz,
    ]
    .map(|stream| stream[row]);
    let bits = instance
        .rows
        .iter()
        .flatten()
        .chain(&instance.color_metallic)
        .chain(&instance.emission_roughness)
        .chain(&bounds)
        .chain(&table.lod_scale[row..=row])
        // An empty mesh has no bounds.
        .map(|v| if v.is_nan() { u32::MAX } else { v.to_bits() })
        .collect();
    let kind = table.kind_of(row);
    (
        bits,
        kind.key.geometry,
        kind.layers,
        table.double_sided[row] != 0,
    )
}

/// Live rows per kind of mesh, in no particular order of discovery.
pub fn kind_counts(table: &InstanceTable) -> Vec<(usize, u32, u32)> {
    let mut counts: Vec<_> = table
        .kinds
        .kinds
        .iter()
        .filter(|kind| kind.rows > 0)
        .map(|kind| (kind.key.geometry, kind.layers, kind.rows))
        .collect();
    counts.sort_unstable();
    counts
}

/// A scene and the objects still alive in it.
pub struct World {
    pub scene: Scene,
    pub ids: Vec<Object>,
    pub shapes: [Geometry; 2],
    pub random: u64,
}
impl World {
    pub fn new(objects: usize, seed: u64) -> Result<Self> {
        let mut world = Self {
            scene: Scene::new(),
            ids: Vec::with_capacity(2 * objects),
            shapes: [
                Geometry::box_geometry(1., 1., 1.)?,
                Geometry::plane_geometry(2., 2.)?,
            ],
            random: seed,
        };
        for _ in 0..objects {
            world.spawn();
        }
        Ok(world)
    }
    pub fn spawn(&mut self) -> Object {
        let shape = self.shapes[pick(&mut self.random, 2)].clone();
        let [x, y, z] = [0; 3].map(|_| 9. * lcg(&mut self.random));
        let id = self
            .scene
            .add("n")
            .at(x, y, z)
            .with(Mesh::new(shape, Vec3::splat(0.5)))
            .id();
        self.ids.push(id);
        id
    }
    pub fn despawn(&mut self) -> Result<()> {
        if !self.ids.is_empty() {
            let at = pick(&mut self.random, self.ids.len());
            self.scene.remove(self.ids.swap_remove(at))?;
        }
        Ok(())
    }
    /// One random edit: a birth, a death, a mesh taken off or put back, a move or a repaint.
    pub fn edit(&mut self) -> Result<()> {
        let action = pick(&mut self.random, 8);
        match (action, self.ids.is_empty()) {
            (0 | 1, _) | (_, true) => {
                self.spawn();
            }
            (2 | 3, _) => self.despawn()?,
            _ => {
                let id = self.ids[pick(&mut self.random, self.ids.len())];
                match action {
                    4 => {
                        self.scene.take::<Mesh>(id);
                    }
                    5 => {
                        let shape = self.shapes[pick(&mut self.random, 2)].clone();
                        self.scene.insert(id, Mesh::new(shape, Vec3::ONE))?;
                    }
                    6 => self.scene.transform_mut(id)?.position.x += 0.37,
                    _ => {
                        if let Some(mesh) = self.scene.get_mut::<Mesh>(id) {
                            mesh.layers ^= 2;
                            mesh.material.roughness = 0.5 + 0.4 * lcg(&mut self.random);
                        }
                    }
                }
            }
        }
        Ok(())
    }
    /// Mostly a few edits, now and then a burst that outruns the log or the repair.
    pub fn frame(&mut self) -> Result<()> {
        let most = match pick(&mut self.random, 12) {
            0 => 700,
            1 => 90,
            2 => 1,
            _ => 7,
        };
        for _ in 0..pick(&mut self.random, most) {
            self.edit()?;
        }
        if pick(&mut self.random, 40) == 0 {
            for (_, mesh) in self.scene.iter_mut::<Mesh>() {
                mesh.double_sided ^= true;
            }
        }
        self.scene.update_world();
        Ok(())
    }
}

/// Row counts on both sides of the size from which a column may leave rows out of order.
pub const SIZES: [usize; 4] = [0, SORTED_ROWS - 100, SORTED_ROWS + 80, 3 * SORTED_ROWS];

#[test]
fn a_spawn_and_a_despawn_rewrite_only_their_rows() -> Result<()> {
    let mut world = World::new(5000, 11)?;
    world.scene.update_world();
    let mut table = InstanceTable::default();
    table.sync(&world.scene);
    let rebuilds = table.rebuilds;
    for frame in 0..50 {
        world.despawn()?;
        world.spawn();
        world.scene.update_world();
        table.sync(&world.scene);
        ensure!(table.rebuilds == rebuilds, "frame {frame}: a full rebuild");
        // The freed row, and the last row that filled it until the order was repaired.
        ensure!(
            table.dirty.len() <= 2,
            "frame {frame}: {} rows written",
            table.dirty.len()
        );
    }
    Ok(())
}

#[test]
fn row_changes_match_a_fresh_table() -> Result<()> {
    let mut incremental = 0;
    for (seed, objects) in (0..8).zip(SIZES.into_iter().cycle()) {
        let mut world = World::new(objects, seed)?;
        // The second table sees every other frame.
        let mut tables = [InstanceTable::default(), InstanceTable::default()];
        for frame in 0..60 {
            world.frame()?;
            let mut fresh = InstanceTable::default();
            fresh.sync(&world.scene);
            for (table, period) in tables.iter_mut().zip([1, 2]) {
                if frame % period != 0 {
                    continue;
                }
                let rebuilds = table.rebuilds;
                table.sync(&world.scene);
                incremental += u32::from(table.rebuilds == rebuilds);
                ensure!(
                    table.len() == fresh.len()
                        && table.is_current(&world.scene)
                        && kind_counts(table) == kind_counts(&fresh),
                    "seed {seed}, frame {frame}: tables differ"
                );
                for row in 0..table.len() {
                    ensure!(
                        row_bits(table, row) == row_bits(&fresh, row),
                        "seed {seed}, frame {frame}: row {row} differs"
                    );
                }
            }
        }
    }
    ensure!(incremental > 300, "only {incremental} incremental frames");
    Ok(())
}

#[test]
fn rows_out_of_slot_order_are_few_and_listed() -> Result<()> {
    for (seed, objects) in (0..8).zip(SIZES.into_iter().cycle()) {
        let mut world = World::new(objects, seed)?;
        for frame in 0..60 {
            world.frame()?;
            let Some(column) = world.scene.components.get::<Mesh>() else {
                continue;
            };
            ensure!(
                column.displaced.len() <= column.displaced_limit(),
                "seed {seed}, frame {frame}: {} rows out of order",
                column.displaced.len()
            );
            let ordered = (0..column.ids.len() as u32)
                .filter(|row| column.displaced.binary_search(row).is_err())
                .map(|row| column.ids[row as usize].slot);
            ensure!(
                ordered.is_sorted_by(|a, b| a < b),
                "seed {seed}, frame {frame}: an unlisted row is out of order"
            );
            for (row, id) in column.ids.iter().enumerate() {
                ensure!(
                    column.index(*id) == Some(row),
                    "seed {seed}, frame {frame}: row {row} is lost"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn rows_edited_by_hand_reach_every_reader() -> Result<()> {
    let mut world = World::new(4, 3)?;
    let mut column = Column::<u32>::default();
    for (value, &id) in world.ids.iter().enumerate() {
        column.insert(id, value as u32);
    }
    let epoch = column.epoch;
    // In order before and after, so only the flag tells that a value was written.
    *column.values.first_mut().context("no rows")? = 9;
    column.disordered = true;
    column.sort_by_slot();
    ensure!(column.epoch != epoch && column.changed_since(epoch).is_none());
    ensure!(!column.disordered);
    // A birth moves no other row, but a reader of values must not take it for an edit.
    let epoch = column.epoch;
    let id = world.spawn();
    column.insert(id, 5);
    ensure!(column.changed_since(epoch).is_none());
    ensure!(column.rows_since(epoch).context("log")?.0 == [4]);
    Ok(())
}

#[cfg(feature = "lighting")]
#[test]
fn static_shadows_outlive_a_movable_object_whose_row_a_static_one_takes() -> Result<()> {
    let mut world = World::new(2 * SORTED_ROWS, 5)?;
    let movable = world.ids[100];
    for (id, mesh) in world.scene.iter_mut::<Mesh>() {
        mesh.static_caster = id != movable;
    }
    world.scene.update_world();
    let mut lights = vela::lighting::SceneLightingExtractor::default();
    let revision = lights.refresh_static_revision(&world.scene);
    let last = *world.ids.last().context("no objects")?;
    world.scene.remove(movable)?;
    world.scene.update_world();
    let column = world.scene.components.get::<Mesh>().context("no meshes")?;
    ensure!(column.index(last) == Some(100), "no row changed place");
    ensure!(lights.refresh_static_revision(&world.scene) == revision);
    world.scene.remove(last)?;
    world.scene.update_world();
    ensure!(lights.refresh_static_revision(&world.scene) != revision);
    Ok(())
}

#[cfg(all(feature = "lighting", feature = "post"))]
#[test]
fn motion_follows_objects_that_change_rows() -> Result<()> {
    use vela::{lighting::motion::MotionHistory, post::PostFrame};
    let mut incremental = 0;
    for (seed, objects) in (0..8).zip(SIZES.into_iter().cycle()) {
        let mut world = World::new(objects, seed)?;
        let mut table = InstanceTable::default();
        let mut histories = [MotionHistory::default(), MotionHistory::default()];
        let mut previous = None;
        for frame in 0..60 {
            world.frame()?;
            let rebuilds = table.rebuilds;
            table.sync(&world.scene);
            incremental += u32::from(table.rebuilds == rebuilds);
            let now = PostFrame {
                projection: Mat4::from_cols_array_2d(&[
                    [1.1, 0., 0., 0.],
                    [0., 1.8, 0., 0.],
                    [0., 0., 0.001, -1.],
                    [0., 0., 0.1, 0.],
                ]),
                view: Mat4::from_rotation_y(frame as f32 * 0.013),
                ..Default::default()
            };
            let [_, walked] = &mut histories;
            if walked.version != table.version {
                // A reader that missed versions walks every row.
                walked.version = table.version.wrapping_add(7);
            }
            for history in &mut histories {
                history.capture(&world.scene, &table, now, previous);
            }
            previous = Some(now);
            let [followed, walked] = histories.each_ref().map(|history| {
                let mut transforms: Vec<_> = history
                    .transforms
                    .iter()
                    .map(|t| {
                        let bits = t.previous_from_current.to_cols_array().map(f32::to_bits);
                        (t.row, bits)
                    })
                    .collect();
                transforms.sort_unstable();
                let poses: Vec<_> = history
                    .poses
                    .iter()
                    .map(|pose| (pose.object, pose.rows.map(|row| row.map(f32::to_bits))))
                    .collect();
                (transforms, poses)
            });
            ensure!(followed == walked, "seed {seed}, frame {frame}");
        }
    }
    ensure!(incremental > 200, "only {incremental} incremental frames");
    Ok(())
}

#[cfg(all(feature = "instance-materials", feature = "instance-uv-phase"))]
#[test]
fn instanced_edits_match_rebuilt_rows() -> Result<()> {
    let mut world = World::new(2, 43)?;
    let mut ids = Vec::with_capacity(96);
    for n in [12, 0, 7] {
        let mut mesh = InstancedMesh::new(world.shapes[0].clone(), Vec3::ONE, n);
        mesh.mesh.double_sided = false;
        ids.push(world.scene.add("span").with(mesh).id());
    }
    let mut table = InstanceTable::default();
    world.scene.update_world();
    table.sync(&world.scene);
    let start = table.instanced_spans[0].start;
    for step in 0..3 {
        let mesh = world
            .scene
            .get_mut::<InstancedMesh>(ids[0])
            .context("span")?;
        match step {
            0 => ensure!(mesh.set_material_id_at(5, Some(3))),
            1 => {
                ensure!(mesh.set_uv_phase_at(5, Vec2::splat(0.25)));
                ensure!(mesh.set_material_id_at(5, None));
            }
            _ => mesh.transforms[5] = Affine3A::from_scale(Vec3::new(-1., 1., 1.)),
        }
        world.scene.update_world();
        ensure!(table.sync(&world.scene) == 1);
        ensure!(table.dirty == [(start + 5) as u32]);
    }
    let mut random = 91;
    let mut incremental = 0;
    for frame in 0..384 {
        for _ in 0..=pick(&mut random, 4) {
            let at = pick(&mut random, ids.len());
            let action = pick(&mut random, 14);
            match action {
                0 => {
                    let mesh = InstancedMesh::new(
                        world.shapes[1].clone(),
                        Vec3::ONE,
                        pick(&mut random, 16),
                    );
                    ids.push(world.scene.add("new").with(mesh).id());
                }
                1 if ids.len() > 1 => {
                    world.scene.remove(ids.swap_remove(at))?;
                }
                2 => world.scene.transform_mut(ids[at])?.position.y += 0.125,
                3 => world.edit()?,
                _ => {
                    let mesh = world
                        .scene
                        .get_mut::<InstancedMesh>(ids[at])
                        .context("missing span")?;
                    let i = pick(&mut random, mesh.len());
                    match action {
                        4 => mesh
                            .transforms
                            .resize(pick(&mut random, 24), Affine3A::IDENTITY),
                        5 => mesh.material_ids = None,
                        6 => mesh.uv_phases = None,
                        _ if mesh.is_empty() => continue,
                        7 => mesh.transforms[i].matrix3.x_axis *= -1.,
                        8 => mesh.transforms[i].translation.x += 1.,
                        9 => mesh.mesh.double_sided ^= true,
                        10 => ensure!(mesh.set_material_id_at(i, None)),
                        11 => {
                            ensure!(mesh.set_material_id_at(i, Some(pick(&mut random, 7) as u32)))
                        }
                        _ => {
                            ensure!(mesh.set_uv_phase_at(i, Vec2::splat(lcg(&mut random))));
                            ensure!(mesh.set_material_id_at(i, Some(frame)));
                        }
                    }
                }
            }
        }
        world.scene.update_world();
        let rebuilds = table.rebuilds;
        table.sync(&world.scene);
        let mut fresh = InstanceTable::default();
        fresh.sync(&world.scene);
        ensure!(table.instanced_meta == fresh.instanced_meta && table.len() == fresh.len());
        ensure!(table.material_ids == fresh.material_ids && table.uv_phases == fresh.uv_phases);
        ensure!(
            table.double_sided == fresh.double_sided && kind_counts(&table) == kind_counts(&fresh)
        );
        if rebuilds == table.rebuilds {
            incremental += 1;
            if table.refreshed != 0 {
                let mut dirty = table.dirty.clone();
                dirty.sort_unstable();
                dirty.dedup();
                ensure!(dirty.len() == table.refreshed);
            }
        }
        for row in 0..table.len() {
            ensure!(
                row_bits(&table, row) == row_bits(&fresh, row),
                "frame {frame}, row {row}"
            );
            ensure!(table.local_instance_index(row) == fresh.local_instance_index(row));
        }
        ensure!(table.local_instance_index(table.len()).is_none());
    }
    ensure!(incremental > 100);
    Ok(())
}
