//! Contracts of the worker pool and of the code that splits work over it.
use crate::scene::{lcg, reference_view};
use anyhow::{Context, Result};
use vela::{prelude::*, simd};

#[test]
fn changing_worker_counts_run_each_partition_once() {
    let _pool = crate::exclusive_pool();
    use std::sync::atomic::{AtomicUsize, Ordering};
    let visits = [const { AtomicUsize::new(0) }; 8];
    for count in [8, 2, 4, 1, 7, 3, 8] {
        vela::workers::parallel_workers(count, |wid| {
            visits[wid].fetch_add(1, Ordering::Relaxed);
        });
        for (wid, seen) in visits.iter().enumerate() {
            assert_eq!(
                seen.swap(0, Ordering::Relaxed),
                usize::from(wid < count.min(vela::workers::cpu_count()))
            );
        }
    }
}

#[test]
fn pool_maps_and_concatenates_in_order() {
    let _pool = crate::exclusive_pool();
    use vela::workers::{CONCAT_SERIAL, parallel_concat, parallel_map};
    let squares = parallel_map(1000, 8, |i| i * i);
    assert!(
        squares
            .iter()
            .enumerate()
            .all(|(i, &square)| square == i * i)
    );

    // Uneven parts, some empty, large enough to be copied by several workers.
    let parts: Vec<Vec<u32>> = (0..400u32)
        .map(|part| {
            (0..part % 7 * (CONCAT_SERIAL as u32 / 600))
                .map(|i| part * 31 + i)
                .collect()
        })
        .collect();
    let slices: Vec<&[u32]> = parts.iter().map(Vec::as_slice).collect();
    let serial = parts.concat();
    assert!(serial.len() > CONCAT_SERIAL);
    assert_eq!(parallel_concat(&slices, 8), serial);
    assert_eq!(parallel_concat(&slices, 1), serial);
    assert!(parallel_concat::<u32>(&[], 8).is_empty());
    assert_eq!(*vela::workers::parallel_concat_arc(&slices, 8), *serial);
}

#[test]
fn retained_table_rebuild_is_identical_across_threads() -> anyhow::Result<()> {
    let _pool = crate::exclusive_pool();
    // Above PARALLEL_ROWS the rebuild runs on scoped threads; the rows must not depend on it.
    let rows = vela::view::table::PARALLEL_ROWS + 1_234;
    let mut scene = Scene::new();
    scene.reserve(rows + 1);
    let camera = scene
        .add("camera")
        .at(0., 0., 60.)
        .with(Camera::perspective(1.0_f32.to_degrees(), 0.1, 500.))
        .id();
    let cube = Geometry::box_geometry(1., 1., 1.)?;
    let mut seed = 11;
    for _ in 0..rows {
        let (x, y, z) = (lcg(&mut seed), lcg(&mut seed), lcg(&mut seed));
        scene
            .add("cube")
            .at(x * 200., y * 200., z * 200.)
            .with(Mesh::new(cube.clone(), Vec3::new(x, y, z).abs()));
    }
    let mut list = RenderList::new();
    list.capture(&mut scene, camera, 640, 360)?;
    let meshes = scene.components.get::<Mesh>().context("mesh column")?;
    let (worlds, inherited) = (&scene.graph.worlds, &scene.graph.inherited);
    let mut serial = vela::view::InstanceTable::default();
    serial.resize(rows);
    let all: Vec<u32> = meshes.ids.iter().map(|id| id.slot).collect();
    assert_eq!(serial.refresh(meshes, &all, worlds, inherited), rows);
    let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    let (a, b) = (list.table.boxes(), serial.boxes());
    assert!(same(a.cx, b.cx) && same(a.cy, b.cy) && same(a.cz, b.cz));
    assert!(same(a.hx, b.hx) && same(a.hy, b.hy) && same(a.hz, b.hz));
    for (x, y) in list.table.instances.iter().zip(&serial.instances) {
        assert_eq!(
            (x.rows, x.color_metallic, x.emission_roughness),
            (y.rows, y.color_metallic, y.emission_roughness)
        );
    }
    // Worker-local kinds merge into the same single kind, counted once per row.
    assert_eq!(list.table.kinds.map.len(), 1);
    assert_eq!(list.table.kind, serial.kind);
    assert_eq!(
        list.table.kinds.kinds[list.table.kind[0] as usize].rows as usize,
        rows
    );
    assert!(same(&list.table.lod_scale, &serial.lod_scale));
    let expected = reference_view(&scene, &list).context("clean scene")?;
    assert_eq!(list.instances().len(), expected.len());
    assert!(expected.len() > 100 && expected.len() < rows);

    // Each worker sees a different first layer, but shares kinds with the
    // other chunks. Remapping must preserve both layer selection and counts.
    for (i, (_, mesh)) in scene.iter_mut::<Mesh>().enumerate() {
        mesh.layers = 1 + (i % 7) as u32;
    }
    list.table.force_rebuild = true;
    list.table.sync(&scene);
    for (i, &index) in list.table.kind.iter().enumerate() {
        let kind = &list.table.kinds.kinds[index as usize];
        assert_eq!(kind.layers, 1 + (i % 7) as u32);
        assert_eq!(kind.rows as usize, (rows - i % 7).div_ceil(7));
    }
    Ok(())
}

#[cfg(feature = "virtual-geometry")]
#[test]
fn instanced_chunks_keep_parent_offsets_partial_colors_and_shared_kinds() -> Result<()> {
    let _pool = crate::exclusive_pool();
    let mut scene = Scene::new();
    let cube = Geometry::box_geometry(1., 1., 1.)?;
    let count = vela::view::table::PARALLEL_ROWS + 13;
    let mut mesh = InstancedMesh::new(cube.clone(), Vec3::ONE, count);
    mesh.mesh.double_sided = false;
    mesh.mesh.cast_contact_shadows = false;
    mesh.mesh.environment = 2;
    mesh.mesh.surface_detail = SurfaceDetail::Bark;
    scene.add("base").with(mesh.mesh.clone());
    let mut empty = InstancedMesh::new(cube.clustered(12)?, Vec3::ONE, 0);
    empty.mesh = empty.mesh.with_lod(cube.clone(), 0.1)?;
    empty.mesh.layers = 1 << 7;
    empty.mesh.use_clusters = true;
    #[cfg(feature = "instance-uv-phase")]
    {
        empty.uv_phases = Some(Vec::new());
    }
    scene.add("empty").with(empty);
    scene
        .add("prefix")
        .with(InstancedMesh::new(cube, Vec3::ONE, 3));
    for (i, t) in mesh.transforms.iter_mut().enumerate() {
        *t = Affine3A::from_translation(Vec3::new(i as f32, 0., 0.));
    }
    mesh.colors = Some(
        (0..count - 1)
            .map(|i| Vec3::new(0., i as f32, 0.))
            .collect(),
    );
    let id = scene.add("many").at(7., 3., -2.).with(mesh).id();
    scene.update_world();
    let mut table = vela::view::InstanceTable::default();
    assert_eq!(table.sync(&scene), count + 4);
    assert_eq!(table.kinds.kinds.len(), 2);
    assert!(!table.any_clustered && !table.any_lod);
    #[cfg(feature = "instance-uv-phase")]
    assert!(table.uv_phases.is_empty());
    assert_eq!(table.kind_of(0).rows as usize, count + 4);
    for i in 0..count {
        let row = i + 4;
        assert_eq!(table.instanced_meta[row - 1], (id, 2));
        assert_eq!(table.cx[row], 7. + i as f32);
        assert_eq!(table.cy[row], 3.);
        assert!(!table.is_double_sided(row as u32));
        let packed = table.instances[row];
        let rgb = if i + 1 == count {
            Vec3::ONE
        } else {
            Vec3::new(0., i as f32, 0.)
        };
        assert_eq!(packed.color_metallic, rgb.extend(-2.).to_array());
        assert_eq!(packed.environment(), 2);
        assert!(packed.emission_roughness[3] < 0.);
    }
    Ok(())
}

#[cfg(feature = "virtual-geometry")]
#[test]
fn dense_lods_keep_serial_draw_order_across_parallel_chunks() -> Result<()> {
    let _pool = crate::exclusive_pool();
    use crate::scene::hills;
    let mesh = Mesh::new(hills(12)?.virtualized(64)?, Vec3::ONE)
        .with_lod(hills(8)?.clustered(64)?, 0.125)?
        .with_lod(hills(3)?, 0.25)?;

    let rows = vela::view::kinds::PARALLEL_VISIBLE + 127;
    let mut scene = Scene::new();
    scene.reserve(rows + 3);
    let camera = scene
        .add("view")
        .with(Camera::orthographic(64., 0.1, 200.))
        .id();
    for row in 0..rows {
        let mut m = mesh.clone();
        m.use_clusters = row % 3 != 0;
        if row % 11 == 0 {
            m.layers = 0;
        }
        scene.add("patch").at(0., 0., -50.).with(m);
    }
    // An off-screen instanced row also exercises the mixed-column table and placement.
    scene
        .add("offscreen")
        .at(1000., 0., 0.)
        .with(InstancedMesh::new(mesh.geometry().clone(), Vec3::ONE, 1));
    let mut list = RenderList {
        gpu_clusters: true,
        skip_cpu_instances: true,
        lod_fade: 0.1,
        ..Default::default()
    };
    list.capture(&mut scene, camera, 512, 512)?;
    assert!(list.stats().fading > 0 && !list.partial.is_empty());
    let batches = |v: &RenderList| {
        v.batches()
            .iter()
            .map(|b| (b.geometry.key(), b.instances.clone(), b.clustered))
            .collect::<Vec<_>>()
    };
    let mut serial = RenderList {
        gpu_clusters: true,
        skip_cpu_instances: true,
        lod_fade: 0.1,
        classify_workers: std::num::NonZeroUsize::new(1),
        ..Default::default()
    };
    serial.capture(&mut scene, camera, 512, 512)?;
    assert_eq!(list.visible, serial.visible);
    assert_eq!(list.partial, serial.partial);
    assert_eq!(list.objects, serial.objects);
    assert_eq!(list.lod_rows, serial.lod_rows);
    assert_eq!(batches(&list), batches(&serial));
    Ok(())
}

/// The threshold path of `simd::cull_boxes` (> 65_536 boxes).
#[test]
fn parallel_box_culling_matches_the_serial_mask() -> Result<()> {
    let _pool = crate::exclusive_pool();
    let mut scene = Scene::new();
    let camera = scene.add("camera").with(Camera::default()).id();
    let mut list = RenderList::new();
    list.capture(&mut scene, camera, 320, 240)?;
    let n = simd::PARALLEL_CULL_BOXES + 1024;
    let cx = vec![0.0_f32; n];
    let cy = vec![0.0_f32; n];
    let cz = vec![-5.0_f32; n];
    let hx = vec![0.5_f32; n];
    let hy = vec![0.5_f32; n];
    let hz = vec![0.5_f32; n];
    let boxes = simd::Boxes {
        cx: &cx,
        cy: &cy,
        cz: &cz,
        hx: &hx,
        hy: &hy,
        hz: &hz,
    };
    let clip = list.view_projection();
    let [x, y, z, w] = clip.transpose().to_cols_array_2d().map(Vec4::from);
    let planes = [w + x, w - x, w + y, w - y, z, w - z];
    let mut par_mask = Vec::new();
    let mut seq_mask = Vec::new();
    let par_count = simd::cull_boxes(&planes, boxes, &mut par_mask);
    let seq_count = simd::cull_boxes_with(simd::Level::Scalar, &planes, boxes, &mut seq_mask);
    assert_eq!(Some(par_count), seq_count);
    assert_eq!(par_mask, seq_mask);
    Ok(())
}

#[cfg(feature = "virtual-geometry")]
#[test]
fn a_sheet_tally_has_the_same_bits_from_any_number_of_workers() -> Result<()> {
    let _pool = crate::exclusive_pool();
    use anyhow::ensure;
    use vela::dag::simplify::SheetTally;
    // Summed in fixed blocks: the same bits from one worker as from all.
    let hills = Geometry::surface(160, 160, |u, v| {
        Vertex::new(
            Vec3::new(u, (u * 9.0).sin() * (v * 7.0).cos() * 0.1, v),
            Vec3::Y,
        )
    })?;
    ensure!(
        hills.indices().len() > 3 * SheetTally::BLOCK,
        "more than one block"
    );
    let one = SheetTally::of_mesh(hills.vertices(), hills.indices(), 1);
    let all = SheetTally::of_mesh(hills.vertices(), hills.indices(), 64);
    ensure!(one.axis() == Some(1));
    ensure!(
        (one.area, one.steep, one.footprint) == (all.area, all.steep, all.footprint),
        "{one:?} against {all:?}"
    );
    Ok(())
}
