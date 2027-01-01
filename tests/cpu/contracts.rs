//! Public API contracts.
use crate::scene::{lcg, reference_view};
use anyhow::Context;
use std::time::Duration;
use vela::prelude::*;

#[cfg(all(feature = "diagnostics", not(target_arch = "wasm32")))]
#[test]
fn hardware_shutdown_joins_an_in_flight_sample() -> anyhow::Result<()> {
    use std::{sync::mpsc::sync_channel, thread};
    use vela_hardware::{
        HardwareMonitor,
        native::{Request, Sampler},
    };

    for disable in [false, true] {
        let (requests, incoming) = sync_channel(2);
        let (_results, replies) = sync_channel(1);
        let (release, blocked) = sync_channel(1);
        let (done, finished) = sync_channel(1);
        let worker = thread::spawn(move || {
            let wait = Duration::from_secs(3);
            assert!(matches!(
                incoming.recv_timeout(wait),
                Ok(Request::Sample(Some(42)))
            ));
            // Waiting here simulates sampling a driver at the moment the HUD is disabled.
            assert!(blocked.recv_timeout(wait).is_ok());
            assert!(matches!(incoming.recv_timeout(wait), Ok(Request::Stop)));
            let _ = done.send(());
        });
        let mut monitor = HardwareMonitor {
            sampler: Some(Sampler {
                requests: requests.clone(),
                thread: Some(worker),
                replies,
                pending: false,
                stopping: false,
                last_request: None,
            }),
            ..Default::default()
        };
        assert!(monitor.poll(Some(42)).is_none());
        if disable {
            monitor.enabled = false;
            assert!(monitor.poll(None).is_none());
        }
        release.send(())?;
        drop(monitor);
        // The cloned request handle is still live. Drop must explicitly stop and join.
        finished.try_recv()?;
        drop(requests);
    }
    Ok(())
}

#[test]
fn scene_lifetime_hierarchy_and_sparse_columns() -> anyhow::Result<()> {
    let mut scene = Scene::new();
    let root = scene.add("root").at(1., 0., 0.).id();
    let child = scene.child(root, "child")?.at(0., 1., 0.).with(7_u32).id();
    let leaf = scene.child(child, "leaf")?.at(0., 0., 1.).id();
    let other = scene.add("other").with(8_u32).id();
    assert_eq!(scene.update_world(), 4);
    assert_eq!(scene.update_world(), 0);
    assert_eq!(
        scene
            .world_matrix(leaf)
            .context("missing leaf matrix")?
            .transform_point3(Vec3::ZERO),
        Vec3::ONE
    );
    scene.transform_mut(leaf)?.position = Vec3::Z * 2.;
    scene.set_visible(root, false)?;
    assert_eq!(scene.set_parent(root, Some(leaf)), Err(SceneError::Cycle));
    assert_eq!(scene.parent(root)?, None);
    assert_eq!(scene.update_world(), 3);
    assert!(!scene.is_visible(leaf));
    scene.set_parent(leaf, Some(other))?;
    scene.update_world();
    assert!(scene.is_visible(leaf));
    assert_eq!(scene.remove(root)?, 2);
    let new = scene.spawn("recycled");
    assert_ne!(new, child);
    assert!(scene.get::<u32>(new).is_none());
    assert!(scene.insert(child, 3_u32).is_err());
    assert_eq!(scene.get::<u32>(other), Some(&8));
    let foreign = Scene::new().spawn("foreign");
    assert!(scene.child(foreign, "bad").is_err());
    assert_eq!(scene.len(), 3);
    let mut tip = new;
    for _ in 0..10000 {
        tip = scene.child(tip, "")?.id()
    }
    assert_eq!(scene.update_world(), 10001);
    assert_eq!(scene.remove(new)?, 10001);
    Ok(())
}

#[test]
fn plugins_clock_and_borrowed_native_hooks() {
    struct A;
    struct B;
    impl Hook for A {
        type Data<'a> = &'a mut Vec<u8>;
    }
    impl Hook for B {
        type Data<'a> = &'a mut Vec<u8>;
    }
    struct Setup;
    impl Plugin for Setup {
        fn build(self, app: &mut App) {
            app.add_plugin(Setup);
            app.add_system(Stage::Startup, |w| *w.resources.init::<i32>() += 1);
            app.add_system(Stage::FixedUpdate, |w| {
                assert_eq!(w.time.delta(), Duration::from_millis(10))
            });
        }
    }
    let mut app = App::with_schedule(Schedule::new(
        Duration::from_millis(10),
        Duration::from_millis(55),
        2,
    ));
    app.add_plugin(Setup).add_plugin(Setup);
    let id = app.on::<A>(5, |_, data| data.push(3));
    app.on::<A>(0, |_, data| data.push(1));
    app.on::<A>(0, |_, data| data.push(2));
    app.on::<B>(0, |_, data| data.push(9));
    let mut out = vec![];
    app.emit::<A>(&mut &mut out);
    assert!(app.off::<A>(id));
    app.emit::<A>(&mut &mut out);
    assert_eq!(out, [1, 2, 3, 1, 2]);
    let stats = app.step(Duration::from_millis(100));
    assert_eq!(
        (
            stats.fixed_steps,
            stats.skipped_ticks,
            stats.clamped.as_millis()
        ),
        (2, 3, 45)
    );
    assert_eq!(app.world.time.alpha(), 0.5);
    app.step(Duration::from_millis(5));
    assert_eq!(app.world.time.tick(), 3);
    assert_eq!(app.world.resources.get::<i32>(), Some(&1));
}

#[test]
fn snapshot_culling_lod_and_exact_picking() -> anyhow::Result<()> {
    let mut scene = Scene::new();
    let camera = scene.add("camera").with(Camera::default()).id();
    let cube = Geometry::box_geometry(1., 1., 1.)?;
    let mesh = Mesh::new(cube.clone(), Vec3::ONE);
    let target = scene
        .add("target")
        .at(0., 0., -3.)
        .scale(Vec3::new(-1., 2., 1.))
        .with(mesh.clone())
        .id();
    scene.add("offscreen").at(100., 0., -5.).with(mesh.clone());
    scene.add("behind").at(0., 0., 2.).with(mesh.clone());
    scene
        .add("far")
        .at(0., 0., -80.)
        .with(Mesh::new(Geometry::sphere_geometry(1., 16, 8)?, Vec3::ONE).with_lod(cube, 0.02)?);
    let mut list = RenderList::new();
    assert_eq!(
        list.extract(&scene, camera, 640, 480),
        Err(ViewError::DirtyScene)
    );
    list.capture(&mut scene, camera, 640, 480)?;
    assert_eq!(list.stats().culled, 2);
    assert_eq!(list.stats().simplified, 1);
    assert_eq!(list.batches().len(), 1);
    scene.remove(target)?;
    let hit = list.pick(Vec2::ZERO).context("expected center hit")?;
    assert_eq!(hit.object, target);
    assert!((hit.position.z + 2.5).abs() < 1e-4);
    // Orthographic size is independent of depth: 0.02 units at 48 px per unit is
    // 0.96 px and fits the 1 px budget; at 60 px per unit it is 1.2 px and does not.
    scene.insert(camera, Camera::orthographic(10., 0.1, 100.))?;
    list.capture(&mut scene, camera, 640, 480)?;
    assert_eq!(list.stats().simplified, 1);
    scene.insert(camera, Camera::orthographic(8., 0.1, 100.))?;
    list.capture(&mut scene, camera, 640, 480)?;
    assert_eq!(list.stats().simplified, 0);
    assert!(list.pick(Vec2::ZERO).is_some());
    assert_eq!(
        list.extract(&scene, camera, 0, 1),
        Err(ViewError::EmptyViewport)
    );
    assert!(Geometry::new(vec![Vertex::new(Vec3::ZERO, Vec3::Y)], vec![0, 1, 2]).is_err());
    Ok(())
}

#[test]
fn lod_bands_keep_one_object_and_at_most_two_adjacent_draws() -> anyhow::Result<()> {
    use vela::view::lod::{DEFAULT_FADE, FADE_STEPS, ROW_BITS, blend_lod};
    let fine = Geometry::box_geometry(1., 1., 1.)?;
    let mid = Geometry::box_geometry(0.9, 0.9, 0.9)?;
    let coarse = Geometry::box_geometry(0.8, 0.8, 0.8)?;
    let mesh = Mesh::new(fine.clone(), Vec3::ONE)
        .with_lod(mid.clone(), 0.125)?
        .with_lod(coarse.clone(), 0.13)?;
    let tied = mesh.clone().with_lod(coarse.clone(), 0.125)?;
    for budget in [0.124, 0.125, 0.126] {
        let draws = blend_lod(&tied, budget, DEFAULT_FADE);
        assert_eq!(draws.first.key(), fine.key());
        let (next, _) = draws
            .second
            .context("missing transition at repeated error")?;
        assert_eq!(next.key(), tied.select(0.125).key());
    }
    let gap = blend_lod(&mesh, 0.1275, 0.5);
    assert_eq!(gap.first.key(), mid.key());
    assert!(gap.second.is_none());
    let mut scene = Scene::new();
    let camera = scene
        .add("camera")
        .with(Camera::perspective(90., 0.1, 200.))
        .id();
    let distance = 2. * (mesh.radius() + 0.125 * 256.);
    let target = scene
        .add("target")
        .at(0., 0., -distance)
        .scale(Vec3::splat(2.))
        .with(mesh)
        .id();
    let mut list = RenderList {
        lod_fade: DEFAULT_FADE,
        ..RenderList::new()
    };
    list.capture(&mut scene, camera, 512, 512)?;
    assert_eq!(list.objects, [target, target]);
    assert_eq!(list.stats().culled, 0);
    assert_eq!(list.stats().fading, 1);
    assert_eq!(list.lod_rows[0] >> ROW_BITS, u32::from(FADE_STEPS / 2));
    assert_eq!(list.lod_rows[0] ^ list.lod_rows[1], 1 << 31);
    list.extract_casters(&scene, camera, 512, 512)?;
    assert_eq!(list.objects, [target]);
    assert!(list.lod_rows.is_empty());
    scene
        .get_mut::<Camera>(camera)
        .context("camera")?
        .lod_pixels = 0.;
    list.capture(&mut scene, camera, 512, 512)?;
    assert_eq!(list.batches()[0].geometry.key(), fine.key());
    assert_eq!(list.stats().fading, 0);
    Ok(())
}

#[cfg(feature = "mesh-fade")]
#[test]
fn mesh_handoff_reverses_without_holes_or_duplicate_lod_ranks() -> anyhow::Result<()> {
    use vela::view::lod::{DEFAULT_FADE, FADE_STEPS, LodCut, MeshFade, ROW_BITS};
    let fade = MeshFade {
        near_layers: 2,
        far_layers: 4,
        start: 10.,
        end: 20.,
        overlap: 2.,
    };
    let mut scene = Scene::new();
    let camera = scene.add("camera").with(Camera::default()).id();
    let mut mesh = Mesh::new(Geometry::box_geometry(1., 1., 1.)?, Vec3::ONE);
    mesh.layers = fade.near_layers;
    let near = scene.add("near").at(0., 0., -22.).with(mesh.clone()).id();
    mesh.layers = fade.far_layers;
    let far = scene.add("far").at(0., 0., -22.).with(mesh).id();
    let mut list = RenderList {
        lod_fade: DEFAULT_FADE,
        mesh_fade: Some(fade),
        ..RenderList::new()
    };
    for d in [10., 16., 22., 16., 10.] {
        scene.transform_mut(camera)?.position.z = d - 22.;
        list.capture(&mut scene, camera, 320, 180)?;
        if d == 16. {
            assert_eq!(list.objects, [near, far]);
            let high = list.lod_rows[0] >> ROW_BITS;
            let low = (list.lod_rows[1] >> ROW_BITS) - u32::from(FADE_STEPS);
            assert!(high > 0 && high < low);
            assert_eq!(list.stats().culled, 0);
        } else {
            assert_eq!(list.objects, [if d == 10. { near } else { far }]);
            assert!(list.lod_rows.is_empty());
        }
    }
    list.extract_casters(&scene, camera, 320, 180)?;
    assert_eq!(list.objects, [near, far]);
    assert!(list.lod_rows.is_empty());
    for near in [true, false] {
        for split in 1..FADE_STEPS {
            let mut previous = FADE_STEPS;
            for step in 0..=100 {
                let cut = LodCut {
                    first: 1,
                    second: Some((2, split)),
                };
                let d = step as f32 * 0.1;
                let visible = fade.coverage(if near { 12. + d } else { 20. - d }, near, cut);
                let count = visible.map_or(0, |(cut, tag)| {
                    let low = cut.second.map_or(0, |(_, split)| split);
                    if tag >= FADE_STEPS {
                        return tag - FADE_STEPS;
                    }
                    assert!(low <= tag);
                    FADE_STEPS - tag + low
                });
                assert!(count <= previous && previous - count <= 1);
                previous = count;
            }
            assert_eq!(previous, 0);
        }
    }
    Ok(())
}

#[cfg(feature = "clouds")]
#[test]
fn sphere_cloud_packing_culling_and_picking() -> anyhow::Result<()> {
    let mat = Material {
        color: Vec3::new(0.2, 0.6, 1.0),
        roughness: 0.3,
        metalness: 0.5,
        emissive: Vec3::new(1.5, 0.25, 0.75),
    };
    let s = Sphere::new(Vec3::new(0., 0., -4.), 0.5, mat).with_orbital(Orbital::Dz2, 3.0, 0.5, 1.0);
    let roundtrip = s.material();
    assert!((roundtrip.color - mat.color).length() < 0.02);
    assert!((roundtrip.emissive - mat.emissive).length() < 0.02);
    assert!((roundtrip.roughness - mat.roughness).abs() < 0.02);
    assert!((roundtrip.metalness - mat.metalness).abs() < 0.02);
    assert!((s.outer_radius() - 1.5).abs() < 0.05);
    assert_eq!(s.decode_orbital().0, Orbital::Dz2);
    assert!((Orbital::Dz2.harmonic(Vec3::Z) - 1.936).abs() < 0.01);

    let mut scene = Scene::new();
    let camera = scene.add("cam").with(Camera::default()).id();
    let cloud = SphereCloud::from_spheres(vec![
        s,
        Sphere::new(Vec3::new(0., 0., -8.), 0.5, Material::glow(Vec3::Y)),
        Sphere::new(Vec3::new(100., 0., -4.), 0.5, Vec3::ONE),
        Sphere::new(Vec3::new(0., 0., 5.), 0.5, Vec3::ONE),
    ]);
    let obj = scene.add("atoms").with(cloud).id();
    let mut list = RenderList::new();
    list.capture(&mut scene, camera, 320, 240)?;
    assert_eq!(list.stats().spheres_considered, 4);
    assert_eq!(list.stats().spheres_visible, 2);
    let hit = list.pick(Vec2::ZERO).context("expected front sphere hit")?;
    assert_eq!(hit.object, obj);
    assert_eq!(hit.triangle, 0);
    assert!((hit.position.z + 3.5).abs() < 1e-4);
    Ok(())
}

#[cfg(feature = "software")]
#[test]
fn near_plane_clip_and_reverse_depth() -> anyhow::Result<()> {
    let mut scene = Scene::new();
    let camera = scene
        .add("cam")
        .with(Camera::perspective(1.2_f32.to_degrees(), 0.5, 10.))
        .id();
    let vertices = [
        Vec3::new(-1., -1., -2.),
        Vec3::new(1., -1., -2.),
        Vec3::new(0., 1., 0.1),
    ]
    .map(|p| Vertex::new(p, Vec3::Z));
    let tri = Geometry::new(vertices.to_vec(), vec![0, 1, 2])?;
    scene
        .add("near")
        .with(Mesh::new(tri, Material::glow(Vec3::X)));
    scene.add("far").at(0., 0., -4.).with(Mesh::new(
        Geometry::box_geometry(2., 2., 2.)?,
        Material::glow(Vec3::Y),
    ));
    let mut view = RenderList::new();
    view.capture(&mut scene, camera, 65, 65)?;
    let mut canvas = Canvas::new(65, 65)?;
    canvas.render_list(&view, Light::default(), Vec3::ZERO);
    let i = (32 * 65 + 32) * 3;
    assert!(canvas.pixels()[i] > canvas.pixels()[i + 1]);
    Ok(())
}

#[cfg(feature = "obj")]
#[test]
fn obj_groups_normals_and_errors() -> anyhow::Result<()> {
    use vela::obj::decode;
    let mesh = decode(
        b"v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf -4 -3 -2 -1\no other\nvn 0 0 -2\nf 1//1 2//1 3//1\n",
    )?;
    assert_eq!(mesh.indices().len(), 9);
    assert!(mesh.indices()[6..].iter().all(|&i| i >= 4));
    assert_eq!(mesh.vertices()[0].normal, [0., 0., 1.]);
    assert_eq!(mesh.vertices()[4].normal, [0., 0., -1.]);
    assert!(decode(b"v 0 0 0\nf 1 2 3").is_err());
    assert!(decode(b"").is_err());
    assert!(decode(b"v 0 0 0\nf 1 1 1").is_err());
    Ok(())
}

#[cfg(feature = "diagnostics")]
#[test]
fn timing_window_wraps_and_ignores_zero_intervals() {
    let mut frames = vela::diagnostics::FrameTimes::<20>::default();
    frames.record(Duration::ZERO);
    assert_eq!(frames.summary().samples, 0);
    for i in 1..=23 {
        frames.record(Duration::from_millis(i));
    }
    let stats = frames.summary();
    assert_eq!(stats.samples, 20);
    assert_eq!(frames.history().next(), Some(4.));
    assert_eq!(stats.p95_ms, 22.);
    assert_eq!(stats.max_ms, 23.);
    assert!((stats.fps - 1000. / 13.5).abs() < 1e-6);
}

#[test]
fn simd_box_culling_matches_scalar_reference_bit_for_bit() -> anyhow::Result<()> {
    use vela::simd::{self, Boxes, Level};
    let camera = Camera::perspective(1.0_f32.to_degrees(), 0.1, 400.0);
    let mut eye = Transform::from_xyz(3., 9., 20.);
    eye.look_at(Vec3::ZERO, Vec3::Y);
    let clip = camera.projection_matrix(1.6)? * Mat4::from(eye.affine().inverse());
    let [x, y, z, w] = clip.transpose().to_cols_array_2d().map(Vec4::from);
    let planes = [w + x, w - x, w + y, w - y, z, w - z];
    let mut seed = 7;
    // Lengths around every lane and word boundary, plus poisoned rows that must never pass.
    for n in [0, 1, 3, 4, 7, 8, 9, 63, 64, 65, 1021] {
        let mut streams: [Vec<f32>; 6] = Default::default();
        for i in 0..n {
            for (axis, stream) in streams.iter_mut().enumerate() {
                let value = lcg(&mut seed);
                stream.push(if axis < 3 {
                    value * 60.
                } else {
                    value.abs() * 4.
                });
            }
            match i % 97 {
                13 => streams[0][i] = f32::NAN,
                29 => streams[2][i] = f32::INFINITY,
                41 => streams[4][i] = f32::NAN,
                _ => {}
            }
        }
        let [cx, cy, cz, hx, hy, hz] = &streams;
        let boxes = Boxes {
            cx,
            cy,
            cz,
            hx,
            hy,
            hz,
        };
        let mut expected = vec![0u64; n.div_ceil(64)];
        for i in 0..n {
            let inside = simd::box_in_planes(&planes, boxes.center(i), boxes.half(i));
            assert!(!inside || i % 97 != 13, "a NaN center never passes");
            expected[i / 64] |= u64::from(inside) << (i % 64);
        }
        let count = expected.iter().map(|w| w.count_ones() as usize).sum();
        let mut ran = 0;
        for level in Level::ALL {
            let mut bits = vec![u64::MAX; 3];
            let Some(found) = simd::cull_boxes_with(level, &planes, boxes, &mut bits) else {
                assert!(!level.available());
                continue;
            };
            assert_eq!((found, &bits), (count, &expected), "{} n={n}", level.name());
            ran += 1;
        }
        assert!(ran >= 1 && simd::level().available());
        let mut bits = Vec::new();
        assert_eq!(simd::cull_boxes(&planes, boxes, &mut bits), count);
        assert_eq!(bits, expected);
        let mut rows = Vec::new();
        simd::for_each_bit(&bits, |row| rows.push(row));
        assert!(rows.len() == count && rows.is_sorted());
    }
    Ok(())
}

#[test]
fn surface_detail_preserves_metal_and_shadow_flags() -> anyhow::Result<()> {
    let mut mesh =
        Mesh::new(Geometry::box_geometry(1., 1., 1.)?, Vec3::ONE).with_contact_shadows(false);
    let pack = |m: &Mesh| vela::view::table::pack_row(m, Affine3A::IDENTITY, true).1;
    assert_eq!(pack(&mesh).color_metallic[3], 0.);
    for (detail, code) in [
        (SurfaceDetail::Foliage, -1.),
        (SurfaceDetail::Bark, -2.),
        (SurfaceDetail::WeatheredStone, -3.),
        (SurfaceDetail::Soil, -4.),
    ] {
        mesh.surface_detail = detail;
        let row = pack(&mesh);
        assert_eq!(row.color_metallic[3], code);
        assert_eq!(row.emission_roughness[3], -mesh.material.roughness);
    }
    mesh.material.metalness = 0.25;
    assert_eq!(pack(&mesh).color_metallic[3], 0.25);
    Ok(())
}

#[test]
fn retained_instance_table_follows_every_scene_edit() -> anyhow::Result<()> {
    let mut scene = Scene::new();
    let camera = scene
        .add("camera")
        .at(0., 0., 30.)
        .with(Camera::perspective(1.0_f32.to_degrees(), 0.1, 200.))
        .id();
    let cube = Geometry::box_geometry(1., 1., 1.)?;
    let root = scene.add("root").id();
    let mut seed = 3;
    let mut ids = Vec::new();
    for i in 0..300 {
        let (x, y, z) = (lcg(&mut seed), lcg(&mut seed), lcg(&mut seed));
        let id = scene
            .child(root, "cube")?
            .at(x * 60., y * 40., z * 60.)
            .with(Mesh::new(cube.clone(), Vec3::splat(i as f32 / 300.)))
            .id();
        ids.push(id);
    }
    let mut list = RenderList::new();
    let mut check = |scene: &mut Scene, step: &str| -> anyhow::Result<(usize, u64)> {
        list.capture(scene, camera, 320, 200)?;
        let mut expected = reference_view(scene, &list).context("clean scene")?;
        let mut got: Vec<_> = list
            .objects()
            .iter()
            .copied()
            .zip(list.instances().iter().copied())
            .collect();
        expected.sort_by_key(|(id, _)| id.slot);
        got.sort_by_key(|(id, _)| id.slot);
        assert_eq!(got.len(), expected.len(), "{step}: visible count");
        for ((a, x), (b, y)) in got.iter().zip(&expected) {
            assert_eq!(a, b, "{step}: object");
            assert_eq!(
                (x.rows, x.color_metallic, x.emission_roughness),
                (y.rows, y.color_metallic, y.emission_roughness),
                "{step}: instance of {a:?}"
            );
        }
        assert!(list.table.is_current(scene), "{step}: table mirrors scene");
        assert!(!got.is_empty() && got.len() < 300, "{step}: partial view");
        Ok((list.stats().refreshed, list.table.rebuilds))
    };
    assert_eq!(check(&mut scene, "first")?, (300, 1));
    assert_eq!(check(&mut scene, "idle")?, (0, 1));
    // One moved node refreshes one row; a moved parent refreshes its subtree.
    scene.transform_mut(ids[5])?.position = Vec3::new(1., 2., 3.);
    assert_eq!(check(&mut scene, "move")?, (1, 1));
    scene.transform_mut(root)?.rotation = Quat::from_rotation_y(0.7);
    assert_eq!(check(&mut scene, "move root")?, (300, 1));
    scene.set_visible(ids[5], false)?;
    assert_eq!(check(&mut scene, "hide")?, (1, 1));
    scene.transform_mut(ids[6])?.scale = Vec3::new(1., 0., 1.);
    scene.transform_mut(ids[7])?.position.x = f32::NAN;
    assert_eq!(check(&mut scene, "singular and NaN")?, (2, 1));
    // Retain both dirty sets across multiple syncs between extractions.
    scene.transform_mut(ids[8])?.position = Vec3::ZERO;
    scene.update_world();
    scene.transform_mut(ids[9])?.position = Vec3::X;
    assert_eq!(check(&mut scene, "skipped sync")?, (2, 1));
    // Older than the retained ring: fall back to a full refresh.
    for step in 0..5 {
        scene.transform_mut(ids[8])?.position.x = step as f32;
        scene.update_world();
    }
    assert_eq!(check(&mut scene, "expired sync history")?, (300, 2));
    // An edited mesh refreshes its row; with a moved node in the same frame both are written.
    scene
        .get_mut::<Mesh>(ids[10])
        .context("mesh")?
        .material
        .color = Vec3::X;
    assert_eq!(check(&mut scene, "material")?, (1, 2));
    scene.get_mut::<Mesh>(ids[11]).context("mesh")?.bounds = Bounds {
        center: Vec3::ZERO,
        half_size: Vec3::splat(500.),
    };
    scene.transform_mut(ids[12])?.position = Vec3::Y;
    assert_eq!(check(&mut scene, "bounds and move")?, (2, 2));
    // Bulk edits and added, removed or reordered rows rebuild.
    for (_, mesh) in scene.iter_mut::<Mesh>() {
        mesh.material.roughness = 0.3;
    }
    assert_eq!(check(&mut scene, "bulk edit")?, (300, 3));
    scene.remove(ids[0])?;
    scene.remove(ids[150])?;
    assert_eq!(check(&mut scene, "remove")?, (298, 4));
    scene
        .add("late")
        .at(0., 0., 5.)
        .with(Mesh::new(cube.clone(), Vec3::Y));
    assert_eq!(check(&mut scene, "spawn")?, (299, 5));
    // More single edits than the column remembers also rebuild, with the right result.
    for _ in 0..=2 * vela::store::CHANGE_LOG {
        scene
            .get_mut::<Mesh>(ids[20])
            .context("mesh")?
            .material
            .metalness = 1.;
    }
    assert_eq!(check(&mut scene, "log overflow")?, (299, 6));
    // A list reused for another scene starts over.
    let mut other = Scene::new();
    let other_camera = other
        .add("camera")
        .at(0., 0., 30.)
        .with(Camera::perspective(1.0_f32.to_degrees(), 0.1, 200.))
        .id();
    other.add("only").with(Mesh::new(cube, Vec3::ONE));
    list.capture(&mut other, other_camera, 320, 200)?;
    assert_eq!((list.instances().len(), list.table.len()), (1, 1));
    assert!(list.table.is_current(&other) && !list.table.is_current(&scene));
    Ok(())
}

#[test]
fn mesh_kinds_follow_geometry_and_level_edits() -> anyhow::Result<()> {
    use std::sync::Arc;
    let mut scene = Scene::new();
    let camera = scene
        .add("camera")
        .at(0., 0., 30.)
        .with(Camera::perspective(60., 0.1, 500.))
        .id();
    let cube = Geometry::box_geometry(1., 1., 1.)?;
    let coarse = Geometry::box_geometry(0.9, 0.9, 0.9)?;
    let other = Geometry::box_geometry(2., 1., 1.)?;
    let mesh = Mesh::new(cube.clone(), Vec3::ONE).with_lod(coarse.clone(), 1e-4)?;
    let ids: Vec<Object> = (0..3)
        .map(|i| {
            scene
                .add("cube")
                .at(i as f32 * 2., 0., 0.)
                .with(mesh.clone())
                .id()
        })
        .collect();
    let mut list = RenderList::new();
    let keys = |list: &RenderList| -> Vec<usize> {
        list.batches().iter().map(|b| b.geometry.key()).collect()
    };
    // Far away every row draws the coarse level of the one shared kind.
    list.capture(&mut scene, camera, 320, 200)?;
    assert_eq!(keys(&list), [coarse.key()]);
    assert_eq!(list.table.kinds.map.len(), 1);
    // A replaced geometry gets its own kind at once.
    scene.get_mut::<Mesh>(ids[1]).context("mesh")?.geometry = other.clone();
    list.capture(&mut scene, camera, 320, 200)?;
    assert_eq!(list.table.kinds.map.len(), 2);
    assert_eq!(list.stats().refreshed, 1);
    // Its last row leaving releases the geometry without a rebuild.
    let held = Arc::strong_count(&other.0);
    scene.get_mut::<Mesh>(ids[1]).context("mesh")?.geometry = cube.clone();
    list.capture(&mut scene, camera, 320, 200)?;
    assert_eq!((list.table.kinds.map.len(), list.table.rebuilds), (1, 1));
    assert!(Arc::strong_count(&other.0) < held);
    // Levels edited through the scene are seen: without them the base mesh draws.
    scene.get_mut::<Mesh>(ids[2]).context("mesh")?.levels = None;
    list.capture(&mut scene, camera, 320, 200)?;
    let mut drawn = keys(&list);
    drawn.sort_unstable();
    let mut expected = [coarse.key(), cube.key()];
    expected.sort_unstable();
    assert_eq!(drawn, expected);
    assert_eq!(list.stats().simplified, 2);
    // Rows a caller sized but never wrote stay out of every view.
    let mut blank = vela::view::InstanceTable::default();
    blank.resize(4);
    assert!(
        blank
            .kind
            .iter()
            .all(|&k| blank.kinds.kinds[k as usize].layers == 0)
    );
    Ok(())
}

#[test]
fn simd_box_transform_matches_scalar_reference_bit_for_bit() -> anyhow::Result<()> {
    use vela::simd::{self, Boxes, BoxesMut, Level};
    let n = 131usize;
    let mut seed = 17u64;
    let mut make_stream = |scale: f32, positive: bool| -> Vec<f32> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let v = lcg(&mut seed) * scale;
            out.push(if positive { v.abs() + 0.05 } else { v });
        }
        out
    };
    let mut cx = make_stream(40.0, false);
    let cy = make_stream(40.0, false);
    let cz = make_stream(40.0, false);
    let hx = make_stream(6.0, true);
    let hy = make_stream(6.0, true);
    let hz = make_stream(6.0, true);
    cx[13] = f32::NAN;
    cx[129] = f32::NAN;
    let src = Boxes {
        cx: &cx,
        cy: &cy,
        cz: &cz,
        hx: &hx,
        hy: &hy,
        hz: &hz,
    };
    let world = glam::Affine3A::from_scale_rotation_translation(
        Vec3::new(-1.75, 2.25, 0.5),
        Quat::from_euler(glam::EulerRot::YXZ, 0.7, -0.4, 0.25),
        Vec3::new(12.5, -7.25, 31.0),
    );
    let mut ref_cx = Vec::with_capacity(n);
    let mut ref_cy = Vec::with_capacity(n);
    let mut ref_cz = Vec::with_capacity(n);
    let mut ref_hx = Vec::with_capacity(n);
    let mut ref_hy = Vec::with_capacity(n);
    let mut ref_hz = Vec::with_capacity(n);
    for i in 0..n {
        let (c, h) = simd::transform_box(&world, src.center(i), src.half(i));
        ref_cx.push(c[0]);
        ref_cy.push(c[1]);
        ref_cz.push(c[2]);
        ref_hx.push(h[0]);
        ref_hy.push(h[1]);
        ref_hz.push(h[2]);
    }
    let same_bits = |a: &[f32], b: &[f32]| {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    };
    let mut ran = 0usize;
    for level in Level::ALL {
        let mut out_cx = vec![0.0_f32; n];
        let mut out_cy = vec![0.0_f32; n];
        let mut out_cz = vec![0.0_f32; n];
        let mut out_hx = vec![0.0_f32; n];
        let mut out_hy = vec![0.0_f32; n];
        let mut out_hz = vec![0.0_f32; n];
        let dst = BoxesMut {
            cx: &mut out_cx,
            cy: &mut out_cy,
            cz: &mut out_cz,
            hx: &mut out_hx,
            hy: &mut out_hy,
            hz: &mut out_hz,
        };
        if !simd::transform_boxes_with(level, &world, src, dst) {
            assert!(!level.available());
            continue;
        }
        assert!(same_bits(&out_cx, &ref_cx), "{} cx", level.name());
        assert!(same_bits(&out_cy, &ref_cy), "{} cy", level.name());
        assert!(same_bits(&out_cz, &ref_cz), "{} cz", level.name());
        assert!(same_bits(&out_hx, &ref_hx), "{} hx", level.name());
        assert!(same_bits(&out_hy, &ref_hy), "{} hy", level.name());
        assert!(same_bits(&out_hz, &ref_hz), "{} hz", level.name());
        ran += 1;
    }
    assert!(ran >= 1 && simd::level().available());
    Ok(())
}

#[test]
fn simd_math_local_planes_spheres_cones_lod_and_octahedral() -> anyhow::Result<()> {
    use vela::simd;

    // 1. Zero-inverse local-space frustum planes match exact world-space dot products for all corners.
    let world = glam::Affine3A::from_scale_rotation_translation(
        Vec3::new(1.5, 2.25, 0.75),
        Quat::from_euler(glam::EulerRot::YXZ, 0.65, -0.35, 0.2),
        Vec3::new(-14.0, 8.5, 23.0),
    );
    let cam = Camera::perspective(60.0, 0.2, 500.0);
    let view = glam::Mat4::from_rotation_y(0.3)
        * glam::Mat4::from_translation(Vec3::new(-10.0, -12.0, -30.0));
    let clip = cam.projection_matrix(16.0 / 9.0)? * view;
    let [x, y, z, w] = clip.transpose().to_cols_array_2d().map(glam::Vec4::from);
    let world_planes = [w + x, w - x, w + y, w - y, z, w - z];
    let local_planes = simd::transform_planes_to_local(&world_planes, &world);
    let mut seed = 91u64;
    for _ in 0..64 {
        let lp = Vec3::new(
            lcg(&mut seed) * 20.0,
            lcg(&mut seed) * 20.0,
            lcg(&mut seed) * 20.0,
        );
        let wp = world.transform_point3(lp);
        for k in 0..6 {
            let dw = world_planes[k].truncate().dot(wp) + world_planes[k].w;
            let dl = local_planes[k].truncate().dot(lp) + local_planes[k].w;
            assert!(
                (dw - dl).abs() <= 1e-3,
                "plane {k}: world {dw} vs local {dl}"
            );
        }
    }

    // 2. Local-space Slabs4 transform preserves exact slab overlap tests.
    let slabs = simd::Slabs4 {
        rows: [Vec3::X, Vec3::Y, Vec3::Z],
        abs: [Vec3::X, Vec3::Y, Vec3::Z],
        min: [[-20.0, -40.0, -80.0, -160.0]; 3],
        max: [[20.0, 40.0, 80.0, 160.0]; 3],
        active: 0b1111,
    };
    let local_slabs = simd::transform_slabs_to_local(&slabs, &world);
    for _ in 0..32 {
        let lp = Vec3::new(
            lcg(&mut seed) * 30.0,
            lcg(&mut seed) * 30.0,
            lcg(&mut seed) * 30.0,
        );
        let wp = world.transform_point3(lp);
        let m_w = simd::box_in_slabs(&slabs, wp.to_array(), [0.0; 3]);
        let m_l = simd::box_in_slabs(&local_slabs, lp.to_array(), [0.0; 3]);
        assert_eq!(m_w, m_l);
    }

    // 3. EPOS-14 + Ritter sphere encloses every point and merge_spheres encloses both children.
    let mut pts_a = Vec::with_capacity(256);
    let mut pts_b = Vec::with_capacity(256);
    for _ in 0..256 {
        pts_a.push([
            lcg(&mut seed) * 10.0 - 4.0,
            lcg(&mut seed) * 3.0 + 1.0,
            lcg(&mut seed) * 7.0,
        ]);
        pts_b.push([
            lcg(&mut seed) * 6.0 + 11.0,
            lcg(&mut seed) * 4.0 - 2.0,
            lcg(&mut seed) * 5.0 + 3.0,
        ]);
    }
    let sa = simd::compute_sphere_epos14(&pts_a);
    let sb = simd::compute_sphere_epos14(&pts_b);
    for &p in &pts_a {
        assert!(Vec3::from(p).distance(sa.center_vec()) <= sa.radius + 1e-5);
    }
    let merged = simd::merge_spheres(sa, sb);
    assert!(merged.center_vec().distance(sa.center_vec()) + sa.radius <= merged.radius + 1e-4);
    assert!(merged.center_vec().distance(sb.center_vec()) + sb.radius <= merged.radius + 1e-4);

    // 4. NormalCone never false-culls any front-facing viewpoint.
    let tris = [
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
        [[1.0, 0.0, 0.0], [1.0, 0.2, -1.0], [0.0, 0.0, -1.0]],
    ];
    let cone = simd::compute_normal_cone(&tris, None);
    assert!(cone.cutoff < 1.0);
    assert!(!cone.is_backface_perspective(Vec3::new(0.5, 5.0, -0.5)));
    assert!(cone.is_backface_perspective(Vec3::new(0.5, -10.0, -0.5)));
    assert!(!cone.is_backface_ortho(Vec3::new(0.0, -1.0, 0.0)));
    assert!(cone.is_backface_ortho(Vec3::new(0.0, 1.0, 0.0)));

    // 5. Division-free LOD cut matches exact division formula including interior d <= r.
    let sphere = simd::BoundingSphere::new(Vec3::new(2.0, -1.0, 5.0), 3.0);
    let z_near = 0.2_f32;
    for &(eye, scaled_err) in &[
        (Vec3::new(2.0, -1.0, 5.0), 0.1),  // inside sphere, small err
        (Vec3::new(2.0, -1.0, 5.0), 0.5),  // inside sphere, large err
        (Vec3::new(2.0, -1.0, 12.0), 3.5), // outside, below threshold
        (Vec3::new(2.0, -1.0, 12.0), 4.5), // outside, above threshold
    ] {
        let d = sphere.center_vec().distance(eye);
        let ref_split = scaled_err / (d - sphere.radius).max(z_near) > 1.0;
        let fast_split = simd::lod_splits_perspective(sphere, eye, scaled_err, z_near);
        assert_eq!(fast_split, ref_split, "eye={eye:?} err={scaled_err}");
    }

    // 6. Octahedral snorm16x2 round-trip accuracy + fast reciprocal NR accuracy.
    for _ in 0..128 {
        let n = Vec3::new(lcg(&mut seed), lcg(&mut seed), lcg(&mut seed)).normalize();
        let decoded = simd::oct_decode_snorm16x2(simd::oct_encode_snorm16x2(n));
        assert!(
            (decoded - n).length() < 2e-4,
            "oct error for {n:?} -> {decoded:?}"
        );
    }
    for &d in &[0.125_f32, 1.0, std::f32::consts::PI, 42.5, 1024.75] {
        let r = simd::rcp_nr_f32(d);
        assert!((r * d - 1.0).abs() < 1e-5, "rcp_nr({d}) = {r}");
    }

    // 7. 4-wide SIMD f32_to_f16_ceil_x4 matches scalar f32_to_f16_ceil bit-for-bit.
    let edge_vals: &[f32] = &[
        0.0,
        -0.0,
        -1.5,
        1e-12,
        f32::from_bits(0x3380_0000), // 2^-24
        f32::from_bits(0x387F_FFFF), // just below 2^-14
        f32::from_bits(0x3880_0000), // exact 2^-14
        f32::from_bits(0x3880_0001), // 2^-14 + 1 ULP
        1.0,
        f32::from_bits(0x3F80_0001),
        f32::from_bits(0x3F80_1FFF),
        f32::from_bits(0x3F80_2000),
        65472.0,
        f32::from_bits(0x477F_C001),
        65504.0,
        65536.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        0.0,
    ];
    for &quad in edge_vals.as_chunks::<4>().0 {
        assert_eq!(
            simd::f32_to_f16_ceil_x4(quad),
            quad.map(simd::f32_to_f16_ceil),
            "edge quad {quad:?}"
        );
    }
    for _ in 0..256 {
        let quad = [
            lcg(&mut seed).abs() * 100.0,
            lcg(&mut seed).abs() * 0.01,
            lcg(&mut seed).abs() * 65504.0,
            0.0,
        ];
        assert_eq!(
            simd::f32_to_f16_ceil_x4(quad),
            quad.map(simd::f32_to_f16_ceil),
            "random quad {quad:?}"
        );
    }

    // 8. Branchless f16_to_f32 matches reference loop across all 65,536 u16 bit patterns.
    for h in 0..=u16::MAX {
        let sign = u32::from(h & 0x8000) << 16;
        let exp = u32::from((h >> 10) & 0x1F);
        let mant = u32::from(h & 0x03FF);
        let ref_bits = if exp == 0 {
            if mant == 0 {
                sign
            } else {
                let mut m = mant;
                let mut e = 127 - 14;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                sign | (e << 23) | ((m & 0x03FF) << 13)
            }
        } else if exp == 31 {
            sign | 0x7F80_0000 | (mant << 13)
        } else {
            sign | ((exp + (127 - 15)) << 23) | (mant << 13)
        };
        assert_eq!(
            simd::f16_to_f32(h).to_bits(),
            ref_bits,
            "f16_to_f32 mismatch for 0x{h:04X}"
        );
    }

    // 9. SIMD cull_spheres matches scalar sphere_in_planes bit-for-bit on every available level.
    let mut scx = Vec::with_capacity(131);
    let mut scy = Vec::with_capacity(131);
    let mut scz = Vec::with_capacity(131);
    let mut sr = Vec::with_capacity(131);
    for idx in 0..131 {
        scx.push(if idx == 37 {
            f32::NAN
        } else {
            lcg(&mut seed) * 25.0
        });
        scy.push(lcg(&mut seed) * 25.0);
        scz.push(lcg(&mut seed) * 25.0 - 20.0);
        sr.push(lcg(&mut seed).abs() * 5.0 + 0.1);
    }
    let proj = Camera::perspective(55.0, 0.1, 200.0).projection_matrix(16.0 / 9.0)?;
    let [x, y, z, w] = proj.transpose().to_cols_array_2d().map(Vec4::from);
    let norm_planes = [w + x, w - x, w + y, w - y, z, w - z].map(|p| p / p.truncate().length());
    let mut ref_bits = vec![0u64; 131usize.div_ceil(64)];
    let mut ref_count = 0usize;
    for i in 0..131 {
        if simd::sphere_in_planes(&norm_planes, [scx[i], scy[i], scz[i]], sr[i]) {
            ref_bits[i / 64] |= 1u64 << (i % 64);
            ref_count += 1;
        }
    }
    let mut got_bits = Vec::new();
    for lvl in simd::Level::ALL {
        if let Some(count) =
            simd::cull_spheres_with(lvl, &norm_planes, (&scx, &scy, &scz, &sr), &mut got_bits)
        {
            assert_eq!(count, ref_count, "sphere count mismatch on {lvl:?}");
            assert_eq!(got_bits, ref_bits, "sphere bits mismatch on {lvl:?}");
        }
    }
    Ok(())
}

#[cfg(feature = "glsl")]
#[test]
fn shared_shader_headers_resolve_from_vela_shader() -> anyhow::Result<()> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    assert!(vela::shader::LIGHTING_GLSL.contains("vec3 tonemap("));
    assert!(vela::shader::LOD_GLSL.contains("float spatial_noise("));
    assert!(vela::shader::MATERIAL_MAPS_GLSL.contains("struct SurfaceMaps"));
    let scene = vela::shader::preprocess_file(root.join("src/shaders/scene.glsl"))?;
    assert!(scene.source.contains("vec3 tonemap("));
    let lighting = vela::shader::preprocess_file(
        root.join("crates/vela-lighting/src/shaders/forward_lit.glsl"),
    )?;
    assert!(lighting.source.contains("vec3 tonemap("));
    Ok(())
}

/// Every `HashMap` has a seed of its own, so one that decides the order of the WGSL shows up
/// between compilations of one process: here each has an even chance to differ from the first.
#[cfg(all(feature = "glsl", feature = "lighting"))]
#[test]
fn glsl_compiles_to_the_same_wgsl_every_time() -> anyhow::Result<()> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("crates/vela-lighting/src/shaders/instance_cull.glsl");
    let compile = || {
        let contract = vela::lighting::contracts::instance_cull_contract();
        vela::shader::compile_glsl_file(&path, contract)
    };
    let first = compile()?.wgsl;
    for _ in 0..16 {
        assert!(compile()?.wgsl == first, "the WGSL changed between runs");
    }
    Ok(())
}

#[cfg(feature = "shader")]
#[test]
pub fn tsl_var_get_wgsl_call_loop_range_and_while_semantics() -> anyhow::Result<()> {
    use vela::shader::{
        ShaderContract, StageMask, tsl,
        tsl_ops::{
            Uint, bool_, if_, loop_range, return_void, uint, wgsl_call, wgsl_call_pure, while_,
        },
    };

    // C289: `Var::get` must emit an immutable snapshot BEFORE a subsequent `assign`.
    let c289_contract = ShaderContract::new("tsl_c289")
        .storage_rw(0, 0, "out_buf", StageMask::COMPUTE, Some(4))
        .compute_entry("main", [1, 1, 1]);
    let c289 = tsl::compile(c289_contract, |p| {
        let out = p.storage_rw(0, 0, "out_buf", "u32");
        p.compute("main", [1, 1, 1], |_| {
            let v = uint(5).to_var_named("v");
            let s = v.get();
            v.assign(uint(9));
            out.store(uint(0), s);
        });
    })?;
    let snap_pos = c289
        .wgsl
        .find("let snap_")
        .ok_or_else(|| anyhow::anyhow!("missing `Var::get` snapshot:\n{}", c289.wgsl))?;
    let assign_pos = c289
        .wgsl
        .find("v_0 = 9u;")
        .ok_or_else(|| anyhow::anyhow!("missing assignment:\n{}", c289.wgsl))?;
    let store_pos = c289
        .wgsl
        .find("out_buf[0u] = snap_")
        .ok_or_else(|| anyhow::anyhow!("store did not use snapshot:\n{}", c289.wgsl))?;
    assert!(
        snap_pos < assign_pos && assign_pos < store_pos,
        "snapshot must precede assign and feed store:\n{}",
        c289.wgsl
    );

    // C290: `wgsl_call` is never CSE'd, dropped by DCE, or hoisted above `if_`/`return_void`,
    // while `wgsl_call_pure` still participates in CSE.
    let c290_contract = ShaderContract::new("tsl_c290")
        .storage_rw(0, 0, "out_buf", StageMask::COMPUTE, Some(4))
        .compute_entry("main", [1, 1, 1]);
    let c290 = tsl::compile(c290_contract, |p| {
        p.wgsl_decl(
            "fn bump() -> u32 { out_buf[3u] = out_buf[3u] + 1u; return out_buf[3u]; }\n\
             fn pure_double(x: u32) -> u32 { return x + x; }",
        );
        let out = p.storage_rw(0, 0, "out_buf", "u32");
        p.compute("main", [1, 1, 1], |b| {
            let gid = b.global_invocation_id().x();
            if_(gid.gt(uint(10)), || {
                return_void();
            });
            // Two identical impure calls + one unused call must all remain.
            let a: Uint = wgsl_call("bump", &[]);
            let b_val: Uint = wgsl_call("bump", &[]);
            let _: Uint = wgsl_call("bump", &[]);
            // Multi-use inside `if_` must run once inside the `if`, never hoisted above it.
            if_(gid.eq(uint(0)), || {
                let c: Uint = wgsl_call("bump", &[]);
                out.store(uint(0), a + b_val + c + c);
            });
            // Pure helper must still CSE into one call.
            let p1: Uint = wgsl_call_pure("pure_double", &[gid.0]);
            let p2: Uint = wgsl_call_pure("pure_double", &[gid.0]);
            out.store(uint(1), p1 + p2);
        });
    })?;
    let fn_body = c290
        .wgsl
        .split("fn main(")
        .nth(1)
        .ok_or_else(|| anyhow::anyhow!("missing `fn main`:\n{}", c290.wgsl))?;
    assert_eq!(
        fn_body.matches("bump()").count(),
        4,
        "all 4 impure `wgsl_call` invocations must run exactly once (no CSE/DCE/dup):\n{fn_body}"
    );
    let ret_pos = fn_body
        .find("return;")
        .ok_or_else(|| anyhow::anyhow!("missing early return:\n{fn_body}"))?;
    let first_bump = fn_body
        .find("bump()")
        .ok_or_else(|| anyhow::anyhow!("missing bump():\n{fn_body}"))?;
    assert!(
        ret_pos < first_bump,
        "`wgsl_call` must not hoist above `return_void`:\n{fn_body}"
    );
    let last_if = fn_body
        .rfind("if (")
        .ok_or_else(|| anyhow::anyhow!("missing inner `if`:\n{fn_body}"))?;
    let last_bump = fn_body
        .rfind("bump()")
        .ok_or_else(|| anyhow::anyhow!("missing inner bump():\n{fn_body}"))?;
    assert!(
        last_if < last_bump,
        "multi-use `wgsl_call` must stay inside its `if_` block:\n{fn_body}"
    );
    assert_eq!(
        fn_body.matches("pure_double(").count(),
        1,
        "`wgsl_call_pure` should still deduplicate via CSE:\n{fn_body}"
    );

    // C291: `loop_range` snapshots `end` into an immutable `let _end_N` before `for`.
    let c291_contract = ShaderContract::new("tsl_c291")
        .storage_rw(0, 0, "out_buf", StageMask::COMPUTE, Some(4))
        .compute_entry("main", [1, 1, 1]);
    let c291 = tsl::compile(c291_contract, |p| {
        let out = p.storage_rw(0, 0, "out_buf", "u32");
        p.compute("main", [1, 1, 1], |_| {
            let n = uint(4).to_var_named("n");
            loop_range(uint(0), n.get(), |i| {
                n.assign(uint(100));
                out.store(i, i);
            });
        });
    })?;
    let end_let = c291.wgsl.find("let _end_").ok_or_else(|| {
        anyhow::anyhow!("missing immutable loop bound `let _end_`:\n{}", c291.wgsl)
    })?;
    let for_pos = c291
        .wgsl
        .find("for (var ")
        .ok_or_else(|| anyhow::anyhow!("missing `for` loop:\n{}", c291.wgsl))?;
    assert!(
        end_let < for_pos && c291.wgsl.contains("< _end_"),
        "`loop_range` must snapshot `end` before `for`:\n{}",
        c291.wgsl
    );

    // C292: `while_` takes a condition closure and evaluates `Var::get`/`StorageRef::load` inside
    // the loop body on every iteration (never hoisted before the loop).
    let c292_contract = ShaderContract::new("tsl_c292")
        .storage_rw(0, 0, "out_buf", StageMask::COMPUTE, Some(4))
        .compute_entry("main", [1, 1, 1]);
    let c292 = tsl::compile(c292_contract, |p| {
        let out = p.storage_rw(0, 0, "out_buf", "u32");
        p.compute("main", [1, 1, 1], |_| {
            let v = uint(0).to_var_named("v");
            while_(
                || v.get().lt(out.load(uint(0))),
                || {
                    v.add_assign(uint(1));
                },
            );
            while_(
                || bool_(false),
                || {
                    v.add_assign(uint(1));
                },
            );
            out.store(uint(1), v.get());
        });
    })?;
    let loop_pos = c292.wgsl.find("loop {").ok_or_else(|| {
        anyhow::anyhow!("stateful `while_` must lower to `loop {{`:\n{}", c292.wgsl)
    })?;
    let snap_in_loop = c292.wgsl.find("let snap_").ok_or_else(|| {
        anyhow::anyhow!("missing `Var::get` snapshot in `while_`:\n{}", c292.wgsl)
    })?;
    let load_in_loop = c292
        .wgsl
        .find("let load_")
        .ok_or_else(|| anyhow::anyhow!("missing `StorageRef::load` in `while_`:\n{}", c292.wgsl))?;
    let break_pos = c292.wgsl.find("break;").ok_or_else(|| {
        anyhow::anyhow!("missing `break;` exit check in `while_`:\n{}", c292.wgsl)
    })?;
    assert!(
        loop_pos < snap_in_loop && loop_pos < load_in_loop && load_in_loop < break_pos,
        "`while_` condition loads/snapshots must stay inside `loop {{` before `break;`:\n{}",
        c292.wgsl
    );
    assert!(
        c292.wgsl.contains("while (false) {"),
        "pure `while_` condition should still emit concise `while (...)`:\n{}",
        c292.wgsl
    );
    Ok(())
}
