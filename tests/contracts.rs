//! Public API contracts. Each file under tests/ is a separate integration crate.
use anyhow::Context;
use std::time::Duration;
use vela::prelude::*;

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
    let cube = Geometry::cube(1.)?;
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
        .with(Mesh::new(Geometry::sphere(1., 16)?, Vec3::ONE).with_lod(cube, 0.02)?);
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
fn sphere_cloud_packing_culling_and_picking() -> anyhow::Result<()> {
    let mat = Material {
        color: Vec3::new(0.2, 0.6, 1.0),
        roughness: 0.3,
        metallic: 0.5,
        emission: Vec3::new(1.5, 0.25, 0.75),
    };
    let s = Sphere::new(Vec3::new(0., 0., -4.), 0.5, mat).with_orbital(Orbital::Dz2, 3.0, 0.5, 1.0);
    let roundtrip = s.material();
    assert!((roundtrip.color - mat.color).length() < 0.02);
    assert!((roundtrip.emission - mat.emission).length() < 0.02);
    assert!((roundtrip.roughness - mat.roughness).abs() < 0.02);
    assert!((roundtrip.metallic - mat.metallic).abs() < 0.02);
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
        .with(Camera::perspective(1.2, 0.5, 10.))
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
    scene
        .add("far")
        .at(0., 0., -4.)
        .with(Mesh::new(Geometry::cube(2.)?, Material::glow(Vec3::Y)));
    let mut view = RenderList::new();
    view.capture(&mut scene, camera, 65, 65)?;
    let mut canvas = Canvas::new(65, 65)?;
    canvas.render(&view, Light::default(), Vec3::ZERO);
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
