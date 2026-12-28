//! three.js code ported call for call. The JavaScript being ported is quoted above each block.
use anyhow::{Context, Result};
use std::time::Duration;
use vela::prelude::*;

#[test]
fn spinning_cube_ports_line_for_line() -> Result<()> {
    // const scene = new THREE.Scene();
    let mut scene = Scene::new();
    // const camera = new THREE.PerspectiveCamera(75, innerWidth / innerHeight, 0.1, 1000);
    // camera.position.z = 5;
    let camera = scene
        .add("camera")
        .at(0., 0., 5.)
        .with(Camera::perspective(75., 0.1, 1000.))
        .id();
    // const cube = new THREE.Mesh(new THREE.BoxGeometry(1, 2, 3),
    //                             new THREE.MeshStandardMaterial({ color: 0x00ff00 }));
    // cube.name = 'cube'; scene.add(cube);
    let cube = scene
        .add("cube")
        .with(Mesh::new(Geometry::box_geometry(1., 2., 3.)?, 0x00ff00))
        .id();
    // const metal = new THREE.MeshStandardMaterial({ color: 0xc2b8a3, metalness: 1, roughness: 0.2,
    //                                                emissive: 0x110000 });
    let metal = Material {
        color: Color::hex(0xc2b8a3),
        metalness: 1.,
        roughness: 0.2,
        emissive: Color::hex(0x110000),
    };
    // const ball = new THREE.Mesh(new THREE.SphereGeometry(0.5, 32, 16), metal); cube.add(ball);
    let ball = scene
        .child(cube, "ball")?
        .with(Mesh::new(Geometry::sphere_geometry(0.5, 32, 16)?, metal))
        .id();
    // const floor = new THREE.Mesh(new THREE.PlaneGeometry(10, 10), metal);
    // const post = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.4, 2, 16), metal);
    let floor = Geometry::plane_geometry(10., 10.)?;
    let post = Geometry::cylinder_geometry(0.2, 0.4, 2., 16)?;
    scene.child(ball, "floor")?.with(Mesh::new(floor, metal));
    scene
        .add("post")
        .at(3., 0., 0.)
        .with(Mesh::new(post, metal));
    // cube.rotation.y += 0.01;
    scene.transform_mut(cube)?.rotation *= Quat::from_rotation_y(0.01);
    // scene.getObjectByName('cube')
    assert_eq!(scene.get_object_by_name("cube"), Some(cube));
    // const names = []; cube.traverse(o => names.push(o.name));
    let mut names = Vec::new();
    scene.traverse(cube, |object| names.extend(scene.name(object)))?;
    assert_eq!(names, ["cube", "ball", "floor"]);
    assert!(
        scene
            .traverse(Scene::new().spawn("foreign"), |_| ())
            .is_err()
    );

    let mut list = RenderList::new();
    list.capture(&mut scene, camera, 320, 240)?;
    assert_eq!(list.instances().len(), 4);
    // PerspectiveCamera.fov is the vertical angle in degrees.
    let projection = list.projection_matrix();
    assert!((projection.y_axis.y - 1. / (37.5_f32.to_radians()).tan()).abs() < 1e-6);
    // THREE.Color converts sRGB hex to linear, and so does a hex material.
    assert_eq!(Color::hex(0xffffff), Vec3::ONE);
    assert_eq!(Color::hex(0x000000), Vec3::ZERO);
    assert!((Color::hex(0x808080).x - 0.21586).abs() < 1e-4);
    let green = scene.get::<Mesh>(cube).context("cube mesh")?.material;
    assert_eq!((green.color, green.metalness), (Vec3::Y, 0.));
    Ok(())
}

/// Outward winding and bounds of the primitives that mirror three.js geometries.
#[test]
fn threejs_primitives_are_closed_and_wound_outward() -> Result<()> {
    let outward = |g: &Geometry| {
        g.indices().as_chunks::<3>().0.iter().all(|t| {
            let [a, b, c] = t.map(|i| Vec3::from(g.vertices()[i as usize].position));
            let face = (b - a).cross(c - a);
            let normal: Vec3 = t
                .map(|i| Vec3::from(g.vertices()[i as usize].normal))
                .iter()
                .sum();
            face.length() > 1e-9 && face.dot(normal) > 0.
        })
    };
    let cuboid = Geometry::box_geometry(1., 2., 3.)?;
    assert_eq!(cuboid.bounds().half_size, Vec3::new(0.5, 1., 1.5));
    assert!(outward(&cuboid) && cuboid.indices().len() == 36);
    assert!(Geometry::box_geometry(1., 0., 1.).is_err());

    let plane = Geometry::plane_geometry(4., 2.)?;
    assert_eq!(plane.bounds().half_size, Vec3::new(2., 1., 0.));
    assert!(outward(&plane) && plane.vertices().iter().all(|v| v.normal == [0., 0., 1.]));

    for (top, bottom, triangles) in [
        (1., 1., 4 * 12),
        (0.5, 1., 4 * 12),
        (0., 1., 2 * 12),
        (1., 0., 2 * 12),
    ] {
        let g = Geometry::cylinder_geometry(top, bottom, 2., 12)?;
        assert_eq!(g.indices().len() / 3, triangles, "{top} {bottom}");
        assert!(outward(&g), "{top} {bottom}");
        let r = top.max(bottom);
        assert!(
            (g.bounds().half_size - Vec3::new(r, 1., r))
                .abs()
                .max_element()
                < 1e-6
        );
        // Closed: every edge is shared by exactly two triangles once positions are welded.
        let key = |i: u32| {
            g.vertices()[i as usize]
                .position
                .map(|x| (x * 1e5).round() as i64)
        };
        let mut edges = std::collections::HashMap::new();
        for t in g.indices().as_chunks::<3>().0 {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let (a, b) = (key(a), key(b));
                *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
        assert!(edges.values().all(|&n| n == 2), "{top} {bottom}");
    }
    assert!(Geometry::cylinder_geometry(0., 0., 1., 8).is_err());
    assert!(Geometry::cylinder_geometry(1., 1., 1., 2).is_err());

    let sphere = Geometry::sphere_geometry(1., 12, 6)?;
    assert!(outward(&sphere) && Geometry::sphere_geometry(1., 2, 2).is_err());
    assert!(Geometry::sphere_geometry(1., 3, 1).is_err());
    Ok(())
}

/// A lit box in front of a colored background, as three.js would set it up.
pub fn lit_scene() -> Result<(Scene, Object)> {
    // scene.background = new THREE.Color(0x204060);
    let mut scene = Scene::new();
    scene.background = Color::hex(0x204060);
    // const sun = new THREE.DirectionalLight(0xffffff, 3); sun.position.set(2, 4, 3); scene.add(sun);
    scene
        .add("sun")
        .at(2., 4., 3.)
        .with(DirectionalLight::new(Color::hex(0xffffff), 3.));
    // scene.add(new THREE.HemisphereLight(0x8fb4ff, 0x40301c, 1));
    scene.add("sky").with(HemisphereLight::new(
        Color::hex(0x8fb4ff),
        Color::hex(0x40301c),
        1.,
    ));
    scene
        .add("box")
        .with(Mesh::new(Geometry::box_geometry(2., 2., 2.)?, 0xd0d0d0));
    let camera = scene
        .add("camera")
        .at(0., 0., 6.)
        .with(Camera::perspective(50., 0.1, 100.))
        .id();
    Ok((scene, camera))
}

#[cfg(feature = "software")]
#[test]
fn render_scene_camera_reads_lights_and_background_from_the_scene() -> Result<()> {
    let (mut scene, camera) = lit_scene()?;
    // renderer.render(scene, camera);
    let mut canvas = Canvas::new(96, 64)?;
    canvas.render(&mut scene, camera)?;
    let pixel = |canvas: &Canvas, x: usize, y: usize| -> Result<[u8; 3]> {
        let i = (y * canvas.width() as usize + x) * 3;
        let px = canvas.pixels().get(i..i + 3).context("pixel")?;
        Ok([px[0], px[1], px[2]])
    };
    assert_eq!(pixel(&canvas, 1, 1)?, [0x20, 0x40, 0x60], "background");
    let lit = pixel(&canvas, 48, 32)?;
    assert!(lit.iter().all(|&c| c > 0x60), "the box is lit: {lit:?}");
    // The same frame through the explicit calls, with the light the scene objects describe.
    let light = Light::from_scene(&scene);
    assert_eq!(light.direction, Vec3::new(2., 4., 3.).normalize());
    assert_eq!(light.radiance, Vec3::splat(3.));
    let mut list = RenderList::new();
    list.capture(&mut scene, camera, 96, 64)?;
    let mut explicit = Canvas::new(96, 64)?;
    explicit.render_list(&list, light, scene.background);
    assert_eq!(canvas.pixels(), explicit.pixels());
    // A hidden light is off; without lights the box is black on the same background.
    let sun = scene.get_object_by_name("sun").context("sun")?;
    let sky = scene.get_object_by_name("sky").context("sky")?;
    scene.set_visible(sun, false)?;
    scene.set_visible(sky, false)?;
    canvas.render(&mut scene, camera)?;
    assert_eq!(Light::from_scene(&scene).radiance, Vec3::ZERO);
    assert_eq!(pixel(&canvas, 48, 32)?, [0, 0, 0]);
    assert_eq!(pixel(&canvas, 1, 1)?, [0x20, 0x40, 0x60]);
    assert!(canvas.render(&mut scene, sun).is_err(), "not a camera");
    Ok(())
}

#[test]
fn scene_world_app_send_sync_and_extract_many() -> Result<()> {
    let mut app = App::new();
    app.world.resources.insert(42u32);
    let cube = Geometry::box_geometry(1.0, 1.0, 1.0)?;
    for i in 0..8 {
        app.world
            .scene
            .add("box")
            .at(i as f32 * 2.0 - 7.0, 0.0, 0.0)
            .with(Mesh::new(cube.clone(), Color::hex(0x4080c0)));
    }
    let cam_a = app
        .world
        .scene
        .add("cam_a")
        .at(0.0, 2.0, 12.0)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(55.0, 0.1, 100.0))
        .id();
    let cam_b = app
        .world
        .scene
        .add("cam_b")
        .at(10.0, 4.0, 10.0)
        .look_at(Vec3::ZERO)
        .with(Camera::orthographic(12.0, 0.1, 100.0))
        .id();
    app.world.scene.update_world();

    // Move App (and Scene/World/Resources) cleanly onto another thread.
    let handle = std::thread::spawn(move || -> Result<usize> {
        let mut seq_a = RenderList::new();
        let mut seq_b = RenderList::new();
        seq_a.extract(&app.world.scene, cam_a, 320, 180)?;
        seq_b.extract(&app.world.scene, cam_b, 320, 180)?;

        let mut par_a = RenderList::new();
        let mut par_b = RenderList::new();
        RenderList::extract_many(
            &app.world.scene,
            &mut [(&mut par_a, cam_a, 320, 180), (&mut par_b, cam_b, 320, 180)],
        )?;
        assert_eq!(par_a.objects(), seq_a.objects());
        assert_eq!(par_b.objects(), seq_b.objects());
        assert_eq!(par_a.rows(), seq_a.rows());
        assert_eq!(par_b.rows(), seq_b.rows());
        assert_eq!(app.world.resources.get::<u32>(), Some(&42));
        Ok(par_a.objects().len() + par_b.objects().len())
    });
    let total = handle
        .join()
        .map_err(|_| anyhow::anyhow!("worker thread panicked"))??;
    assert!(total >= 12);
    Ok(())
}

#[test]
fn directional_target_multi_hemisphere_and_offcenter_ortho() -> Result<()> {
    let mut scene = Scene::new();
    scene.add("sun").at(4.0, 6.0, 3.0).with(
        DirectionalLight::new(Vec3::new(2.0, 1.5, 1.0), 2.0)
            .with_target(Vec3::new(1.0, 0.0, -1.0))
            .with_shadows(true)
            .with_shadow_extent(12.0)
            .with_source_radius(2.5),
    );
    scene.add("sky_a").with(HemisphereLight::new(
        Vec3::new(0.2, 0.3, 0.4),
        Vec3::new(0.05, 0.04, 0.03),
        1.0,
    ));
    scene.add("sky_b").with(HemisphereLight::new(
        Vec3::new(0.1, 0.2, 0.1),
        Vec3::new(0.02, 0.01, 0.02),
        2.0,
    ));
    let hidden_sky = scene
        .add("sky_hidden")
        .with(HemisphereLight::new(
            Vec3::splat(10.0),
            Vec3::splat(10.0),
            1.0,
        ))
        .id();
    scene.set_visible(hidden_sky, false)?;

    let cam = scene
        .add("ortho")
        .at(0.0, 0.0, 10.0)
        .look_at(Vec3::ZERO)
        .with(Camera::orthographic_off_center(
            -2.0, 6.0, 4.0, -4.0, 0.1, 50.0,
        ))
        .id();
    let cube = Geometry::box_geometry(1.0, 1.0, 1.0)?;
    let right_obj = scene
        .add("right")
        .at(5.0, 0.0, 0.0)
        .with(Mesh::new(cube.clone(), Color::hex(0xffffff)))
        .id();
    let left_out = scene
        .add("left_out")
        .at(-5.0, 0.0, 0.0)
        .with(Mesh::new(cube, Color::hex(0xffffff)))
        .id();
    scene.update_world();

    let light = Light::from_scene(&scene);
    let expected_dir = (Vec3::new(4.0, 6.0, 3.0) - Vec3::new(1.0, 0.0, -1.0)).normalize();
    assert!((light.direction - expected_dir).length() < 1e-5);
    assert!((light.radiance - Vec3::new(4.0, 3.0, 2.0)).length() < 1e-5);
    assert!((light.sky - Vec3::new(0.4, 0.7, 0.6)).length() < 1e-5);
    assert!((light.ground - Vec3::new(0.09, 0.06, 0.07)).length() < 1e-5);

    let mut list = RenderList::new();
    list.extract(&scene, cam, 200, 200)?;
    assert!(list.objects().contains(&right_obj));
    assert!(!list.objects().contains(&left_out));
    Ok(())
}

#[cfg(feature = "lighting")]
#[test]
fn point_and_spot_lights_extract_through_lighting_extractor() -> Result<()> {
    use vela::lighting::{LightingSettings, SceneLightingExtractor, sun_from_light};

    let mut scene = Scene::new();
    let cam = scene
        .add("camera")
        .at(0.0, 2.0, 10.0)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(55.0, 0.1, 100.0))
        .id();
    scene.add("point").at(-1.5, 1.0, 0.0).with(PointLight::new(
        Vec3::new(1.0, 0.5, 0.2),
        12.0,
        8.0,
    ));
    scene.add("spot").at(1.5, 3.0, 0.0).with(
        SpotLight::new(Vec3::new(0.2, 0.6, 1.0), 18.0, 12.0, 0.45, 0.3)
            .with_target(Vec3::new(1.5, 0.0, 0.0)),
    );
    scene
        .add("far_point")
        .at(0.0, 0.0, 200.0)
        .with(PointLight::new(Vec3::ONE, 5.0, 2.0));
    scene.update_world();

    let mut list = RenderList::new();
    list.extract(&scene, cam, 320, 180)?;
    let mut ext = SceneLightingExtractor::new();
    let settings = LightingSettings::default();
    ext.extract(
        &scene,
        &list,
        sun_from_light(Light::default(), 1.0),
        &settings,
        320,
        180,
    );
    assert_eq!(ext.local_lights.len(), 2);
    let has_point = ext.local_lights.iter().any(|l| l.spot_dir_cos[3] < -0.5);
    let has_spot = ext
        .local_lights
        .iter()
        .any(|l| (l.spot_dir_cos[3] - 0.45_f32.cos()).abs() < 1e-4 && l.spot_dir_cos[1] < -0.99);
    assert!(
        has_point,
        "PointLight must extract into Forward+ local_lights"
    );
    assert!(
        has_spot,
        "SpotLight with target must extract with downward direction"
    );
    Ok(())
}

#[test]
fn geometry_uvs_and_attributes_preserved_across_clustering_and_virtualization() -> Result<()> {
    let b = Geometry::box_geometry(1.0, 1.0, 1.0)?;
    assert_eq!(b.uvs().context("box uvs")?.len(), b.vertices().len());
    let p = Geometry::plane_geometry(2.0, 2.0)?;
    assert_eq!(p.uvs().context("plane uvs")?.len(), p.vertices().len());
    let c = Geometry::cylinder_geometry(0.5, 0.5, 1.0, 12)?;
    assert_eq!(c.uvs().context("cyl uvs")?.len(), c.vertices().len());
    let s = Geometry::sphere_geometry(1.0, 16, 12)?;
    assert_eq!(s.uvs().context("sphere uvs")?.len(), s.vertices().len());

    let colors: Vec<[f32; 4]> = (0..s.vertices().len())
        .map(|i| [i as f32 / 100.0, 0.5, 0.25, 1.0])
        .collect();
    let tangents = vec![[1.0, 0.0, 0.0, 1.0]; s.vertices().len()];
    let custom = s
        .with_colors(colors.clone())?
        .with_tangents(tangents.clone())?;
    assert_eq!(custom.colors(), Some(colors.as_slice()));
    assert_eq!(custom.tangents(), Some(tangents.as_slice()));

    #[cfg(feature = "virtual-geometry")]
    {
        let clustered = custom.clustered(16)?;
        assert_eq!(
            clustered.uvs().context("clustered uvs")?.len(),
            clustered.vertices().len()
        );
        assert_eq!(
            clustered.colors().context("clustered colors")?.len(),
            clustered.vertices().len()
        );
        assert_eq!(
            clustered.tangents().context("clustered tangents")?.len(),
            clustered.vertices().len()
        );

        let virtualized = custom.virtualized(16)?;
        assert_eq!(
            virtualized.uvs().context("virt uvs")?.len(),
            virtualized.vertices().len()
        );
        assert_eq!(
            virtualized.colors().context("virt colors")?.len(),
            virtualized.vertices().len()
        );
        assert_eq!(
            virtualized.tangents().context("virt tangents")?.len(),
            virtualized.vertices().len()
        );
    }
    Ok(())
}

#[test]
fn group_lod_instanced_mesh_raycaster_clock_and_pooled_capture() -> Result<()> {
    let mut clock = Clock::new();
    assert_eq!(clock.get_delta(), 0.0);
    std::thread::sleep(Duration::from_millis(2));
    let dt = clock.get_delta();
    assert!(dt > 0.0 && clock.get_elapsed_time() >= dt);

    let hi = Geometry::sphere_geometry(0.5, 16, 8)?;
    let mid = Geometry::sphere_geometry(0.5, 8, 4)?;
    let lo = Geometry::sphere_geometry(0.5, 4, 3)?;
    let mut lod = Lod::new();
    lod.add_level(lo.clone(), 0.2)?
        .add_level(hi.clone(), 0.0)?
        .add_level(mid.clone(), 0.05)?;
    let mut mesh = lod.into_mesh(Color::hex(0x33aa55))?;
    assert_eq!(mesh.lods().count(), 2);
    mesh.add_level(lo, 0.5)?;
    assert_eq!(mesh.lods().count(), 3);

    let mut scene = Scene::new();
    let grp = scene.group("rig").at(0.0, 1.0, 0.0).id();
    assert!(scene.get::<Group>(grp).is_some());

    let cube = Geometry::box_geometry(1.0, 1.0, 1.0)?;
    let mut im = InstancedMesh::new(cube, Color::hex(0x4060c0), 3);
    im.set_matrix_at(0, Affine3A::from_translation(Vec3::new(-3.0, 0.0, 0.0)));
    im.set_matrix_at(1, Affine3A::from_translation(Vec3::new(0.0, 0.0, 0.0)));
    im.set_matrix_at(2, Affine3A::from_translation(Vec3::new(3.0, 0.0, 0.0)));
    im.set_color_at(0, Color::hex(0xe04030));
    im.set_color_at(1, Color::hex(0x30d060));
    im.set_color_at(2, Color::hex(0x3080f0));
    let inst_obj = scene.add("cubes").with(im).id();
    scene.set_parent(inst_obj, Some(grp))?;

    let cam = scene
        .add("cam")
        .at(0.0, 1.0, 10.0)
        .look_at(Vec3::new(0.0, 1.0, 0.0))
        .with(Camera::perspective(50.0, 0.1, 100.0))
        .id();
    scene
        .add("sun")
        .at(2.0, 5.0, 4.0)
        .with(DirectionalLight::new(Vec3::ONE, 2.5));
    scene.update_world();

    let mut list = RenderList::new();
    list.extract(&scene, cam, 320, 240)?;
    assert_eq!(list.instances().len(), 3);

    // Raycaster hitting middle instance (index 1).
    let ray_mid = Raycaster::from_camera(Vec2::ZERO, &list).context("raycaster from_camera")?;
    let scene_hits = ray_mid.intersect_scene(&scene);
    assert_eq!(scene_hits.len(), 1);
    assert_eq!(scene_hits[0].object, inst_obj);
    assert_eq!(scene_hits[0].instance, 1);

    let list_hit = ray_mid
        .intersect_list(&list)
        .context("raycaster list hit")?;
    assert_eq!(list_hit.object, inst_obj);
    assert_eq!(list_hit.instance, 1);

    // Software rendering of InstancedMesh must draw distinct per-instance colors.
    #[cfg(feature = "software")]
    {
        let mut canvas = vela::software::Canvas::new(160, 120)?;
        canvas.render(&mut scene, cam)?;
        let center_px = &canvas.pixels()[(60 * 160 + 80) * 3..][..3];
        assert!(
            center_px[1] > center_px[0] && center_px[1] > center_px[2],
            "middle instanced cube should render green, got {center_px:?}"
        );
    }

    // Pooled DevTools capture must pick exact InstancedMesh instance and recycle backing lists.
    #[cfg(feature = "devtools")]
    {
        let probe = vela::devtools::Probe::default();
        let f1 = probe.capture_scene(&scene, Time::default(), cam, &list)?;
        let picked = f1.pick.as_ref().context("f1 pick")?(0.0, 0.0);
        assert_eq!(picked["id"].as_str(), Some(inst_obj.debug_id().as_str()));
        let f2 = probe.capture_scene(&scene, Time::default(), cam, &list)?;
        assert_eq!(
            f2.pick.as_ref().context("f2 pick")?(0.0, 0.0)["id"],
            picked["id"]
        );
        drop(f1);
        drop(f2);
        // Move camera so pick_key changes -> old pooled list recycles into pick_pool.
        scene.transform_mut(cam)?.position.z = 11.0;
        scene.update_world();
        list.extract(&scene, cam, 320, 240)?;
        let _f3 = probe.capture_scene(&scene, Time::default(), cam, &list)?;
        let pool_len = probe.pick_pool.0.lock().map(|g| g.len()).unwrap_or(0);
        assert!(pool_len <= 8);
    }
    Ok(())
}

#[test]
fn mesh_distance_screen_culling_and_lod_group() -> Result<()> {
    let mut scene = Scene::new();
    let cam = scene
        .add("cam")
        .at(0.0, 0.0, 0.0)
        .with(Camera::perspective(60.0, 0.1, 500.0))
        .id();
    let box_geo = Geometry::box_geometry(1.0, 1.0, 1.0)?;
    let near_obj = scene
        .add("near")
        .at(0.0, 0.0, -5.0)
        .with(Mesh::new(box_geo.clone(), 0xffffff).with_max_distance(10.0))
        .id();
    let far_obj = scene
        .add("far")
        .at(0.0, 0.0, -40.0)
        .with(Mesh::new(box_geo.clone(), 0xffffff).with_max_distance(10.0))
        .id();
    let tiny_obj = scene
        .add("tiny")
        .at(0.0, 0.0, -200.0)
        .with(Mesh::new(box_geo.clone(), 0xffffff).with_min_screen_pixels(20.0))
        .id();
    scene.update_world();
    let mut list = RenderList::default();
    list.extract(&scene, cam, 640, 360)?;
    let objs = list.objects();
    assert!(objs.contains(&near_obj));
    assert!(
        !objs.contains(&far_obj),
        "far mesh beyond max_distance should cull"
    );
    assert!(
        !objs.contains(&tiny_obj),
        "tiny mesh below min_screen_pixels should cull"
    );

    // LodGroup distance switching + cull-out
    let hi = scene
        .add("lod_hi")
        .at(0.0, 0.0, -8.0)
        .with(Mesh::new(box_geo.clone(), 0xff0000))
        .id();
    let lo = scene
        .add("lod_lo")
        .at(0.0, 0.0, -8.0)
        .with(Mesh::new(box_geo, 0x00ff00))
        .id();
    let grp = scene
        .add("group")
        .at(0.0, 0.0, -80.0)
        .with(
            LodGroup::new(1.0)
                .with_hysteresis(0.0)
                .with_max_distance(50.0)
                .add_level(0.0, vec![hi])
                .add_level(15.0, vec![lo]),
        )
        .id();
    scene.update_world();
    assert_eq!(LodGroup::update_all(&mut scene, cam, 360)?, 1);
    assert!(!scene.is_visible(hi) && !scene.is_visible(lo));
    assert_eq!(LodGroup::update_all(&mut scene, cam, 360)?, 0);
    scene.transform_mut(grp)?.position.z = -8.0;
    scene.update_world();
    LodGroup::update_all(&mut scene, cam, 360)?;
    assert!(scene.is_visible(hi) && !scene.is_visible(lo));

    scene.transform_mut(grp)?.position.z = -25.0;
    scene.update_world();
    LodGroup::update_all(&mut scene, cam, 360)?;
    assert!(!scene.is_visible(hi) && scene.is_visible(lo));

    scene.transform_mut(grp)?.position.z = -80.0;
    scene.update_world();
    LodGroup::update_all(&mut scene, cam, 360)?;
    assert!(!scene.is_visible(hi) && !scene.is_visible(lo));
    Ok(())
}
