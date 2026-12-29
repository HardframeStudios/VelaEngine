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

#[cfg(feature = "lighting")]
#[test]
fn packed_lights_follow_filtered_sources_and_world_positions() -> Result<()> {
    use vela::lighting::{LightingSettings, SceneLightingExtractor, cluster::LocalLight};

    let mut scene = Scene::new();
    let camera = scene
        .add("camera")
        .with(Camera::perspective(55., 0.1, 100.))
        .id();
    // Different indices in the component column, culling streams and visible output.
    scene
        .add("behind")
        .at(0., 0., 20.)
        .with(LocalLight::point(Vec3::ONE, 1.));
    scene.add("off").with(PointLight::new(Vec3::ONE, 0., 2.));
    let point = scene
        .add("point")
        .at(1., 2., -8.)
        .with(PointLight::new(Vec3::X, 4., 0.).with_shadows(true))
        .id();
    scene
        .add("spot")
        .at(0., 1., -6.)
        .with(SpotLight::new(Vec3::Y, 1., 3., 0.5, 0.2));
    scene
        .add("area")
        .at(0., 0., -4.)
        .with(RectAreaLight::new(Vec3::ONE, 1., 6., 8.).with_distance(2.));
    scene.update_world();
    let mut view = RenderList::new();
    view.extract(&scene, camera, 320, 180)?;
    let mut extractor = SceneLightingExtractor::new();
    let settings = LightingSettings::default();
    extractor.extract_local_lights(&scene, &view, &settings, 320, 180);
    let packed = &extractor.local_lights;
    assert_eq!(packed.len(), 3);
    assert_eq!(packed[0].world_pos_radius, [1., 2., -8., 20.]);
    assert_eq!(packed[0].color_falloff, [4., 0., 0., 0.]);
    assert_eq!(packed[1].world_pos_radius, [0., 1., -6., 3.]);
    assert_eq!(packed[2].world_pos_radius, [0., 0., -4., 7.]);
    #[cfg(feature = "local-shadows")]
    {
        let candidate = &extractor.local_shadow_candidates[0];
        assert_eq!(candidate.key_id as u32, point.slot);
        assert_eq!(candidate.light_index, 0);
    }
    scene.remove(point)?;
    scene.update_world();
    extractor.extract_local_lights(&scene, &view, &settings, 320, 180);
    assert_eq!(extractor.local_lights.len(), 2);
    assert_eq!(
        extractor.local_lights[0].world_pos_radius,
        [0., 1., -6., 3.]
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

#[test]
fn surface_with_uvs_matches_surface_preserves_seams_and_simd_indices() -> Result<()> {
    use vela::geometry::grid::{
        all_finite_f32_simd, max_index_simd, push_grid_indices_scalar, push_grid_indices_simd,
    };

    // 1. SIMD grid index parity across all tail lengths 1..=19.
    for u in 1u32..=19 {
        for v in [1u32, 2, 5] {
            let mut simd = Vec::new();
            let mut scalar = Vec::new();
            push_grid_indices_simd(&mut simd, 7, u, v);
            push_grid_indices_scalar(&mut scalar, 7, u, v);
            assert_eq!(simd, scalar, "index mismatch at grid {u}x{v}");
            assert_eq!(
                max_index_simd(&simd),
                simd.iter().copied().max().unwrap_or(0)
            );
        }
    }
    assert!(all_finite_f32_simd(&[0.0, 1.0, -2.5, 42.0, 1e20]));
    assert!(!all_finite_f32_simd(&[0.0, 1.0, f32::NAN, 4.0, 5.0]));
    assert!(!all_finite_f32_simd(&[0.0, 1.0, 2.0, 3.0, f32::INFINITY]));

    // 2. Weld bead around a pipe: U repeats 6x around circumference, V spans bead once.
    // Boundary seam vertices (x == 0 and x == u) share position/normal while U differs by 6.0.
    let repeats = 6.0_f32;
    let u_segs = 24u32;
    let v_segs = 8u32;
    let pipe_r = 0.08_f32;
    let bead_r = 0.004_f32;
    let geom = Geometry::surface_with_uvs(u_segs, v_segs, |u, v| {
        let theta = if u == 1.0 {
            0.0
        } else {
            u * std::f32::consts::TAU
        };
        let (s, c) = theta.sin_cos();
        let phi = (v - 0.5) * std::f32::consts::PI;
        let radial = pipe_r + bead_r * phi.cos();
        let pos = Vec3::new(radial * c, bead_r * phi.sin(), radial * s);
        let n = Vec3::new(phi.cos() * c, phi.sin(), phi.cos() * s).normalize();
        (Vertex::new(pos, n), [u * repeats, v])
    })?;
    let uvs = geom.uvs().ok_or_else(|| anyhow::anyhow!("missing uvs"))?;
    assert_eq!(
        geom.vertices().len(),
        ((u_segs + 1) * (v_segs + 1)) as usize
    );
    assert_eq!(uvs.len(), geom.vertices().len());
    assert_eq!(geom.indices().len(), (u_segs * v_segs * 6) as usize);

    // Check duplicate boundary seam vertices: coincident pos/normal, U differs by `repeats`.
    let stride = (u_segs + 1) as usize;
    for y in 0..=v_segs as usize {
        let first = y * stride;
        let last = first + u_segs as usize;
        assert!(
            (Vec3::from(geom.vertices()[first].position)
                - Vec3::from(geom.vertices()[last].position))
            .length()
                < 1e-6
        );
        assert!(
            (Vec3::from(geom.vertices()[first].normal) - Vec3::from(geom.vertices()[last].normal))
                .length()
                < 1e-6
        );
        assert!((uvs[first][0]).abs() < 1e-6);
        assert!((uvs[last][0] - repeats).abs() < 1e-6);
    }

    // 3. Rejects non-finite UVs cleanly.
    let bad = Geometry::surface_with_uvs(2, 2, |u, v| {
        (Vertex::new(Vec3::new(u, v, 0.0), Vec3::Z), [f32::NAN, v])
    });
    assert!(matches!(
        bad,
        Err(vela::geometry::GeometryError::InvalidVertex)
    ));
    Ok(())
}

#[test]
fn beveled_box_is_watertight_continuous_across_uv_seams_and_supports_face_uvs() -> Result<()> {
    use std::collections::HashMap;
    use vela::geometry::beveled::{project_beveled_vertices_scalar, project_beveled_vertices_simd};

    // 1. Default 1-segment stock matches 96 vertices, 108 triangles (six 4x4 grids).
    let rail = Geometry::beveled_box(0.8, 0.06, 0.04, 0.0025)?;
    assert_eq!(rail.vertices().len(), 96);
    assert_eq!(rail.indices().len(), 108 * 3);
    assert_eq!(rail.uvs().map(<[[f32; 2]]>::len), Some(96));
    assert!((rail.bounds().half_size - Vec3::new(0.4, 0.03, 0.02)).length() < 1e-6);

    // 2. Verify outward winding, non-degenerate triangles, watertightness, and continuous seam normals
    // across both segments=1 (stack path) and segments=4 (heap path).
    for (segments, expected_verts, expected_tris) in [(1u32, 96usize, 108usize), (4, 600, 972)] {
        let world_offset = Vec3::new(1.25, 0.4, -0.3);
        let stock = Geometry::beveled_box_with_uvs(
            0.6,
            0.12,
            0.05,
            BeveledBoxOptions::new(0.003).with_segments(segments),
            |face, local_pos| {
                let p = local_pos + world_offset;
                match face {
                    BoxFace::PosZ | BoxFace::NegZ => [p.x * 2.0, p.y * 2.0],
                    BoxFace::PosX | BoxFace::NegX => [p.z * 2.0, p.y * 2.0],
                    BoxFace::PosY | BoxFace::NegY => [p.x * 2.0, p.z * 2.0],
                }
            },
        )?;
        assert_eq!(stock.vertices().len(), expected_verts);
        assert_eq!(stock.indices().len(), expected_tris * 3);

        let verts = stock.vertices();
        let idx = stock.indices();
        let quant = |p: [f32; 3]| -> [i32; 3] {
            [
                (p[0] * 100_000.0).round() as i32,
                (p[1] * 100_000.0).round() as i32,
                (p[2] * 100_000.0).round() as i32,
            ]
        };

        // Every triangle has positive area and outward CCW winding matching all 3 vertex normals.
        let mut edges: HashMap<([i32; 3], [i32; 3]), usize> = HashMap::with_capacity(idx.len());
        for tri in idx.as_chunks::<3>().0 {
            let a = Vec3::from(verts[tri[0] as usize].position);
            let b = Vec3::from(verts[tri[1] as usize].position);
            let c = Vec3::from(verts[tri[2] as usize].position);
            let face_n = (b - a).cross(c - a);
            assert!(
                face_n.length() > 1e-11,
                "degenerate triangle on beveled box"
            );
            for &vi in tri {
                let vn = Vec3::from(verts[vi as usize].normal);
                assert!((vn.length() - 1.0).abs() < 1e-5, "non-unit normal: {vn:?}");
                assert!(
                    face_n.dot(vn) > 0.0,
                    "inverted winding: face={face_n:?}, vn={vn:?}"
                );
            }
            let qs = [
                quant(verts[tri[0] as usize].position),
                quant(verts[tri[1] as usize].position),
                quant(verts[tri[2] as usize].position),
            ];
            for e in [(qs[0], qs[1]), (qs[1], qs[2]), (qs[2], qs[0])] {
                let key = if e.0 <= e.1 { (e.0, e.1) } else { (e.1, e.0) };
                *edges.entry(key).or_insert(0) += 1;
            }
        }
        assert!(
            edges.values().all(|&count| count == 2),
            "beveled box must be watertight (every welded edge shared by 2 triangles)"
        );

        // Coincident vertices across UV seams must have continuous identical normals.
        let mut normals_by_pos: HashMap<[i32; 3], Vec3> = HashMap::with_capacity(verts.len());
        let mut shared_seams = 0usize;
        for v in verts {
            let key = quant(v.position);
            let n = Vec3::from(v.normal);
            if let Some(&prev) = normals_by_pos.get(&key) {
                assert!(
                    (prev - n).length() < 1e-5,
                    "seam normal discontinuity at {key:?}: {prev:?} vs {n:?}"
                );
                shared_seams += 1;
            } else {
                normals_by_pos.insert(key, n);
            }
        }
        assert!(shared_seams > 0);
    }

    // 3. Zero bevel produces crisp 24-vertex box using the same callback.
    let sharp =
        Geometry::beveled_box_with_uvs(0.5, 0.5, 0.5, BeveledBoxOptions::new(0.0), |_face, p| {
            [p.x + 0.5, p.y + 0.5]
        })?;
    assert_eq!(sharp.vertices().len(), 24);
    assert_eq!(sharp.indices().len(), 36);

    // 4. SIMD vs scalar bevel projection parity across tail sizes.
    let px = [0.2, 0.2, -0.2, -0.2, 0.1, 0.0, -0.1];
    let py = [0.1, -0.1, 0.1, -0.1, 0.1, 0.1, -0.1];
    let pz = [0.05, 0.05, 0.05, -0.05, 0.05, 0.05, 0.05];
    let inner = Vec3::new(0.19, 0.09, 0.04);
    let mut simd_v = vec![Vertex::new(Vec3::ZERO, Vec3::Y); px.len()];
    let mut scalar_v = vec![Vertex::new(Vec3::ZERO, Vec3::Y); px.len()];
    project_beveled_vertices_simd(&px, &py, &pz, inner, 0.01, &mut simd_v);
    project_beveled_vertices_scalar(&px, &py, &pz, inner, 0.01, &mut scalar_v);
    for (a, b) in simd_v.iter().zip(&scalar_v) {
        assert!((Vec3::from(a.position) - Vec3::from(b.position)).length() < 1e-6);
        assert!((Vec3::from(a.normal) - Vec3::from(b.normal)).length() < 1e-6);
    }

    // 5. Invalid bevel dimensions rejected.
    assert!(matches!(
        Geometry::beveled_box(0.1, 0.1, 0.1, 0.05),
        Err(vela::geometry::GeometryError::InvalidDimension)
    ));
    assert!(matches!(
        Geometry::beveled_box(0.1, 0.1, 0.1, -0.001),
        Err(vela::geometry::GeometryError::InvalidDimension)
    ));
    assert!(matches!(
        Geometry::beveled_box_with_uvs(
            0.1,
            0.1,
            0.1,
            BeveledBoxOptions::new(0.003).with_segments(0),
            |_, _| [0.0, 0.0]
        ),
        Err(vela::geometry::GeometryError::InvalidDimension)
    ));
    Ok(())
}

#[test]
fn simd_uv_phase_packing_matches_scalar_across_edge_values_and_tails() {
    use vela::simd::pack::{
        pack_uv_phase, pack_uv_phases_scalar, pack_uv_phases_unorm16x2, unpack_uv_phase,
    };

    let edge_cases = [
        Vec2::new(0.0, 0.0),
        Vec2::new(1.0, 1.0),
        Vec2::new(-1.0, -0.5),
        Vec2::new(-1e-8, 0.25),
        Vec2::new(3.75, -2.3333),
        Vec2::new(0.0, 0.33333334),
        Vec2::new(f32::NAN, 0.5),
        Vec2::new(f32::INFINITY, f32::NEG_INFINITY),
        Vec2::new(0.99999, 0.00001),
        Vec2::new(-0.0, 2.0),
        Vec2::new(-f32::MIN_POSITIVE, 1.0 - f32::EPSILON * 0.5),
        Vec2::new(f32::MAX, f32::MIN),
    ];
    for len in 0..=19 {
        let src: Vec<Vec2> = (0..len).map(|i| edge_cases[i % edge_cases.len()]).collect();
        let mut scalar = vec![0u32; len];
        let mut simd = vec![0u32; len];
        pack_uv_phases_scalar(&mut scalar, &src);
        pack_uv_phases_unorm16x2(&mut simd, &src);
        assert_eq!(simd, scalar, "UV phase SIMD mismatch at len={len}");
    }
    // Offset both streams, and end on every possible partial block. Distinct
    // pairs expose swaps across 128-bit lanes; sentinels catch excess stores.
    let phases: [Vec2; 36] =
        std::array::from_fn(|i| Vec2::new((i as f32 + 0.5) / 65535., -(i as f32 + 1.) / 64.));
    for n in 0..=32 {
        for (inputs, outputs) in [(n, n + 2), (n + 2, n)] {
            let mut expected = [0xdead_beef; 36];
            let mut actual = expected;
            let src = &phases[1..1 + inputs];
            pack_uv_phases_scalar(&mut expected[1..1 + outputs], src);
            pack_uv_phases_unorm16x2(&mut actual[1..1 + outputs], src);
            assert_eq!(actual, expected, "input={inputs} output={outputs}");
        }
    }
    let packed = pack_uv_phase(Vec2::new(0.0, 0.5));
    let unpacked = unpack_uv_phase(packed);
    assert!(unpacked.x.abs() < 1e-5);
    assert!((unpacked.y - 0.5).abs() < 1e-4);
}

#[test]
fn raycaster_intersect_scene_nearest_and_render_list_local_instance_index() -> Result<()> {
    let mut scene = Scene::new();
    let cam = scene
        .add("cam")
        .at(0.0, 0.0, 12.0)
        .with(Camera::perspective(60.0f32.to_radians(), 0.1, 100.0))
        .id();

    let door_geom = Geometry::box_geometry(0.8, 2.0, 0.2)?;
    let mut doors = InstancedMesh::new(door_geom, Material::default(), 24);
    for i in 0..24 {
        let z = -(i as f32) * 1.5;
        let x = if i % 4 == 2 {
            0.0
        } else {
            (i as f32 + 1.0) * 3.0
        };
        doors.set_matrix_at(i, Affine3A::from_translation(Vec3::new(x, 0.0, z)));
    }
    let doors_id = scene.add("doors").at(0.0, 0.0, 2.0).with(doors).id();
    scene.update_world();

    // Axis-aligned ray along -Z (zero X and Y direction components) hits door #2 nearest, then #6, #10, ...
    let ray = Raycaster::new(Vec3::new(0.0, 0.0, 10.0), Vec3::NEG_Z);
    let all = ray.intersect_scene(&scene);
    let Some(nearest) = ray.intersect_scene_nearest(&scene) else {
        anyhow::bail!("expected nearest door hit");
    };
    assert_eq!(nearest.object, doors_id);
    assert_eq!(nearest.instance, 2);
    assert!(!all.is_empty());
    assert_eq!(all[0].object, nearest.object);
    assert_eq!(all[0].instance, nearest.instance);
    assert!((all[0].position - nearest.position).length() < 1e-5);

    // Axis-aligned ray grazing an exact box face (`x == 0.4`, `dx == 0.0` -> `0.0 * Inf = NaN` slab test)
    let grazing = Raycaster::new(Vec3::new(0.4, 0.0, 10.0), Vec3::NEG_Z);
    let graze_hit = grazing.intersect_scene_nearest(&scene);
    assert!(
        graze_hit.is_some_and(|h| h.object == doors_id && h.instance == 2),
        "axis-aligned ray on exact box face must not falsely miss: {graze_hit:?}"
    );

    // RenderList::pick + RenderList::local_instance_index recovers exact InstancedMesh transform index.
    let mut list = RenderList::default();
    list.capture(&mut scene, cam, 1280, 720)?;
    let Some(pick_hit) = list.pick(Vec2::ZERO) else {
        anyhow::bail!("expected RenderList::pick hit");
    };
    assert_eq!(pick_hit.object, doors_id);
    assert_eq!(list.local_instance_index(pick_hit.instance), Some(2));
    Ok(())
}

#[test]
fn surface_grid_with_uvs_passes_exact_indices_and_preserves_independent_seam_uvs() -> Result<()> {
    let mut visited = Vec::with_capacity(20);
    let cols = 4u32;
    let rows = 3u32;
    let grid = Geometry::surface_grid_with_uvs(cols, rows, |col, row| {
        visited.push((col, row));
        let u = col as f32 / cols as f32;
        let v = row as f32 / rows as f32;
        let angle = u * std::f32::consts::TAU;
        // Closed cylinder meridian where col == 0 and col == cols share exact 3D position
        // while retaining independent seam UVs (0.0 vs 1.0).
        let pos = Vec3::new(angle.cos(), v * 2.0, angle.sin());
        let normal = Vec3::new(angle.cos(), 0.0, angle.sin());
        (Vertex::new(pos, normal), [u, v * 3.0])
    })?;
    let expected_verts = ((cols + 1) * (rows + 1)) as usize;
    assert_eq!(visited.len(), expected_verts);
    assert_eq!(grid.vertices().len(), expected_verts);
    assert_eq!(grid.indices().len(), (cols * rows * 6) as usize);
    // Exact row-major (col, row) visit order
    assert_eq!(visited[0], (0, 0));
    assert_eq!(visited[cols as usize], (cols, 0));
    assert_eq!(visited[(cols + 1) as usize], (0, 1));
    assert_eq!(visited[expected_verts - 1], (cols, rows));
    // Independent seam UVs at shared 3D meridian
    let uvs = grid.uvs().ok_or_else(|| anyhow::anyhow!("expected UVs"))?;
    let seam_start = 0usize;
    let seam_end = cols as usize;
    assert!(
        (Vec3::from(grid.vertices()[seam_start].position)
            - Vec3::from(grid.vertices()[seam_end].position))
        .length()
            < 1e-5
    );
    assert!((uvs[seam_start][0] - 0.0).abs() < 1e-6);
    assert!((uvs[seam_end][0] - 1.0).abs() < 1e-6);
    Ok(())
}

#[test]
fn directional_light_primary_selection_follows_visibility_over_zero_intensity() -> Result<()> {
    let mut scene = Scene::new();
    let sun_a = scene
        .add("sun_a")
        .at(5.0, 10.0, 2.0)
        .with(DirectionalLight::new(Vec3::new(1.0, 0.2, 0.1), 0.0).with_shadows(true))
        .id();
    let sun_b = scene
        .add("sun_b")
        .at(-3.0, 8.0, 4.0)
        .with(DirectionalLight::new(Vec3::new(0.2, 0.9, 1.0), 3.0).with_shadows(true))
        .id();
    scene.update_world();

    // First visible DirectionalLight wins even with intensity == 0.0.
    let (first_world, first_sun) = DirectionalLight::primary_from_scene(&scene)
        .ok_or_else(|| anyhow::anyhow!("expected visible primary directional light"))?;
    assert_eq!(first_sun.intensity, 0.0);
    assert!((Vec3::from(first_world.translation) - Vec3::new(5.0, 10.0, 2.0)).length() < 1e-5);
    let light_a = Light::from_scene(&scene);
    assert!(light_a.radiance.max_element() == 0.0);

    // Switching visibility selects sun_b cleanly.
    let _ = scene.set_visible(sun_a, false);
    scene.update_world();
    let (second_world, second_sun) = DirectionalLight::primary_from_scene(&scene)
        .ok_or_else(|| anyhow::anyhow!("expected sun_b once sun_a is hidden"))?;
    assert_eq!(second_sun.intensity, 3.0);
    assert!((Vec3::from(second_world.translation) - Vec3::new(-3.0, 8.0, 4.0)).length() < 1e-5);
    let _ = sun_b;
    let light_b = Light::from_scene(&scene);
    assert!(light_b.radiance.z > 2.5);
    Ok(())
}

#[cfg(feature = "shader")]
#[test]
fn ggx_rect_subtract_and_signed_rim_coverage_match_exact_integrals() {
    use vela::shader::ggx::{
        ggx_interval, ggx_rect_integral, ggx_rect_subtract, signed_coverage,
        signed_interval_coverage, signed_rim_coverage,
    };
    let alpha = [0.05, 0.15];
    let outer = ggx_rect_integral([0.0, 0.0], [0.5, 0.4], alpha);
    assert!((outer - ggx_interval(0.0, 0.5, 0.05) * ggx_interval(0.0, 0.4, 0.15)).abs() < 1e-6);

    // Subtracting a central vertical mullion reduces the integral strictly; outside hole leaves it intact.
    let with_rail = ggx_rect_subtract([0.0, 0.0], [0.5, 0.4], [0.0, 0.0], [0.05, 0.5], alpha);
    assert!(with_rail < outer && with_rail > 0.0);
    let disjoint = ggx_rect_subtract([0.0, 0.0], [0.5, 0.4], [2.0, 0.0], [0.1, 0.4], alpha);
    assert!((disjoint - outer).abs() < 1e-6);

    // Signed coverage & subpixel rim conservation.
    assert!((signed_coverage(0.0, 1.0) - 0.5).abs() < 1e-6);
    assert!((signed_coverage(1.0, 1.0) - 1.0).abs() < 1e-6);
    assert!((signed_coverage(-1.0, 1.0) - 0.0).abs() < 1e-6);
    // A 0.2-px wide rim centered on a 1.0-px filter footprint preserves exact 0.2 coverage.
    assert!((signed_rim_coverage(0.0, 0.1, 1.0) - 0.2).abs() < 1e-6);
    assert!((signed_interval_coverage(0.0, 0.0, 0.3, 1.0) - 0.3).abs() < 1e-6);
}

#[cfg(feature = "shell-clip")]
#[test]
fn shell_clip_thin_walled_bowl_preserves_inner_outer_materials_uv_seams_and_caps() -> Result<()> {
    use vela::geometry::{
        ClipPlane, CutCapMaterial, IndexedSurface, IndexedSurfaceClipper, SurfaceSubmesh,
        TetraVolume, clip, orient3d_f64,
    };

    // Build a concave thin-walled hemispherical bowl with:
    // - outer shell (material 0, R = 1.0)
    // - inner shell (material 1, R = 0.85, inward-facing normals)
    // - explicit UV seam at col == 0 (u = 0.0) and col == cols (u = 1.0) sharing exact 3D positions
    // - conforming positive prism tetrahedra sharing mesh positions (zero Steiner points)
    let cols = 16usize;
    let rows = 8usize;
    let stride = (cols + 1) * (rows + 1);
    let mut vertices = Vec::with_capacity(stride * 2);
    let mut uvs = Vec::with_capacity(stride * 2);

    for (shell, radius) in [(0usize, 1.0f32), (1usize, 0.85f32)] {
        let sign = if shell == 0 { 1.0f32 } else { -1.0f32 };
        for r in 0..=rows {
            // Avoid degenerate pole by starting at polar angle 0.15 rad up to pi/2 (open rim at y = 0).
            let v = r as f32 / rows as f32;
            let phi = 0.15 + v * (std::f32::consts::FRAC_PI_2 - 0.15);
            let sin_p = phi.sin();
            let cos_p = phi.cos();
            for c in 0..=cols {
                let u = c as f32 / cols as f32;
                let th = u * std::f32::consts::TAU;
                let dir = Vec3::new(sin_p * th.cos(), -cos_p, sin_p * th.sin());
                vertices.push(Vertex::new(dir * radius, dir * sign));
                uvs.push([u, v]);
            }
        }
    }

    let mut outer_idx = Vec::with_capacity(cols * rows * 6);
    let mut inner_idx = Vec::with_capacity(cols * rows * 6);
    let mut tets = Vec::with_capacity(cols * rows * 6);

    let canon = |r: usize, c: usize, shell: usize| -> u32 {
        // Canonical position index wraps seam col == cols -> col == 0 for tet connectivity,
        // while outer_idx / inner_idx retain distinct seam indices (col == 0 vs col == cols)!
        let cc = if c == cols { 0 } else { c };
        (shell * stride + r * (cols + 1) + cc) as u32
    };

    let push_prism = |tets: &mut Vec<[u32; 4]>, o: [u32; 3], i: [u32; 3]| {
        let rot = if o[0] <= o[1] && o[0] <= o[2] {
            0
        } else if o[1] <= o[2] {
            1
        } else {
            2
        };
        let a = [o[rot], o[(rot + 1) % 3], o[(rot + 2) % 3]];
        let b = [i[rot], i[(rot + 1) % 3], i[(rot + 2) % 3]];
        let mut raw = if a[1] < a[2] {
            [
                [a[0], a[1], a[2], b[2]],
                [a[0], a[1], b[2], b[1]],
                [a[0], b[1], b[2], b[0]],
            ]
        } else {
            [
                [a[0], a[1], a[2], b[1]],
                [a[0], a[2], b[2], b[1]],
                [a[0], b[1], b[2], b[0]],
            ]
        };
        for tet in &mut raw {
            let det = orient3d_f64(
                vertices[tet[0] as usize].position,
                vertices[tet[1] as usize].position,
                vertices[tet[2] as usize].position,
                vertices[tet[3] as usize].position,
            );
            if det < 0.0 {
                tet.swap(1, 2);
            }
            tets.push(*tet);
        }
    };

    for r in 0..rows {
        for c in 0..cols {
            let o00 = (r * (cols + 1) + c) as u32;
            let o10 = o00 + 1;
            let o01 = o00 + (cols + 1) as u32;
            let o11 = o01 + 1;
            outer_idx.extend_from_slice(&[o00, o10, o11, o00, o11, o01]);

            let i00 = o00 + stride as u32;
            let i10 = o10 + stride as u32;
            let i01 = o01 + stride as u32;
            let i11 = o11 + stride as u32;
            inner_idx.extend_from_slice(&[i00, i11, i10, i00, i01, i11]);

            let co00 = canon(r, c, 0);
            let co10 = canon(r, c + 1, 0);
            let co01 = canon(r + 1, c, 0);
            let co11 = canon(r + 1, c + 1, 0);
            let ci00 = canon(r, c, 1);
            let ci10 = canon(r, c + 1, 1);
            let ci01 = canon(r + 1, c, 1);
            let ci11 = canon(r + 1, c + 1, 1);
            push_prism(&mut tets, [co00, co10, co11], [ci00, ci10, ci11]);
            push_prism(&mut tets, [co00, co11, co01], [ci00, ci11, ci01]);
        }
    }

    let volume = TetraVolume::new(Vec::new(), tets);
    volume.validate(&vertices)?;

    let surface = IndexedSurface::from_submeshes(
        vertices.clone(),
        Some(uvs.clone()),
        vec![
            SurfaceSubmesh {
                material_id: Some(0),
                indices: outer_idx,
            },
            SurfaceSubmesh {
                material_id: Some(1),
                indices: inner_idx,
            },
        ],
    );

    // Verify SIMD plane evaluation matches scalar bit-for-bit across odd vertex counts.
    let pos_all: Vec<[f32; 3]> = vertices.iter().map(|v| v.position).collect();
    let plane = ClipPlane::from_point_normal(Vec3::new(0.0, -0.35, 0.0), Vec3::new(0.2, -1.0, 0.1));
    let mut dist_simd = vec![0.0f32; pos_all.len()];
    let mut side_simd = vec![0u8; pos_all.len()];
    let mut dist_scalar = vec![0.0f32; pos_all.len()];
    let mut side_scalar = vec![0u8; pos_all.len()];
    clip::eval_plane_and_side(
        &pos_all,
        plane.normal.to_array(),
        plane.offset,
        &mut dist_simd,
        &mut side_simd,
    );
    clip::eval_plane_and_side_scalar(
        &pos_all,
        plane.normal.to_array(),
        plane.offset,
        &mut dist_scalar,
        &mut side_scalar,
        0,
        pos_all.len(),
    );
    assert_eq!(side_simd, side_scalar);
    for (a, b) in dist_simd.iter().zip(&dist_scalar) {
        assert!((a - b).abs() < 1e-6);
    }

    // Clip bowl with an angled plane + interior porcelain callback (material 2).
    let mut clipper = IndexedSurfaceClipper::with_capacity(
        vertices.len(),
        surface.submeshes[0].indices.len() / 3,
    );
    let mut cap_callbacks = 0usize;
    let cut = clipper.clip_plane(&surface, Some(&volume), plane, |ctx| {
        cap_callbacks += 1;
        // Every cap triangle must face outward (-plane.normal) and lie strictly on the cut plane!
        assert!(ctx.cap_normal.dot(-plane.normal) > 0.999);
        for p in ctx.triangle {
            assert!(
                plane.signed_distance(p).abs() < 1e-4,
                "cap vertex off cut plane: d={}",
                plane.signed_distance(p)
            );
        }
        CutCapMaterial {
            material_id: Some(2),
            uvs: ctx.planar_uvs(1.0),
        }
    });

    assert!(
        cap_callbacks >= 24,
        "expected watertight ring cap triangles, got {cap_callbacks}"
    );
    let geoms = cut.to_geometries()?;
    let mat_ids: Vec<Option<u32>> = geoms.iter().map(|(id, _)| *id).collect();
    assert_eq!(mat_ids, vec![Some(0), Some(1), Some(2)]);

    // Verify UV seam preservation on the outer shell: both u == 0.0 and u == 1.0 survive distinctly!
    let cut_uvs = cut
        .uvs
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("expected preserved UVs"))?;
    let outer_sub = &cut.submeshes[0];
    let has_u0 = outer_sub
        .indices
        .iter()
        .any(|&i| cut_uvs[i as usize][0] < 1e-5);
    let has_u1 = outer_sub
        .indices
        .iter()
        .any(|&i| (cut_uvs[i as usize][0] - 1.0).abs() < 1e-5);
    assert!(
        has_u0 && has_u1,
        "UV meridian seam (u=0 and u=1) must stay unmerged"
    );

    // Multi-plane corner notch cut (2 planes intersecting the thin-walled concave bowl)
    let plane2 = ClipPlane::from_point_normal(Vec3::new(0.1, 0.0, 0.0), Vec3::new(-1.0, 0.0, 0.0));
    let mut planes_seen = [false; 2];
    let notch = clipper.clip_planes(&surface, Some(&volume), &[plane, plane2], |ctx| {
        planes_seen[ctx.plane_index] = true;
        CutCapMaterial {
            material_id: Some(2 + ctx.plane_index as u32),
            uvs: ctx.planar_uvs(1.0),
        }
    });
    assert!(
        planes_seen[0] && planes_seen[1],
        "both cut planes must emit caps"
    );
    let notch_geoms = notch.to_geometries()?;
    assert!(
        notch_geoms.len() >= 4,
        "expected outer + inner + 2 cap submeshes"
    );
    Ok(())
}

#[cfg(feature = "shell-clip")]
fn cube_cap(side: f32, normals: &[Vec3]) -> Result<(f32, bool)> {
    use vela::geometry::{ClipPlane, CutCapMaterial, IndexedSurface, IndexedSurfaceClipper};

    let mesh = Geometry::box_geometry(side, side, side)?;
    let center = mesh.vertices().len() as u32;
    let tets = mesh
        .indices()
        .as_chunks::<3>()
        .0
        .iter()
        .map(|&[a, b, c]| [center, a, b, c])
        .collect();
    let volume = vela::geometry::TetraVolume::new(vec![[0.; 3]], tets);
    let mut surface = IndexedSurface::from_geometry(&mesh, None);
    surface.uvs = None;
    let planes: Vec<_> = normals.iter().map(|&n| ClipPlane::new(n, 0.)).collect();
    let mut area = 0.;
    let cut = IndexedSurfaceClipper::with_capacity(24, 12).clip_planes(
        &surface,
        Some(&volume),
        &planes,
        |ctx| {
            let [a, b, c] = ctx.triangle;
            area += (b - a).cross(c - a).length() * 0.5;
            CutCapMaterial {
                material_id: Some(1),
                uvs: ctx.planar_uvs(1.),
            }
        },
    );
    let mapped = cut
        .uvs
        .is_some_and(|uvs| uvs.len() == cut.vertices.len() && uvs.iter().any(|uv| *uv != [0.; 2]));
    Ok((area / (side * side), mapped))
}

#[cfg(feature = "shell-clip")]
#[test]
fn cube_cap_is_scale_independent() -> Result<()> {
    for normals in [&[Vec3::X][..], &[Vec3::X, Vec3::Y]] {
        assert!((cube_cap(0.0004, normals)?.0 - 1.).abs() < 1e-5);
    }
    Ok(())
}

#[cfg(feature = "shell-clip")]
#[test]
fn cube_cap_is_unique() -> Result<()> {
    assert_eq!(cube_cap(1., &[Vec3::X; 2])?.0, 1.);
    Ok(())
}

#[cfg(feature = "shell-clip")]
#[test]
fn cube_cap_keeps_uvs_without_surface_uvs() -> Result<()> {
    assert!(cube_cap(1., &[Vec3::X])?.1);
    Ok(())
}
