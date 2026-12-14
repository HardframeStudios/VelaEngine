//! three.js code ported call for call. The JavaScript being ported is quoted above each block.
use anyhow::{Context, Result};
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
