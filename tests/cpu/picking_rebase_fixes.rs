//! Regression tests for audit fixes C120 (sphere picking), C267 (Raycaster::intersect_list layers),
//! and C095 (Scene::rebase_origin light targets).
use anyhow::{Context, Result};
use vela::prelude::*;

#[test]
pub fn pick_64x32_sphere_200_interior_and_horizon_rays_hit_front_hemisphere() -> Result<()> {
    let mut scene = Scene::new();
    let sphere_geo = Geometry::sphere_geometry(1.0, 64, 32)?;
    let sphere_obj = scene
        .add("sphere")
        .with(Mesh::new(sphere_geo.clone(), 0x80a0c0))
        .id();
    let cam_z = 4.0_f32;
    let camera = scene
        .add("cam")
        .at(0.0, 0.0, cam_z)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(55.0, 0.05, 1000.0))
        .id();

    let mut list = RenderList::new();
    list.capture(&mut scene, camera, 640, 640)?;
    let clip = list.view_projection();

    // 1. 200 interior rays aimed directly at shared diagonal edges on the front hemisphere,
    // plus near-horizon shared-edge rays (horizon for cam_z=4, R=1 is z = R/cam_z = 0.25).
    let verts = sphere_geo.vertices();
    let stride = 65usize;
    let mut interior_tested = 0usize;
    let mut horizon_tested = 0usize;
    let mut misses = 0usize;
    let mut far_side = 0usize;

    for y in 1..31usize {
        for x in 0..32usize {
            let b = Vec3::from(verts[(y + 1) * stride + x].position);
            let d = Vec3::from(verts[y * stride + x + 1].position);
            let mid = b.lerp(d, 0.5);
            if mid.z <= 0.265 {
                continue;
            }
            let is_interior = mid.z >= 0.40;
            if is_interior && interior_tested >= 200 {
                continue;
            }
            if !is_interior && horizon_tested >= 80 {
                continue;
            }
            let ndc = clip.project_point3(mid).truncate();
            if !ndc.is_finite() || ndc.abs().max_element() > 1.0 {
                continue;
            }
            if is_interior {
                interior_tested += 1;
            } else {
                horizon_tested += 1;
            }
            match list.pick(ndc) {
                None => misses += 1,
                Some(hit) => {
                    assert_eq!(hit.object, sphere_obj);
                    if hit.position.z < 0.24 {
                        far_side += 1;
                    }
                }
            }
            let rc_hit = Raycaster::from_camera(ndc, &list).and_then(|r| r.intersect_list(&list));
            match rc_hit {
                None => misses += 1,
                Some(hit) => {
                    assert_eq!(hit.object, sphere_obj);
                    if hit.position.z < 0.24 {
                        far_side += 1;
                    }
                }
            }
        }
    }
    assert_eq!(interior_tested, 200);
    assert!(horizon_tested >= 40);
    assert_eq!(
        misses, 0,
        "sphere pick missed {misses} front-hemisphere rays"
    );
    assert_eq!(
        far_side, 0,
        "sphere pick passed through front hemisphere to hit far side {far_side} times"
    );

    // 2. 200 uniform Fibonacci-disc interior NDC rays inside the sphere projection.
    let fy = list.projection_matrix().y_axis.y;
    let max_ndc = fy / (cam_z * cam_z - 1.0).sqrt();
    for i in 0..200usize {
        let angle = i as f32 * 2.399_963_2;
        let r = ((i as f32 + 0.5) / 200.0).sqrt() * max_ndc * 0.94;
        let ndc = Vec2::new(r * angle.cos(), r * angle.sin());
        let hit = list.pick(ndc).context("interior Fibonacci sphere pick")?;
        assert_eq!(hit.object, sphere_obj);
        assert!(
            hit.position.z > 0.24,
            "interior ray {i} hit far side at {:?}",
            hit.position
        );
        assert!(
            (hit.position.length() - 1.0).abs() < 0.02,
            "hit not on sphere surface: {:?}",
            hit.position
        );
    }
    Ok(())
}

#[test]
pub fn raycaster_intersect_list_respects_layers_for_mesh_instanced_and_cloud() -> Result<()> {
    let mut scene = Scene::new();
    let cube = Geometry::box_geometry(1.0, 1.0, 1.0)?;
    let mesh_l1 = scene
        .add("mesh_l1")
        .at(0.0, 0.0, 0.0)
        .with(Mesh {
            layers: 1,
            ..Mesh::new(cube.clone(), 0xff0000)
        })
        .id();
    let mesh_l2 = scene
        .add("mesh_l2")
        .at(0.0, 0.0, -2.0)
        .with(Mesh {
            layers: 2,
            ..Mesh::new(cube.clone(), 0x00ff00)
        })
        .id();
    let mut im = InstancedMesh::new(cube, 0x0000ff, 1);
    im.mesh.layers = 4;
    let inst_l4 = scene.add("inst_l4").at(0.0, 0.0, -4.0).with(im).id();

    #[cfg(feature = "clouds")]
    let (cloud_l1, cloud_l2) = {
        let shared = std::sync::Arc::new(CloudData::new(vec![Sphere::new(
            Vec3::ZERO,
            0.6,
            Vec3::ONE,
        )]));
        let c1 = scene
            .add("cloud_l1")
            .at(2.0, 0.0, 0.0)
            .with(SphereCloud::from_data(std::sync::Arc::clone(&shared)).with_layers(1))
            .id();
        let c2 = scene
            .add("cloud_l2")
            .at(2.0, 0.0, -2.0)
            .with(SphereCloud::from_data(shared).with_layers(2))
            .id();
        (c1, c2)
    };

    let camera = scene
        .add("cam")
        .at(1.0, 0.0, 6.0)
        .look_at(Vec3::new(1.0, 0.0, 0.0))
        .with(Camera::perspective(60.0, 0.1, 100.0))
        .id();

    let mut list = RenderList::new();
    list.capture(&mut scene, camera, 320, 240)?;
    let snap = list.snapshot();

    for current in [&list, &snap] {
        for (layers, expected) in [
            (0u32, None),
            (1, Some(mesh_l1)),
            (2, Some(mesh_l2)),
            (4, Some(inst_l4)),
            (8, None),
            (1 | 2, Some(mesh_l1)),
        ] {
            let ray = Raycaster {
                layers,
                ..Raycaster::new(Vec3::new(0.0, 0.0, 6.0), Vec3::NEG_Z)
            };
            let list_hit = ray.intersect_list(current).map(|h| h.object);
            let scene_hit = ray.intersect_scene(&scene).first().map(|h| h.object);
            assert_eq!(list_hit, expected, "mesh intersect_list layers={layers}");
            assert_eq!(
                list_hit, scene_hit,
                "mesh list/scene parity layers={layers}"
            );
        }

        #[cfg(feature = "clouds")]
        for (layers, expected) in [
            (0u32, None),
            (1, Some(cloud_l1)),
            (2, Some(cloud_l2)),
            (4, None),
            (1 | 2, Some(cloud_l1)),
        ] {
            let ray = Raycaster {
                layers,
                ..Raycaster::new(Vec3::new(2.0, 0.0, 6.0), Vec3::NEG_Z)
            };
            let list_hit = ray.intersect_list(current).map(|h| h.object);
            let scene_hit = ray.intersect_scene(&scene).first().map(|h| h.object);
            assert_eq!(list_hit, expected, "cloud intersect_list layers={layers}");
            assert_eq!(
                list_hit, scene_hit,
                "cloud list/scene parity layers={layers}"
            );
        }
    }
    Ok(())
}

#[test]
pub fn rebase_origin_shifts_directional_and_spot_light_targets() -> Result<()> {
    let mut scene = Scene::new();
    let sun_world = [10_004.0_f64, 20.0, -5_003.0];
    let sun_target0 = Vec3::new(10_000.0, 0.0, -5_000.0);
    let sun_id = scene
        .spawn_at_world("sun", sun_world)
        .with(DirectionalLight::new(Vec3::ONE, 3.0).with_target(sun_target0))
        .id();

    let spot_world = [10_002.0_f64, 8.0, -5_001.0];
    let spot_target0 = Vec3::new(10_002.0, 0.0, -5_001.0);
    let spot_id = scene
        .spawn_at_world("spot", spot_world)
        .with(SpotLight::new(Vec3::ONE, 12.0, 25.0, 0.5, 0.2).with_target(spot_target0))
        .id();

    let free_spot_id = scene
        .spawn_at_world("free_spot", spot_world)
        .with(SpotLight::new(Vec3::ONE, 10.0, 20.0, 0.5, 0.2))
        .id();

    scene.update_world();
    let before_sun_dir = Light::from_scene(&scene).direction;
    let before_spot_dir = spot_target0 - scene.transform(spot_id)?.position;

    assert!(scene.rebase_origin([10_000.0, 0.0, -5_000.0], 1024.0));
    scene.update_world();
    let origin1 = Vec3::new(
        scene.origin[0] as f32,
        scene.origin[1] as f32,
        scene.origin[2] as f32,
    );
    let sun = scene
        .get::<DirectionalLight>(sun_id)
        .context("directional light")?;
    assert!(
        (sun.target - (sun_target0 - origin1)).length() < 1e-3,
        "directional target did not shift by -delta: got {:?}, expected {:?}",
        sun.target,
        sun_target0 - origin1
    );
    let after_sun_dir = Light::from_scene(&scene).direction;
    assert!(
        (after_sun_dir - before_sun_dir).length() < 1e-4,
        "sun direction drifted across rebase: before={before_sun_dir:?}, after={after_sun_dir:?}"
    );

    let spot = scene.get::<SpotLight>(spot_id).context("spot light")?;
    let spot_t1 = spot.target.context("spot target should remain Some")?;
    assert!(
        (spot_t1 - (spot_target0 - origin1)).length() < 1e-3,
        "spot target did not shift by -delta: got {:?}, expected {:?}",
        spot_t1,
        spot_target0 - origin1
    );
    let after_spot_dir = spot_t1 - scene.transform(spot_id)?.position;
    assert!(
        (after_spot_dir - before_spot_dir).length() < 1e-3,
        "spot direction drifted across rebase: before={before_spot_dir:?}, after={after_spot_dir:?}"
    );

    let free_spot = scene
        .get::<SpotLight>(free_spot_id)
        .context("free spot light")?;
    assert!(free_spot.target.is_none());

    // Chained second rebase preserves targets and directions.
    assert!(scene.rebase_origin([20_000.0, 500.0, 3_000.0], 1024.0));
    scene.update_world();
    let origin2 = Vec3::new(
        scene.origin[0] as f32,
        scene.origin[1] as f32,
        scene.origin[2] as f32,
    );
    let sun2 = scene
        .get::<DirectionalLight>(sun_id)
        .context("directional light 2")?;
    assert!((sun2.target - (sun_target0 - origin2)).length() < 1e-2);
    let spot2 = scene.get::<SpotLight>(spot_id).context("spot light 2")?;
    let spot_t2 = spot2.target.context("spot target 2")?;
    assert!((spot_t2 - (spot_target0 - origin2)).length() < 1e-2);
    let spot_dir2 = spot_t2 - scene.transform(spot_id)?.position;
    assert!((spot_dir2 - before_spot_dir).length() < 1e-2);
    Ok(())
}
