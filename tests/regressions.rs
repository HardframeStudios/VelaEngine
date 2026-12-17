//! Defects that were once reproduced and must stay fixed. Each file under tests/ is its own crate.
#[cfg(any(feature = "software", feature = "obj"))]
use anyhow::Context;
use vela::prelude::*;

#[cfg(feature = "software")]
fn center(canvas: &Canvas) -> anyhow::Result<[u8; 3]> {
    let i = ((canvas.height() / 2) * canvas.width() + canvas.width() / 2) as usize * 3;
    let px = canvas.pixels().get(i..i + 3).context("empty canvas")?;
    Ok([px[0], px[1], px[2]])
}

/// Ambient light is independent of the sun: a black sun may point anywhere.
#[cfg(feature = "software")]
#[test]
fn ambient_ignores_sun_direction() -> anyhow::Result<()> {
    let render = |direction: Vec3| -> anyhow::Result<[u8; 3]> {
        let mut scene = Scene::new();
        let camera = scene.add("cam").at(0., 0., 4.).with(Camera::default()).id();
        scene
            .add("ball")
            .with(Mesh::new(Geometry::sphere_geometry(1., 48, 24)?, Vec3::ONE));
        let mut list = RenderList::new();
        list.capture(&mut scene, camera, 129, 129)?;
        let mut canvas = Canvas::new(129, 129)?;
        let light = Light {
            direction,
            radiance: Vec3::ZERO,
            sky: Vec3::splat(0.5),
            ground: Vec3::splat(0.5),
        };
        canvas.render_list(&list, light, Vec3::ZERO);
        center(&canvas)
    };
    let behind_camera = render(Vec3::Z)?;
    assert!(behind_camera[0] > 150);
    assert_eq!(behind_camera, render(-Vec3::Z)?);
    assert_eq!(behind_camera, render(Vec3::new(1., 0., -0.9).normalize())?);
    Ok(())
}

/// The side of an open surface that faces the viewer is the side that is shaded.
#[cfg(feature = "software")]
#[test]
fn back_faces_are_lit_from_their_own_side() -> anyhow::Result<()> {
    let render = |sun: Vec3| -> anyhow::Result<[u8; 3]> {
        let mut scene = Scene::new();
        // The camera sits behind a quad whose vertex normals point to +Z.
        let camera = scene
            .add("cam")
            .at(0., 0., -3.)
            .look_at(Vec3::ZERO)
            .with(Camera::default())
            .id();
        let quad = Geometry::surface(1, 1, |u, v| {
            Vertex::new(Vec3::new(u * 4. - 2., v * 4. - 2., 0.), Vec3::Z)
        })?;
        scene.add("wall").with(Mesh::new(quad, Vec3::ONE));
        let mut list = RenderList::new();
        list.capture(&mut scene, camera, 65, 65)?;
        let mut canvas = Canvas::new(65, 65)?;
        let light = Light {
            direction: sun,
            radiance: Vec3::splat(3.),
            sky: Vec3::ZERO,
            ground: Vec3::ZERO,
        };
        canvas.render_list(&list, light, Vec3::ZERO);
        center(&canvas)
    };
    assert_eq!(render(Vec3::new(0.3, 0.2, 1.).normalize())?, [0, 0, 0]);
    assert!(render(Vec3::new(0.3, 0.2, -1.).normalize())?[0] > 150);
    Ok(())
}

/// Spheres are watertight and carry no zero-area triangles.
#[test]
fn sphere_is_closed_without_degenerate_triangles() -> anyhow::Result<()> {
    for segments in [3u32, 5, 12, 16, 36] {
        let sphere = Geometry::sphere_geometry(1., segments, segments.div_ceil(2))?;
        let v = sphere.vertices();
        let triangles = sphere.indices().as_chunks::<3>().0;
        let rings = segments.div_ceil(2);
        assert_eq!(triangles.len() as u32, 2 * segments * (rings - 1));
        for t in triangles {
            let [a, b, c] = t.map(|i| Vec3::from(v[i as usize].position));
            assert!((b - a).cross(c - a).length() > 1e-6);
        }
        let columns = segments as usize + 1;
        for row in v.chunks_exact(columns) {
            assert_eq!(row[0].position, row[segments as usize].position);
        }
    }
    assert!(Geometry::sphere_geometry(0., 8, 4).is_err());
    assert!(Geometry::sphere_geometry(1., 2, 1).is_err());
    assert!(Geometry::box_geometry(f32::NAN, f32::NAN, f32::NAN).is_err());
    Ok(())
}

/// One collinear face does not reject an otherwise valid file.
#[cfg(feature = "obj")]
#[test]
fn obj_drops_zero_area_faces() -> anyhow::Result<()> {
    let mesh = vela::obj::decode(
        b"v 0 0 0\nv 1 0 0\nv 0 1 0\nv 5 5 5\nv 6 6 6\nv 7 7 7\nf 1 2 3\nf 4 5 6\n",
    )?;
    assert_eq!((mesh.vertices().len(), mesh.indices().len()), (3, 3));
    assert_eq!(mesh.vertices()[0].normal, [0., 0., 1.]);
    // Two opposed faces on the same vertices cancel; a face normal stands in.
    let sheet = vela::obj::decode(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\nf 3 2 1\n")?;
    assert_eq!(sheet.indices().len(), 6);
    assert!(vela::obj::decode(b"v 0 0 0\nv 1 1 1\nv 2 2 2\nf 1 2 3\n").is_err());
    Ok(())
}

/// A zero fixed interval disables fixed updates instead of dividing by zero.
#[test]
fn zero_fixed_interval_runs_no_ticks() {
    let mut app = App::with_schedule(Schedule::new(
        std::time::Duration::ZERO,
        std::time::Duration::from_millis(250),
        8,
    ));
    let stats = app.step(std::time::Duration::from_millis(16));
    assert_eq!((stats.fixed_steps, stats.skipped_ticks), (0, 0));
    assert_eq!(app.world.time.alpha(), 0.);
}

/// Software tiled sphere rasterizer matches exact analytical picking and Reverse-Z depth.
#[cfg(feature = "software")]
#[test]
fn sphere_cloud_software_raster_matches_pick() -> anyhow::Result<()> {
    let mut scene = Scene::new();
    let camera = scene
        .add("cam")
        .with(Camera::perspective(1.0_f32.to_degrees(), 0.2, 40.0))
        .id();
    let front = Sphere::new(Vec3::new(0.0, 0.0, -4.0), 0.7, Material::glow(Vec3::X));
    let back = Sphere::new(Vec3::new(0.0, 0.0, -7.0), 1.4, Material::glow(Vec3::Y));
    let id = scene
        .add("atoms")
        .with(SphereCloud::from_spheres(vec![back, front]))
        .id();
    let mut list = RenderList::new();
    list.capture(&mut scene, camera, 129, 129)?;
    let hit = list
        .pick(Vec2::ZERO)
        .context("expected center sphere hit")?;
    assert_eq!(hit.object, id);
    assert_eq!(hit.triangle, 1);

    let dark = Light {
        radiance: Vec3::ZERO,
        sky: Vec3::ZERO,
        ground: Vec3::ZERO,
        ..Default::default()
    };
    let mut canvas = Canvas::new(129, 129)?;
    canvas.render_list(&list, dark, Vec3::ZERO);
    let c = center(&canvas)?;
    assert!(
        c[0] > 180 && c[1] < 30,
        "front red sphere won center: {c:?}"
    );
    Ok(())
}

/// Smooth sphere silhouettes never flip interpolated normals into the dark back hemisphere (`X-1`).
#[cfg(feature = "software")]
#[test]
fn smooth_sphere_silhouette_keeps_outward_normal() -> anyhow::Result<()> {
    let mut scene = Scene::new();
    let camera = scene
        .add("cam")
        .at(0.0, 0.0, 3.2)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(1.0_f32.to_degrees(), 0.1, 20.0))
        .id();
    scene
        .add("ball")
        .with(Mesh::new(Geometry::sphere_geometry(1.0, 10, 5)?, Vec3::ONE));
    let mut list = RenderList::new();
    list.capture(&mut scene, camera, 97, 97)?;
    let mut canvas = Canvas::new(97, 97)?;
    // Pure rim/side directional light from +X: the right silhouette edge must be brightly lit,
    // never flipped away from +X into black.
    let light = Light {
        direction: Vec3::X,
        radiance: Vec3::splat(4.0),
        sky: Vec3::ZERO,
        ground: Vec3::ZERO,
    };
    canvas.render_list(&list, light, Vec3::ZERO);
    let y = 48usize;
    let mut lit_right = 0usize;
    for x in 55..85 {
        let idx = (y * 97 + x) * 3;
        if canvas.pixels()[idx] > 120 {
            lit_right += 1;
        }
    }
    assert!(
        lit_right >= 10,
        "expected brightly lit right hemisphere near silhouette, got {lit_right} lit pixels"
    );
    Ok(())
}

/// Core `extract_casters` excludes meshes marked `cast_shadows = false` (`C-6`).
#[test]
fn extract_casters_excludes_non_casting_meshes() -> anyhow::Result<()> {
    let mut scene = Scene::new();
    let camera = scene
        .add("cam")
        .at(0.0, 0.0, 5.0)
        .look_at(Vec3::ZERO)
        .with(Camera::default())
        .id();
    let cube = Geometry::box_geometry(1.0, 1.0, 1.0)?;
    let caster = scene
        .add("caster")
        .with(Mesh::new(cube.clone(), Vec3::ONE))
        .id();
    scene
        .add("ghost")
        .at(1.5, 0.0, 0.0)
        .with(Mesh::new(cube, Vec3::ONE).with_shadows(false));
    let mut full = RenderList::new();
    full.capture(&mut scene, camera, 128, 128)?;
    assert_eq!(full.objects().len(), 2);

    let mut casters = RenderList::new();
    casters.capture_casters(&mut scene, camera, 128, 128)?;
    assert_eq!(casters.objects(), &[caster]);
    Ok(())
}

/// DevTools `Probe::capture_scene` pick closure resolves `SphereCloud` hits (`C-4`).
#[cfg(feature = "devtools")]
#[test]
fn devtools_probe_pick_returns_sphere_cloud_hit() -> anyhow::Result<()> {
    let mut scene = Scene::new();
    let camera = scene.add("cam").with(Camera::default()).id();
    let id = scene
        .add("cloud")
        .with(SphereCloud::from_spheres(vec![Sphere::new(
            Vec3::new(0.0, 0.0, -4.0),
            0.5,
            Vec3::ONE,
        )]))
        .id();
    let mut list = RenderList::new();
    list.capture(&mut scene, camera, 128, 128)?;
    let probe = vela::devtools::Probe::default();
    let frame = probe.capture_scene(&scene, Time::default(), camera, &list)?;
    let picker = frame
        .pick
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("missing picker"))?;
    let hit = picker(0.0, 0.0);
    assert_eq!(hit["id"].as_str(), Some(id.debug_id().as_str()));
    assert_eq!(hit["sphere"].as_u64(), Some(0));
    assert!((hit["radius"].as_f64().unwrap_or(0.0) - 0.5).abs() < 1e-4);
    Ok(())
}

/// The cloud rasterizer writes through raw pointers. A canvas whose public
/// buffers no longer cover the frame used to be written out of bounds (SIGSEGV).
#[cfg(feature = "software")]
#[test]
fn cloud_raster_rejects_a_canvas_with_resized_buffers() -> anyhow::Result<()> {
    let mut scene = Scene::new();
    let camera = scene
        .add("camera")
        .at(0., 0., 5.)
        .with(Camera::perspective(1.0_f32.to_degrees(), 0.1, 50.))
        .id();
    scene
        .add("cloud")
        .with(SphereCloud::from_spheres(vec![Sphere::new(
            Vec3::ZERO,
            1.,
            Vec3::ONE,
        )]));
    let mut list = RenderList::new();
    list.capture(&mut scene, camera, 64, 64)?;
    let mut canvas = Canvas::new(64, 64)?;
    canvas.render_list(&list, Light::default(), Vec3::ZERO);
    assert_ne!(center(&canvas)?, [0, 0, 0], "the sphere is drawn");
    let mut cut = Canvas::new(64, 64)?;
    cut.pixels = Vec::new();
    vela::software::cloud::render_spheres(&mut cut, &list, Light::default(), None, 0.);
    assert!(cut.pixels.is_empty());
    let mut short = Canvas::new(64, 64)?;
    short.depth.values.truncate(100);
    vela::software::cloud::render_spheres(&mut short, &list, Light::default(), None, 0.);
    assert!(short.pixels.iter().all(|&b| b == 0), "nothing is written");
    Ok(())
}

/// A panic in one Phase-1 projection worker aborts `PhaseGate` so sibling workers wake cleanly.
#[cfg(feature = "software")]
#[test]
fn phase_gate_aborts_cleanly_on_worker_panic() -> anyhow::Result<()> {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    use vela::software::cloud::{Phase1Guard, PhaseGate};

    let gate = Arc::new(PhaseGate::new(2));
    let peer_woke = Arc::new(AtomicBool::new(false));

    let g_peer = Arc::clone(&gate);
    let woke_peer = Arc::clone(&peer_woke);
    let peer = std::thread::spawn(move || {
        let ok = g_peer.wait_all();
        woke_peer.store(!ok, Ordering::Release);
    });

    let g_panic = Arc::clone(&gate);
    let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _guard = Phase1Guard {
            gate: &g_panic,
            completed: false,
        };
        panic!("simulated projection worker panic");
    }));
    assert!(panic_res.is_err());

    peer.join()
        .map_err(|_| anyhow::anyhow!("peer worker panicked"))?;
    assert!(
        peer_woke.load(Ordering::Acquire),
        "peer worker must wake with aborted=true instead of deadlocking"
    );
    Ok(())
}

/// Software rasterizer skips CPU-culled offscreen clusters and renders bit-identically to whole.
#[cfg(feature = "software")]
#[test]
fn software_canvas_culls_offscreen_clusters_and_matches_whole() -> anyhow::Result<()> {
    let base = Geometry::surface(24, 24, |u, v| {
        let x = (u - 0.5) * 20.0;
        let z = (v - 0.5) * 20.0;
        let y = (x * 0.4).sin() * 0.6 + (z * 0.4).cos() * 0.6;
        Vertex::new(Vec3::new(x, y, z), Vec3::Y)
    })?;
    let clustered = base.clustered(16)?;

    let render = |geom: Geometry| -> anyhow::Result<(Vec<u8>, usize)> {
        let mut scene = Scene::new();
        scene.background = Color::hex(0x101828);
        let cam = scene
            .add("cam")
            .at(0.0, 2.5, 4.0)
            .look_at(Vec3::new(0.0, 0.0, -4.0))
            .with(Camera::perspective(50.0, 0.1, 40.0))
            .id();
        scene
            .add("sun")
            .at(3.0, 6.0, 4.0)
            .with(DirectionalLight::new(Vec3::splat(3.0), 1.0));
        scene
            .add("terrain")
            .with(Mesh::new(geom, Color::hex(0x60a050)));
        let mut canvas = Canvas::new(128, 96)?;
        canvas.render(&mut scene, cam)?;
        Ok((canvas.pixels().to_vec(), canvas.list.clusters.len()))
    };

    let (whole_px, whole_runs) = render(base)?;
    let (clust_px, clust_runs) = render(clustered)?;
    assert_eq!(whole_runs, 0);
    assert!(
        clust_runs > 0,
        "expected partial cluster runs on software path"
    );
    assert_eq!(whole_px, clust_px);
    Ok(())
}

/// OBJ import preserves `vt` UVs, group/material ids, and recovers zero explicit `vn 0 0 0`.
#[cfg(feature = "obj")]
#[test]
fn obj_preserves_uvs_groups_and_recovers_zero_explicit_normals() -> anyhow::Result<()> {
    let src = b"\
o quad_a
usemtl mat_a
v 0 0 0
v 1 0 0
v 1 1 0
vt 0 0
vt 1 0
vt 1 1
vn 0 0 0
f 1/1/1 2/2/1 3/3/1
o quad_b
usemtl mat_b
v 2 0 0
v 3 0 0
v 3 1 0
vt 0 0
vt 1 0
vt 1 1
vn 0 0 1
f 4/4/2 5/5/2 6/6/2
";
    let merged = vela::obj::decode(src)?;
    assert_eq!(merged.vertices().len(), 6);
    assert_eq!(merged.indices().len(), 6);
    let uvs = merged.uvs().context("merged obj uvs")?;
    assert_eq!(uvs.len(), 6);
    assert_eq!(uvs[2], [1.0, 1.0]);
    // Zero explicit normal on quad_a was repaired to outward +Z.
    assert!((Vec3::from(merged.vertices()[0].normal) - Vec3::Z).length() < 1e-5);

    let groups = vela::obj::decode_groups(src)?;
    assert_eq!(groups.len(), 2);
    assert_eq!(groups[0].name, "quad_a");
    assert_eq!(groups[1].name, "quad_b");
    assert!(groups[0].geometry.uvs().is_some());
    Ok(())
}

#[test]
fn empty_workers_and_incomplete_ray_packets() {
    vela::workers::parallel_workers(0, |_| panic!("no jobs requested"));
    let lanes = [1.; 4];
    for (hz, offset) in [(&lanes[..3], 0), (&lanes[..], usize::MAX)] {
        let boxes = vela::simd::Boxes {
            cx: &lanes,
            cy: &lanes,
            cz: &lanes,
            hx: &lanes,
            hy: &lanes,
            hz,
        };
        assert_eq!(
            vela::view::pick::ray_boxes_x4(Vec3::ZERO, [1.; 3], 10., boxes, offset),
            0
        );
    }
}
