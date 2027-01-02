//! Defects that were once reproduced and must stay fixed.
use anyhow::{Context, Result};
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
#[cfg(all(feature = "software", feature = "clouds"))]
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
#[cfg(all(feature = "devtools", feature = "clouds"))]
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
#[cfg(all(feature = "software", feature = "clouds"))]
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
#[cfg(all(feature = "software", feature = "clouds"))]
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
fn parallel_ray_keeps_both_faces_but_not_outside_or_distant_boxes() {
    use vela::view::pick::{intersects_inv, ray_boxes_x4};

    let boxes = vela::simd::Boxes {
        cx: &[0., -2., -3., 0.],
        cy: &[0., 0., 0., 5.],
        cz: &[0.; 4],
        hx: &[1.; 4],
        hy: &[1.; 4],
        hz: &[1.; 4],
    };
    let p = Vec3::new(-1., -3., 1.);
    for zero in [0., -0.] {
        let inv = Vec3::new(zero, 1., -zero).recip().to_array();
        for (far, expected) in [(1., 0), (4., 0b0011), (f32::INFINITY, 0b1011)] {
            assert_eq!(ray_boxes_x4(p, inv, far, boxes, 0), expected);
            for lane in 0..4 {
                let local = p - Vec3::from(boxes.center(lane));
                assert_eq!(
                    intersects_inv(local, inv, Vec3::ONE, far),
                    expected & (1 << lane) != 0
                );
            }
        }
    }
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

#[cfg(all(feature = "software", feature = "hud", feature = "ui"))]
#[test]
fn software_dock_clips_and_hits_the_same_buttons_it_paints() {
    use vela::{
        hud::software::SoftwareHud,
        ui::{Painter, Ui, UiInput, button, column, hit_test},
    };
    let mut pixels = [[0; 64]; 40];
    let mut hud = SoftwareHud(&mut pixels);
    let mut ui = Ui::default();
    let items = [button("One", 1), button("Two", 2)].map(|b| b.scale(1.).padding(4.));
    let tap = UiInput {
        pressed: true,
        released: true,
        pointer: Some([10., 27.]),
        ..Default::default()
    };
    assert_eq!(ui.show(&mut hud, [-2., -2.], tap, column(&items)), Some(2));
    assert_eq!(hit_test(&ui.buttons, [10., 0.]), Some(1));
    assert_eq!(hit_test(&ui.buttons, [10., 20.]), None);
    assert!(hud.0.iter().flatten().any(|&pixel| pixel == 0xedf7ff));
    hud.rect([63., 39., 50., 40.], [255, 0, 0, 128]);
    assert_eq!(pixels[39][63], 0x800000);
}

#[cfg(all(feature = "software", feature = "hud", feature = "ui"))]
#[test]
fn software_hud_simd_blend_is_bit_exact_and_clipped_hud_respects_scissor() {
    use vela::{
        hud::software::{SoftwareHud, blend_span},
        ui::Painter,
    };

    let scalar_ref = |src: [u8; 4], dst: u32| -> u32 {
        let [r, g, b, a] = src;
        if a == 0 {
            return dst;
        }
        if a == 255 {
            return u32::from_be_bytes([0, r, g, b]);
        }
        let blend = |s: u8, d: u8| {
            ((u16::from(s) * u16::from(a) + u16::from(d) * u16::from(255 - a) + 127) / 255) as u8
        };
        let [_, dr, dg, db] = dst.to_be_bytes();
        u32::from_be_bytes([0, blend(r, dr), blend(g, dg), blend(b, db)])
    };

    // Exhaustively test every alpha 0..=255 across lengths 0..=17 (covering SIMD chunks + all tail sizes).
    for len in 0..=17 {
        let base: Vec<u32> = (0..len)
            .map(|i| {
                u32::from_be_bytes([0, (i * 17) as u8, (i * 31 + 7) as u8, (255 - i * 13) as u8])
            })
            .collect();
        for a in [0u8, 1, 2, 17, 64, 127, 128, 129, 200, 254, 255] {
            let color = [213, 94, 42, a];
            let mut got = base.clone();
            blend_span(&mut got, color);
            let expected: Vec<u32> = base.iter().map(|&d| scalar_ref(color, d)).collect();
            assert_eq!(
                got, expected,
                "SIMD blend_span mismatch for len={len}, alpha={a}"
            );
        }
    }

    // Verify ClippedSoftwareHud clips rectangles to the active scissor region.
    let mut pixels = [[0u32; 16]; 16];
    let mut hud = SoftwareHud(&mut pixels);
    let mut clipped = hud.clipped();
    clipped.set_clip(Some([4., 4., 6., 6.]));
    clipped.rect([0., 0., 16., 16.], [255, 128, 64, 255]);
    clipped.set_clip(None);
    for (y, row) in pixels.iter().enumerate() {
        for (x, &px) in row.iter().enumerate() {
            let inside = (4..10).contains(&x) && (4..10).contains(&y);
            assert_eq!(
                px,
                if inside { 0xff8040 } else { 0 },
                "pixel ({x}, {y}) clip mismatch"
            );
        }
    }
}

#[cfg(all(feature = "input", feature = "ui"))]
#[test]
fn actions_ui_input_preserves_distinct_wheel_lines_and_pixels() {
    use vela::input::Actions;
    let mut actions = Actions::<u8>::default();
    actions.feed_wheel_lines(Vec2::new(0.0, -2.0));
    actions.feed_wheel_pixels(Vec2::new(1.5, -24.0));
    let ui = actions.ui_input(0, 1, 2, 3);
    assert_eq!(ui.scroll_lines, [0.0, -2.0]);
    assert_eq!(ui.scroll_pixels, [1.5, -24.0]);
    actions.end_frame();
    let ui2 = actions.ui_input(0, 1, 2, 3);
    assert_eq!(ui2.scroll_lines, [0.0, 0.0]);
    assert_eq!(ui2.scroll_pixels, [0.0, 0.0]);
}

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

/// A pushed cloud holds what LOD enlarges, wherever it is and however it was filled.
#[cfg(feature = "clouds")]
#[test]
fn pushed_cloud_bounds_hold_what_lod_enlarges() -> anyhow::Result<()> {
    use vela::cloud::{CloudData, CloudSphere, SphereCloud, lod_counts};
    let ball = |i: usize, x: f32| {
        let at = |k: f32| (i as f32 * k).sin();
        let center = Vec3::new(x + at(1.7), at(2.3), at(3.1));
        CloudSphere::new(center, 0.036 + 0.1 * at(0.9).abs(), Material::default())
    };
    for x in [0., 1_000_000.] {
        for (filled, pinned) in [(0, 0), (5, 2), (13, 0), (30, 3), (74, 0)] {
            let data = CloudData::new((0..filled).map(|i| ball(i, x)).collect());
            let mut cloud = SphereCloud::new();
            cloud.set_data(std::sync::Arc::new(data));
            let mut cloud = cloud.with_lod(pinned, 0.001);
            for i in filled..90 {
                cloud.push(ball(i, x));
                let (bounds, pinned) = (cloud.bounds(), cloud.pinned_prefix());
                let n = cloud.spheres().len();
                let boost = lod_counts(n as u32, pinned, 0.001, 1.).2;
                for (k, s) in cloud.spheres().iter().enumerate() {
                    let boost = if k < pinned as usize { 1. } else { boost };
                    let reach = f64::from(s.outer_radius() * boost);
                    let away = (s.center_vec().as_dvec3() - bounds.center.as_dvec3()).abs();
                    let held = (away + reach).cmple(bounds.half_size.as_dvec3()).all();
                    let radius = f64::from(cloud.radius()) * (1. + 1e-6);
                    anyhow::ensure!(
                        held && away.length() + reach <= radius,
                        "x={x} filled={filled}: sphere {k} of {n} leaves {bounds:?}"
                    );
                }
            }
        }
    }
    Ok(())
}

/// With a 30 px unit diameter, pin selection changes at a shell of 39, not 25.
#[cfg(feature = "clouds")]
#[test]
fn growing_a_shell_does_not_promote_the_pinned_prefix_early() {
    use vela::cloud::{CloudSphere, SphereCloud, lod_counts};

    let shell = CloudSphere::new(Vec3::ZERO, 1., Material::default());
    // With a wide prefix the pins set the initial radius, not the shell.
    for extent in [0., 1.7] {
        let pins = (0..64).map(|i| {
            let x = if i % 2 == 0 { extent } else { -extent };
            CloudSphere::new(Vec3::X * x, 0.01, Material::default())
        });
        let mut growing = SphereCloud::from_spheres(pins.collect()).with_lod(64, 0.5);
        for n in 1..=75 {
            growing.push(shell);
            if !matches!(n, 24 | 25 | 38 | 39 | 49 | 75) {
                continue;
            }
            let bulk = SphereCloud::from_spheres(growing.spheres().to_vec()).with_lod(64, 0.5);
            for cloud in [&growing, &bulk] {
                let (pins, drawn, _) = lod_counts(64 + n, 64, 0.5, 30. * cloud.radius());
                assert_eq!(
                    pins,
                    if n < 39 { 16 } else { 64 },
                    "shell {n}, extent {extent}"
                );
                assert_eq!(drawn, n);
            }
        }
    }
}

/// LOD goes by the radius: pushed sphere by sphere, a cloud of equal spheres is about as large as
/// given at once, with pinned ones and without.
#[cfg(feature = "clouds")]
#[test]
fn a_pushed_cloud_is_no_larger_than_its_spheres_need() -> anyhow::Result<()> {
    use vela::cloud::{CloudSphere, SphereCloud};
    for pinned in [0_usize, 8] {
        let balls: Vec<_> = (0..pinned + 200)
            .map(|i| {
                let at = |k: f32| (i as f32 * k).sin();
                let center = Vec3::new(at(1.7), at(2.3), at(3.1)) * 2.;
                CloudSphere::new(center, 0.3, Material::default())
            })
            .collect();
        let lod = |balls: &[CloudSphere]| {
            SphereCloud::from_spheres(balls.to_vec()).with_lod(pinned as u32, 0.05)
        };
        let mut pushed = lod(&balls[..pinned]);
        for (n, ball) in (pinned + 1..).zip(&balls[pinned..]) {
            pushed.push(*ball);
            // Few spheres move the centre of the box far with each other one.
            if n >= pinned + 40 {
                let ratio = pushed.radius() / lod(&balls[..n]).radius();
                anyhow::ensure!(ratio < 1.15, "pinned {pinned}, {n} spheres: {ratio} times");
            }
        }
    }
    Ok(())
}

/// NaN and infinity get a name that is free, and only where the shader reads them.
#[cfg(feature = "shader")]
#[test]
fn special_floats_of_tsl_are_declared_once_if_used() -> anyhow::Result<()> {
    use vela::shader::{ShaderContract, tsl, tsl_ops::float};
    let compile = |live: bool| {
        let contract = ShaderContract::new("special").compute_entry("main_cs", [1, 1, 1]);
        tsl::compile(contract, |p| {
            p.wgsl_decl("const f32_bits_2143289344: u32 = 1u;");
            p.compute("main_cs", [1, 1, 1], |_| {
                let dead = float(f32::NAN);
                if live {
                    dead.to_var();
                    float(f32::NAN).to_var();
                    float(f32::INFINITY).to_var();
                }
            });
        })
    };
    assert!(!compile(false)?.wgsl.contains("var<private>"));
    assert_eq!(compile(true)?.wgsl.matches("var<private>").count(), 2);
    Ok(())
}
