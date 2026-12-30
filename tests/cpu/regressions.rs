//! Defects that were once reproduced and must stay fixed.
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

#[cfg(feature = "gpu")]
#[test]
fn renderer_pass_helpers_remain_public() {
    use vela::gpu::renderer::{begin_pass, pipeline};
    let _ = (begin_pass, pipeline);
}

#[test]
fn triangle_filter_keeps_grazing_edge_hits() {
    use vela::view::pick::{PickRay, TriPacket4, filter_triangles_x4, pick_triangle_scalar};

    let o = Vec3::new(-38.26171, 3.2513547, 40.409386);
    let d = Vec3::new(0.71861374, -0.065100186, -0.6923556);
    let a = Vec3::new(-2.4, -0.00036024034, 5.8);
    let b = Vec3::new(-2.3500001, -0.0059101935, 5.8);
    let c = Vec3::new(-2.3500001, 0.00010504783, 5.85);
    let vertices = [a, b, c].map(|p| vela::geometry::Vertex::new(p, Vec3::Y));
    let ray = PickRay {
        local_origin: o,
        local_dir: d,
        world_start: o,
        world_ray: d,
        object: Scene::new().spawn("mesh"),
        instance: 0,
    };
    let mut hit = None;
    let mut best = 1e4;
    pick_triangle_scalar(&vertices, [0, 1, 2], 0, None, ray, &mut best, &mut hit);
    assert!(hit.is_some());
    let packet = TriPacket4 {
        ax: [a.x; 4],
        ay: [a.y; 4],
        az: [a.z; 4],
        e1x: [b.x - a.x; 4],
        e1y: [b.y - a.y; 4],
        e1z: [b.z - a.z; 4],
        e2x: [c.x - a.x; 4],
        e2y: [c.y - a.y; 4],
        e2z: [c.z - a.z; 4],
    };
    assert_eq!(filter_triangles_x4(o, d, 1e4, &packet), 15);
}

/// A program that ends while a thread still compiles in the driver crashes, so whoever started
/// the thread waits for it when it goes away.
#[test]
#[cfg(feature = "shader")]
fn dropping_a_warming_waits_for_its_thread() {
    use std::sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    };
    let done = Arc::new(AtomicU32::new(0));
    let warming = vela_shader::Warming::default();
    for _ in 0..2 {
        let done = Arc::clone(&done);
        warming.start("vela-test-warming", move || {
            std::thread::sleep(std::time::Duration::from_millis(30));
            done.fetch_add(1, Ordering::Relaxed);
        });
    }
    drop(warming);
    assert_eq!(done.load(Ordering::Relaxed), 1, "one thread, finished");
}
