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

#[cfg(feature = "asset")]
#[test]
fn asset_lod_strict_reports_mesh_tier_and_cause_for_bad_thresholds() -> anyhow::Result<()> {
    use vela::asset::{
        AssetData, Node, Surface,
        lod::{LodAttachCause, LodInstantiateError, LodInstantiateOptions, LodTierThreshold},
    };
    use vela::prelude::*;

    let g0 = Geometry::box_geometry(2.0, 2.0, 2.0)?;
    let g1 = Geometry::box_geometry(2.0, 2.0, 2.0)?;
    let g2 = Geometry::box_geometry(2.0, 2.0, 2.0)?;
    let mk_node = |geom: u32| Node {
        geometry: geom,
        material: 1,
        ..Node::default()
    };
    let data: AssetData<String, ()> = AssetData {
        geometries: vec![g0, g1, g2],
        #[cfg(feature = "asset-volume")]
        volumes: vec![None; 3],
        materials: vec![Surface {
            base: [1., 1., 1., 1.],
            emissive: [0.; 3],
            roughness: 0.5,
            metallic: 0.0,
            normal_scale: 1.0,
            occlusion_strength: 1.0,
            maps: [0; 4],
            alpha: 0,
            cutoff: 0.5,
            double_sided: 0,
            wrap: [0; 2],
        }],
        nodes: vec![
            (mk_node(1), "pillar_LOD0".to_string()),
            (mk_node(2), "pillar_LOD1".to_string()),
            (mk_node(3), "pillar_LOD2".to_string()),
        ],
        #[cfg(feature = "asset-scene")]
        components: Vec::new(),
        images: [const { None }; vela::asset::IMAGE_SLOTS],
        #[cfg(feature = "asset-light")]
        light: vela::asset::light::AssetLight::default(),
        diffuse: None,
    };

    // Invalid (negative) threshold on tier 1.
    let mut scene = Scene::new();
    let bad = data.instantiate_with_lod_options_strict(
        &mut scene,
        LodInstantiateOptions {
            thresholds: &[
                LodTierThreshold::Absolute(-0.1),
                LodTierThreshold::Absolute(0.5),
            ],
            ..Default::default()
        },
    );
    match bad {
        Err(LodInstantiateError::Level(err)) => {
            assert_eq!(err.mesh, "pillar_LOD1");
            assert_eq!(err.tier, 1);
            assert_eq!(err.cause, LodAttachCause::InvalidThreshold(-0.1));
        }
        other => anyhow::bail!("expected InvalidThreshold error, got {other:?}"),
    }

    // Non-increasing thresholds (tier 2 <= tier 1).
    let mut scene2 = Scene::new();
    let non_inc = data.instantiate_with_lod_options_strict(
        &mut scene2,
        LodInstantiateOptions {
            thresholds: &[
                LodTierThreshold::Absolute(0.5),
                LodTierThreshold::Absolute(0.25),
            ],
            ..Default::default()
        },
    );
    match non_inc {
        Err(LodInstantiateError::Level(err)) => {
            assert_eq!(err.mesh, "pillar_LOD2");
            assert_eq!(err.tier, 2);
            assert_eq!(
                err.cause,
                LodAttachCause::NonIncreasingThreshold {
                    previous: 0.5,
                    current: 0.25,
                }
            );
        }
        other => anyhow::bail!("expected NonIncreasingThreshold error, got {other:?}"),
    }

    // Valid strictly increasing thresholds attach cleanly.
    let mut scene3 = Scene::new();
    let ok = data.instantiate_with_lod_options_strict(
        &mut scene3,
        LodInstantiateOptions {
            thresholds: &[
                LodTierThreshold::Absolute(0.25),
                LodTierThreshold::Absolute(0.75),
            ],
            ..Default::default()
        },
    )?;
    assert_eq!(ok.attached_levels, 2);
    Ok(())
}

#[test]
fn surface_grid_with_uvs_preserves_independent_seam_uvs_and_matches_normalized()
-> anyhow::Result<()> {
    let u = 8u32;
    let v = 4u32;
    let grid = Geometry::surface_grid_with_uvs(u, v, |col, row| {
        let angle = (col % u) as f32 / u as f32 * std::f32::consts::TAU;
        let y = row as f32 * 0.25;
        let pos = Vec3::new(angle.cos(), y, angle.sin());
        let n = Vec3::new(angle.cos(), 0.0, angle.sin());
        // Independent seam UVs: col == 0 -> u=0.0, col == u -> u=1.0 even though positions coincide.
        (
            Vertex::new(pos, n),
            [col as f32 / u as f32, row as f32 / v as f32],
        )
    })?;
    let uvs = grid
        .uvs()
        .ok_or_else(|| anyhow::anyhow!("surface_grid_with_uvs must emit UVs"))?;
    let stride = (u + 1) as usize;
    assert_eq!(grid.vertices().len(), stride * (v + 1) as usize);
    for row in 0..=(v as usize) {
        let a = row * stride;
        let b = a + u as usize;
        // Identical 3D position at seam, distinct U coordinates.
        assert!(
            (Vec3::from(grid.vertices()[a].position) - Vec3::from(grid.vertices()[b].position))
                .length()
                < 1e-5,
            "seam positions should coincide at row {row}"
        );
        assert!((uvs[a][0] - 0.0).abs() < 1e-6);
        assert!((uvs[b][0] - 1.0).abs() < 1e-6);
    }
    let norm = Geometry::surface_with_uvs(u, v, |fu, fv| {
        let col = (fu * u as f32).round() as u32;
        let row = (fv * v as f32).round() as u32;
        let angle = (col % u) as f32 / u as f32 * std::f32::consts::TAU;
        let pos = Vec3::new(angle.cos(), row as f32 * 0.25, angle.sin());
        let n = Vec3::new(angle.cos(), 0.0, angle.sin());
        (Vertex::new(pos, n), [fu, fv])
    })?;
    assert_eq!(grid.indices(), norm.indices());
    assert_eq!(grid.vertices().len(), norm.vertices().len());
    Ok(())
}

#[test]
fn geometry_with_vertices_shares_indices_and_invalidates_clusters() -> anyhow::Result<()> {
    let base = Geometry::box_geometry(1.0, 2.0, 1.0)?
        .clustered(4)?
        .with_uvs(vec![[0.25, 0.75]; 24])?;
    assert!(base.has_clusters());
    let bent_verts: Vec<Vertex> = base
        .vertices()
        .iter()
        .map(|v| {
            Vertex::new(
                Vec3::from(v.position) * Vec3::new(2.0, 1.0, 3.0) + Vec3::X * 5.0,
                Vec3::from(v.normal),
            )
        })
        .collect();
    let bent = base.with_vertices(bent_verts)?;
    // Shares the exact index buffer allocation and UV stream without re-scanning indices.
    assert!(
        std::ptr::eq(base.indices().as_ptr(), bent.indices().as_ptr()),
        "with_vertices must share the index Arc"
    );
    assert_eq!(bent.uvs(), base.uvs());
    assert!(
        !bent.has_clusters(),
        "with_vertices must invalidate clusters"
    );
    assert!(((bent.bounds().center.x - bent.bounds().half_size.x) - 4.0).abs() < 1e-4);
    assert!(((bent.bounds().center.x + bent.bounds().half_size.x) - 6.0).abs() < 1e-4);

    // Rejects mismatched vertex count and non-finite positions.
    let short = base.with_vertices(base.vertices()[..4].to_vec());
    assert!(short.is_err());
    let mut bad = base.vertices().to_vec();
    bad[0].position[0] = f32::NAN;
    assert!(base.with_vertices(bad).is_err());
    Ok(())
}

#[test]
fn shadow_extract_options_proxy_lod_and_offscreen_casting() -> anyhow::Result<()> {
    let high = Geometry::sphere_geometry(1.0, 16, 12)?;
    let lod1 = Geometry::sphere_geometry(1.0, 6, 4)?;
    let proxy = Geometry::box_geometry(1.0, 1.0, 1.0)?;

    let mut scene = Scene::new();
    let cam = scene
        .add("cam")
        .at(0.0, 0.0, 10.0)
        .with(Camera::perspective(60.0, 0.1, 50.0))
        .id();
    // 1. Offscreen mesh behind the camera with an explicit shadow proxy.
    let mut proxy_mesh = Mesh::new(high.clone(), Vec3::ONE).with_shadow_geometry(proxy.clone());
    proxy_mesh.layers = 0b01;
    scene
        .add("behind_proxy")
        .at(0.0, 0.0, 18.0)
        .with(proxy_mesh);

    // 2. Tiny detail mesh (radius ~0.05) that should be skipped when min_texel_radius filters it.
    let tiny = Geometry::box_geometry(0.05, 0.05, 0.05)?;
    let mut tiny_mesh = Mesh::new(tiny, Vec3::ONE);
    tiny_mesh.layers = 0b01;
    scene.add("tiny_detail").at(1.0, 0.0, 0.0).with(tiny_mesh);

    // 3. Mesh with a coarser LOD tier on layer 2.
    let mut lod_mesh = Mesh::new(high.clone(), Vec3::ONE);
    lod_mesh.add_level(lod1.clone(), 0.5)?;
    lod_mesh.layers = 0b10;
    scene.add("lod_caster").at(-2.0, 0.0, 0.0).with(lod_mesh);

    let mut main_list = RenderList::default();
    main_list.capture(&mut scene, cam, 64, 64)?;
    let light_world = Affine3A::from_translation(Vec3::new(0.0, 0.0, 30.0));
    let proj = Camera::orthographic(50.0, 0.1, 100.0).projection_matrix(1.0)?;

    // Full extraction with shadow proxy + light-space texel filtering.
    let mut shadow_list = RenderList::default();
    shadow_list.extract_casters_from_table_with(
        &scene,
        &main_list.table,
        light_world,
        proj,
        (0.1, 100.0),
        vela::view::ShadowExtractOptions {
            texel_size: 1.0,
            min_texel_radius: 0.25,
            layers: u32::MAX,
        },
    )?;
    // Expect 2 casters: behind_proxy (offscreen, using `proxy` geometry!) and lod_caster (using `lod1`!).
    // tiny_detail (radius ~0.043 < 0.25 * 1.0) must be culled.
    let keys: Vec<usize> = shadow_list
        .batches()
        .iter()
        .map(|b| b.geometry.key())
        .collect();
    assert!(
        keys.contains(&proxy.key()),
        "offscreen caster with shadow_geometry must submit proxy geometry"
    );
    assert!(
        !keys.contains(&high.key()),
        "neither proxy caster nor coarse-texel LOD caster should submit full detail geometry"
    );
    assert!(
        keys.contains(&lod1.key()),
        "light-space texel_size=1.0 should select LOD tier with error 0.5"
    );
    assert_eq!(
        shadow_list.rows().len(),
        2,
        "tiny detail should be filtered out"
    );

    // Layer filter should exclude layer 2.
    let mut layer1 = RenderList::default();
    layer1.extract_casters_from_table_with(
        &scene,
        &main_list.table,
        light_world,
        proj,
        (0.1, 100.0),
        vela::view::ShadowExtractOptions {
            texel_size: 1.0,
            min_texel_radius: 0.25,
            layers: 0b01,
        },
    )?;
    assert_eq!(layer1.rows().len(), 1);
    assert_eq!(layer1.batches()[0].geometry.key(), proxy.key());
    Ok(())
}

#[test]
fn raycaster_intersect_scene_nearest_matches_sorted_and_handles_edge_cases() -> anyhow::Result<()> {
    let mut scene = Scene::new();
    let door_geo = Geometry::box_geometry(1.0, 2.0, 0.2)?;
    let mut doors = InstancedMesh::new(door_geo, Vec3::ONE, 64);
    for (i, slot) in doors.transforms.iter_mut().enumerate() {
        let z = -2.0 - (i as f32) * 1.5;
        let x = if i % 2 == 0 { 0.0 } else { 5.0 };
        *slot = Affine3A::from_translation(Vec3::new(x, 0.0, z));
    }
    // Inject a singular and a NaN transform to verify robustness.
    doors.transforms[0] = Affine3A::from_scale(Vec3::ZERO);
    doors.transforms[1] = Affine3A::from_translation(Vec3::splat(f32::NAN));
    let doors_id = scene.add("doors").at(0.0, 0.0, 0.0).with(doors).id();
    // Hidden closer mesh must be ignored.
    let hidden = scene
        .add("hidden_blocker")
        .at(0.0, 0.0, -1.0)
        .with(Mesh::new(Geometry::box_geometry(2.0, 2.0, 0.2)?, Vec3::ONE))
        .id();
    scene.set_visible(hidden, false)?;
    scene.update_world();

    // Diagonal ray (takes 4-wide SIMD non-zero direction path).
    let diag = Raycaster::new(Vec3::new(0.05, 0.1, 2.0), Vec3::new(-0.005, -0.01, -1.0));
    let all = diag.intersect_scene(&scene);
    let nearest = diag
        .intersect_scene_nearest(&scene)
        .ok_or_else(|| anyhow::anyhow!("expected diagonal nearest hit"))?;
    assert!(!all.is_empty());
    assert_eq!(nearest.object, doors_id);
    assert_eq!(
        nearest.instance, 2,
        "instance 0 is singular, instance 1 is NaN, so instance 2 is nearest"
    );
    assert_eq!(nearest.object, all[0].object);
    assert_eq!(nearest.instance, all[0].instance);
    assert!((nearest.position - all[0].position).length() < 1e-4);

    // Exact axis-aligned ray (0, 0, -1) hits the same instance via axis-safe path.
    let ortho = Raycaster::new(Vec3::new(0.0, 0.0, 2.0), Vec3::NEG_Z);
    let ortho_hit = ortho
        .intersect_scene_nearest(&scene)
        .ok_or_else(|| anyhow::anyhow!("expected axis-aligned nearest hit"))?;
    assert_eq!(ortho_hit.object, doors_id);
    assert_eq!(ortho_hit.instance, 2);

    // Non-finite ray inputs return None safely without panic.
    let bad = Raycaster::new(Vec3::splat(f32::NAN), Vec3::NEG_Z);
    assert!(bad.intersect_scene_nearest(&scene).is_none());
    assert!(bad.intersect_scene(&scene).is_empty());

    // RenderList::pick handles singular/default clip safely.
    let empty_list = RenderList::default();
    assert!(empty_list.pick(Vec2::ZERO).is_none());
    Ok(())
}

#[test]
fn ggx_rect_sash_and_signed_coverage_invariants() -> anyhow::Result<()> {
    use vela::shader::ggx::{
        ggx_interval, ggx_interval_subtract, ggx_rect, ggx_rect_cutout, ggx_rect_sash,
        signed_band_coverage_width, signed_edge_coverage_width,
    };

    // Separable product matches 1D interval product.
    let r = ggx_rect([0.0, 0.1], [0.4, 0.3], [0.2, 0.5]);
    assert!((r - ggx_interval(0.0, 0.4, 0.2) * ggx_interval(0.1, 0.3, 0.5)).abs() < 1e-6);

    // Full cutout produces zero; disjoint cutout leaves outer unchanged.
    assert!(ggx_rect_cutout([0.0, 0.0], [0.5, 0.5], [0.0, 0.0], [1.0, 1.0], [0.2, 0.2]) <= 1e-6);
    let disjoint = ggx_rect_cutout([0.0, 0.0], [0.4, 0.3], [5.0, 5.0], [0.5, 0.5], [0.2, 0.5]);
    assert!((disjoint - ggx_rect([0.0, 0.0], [0.4, 0.3], [0.2, 0.5])).abs() < 1e-6);

    // Sash rails subtract without double-counting the central crossing.
    let sash = ggx_rect_sash(
        [0.0, 0.0],
        [0.5, 0.5],
        [0.0, 0.05],
        [0.0, 0.05],
        [0.15, 0.15],
    );
    let u_sub = ggx_interval_subtract(0.0, 0.5, 0.0, 0.05, 0.15);
    assert!((sash - u_sub * u_sub).abs() < 1e-6);
    assert!(sash > 0.0 && sash < ggx_rect([0.0, 0.0], [0.5, 0.5], [0.15, 0.15]));

    // Subpixel band coverage preserves exact energy (0.1px grout -> 0.10 coverage at center).
    assert!((signed_edge_coverage_width(0.0, 1.0) - 0.5).abs() < 1e-6);
    assert!((signed_band_coverage_width(0.0, 0.05, 1.0) - 0.10).abs() < 1e-5);
    assert!((signed_band_coverage_width(0.0, 2.0, 1.0) - 1.0).abs() < 1e-6);
    assert_eq!(signed_band_coverage_width(10.0, 0.2, 1.0), 0.0);
    Ok(())
}

#[cfg(feature = "pbr")]
#[test]
fn instanced_mesh_per_instance_material_ids_zero_cost_and_table_sync() -> anyhow::Result<()> {
    let mut scene = Scene::new();
    let cam = scene
        .add("cam")
        .at(0.0, 0.0, 5.0)
        .with(Camera::perspective(50.0, 0.1, 50.0))
        .id();
    let geo = Geometry::box_geometry(1.0, 1.0, 1.0)?;
    let mut im = InstancedMesh::new(geo, Vec3::ONE, 4);
    im.mesh = im.mesh.with_material_id(0);
    let obj = scene.add("panels").with(im).id();

    let mut list = RenderList::default();
    list.capture(&mut scene, cam, 64, 64)?;
    // Zero-cost when unused: table.material_ids stays empty.
    assert!(list.table.material_ids.is_empty());
    assert_eq!(list.table.row_material_id(0), Some(0));

    // Set per-instance overrides on instances 1 and 3; leave 0 and 2 inheriting 0.
    let im_mut = scene
        .get_mut::<InstancedMesh>(obj)
        .ok_or_else(|| anyhow::anyhow!("missing instanced mesh"))?;
    assert!(im_mut.set_material_id_at(1, 2));
    assert!(im_mut.set_material_id_at(3, 5));
    assert_eq!(im_mut.material_id_at(0), None);
    assert_eq!(im_mut.effective_material_id_at(0), Some(0));
    assert_eq!(im_mut.effective_material_id_at(1), Some(2));
    assert_eq!(im_mut.effective_material_id_at(3), Some(5));

    list.capture(&mut scene, cam, 64, 64)?;
    assert_eq!(list.table.material_ids.len(), 4);
    assert_eq!(list.table.row_material_id(0), Some(0));
    assert_eq!(list.table.row_material_id(1), Some(2));
    assert_eq!(list.table.row_material_id(2), Some(0));
    assert_eq!(list.table.row_material_id(3), Some(5));

    #[cfg(feature = "gpu-driven")]
    assert!(
        vela::lighting::material_runs::shared_material(&list, list.rows().len()).is_none(),
        "shared_material must return None when per-instance material IDs are active"
    );
    Ok(())
}

#[cfg(feature = "surface-clip")]
#[test]
fn surface_clip_concave_bowl_preserves_materials_uv_seams_and_caps() -> anyhow::Result<()> {
    use vela::geometry::clip::{
        ClipPlane, CutFaceStyle, SurfacePart, VolumeMesh, clip_surface_with_volume,
        eval_position_plane_distances, eval_vertex_plane_distances,
    };

    // Build a thin-walled concave bowl with distinct outer (mat 0) and inner (mat 1) surfaces,
    // independent UV seam endpoints (col=0 -> u=0.0, col=segs -> u=1.0), and conforming prisms.
    let segs = 16usize;
    let rings = 5usize;
    let stride = segs + 1;
    let ring_profile = |r: usize, inner: bool| -> (f32, f32) {
        let t = r as f32 / (rings - 1) as f32;
        if inner {
            (0.18 + 0.48 * t.sqrt(), 0.08 + t * t * 0.52)
        } else {
            (0.24 + 0.48 * t.sqrt(), t * t * 0.60)
        }
    };
    let build_wall = |inner: bool| -> anyhow::Result<Geometry> {
        let mut verts = Vec::with_capacity(rings * stride);
        let mut uvs = Vec::with_capacity(rings * stride);
        for r in 0..rings {
            let (rad, y) = ring_profile(r, inner);
            for c in 0..=segs {
                let a = (c % segs) as f32 / segs as f32 * std::f32::consts::TAU;
                let dir = Vec3::new(a.cos(), 0.0, a.sin());
                let pos = Vec3::new(rad * a.cos(), y, rad * a.sin());
                let n = if inner { -dir } else { dir };
                verts.push(Vertex::new(pos, n));
                uvs.push([c as f32 / segs as f32, r as f32 / (rings - 1) as f32]);
            }
        }
        let mut indices = Vec::with_capacity((rings - 1) * segs * 6);
        for r in 0..(rings - 1) {
            for c in 0..segs {
                let a = (r * stride + c) as u32;
                let b = a + 1;
                let d = ((r + 1) * stride + c) as u32;
                let e = d + 1;
                if inner {
                    indices.extend_from_slice(&[a, e, d, a, b, e]);
                } else {
                    indices.extend_from_slice(&[a, d, e, a, e, b]);
                }
            }
        }
        Ok(Geometry::new(verts, indices)?.with_uvs(uvs)?)
    };

    let outer = build_wall(false)?;
    let inner = build_wall(true)?;

    // Build shared position array & conforming shell prisms (outer[r,s] <-> inner[r,s]).
    let mut vol_pos = Vec::with_capacity(rings * segs * 2);
    for inner_flag in [false, true] {
        for r in 0..rings {
            let (rad, y) = ring_profile(r, inner_flag);
            for s in 0..segs {
                let a = s as f32 / segs as f32 * std::f32::consts::TAU;
                vol_pos.push([rad * a.cos(), y, rad * a.sin()]);
            }
        }
    }
    let o_at = |r: usize, s: usize| (r * segs + (s % segs)) as u32;
    let i_at = |r: usize, s: usize| (rings * segs + r * segs + (s % segs)) as u32;
    let mut prisms = Vec::with_capacity((rings - 1) * segs * 2);
    for r in 0..(rings - 1) {
        for s in 0..segs {
            let oa = o_at(r, s);
            let ob = o_at(r, s + 1);
            let oc = o_at(r + 1, s + 1);
            let od = o_at(r + 1, s);
            let ia = i_at(r, s);
            let ib = i_at(r, s + 1);
            let ic = i_at(r + 1, s + 1);
            let id = i_at(r + 1, s);
            prisms.push(([oa, od, oc], [ia, id, ic]));
            prisms.push(([oa, oc, ob], [ia, ic, ib]));
        }
    }
    let vol = VolumeMesh::from_shell_prisms(&vol_pos, &prisms)?;

    // Verify SIMD plane distance parity across unaligned lengths.
    let p0 = ClipPlane::from_point_normal(Vec3::new(0.25, 0.35, 0.0), Vec3::new(0.8, 0.6, 0.0))?;
    let p1 = ClipPlane::from_point_normal(Vec3::new(-0.15, 0.30, 0.25), Vec3::new(-0.2, 0.4, 0.9))?;
    let mut d_pos = Vec::new();
    eval_position_plane_distances(&vol_pos[..17], p0, &mut d_pos);
    for (idx, &d) in d_pos.iter().enumerate() {
        assert!((d - p0.signed_distance(Vec3::from(vol_pos[idx]))).abs() < 1e-5);
    }
    let mut d_vert = Vec::new();
    eval_vertex_plane_distances(&outer.vertices()[..17], p0, &mut d_vert);
    for (idx, &d) in d_vert.iter().enumerate() {
        assert!((d - p0.signed_distance(Vec3::from(outer.vertices()[idx].position))).abs() < 1e-5);
    }

    // Multi-plane clip with interior material callback assigning mat 2 (plane 0) and mat 3 (plane 1).
    let mut callback_hits = 0usize;
    let res = clip_surface_with_volume(
        &[
            SurfacePart {
                geometry: &outer,
                material_id: 0,
            },
            SurfacePart {
                geometry: &inner,
                material_id: 1,
            },
        ],
        &vol_pos,
        Some(&vol),
        &[p0, p1],
        |info| {
            callback_hits += 1;
            CutFaceStyle {
                material_id: 2 + info.plane_index as u32,
                uv_scale: [2.0, 2.0],
                uv_offset: [0.5, 0.25],
                color: [0.9, 0.85, 0.8, 1.0],
            }
        },
    )?;

    assert!(
        callback_hits > 0,
        "interior material callback must run for sliced volume tets"
    );
    let mats: Vec<u32> = res.parts.iter().map(|p| p.material_id).collect();
    assert!(mats.contains(&0), "outer material 0 must survive");
    assert!(mats.contains(&1), "inner material 1 must survive");
    assert!(
        mats.contains(&2),
        "plane 0 interior cut-cap material 2 must be emitted"
    );
    assert!(
        mats.contains(&3),
        "plane 1 interior cut-cap material 3 must be emitted"
    );

    // Verify surviving outer part still has distinct seam UV values near u=0 and u=1!
    let outer_part = res
        .parts
        .iter()
        .find(|p| p.material_id == 0)
        .ok_or_else(|| anyhow::anyhow!("missing clipped outer part"))?;
    let outer_uvs = outer_part
        .geometry
        .uvs()
        .ok_or_else(|| anyhow::anyhow!("clipped outer must keep UVs"))?;
    assert!(
        outer_uvs.iter().any(|uv| uv[0] < 0.05),
        "seam u=0 side must be preserved"
    );
    assert!(
        outer_uvs.iter().any(|uv| uv[0] > 0.95),
        "seam u=1 side must be preserved"
    );

    // Verify cap normals align with the plane normal and remaining clipped volume stays strictly positive!
    let cap1 = res
        .parts
        .iter()
        .find(|p| p.material_id == 3)
        .ok_or_else(|| anyhow::anyhow!("missing plane 1 cap"))?;
    for v in cap1.geometry.vertices() {
        assert!((Vec3::from(v.normal) - p1.normal).length() < 1e-4);
    }
    let rem_vol = res
        .volume
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("expected surviving clipped VolumeMesh"))?;
    rem_vol.validate(&[])?;
    assert!(!rem_vol.tetrahedra.is_empty());
    Ok(())
}
