//! Defects that were once reproduced and must stay fixed, plus the cross-checks
//! that guard the extraction fast path. Each file under tests/ is its own crate.
use anyhow::Context;
use vela::glam::EulerRot;
use vela::prelude::*;

fn random(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f32 / (1u64 << 53) as f32
    }
}
fn spin(r: &mut impl FnMut() -> f32) -> Quat {
    let tau = std::f32::consts::TAU;
    Quat::from_euler(EulerRot::XYZ, r() * tau, r() * tau, r() * tau)
}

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
            .with(Mesh::new(Geometry::sphere(1., 48)?, Vec3::ONE));
        let mut list = RenderList::new();
        list.capture(&mut scene, camera, 129, 129)?;
        let mut canvas = Canvas::new(129, 129)?;
        let light = Light {
            direction,
            radiance: Vec3::ZERO,
            sky: Vec3::splat(0.5),
            ground: Vec3::splat(0.5),
        };
        canvas.render(&list, light, Vec3::ZERO);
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
        canvas.render(&list, light, Vec3::ZERO);
        center(&canvas)
    };
    assert_eq!(render(Vec3::new(0.3, 0.2, 1.).normalize())?, [0, 0, 0]);
    assert!(render(Vec3::new(0.3, 0.2, -1.).normalize())?[0] > 150);
    Ok(())
}

/// `lod_pixels` is a real bound: a chosen level never moves a point by more than
/// the budget on screen, and the bound is tight enough to use most of it.
#[test]
fn lod_respects_and_uses_the_pixel_budget() -> anyhow::Result<()> {
    let (w, h, error) = (1280u32, 720u32, 0.05f32);
    for anisotropic in [false, true] {
        let mut r = random(0x1234_5678_9abc_def1);
        let mut scene = Scene::new();
        let camera = scene.add("cam").with(Camera::default()).id();
        let fine = Geometry::sphere(1., 16)?;
        let coarse = Geometry::sphere(1., 6)?;
        for _ in 0..3000 {
            let depth = 2. + 80. * r();
            let (x, y) = ((r() * 2. - 1.) * 0.92, (r() * 2. - 1.) * 0.52);
            let scale = if anisotropic {
                Vec3::new(0.2 + r(), 0.02, 0.02)
            } else {
                Vec3::splat(0.2 + r())
            };
            scene
                .add("")
                .at(x * depth, y * depth, -depth)
                .rotate(spin(&mut r))
                .scale(scale)
                .with(Mesh::new(fine.clone(), Vec3::ONE).with_lod(coarse.clone(), error)?);
        }
        let mut list = RenderList::new();
        list.capture(&mut scene, camera, w, h)?;
        let clip = list.view_projection();
        let pixel =
            |q: Vec3| clip.project_point3(q).truncate() * Vec2::new(w as f32, h as f32) * 0.5;
        let (mut chosen, mut allowed, mut worst) = (0, 0, 0f32);
        for batch in list.batches() {
            for index in batch.instances.clone() {
                let m = list.instances()[index as usize].world();
                // Move every corner of the object box by `error` in 64 directions.
                let mut moved = 0f32;
                for corner in 0..8 {
                    let side = |bit: i32| if corner & bit == 0 { -1. } else { 1. };
                    let p = Vec3::new(side(1), side(2), side(4));
                    for k in 0..64 {
                        let a = k as f32 * 0.618_034 * std::f32::consts::TAU;
                        let b = (1. - 2. * (k as f32 + 0.5) / 64.).acos();
                        let d = Vec3::new(b.sin() * a.cos(), b.sin() * a.sin(), b.cos()) * error;
                        let (from, to) = (m.transform_point3(p), m.transform_point3(p + d));
                        moved = moved.max((pixel(to) - pixel(from)).length());
                    }
                }
                allowed += (moved <= 1.) as usize;
                if batch.geometry.key() == coarse.key() {
                    chosen += 1;
                    worst = worst.max(moved);
                }
            }
        }
        assert!(worst <= 1.001, "level over budget: {worst} px");
        if !anisotropic {
            assert!(
                chosen * 10 >= allowed * 9,
                "{chosen} of {allowed} levels used"
            );
        }
    }
    Ok(())
}

/// Spheres are watertight and carry no zero-area triangles.
#[test]
fn sphere_is_closed_without_degenerate_triangles() -> anyhow::Result<()> {
    for segments in [3u32, 5, 12, 16, 36] {
        let sphere = Geometry::sphere(1., segments)?;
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
    assert!(Geometry::sphere(0., 8).is_err());
    assert!(Geometry::sphere(1., 2).is_err());
    assert!(Geometry::cube(f32::NAN).is_err());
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

struct Model {
    id: Object,
    parent: Option<usize>,
    local: Transform,
    visible: bool,
    alive: bool,
}
fn expected(m: &[Model], i: usize) -> (Affine3A, bool) {
    let (mut world, mut visible) = (m[i].local.affine(), m[i].visible);
    let mut parent = m[i].parent;
    while let Some(k) = parent {
        world = m[k].local.affine() * world;
        visible &= m[k].visible;
        parent = m[k].parent;
    }
    (world, visible)
}

/// Random edits against a naive model: matrices, visibility and links agree.
#[test]
fn scene_graph_matches_a_naive_model() -> anyhow::Result<()> {
    for seed in 1..=6u64 {
        let mut r = random(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut pick = |n: usize| ((r() * n as f32) as usize).min(n - 1);
        let mut scene = Scene::new();
        let mut m: Vec<Model> = vec![];
        for step in 0..1500 {
            let live: Vec<usize> = (0..m.len()).filter(|&i| m[i].alive).collect();
            let op = pick(100);
            if live.is_empty() || op < 30 {
                let parent = (op >= 14 && !live.is_empty()).then(|| live[pick(live.len())]);
                let id = match parent {
                    Some(p) => scene.child(m[p].id, "c")?.id(),
                    None => scene.spawn("n"),
                };
                m.push(Model {
                    id,
                    parent,
                    local: Transform::IDENTITY,
                    visible: true,
                    alive: true,
                });
            } else if op < 50 {
                let i = live[pick(live.len())];
                let t = Transform {
                    position: Vec3::new(pick(9) as f32 - 4., pick(9) as f32 - 4., pick(9) as f32),
                    rotation: Quat::from_rotation_y(pick(7) as f32),
                    scale: Vec3::splat(0.5 + pick(4) as f32 * 0.5),
                };
                *scene.transform_mut(m[i].id)? = t;
                m[i].local = t;
            } else if op < 60 {
                let i = live[pick(live.len())];
                m[i].visible = pick(2) == 0;
                scene.set_visible(m[i].id, m[i].visible)?;
            } else if op < 78 {
                let i = live[pick(live.len())];
                let target = (pick(4) != 0).then(|| live[pick(live.len())]);
                let (mut cycle, mut p) = (false, target);
                while let Some(k) = p {
                    cycle |= k == i;
                    p = m[k].parent;
                }
                let result = scene.set_parent(m[i].id, target.map(|k| m[k].id));
                if cycle && m[i].parent != target {
                    assert_eq!(result, Err(SceneError::Cycle));
                } else {
                    result?;
                    m[i].parent = target;
                }
            } else if op < 86 {
                let mut doomed = vec![live[pick(live.len())]];
                let mut k = 0;
                while k < doomed.len() {
                    let parent = doomed[k];
                    doomed.extend(
                        (0..m.len()).filter(|&c| m[c].alive && m[c].parent == Some(parent)),
                    );
                    k += 1;
                }
                assert_eq!(scene.remove(m[doomed[0]].id)?, doomed.len());
                for k in doomed {
                    m[k].alive = false;
                    m[k].parent = None;
                }
            }
            if op >= 93 || step % 37 == 0 {
                scene.update_world();
                assert_eq!(scene.len(), m.iter().filter(|x| x.alive).count());
                for i in 0..m.len() {
                    if !m[i].alive {
                        assert!(!scene.contains(m[i].id));
                        continue;
                    }
                    let (world, visible) = expected(&m, i);
                    let got = scene.world_matrix(m[i].id).context("dirty after sync")?;
                    assert!(got.abs_diff_eq(world, 1e-3 * (1. + world.translation.length())));
                    assert_eq!(scene.is_visible(m[i].id), visible);
                    assert_eq!(scene.parent(m[i].id)?, m[i].parent.map(|k| m[k].id));
                }
            }
        }
    }
    Ok(())
}

/// Culling never drops a box that reaches into the frustum, and `pick` names the
/// object the rasteriser drew at the same pixel centre.
#[cfg(feature = "software")]
#[test]
fn culling_is_conservative_and_pick_matches_pixels() -> anyhow::Result<()> {
    use std::collections::{HashMap, HashSet};
    let mut r = random(77);
    let (w, h) = (160u32, 100u32);
    let mut scene = Scene::new();
    let camera = scene
        .add("cam")
        .at(1., 2., 9.)
        .look_at(Vec3::new(0.3, 0., -4.))
        .with(Camera::perspective(1.0, 0.5, 60.))
        .id();
    let (cube, ball) = (Geometry::cube(1.)?, Geometry::sphere(0.6, 12)?);
    let mut colors = HashMap::new();
    for i in 0..4000u32 {
        let c =
            Vec3::new((i % 8) as f32, (i / 8 % 8) as f32, (i / 64 % 8) as f32) / 7. * 0.9 + 0.05;
        let mirror = if i % 5 == 0 { -1. } else { 1. };
        let id = scene
            .add("")
            .at(r() * 60. - 30., r() * 60. - 30., r() * 60. - 40.)
            .rotate(spin(&mut r))
            .scale(Vec3::new(
                0.3 + 2. * r(),
                0.3 + 2. * r(),
                mirror * (0.3 + 2. * r()),
            ))
            .with(Mesh::new(
                if i % 2 == 0 {
                    cube.clone()
                } else {
                    ball.clone()
                },
                Material::glow(c),
            ))
            .id();
        colors.insert(id, (c, i % 2 == 0));
    }
    let mut list = RenderList::new();
    list.capture(&mut scene, camera, w, h)?;
    let drawn: HashSet<Object> = list.objects().iter().copied().collect();
    let clip = list.view_projection();
    for (&id, &(_, is_cube)) in &colors {
        if !is_cube || drawn.contains(&id) {
            continue;
        }
        let m = scene.world_matrix(id).context("dirty after capture")?;
        for k in 0..125 {
            let p = Vec3::new((k % 5) as f32, (k / 5 % 5) as f32, (k / 25) as f32) / 4. - 0.5;
            let c = clip * m.transform_point3(p).extend(1.);
            let inside =
                c.w > 0. && c.x.abs() <= c.w && c.y.abs() <= c.w && c.z >= 0. && c.z <= c.w;
            assert!(!inside, "culled box reaches into the frustum");
        }
    }
    let dark = Light {
        radiance: Vec3::ZERO,
        sky: Vec3::ZERO,
        ground: Vec3::ZERO,
        ..Default::default()
    };
    let mut canvas = Canvas::new(w, h)?;
    canvas.render(&list, dark, Vec3::ZERO);
    // The emission of the hit object, shaded alone, must reproduce the pixel.
    let mut swatch = Canvas::new(1, 1)?;
    let mut differ = 0;
    for (i, px) in canvas.pixels().as_chunks::<3>().0.iter().enumerate() {
        let (x, y) = ((i as u32 % w) as f32 + 0.5, (i as u32 / w) as f32 + 0.5);
        let ndc = Vec2::new(x / w as f32 * 2. - 1., 1. - y / h as f32 * 2.);
        let want = match list.pick(ndc) {
            None => [0, 0, 0],
            Some(hit) => {
                let (color, _) = colors.get(&hit.object).context("unknown hit")?;
                swatch.render(&RenderList::new(), dark, tone(*color));
                center(&swatch)?
            }
        };
        differ += px.iter().zip(want).any(|(a, b)| a.abs_diff(b) > 1) as usize;
    }
    assert!(
        differ * 200 < canvas.pixels().len() / 3,
        "{differ} pixels differ"
    );
    Ok(())
}
/// The renderer's tone curve, so that a cleared swatch shows an emissive colour.
#[cfg(feature = "software")]
fn tone(c: Vec3) -> Vec3 {
    (c * (c * 2.51 + 0.03)) / (c * (c * 2.43 + 0.59) + 0.14)
}

/// Software tiled sphere rasterizer matches exact analytical picking and Reverse-Z depth.
#[cfg(feature = "software")]
#[test]
fn sphere_cloud_software_raster_matches_pick() -> anyhow::Result<()> {
    let mut scene = Scene::new();
    let camera = scene
        .add("cam")
        .with(Camera::perspective(1.0, 0.2, 40.0))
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
    canvas.render(&list, dark, Vec3::ZERO);
    let c = center(&canvas)?;
    assert!(
        c[0] > 180 && c[1] < 30,
        "front red sphere won center: {c:?}"
    );
    Ok(())
}
