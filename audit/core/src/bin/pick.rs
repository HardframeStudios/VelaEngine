//! Ray picking: rays through edges and vertices, far from the origin, extreme near/far.
use audit_core::{Res, Rng};
use glam::{DMat4, DVec3, DVec4};
use vela::{
    prelude::*,
    three::{Raycaster, raycast_geometry},
};

/// Rays aimed exactly at interior vertices and edge points of a surface, from its front side.
fn leaks(name: &str, g: &Geometry, outward: bool, n: usize) {
    let mut r = Rng(99);
    let tris = g.indices().as_chunks::<3>().0;
    let v = |i: u32| Vec3::from(g.vertices()[i as usize].position);
    let b = g.bounds();
    let border = |p: Vec3| {
        !outward
            && ((p - b.center).abs().x >= b.half_size.x || (p - b.center).abs().y >= b.half_size.y)
    };
    let object = Scene::new().add("x").id();
    let (mut miss, mut total) = ([0usize; 2], [0usize; 2]);
    while total[0] + total[1] < n {
        let t = tris[r.below(tris.len())];
        let k = r.below(3);
        let (p, q) = (v(t[k]), v(t[(k + 1) % 3]));
        let kind = r.below(2);
        let aim = if kind == 0 { p } else { p.lerp(q, r.unit()) };
        if border(aim) {
            continue;
        }
        let normal = if outward { aim.normalize() } else { Vec3::Z };
        let side = Vec3::new(r.range(-1., 1.), r.range(-1., 1.), r.range(-1., 1.));
        let start = aim + (normal * 1.5 + side * 0.7) * r.range(1., 20.);
        let mut best = f32::INFINITY;
        let mut hit = None;
        raycast_geometry(
            g,
            Affine3A::IDENTITY,
            (object, 0),
            start,
            (aim - start).normalize(),
            &mut best,
            &mut hit,
        );
        total[kind] += 1;
        // On a closed body a leak may still hit the far side: call any hit beyond the aimed point a leak too.
        miss[kind] += usize::from(hit.is_none() || best > start.distance(aim) * 1.001 + 1e-3);
    }
    println!(
        "{name:44} through a vertex: {:>6} of {} fall through | through an edge: {:>6} of {}",
        miss[0], total[0], miss[1], total[1]
    );
}

/// f64 reference of a pixel ray against the z = 0 plane of a wall placed at `at`.
fn far_origin() -> Res {
    println!(
        "-- RenderList::pick, 1 m wall grid seen from 5 m, position error against f64 (camera at distance D from the origin)"
    );
    for (d, near, far) in [
        (0.0f64, 0.1f32, 1000.0f32),
        (1e3, 0.1, 1000.),
        (1e4, 0.1, 1000.),
        (1e5, 0.1, 1000.),
        (1e6, 0.1, 1000.),
        (0., 0.01, 1e5),
        (0., 0.001, 1e7),
        (0., 1e-4, 1e8),
    ] {
        let mut scene = Scene::new();
        let eye = DVec3::new(d, d * 0.5, d * 0.25 + 5.);
        let wall = eye - DVec3::new(0., 0., 5.);
        scene
            .add("wall")
            .at(wall.x as f32, wall.y as f32, wall.z as f32)
            .with(Mesh::new(Geometry::plane_geometry(10., 10.)?, 0xffffff_u32));
        let cam = scene
            .add("cam")
            .at(eye.x as f32, eye.y as f32, eye.z as f32)
            .with(Camera::perspective(50., near, far))
            .id();
        let mut list = RenderList::new();
        list.capture(&mut scene, cam, 1000, 1000)?;
        let c = scene.world_matrix(cam).ok_or("cam")?;
        let w = scene
            .iter::<Mesh>()
            .next()
            .and_then(|(id, _)| scene.world_matrix(id))
            .ok_or("wall")?;
        let eye = c.translation.as_dvec3();
        let plane_z = f64::from(w.translation.z);
        let tan = (25f64).to_radians().tan();
        let mut r = Rng(5);
        let (mut worst, mut none, mut sum) = (0f64, 0, 0f64);
        let n = 20_000;
        for _ in 0..n {
            let ndc = Vec2::new(r.range(-0.95, 0.95), r.range(-0.95, 0.95));
            let dir = DVec3::new(f64::from(ndc.x) * tan, f64::from(ndc.y) * tan, -1.);
            let want = eye + dir * (eye.z - plane_z);
            match list.pick(ndc) {
                Some(h) => {
                    let e = h.position.as_dvec3().distance(want);
                    worst = worst.max(e);
                    sum += e;
                }
                None => none += 1,
            }
        }
        // A pixel of this view covers 2 * 5 * tan / 1000 metres of the wall.
        println!(
            "D {d:>9}, near {near}, far {far}: mean error {:.3e} m, max {:.3e} m = {:.2} px, misses {none}/{n}",
            sum / f64::from(n),
            worst,
            worst / (10. * tan / 1000.)
        );
        let _ = (DMat4::IDENTITY, DVec4::ZERO);
    }
    Ok(())
}

/// Planes and clip matrix of every accepted camera against an f64 projection.
fn frustum() -> Res {
    println!(
        "-- frustum culling against an f64 reference: boxes that are visible but culled / drawn but outside"
    );
    let mut r = Rng(11);
    for (name, cam, w, h) in [
        (
            "perspective 50, 1x1",
            Camera::perspective(50., 0.1, 1000.),
            1,
            1,
        ),
        (
            "perspective 50, 16384x1",
            Camera::perspective(50., 0.1, 1000.),
            16384,
            1,
        ),
        (
            "perspective 1..1e7",
            Camera::perspective(50., 1., 1e7),
            1920,
            1080,
        ),
        (
            "perspective near 1e-5",
            Camera::perspective(120., 1e-5, 1000.),
            1920,
            1080,
        ),
        ("ortho", Camera::orthographic(20., 0.1, 100.), 1920, 1080),
        (
            "ortho off-centre",
            Camera::orthographic_off_center(-30., -10., 25., 5., 0.1, 100.),
            64,
            64,
        ),
        (
            "ortho y flipped",
            Camera::orthographic_off_center(-10., 10., -10., 10., 0.1, 100.),
            64,
            64,
        ),
    ] {
        let (mut lost, mut extra, mut n) = (0, 0, 0);
        let proj = cam.projection_matrix(w as f32 / h as f32)?.as_dmat4();
        let g = Geometry::box_geometry(0.02, 0.02, 0.02)?;
        for _ in 0..60 {
            let mut scene = Scene::new();
            let eye = Vec3::new(r.range(-50., 50.), r.range(-50., 50.), r.range(-50., 50.));
            let target = eye + Vec3::new(r.range(-1., 1.), r.range(-1., 1.), r.range(-1., 1.));
            let c = scene
                .add("cam")
                .at(eye.x, eye.y, eye.z)
                .look_at(target)
                .with(cam)
                .id();
            for _ in 0..2000 {
                let p = eye
                    + (target - eye).normalize() * r.range(-5., 60.)
                    + Vec3::new(r.range(-30., 30.), r.range(-30., 30.), r.range(-30., 30.));
                scene
                    .add("b")
                    .at(p.x, p.y, p.z)
                    .with(Mesh::new(g.clone(), 0xffffff_u32));
            }
            let mut list = RenderList::new();
            list.capture(&mut scene, c, w, h)?;
            let seen: std::collections::HashSet<Object> = list.objects().iter().copied().collect();
            let view = Mat4::from(scene.world_matrix(c).ok_or("c")?)
                .as_dmat4()
                .inverse();
            let clip = proj * view;
            for (id, _) in scene.iter::<Mesh>() {
                let p = scene.world_matrix(id).ok_or("b")?.translation.as_dvec3();
                let inside = |p: DVec3| {
                    let q = clip * p.extend(1.);
                    q.x.abs() <= q.w && q.y.abs() <= q.w && q.z >= 0. && q.z <= q.w
                };
                n += 1;
                lost += usize::from(inside(p) && !seen.contains(&id));
                extra += usize::from(
                    seen.contains(&id)
                        && !(0..9).any(|i| {
                            let s = [1., -1.];
                            let o = if i == 8 {
                                DVec3::ZERO
                            } else {
                                DVec3::new(s[i & 1], s[i >> 1 & 1], s[i >> 2 & 1])
                            };
                            inside(p + o * 0.5)
                        }),
                );
            }
        }
        println!(
            "{name:28} centres in view but culled {lost}, drawn with nothing within 0.5 m in view {extra}, of {n}"
        );
    }
    Ok(())
}

/// The everyday case: the object centre under the crosshair.
fn crosshair() -> Res {
    println!("-- RenderList::pick(0, 0) and Raycaster with the object centre under the crosshair");
    let mut r = Rng(21);
    let n = 20_000;
    for (name, g) in [
        (
            "sphere 32x16, eye at its height",
            Geometry::sphere_geometry(1., 32, 16)?,
        ),
        (
            "sphere 64x32, eye at its height",
            Geometry::sphere_geometry(1., 64, 32)?,
        ),
        ("cube, faced head-on", Geometry::box_geometry(1., 1., 1.)?),
        (
            "plane grid 16x16, seen head-on",
            Geometry::surface(16, 16, |u, v| {
                Vertex::new(Vec3::new(u - 0.5, v - 0.5, 0.), Vec3::Z)
            })?,
        ),
    ] {
        let cube = !name.starts_with("sphere");
        let (mut none, mut far_side, mut ray_bad) = (0, 0, 0);
        for _ in 0..n {
            let mut scene = Scene::new();
            let at = Vec3::new(r.range(-20., 20.), r.range(-5., 5.), r.range(-20., 20.));
            let d = r.range(3., 15.);
            let turn = Quat::from_rotation_y(r.range(0., 6.2));
            let dir = turn * Vec3::Z;
            scene
                .add("o")
                .at(at.x, at.y, at.z)
                .rotate(if cube { turn } else { Quat::IDENTITY })
                .with(Mesh::new(g.clone(), 0xffffff_u32));
            let eye = at + dir * d;
            let cam = scene
                .add("cam")
                .at(eye.x, eye.y, eye.z)
                .look_at(at)
                .with(Camera::perspective(50., 0.1, 200.))
                .id();
            let mut list = RenderList::new();
            list.capture(&mut scene, cam, 800, 600)?;
            match list.pick(Vec2::ZERO) {
                None => none += 1,
                Some(h) => far_side += usize::from((h.position - at).dot(dir) < -0.1),
            }
            let hits = Raycaster::new(eye, at - eye).intersect_scene(&scene);
            ray_bad += usize::from(
                hits.first()
                    .is_none_or(|h| (h.position - at).dot(dir) < -0.1),
            );
        }
        println!(
            "{name:34} pick: none {none}, far side {far_side} of {n} | Raycaster::intersect_scene wrong {ray_bad} of {n}"
        );
    }
    Ok(())
}

/// Uniform rays into a closed body: the rate a random click falls through.
fn random_rays(g: &Geometry, n: usize) {
    let mut r = Rng(77);
    let object = Scene::new().add("x").id();
    let mut lost = 0;
    for _ in 0..n / 40 {
        let mut unit = || Vec3::new(r.range(-1., 1.), r.range(-1., 1.), r.range(-1., 1.));
        let start = unit().normalize_or(Vec3::X) * 4.;
        for _ in 0..1 {
            let aim = unit() * 0.45;
            let dir = (aim - start).normalize();
            let (mut best, mut hit) = (f32::INFINITY, None);
            raycast_geometry(
                g,
                Affine3A::IDENTITY,
                (object, 0),
                start,
                dir,
                &mut best,
                &mut hit,
            );
            lost += usize::from(hit.is_none() || best > 4.);
        }
    }
    println!(
        "random rays into a closed sphere: {lost} of {} fall through",
        n / 40
    );
}

fn main() -> Res {
    println!("-- rays aimed exactly at mesh vertices and edges");
    let n = 400_000;
    let grid = Geometry::surface(64, 64, |u, v| {
        Vertex::new(Vec3::new(u * 10. - 5., v * 10. - 5., 0.), Vec3::Z)
    })?;
    let hills = Geometry::surface(64, 64, |u, v| {
        Vertex::new(
            Vec3::new(
                u * 10. - 5.,
                v * 10. - 5.,
                (u * 9.).sin() * (v * 7.).cos() * 0.4,
            ),
            Vec3::Z,
        )
    })?;
    let ball = Geometry::sphere_geometry(1., 96, 64)?;
    leaks("flat grid", &grid, false, n);
    leaks("flat grid, clustered(32)", &grid.clustered(32)?, false, n);
    leaks("hills", &hills, false, n);
    leaks("hills, clustered(32)", &hills.clustered(32)?, false, n);
    leaks("sphere", &ball, true, n);
    leaks("sphere, clustered(32)", &ball.clustered(32)?, true, n);
    leaks("sphere, virtualized(128)", &ball.virtualized(128)?, true, n);
    crosshair()?;
    random_rays(&ball, 20_000_000);
    far_origin()?;
    frustum()?;
    let _ = Raycaster::default();
    Ok(())
}
