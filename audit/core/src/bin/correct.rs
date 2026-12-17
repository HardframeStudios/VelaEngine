//! Wrong values from documented API. Every line prints expected vs actual.
use audit_core::Res;
use std::time::{Duration, Instant};
use vela::{prelude::*, software::Canvas, three::Clock, view::Projection};

/// Centroid (pixels) and count of the pixels that differ from the background.
fn blob(c: &Canvas) -> (f32, f32, usize) {
    let (w, mut sx, mut sy, mut n) = (c.width() as usize, 0., 0., 0usize);
    for (i, px) in c.pixels().as_chunks::<3>().0.iter().enumerate() {
        if px.iter().any(|&v| v > 8) {
            sx += (i % w) as f32 + 0.5;
            sy += (i / w) as f32 + 0.5;
            n += 1;
        }
    }
    (sx / n.max(1) as f32, sy / n.max(1) as f32, n)
}

fn offcenter() -> Res {
    println!(
        "-- software clouds under an off-centre orthographic camera (256x256, sphere r = 1 at x = 3, y = 1)"
    );
    for (name, l, r, t, b) in [
        ("symmetric  -8..8", -8., 8., 8., -8.),
        ("off-centre  0..16", 0., 16., 8., -8.),
        ("off-centre -2..14, y -4..12", -2., 14., 12., -4.),
        ("y flipped (top < bottom)", -8., 8., -8., 8.),
    ] {
        let mut out = Vec::with_capacity(3);
        let mut pick = None;
        for cloud in [false, true] {
            let mut scene = Scene::new();
            scene
                .add("sky")
                .with(HemisphereLight::new(Vec3::ONE, Vec3::ONE, 1.));
            let white = Material::from(Vec3::ONE);
            if cloud {
                let s = vela::cloud::Sphere::new(Vec3::new(3., 1., 0.), 1., white);
                scene.add("c").with(SphereCloud::from_spheres(vec![s]));
            } else {
                scene
                    .add("m")
                    .at(3., 1., 0.)
                    .with(Mesh::new(Geometry::sphere_geometry(1., 64, 32)?, white));
            }
            let cam = scene
                .add("cam")
                .at(0., 0., 10.)
                .with(Camera::orthographic_off_center(l, r, t, b, 0.1, 100.))
                .id();
            let mut canvas = Canvas::new(256, 256)?;
            canvas.render(&mut scene, cam)?;
            out.push(blob(&canvas));
            if cloud {
                let ndc = canvas
                    .list
                    .view_projection()
                    .project_point3(Vec3::new(3., 1., 0.));
                pick = canvas
                    .list
                    .pick(ndc.truncate())
                    .map(|h| h.cloud_sphere.is_some());
                let e = ndc.truncate() * Vec2::new(128., -128.) + Vec2::splat(128.);
                out.push((e.x, e.y, 0));
            }
        }
        println!(
            "{name:30} expected centre ({:6.1},{:6.1}) | mesh ({:6.1},{:6.1}) {:4} px | cloud ({:6.1},{:6.1}) {:4} px | pick at expected centre hits cloud: {pick:?}",
            out[2].0, out[2].1, out[0].0, out[0].1, out[0].2, out[1].0, out[1].1, out[1].2
        );
    }
    Ok(())
}

/// Same for a sub-pixel-jittered or shifted perspective projection (z_axis.xy != 0).
fn nonuniform_cloud() -> Res {
    println!(
        "-- cloud with a non-uniformly scaled node: drawn with the mean scale, culled with the scaled box"
    );
    for x in [0.0f32, 7.5, 8.2, 8.6] {
        let mut scene = Scene::new();
        scene
            .add("sky")
            .with(HemisphereLight::new(Vec3::ONE, Vec3::ONE, 1.));
        let s = vela::cloud::Sphere::new(Vec3::ZERO, 1., Material::from(Vec3::ONE));
        scene
            .add("c")
            .at(x, 0., 0.)
            .scale(Vec3::new(0.1, 2., 2.))
            .with(SphereCloud::from_spheres(vec![s]));
        let cam = scene
            .add("cam")
            .at(0., 0., 10.)
            .with(Camera::orthographic(16., 0.1, 100.))
            .id();
        let mut canvas = Canvas::new(256, 256)?;
        canvas.render(&mut scene, cam)?;
        let (cx, _, n) = blob(&canvas);
        println!(
            "x = {x}: drawn {n} px around {cx:.1}; mean scale {:.3}",
            (0.1 + 2. + 2.) / 3.
        );
    }
    Ok(())
}

fn clock() {
    println!("-- three::Clock accumulates f32: feed exact frame times, compare rates");
    let mut rng = audit_core::Rng(7);
    for jitter_us in [0.0f64, 50., 500.] {
        for start in [4096.0f32, 16384., 65536., 131072.] {
            let mut c = Clock::new();
            c.running = true;
            c.elapsed = start;
            let mut fed = 0.0f64;
            for _ in 0..20_000 {
                let dt = 1. / 144. + f64::from(rng.range(-1., 1.)) * jitter_us * 1e-6;
                c.last_time = Instant::now().checked_sub(Duration::from_secs_f64(dt));
                fed += f64::from(c.get_delta());
            }
            println!(
                "144 Hz with +-{jitter_us} us jitter, after {:5.2} h: rate {:.4}",
                start / 3600.,
                (f64::from(c.elapsed) - f64::from(start)) / fed
            );
        }
    }
    for hz in [60., 120., 144., 240.] {
        for start in [0.0f32, 4096., 16384., 65536., 131072.] {
            let dt = Duration::from_secs_f64(1. / hz);
            let mut c = Clock::new();
            c.running = true;
            c.elapsed = start;
            let (mut fed, mut n) = (0.0f64, 0);
            while n < 20_000 {
                // Pretend the previous call happened one frame ago.
                c.last_time = Instant::now().checked_sub(dt);
                fed += f64::from(c.get_delta());
                n += 1;
            }
            let advanced = f64::from(c.elapsed) - f64::from(start);
            println!(
                "{hz:>5} Hz, after {:6.2} h: elapsed advances at {:.4} of real time",
                start / 3600.,
                advanced / fed
            );
        }
    }
}

fn uv() -> Res {
    println!("-- BoxGeometry UVs: direction of +u and +v on every face, seen from outside");
    let g = Geometry::box_geometry(2., 2., 2.)?;
    let uvs = g.uvs().ok_or("uvs")?;
    // three.js r18x buildPlane(u, v, w, udir, vdir): px(z,y,-1,-1) nx(z,y,1,-1) py(x,z,1,1) ny(x,z,1,-1) pz(x,y,1,-1) nz(x,y,-1,-1);
    // position[u] = x*udir, position[v] = y*vdir with y from -h/2 (uv.v = 1) to h/2 (uv.v = 0).
    let three = [
        ("+X", -Vec3::Z, Vec3::Y),
        ("-X", Vec3::Z, Vec3::Y),
        ("+Y", Vec3::X, -Vec3::Z),
        ("-Y", Vec3::X, Vec3::Z),
        ("+Z", Vec3::X, Vec3::Y),
        ("-Z", -Vec3::X, Vec3::Y),
    ];
    for (face, (name, tu, tv)) in three.into_iter().enumerate() {
        let quad = face * 4..face * 4 + 4;
        let at = |u: f32, v: f32| {
            quad.clone()
                .find(|&i| uvs[i] == [u, v])
                .map(|i| Vec3::from(g.vertices()[i].position))
        };
        let (o, u, v) = (
            at(0., 0.).ok_or("o")?,
            at(1., 0.).ok_or("u")?,
            at(0., 1.).ok_or("v")?,
        );
        let (du, dv) = ((u - o) / 2., (v - o) / 2.);
        println!(
            "{name}: three u {tu} v {tv} | vela u {du} v {dv} | {}",
            if du == tu && dv == tv {
                "same"
            } else {
                "DIFFERENT"
            }
        );
    }
    println!("-- SphereGeometry(1, 32, 16): vertex position at three.js uv");
    let s = Geometry::sphere_geometry(1., 32, 16)?;
    let su = s.uvs().ok_or("uvs")?;
    let (mut same, mut worst) = (0, 0.0f32);
    for (v, &[a, b]) in s.vertices().iter().zip(su) {
        // three: x = -cos(phi) sin(theta), y = cos(theta), z = sin(phi) sin(theta), uv = (u, 1 - v)
        let (phi, theta) = (a * std::f32::consts::TAU, (1. - b) * std::f32::consts::PI);
        let p = Vec3::new(
            -phi.cos() * theta.sin(),
            theta.cos(),
            phi.sin() * theta.sin(),
        );
        let d = p.distance(Vec3::from(v.position));
        same += usize::from(d < 1e-3);
        worst = worst.max(d);
    }
    println!(
        "vertices whose uv maps to the three.js position: {same}/{}, worst distance {worst:.3}",
        su.len()
    );
    let c = Geometry::cylinder_geometry(1., 1., 2., 8)?;
    let cu = c.uvs().ok_or("uvs")?;
    let bad = c
        .vertices()
        .iter()
        .zip(cu)
        .filter(|(v, uv)| {
            v.normal == [0., -1., 0.] && v.position[0] != 0. && {
                // three bottom cap: u = cos/2 + .5, v = -sin/2 + .5 with x = sin, z = cos
                let want = [0.5 + 0.5 * v.position[2], 0.5 - 0.5 * v.position[0]];
                (want[0] - uv[0]).abs() + (want[1] - uv[1]).abs() > 1e-4
            }
        })
        .count();
    println!("cylinder bottom cap vertices with a uv different from three.js: {bad}");
    Ok(())
}

fn worldpos() -> Res {
    println!("-- WorldPos: move by transform, then rebase");
    let mut scene = Scene::new();
    let car = scene.spawn_at_world("car", [10_000., 0., 0.]).id();
    scene.rebase_origin([10_000., 0., 0.], 1024.);
    for _ in 0..600 {
        scene.transform_mut(car)?.position.x += 1.0;
    }
    scene.update_world();
    let true_x = scene.origin[0] + f64::from(scene.world_matrix(car).ok_or("w")?.translation.x);
    println!(
        "after driving 600 m: matrix says x = {true_x}, Scene::world_pos says {:?}",
        scene.world_pos(car)
    );
    println!(
        "rebase crossed a cell: {}",
        scene.rebase_origin([11_000., 0., 0.], 1024.)
    );
    scene.update_world();
    let x = scene.origin[0] + f64::from(scene.world_matrix(car).ok_or("w")?.translation.x);
    println!(
        "after the next rebase: x = {x} (expected {true_x}), jumped {} m",
        x - true_x
    );

    println!("-- WorldPos on a child of an anchored parent");
    let mut scene = Scene::new();
    let ship = scene.spawn_at_world("ship", [5000., 0., 0.]).id();
    let gun = scene.child(ship, "gun")?.id();
    scene.set_world_pos(gun, [5010., 0., 0.])?;
    scene.update_world();
    let x = scene.origin[0] + f64::from(scene.world_matrix(gun).ok_or("w")?.translation.x);
    println!(
        "set_world_pos(gun, 5010): matrix puts it at {x}; world_pos() says {:?}",
        scene.world_pos(gun)
    );

    println!("-- root without WorldPos across a rebase");
    let mut scene = Scene::new();
    let tree = scene.add("tree").at(2000., 0., 0.).id();
    scene.update_world();
    let before = scene.world_pos(tree);
    scene.rebase_origin([2048., 0., 0.], 1024.);
    scene.update_world();
    println!(
        "world_pos before {before:?}, after {:?}",
        scene.world_pos(tree)
    );

    let mut scene = Scene::new();
    let a = scene.spawn_at_world("a", [1., 2., 3.]).id();
    println!(
        "rebase_origin(NaN): {} then {} (changed again), position {:?}",
        scene.rebase_origin([f64::NAN; 3], 1024.),
        scene.rebase_origin([f64::NAN; 3], 1024.),
        scene.transform(a)?.position
    );
    Ok(())
}

fn cameras() {
    println!("-- cameras three.js accepts");
    let show = |name: &str, c: Camera, aspect: f32| {
        println!("{name}: {:?}", c.projection_matrix(aspect).map(|_| "ok"))
    };
    show(
        "orthographic near = 0 (valid in three.js)",
        Camera::orthographic(10., 0., 100.),
        1.,
    );
    show(
        "orthographic near = -100 (valid in three.js)",
        Camera::orthographic(10., -100., 100.),
        1.,
    );
    show(
        "orthographic off-centre near = 0",
        Camera::orthographic_off_center(-1., 1., 1., -1., 0., 10.),
        1.,
    );
    show(
        "perspective far = inf",
        Camera::perspective(50., 0.1, f32::INFINITY),
        1.,
    );
    show(
        "perspective near 1e-6 far 1e9",
        Camera::perspective(50., 1e-6, 1e9),
        1.,
    );
    show(
        "perspective 16384x1",
        Camera::perspective(50., 0.1, 100.),
        16384.,
    );
    show("ortho 1e12 m", Camera::orthographic(1e12, 0.1, 1e13), 1.);
    show("ortho 1e14 m", Camera::orthographic(1e14, 0.1, 1e15), 1.);
    let _ = Projection::Orthographic { height: 1. };
}

fn workers_zero() {
    let n = std::sync::atomic::AtomicUsize::new(0);
    vela::workers::parallel_workers(0, |_| {
        n.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    });
    println!(
        "-- parallel_workers(0, f) calls f {} times (doc: once for every wid in 0..workers)",
        n.into_inner()
    );
}

fn alpha() {
    println!("-- Time::alpha in [0, 1)");
    for hz in [60u64, 30, 20, 10, 1] {
        let fixed = Duration::from_nanos(1_000_000_000 / hz);
        let mut app = App::with_schedule(Schedule::new(fixed, Duration::from_secs(5), 8));
        app.step(fixed - Duration::from_nanos(1));
        println!(
            "{hz:>3} Hz, remainder = fixed - 1 ns: alpha = {:?} (>= 1: {})",
            app.world.time.alpha,
            app.world.time.alpha >= 1.
        );
    }
    // Drift: 10^7 frames of 1/144 s against a 1/60 s tick, in integer nanoseconds.
    let mut app = App::default();
    let fixed = app.schedule.fixed;
    let dt = Duration::from_secs_f64(1. / 144.);
    let n = 10_000_000u64;
    for _ in 0..n {
        app.step(dt);
    }
    let want = (dt.as_nanos() * u128::from(n)) / fixed.as_nanos();
    println!(
        "10^7 frames: ticks {} expected {want}; elapsed {:?} expected {:?}",
        app.world.time.tick,
        app.world.time.elapsed,
        dt * n as u32
    );
    let mut app = App::default();
    let s = app.step(Duration::from_secs(3600));
    println!("1 h stall: {s:?}; next frame {:?}", app.step(dt));
    let mut app = App::default();
    let s = app.step(Duration::ZERO);
    println!("dt = 0: {s:?} alpha {}", app.world.time.alpha);
}

fn main() -> Res {
    offcenter()?;
    nonuniform_cloud()?;
    clock();
    uv()?;
    worldpos()?;
    cameras();
    workers_zero();
    alpha();
    Ok(())
}
