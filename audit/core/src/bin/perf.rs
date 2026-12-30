//! CPU frame path: allocations, time and rows rewritten per frame at 1e4 / 1e5 / 1e6 objects.
use audit_core::{Res, Rng, quantiles, us};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::atomic::{AtomicU64, Ordering},
    time::Instant,
};
use vela::prelude::*;

static CALLS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
struct Counting;
// SAFETY: forwards to the system allocator and only counts.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        CALLS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(l.size() as u64, Ordering::Relaxed);
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: same contract as the caller's.
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        CALLS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(n as u64, Ordering::Relaxed);
        // SAFETY: same contract as the caller's.
        unsafe { System.realloc(p, l, n) }
    }
}
#[global_allocator]
static ALLOC: Counting = Counting;

struct Line {
    sync: Vec<f64>,
    extract: Vec<f64>,
    calls: u64,
    bytes: u64,
    refreshed: usize,
    rebuilds: u64,
}
/// Run `frames` frames of `edit`, then world update and extraction.
fn measure(
    scene: &mut Scene,
    cam: Object,
    list: &mut RenderList,
    frames: usize,
    mut edit: impl FnMut(&mut Scene, usize) -> Res,
) -> Res<Line> {
    for f in 0..4 {
        edit(scene, f)?;
        scene.update_world();
        list.extract(scene, cam, 1920, 1080)?;
    }
    let mut line = Line {
        sync: Vec::with_capacity(frames),
        extract: Vec::with_capacity(frames),
        calls: 0,
        bytes: 0,
        refreshed: 0,
        rebuilds: list.table.rebuilds,
    };
    for f in 0..frames {
        edit(scene, f + 4)?;
        let (c, b) = (CALLS.load(Ordering::Relaxed), BYTES.load(Ordering::Relaxed));
        let t = Instant::now();
        scene.update_world();
        line.sync.push(us(t));
        let t = Instant::now();
        list.extract(scene, cam, 1920, 1080)?;
        line.extract.push(us(t));
        line.calls += CALLS.load(Ordering::Relaxed) - c;
        line.bytes += BYTES.load(Ordering::Relaxed) - b;
        line.refreshed = list.stats.refreshed;
    }
    line.rebuilds = list.table.rebuilds - line.rebuilds;
    Ok(line)
}
fn show(name: &str, n: usize, mut l: Line) {
    let frames = l.sync.len() as f64;
    let [a, b, c] = quantiles(&mut l.sync);
    let [d, e, f] = quantiles(&mut l.extract);
    println!(
        "{name:46} n {n:>8}: update_world {b:>9.1} us ({a:.1}-{c:.1}) | extract {e:>9.1} us ({d:.1}-{f:.1}) | {:.1} ns/object | rows rewritten {:>8}, rebuilds {}/{} | {:.1} allocs, {:.0} B per frame",
        (b + e) * 1000. / n as f64,
        l.refreshed,
        l.rebuilds,
        frames,
        l.calls as f64 / frames,
        l.bytes as f64 / frames
    );
}

fn scene(n: usize, r: &mut Rng) -> Res<(Scene, Object, Vec<Object>)> {
    let g = [
        Geometry::box_geometry(1., 1., 1.)?,
        Geometry::sphere_geometry(0.5, 8, 6)?,
    ];
    let mut scene = Scene::new();
    scene.reserve(n + 1);
    let cam = scene
        .add("cam")
        .at(0., 0., 0.)
        .with(Camera::perspective(60., 0.1, 500.))
        .id();
    let side = (n as f32).cbrt() * 3.;
    let mut ids = Vec::with_capacity(n);
    for i in 0..n {
        ids.push(
            scene
                .add("o")
                .at(
                    r.range(-side, side),
                    r.range(-side, side),
                    r.range(-side, side),
                )
                .with(Mesh::new(g[i & 1].clone(), 0x808080))
                .id(),
        );
    }
    Ok((scene, cam, ids))
}

fn scaling() -> Res {
    println!("-- scaling, camera moves every frame");
    for n in [10_000usize, 100_000, 1_000_000] {
        let frames = if n == 1_000_000 { 31 } else { 101 };
        let mut r = Rng(n as u64);
        let (mut s, cam, ids) = scene(n, &mut r)?;
        let mut list = RenderList::new();
        let turn = |s: &mut Scene, f: usize| -> Res {
            s.transform_mut(cam)?.rotation = Quat::from_rotation_y(f as f32 * 0.01);
            Ok(())
        };
        show(
            "camera only",
            n,
            measure(&mut s, cam, &mut list, frames, |s, f| turn(s, f))?,
        );
        show(
            "1 % of objects move",
            n,
            measure(&mut s, cam, &mut list, frames, |s, f| {
                turn(s, f)?;
                for k in 0..n / 100 {
                    s.transform_mut(ids[(k * 97 + f * 31) % n])?.position.y += 0.01;
                }
                Ok(())
            })?,
        );
        show(
            "all objects move",
            n,
            measure(&mut s, cam, &mut list, frames.min(31), |s, f| {
                turn(s, f)?;
                for &id in &ids {
                    s.transform_mut(id)?.position.y += 0.01;
                }
                Ok(())
            })?,
        );
        show(
            "one mesh material edited",
            n,
            measure(&mut s, cam, &mut list, frames, |s, f| {
                turn(s, f)?;
                if let Some(m) = s.get_mut::<Mesh>(ids[f]) {
                    m.material.roughness = 0.4;
                }
                Ok(())
            })?,
        );
        let mut ids2 = ids.clone();
        show(
            "one object despawned and one spawned",
            n,
            measure(&mut s, cam, &mut list, frames, |s, f| {
                turn(s, f)?;
                let i = (f * 7919) % ids2.len();
                s.remove(ids2[i])?;
                ids2[i] = s
                    .add("new")
                    .at(1., 2., -30.)
                    .with(Mesh::new(Geometry::box_geometry(1., 1., 1.)?, 0xffffff))
                    .id();
                Ok(())
            })?,
        );
        show(
            "world updated twice per frame (step + render)",
            n,
            measure(&mut s, cam, &mut list, frames, |s, f| {
                turn(s, f)?;
                s.update_world();
                s.transform_mut(cam)?.position.x += 0.001;
                Ok(())
            })?,
        );
    }
    Ok(())
}

/// The component meant for large counts: any graph change, such as the camera, rebuilds all of it.
fn instanced() -> Res {
    println!(
        "-- the same 1e4 / 1e5 / 1e6 boxes as Mesh nodes and as one InstancedMesh; only the camera moves"
    );
    for n in [10_000usize, 100_000, 1_000_000] {
        let frames = if n == 1_000_000 { 31 } else { 101 };
        let mut r = Rng(n as u64);
        let (mut s, cam, ids) = scene(n, &mut r)?;
        let mut list = RenderList::new();
        show(
            "n Mesh nodes",
            n,
            measure(&mut s, cam, &mut list, frames, |s, f| {
                s.transform_mut(cam)?.rotation = Quat::from_rotation_y(f as f32 * 0.01);
                Ok(())
            })?,
        );
        let mut s2 = Scene::new();
        let cam2 = s2.add("cam").with(Camera::perspective(60., 0.1, 500.)).id();
        let mut im = InstancedMesh::new(Geometry::box_geometry(1., 1., 1.)?, 0x808080, n);
        for (i, &id) in ids.iter().enumerate() {
            im.set_matrix_at(i, Affine3A::from_translation(s.transform(id)?.position));
        }
        s2.add("im").with(im);
        let mut list2 = RenderList::new();
        show(
            "one InstancedMesh of n",
            n,
            measure(&mut s2, cam2, &mut list2, frames, |s, f| {
                s.transform_mut(cam2)?.rotation = Quat::from_rotation_y(f as f32 * 0.01);
                Ok(())
            })?,
        );
        println!(
            "{:46} culled {} vs {}",
            "", list.stats.culled, list2.stats.culled
        );
        // One small instanced prop in a scene of n ordinary meshes.
        s.add("one").at(0., 0., -5.).with(InstancedMesh::new(
            Geometry::box_geometry(1., 1., 1.)?,
            0x808080,
            1,
        ));
        show(
            "n Mesh nodes + one InstancedMesh(count 1)",
            n,
            measure(&mut s, cam, &mut list, frames, |s, f| {
                s.transform_mut(cam)?.rotation = Quat::from_rotation_y(f as f32 * 0.01);
                Ok(())
            })?,
        );
    }
    Ok(())
}

fn many() -> Res {
    println!("-- extract_many (one OS thread per view per call) against a loop, paired");
    for n in [100usize, 1000, 10_000, 100_000] {
        let mut r = Rng(3);
        let (mut s, cam, _) = scene(n, &mut r)?;
        s.update_world();
        let mut a: Vec<RenderList> = (0..4).map(|_| RenderList::new()).collect();
        let mut b: Vec<RenderList> = (0..4).map(|_| RenderList::new()).collect();
        let (mut many, mut serial) = (Vec::with_capacity(201), Vec::with_capacity(201));
        for f in 0..205 {
            let t = Instant::now();
            let mut views: Vec<_> = a.iter_mut().map(|l| (l, cam, 1280, 720)).collect();
            RenderList::extract_many(&s, &mut views)?;
            if f > 3 {
                many.push(us(t));
            }
            let t = Instant::now();
            for l in &mut b {
                l.extract(&s, cam, 1280, 720)?;
            }
            if f > 3 {
                serial.push(us(t));
            }
        }
        let ([a0, a1, a2], [b0, b1, b2]) = (quantiles(&mut many), quantiles(&mut serial));
        println!(
            "{n:>7} objects x 4 views: extract_many {a1:.1} us ({a0:.1}-{a2:.1}) | serial {b1:.1} us ({b0:.1}-{b2:.1}) | {:.2}x",
            b1 / a1
        );
    }
    Ok(())
}

/// F2 residue: the 80-byte copy per visible instance, on by default.
fn copy() -> Res {
    println!(
        "-- RenderList::skip_cpu_instances false (default of Renderer::render) against true, paired, camera moves"
    );
    for n in [10_000usize, 100_000] {
        let mut r = Rng(5);
        let (mut s, cam, _) = scene(n, &mut r)?;
        // Everything in view.
        s.transform_mut(cam)?.position = Vec3::Z * 400.;
        let mut lists = [
            RenderList::new(),
            RenderList::new().with_skip_cpu_instances(true),
        ];
        let mut t: [Vec<f64>; 2] = [Vec::with_capacity(101), Vec::with_capacity(101)];
        for f in 0..105 {
            s.transform_mut(cam)?.position.x = f as f32 * 0.01;
            s.update_world();
            for (l, t) in lists.iter_mut().zip(&mut t) {
                let at = Instant::now();
                l.extract(&s, cam, 1920, 1080)?;
                if f > 3 {
                    t.push(us(at));
                }
            }
        }
        let (a, b) = (quantiles(&mut t[0]), quantiles(&mut t[1]));
        println!(
            "{n} objects, {} visible: copy {:.1} us ({:.1}-{:.1}) | skip {:.1} us ({:.1}-{:.1})",
            lists[1].objects.len(),
            a[1],
            a[0],
            a[2],
            b[1],
            b[0],
            b[2]
        );
    }
    Ok(())
}

/// `stats.spheres_visible`: every sphere of a batch of at most 4096 is tested on the CPU for a counter.
fn cloud_stats() -> Res {
    println!("-- extraction of sphere clouds, camera moves; one template per object");
    let mut r = Rng(8);
    for (objects, spheres) in [(250usize, 4096usize), (250, 4097), (1000, 1024), (4000, 64)] {
        for identity in [true, false] {
            let mut s = Scene::new();
            let cam = s
                .add("cam")
                .at(0., 0., 30.)
                .with(Camera::perspective(60., 0.1, 500.))
                .id();
            for i in 0..objects {
                let mut list = Vec::with_capacity(spheres);
                for _ in 0..spheres {
                    list.push(CloudSphere::new(
                        Vec3::new(r.range(-9., 9.), r.range(-9., 9.), r.range(-9., 9.)),
                        0.1,
                        Material::from(Vec3::ONE),
                    ));
                }
                let b = s.add("c").with(SphereCloud::from_spheres(list));
                if !identity {
                    b.at(i as f32 * 1e-3 + 0.01, 0., 0.);
                }
            }
            let mut list = RenderList::new();
            let l = measure(&mut s, cam, &mut list, 41, |s, f| {
                s.transform_mut(cam)?.position.x = f as f32 * 0.01;
                Ok(())
            })?;
            let name = format!(
                "{objects} clouds x {spheres} spheres, {}",
                if identity { "at the origin" } else { "placed" }
            );
            show(&name, objects * spheres, l);
        }
    }
    Ok(())
}

fn main() -> Res {
    println!("load {}", audit_core::load());
    match std::env::args().nth(1).as_deref() {
        Some("scaling") => scaling()?,
        Some("instanced") => instanced()?,
        Some("many") => many()?,
        Some("clouds") => cloud_stats()?,
        Some("copy") => copy()?,
        _ => println!("scaling | instanced | many"),
    }
    println!("load {}", audit_core::load());
    Ok(())
}
