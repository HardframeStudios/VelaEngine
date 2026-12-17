//! SAFE code only: every probe reaches undefined behaviour through public, non-unsafe API.
//! Run under Miri (`cargo +nightly miri run --bin sound -- raybox`) or natively.
#![forbid(unsafe_code)]
use audit_core::Res;
use std::sync::Arc;
use vela::{
    clusters::Clusters,
    geometry::{Data, VertexAttributes},
    prelude::*,
    simd::Boxes,
    three::Raycaster,
    view::pick::ray_boxes_x4,
    workers,
};

/// `ray_boxes_x4` is a safe fn whose bound is only in the doc comment.
fn raybox() {
    let s = vec![1.0f32; 4];
    let boxes = Boxes {
        cx: &s,
        cy: &s,
        cz: &s,
        hx: &s,
        hy: &s,
        hz: &s,
    };
    let m = ray_boxes_x4(Vec3::ZERO, [1.; 3], 1., boxes, 4);
    println!("raybox: read floats 4..8 of six 4-float slices, mask {m}");
}

/// A `Geometry` whose public cluster table has more ranges than boxes: the safe
/// indexing paths would panic, the SIMD path reads out of bounds.
fn geometry() -> Res {
    let g = Geometry::box_geometry(1., 1., 1.)?;
    let clusters = Clusters {
        ranges: vec![[0, 36]; 8],
        ..Default::default()
    };
    let g = Geometry(Arc::new(Data {
        vertices: g.0.vertices.clone(),
        indices: g.0.indices.clone(),
        bounds: g.bounds(),
        attributes: VertexAttributes::default(),
        clusters: Some(clusters),
    }));
    let mut scene = Scene::new();
    scene.add("m").with(Mesh::new(g, 0xffffff_u32));
    scene.update_world();
    let ray = Raycaster::new(Vec3::new(0.1, 0.2, 5.), Vec3::new(0.01, 0.02, -1.));
    println!("geometry: hits {}", ray.intersect_scene(&scene).len());
    Ok(())
}

fn job(data: *const (), _wid: usize) {
    println!("helper runs a forged job, data {data:p}");
}
/// The pool state is public: a forged `PoolJob` makes a helper dereference null.
fn pooljob() {
    workers::parallel_workers(2, |_| {});
    let pool = workers::global_pool();
    let closure = |_w: usize| {};
    // The generic trampoline of a capturing closure, with a null `data`.
    let captured = [7u64; 4];
    let body = move |w: usize| println!("forged body {w} sees {captured:?}");
    closure(0);
    let invoke = trampoline(&body);
    {
        let mut st = workers::lock_state(&pool.shared);
        st.job = workers::PoolJob {
            invoke,
            data: std::ptr::null(),
            workers: 2,
            next: 1,
            running: 0,
            helped: 0,
        };
    }
    let _ = job;
    pool.shared.cvar_start[0].notify_one();
    std::thread::sleep(std::time::Duration::from_millis(300));
    println!("pooljob: survived");
}
fn trampoline<F: Fn(usize) + Sync>(_: &F) -> unsafe fn(*const (), usize) {
    workers::invoke_job::<F>
}

fn main() -> Res {
    match std::env::args().nth(1).as_deref() {
        Some("raybox") => raybox(),
        Some("geometry") => geometry()?,
        Some("pooljob") => pooljob(),
        _ => println!("raybox | geometry | pooljob"),
    }
    Ok(())
}
