//! Other places that walk everything after one small change: collider tree, full particle pool, material ids.
use audit_core::{Res, Rng, load, quantiles, us};
use std::{hint::black_box, time::Instant};
use vela::{
    particles::{Pool, Source},
    physics::{
        Aabb, Shape,
        broadphase::{Collider, SpatialWorld},
    },
    prelude::*,
    view::InstanceTable,
};

fn sample(n: usize, mut f: impl FnMut() -> Res) -> Res<[f64; 3]> {
    let mut times = Vec::with_capacity(n);
    for i in 0..n + 3 {
        let start = Instant::now();
        f()?;
        if i >= 3 {
            times.push(us(start));
        }
    }
    Ok(quantiles(&mut times))
}
fn show(name: &str, n: usize, [low, mid, high]: [f64; 3]) {
    println!("{name:34} {n:8}: {mid:9.1} us (p10 {low:.1}, p90 {high:.1})");
}

fn main() -> Res {
    println!("load {}", load());
    let mut rng = Rng(7);
    for n in [1_000, 10_000, 100_000] {
        let mut collider = |id: usize| {
            let center = Vec3::new(
                rng.range(-500., 500.),
                rng.range(0., 30.),
                rng.range(-500., 500.),
            );
            Collider::new(
                id as u32,
                Shape::Box(Aabb {
                    center,
                    half: Vec3::splat(0.5),
                }),
            )
        };
        let mut world = SpatialWorld::new((0..n).map(&mut collider).collect());
        let mut next = n;
        show(
            "collider: swap one, rebuild",
            n,
            sample(41, || {
                world.colliders.swap_remove(next % n);
                world.colliders.push(collider(next));
                next += 1;
                world.rebuild();
                black_box(world.nodes.len());
                Ok(())
            })?,
        );
        let source = Source {
            lifetime: [1e9, 1e9],
            ..Default::default()
        };
        let mut pool = Pool::new(n, 1);
        pool.burst(source, n);
        show(
            "particle: one birth, full pool",
            n,
            sample(101, || {
                black_box(pool.burst_ring(source, 1));
                Ok(())
            })?,
        );
        let mut pool = Pool::new(n + 1000, 1);
        pool.burst(source, n);
        show(
            "particle: one birth, room left",
            n,
            sample(101, || {
                black_box(pool.burst_ring(source, 1));
                Ok(())
            })?,
        );
    }
    let cube = Geometry::box_geometry(1., 1., 1.)?;
    for n in [10_000, 100_000, 1_000_000] {
        let mut scene = Scene::new();
        for i in 0..n {
            scene
                .add("n")
                .at(i as f32, 0., 0.)
                .with(Mesh::new(cube.clone(), 0x777777));
        }
        scene.update_world();
        let mut table = InstanceTable::default();
        table.sync(&scene);
        let mut ids = vec![0u32; n];
        // The loop of `write_material_ids`, without the texture table and the queue.
        show(
            "material ids: one mesh edited",
            n,
            sample(41, || {
                for (row, id) in ids.iter_mut().enumerate() {
                    *id = table.kind_of(row).key.material_id.map_or(0, |i| i + 1);
                }
                black_box(&ids);
                Ok(())
            })?,
        );
    }
    Ok(())
}
