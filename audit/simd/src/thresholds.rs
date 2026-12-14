//! Break-even of every size-gated thread split that runs at frame time:
//! `InstanceTable::rebuild` (threads from `PARALLEL_ROWS` = 32,768 rows) and the
//! software sphere-cloud raster (threads whenever a cloud is visible).
use crate::{Rng, bench};
use glam::Vec3;
use std::error::Error;
use vela::cloud::{Sphere, SphereCloud};
use vela::geometry::{Geometry, Mesh};
use vela::scene::Scene;
use vela::software::Canvas;
use vela::view::{Camera, InstanceTable, Light, RenderList};

fn table_rebuild() -> Result<(), Box<dyn Error>> {
    println!(
        "\n== InstanceTable::rebuild (threads from 32,768 rows) vs the same rows on one thread =="
    );
    let geometry = Geometry::box_geometry(1.0, 1.0, 1.0)?;
    let mut rng = Rng(0x7AB1);
    for k in 12..=19 {
        let n = 1usize << k;
        let mut scene = Scene::new();
        for i in 0..n {
            scene
                .add(format!("m{i}"))
                .at(
                    rng.range(-400.0, 400.0),
                    rng.range(0.0, 20.0),
                    rng.range(-400.0, 400.0),
                )
                .with(Mesh::new(geometry.clone(), 0x80_80_80));
        }
        scene.update_world();
        let Some(meshes) = scene.components.get::<Mesh>() else {
            continue;
        };
        let (worlds, inherited) = (&scene.graph.worlds, &scene.graph.inherited);
        let rows: Vec<u32> = (0..meshes.ids.len() as u32).collect();
        let mut table = InstanceTable::with_capacity(n);
        let reps = ((1 << 18) / n).max(1);
        let par = bench(3, 31, reps, || table.rebuild(meshes, worlds, inherited));
        let one = bench(3, 31, reps, || {
            table.refresh_rows(meshes, &rows, worlds, inherited)
        });
        println!(
            "  rows {n:>7}: rebuild {:>10.0} ns (p10 {:>9.0} p90 {:>9.0}) | 1 thread {:>10.0} (p10 {:>9.0} p90 {:>9.0}) | x{:.2}{}",
            par.med,
            par.p10,
            par.p90,
            one.med,
            one.p10,
            one.p90,
            one.med / par.med,
            if n >= vela::view::table::PARALLEL_ROWS {
                "  [threaded]"
            } else {
                ""
            }
        );
    }
    Ok(())
}

fn cloud_raster() -> Result<(), Box<dyn Error>> {
    println!(
        "\n== software cloud raster 1280x720: CloudScratch.threads = 1 / 8 / 0 (auto = all CPUs) =="
    );
    let mut rng = Rng(0xC10D);
    let (w, h) = (1280u32, 720u32);
    for k in [0u32, 4, 8, 10, 12, 14, 16, 18] {
        let n = 1usize << k;
        let mut spheres = Vec::with_capacity(n);
        for _ in 0..n {
            spheres.push(Sphere::new(
                Vec3::new(
                    rng.range(-6.0, 6.0),
                    rng.range(-3.5, 3.5),
                    rng.range(-6.0, 2.0),
                ),
                rng.range(0.01, 0.08),
                Vec3::new(rng.unit(), rng.unit(), rng.unit()),
            ));
        }
        let mut scene = Scene::new();
        let camera = scene
            .add("cam")
            .at(0.0, 0.0, 9.0)
            .with(Camera::perspective(60.0, 0.1, 100.0))
            .id();
        scene.add("cloud").with(SphereCloud::from_spheres(spheres));
        let mut list = RenderList::new();
        list.capture(&mut scene, camera, w, h)?;
        let mut canvas = Canvas::new(w, h)?;
        let mut row = String::with_capacity(160);
        let mut t = [0f64; 3];
        for (slot, threads) in [1usize, 8, 0].into_iter().enumerate() {
            canvas.cloud_scratch.threads = threads;
            let s = bench(3, 31, 1, || {
                canvas.render_list(&list, Light::default(), Vec3::ZERO)
            });
            t[slot] = s.med;
            row.push_str(&format!(
                " threads={threads}: {:>9.0} ns (p10 {:>9.0} p90 {:>9.0}) |",
                s.med, s.p10, s.p90
            ));
        }
        println!("  spheres {n:>6}:{row} auto/1 = {:.2}", t[0] / t[2]);
    }
    Ok(())
}

pub fn run() -> Result<(), Box<dyn Error>> {
    table_rebuild()?;
    cloud_raster()
}
