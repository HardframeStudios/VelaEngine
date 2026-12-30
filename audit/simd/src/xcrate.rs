//! Cross-crate call cost of small per-node engine functions used in example frame loops
//! (`garden_sim/world.rs::step_world` calls `Scene::transform_mut` per swaying part).
//! Compare: default release (no LTO, no `#[inline]`) vs `CARGO_PROFILE_RELEASE_LTO=fat`.
use crate::bench;
use glam::{Quat, Vec3};
use std::error::Error;
use vela::scene::Scene;

pub fn run() -> Result<(), Box<dyn Error>> {
    println!("\n== cross-crate per-node calls (16,384 nodes) ==");
    let mut scene = Scene::new();
    let n = 16_384usize;
    let mut ids = Vec::with_capacity(n);
    for i in 0..n {
        ids.push(scene.add(format!("n{i}")).at(i as f32, 0.0, 0.0).id());
    }
    scene.update_world();
    let mut t = 0.0f32;
    let tm = bench(20, 61, 4, || {
        t += 0.01;
        let q = Quat::from_rotation_z(t);
        let mut ok = 0u32;
        for &id in &ids {
            if let Ok(tr) = scene.transform_mut(id) {
                tr.rotation = q;
                ok += 1;
            }
        }
        ok
    });
    scene.update_world();
    let wm = bench(20, 61, 4, || {
        let mut acc = Vec3::ZERO;
        for &id in &ids {
            if let Some(m) = scene.world_matrix(id) {
                acc += Vec3::from(m.translation);
            }
        }
        acc
    });
    println!(
        "  transform_mut x{n}: {tm}  ({:.2} ns/call)\n  world_matrix  x{n}: {wm}  ({:.2} ns/call)",
        tm.med / n as f64,
        wm.med / n as f64
    );
    Ok(())
}
