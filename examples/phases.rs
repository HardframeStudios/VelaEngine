//! cargo run --release --example phases -- 2000 64
//! Hot-path benchmark: median nanoseconds per object for each frame phase of a
//! grid of `(2·side)²` animated LOD spheres, plus one random component read.
//! Run it before and after touching the scene graph, columns or extraction.
use std::time::{Duration, Instant};
use vela::prelude::*;

struct Wave(f32);

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let frames: usize = args.next().map(|s| s.parse()).transpose()?.unwrap_or(2000);
    let side: i32 = args.next().map(|s| s.parse()).transpose()?.unwrap_or(64);
    if frames == 0 || side <= 0 {
        anyhow::bail!("usage: phases [FRAMES > 0] [SIDE > 0]");
    }
    let mut scene = Scene::new();
    let camera = scene
        .add("lens")
        .at(0., 5., 13.)
        .look_at(Vec3::new(0., 0., 3.))
        .with(Camera::default())
        .id();
    let template = Mesh::new(Geometry::sphere(0.083, 12)?, Vec3::ONE)
        .with_lod(Geometry::sphere(0.083, 5)?, 0.016)?;
    let mut ids = Vec::new();
    for z in -side..side {
        for x in -side..side {
            let (x, z) = (x as f32 * 0.19, z as f32 * 0.19);
            let phase = (x * x + z * z).sqrt() * 1.7 + z * 0.6;
            ids.push(
                scene
                    .add("")
                    .at(x, 0., z)
                    .with(template.clone())
                    .with(Wave(phase))
                    .id(),
            );
        }
    }
    let mut list = RenderList::new();
    let mut samples: [Vec<Duration>; 4] = Default::default();
    let mut checksum = 0f32;
    const WARM_UP: usize = 50;
    for frame in 0..frames + WARM_UP {
        let time = frame as f32 / 60.;
        let start = Instant::now();
        scene.animate::<Wave>(|_, t, wave| t.position.y = 0.55 * (wave.0 - time * 2.).sin());
        let animated = Instant::now();
        scene.update_world();
        let synced = Instant::now();
        list.extract(&scene, camera, 960, 540)?;
        let extracted = Instant::now();
        for &id in &ids {
            checksum += scene
                .get::<Wave>(std::hint::black_box(id))
                .map_or(0., |w| w.0);
        }
        let read = Instant::now();
        if frame >= WARM_UP {
            let stamps = [start, animated, synced, extracted, read];
            for (phase, pair) in samples.iter_mut().zip(stamps.windows(2)) {
                phase.push(pair[1] - pair[0]);
            }
        }
    }
    let per_object = |phase: &mut Vec<Duration>| {
        phase.sort_unstable();
        phase[phase.len() / 2].as_nanos() as f64 / ids.len() as f64
    };
    let [animate, sync, extract, get] = samples.each_mut().map(per_object);
    println!(
        "{} objects, median of {frames} frames, ns/object: animate {animate:.1} | \
         update_world {sync:.1} | extract {extract:.1} | get {get:.1}",
        ids.len()
    );
    println!(
        "{:?}, {} batches (checksum {checksum:e})",
        list.stats(),
        list.batches().len()
    );
    Ok(())
}
