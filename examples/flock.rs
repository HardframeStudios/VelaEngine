//! cargo run --release --example flock -- 120
//! Measures simulation + extraction only. The last frame is rasterized separately.
use std::time::{Duration, Instant};
use vela::prelude::*;
struct Wave(f32);
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let frames = std::env::args()
        .nth(1)
        .map(|s| s.parse::<u32>())
        .transpose()?
        .unwrap_or(120)
        .max(1);
    let mut app = App::new();
    let scene = &mut app.world.scene;
    scene.reserve(16385);
    let camera = scene
        .add("lens")
        .at(0., 5., 13.)
        .look_at(Vec3::new(0., 0., 3.))
        .with(Camera::default())
        .id();
    let fine = Geometry::sphere(0.083, 12);
    let coarse = Geometry::sphere(0.083, 5);
    let template = Mesh::new(fine, Vec3::ONE).with_lod(coarse, 0.016);
    for z in -64..64 {
        for x in -64..64 {
            let (x, z) = (x as f32 * 0.19, z as f32 * 0.19);
            let phase = (x * x + z * z).sqrt() * 1.7 + z * 0.6;
            let color = Vec3::new(0.03, 0.22, 0.95)
                .lerp(Vec3::new(1., 0.22, 0.06), 0.5 + 0.5 * (phase * 0.35).cos());
            let mut mesh = template.clone();
            mesh.material.color = color;
            scene.add("").at(x, 0., z).with(mesh).with(Wave(phase));
        }
    }
    app.add_system(Stage::Update, |w| {
        let time = w.time.elapsed().as_secs_f32();
        w.scene
            .animate::<Wave>(|_, t, wave| t.position.y = 0.55 * (wave.0 - time * 2.).sin());
    });
    let mut list = RenderList::new();
    let dt = Duration::from_secs_f64(1. / 60.);
    for _ in 0..8 {
        app.step(dt);
        list.extract(&app.world.scene, camera, 960, 540)?;
    }
    let start = Instant::now();
    for _ in 0..frames {
        app.step(dt);
        list.extract(&app.world.scene, camera, 960, 540)?;
    }
    println!(
        "{:?}/frame over {frames} frames, {:?}, {} batches",
        start.elapsed() / frames,
        list.stats(),
        list.batches().len()
    );
    #[cfg(feature = "software")]
    {
        let mut canvas = Canvas::new(960, 540);
        canvas.render(&list, Light::default(), Vec3::new(0.004, 0.01, 0.025));
        canvas.write_ppm(std::fs::File::create("flock.ppm")?)?;
    }
    Ok(())
}
