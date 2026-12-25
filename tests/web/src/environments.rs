//! Two environments in one frame: every panel is lit by the one it names.
use crate::{DARK, LIT, SIZE, read_back, text};
use vela::{
    gpu::wgpu as w,
    lighting::{
        LightingPipeline,
        gpu_ibl::{Environment, with_probe},
        ibl::Probe,
    },
    prelude::*,
};

const FACE: u32 = 8;
const SAMPLES: u32 = 16;

/// Draws with the pipelines that `pipe` has, and leaves it without an environment.
pub async fn check(
    pipe: &mut LightingPipeline,
    device: &w::Device,
    queue: &w::Queue,
    target: &w::Texture,
) -> Result<String, String> {
    let mut probes = Vec::with_capacity(2);
    for color in [[4., 0., 0.], [0., 0., 4.]] {
        probes.push(Probe::bake(&[color], [1, 1], FACE, SAMPLES).ok_or("no probe")?);
    }
    let layout = with_probe(&probes[0], |data| data.layout).ok_or("no levels")?;
    let mut environment = Environment::new(device, layout, probes.len() as u32).map_err(text)?;
    for (place, probe) in (0..).zip(&probes) {
        with_probe(probe, |data| environment.write(queue, place, data))
            .ok_or("no levels")?
            .map_err(text)?;
    }
    pipe.renderer.install_environment(environment);

    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    let camera = scene
        .add("camera")
        .at(0., 0., 4.)
        .with(Camera::orthographic(4., 0.1, 10.))
        .id();
    let panel = Geometry::plane_geometry(1.5, 2.).map_err(text)?;
    for (x, place) in [(-1., 0), (1., 1)] {
        let mesh = Mesh::new(panel.clone(), Material::default()).with_environment(place);
        scene.add("panel").at(x, 0., 0.).with(mesh);
    }
    let view = target.create_view(&Default::default());
    pipe.render(queue, &mut scene, camera, &view)
        .map_err(text)?;
    let pixels = read_back(device, queue, target).await?;
    let [red, blue] = [16, 48].map(|x| {
        let at = ((SIZE / 2 * SIZE + x) * 4) as usize;
        [pixels[at], pixels[at + 1], pixels[at + 2]]
    });
    let drawn = format!("environments {red:?} and {blue:?}");
    let only = |on: u8, off: [u8; 2]| on > LIT && off.iter().all(|c| *c < DARK);
    if !only(red[0], [red[1], red[2]]) || !only(blue[2], [blue[0], blue[1]]) {
        return Err(format!("wrong pixels: {drawn}"));
    }
    pipe.renderer.set_environment(queue, None);
    Ok(drawn)
}
