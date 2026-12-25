//! A frame with a post chain, glass and a HUD, drawn after nothing but what they ask for
//! was compiled.
use crate::{Checked, FRAME_GAP_MS, FRAMES, LIT, SIZE, read_back, sleep, text};
use vela::{
    gpu::wgpu as w, hud::Hud, lighting::LightingPipeline, optics::Dielectric, post::PostSettings,
    prelude::*,
};

/// Least change of a channel that glass has to make to what is behind it.
const SEEN: u8 = 8;

pub async fn check(device: &w::Device, queue: &w::Queue, target: &w::Texture) -> Checked<()> {
    let view = target.create_view(&Default::default());
    let mut pipe = LightingPipeline::new(device, queue, target.format(), SIZE, SIZE, 64);
    pipe.enable_post(PostSettings::default());
    let mut hud = Hud::with_depth_format(device, target.format(), None);

    let mut scene = Scene::new();
    let camera = scene
        .add("camera")
        .at(0., 0., 4.)
        .with(Camera::orthographic(4., 0.1, 10.))
        .id();
    let panel = Geometry::plane_geometry(4., 4.).map_err(text)?;
    scene
        .add("panel")
        .with(Mesh::new(panel, Material::glow(Vec3::splat(0.5))));
    let glass = Dielectric::default().attenuate(Vec3::new(0.1, 0.1, 1.), 1.);
    let lens = scene.add("lens").at(0., 0., 1.5).with(glass).id();

    let mut set = pipe.frame_pipelines(&scene);
    set.append(hud.pipelines());
    set.compile().await;

    let mut pictures = Vec::with_capacity(2);
    for shown in [true, false] {
        scene.set_visible(lens, shown).map_err(text)?;
        for _ in 0..FRAMES {
            hud.begin(SIZE, SIZE);
            hud.rect([0., 0., 8., 8.], [255; 4]);
            pipe.render_with(queue, &mut scene, camera, &view, |encoder| {
                hud.render_overlay(encoder, device, queue, &view);
            })
            .map_err(text)?;
            sleep(FRAME_GAP_MS).await?;
        }
        pictures.push(read_back(device, queue, target).await?);
    }
    let pixel = |picture: &[u8], x: u32, y: u32| {
        let at = (y * SIZE + x) as usize * 4;
        [picture[at], picture[at + 1], picture[at + 2]]
    };
    let [with, without] = [0, 1].map(|i| pixel(&pictures[i], SIZE / 2, SIZE / 2));
    let corner = pixel(&pictures[0], 4, 4);
    if with[0].abs_diff(without[0]) < SEEN {
        return Err(format!("no glass: {with:?} with it, {without:?} without"));
    }
    if corner.iter().any(|&channel| channel < LIT) {
        return Err(format!("no HUD: {corner:?} in its corner"));
    }
    Ok(())
}
