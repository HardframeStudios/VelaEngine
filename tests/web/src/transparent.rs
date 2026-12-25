//! A puddle that lets the dark floor through and mirrors a red lamp behind it: transparent
//! surfaces with reflections of the screen bind the most textures next to the baked light.
use crate::{Checked, FRAME_GAP_MS, FRAMES, SIZE, read_back, sleep, text};
use vela::{
    gpu::wgpu as w,
    lighting::{LightingPipeline, STAGE_HDR, STAGE_SSR},
    prelude::*,
    texture::{AlphaMode, MaterialTable, PbrMaterial, Texture, TextureLayout},
};

/// How much redder the reflection has to make the puddle.
const SEEN: u8 = 40;

pub async fn check(
    device: &w::Device,
    queue: &w::Queue,
    target: &w::Texture,
) -> Checked<[[u8; 3]; 2]> {
    let view = target.create_view(&Default::default());
    let mut pipe = LightingPipeline::new(device, queue, target.format(), SIZE, SIZE, 64);
    let layout = TextureLayout {
        size: w::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        format: w::TextureFormat::Rgba8UnormSrgb,
        mip_count: 1,
    };
    let white = Texture::upload(device, queue, layout, &[&[255; 4]]).map_err(text)?;
    let puddle = PbrMaterial {
        base_map: Some(0),
        alpha: AlphaMode::Blend,
        opacity: 0.75,
        ..Default::default()
    };
    pipe.set_materials(MaterialTable::new(white, [puddle]))
        .map_err(text)?;
    pipe.settings.stages = STAGE_HDR | STAGE_SSR;
    pipe.settings.ssr.max_roughness = 0.25;

    let mut scene = Scene::new();
    let camera = scene
        .add("camera")
        .with(Camera::perspective(60., 0.1, 100.))
        .id();
    let slab = Geometry::box_geometry(12., 0.2, 12.).map_err(text)?;
    scene
        .add("floor")
        .at(0., -1.35, -5.)
        .with(Mesh::new(slab.clone(), Material::from(Vec3::splat(0.05))));
    scene
        .add("puddle")
        .at(0., -1.1, -5.)
        .with(Mesh::new(slab, Material::metal(Vec3::ONE, 0.04)).with_material_id(0));
    let lamp = Geometry::box_geometry(4., 3., 0.2).map_err(text)?;
    scene
        .add("lamp")
        .at(0., 0.5, -8.)
        .with(Mesh::new(lamp, Material::glow(Vec3::X * 6.)));

    pipe.frame_pipelines(&scene).compile().await;
    let mut seen = [[0; 3]; 2];
    for (mirrors, seen) in [true, false].into_iter().zip(&mut seen) {
        pipe.settings.set_stage(STAGE_SSR, mirrors);
        for _ in 0..FRAMES {
            pipe.render(queue, &mut scene, camera, &view)
                .map_err(text)?;
            sleep(FRAME_GAP_MS).await?;
        }
        let picture = read_back(device, queue, target).await?;
        let at = (SIZE * 3 / 4 * SIZE + SIZE / 2) as usize * 4;
        *seen = [picture[at], picture[at + 1], picture[at + 2]];
    }
    let [with, without] = seen;
    if with[0] < without[0].saturating_add(SEEN) || with[0] < with[1].saturating_add(SEEN) {
        return Err(format!(
            "the puddle does not mirror the lamp: {with:?} with SSR, {without:?} without"
        ));
    }
    Ok(seen)
}
