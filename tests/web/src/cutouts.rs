//! Where there are cutouts, the first frame compiles only their shader and draws everything with
//! it; the one for solid surfaces comes while frames go on, and the picture stays.
use crate::{Checked, FRAME_GAP_MS, SIZE, read_back, sleep, text};
use vela::{
    gpu::wgpu as w,
    lighting::{LightingPipeline, STAGE_CSM, STAGE_HDR},
    prelude::*,
    texture::{AlphaMode, MaterialTable, PbrMaterial, Texture, TextureLayout},
};

/// Frames to wait for the browser's compiler.
const PATIENCE: u32 = 2_000;

/// A solid ball in clusters and a whole masked box under the sun. Returns after how many frames
/// they had shaders of their own.
pub async fn check(device: &w::Device, queue: &w::Queue, target: &w::Texture) -> Checked<u32> {
    let view = target.create_view(&Default::default());
    let mut pipe = LightingPipeline::new(device, queue, target.format(), SIZE, SIZE, 64);
    pipe.settings.stages = STAGE_HDR | STAGE_CSM;
    pipe.settings.split_cutouts = true;
    let layout = TextureLayout {
        size: w::Extent3d::default(),
        format: w::TextureFormat::Rgba8UnormSrgb,
        mip_count: 1,
    };
    let white = Texture::upload(device, queue, layout, &[&[255; 4]]).map_err(text)?;
    let masked = PbrMaterial {
        alpha: AlphaMode::Mask(0.5),
        ..Default::default()
    };
    let table = MaterialTable::new(white, [PbrMaterial::default(), masked]);
    pipe.set_materials(table).map_err(text)?;

    let mut scene = Scene::new();
    let camera = scene
        .add("camera")
        .at(0., 0., 5.)
        .with(Camera::perspective(50., 0.1, 50.))
        .id();
    scene
        .add("sun")
        .at(2., 3., 4.)
        .with(DirectionalLight::new(Vec3::ONE, 3.));
    let ball = Geometry::sphere_geometry(1., 32, 16)
        .and_then(|ball| ball.clustered(32))
        .map_err(text)?;
    scene
        .add("ball")
        .at(-0.8, 0., 0.)
        .with(Mesh::new(ball, Vec3::ONE).with_material_id(0));
    let block = Geometry::box_geometry(1., 1., 1.).map_err(text)?;
    scene
        .add("box")
        .at(1., 0., 0.)
        .with(Mesh::new(block, Vec3::ONE).with_material_id(1));

    pipe.frame_pipelines(&scene).compile().await;
    pipe.render(queue, &mut scene, camera, &view)
        .map_err(text)?;
    if pipe.splits_cutouts || pipe.splits_shadow_cutouts {
        return Err("the first frame waited for the shaders of solid surfaces".into());
    }
    let first = read_back(device, queue, target).await?;
    let mut frames = 1;
    while !(pipe.splits_cutouts && pipe.splits_shadow_cutouts) {
        if frames == PATIENCE {
            return Err("the shaders of solid surfaces never came".into());
        }
        sleep(FRAME_GAP_MS).await?;
        pipe.render(queue, &mut scene, camera, &view)
            .map_err(text)?;
        frames += 1;
    }
    let split = read_back(device, queue, target).await?;
    let off = first.iter().zip(&split).filter(|(a, b)| a != b).count();
    if off != 0 || first.iter().all(|byte| *byte == first[0]) {
        return Err(format!("{off} values changed with the shaders"));
    }
    Ok(frames)
}
