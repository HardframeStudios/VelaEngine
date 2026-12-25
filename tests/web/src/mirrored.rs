//! A map that mirrors: its pipelines have a constant, which the browser compiles in like the rest.
use crate::{Checked, SIZE, read_back, text};
use vela::{
    gpu::wgpu as w,
    lighting::{LightingPipeline, STAGE_HDR},
    prelude::*,
    texture::{MaterialTable, PbrMaterial, Texture, TextureLayout, Wrap},
};

/// A wall shows a red and a blue texel and the copy after them. Returns that copy.
pub async fn check(
    device: &w::Device,
    queue: &w::Queue,
    target: &w::Texture,
) -> Checked<[[u8; 3]; 2]> {
    let view = target.create_view(&Default::default());
    let mut pipe = LightingPipeline::new(device, queue, target.format(), SIZE, SIZE, 64);
    pipe.settings.stages = STAGE_HDR;
    let layout = TextureLayout {
        size: w::Extent3d {
            width: 2,
            height: 1,
            depth_or_array_layers: 1,
        },
        format: w::TextureFormat::Rgba8UnormSrgb,
        mip_count: 1,
    };
    let texels = [255, 0, 0, 255, 0, 0, 255, 255];
    let maps = Texture::upload(device, queue, layout, &[&texels]).map_err(text)?;
    let tile = PbrMaterial {
        emissive_map: Some(0),
        ..Default::default()
    };
    let mut table = MaterialTable::new(maps.clone(), [tile.with_wrap(Wrap::Mirror, Wrap::Mirror)]);
    table.emissive = Some(maps);
    pipe.set_materials(table).map_err(text)?;

    let mut scene = Scene::new();
    let camera = scene
        .add("camera")
        .at(0., 0., 4.)
        .with(Camera::orthographic(2., 0.1, 10.))
        .id();
    let uvs = vec![[0., 0.], [2., 0.], [2., 1.], [0., 1.]];
    let wall = Geometry::plane_geometry(2., 2.)
        .and_then(|wall| wall.with_uvs(uvs))
        .map_err(text)?;
    scene
        .add("wall")
        .with(Mesh::new(wall, Material::glow(Vec3::ONE)).with_material_id(0));

    pipe.frame_pipelines(&scene).compile().await;
    pipe.render(queue, &mut scene, camera, &view)
        .map_err(text)?;
    let picture = read_back(device, queue, target).await?;
    let copy = [5, 7].map(|eighth| {
        let at = (SIZE / 2 * SIZE + SIZE * eighth / 8) as usize * 4;
        [picture[at], picture[at + 1], picture[at + 2]]
    });
    let [near, far] = copy;
    if near[2] <= near[0].saturating_mul(2) || far[0] <= far[2].saturating_mul(2) {
        return Err(format!("the copy is not mirrored: {copy:?}"));
    }
    Ok(copy)
}
