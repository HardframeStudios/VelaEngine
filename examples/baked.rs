//! cargo run --release --example baked --features asset,showcase,texture-bc5,texture-bc6h,texture-bc7 -- model.vela preview.png
//! Read, upload, draw, and save a DevTools capture. A standalone texture or
//! environment is previewed on a sphere instead of requiring a second file.
#[path = "shader_lab/readback.rs"]
pub mod readback;
use anyhow::{Context, Result};
use vela::{
    asset::Asset,
    devtools,
    gpu::{self, wgpu as w},
    lighting::LightingPipeline,
    prelude::*,
};

pub fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args.next().context("expected a .vela file")?;
    let output = args.next().unwrap_or_else(|| "preview.png".into());
    let bytes = std::fs::read(path)?;
    let asset = Asset::read(&bytes)?;
    let mut scene = Scene::new();
    asset.instantiate(&mut scene)?;
    if scene.iter::<Mesh>().next().is_none() {
        let mesh = Mesh::new(
            Geometry::sphere_geometry(1., 96, 48)?,
            Material::metal(Vec3::ONE, 0.3),
        );
        scene.add("preview").with(mesh.with_material_id(0));
    }
    scene.update_world();
    let bounds = scene
        .iter::<Mesh>()
        .filter_map(|(id, m)| Some(m.bounds.transformed(scene.world_matrix(id)?)))
        .reduce(Bounds::union)
        .context("no geometry")?;
    let r = bounds.half_size.length().max(0.001);
    let [x, y, z] = (bounds.center + Vec3::new(0.5, 0.35, 2.85) * r).to_array();
    let camera = scene
        .add("camera")
        .at(x, y, z)
        .look_at(bounds.center)
        .with(Camera::perspective(45., 0.01 * r, 10. * r))
        .id();
    scene
        .add("key")
        .at(x + r, y + 2. * r, z)
        .with(DirectionalLight::new(Vec3::ONE, 3.).with_target(bounds.center));
    let adapter = pollster::block_on(w::Instance::default().request_adapter(&Default::default()))?;
    let (device, queue) = pollster::block_on(gpu::request_device(&adapter))?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let (width, height) = (960, 720);
    let target = device.create_texture(&w::TextureDescriptor {
        label: Some("baked preview"),
        size: w::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        format,
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let mut pipe = LightingPipeline::new(&device, &queue, format, width, height, 512);
    if !asset.materials.is_empty() {
        pipe.set_materials(asset.upload_materials(&device, &queue)?)?;
    }
    asset.upload_environment(&mut pipe.renderer, &queue)?;
    pipe.render(
        &queue,
        &mut scene,
        camera,
        &target.create_view(&Default::default()),
    )?;
    let mut frame =
        devtools::Probe::default().capture_scene(&scene, Time::default(), camera, &pipe.list)?;
    let mut rgba = Vec::with_capacity((width * height * 4) as usize);
    readback::read_texture_rgba(&device, &queue, &target, &mut rgba)?;
    let rgb = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| [p[0], p[1], p[2]])
        .collect();
    frame.pixels(devtools::Image::new(width, height, rgb)?);
    std::fs::write(
        &output,
        frame.image.as_ref().context("missing capture")?.encode()?,
    )?;
    let triangles: usize = frame
        .batches
        .iter()
        .map(|b| b.triangles * b.count as usize)
        .sum();
    println!(
        "{triangles} triangles, {} batches, {} instance bytes uploaded -> {output}",
        frame.sample.draws, pipe.uploaded_bytes
    );
    Ok(())
}
