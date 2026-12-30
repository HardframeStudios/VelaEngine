//! cargo run --release --example baked --features asset,showcase,texture-bc5,texture-bc6h,texture-bc7 -- model.vela preview.png
//! Add `resource-streaming` and optionally pass `UPLOAD_BYTES TEXTURE_BYTES`
//! after the output path to preview progressive uploads under pressure.
//! Read, upload, draw, and save a DevTools capture. A standalone texture or
//! environment is previewed on a sphere instead of requiring a second file.
use anyhow::{Context, Result};
use vela::{
    devtools,
    gpu::{self, wgpu as w},
    lighting::LightingPipeline,
    prelude::*,
};

pub fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args.next().context("expected a .vela file")?;
    let output = args.next().unwrap_or_else(|| "preview.png".into());
    #[cfg(feature = "resource-streaming")]
    let handle = vela::asset::loader::AssetLoader {
        metadata_budget: Some(512 << 20),
        ..Default::default()
    }
    .request(path)?;
    #[cfg(not(feature = "resource-streaming"))]
    let bytes = std::fs::read(path)?;
    #[cfg(not(feature = "resource-streaming"))]
    let asset = vela::asset::Asset::read(&bytes)?;
    let adapter = pollster::block_on(gpu::request_adapter(
        &w::Instance::default(),
        &Default::default(),
    ))?;
    let (device, queue) = pollster::block_on(gpu::request_device(&adapter))?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    // Only this one-shot capture waits after GPU setup. Interactive frames
    // poll handle.get() and continue rendering their current scene.
    #[cfg(feature = "resource-streaming")]
    let asset = handle.wait().as_ref().map_err(|e| anyhow::anyhow!("{e}"))?;
    let (width, height) = (960, 720);
    #[cfg(feature = "asset-scene")]
    let height = asset
        .components
        .iter()
        .find(|c| c.is_active())
        .or_else(|| {
            asset
                .components
                .iter()
                .find(|c| c.kind_code() == vela::asset::components::CAMERA)
        })
        .map_or(height, |c| {
            (width as f32 / c.aspect).round().clamp(1., 4096.) as u32
        });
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
    #[cfg(not(feature = "pipeline-cache"))]
    let mut pipe = LightingPipeline::new(&device, &queue, format, width, height, 512);
    #[cfg(feature = "pipeline-cache")]
    let mut pipe = gpu::PipelineLibrary::new(&device).scope(|| {
        let mut pipe = LightingPipeline::new(&device, &queue, format, width, height, 512);
        pipe.prewarm(false);
        pipe
    });
    #[cfg(feature = "resource-streaming")]
    let mut manager = {
        use vela::asset::residency::{ResidencyManager, ResourceBudget};
        let mut budget = ResourceBudget::default();
        if let Some(upload) = args.next() {
            budget.upload_bytes_per_frame = upload.parse()?;
            anyhow::ensure!(
                budget.upload_bytes_per_frame >= 16,
                "need at least one compressed block per frame"
            );
        }
        if let Some(textures) = args.next() {
            budget.texture_bytes = textures.parse()?;
        }
        ResidencyManager::new(&device, &queue, budget)
    };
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
    let imported = scene.iter::<Camera>().next().map(|(id, _)| id);
    let camera = imported.unwrap_or_else(|| {
        scene
            .add("camera")
            .at(x, y, z)
            .look_at(bounds.center)
            .with(Camera::perspective(45., 0.01 * r, 10. * r))
            .id()
    });
    if scene.iter::<DirectionalLight>().next().is_none()
        && scene.iter::<PointLight>().next().is_none()
        && scene.iter::<SpotLight>().next().is_none()
        && scene.iter::<RectAreaLight>().next().is_none()
    {
        scene
            .add("key")
            .at(x + r, y + 2. * r, z)
            .with(DirectionalLight::new(Vec3::ONE, 3.).with_target(bounds.center));
    }
    #[cfg(not(feature = "resource-streaming"))]
    {
        if !asset.materials.is_empty() {
            let mut materials = asset.upload_materials(&device, &queue)?;
            if imported.is_some() {
                // Preserve texture detail at grazing angles in architectural views.
                materials.base.sampler = device.create_sampler(&w::SamplerDescriptor {
                    address_mode_u: w::AddressMode::Repeat,
                    address_mode_v: w::AddressMode::Repeat,
                    mag_filter: w::FilterMode::Linear,
                    min_filter: w::FilterMode::Linear,
                    mipmap_filter: w::MipmapFilterMode::Linear,
                    anisotropy_clamp: 8,
                    ..Default::default()
                });
            }
            pipe.set_materials(materials)?;
        }
        asset.upload_environment(&mut pipe.renderer, &queue)?;
    }
    let view = target.create_view(&Default::default());
    pipe.capture_view(&mut scene, camera, &view)?;
    #[cfg(feature = "resource-streaming")]
    let (mut bound, mut refused) = (None, None);
    #[cfg(feature = "resource-streaming")]
    loop {
        let ready = {
            let mut gpu = gpu::lock_scene(&pipe.scene_gpu);
            manager.begin_frame(&mut gpu.pool);
            let ready = manager
                .prepare_view(&mut gpu.pool, asset, &pipe.list, height)
                .unwrap_or_else(|error| {
                    // Everything else is loaded: say it once and draw.
                    refused.get_or_insert_with(|| eprintln!("a mesh is over the budget: {error}"));
                    true
                });
            let stats = manager.update(&mut gpu.pool)?;
            println!("frame {}: {stats:?}", manager.frame);
            ready
        };
        if !ready {
            queue.submit([]);
            continue;
        }
        if bound != Some(manager.generation) {
            if !asset.materials.is_empty() {
                pipe.set_materials(manager.materials(asset)?)?;
            }
            if let Some(image) = &asset.images[vela::asset::Slot::Environment as usize]
                && let Some(texture) = manager.texture(image)
                && let Some(sh) = &asset.diffuse
            {
                vela::asset::upload::install_environment(&mut pipe.renderer, &queue, texture, sh);
            }
            bound = Some(manager.generation);
        }
        if manager.stats.pending == 0 {
            break;
        }
        pipe.render_captured(&queue, &mut scene, camera, &view, |_| {})?;
    }
    pipe.render_captured(&queue, &mut scene, camera, &view, |_| {})?;
    for refused in pipe.take_refused() {
        eprintln!("{refused}");
    }
    let mut frame =
        devtools::Probe::default().capture_scene(&scene, Time::default(), camera, &pipe.list)?;
    let mut rgb = Vec::with_capacity((width * height * 3) as usize);
    vela::devtools::readback::read_rgb(&device, &queue, &target, &mut rgb)?;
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
