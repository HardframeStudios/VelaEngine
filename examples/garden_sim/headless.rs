use super::*;

pub fn run_headless(opts: Options) -> Result<()> {
    let instance = w::Instance::new(vela::gpu::instance_descriptor());
    let adapter = pollster::block_on(instance.request_adapter(&w::RequestAdapterOptions {
        power_preference: w::PowerPreference::HighPerformance,
        ..Default::default()
    }))?;
    let info = adapter.get_info();
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let color = {
        let mut demo = GardenDemo::new(opts.clone(), &adapter, format, WIDTH, HEIGHT)?;
        let tex = demo.device.create_texture(&w::TextureDescriptor {
            label: Some("vela garden offscreen"),
            size: w::Extent3d {
                width: WIDTH,
                height: HEIGHT,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format,
            usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        let frames = opts.frames.unwrap_or(60).max(8);

        if opts.benchmark || opts.micro {
            bench::run(&mut demo, &info, &view)?;
        } else {
            for _ in 0..frames {
                demo.draw(&view, WIDTH, HEIGHT)?;
                let _ = demo.device.poll(w::PollType::Poll);
            }
            println!("{}", demo.status);
            #[cfg(feature = "neural-lighting")]
            neural_lighting::report(&demo.pipeline, opts.neural_lighting.as_ref())?;
        }

        #[cfg(feature = "neural-outdoors")]
        if let Some(effect) = &mut demo.exposure {
            effect.report();
        }

        if let Some(path) = &opts.output {
            demo.draw(&view, WIDTH, HEIGHT)?;
            vela::devtools::readback::save_image(&demo.device, &demo.queue, &tex, path)?;
        }
        tex
    };
    drop(color);
    Ok(())
}

pub fn run_software(opts: Options) -> Result<()> {
    let mut world = build_world_with(0, opts.lights.min(256), None)?;
    let mut canvas = Canvas::new(640, 360)?;
    canvas.list.mesh_fade = Some(horizon::HANDOFF);
    let tr = world.scene.transform_mut(world.camera)?;
    tr.position = world::START + Vec3::Y * opts.altitude;
    let (s, c) = world::flight_pitch(opts.altitude).sin_cos();
    tr.look_at(tr.position + Vec3::new(0., s, -c), Vec3::Y);
    let mut settings = LightingSettings {
        stages: STAGE_HDR | STAGE_HEIGHT_FOG,
        fog: horizon::atmosphere(),
        ..Default::default()
    };
    let mut scratch = vela::simd_volumetric::SoftwareVolumetricScratch::new();
    settings.hdr.mip_blur = Some(horizon::BLUR);
    canvas.render_volumetric(
        &mut world.scene,
        world.camera,
        &settings,
        None,
        &mut scratch,
    )?;
    let path = opts.output.as_deref().unwrap_or("garden_cpu.ppm");
    canvas.write_ppm(std::fs::File::create(path)?)?;
    println!(
        "wrote {path} ({} visible meshes)",
        canvas.list.instances().len()
    );
    Ok(())
}
