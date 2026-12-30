#[test]
fn renderer_render_auto_shadows_and_sphere_cloud() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let (width, height) = (128u32, 96u32);

    let make_tex = || support::target(&device, format, [width, height]);

    let mut scene = Scene::new();
    scene.background = Color::hex(0x050810);
    let cam = scene
        .add("cam")
        .at(0.0, 5.0, 7.0)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(45.0, 0.1, 80.0))
        .id();
    let floor = Geometry::plane_geometry(10.0, 10.0)?;
    scene
        .add("floor")
        .with(Mesh::new(floor, Color::hex(0xe0e0e0)));
    let blocker = Geometry::box_geometry(1.6, 1.6, 1.6)?;
    scene
        .add("blocker")
        .at(0.0, 2.5, 0.0)
        .with(Mesh::new(blocker, Color::hex(0xc04030)));
    let sun_id = scene
        .add("sun")
        .at(0.0, 10.0, 0.2)
        .with(DirectionalLight::new(Vec3::splat(3.5), 1.0).with_shadows(false))
        .id();

    let tex_no_shd = make_tex();
    let view_no_shd = tex_no_shd.create_view(&Default::default());
    let mut renderer = gpu::Renderer::new(&device, format, 512);
    renderer.render(&queue, &mut scene, cam, &view_no_shd)?;
    device.poll(w::PollType::wait_indefinitely())?;
    let px_no_shd = read_pixels(&device, &queue, &tex_no_shd)?;

    // Enable shadows on the DirectionalLight — `Renderer::render` must darken the floor beneath the blocker.
    scene
        .get_mut::<DirectionalLight>(sun_id)
        .context("sun")?
        .cast_shadow = true;
    let tex_shd = make_tex();
    let view_shd = tex_shd.create_view(&Default::default());
    renderer.render(&queue, &mut scene, cam, &view_shd)?;
    device.poll(w::PollType::wait_indefinitely())?;
    assert!(renderer.shadows, "expected automatic shadow pass to engage");
    let px_shd = read_pixels(&device, &queue, &tex_shd)?;

    let mut darker_pixels = 0usize;
    for (a, b) in px_no_shd
        .as_chunks::<4>()
        .0
        .iter()
        .zip(px_shd.as_chunks::<4>().0)
    {
        let la = u32::from(a[0]) + u32::from(a[1]) + u32::from(a[2]);
        let lb = u32::from(b[0]) + u32::from(b[1]) + u32::from(b[2]);
        if lb + 40 < la {
            darker_pixels += 1;
        }
    }
    assert!(
        darker_pixels >= 20,
        "expected shadowed floor pixels to darken significantly, got {darker_pixels}"
    );

    #[cfg(feature = "clouds")]
    {
        // Add a bright cyan SphereCloud to the same scene — `Renderer::render` must draw it automatically.
        let cloud = SphereCloud::from_spheres(vec![CloudSphere::new(
            Vec3::ZERO,
            0.9,
            Material {
                color: Vec3::new(0.1, 0.95, 0.95),
                roughness: 0.35,
                metalness: 0.0,
                emissive: Vec3::new(0.2, 1.5, 1.5),
            },
        )]);
        scene.add("cloud").at(2.5, 1.2, 0.5).with(cloud);
        let tex_cloud = make_tex();
        let view_cloud = tex_cloud.create_view(&Default::default());
        renderer.render(&queue, &mut scene, cam, &view_cloud)?;
        device.poll(w::PollType::wait_indefinitely())?;
        let px_cloud = read_pixels(&device, &queue, &tex_cloud)?;
        let cyan_changed = px_shd
            .as_chunks::<4>()
            .0
            .iter()
            .zip(px_cloud.as_chunks::<4>().0)
            .filter(|(before, after)| {
                after[1].saturating_sub(before[1]) > 40 && after[2].saturating_sub(before[2]) > 40
            })
            .count();
        assert!(
            cyan_changed >= 20,
            "expected SphereCloud pixels in Renderer::render output, got {cyan_changed}"
        );

        // A cloud allocation can fail after cache lookup but before the shadow draw.
        renderer.enable_shadow_cache(gpu::ShadowCache::new());
        let cloud = renderer.cloud.as_mut().context("cloud renderer")?;
        let tiles = std::mem::replace(&mut cloud.max_tiles, u32::MAX);
        assert!(
            renderer
                .render_with_opaque_hook(&queue, &mut scene, cam, &view_cloud, |_, _, _, _| {})
                .is_err()
        );
        assert!(
            renderer
                .shadow_cache
                .as_ref()
                .is_some_and(|cache| !cache.valid)
        );
        renderer.cloud.as_mut().context("cloud renderer")?.max_tiles = tiles;
        renderer.render(&queue, &mut scene, cam, &view_cloud)?;
        assert!(
            renderer
                .shadow_cache
                .as_ref()
                .is_some_and(|cache| cache.valid && cache.hits == 0)
        );
    }
    Ok(())
}

#[cfg(all(feature = "lighting", feature = "clouds"))]
#[test]
fn lighting_pipeline_renders_instanced_mesh_and_sphere_cloud() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let (width, height) = (128u32, 96u32);

    let mut scene = Scene::new();
    scene.background = Color::hex(0x04060c);
    let cam = scene
        .add("cam")
        .at(0.0, 2.0, 9.0)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(50.0, 0.1, 100.0))
        .id();
    scene
        .add("sun")
        .at(3.0, 6.0, 4.0)
        .with(DirectionalLight::new(Vec3::splat(2.5), 1.0));
    scene.add("point").at(0.0, 1.5, 2.0).with(PointLight::new(
        Vec3::new(1.0, 0.7, 0.4),
        12.0,
        10.0,
    ));
    scene.add("spot").at(-2.0, 3.0, 2.0).with(
        SpotLight::new(Vec3::new(0.4, 0.7, 1.0), 15.0, 12.0, 0.5, 0.25).with_target(Vec3::ZERO),
    );

    let cube = Geometry::box_geometry(1.0, 1.0, 1.0)?;
    let mut im = InstancedMesh::new(cube, Color::hex(0x4080c0), 2);
    im.set_matrix_at(0, Affine3A::from_translation(Vec3::new(-1.8, 0.0, 0.0)));
    im.set_matrix_at(1, Affine3A::from_translation(Vec3::new(0.0, 0.0, 0.0)));
    im.set_color_at(0, Color::hex(0xe84030));
    im.set_color_at(1, Color::hex(0x40e060));
    scene.add("instanced").with(im);

    let cloud = SphereCloud::from_spheres(vec![CloudSphere::new(
        Vec3::ZERO,
        0.9,
        Material {
            color: Vec3::new(0.15, 0.85, 1.0),
            roughness: 0.3,
            metalness: 0.0,
            emissive: Vec3::new(0.2, 1.2, 1.8),
        },
    )]);
    scene.add("cloud").at(2.2, 0.2, 0.0).with(cloud);

    let tex = support::target(&device, format, [width, height]);
    let view = tex.create_view(&Default::default());
    let mut pipe =
        vela::lighting::LightingPipeline::new(&device, &queue, format, width, height, 256);
    pipe.render(&queue, &mut scene, cam, &view)?;
    device.poll(w::PollType::wait_indefinitely())?;

    let pixels = read_pixels(&device, &queue, &tex)?;
    let red_px = pixels
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[0] > 120 && p[0] > p[1].saturating_add(40))
        .count();
    let green_px = pixels
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[1] > 120 && p[1] > p[0].saturating_add(40))
        .count();
    let cyan_px = pixels
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[2] > 140 && p[1] > 100 && p[2] > p[0].saturating_add(40))
        .count();
    assert!(
        red_px >= 20,
        "expected red instanced cube pixels, got {red_px}"
    );
    assert!(
        green_px >= 20,
        "expected green instanced cube pixels, got {green_px}"
    );
    assert!(
        cyan_px >= 20,
        "expected cyan SphereCloud pixels, got {cyan_px}"
    );
    Ok(())
}

#[cfg(all(feature = "software", feature = "hud", feature = "clouds"))]
#[test]
fn software_and_gpu_cloud_macro_shading_agree_and_hud_draws_without_depth() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let (width, height) = (128u32, 128u32);

    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    let cam = scene
        .add("cam")
        .at(0.0, 0.0, 4.0)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(45.0, 0.1, 40.0))
        .id();
    scene
        .add("sun")
        .at(2.0, 4.0, 3.0)
        .with(DirectionalLight::new(Vec3::new(3.5, 3.2, 2.9), 1.0));
    scene.add("sky").with(HemisphereLight::new(
        Vec3::new(0.25, 0.35, 0.55),
        Vec3::new(0.08, 0.06, 0.05),
        1.0,
    ));
    let mat = Material {
        color: Vec3::new(0.75, 0.42, 0.22),
        roughness: 0.35,
        metalness: 0.25,
        emissive: Vec3::new(0.05, 0.02, 0.01),
    };
    scene
        .add("sphere")
        .with(SphereCloud::from_spheres(vec![CloudSphere::new(
            Vec3::ZERO,
            1.0,
            mat,
        )]));

    let mut canvas = vela::software::Canvas::new(width, height)?;
    canvas.render(&mut scene, cam)?;
    let cpu_center = &canvas.pixels()[(64 * width as usize + 64) * 3..][..3];

    let tex = support::target(&device, format, [width, height]);
    let view = tex.create_view(&Default::default());
    let mut renderer = gpu::Renderer::new(&device, format, 1);
    renderer.render(&queue, &mut scene, cam, &view)?;
    device.poll(w::PollType::wait_indefinitely())?;
    let gpu_px = read_pixels(&device, &queue, &tex)?;
    let gpu_center = &gpu_px[(64 * width as usize + 64) * 4..][..3];

    let max_diff = cpu_center
        .iter()
        .zip(gpu_center.iter())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(255);
    assert!(
        max_diff <= 4,
        "CPU software cloud {cpu_center:?} and GPU CloudRenderer {gpu_center:?} must match closely (max_diff={max_diff})"
    );

    // Verify `Hud::draw_without_depth` renders cleanly into a color-only pass (no depth attachment).
    let mut hud = vela::hud::Hud::new(&device, format);
    hud.begin(width, height);
    hud.rect([16.0, 16.0, 48.0, 24.0], [20, 220, 60, 255]);
    #[cfg(feature = "ui-kit")]
    {
        use vela::ui::{Painter, kit::Paint};
        hud.panel(
            [0., 0., 16., 16.],
            Paint::gradient([255, 0, 0, 255], [0, 0, 255, 255], 8.),
        );
        hud.panel([20., 0., 16., 16.], Paint::solid([255; 4], 4.).outline(2.));
        // One lit texel at scale 1.5 covers one pixel and half its neighbor.
        hud.push([40., 0., 12., 12.], [255; 4], [1, 0]);
    }
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("hud depthless test"),
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(w::Color::BLACK),
                    store: w::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        hud.draw_without_depth(&device, &queue, &mut pass);
    }
    queue.submit([encoder.finish()]);
    device.poll(w::PollType::wait_indefinitely())?;
    let hud_px = read_pixels(&device, &queue, &tex)?;
    #[cfg(feature = "ui-kit")]
    {
        let rgb = |x: usize, y: usize| &hud_px[(y * width as usize + x) * 4..][..3];
        assert_eq!(rgb(0, 0), [0; 3]);
        assert!(rgb(8, 2)[0] > rgb(8, 2)[2] && rgb(8, 13)[0] < rgb(8, 13)[2]);
        assert_eq!(rgb(28, 8), [0; 3]);
        assert!(rgb(28, 1)[0] > 200);
        assert!(rgb(40, 0)[0] > 245);
        assert!((100..200).contains(&rgb(41, 0)[0]));
        assert_eq!(rgb(42, 0), [0; 3]);
    }
    let rect_px = &hud_px[(24 * width as usize + 32) * 4..][..3];
    assert!(
        rect_px[1] > 180 && rect_px[0] < 80,
        "expected green HUD rectangle in depthless pass, got {rect_px:?}"
    );
    Ok(())
}
