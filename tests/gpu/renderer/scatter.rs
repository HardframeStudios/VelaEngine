#[cfg(feature = "lighting")]
#[test]
fn scattered_instance_edits_use_gpu_scatter_and_render_identically() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let (width, height) = (128, 96);

    let mut scene = Scene::new();
    scene.background = Color::hex(0x101824);
    scene.reserve(5005);
    scene
        .add("sun")
        .at(3.0, 6.0, 4.0)
        .with(DirectionalLight::new(Vec3::ONE, 3.0));
    scene.add("sky").with(HemisphereLight::new(
        Vec3::splat(0.4),
        Vec3::splat(0.1),
        1.0,
    ));
    let camera = scene
        .add("camera")
        .at(0.0, 2.0, 14.0)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(50.0, 0.1, 200.0))
        .id();

    let cube = Geometry::box_geometry(0.6, 0.6, 0.6)?;
    let mut ids = Vec::with_capacity(5000);
    for i in 0..5000usize {
        // Place the 40 edited targets (stride 100) right in front of the camera in a neat grid.
        let (x, y, z) = if i % 100 == 0 && i < 4000 {
            let k = i / 100;
            let gx = (k % 8) as f32 - 3.5;
            let gy = (k / 8) as f32 - 2.0;
            (gx * 1.1, gy * 1.1, 0.0)
        } else {
            (0.0, 0.0, 100.0 + (i as f32) * 0.01)
        };
        ids.push(
            scene
                .add("cube")
                .at(x, y, z)
                .with(Mesh::new(cube.clone(), Color::hex(0x305080)))
                .id(),
        );
    }

    let make_tex = || support::target(&device, format, [width, height]);

    let tex_scatter = make_tex();
    let view_scatter = tex_scatter.create_view(&Default::default());
    let mut pipe =
        vela::lighting::LightingPipeline::new(&device, &queue, format, width, height, 256);
    pipe.settings.stages = vela::lighting::STAGE_HDR;
    // Frame 0: initial full upload.
    pipe.render(&queue, &mut scene, camera, &view_scatter)?;
    device.poll(w::PollType::wait_indefinitely())?;

    // Frame 1: edit 40 spaced meshes at stride 100 (> MERGE_GAP = 64, > MAX_UPLOAD_RUNS = 24).
    for k in 0..40usize {
        let id = ids[k * 100];
        let mesh = scene.get_mut::<Mesh>(id).context("edited mesh")?;
        mesh.material.color = if k % 2 == 0 {
            Color::hex(0xe84030)
        } else {
            Color::hex(0x30d860)
        };
    }
    pipe.render(&queue, &mut scene, camera, &view_scatter)?;
    device.poll(w::PollType::wait_indefinitely())?;
    assert!(
        pipe.uploaded_bytes > 0 && pipe.uploaded_bytes < 10_000,
        "expected compact GPU scatter staging upload (< 10 KB), got {} B",
        pipe.uploaded_bytes
    );
    let scatter_pixels = read_pixels(&device, &queue, &tex_scatter)?;

    // Reference: fresh LightingPipeline doing a full-buffer upload on the exact same scene state.
    let tex_ref = make_tex();
    let view_ref = tex_ref.create_view(&Default::default());
    let mut ref_pipe =
        vela::lighting::LightingPipeline::new(&device, &queue, format, width, height, 256);
    ref_pipe.settings.stages = vela::lighting::STAGE_HDR;
    ref_pipe.render(&queue, &mut scene, camera, &view_ref)?;
    device.poll(w::PollType::wait_indefinitely())?;
    let ref_pixels = read_pixels(&device, &queue, &tex_ref)?;

    assert_eq!(
        scatter_pixels, ref_pixels,
        "GPU scatter upload must render bit-identically to a full instance buffer upload"
    );
    Ok(())
}
