#[cfg(feature = "textures")]
#[test]
fn native_texture_uploads_include_partial_blocks_and_small_mips() -> TestResult {
    use vela::texture::{Texture, TextureLayout, formats::FORMATS};
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    for &format in FORMATS {
        let layout = TextureLayout {
            format,
            size: w::Extent3d {
                width: 12,
                height: 8,
                depth_or_array_layers: 2,
            },
            mip_count: 4,
        };
        let levels = (0..4)
            .map(|mip| layout.level(mip).map(|info| vec![0; info.bytes]))
            .collect::<Result<Vec<_>, _>>()?;
        let texture = Texture::upload(&device, &queue, layout, &levels);
        if device.features().contains(format.required_features()) {
            assert_eq!(texture?.texture.mip_level_count(), 4);
        } else {
            assert!(matches!(
                texture,
                Err(vela::texture::TextureError::UnsupportedFormat(_))
            ));
        }
    }
    queue.submit([]);
    device.poll(w::PollType::wait_indefinitely())?;
    Ok(())
}

#[cfg(feature = "texture-rgba8")]
#[test]
fn shared_geometry_samples_uvs_and_independent_map_layers() -> TestResult {
    use vela::texture::{Texture, TextureLayout};
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let fmt = w::TextureFormat::Rgba8UnormSrgb;
    let layout = TextureLayout {
        size: w::Extent3d {
            width: 2,
            height: 2,
            depth_or_array_layers: 2,
        },
        format: fmt,
        mip_count: 1,
    };
    let pixels: [[u8; 4]; 8] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255; 4],
        [0, 255, 0, 255],
        [0, 255, 0, 255],
        [0, 255, 0, 255],
        [0, 255, 0, 255],
    ];
    let maps = Texture::upload(&device, &queue, layout, &[pixels.as_flattened()])?;
    let mut scene = Scene::new();
    let plane = Geometry::plane_geometry(1., 1.)?;
    let left = scene
        .add("left")
        .at(-0.5, 0., 0.)
        .with(Mesh::new(plane.clone(), 0xffffff).with_base_map(0))
        .id();
    scene
        .add("right")
        .at(0.5, 0., 0.)
        .with(Mesh::new(plane, 0xffffff).with_base_map(1));
    scene
        .add("light")
        .with(HemisphereLight::new(Vec3::ONE, Vec3::ONE, 1.));
    let camera = scene
        .add("cam")
        .at(0., 0., 5.)
        .with(Camera::orthographic(2., 0.1, 10.))
        .id();
    let mut plain = gpu::Renderer::new(&device, fmt, 1);
    let white = render_scene_64(&device, &queue, &mut plain, &mut scene, camera)?;
    assert!(gpu::lock_scene(&plain.scene_gpu).pool.uvs.is_none());
    let mut renderer =
        gpu::Renderer::with_textures_and_scene(&device, fmt, 1, maps, plain.scene_gpu);
    let image = render_scene_64(&device, &queue, &mut renderer, &mut scene, camera)?;
    for (x, y, dominant) in [(8, 40, 0), (24, 40, 1), (8, 24, 2), (40, 40, 1)] {
        let start = (y * 64 + x) * 4;
        let rgb = &image[start..start + 3];
        assert!(
            rgb[dominant] > 140 && rgb[(dominant + 1) % 3] < 100,
            "{x},{y}: {rgb:?}"
        );
    }
    {
        let mut gpu = gpu::lock_scene(&renderer.scene_gpu);
        let capacity = gpu.pool.vertex_capacity;
        assert!(gpu.pool.grow_base_buffers(&device, &queue, capacity, 0));
    }
    assert_eq!(
        render_scene_64(&device, &queue, &mut renderer, &mut scene, camera)?,
        image
    );
    for layer in [None, Some(u32::MAX)] {
        scene.get_mut::<Mesh>(left).ok_or("missing plane")?.base_map = layer;
        let changed = render_scene_64(&device, &queue, &mut renderer, &mut scene, camera)?;
        let p = (40 * 64 + 8) * 4;
        assert_eq!(&changed[p..p + 4], &white[p..p + 4]);
    }
    Ok(())
}

#[cfg(all(feature = "pbr", feature = "texture-rgba8"))]
#[test]
fn standard_maps_and_shared_slot_updates() -> TestResult {
    use vela::texture::{Texture, TextureLayout};
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let fmt = w::TextureFormat::Rgba8UnormSrgb;
    let upload = |pixels: &[[u8; 4]], format| {
        Texture::upload(
            &device,
            &queue,
            TextureLayout {
                format,
                size: w::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: pixels.len() as u32,
                },
                mip_count: 1,
            },
            &[pixels.as_flattened()],
        )
    };
    let colors = upload(&[[255, 0, 0, 128], [0, 255, 0, 255], [0, 0, 255, 255]], fmt)?;
    let linear = upload(
        &[
            [128, 255, 128, 255],
            [0, 255, 255, 255],
            [255, 255, 0, 255],
            [255, 64, 255, 255],
        ],
        w::TextureFormat::Rgba8Unorm,
    )?;
    let red = PbrMaterial {
        base_map: Some(0),
        ..Default::default()
    };
    let green = PbrMaterial {
        base_map: Some(1),
        ..Default::default()
    };
    let mut table = MaterialTable::new(colors.clone(), [red, green]);
    table.normal = Some(colors.clone());
    assert!(table.validate().is_err());
    table.normal = Some(linear.clone());
    table.orm = Some(linear);
    table.emissive = Some(colors);
    let mut renderer = gpu::Renderer::with_materials(&device, fmt, 64, table)?;
    let mut scene = Scene::new();
    let plane = Geometry::plane_geometry(1., 1.)?;
    // Submit near before far, sharing geometry. Blend must reverse their order.
    let front = scene
        .add("front")
        .at(0., 0., 1.)
        .with(Mesh::new(plane.clone(), 0xffffff).with_material_id(0))
        .id();
    scene
        .add("back")
        .with(Mesh::new(plane, 0xffffff).with_material_id(1));
    scene
        .add("sky")
        .with(HemisphereLight::new(Vec3::ONE, Vec3::ZERO, 1.));
    let camera = scene
        .add("cam")
        .at(0., 0., 5.)
        .with(Camera::orthographic(2., 0.1, 10.))
        .id();
    let pixel = |renderer: &mut gpu::Renderer, scene: &mut Scene| -> TestResult<[u8; 3]> {
        let frame = render_scene_64(&device, &queue, renderer, scene, camera)?;
        let i = (32 * 64 + 32) * 4;
        Ok(frame[i..i + 3].try_into()?)
    };
    let update = |renderer: &mut gpu::Renderer, id, entry| -> TestResult {
        assert!(
            renderer
                .pbr
                .as_mut()
                .ok_or("no materials")?
                .set_material(&queue, id, entry)
        );
        Ok(())
    };
    let opaque = pixel(&mut renderer, &mut scene)?;
    assert!(opaque[0] > 100 && opaque[1] < 70, "{opaque:?}");
    let mesh = scene.get_mut::<Mesh>(front).ok_or("front")?;
    mesh.base_map = Some(0);
    mesh.material_id = None;
    assert_eq!(pixel(&mut renderer, &mut scene)?, opaque);
    scene.get_mut::<Mesh>(front).ok_or("front")?.material_id = Some(u32::MAX);
    let scalar = pixel(&mut renderer, &mut scene)?;
    assert_eq!(scalar[0], scalar[1]);
    scene.get_mut::<Mesh>(front).ok_or("front")?.material_id = Some(0);
    update(
        &mut renderer,
        0,
        PbrMaterial {
            alpha: AlphaMode::Mask(0.51),
            ..red
        },
    )?;
    let mask = pixel(&mut renderer, &mut scene)?;
    assert!(mask[1] > 100 && mask[0] < 70, "{mask:?}");
    update(
        &mut renderer,
        0,
        PbrMaterial {
            alpha: AlphaMode::Mask(0.5),
            ..red
        },
    )?;
    assert_eq!(pixel(&mut renderer, &mut scene)?, opaque);
    update(
        &mut renderer,
        0,
        PbrMaterial {
            alpha: AlphaMode::Blend,
            ..red
        },
    )?;
    let blended = pixel(&mut renderer, &mut scene)?;
    assert!(blended[0] > 80 && blended[1] > 80, "{blended:?}");
    update(
        &mut renderer,
        1,
        PbrMaterial {
            alpha: AlphaMode::Blend,
            ..green
        },
    )?;
    assert_eq!(pixel(&mut renderer, &mut scene)?, blended);
    update(
        &mut renderer,
        0,
        PbrMaterial {
            normal_map: Some(0),
            ..red
        },
    )?;
    let normal = pixel(&mut renderer, &mut scene)?;
    assert!(normal[0].abs_diff(opaque[0]) > 12, "{normal:?} {opaque:?}");
    update(
        &mut renderer,
        0,
        PbrMaterial {
            normal_map: Some(0),
            normal_scale: 0.,
            orm_map: Some(1),
            occlusion_strength: 0.,
            ..red
        },
    )?;
    assert_eq!(pixel(&mut renderer, &mut scene)?, opaque);
    update(
        &mut renderer,
        0,
        PbrMaterial {
            orm_map: Some(1),
            emissive_map: Some(2),
            ..red
        },
    )?;
    assert_eq!(pixel(&mut renderer, &mut scene)?, [0; 3]);
    let mesh = scene.get_mut::<Mesh>(front).ok_or("front")?;
    mesh.material.emissive = Vec3::ONE;
    let glow = pixel(&mut renderer, &mut scene)?;
    assert!(glow[2] > 160 && glow[0] == 0 && glow[1] == 0, "{glow:?}");
    let mesh = scene.get_mut::<Mesh>(front).ok_or("front")?;
    mesh.material.emissive = Vec3::ZERO;
    mesh.material.metalness = 1.;
    mesh.material.roughness = 1.;
    scene
        .add("sun")
        .at(0., 0., 5.)
        .with(DirectionalLight::new(Vec3::ONE, 1.).with_shadows(true));
    let mut samples = [[0; 3]; 3];
    for (layer, sample) in [u32::MAX, 2, 3].into_iter().zip(&mut samples) {
        update(
            &mut renderer,
            0,
            PbrMaterial {
                orm_map: Some(layer),
                ..red
            },
        )?;
        *sample = pixel(&mut renderer, &mut scene)?;
    }
    assert_ne!(samples[0], samples[1], "metallic");
    assert_ne!(samples[0], samples[2], "roughness");

    // Move the caster out of the center pixel's line of sight but keep it
    // between the receiver and a diagonal sun. Only shadow coverage can change.
    scene.transform_mut(front)?.position = Vec3::new(1., 0., 1.);
    let sun = scene.iter::<DirectionalLight>().next().ok_or("sun")?.0;
    scene.transform_mut(sun)?.position = Vec3::new(5., 0., 5.);
    update(&mut renderer, 1, green)?;
    update(&mut renderer, 0, red)?;
    let shadowed = pixel(&mut renderer, &mut scene)?;
    update(
        &mut renderer,
        0,
        PbrMaterial {
            alpha: AlphaMode::Mask(0.51),
            ..red
        },
    )?;
    let lit = pixel(&mut renderer, &mut scene)?;
    assert!(lit[1] > shadowed[1], "masked {lit:?}, opaque {shadowed:?}");
    update(
        &mut renderer,
        0,
        PbrMaterial {
            alpha: AlphaMode::Blend,
            ..red
        },
    )?;
    assert_eq!(pixel(&mut renderer, &mut scene)?, lit);
    Ok(())
}
