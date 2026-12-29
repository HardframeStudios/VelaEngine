#[cfg(all(feature = "pbr-parallax", feature = "texture-rgba8"))]
#[test]
fn forward_pbr_parallax_shifts_relief_without_hdr() -> Result<()> {
    use vela::texture::{
        Extent3d, MaterialTable, PbrMaterial, Texture, TextureFormat, TextureLayout, pack_ormh,
    };

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;

    // 16x16 checkerboard base + stepped heightfield in ORM.a (left half elevated, right half recessed).
    let (w_px, h_px) = (16usize, 16usize);
    let mut base = vec![0u8; w_px * h_px * 4];
    let mut ao = vec![255u8; w_px * h_px];
    let mut rough = vec![128u8; w_px * h_px];
    let mut metal = vec![0u8; w_px * h_px];
    let mut height = vec![0u8; w_px * h_px];
    for y in 0..h_px {
        for x in 0..w_px {
            let idx = y * w_px + x;
            let stripe = ((x / 4) & 1) == 0;
            let px = &mut base[idx * 4..idx * 4 + 4];
            px.copy_from_slice(if stripe {
                &[240, 40, 40, 255]
            } else {
                &[40, 40, 240, 255]
            });
            height[idx] = if x < w_px / 2 { 255 } else { 0 };
        }
    }
    let mut ormh = vec![[0u8; 4]; w_px * h_px];
    pack_ormh(&mut ormh, &ao, &rough, &metal, &height)?;
    ao.clear();
    rough.clear();
    metal.clear();

    let base_tex = Texture::upload(
        &device,
        &queue,
        TextureLayout {
            size: Extent3d {
                width: w_px as u32,
                height: h_px as u32,
                depth_or_array_layers: 1,
            },
            format: TextureFormat::Rgba8UnormSrgb,
            mip_count: 1,
        },
        &[&base[..]],
    )?;
    let orm_tex = Texture::upload(
        &device,
        &queue,
        TextureLayout {
            size: Extent3d {
                width: w_px as u32,
                height: h_px as u32,
                depth_or_array_layers: 1,
            },
            format: TextureFormat::Rgba8Unorm,
            mip_count: 1,
        },
        &[ormh.as_flattened()],
    )?;

    let mut table = MaterialTable::new(
        base_tex,
        [PbrMaterial {
            base_map: Some(0),
            orm_map: Some(0),
            ..Default::default()
        }],
    );
    table.orm = Some(orm_tex);

    let format = TextureFormat::Rgba8UnormSrgb;
    let mut renderer = gpu::Renderer::with_materials(&device, format, 64, table)?;

    let mut scene = Scene::new();
    // Grazing camera angle so tangent-space ray shifts UV measurably across height contrast.
    let cam = scene
        .add("cam")
        .at(1.8, 0.2, 1.4)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(45., 0.1, 20.))
        .id();
    let mut mesh = Mesh::new(Geometry::plane_geometry(2., 2.)?, Material::default());
    mesh.material.color = Vec3::ONE;
    mesh.material_id = Some(0);
    scene.add("quad").with(mesh);
    scene
        .add("sun")
        .at(2., 2., 4.)
        .with(DirectionalLight::new(Vec3::ONE, 2.5));
    scene.update_world();

    let target = support::target(&device, format, [48, 48]);
    let view = target.create_view(&Default::default());
    renderer.render(&queue, &mut scene, cam, &view)?;
    let flat = support::read_pixels(&device, &queue, &target)?;

    let updated = renderer.pbr.as_mut().is_some_and(|pbr| {
        pbr.set_material(
            &queue,
            0,
            PbrMaterial {
                base_map: Some(0),
                orm_map: Some(0),
                ..Default::default()
            }
            .with_parallax_scale(0.12),
        )
    });
    assert!(updated);
    renderer.render(&queue, &mut scene, cam, &view)?;
    let relief = support::read_pixels(&device, &queue, &target)?;

    let diff_pixels = flat
        .as_chunks::<4>()
        .0
        .iter()
        .zip(relief.as_chunks::<4>().0)
        .filter(|(a, b)| a[0].abs_diff(b[0]) > 10 || a[2].abs_diff(b[2]) > 10)
        .count();
    assert!(
        diff_pixels > 40,
        "forward PBR parallax should shift pixels vs scale 0.0 (only {diff_pixels} differed)"
    );
    Ok(())
}

#[cfg(all(feature = "pbr-glass", feature = "texture-rgba8"))]
#[test]
fn forward_pbr_glass_preserves_sky_hemisphere_for_tilted_and_rippled_panes() -> Result<()> {
    use vela::texture::{
        AlphaMode, Extent3d, MaterialTable, PbrMaterial, Texture, TextureFormat, TextureLayout,
    };

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;

    let base_tex = Texture::upload(
        &device,
        &queue,
        TextureLayout {
            size: Extent3d {
                width: 2,
                height: 2,
                depth_or_array_layers: 1,
            },
            format: TextureFormat::Rgba8UnormSrgb,
            mip_count: 1,
        },
        &[&[255u8; 16]],
    )?;
    // Normal map layer 0 = flat (+Z), layer 1 = rippled (left half tilts up toward sky, right half tilts down).
    let flat_n = [128u8, 128, 255, 255].repeat(4);
    let ripple_n: Vec<u8> = [
        [128u8, 32, 220, 255], // tilts up (in DirectX +dP/dv convention, low G tilts toward +Y on +Z quad)
        [128u8, 224, 220, 255], // tilts down
        [128u8, 32, 220, 255],
        [128u8, 224, 220, 255],
    ]
    .into_iter()
    .flatten()
    .collect();
    let normal_tex = Texture::upload_per_layer(
        &device,
        &queue,
        TextureLayout {
            size: Extent3d {
                width: 2,
                height: 2,
                depth_or_array_layers: 1,
            },
            format: TextureFormat::Rgba8Unorm,
            mip_count: 1,
        },
        &[&[&flat_n[..]], &[&ripple_n[..]]],
    )?;

    let mut table = MaterialTable::new(
        base_tex,
        [
            PbrMaterial {
                base_map: Some(0),
                alpha: AlphaMode::Blend,
                opacity: 0.05,
                ..Default::default()
            },
            PbrMaterial {
                base_map: Some(0),
                normal_map: Some(0),
                alpha: AlphaMode::Glass,
                opacity: 0.05,
                ..Default::default()
            },
            PbrMaterial {
                base_map: Some(0),
                normal_map: Some(1),
                alpha: AlphaMode::Glass,
                opacity: 0.05,
                ..Default::default()
            },
        ],
    );
    table.normal = Some(normal_tex);

    let format = TextureFormat::Rgba8UnormSrgb;
    let mut renderer = gpu::Renderer::with_materials(&device, format, 64, table)?;

    let render_pane = |renderer: &mut gpu::Renderer, mat_id: u32, pitch: f32| -> Result<Vec<u8>> {
        let mut scene = Scene::new();
        scene.background = Vec3::ZERO;
        let cam = scene
            .add("cam")
            .at(0., 0., 2.4)
            .look_at(Vec3::ZERO)
            .with(Camera::perspective(45., 0.1, 20.))
            .id();
        let mut mesh = Mesh::new(
            Geometry::plane_geometry(1.6, 1.6)?,
            Material {
                color: Vec3::ONE,
                roughness: 0.08,
                metalness: 0.0,
                emissive: Vec3::ZERO,
            },
        );
        mesh.material_id = Some(mat_id);
        let obj = scene.add("pane").with(mesh).id();
        scene.transform_mut(obj)?.rotation = Quat::from_rotation_x(pitch);
        // Sun behind pane (no direct glint) + strong sky vs dark ground hemisphere.
        scene
            .add("sun")
            .at(0., 0., -5.)
            .with(DirectionalLight::new(Vec3::ZERO, 0.0));
        scene.add("hemi").with(HemisphereLight::new(
            Vec3::new(1.5, 1.8, 2.2),
            Vec3::new(0.02, 0.02, 0.02),
            1.0,
        ));
        scene.update_world();

        let target = support::target(&device, format, [32, 32]);
        let view = target.create_view(&Default::default());
        renderer.render(&queue, &mut scene, cam, &view)?;
        support::read_pixels(&device, &queue, &target)
    };

    let center_luma = |px: &[u8]| -> f32 {
        let i = (16 * 32 + 16) * 4;
        f32::from(px[i]) + f32::from(px[i + 1]) + f32::from(px[i + 2])
    };

    // Tilted upward pane (reflects bright sky): Glass >> Blend at low opacity 0.05!
    let blend_up = render_pane(&mut renderer, 0, -0.65)?;
    let glass_up = render_pane(&mut renderer, 1, -0.65)?;
    let glass_down = render_pane(&mut renderer, 1, 0.65)?;
    assert!(
        center_luma(&glass_up) > center_luma(&blend_up) * 1.8,
        "forward Glass must preserve sky reflection vs Blend: glass={} blend={}",
        center_luma(&glass_up),
        center_luma(&blend_up)
    );
    // Tilted upward vent reflects bright sky while downward pane reflects dark ground.
    assert!(
        center_luma(&glass_up) > center_luma(&glass_down) * 2.0,
        "tilted upward vent must reflect brighter sky than downward pane: up={} down={}",
        center_luma(&glass_up),
        center_luma(&glass_down)
    );
    // Rippled normal-mapped pane modulates sky response between left and right halves.
    let rippled = render_pane(&mut renderer, 2, 0.0)?;
    let left_i = (16 * 32 + 12) * 4;
    let right_i = (16 * 32 + 20) * 4;
    let left_luma = f32::from(rippled[left_i])
        + f32::from(rippled[left_i + 1])
        + f32::from(rippled[left_i + 2]);
    let right_luma = f32::from(rippled[right_i])
        + f32::from(rippled[right_i + 1])
        + f32::from(rippled[right_i + 2]);
    assert!(
        (left_luma - right_luma).abs() > 15.0,
        "rippled glass normal map must vary sky reflection across pane: left={left_luma} right={right_luma}"
    );
    Ok(())
}

#[cfg(all(
    feature = "pbr",
    feature = "instance-uv-phase",
    feature = "texture-rgba8"
))]
#[test]
fn forward_pbr_instance_uv_phase_shifts_base_normal_and_orm_in_one_batch() -> Result<()> {
    use vela::texture::{
        Extent3d, MaterialTable, PbrMaterial, SamplerConfig, Texture, TextureFormat, TextureLayout,
    };

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;

    // 2x4 striped base texture: rows 0..2 = bright red, rows 2..4 = bright green.
    // U stays fixed (left column brighter, right column darker) to verify U does not drift when phase.x == 0.
    let mut base_bytes = Vec::with_capacity(2 * 4 * 4);
    for y in 0..4 {
        for x in 0..2 {
            let gain = if x == 0 { 240u8 } else { 140u8 };
            if y < 2 {
                base_bytes.extend_from_slice(&[gain, 20, 20, 255]);
            } else {
                base_bytes.extend_from_slice(&[20, gain, 20, 255]);
            }
        }
    }
    let nearest = SamplerConfig {
        mag_filter: w::FilterMode::Nearest,
        min_filter: w::FilterMode::Nearest,
        mipmap_filter: w::MipmapFilterMode::Nearest,
        anisotropy_clamp: 1,
        ..Default::default()
    };
    let base_tex = Texture::upload_with_sampler(
        &device,
        &queue,
        TextureLayout {
            size: Extent3d {
                width: 2,
                height: 4,
                depth_or_array_layers: 1,
            },
            format: TextureFormat::Rgba8UnormSrgb,
            mip_count: 1,
        },
        &[&base_bytes[..]],
        nearest.create(&device),
    )?;
    let table = MaterialTable::new(
        base_tex,
        [PbrMaterial {
            base_map: Some(0),
            ..Default::default()
        }],
    );

    let format = TextureFormat::Rgba8UnormSrgb;
    let mut renderer = gpu::Renderer::with_materials(&device, format, 64, table)?;

    // Single InstancedMesh batch with 2 side-by-side quads sharing one geometry & material slice:
    // instance 0 has phase (0.0, 0.0) -> samples top red half at center;
    // instance 1 has phase (0.0, 0.5) -> V shifted by 0.5, samples green half while U stays fixed!
    let quad = Geometry::plane_geometry(1.0, 1.0)?.with_uvs(vec![
        [0.25, 0.1],
        [0.75, 0.1],
        [0.75, 0.4],
        [0.25, 0.4],
    ])?;
    let mut inst = InstancedMesh::new(quad, Material::default(), 2);
    inst.mesh.material.color = Vec3::ONE;
    inst.mesh.material_id = Some(0);
    assert!(inst.set_matrix_at(0, Affine3A::from_translation(Vec3::new(-0.7, 0.0, 0.0))));
    assert!(inst.set_matrix_at(1, Affine3A::from_translation(Vec3::new(0.7, 0.0, 0.0))));
    assert!(inst.set_uv_phase_at(0, Vec2::new(0.0, 0.0)));
    assert!(inst.set_uv_phase_at(1, Vec2::new(0.0, 0.5)));
    assert_eq!(inst.effective_uv_phase_at(0), Vec2::new(0.0, 0.0));
    assert_eq!(inst.effective_uv_phase_at(1), Vec2::new(0.0, 0.5));
    assert_eq!(inst.packed_uv_phase_at(0), 0);
    assert_ne!(inst.packed_uv_phase_at(1), 0);

    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    let cam = scene
        .add("cam")
        .at(0., 0., 3.2)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(45., 0.1, 20.))
        .id();
    scene.add("rails").with(inst);
    scene
        .add("sun")
        .at(0., 0., 5.)
        .with(DirectionalLight::new(Vec3::ONE, 2.5));
    scene.update_world();

    let target = support::target(&device, format, [64, 32]);
    let view = target.create_view(&Default::default());
    renderer.render(&queue, &mut scene, cam, &view)?;
    let px = support::read_pixels(&device, &queue, &target)?;

    let left = (16 * 64 + 24) * 4;
    let right = (16 * 64 + 40) * 4;
    // Instance 0 (left) samples red band; Instance 1 (right) samples green band in ONE batch!
    assert!(
        px[left] > px[left + 1] + 40,
        "instance 0 (phase V=0.0) should sample red band: {:?}",
        &px[left..left + 4]
    );
    assert!(
        px[right + 1] > px[right] + 40,
        "instance 1 (phase V=0.5) should sample green band: {:?}",
        &px[right..right + 4]
    );
    Ok(())
}
