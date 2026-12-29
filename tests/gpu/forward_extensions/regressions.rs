use super::*;

#[test]
fn fixed_projection_and_material_coverage() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;

    let (mut scene, cam) = shadow_scene()?;

    let format = w::TextureFormat::Rgba8UnormSrgb;
    let mut renderer = Renderer::new(&device, format, 256);
    renderer.enable_shadow_cache(ShadowCache::new());
    let color = support::target(&device, format, [128, 128]);
    let view = color.create_view(&Default::default());
    renderer.render(&queue, &mut scene, cam, &view)?;
    let fixed =
        vela::gpu::compute_auto_shadow_frustum(&renderer.list, Vec3::new(3.0, 6.0, 3.0), 7.0, 256)
            .ok_or_else(|| anyhow::anyhow!("missing light frustum"))?;
    renderer.enable_shadow_cache(ShadowCache::new().with_fixed_light_vp(fixed.view_projection));
    renderer.render(&queue, &mut scene, cam, &view)?;
    let first = support::read_pixels(&device, &queue, &color)?;
    renderer.render(&queue, &mut scene, cam, &view)?;
    let second = support::read_pixels(&device, &queue, &color)?;
    assert_eq!(
        renderer.shadow_list.view_projection(),
        fixed.view_projection
    );
    assert_eq!(changed_pixels(&first, &second), 0);
    assert!(renderer.shadow_cache.is_some_and(
        |cache| cache.hits == 1 && (cache.texel_per_w - fixed.texel_per_w).abs() < 1e-6
    ));
    #[cfg(all(feature = "pbr-glass", feature = "texture-rgba8"))]
    {
        use vela::{
            gpu::pbr::PbrPipelines,
            texture::{AlphaMode, MaterialTable, PbrMaterial},
        };
        renderer.enable_shadow_cache(ShadowCache::new());
        renderer.render(&queue, &mut scene, cam, &view)?;
        let glass = PbrMaterial {
            alpha: AlphaMode::Glass,
            opacity: 0.2,
            ..Default::default()
        };
        let table = MaterialTable::new(
            white_maps(&device, &queue)?,
            [PbrMaterial::default(), glass],
        );
        renderer.attach_materials(table, PbrPipelines::new(&device, format))?;
        let mut diffs = [0; 2];
        for (index, diff) in diffs.iter_mut().enumerate() {
            if index == 1 {
                let pbr = renderer
                    .pbr
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("missing PBR"))?;
                assert!(pbr.set_material(&queue, 1, PbrMaterial::default()));
            }
            renderer.render(&queue, &mut scene, cam, &view)?;
            let cached = support::read_pixels(&device, &queue, &color)?;
            renderer.bump_shadow_caster_revision();
            renderer.render(&queue, &mut scene, cam, &view)?;
            *diff = changed_pixels(&cached, &support::read_pixels(&device, &queue, &color)?);
        }
        assert_eq!(diffs, [0, 0]);
    }
    Ok(())
}

#[cfg(feature = "forward-transmittance")]
#[test]
fn small_projector_preserves_uv_scale() {
    use vela::gpu::SunTransmittanceSpec;
    let spec = SunTransmittanceSpec {
        u_axis: Vec3::X * 0.0005,
        v_axis: Vec3::Y * 0.0005,
        ..Default::default()
    };
    let uniform = spec.pack();
    let u = Vec3::from_slice(&uniform.u_dual_gain).dot(spec.u_axis);
    let v = Vec3::from_slice(&uniform.v_dual_pad).dot(spec.v_axis);
    assert!((u - 1.0).abs() < 1e-5 && (v - 1.0).abs() < 1e-5, "{u}, {v}");
}

#[test]
fn opaque_hook_targets_one_mip() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;

    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    let cam = scene
        .add("cam")
        .at(0.0, 2.0, 5.0)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(45.0, 0.1, 40.0))
        .id();
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let mut renderer = Renderer::new(&device, format, 1);
    let texture = device.create_texture(&w::TextureDescriptor {
        label: None,
        size: w::Extent3d {
            width: 128,
            height: 128,
            depth_or_array_layers: 1,
        },
        mip_level_count: 2,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format,
        usage: w::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = texture.create_view(&w::TextureViewDescriptor {
        base_mip_level: 1,
        mip_level_count: Some(1),
        ..Default::default()
    });
    renderer.render_mip_with_opaque_hook(&queue, &mut scene, cam, &view, 1, |_, _, _, _| {})?;
    renderer.render_mip(&queue, &mut scene, cam, &view, 1)?;
    #[cfg(feature = "forward-ao")]
    {
        renderer.set_forward_ao(Some(Default::default()));
        renderer.render_mip(&queue, &mut scene, cam, &view, 1)?;
    }
    assert_eq!(
        renderer.depth.as_ref().map(|(_, size)| *size),
        Some([64, 64])
    );
    Ok(())
}

#[cfg(all(
    feature = "forward-hooks",
    feature = "forward-transmittance",
    feature = "texture-rgba8",
    feature = "instance-uv-phase"
))]
pub fn phase_after_attach(
    renderer: &mut Renderer,
    queue: &w::Queue,
    scene: &mut Scene,
    cam: vela::scene::Object,
    color: &w::Texture,
) -> Result<()> {
    let device = &renderer.device.clone();
    let view = color.create_view(&Default::default());
    let format = color.format();
    use vela::{
        gpu::{
            ForwardHookSource, ForwardPbrShader, SunTransmittanceProjector, SunTransmittanceSpec,
        },
        texture::{MaterialTable, PbrMaterial},
    };
    let maps = renderer
        .textures
        .take()
        .ok_or_else(|| anyhow::anyhow!("missing maps"))?
        .maps;
    let table = MaterialTable::new(
        maps,
        [PbrMaterial {
            base_map: Some(0),
            ..Default::default()
        }],
    );
    let mut pbr = Renderer::with_materials(device, format, 1, table)?;
    pbr.render(queue, scene, cam, &view)?;
    let sample = || support::read_texel::<4>(device, queue, color, [44, 16]);
    let original = sample()?;
    assert!(original[1] > original[0]);
    let shader = ForwardPbrShader::compile(&ForwardHookSource::default())?;
    let empty_layout = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
        label: Some("empty hook g2"),
        entries: &[],
    });
    let empty_group = device.create_bind_group(&w::BindGroupDescriptor {
        label: Some("empty hook g2"),
        layout: &empty_layout,
        entries: &[],
    });
    assert!(pbr.set_forward_hook(Some((&shader, &empty_layout, empty_group))));
    pbr.render(queue, scene, cam, &view)?;
    let hooked = sample()?;
    let projector = SunTransmittanceProjector::from_texture(
        device,
        SunTransmittanceSpec {
            strength: 0.0,
            ..Default::default()
        },
        &white_maps(device, queue)?,
    )?;
    assert!(pbr.set_sun_transmittance(Some(&projector)));
    pbr.render(queue, scene, cam, &view)?;
    assert_eq!([hooked, sample()?], [original; 2]);

    Ok(())
}

#[cfg(all(feature = "forward-ao", feature = "gpu"))]
pub fn ao_after_opaque(
    renderer: &mut Renderer,
    queue: &w::Queue,
    scene: &mut Scene,
    cam: vela::scene::Object,
    color: &w::Texture,
) -> Result<()> {
    let device = &renderer.device.clone();
    let view = color.create_view(&Default::default());
    use vela::gpu::ForwardAoOptions;
    let ao_frame = support::read_pixels(device, queue, color)?;
    renderer.render_with_opaque_hook(queue, scene, cam, &view, |_, _, _, _| {})?;
    let hooked = support::read_pixels(device, queue, color)?;
    let options = renderer
        .forward_ao
        .take()
        .ok_or_else(|| anyhow::anyhow!("missing AO"))?;
    renderer.render_with_opaque_hook(queue, scene, cam, &view, |r, encoder, target, depth| {
        if let Some(pass) = &r.forward_ao_pass {
            for strength in [1.0, 0.0] {
                pass.encode(
                    device,
                    queue,
                    encoder,
                    vela::gpu::ForwardAoEncode {
                        target,
                        depth,
                        list: &r.list,
                        options: ForwardAoOptions {
                            strength,
                            ..options
                        },
                    },
                );
            }
        }
    })?;
    let twice = support::read_pixels(device, queue, color)?;
    assert_eq!(
        [
            changed_pixels(&ao_frame, &hooked),
            changed_pixels(&ao_frame, &twice)
        ],
        [0, 0]
    );

    Ok(())
}

#[cfg(all(
    feature = "pbr-glass",
    feature = "forward-transmittance",
    feature = "forward-hooks",
    feature = "texture-rgba8"
))]
pub fn glass_lighting(
    renderer: &mut Renderer,
    queue: &w::Queue,
    scene: &mut Scene,
    cam: vela::scene::Object,
    color: &w::Texture,
) -> Result<()> {
    let device = &renderer.device.clone();
    let view = color.create_view(&Default::default());
    use vela::gpu::{ForwardHookSource, ForwardPbrShader};
    let plain_px = support::read_texel::<4>(device, queue, color, [24, 24])?;
    let lighting = ForwardPbrShader::compile(&ForwardHookSource {
        lighting_body: "direct = vec3(0.0, 12.0, 0.0); ambient = vec3(0.0);".into(),
        ..Default::default()
    })?;
    let empty_layout = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
        label: Some("empty hook g2"),
        entries: &[],
    });
    let empty_group = device.create_bind_group(&w::BindGroupDescriptor {
        label: Some("empty hook g2"),
        layout: &empty_layout,
        entries: &[],
    });
    assert!(renderer.set_forward_hook(Some((&lighting, &empty_layout, empty_group))));
    renderer.render(queue, scene, cam, &view)?;
    let lit = support::read_texel::<4>(device, queue, color, [24, 24])?;
    assert!(
        lit[1] > lit[0] && lit[1] > plain_px[1],
        "{plain_px:?} -> {lit:?}"
    );
    assert!(renderer.set_forward_hook(None));

    Ok(())
}

fn changed_pixels(a: &[u8], b: &[u8]) -> usize {
    assert_eq!(a.len(), b.len());
    a.as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0)
        .filter(|(p, q)| p != q)
        .count()
}

#[cfg(all(
    feature = "pbr",
    feature = "instance-materials",
    feature = "texture-rgba8"
))]
pub fn repaint_room(
    renderer: &mut Renderer,
    queue: &w::Queue,
    scene: &mut Scene,
    (cam, rooms): (vela::scene::Object, vela::scene::Object),
    color: &w::Texture,
    right: &[u8],
) -> Result<()> {
    let mesh = scene
        .get_mut::<vela::three::InstancedMesh>(rooms)
        .ok_or_else(|| anyhow::anyhow!("missing rooms"))?;
    assert!(mesh.set_material_id_at(0, Some(1)));
    renderer.render(queue, scene, cam, &color.create_view(&Default::default()))?;
    assert_eq!(renderer.list.table.refreshed, 1);
    let pixels = support::read_pixels(&renderer.device, queue, color)?;
    let left = &pixels[(16 * 64 + 20) * 4..][..4];
    assert!(left[2] > left[0] + 60);
    assert_eq!(&pixels[(16 * 64 + 44) * 4..][..4], right);
    Ok(())
}

#[test]
fn fixed_perspective_bias_survives_view_translation() -> Result<()> {
    use glam::Mat4;
    use vela::gpu::{AutoShadowFrustum, shadow_bias_scale};
    let projection = Camera::perspective(60., 0.2, 70.).projection_matrix(1.5)?;
    let view = Mat4::from_cols(
        glam::Vec4::Z,
        glam::Vec4::Y,
        -glam::Vec4::X,
        glam::Vec4::new(3., 4., 7., 1.),
    );
    let fixed = AutoShadowFrustum::fixed(projection * view, 256);
    let scale = shadow_bias_scale(fixed.view_projection, fixed.texel_per_w);
    let expected =
        projection.w_axis.z * 2.0 / (projection.x_axis.x * 256.0) / vela::view::SHADOW_BIAS;
    assert!((scale - expected).abs() < 1e-5);
    assert_eq!(shadow_bias_scale(view, fixed.texel_per_w), 1.0);
    Ok(())
}
