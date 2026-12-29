#[cfg(all(
    feature = "devtools",
    feature = "devtools-capture",
    not(target_arch = "wasm32")
))]
#[test]
fn inspector_occluded_target_seeds_frame_zero_once_without_spinning() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, _queue, _pipelines) = lease.open()?;
    let mut inspector = vela::devtools::Inspector::new(4);
    let config = w::SurfaceConfiguration {
        usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
        format: w::TextureFormat::Rgba8UnormSrgb,
        width: 32,
        height: 32,
        present_mode: w::PresentMode::Fifo,
        desired_maximum_frame_latency: 2,
        alpha_mode: w::CompositeAlphaMode::Opaque,
        view_formats: vec![],
        color_space: Default::default(),
    };
    // First call at sequence == 0 returns a one-shot target even before any client watches.
    assert!(
        inspector.occluded_target(&device, &config).is_some(),
        "sequence == 0 should yield one-shot occluded target to seed frame 0"
    );
    assert!(inspector.occluded_seeded);
    // Subsequent call with no watcher/media active returns None (never spins at 60 Hz).
    assert!(
        inspector.occluded_target(&device, &config).is_none(),
        "second occluded_target call without active watcher/media must return None"
    );
    Ok(())
}

#[cfg(all(feature = "debug-draw", not(target_arch = "wasm32")))]
#[test]
fn debug_draw_renders_depth_and_xray_gizmos_and_preserves_alpha() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8Unorm;
    let mut debug =
        vela::debug_draw::DebugDraw::new(&device, format, w::TextureFormat::Depth32Float, 64);

    let mut scene = Scene::new();
    let cam = scene
        .add("cam")
        .transform(Transform::from_position_rotation(
            Vec3::new(0., 0., 3.),
            Quat::IDENTITY,
        ))
        .with(Camera::perspective(55., 0.1, 20.))
        .id();
    let _probe_mat: Mat3 = Mat3::IDENTITY;
    scene.update_world();
    let mut list = RenderList::new();
    list.capture(&mut scene, cam, 32, 32)?;

    // Depth-tested green cross at z=0 (occluded by depth=0.9) + X-ray red line across center (visible!).
    debug.line(
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        [0.0, 1.0, 0.0, 1.0],
    );
    debug.capsule(
        Vec3::new(-0.5, -0.3, 0.0),
        Vec3::new(0.5, 0.3, 0.0),
        0.15,
        [0.2, 0.8, 1.0, 1.0],
    );
    debug.joint_cone(Vec3::ZERO, Vec3::Y, 0.4, 0.5, [1.0, 1.0, 0.0, 1.0]);
    debug.contact(Vec3::ZERO, Vec3::Y, 0.25, [1.0, 0.5, 0.0, 1.0]);
    debug.set_xray(true);
    debug.line(
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        [1.0, 0.0, 0.0, 1.0],
    );
    debug.axes(Vec3::ZERO, _probe_mat, 0.5);
    assert!(debug.line_count() > 20);
    debug.upload(&device, &queue, list.clip);

    let color_tex = support::target(&device, format, [32, 32]);
    let color_view = color_tex.create_view(&Default::default());
    let depth_tex = device.create_texture(&w::TextureDescriptor {
        label: None,
        size: w::Extent3d {
            width: 32,
            height: 32,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format: w::TextureFormat::Depth32Float,
        usage: w::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&Default::default());
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let _clear = enc.begin_render_pass(&w::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &color_view,
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(w::Color {
                        r: 0.0,
                        g: 0.0,
                        b: 0.0,
                        a: 1.0,
                    }),
                    store: w::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(w::Operations {
                    load: w::LoadOp::Clear(0.95), // reverse-Z very close occluder blocks depth-tested z=0 lines
                    store: w::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
    }
    debug.encode_overlay(&mut enc, &color_view, Some(&depth_view));
    queue.submit([enc.finish()]);
    let px = support::read_pixels(&device, &queue, &color_tex)?;
    let has_red_xray = px
        .as_chunks::<4>()
        .0
        .iter()
        .any(|p| p[0] > 200 && p[1] < 40 && p[3] == 255);
    assert!(
        has_red_xray,
        "expected X-ray red debug line rendered over reverse-Z occluder with alpha=255"
    );
    debug.clear();
    assert_eq!(debug.line_count(), 0);

    #[cfg(feature = "textures")]
    {
        let mut cache = vela::texture::SamplerCache::new();
        let cfg_a = vela::texture::SamplerConfig::default().with_anisotropy(16);
        let cfg_b = vela::texture::SamplerConfig::default().with_anisotropy(4);
        let s1 = cache.get_or_create(&device, cfg_a);
        let s2 = cache.get_or_create(&device, cfg_a);
        let s3 = cache.get_or_create(&device, cfg_b);
        assert_eq!(cache.len(), 2);
        assert_eq!(s1, s2);
        assert_ne!(s1, s3);
    }
    Ok(())
}

#[cfg(all(feature = "hud", feature = "hud-images"))]
#[test]
fn hud_scissor_and_registered_image_render_clipped_atlas_quad() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8Unorm;

    // Create a 2x2 RGBA8 atlas texture: top-left=red, top-right=green, bottom-left=blue, bottom-right=white.
    let atlas = device.create_texture(&w::TextureDescriptor {
        label: Some("hud atlas test"),
        size: w::Extent3d {
            width: 2,
            height: 2,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format,
        usage: w::TextureUsages::TEXTURE_BINDING | w::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let atlas_pixels: [u8; 16] = [
        255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
    ];
    queue.write_texture(
        atlas.as_image_copy(),
        &atlas_pixels,
        w::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(8),
            rows_per_image: Some(2),
        },
        w::Extent3d {
            width: 2,
            height: 2,
            depth_or_array_layers: 1,
        },
    );
    let nearest = device.create_sampler(&w::SamplerDescriptor {
        mag_filter: w::FilterMode::Nearest,
        min_filter: w::FilterMode::Nearest,
        ..Default::default()
    });
    let atlas_view = atlas.create_view(&Default::default());

    let target = device.create_texture(&w::TextureDescriptor {
        label: Some("hud target"),
        size: w::Extent3d {
            width: 32,
            height: 32,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format,
        usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target.create_view(&Default::default());

    let mut hud = vela::hud::Hud::with_depth_format(&device, format, None);
    let tex_id = hud.register_texture(&device, &atlas_view, Some(&nearest));
    hud.begin(32, 32);
    // Clip to center 16x16 [8..24, 8..24] and draw full-screen green sub-rect from atlas (top-right UV [0.5, 0.0, 0.5, 0.5]).
    hud.set_clip(Some([8., 8., 16., 16.]));
    hud.image(
        [0., 0., 32., 32.],
        tex_id,
        [0.5, 0.0, 0.5, 0.5],
        [255, 255, 255, 255],
    );
    hud.set_clip(None);

    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_render_pass(&w::RenderPassDescriptor {
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &target_view,
                resolve_target: None,
                depth_slice: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(w::Color::BLACK),
                    store: w::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        hud.draw_without_depth(&device, &queue, &mut pass);
    }
    queue.submit([enc.finish()]);
    let px = support::read_pixels(&device, &queue, &target)?;
    let pixel = |x: usize, y: usize| -> [u8; 4] {
        let i = (y * 32 + x) * 4;
        [px[i], px[i + 1], px[i + 2], px[i + 3]]
    };
    // Center (16, 16) is inside scissor -> green from atlas top-right!
    assert_eq!(pixel(16, 16), [0, 255, 0, 255]);
    // Corner (2, 2) and (30, 30) are outside scissor -> untouched black!
    assert_eq!(pixel(2, 2), [0, 0, 0, 255]);
    assert_eq!(pixel(30, 30), [0, 0, 0, 255]);

    assert!(hud.update_texture(&device, tex_id, &atlas_view, Some(&nearest)));
    hud.unregister_texture(tex_id);
    Ok(())
}

#[cfg(all(
    feature = "pbr",
    feature = "texture-rgba8",
    feature = "texture-render-target",
    feature = "hud-images"
))]
#[test]
fn renderable_material_arrays_write_unorm_sample_srgb_and_feed_hud_thumbnails() -> Result<()> {
    use vela::texture::{
        Extent3d, MaterialTable, PbrMaterial, RenderableArrayOptions, Texture, TextureError,
        TextureFormat, TextureLayout,
    };

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let layout = TextureLayout {
        size: Extent3d {
            width: 16,
            height: 16,
            depth_or_array_layers: 2,
        },
        format: TextureFormat::Rgba8Unorm,
        mip_count: 2,
    };

    // Base array: Rgba8Unorm render attachment + Rgba8UnormSrgb sampled D2Array view.
    let base = Texture::allocate_renderable(
        &device,
        layout,
        RenderableArrayOptions::default()
            .with_sampled_format(TextureFormat::Rgba8UnormSrgb)
            .with_copy_src(true),
    )?;
    assert_eq!(base.texture.format(), TextureFormat::Rgba8Unorm);
    assert!(base.texture.usage().contains(
        w::TextureUsages::RENDER_ATTACHMENT
            | w::TextureUsages::TEXTURE_BINDING
            | w::TextureUsages::COPY_DST
            | w::TextureUsages::COPY_SRC
    ));

    // Normal & ORM stay linear (default sampled_format = None).
    let normal = Texture::allocate_renderable(&device, layout, RenderableArrayOptions::default())?;
    let orm = Texture::allocate_renderable(&device, layout, RenderableArrayOptions::default())?;

    // Error checks: out-of-range layer/mip, incompatible view format.
    assert!(matches!(
        base.layer_view(2, 0),
        Err(TextureError::InvalidSize)
    ));
    assert!(matches!(
        base.layer_view(0, 2),
        Err(TextureError::InvalidMipCount)
    ));
    assert!(matches!(
        base.layer_view_with_format(0, 0, TextureFormat::Rgba16Float),
        Err(TextureError::UnsupportedFormat(TextureFormat::Rgba16Float))
    ));
    assert!(matches!(
        Texture::allocate_renderable(
            &device,
            layout,
            RenderableArrayOptions::default().with_sampled_format(TextureFormat::Rgba16Float),
        ),
        Err(TextureError::UnsupportedFormat(TextureFormat::Rgba16Float))
    ));

    // Render encoded sRGB bytes directly into layer 1, mip 0 & 1 (matching PNG export bytes).
    let mut enc = device.create_command_encoder(&Default::default());
    for mip in 0..2 {
        let attach = base.layer_view(1, mip)?;
        let _ = enc.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("write procedural base layer"),
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &attach,
                resolve_target: None,
                depth_slice: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(w::Color {
                        r: 128.0 / 255.0,
                        g: 192.0 / 255.0,
                        b: 64.0 / 255.0,
                        a: 1.0,
                    }),
                    store: w::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        let norm_attach = normal.layer_view(1, mip)?;
        let _ = enc.begin_render_pass(&w::RenderPassDescriptor {
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &norm_attach,
                resolve_target: None,
                depth_slice: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(w::Color {
                        r: 0.5,
                        g: 0.5,
                        b: 1.0,
                        a: 1.0,
                    }),
                    store: w::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        let orm_attach = orm.layer_view(1, mip)?;
        let _ = enc.begin_render_pass(&w::RenderPassDescriptor {
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &orm_attach,
                resolve_target: None,
                depth_slice: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(w::Color {
                        r: 1.0,
                        g: 0.5,
                        b: 0.0,
                        a: 1.0,
                    }),
                    store: w::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
    }
    queue.submit([enc.finish()]);

    // 1. MaterialTable validates and binds cleanly (base sampled as sRGB D2Array; normal/ORM linear).
    let mut table = MaterialTable::new(
        base.clone(),
        [PbrMaterial {
            base_map: Some(1),
            normal_map: Some(1),
            orm_map: Some(1),
            ..Default::default()
        }],
    );
    table.normal = Some(normal);
    table.orm = Some(orm);
    table.validate()?;
    let mut renderer =
        gpu::Renderer::with_materials(&device, TextureFormat::Rgba8UnormSrgb, 64, table)?;

    let mut scene = Scene::new();
    let cam = scene
        .add("cam")
        .at(0., 0., 2.5)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(45., 0.1, 20.))
        .id();
    let mut mesh = Mesh::new(Geometry::plane_geometry(2., 2.)?, Material::default());
    mesh.material.color = Vec3::ONE;
    mesh.material_id = Some(0);
    scene.add("quad").with(mesh);
    scene
        .add("sun")
        .at(0., 0., 5.)
        .with(DirectionalLight::new(Vec3::ONE, 2.0));
    scene.update_world();

    let target = support::target(&device, TextureFormat::Rgba8UnormSrgb, [32, 32]);
    let target_view = target.create_view(&Default::default());
    renderer.render(&queue, &mut scene, cam, &target_view)?;
    let pbr_px = support::read_pixels(&device, &queue, &target)?;
    let mid = (16 * 32 + 16) * 4;
    assert!(
        pbr_px[mid + 1] > pbr_px[mid] && pbr_px[mid] > pbr_px[mid + 2],
        "PBR sample should preserve G > R > B channel ordering: {:?}",
        &pbr_px[mid..mid + 4]
    );

    // 2. Feed the exact same base layer directly into Hud thumbnails via D2 sRGB view without readback.
    let thumb_view = base.layer_view_with_format(1, 0, TextureFormat::Rgba8UnormSrgb)?;
    let mut hud = vela::hud::Hud::with_depth_format(&device, TextureFormat::Rgba8UnormSrgb, None);
    let tex_id = hud.register_texture(&device, &thumb_view, None);
    hud.begin(32, 32);
    hud.image(
        [0., 0., 32., 32.],
        tex_id,
        [0., 0., 1., 1.],
        [255, 255, 255, 255],
    );
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_render_pass(&w::RenderPassDescriptor {
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &target_view,
                resolve_target: None,
                depth_slice: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(w::Color::BLACK),
                    store: w::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        hud.draw_without_depth(&device, &queue, &mut pass);
    }
    queue.submit([enc.finish()]);
    let hud_px = support::read_pixels(&device, &queue, &target)?;
    let got = [
        hud_px[mid],
        hud_px[mid + 1],
        hud_px[mid + 2],
        hud_px[mid + 3],
    ];
    for (g, want) in got.into_iter().zip([128u8, 192, 64, 255]) {
        assert!(
            g.abs_diff(want) <= 1,
            "HUD thumbnail sRGB round-trip mismatch: got {got:?}, want [128, 192, 64, 255]"
        );
    }
    Ok(())
}
