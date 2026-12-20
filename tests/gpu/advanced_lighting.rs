#![cfg(any(
    feature = "ibl",
    all(feature = "hdr-transparency", feature = "texture-rgba8")
))]
#[cfg(feature = "ibl")]
use anyhow::Context;
use anyhow::Result;
use vela::prelude::*;

#[cfg(feature = "ibl")]
#[test]
fn constant_environment_preserves_energy_and_sky_is_directional() -> Result<()> {
    use vela::lighting::ibl::Probe;
    let probe = Probe::bake(&[[4., 1., 0.5]], [1, 1], 8, 32).context("constant probe")?;
    assert_eq!(probe.texels.len(), 510);
    assert!(
        probe
            .texels
            .iter()
            .all(|p| *p == [0x4400, 0x3c00, 0x3800, 0x3c00])
    );
    for n in [Vec3::X, Vec3::NEG_Y, Vec3::Z, Vec3::ONE] {
        assert!(
            probe
                .irradiance_over_pi(n)
                .abs_diff_eq(Vec3::new(4., 1., 0.5), 0.0001)
        );
    }
    let mut sky_pixels = vec![[0.; 3]; 128 * 64];
    sky_pixels[32 * 128 + 1] = [4096.; 3];
    let sun = Probe::bake(&sky_pixels, [128, 64], 2, 1).context("subtexel sun")?;
    let expected = 4096. * (std::f32::consts::PI / 64.).sin() / 256.;
    assert!((sun.diffuse[0][0] - expected).abs() < 1e-5);
    let sky = Probe::bake(&[[1.; 3], [0.; 3]], [1, 2], 16, 16).context("sky")?;
    assert!(sky.irradiance_over_pi(Vec3::Y).x > 0.8);
    assert!(sky.irradiance_over_pi(Vec3::NEG_Y).x < 0.2);
    for (dims, size, n) in [([2, 1], 4, 1), ([1, 1], 3, 1), ([1, 1], 2, 0)] {
        assert!(Probe::bake(&[[1.; 3]], dims, size, n).is_none());
    }
    assert!(Probe::bake(&[[f32::NAN; 3]], [1, 1], 2, 1).is_none());
    Ok(())
}

#[cfg(all(
    feature = "hdr-transparency",
    feature = "texture-rgba8",
    not(target_arch = "wasm32")
))]
#[test]
fn translucent_layers_composite_in_linear_hdr_before_post() -> Result<()> {
    use vela::{
        gpu::wgpu as w,
        lighting::LightingPipeline,
        texture::{AlphaMode, MaterialTable, PbrMaterial, Texture, TextureLayout},
    };
    let Some(lease) = crate::support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let white = Texture::upload(
        &device,
        &queue,
        TextureLayout {
            size: w::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            format,
            mip_count: 1,
        },
        &[&[255; 4]],
    )?;
    let mut pipe = LightingPipeline::new(&device, &queue, format, 32, 32, 32);
    pipe.settings.hdr.linear_output = true;
    pipe.set_materials(MaterialTable::new(
        white,
        [
            PbrMaterial {
                base_map: Some(0),
                alpha: AlphaMode::Blend,
                opacity: 0.5,
                ..Default::default()
            },
            PbrMaterial {
                alpha: AlphaMode::Mask(0.7),
                opacity: 0.5,
                ..Default::default()
            },
        ],
    ))?;
    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    let camera = scene
        .add("camera")
        .at(0., 0., 4.)
        .with(Camera::orthographic(4., 0.1, 10.))
        .id();
    let quad = Geometry::plane_geometry(3., 3.)?;
    for (z, color, id) in [
        (1., Vec3::X * 4., 0),
        (0., Vec3::Z * 2., 0),
        (2., Vec3::Y * 8., 1),
    ] {
        scene
            .add("panel")
            .at(0., 0., z)
            .with(Mesh::new(quad.clone(), Material::glow(color)).with_material_id(id));
    }
    let target = crate::support::target(&device, format, [32, 32]);
    let sample = |tex: &w::Texture, x: u32| -> Result<[u16; 3]> {
        let texel: [u8; 8] = crate::support::read_texel(&device, &queue, tex, [x, 16])?;
        Ok(std::array::from_fn(|i| {
            u16::from_le_bytes([texel[2 * i], texel[2 * i + 1]])
        }))
    };
    for opaque in [false, true] {
        if opaque {
            scene
                .add("opaque")
                .at(0., 0., 1.5)
                .with(Mesh::new(quad.clone(), Material::glow(Vec3::Y)));
        }
        pipe.render(
            &queue,
            &mut scene,
            camera,
            &target.create_view(&Default::default()),
        )?;
        let rgb = sample(&pipe.renderer.screen.hdr_texture, 16)?;
        let expected = if opaque {
            [0, 0x3c00, 0]
        } else {
            [0x4000, 0, 0x3800]
        };
        for (v, e) in rgb.iter().zip(expected) {
            assert!(v.abs_diff(e) < 5, "{rgb:x?}");
        }
    }
    #[cfg(feature = "textured-geometry")]
    {
        // No base vertices are required to recover either side of this map.
        let colors = Texture::upload(
            &device,
            &queue,
            TextureLayout {
                size: w::Extent3d {
                    width: 2,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                format,
                mip_count: 1,
            },
            &[&[255, 0, 0, 255, 0, 255, 0, 255]],
        )?;
        let mut table = MaterialTable::new(
            colors.clone(),
            [PbrMaterial {
                emissive_map: Some(0),
                ..Default::default()
            }],
        );
        table.emissive = Some(colors);
        pipe.set_materials(table)?;
        for quantize_vertices in [true, false] {
            let geo = quad.virtualized_with(DagBuildConfig {
                quantize_vertices,
                ..Default::default()
            })?;
            let mut scene = Scene::new();
            let camera = scene
                .add("camera")
                .at(0., 0., 4.)
                .with(Camera::orthographic(4., 0.1, 10.))
                .id();
            scene
                .add("virtual")
                .with(Mesh::new(geo, Material::glow(Vec3::ONE)).with_material_id(0));
            pipe.render(
                &queue,
                &mut scene,
                camera,
                &target.create_view(&Default::default()),
            )?;
            let left = sample(&pipe.renderer.screen.hdr_texture, 10)?;
            let right = sample(&pipe.renderer.screen.hdr_texture, 22)?;
            assert!(
                left[0] > left[1] && right[1] > right[0],
                "left={left:?}, right={right:?}"
            );
        }
    }
    Ok(())
}

#[cfg(all(feature = "hdr", not(target_arch = "wasm32")))]
#[test]
fn offscreen_hdr_camera_prepares_without_display_target_and_tracks_generation() -> Result<()> {
    use vela::{
        gpu::{GpuScene, wgpu as w},
        lighting::LightingPipeline,
    };
    let Some(lease) = crate::support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let shared = GpuScene::shared(&device);
    let mut pipe = LightingPipeline::hdr_with_gpu_scene(&device, &queue, 48, 32, 32, shared);
    let (initial_extent, initial_gen) = {
        let t = pipe.hdr_target();
        (t.extent, t.generation)
    };
    assert_eq!(initial_extent, [48, 32]);
    let mut scene = Scene::new();
    scene.background = Vec3::new(2.0, 0.5, 4.0);
    let camera = scene
        .add("optic")
        .at(0., 0., 4.)
        .with(Camera::orthographic(4., 0.1, 10.))
        .id();
    let quad = Geometry::plane_geometry(2., 2.)?;
    scene
        .add("target")
        .with(Mesh::new(quad, Material::glow(Vec3::new(4.0, 1.0, 0.25))));
    let sample = |tex: &w::Texture, xy: [u32; 2]| -> Result<[u16; 3]> {
        let texel: [u8; 8] = crate::support::read_texel(&device, &queue, tex, xy)?;
        Ok(std::array::from_fn(|i| {
            u16::from_le_bytes([texel[2 * i], texel[2 * i + 1]])
        }))
    };
    let first = pipe.render_hdr(&queue, &mut scene, camera, [48, 32])?;
    assert_eq!(first.extent, [48, 32]);
    assert_eq!(first.generation, initial_gen);
    let center = sample(&pipe.renderer.screen.hdr_texture, [24, 16])?;
    // Linear HDR radiance (4.0 = 0x4400, 1.0 = 0x3c00, 0.25 = 0x3400) — untonemapped.
    assert!(
        center[0].abs_diff(0x4400) < 4
            && center[1].abs_diff(0x3c00) < 4
            && center[2].abs_diff(0x3400) < 4,
        "center={center:x?}"
    );
    pipe.capture_extent(&mut scene, camera, [64, 48])?;
    let resized = pipe.render_captured_hdr_with_effects(
        &queue,
        &mut scene,
        camera,
        [64, 48],
        (|_, _| Ok(()), |_, _, _| {}),
        |_| {},
    )?;
    assert_eq!(resized.extent, [64, 48]);
    assert!(resized.generation > initial_gen);
    let center2 = sample(&pipe.renderer.screen.hdr_texture, [32, 24])?;
    assert!(center2[0].abs_diff(0x4400) < 4, "center2={center2:x?}");
    Ok(())
}

#[cfg(all(
    feature = "asset",
    feature = "pbr",
    feature = "texture-buckets",
    feature = "texture-bc7",
    feature = "advanced-lighting",
    not(target_arch = "wasm32")
))]
#[test]
fn extra_bc7_layers_append_into_two_bucket_asset_preserving_mips() -> Result<()> {
    use vela::{
        asset::{Asset, BUCKET, Image, ImageHeader, Profile, Slot, Surface, upload::ExtraLayer},
        gpu::wgpu as w,
        lighting::LightingPipeline,
        texture::{PbrMaterial, TextureError, TextureFormat},
    };
    let Some(lease) = crate::support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    if !device
        .features()
        .contains(w::Features::TEXTURE_COMPRESSION_BC)
    {
        return Ok(());
    }
    // Mode-6 BC7 solid-color 4x4 block (all index bits zero -> endpoint 0, P0=0).
    let bc7_solid = |rgba: [u8; 4]| -> [u8; 16] {
        let mut bits: u128 = 1 << 6;
        let channels = rgba.map(|c| u128::from(c >> 1));
        for (i, ch) in channels.into_iter().enumerate() {
            let shift = 7 + i * 14;
            bits |= ch << shift;
            bits |= ch << (shift + 7);
        }
        bits.to_le_bytes()
    };
    let red = bc7_solid([254, 0, 0, 254]);
    let green = bc7_solid([0, 254, 0, 254]);
    let cyan = bc7_solid([0, 254, 254, 254]);
    let blue = bc7_solid([0, 0, 254, 254]);
    let yellow = bc7_solid([254, 254, 0, 254]);

    let red_8x8 = [red; 4].concat();
    let yellow_8x8 = [yellow; 4].concat();
    let mut images = [const { None }; vela::asset::IMAGE_SLOTS];
    images[0] = Some(Image {
        header: ImageHeader {
            slot: Slot::Base as u32 | ((Profile::Bc as u32) << 8),
            width: 8,
            height: 8,
            layers: 1,
        },
        levels: vec![red_8x8.as_slice(), &red, &red, &red],
    });
    images[5] = Some(Image {
        header: ImageHeader {
            slot: (Slot::Base as u32 + 5) | ((Profile::Bc as u32) << 8),
            width: 4,
            height: 4,
            layers: 1,
        },
        levels: vec![&green, &green, &cyan],
    });
    let asset = Asset {
        materials: vec![
            Surface {
                maps: [1, 0, 0, 0],
                ..Surface::default()
            },
            Surface {
                maps: [1 | BUCKET, 0, 0, 0],
                ..Surface::default()
            },
        ],
        geometries: Vec::new(),
        nodes: Vec::new(),
        #[cfg(feature = "asset-scene")]
        components: Vec::new(),
        images,
        diffuse: None,
    };

    // Unmatched size when both buckets are occupied must fail cleanly before allocation.
    let bad_16 = [blue; 16].concat();
    let bad_8 = [blue; 4].concat();
    let bad_levels: [&[u8]; 5] = [&bad_16, &bad_8, &blue, &blue, &blue];
    let bad = ExtraLayer::new(
        Slot::Base,
        16,
        16,
        TextureFormat::Bc7RgbaUnormSrgb,
        &bad_levels,
    );
    assert!(matches!(
        asset.upload_materials_with_extra(&device, &queue, &[bad]),
        Err(TextureError::InvalidSize)
    ));

    let extra_4x4: [&[u8]; 3] = [&blue, &blue, &blue];
    let extra_8x8: [&[u8]; 4] = [&yellow_8x8, &yellow, &yellow, &yellow];
    let extras = [
        ExtraLayer::new(
            Slot::Base,
            4,
            4,
            TextureFormat::Bc7RgbaUnormSrgb,
            &extra_4x4,
        ),
        ExtraLayer::new(
            Slot::Base,
            8,
            8,
            TextureFormat::Bc7RgbaUnormSrgb,
            &extra_8x8,
        ),
    ];
    let (mut table, ids) = asset.upload_materials_with_extra(&device, &queue, &extras)?;
    assert_eq!(ids, vec![1 | BUCKET, 1]);
    assert_eq!(table.base.texture.depth_or_array_layers(), 2);
    assert_eq!(
        table.buckets[0]
            .as_ref()
            .context("secondary bucket")?
            .texture
            .depth_or_array_layers(),
        2
    );
    table.entries.push(PbrMaterial {
        base_map: Some(ids[0]),
        ..Default::default()
    });
    table.entries.push(PbrMaterial {
        base_map: Some(ids[1]),
        ..Default::default()
    });

    let mut pipe = LightingPipeline::hdr_with_gpu_scene(
        &device,
        &queue,
        64,
        32,
        32,
        vela::gpu::GpuScene::shared(&device),
    );
    pipe.settings.stages = vela::lighting::STAGE_HDR;
    pipe.set_materials(table)?;

    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    scene
        .add("sky")
        .with(HemisphereLight::new(Vec3::ONE, Vec3::ONE, 1.0));
    let camera = scene
        .add("cam")
        .at(0., 0., 5.)
        .with(Camera::orthographic(4., 0.1, 20.))
        .id();
    let quad = Geometry::plane_geometry(1.4, 1.4)?;
    // Four panels across X: orig primary (red), orig secondary (green), extra secondary (blue), extra primary (yellow).
    for (x, mat_id) in [(-2.4, 0u32), (-0.8, 1), (0.8, 2), (2.4, 3)] {
        scene.add("panel").at(x, 0., 0.).with(
            Mesh::new(
                quad.clone(),
                Material {
                    color: Vec3::ONE,
                    roughness: 1.0,
                    ..Default::default()
                },
            )
            .with_material_id(mat_id),
        );
    }
    let _hdr = pipe.render_hdr(&queue, &mut scene, camera, [64, 32])?;
    let sample = |tex: &w::Texture, x: u32| -> Result<[f32; 3]> {
        let texel: [u8; 8] = crate::support::read_texel(&device, &queue, tex, [x, 16])?;
        let f16 = |b: [u8; 2]| -> f32 {
            let bits = u16::from_le_bytes(b);
            let sign = f32::from_bits(u32::from(bits & 0x8000) << 16);
            let exp = i32::from((bits >> 10) & 0x1f);
            let mant = u32::from(bits & 0x03ff);
            let mag = if exp == 0 {
                (mant as f32) * 2f32.powi(-24)
            } else {
                (1.0 + mant as f32 / 1024.0) * 2f32.powi(exp - 15)
            };
            if sign.is_sign_negative() { -mag } else { mag }
        };
        Ok([
            f16([texel[0], texel[1]]),
            f16([texel[2], texel[3]]),
            f16([texel[4], texel[5]]),
        ])
    };
    let p_red = sample(&pipe.renderer.screen.hdr_texture, 12)?;
    let p_green = sample(&pipe.renderer.screen.hdr_texture, 25)?;
    let p_blue = sample(&pipe.renderer.screen.hdr_texture, 38)?;
    let p_yellow = sample(&pipe.renderer.screen.hdr_texture, 51)?;
    assert!(
        p_red[0] > 0.2 && p_red[1] < 0.02 && p_red[2] < 0.02,
        "red={p_red:?}"
    );
    assert!(
        p_green[1] > 0.2 && p_green[0] < 0.02 && p_green[2] < 0.02,
        "green={p_green:?}"
    );
    assert!(
        p_blue[2] > 0.2 && p_blue[0] < 0.02 && p_blue[1] < 0.02,
        "blue={p_blue:?}"
    );
    assert!(
        p_yellow[0] > 0.2 && p_yellow[1] > 0.2 && p_yellow[2] < 0.02,
        "yellow={p_yellow:?}"
    );

    // Verify original secondary bucket 1x1 mip tail (cyan) via a high-frequency tiled quad.
    let mut tiled_uvs = Vec::with_capacity(4);
    for uv in [[0., 0.], [32., 0.], [32., 32.], [0., 32.]] {
        tiled_uvs.push(uv);
    }
    let mip_quad = Geometry::new_with_attributes(
        quad.vertices().to_vec(),
        quad.indices().to_vec(),
        vela::geometry::VertexAttributes {
            uvs: Some(tiled_uvs.into()),
            ..Default::default()
        },
    )?;
    let mut mip_scene = Scene::new();
    mip_scene.background = Vec3::ZERO;
    mip_scene
        .add("sky")
        .with(HemisphereLight::new(Vec3::ONE, Vec3::ONE, 1.0));
    let mip_cam = mip_scene
        .add("cam")
        .at(0., 0., 5.)
        .with(Camera::orthographic(4., 0.1, 20.))
        .id();
    mip_scene.add("far_mip").with(
        Mesh::new(
            mip_quad,
            Material {
                color: Vec3::ONE,
                roughness: 1.0,
                ..Default::default()
            },
        )
        .with_material_id(1),
    );
    let _hdr = pipe.render_hdr(&queue, &mut mip_scene, mip_cam, [64, 32])?;
    let p_cyan = sample(&pipe.renderer.screen.hdr_texture, 32)?;
    assert!(
        p_cyan[1] > 0.2 && p_cyan[2] > 0.2 && p_cyan[0] < 0.02,
        "1x1 mip should sample cyan, got {p_cyan:?}"
    );
    Ok(())
}
