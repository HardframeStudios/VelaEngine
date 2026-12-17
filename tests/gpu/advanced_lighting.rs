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
