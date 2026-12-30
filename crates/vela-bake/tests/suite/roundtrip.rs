use anyhow::{Context, Result};
use vela::{
    asset::{Asset, read::indices_valid},
    prelude::*,
};
use vela_bake::Bake;

#[cfg(feature = "png")]
#[test]
fn wrapped_mips_and_parallel_blocks() -> Result<()> {
    use image::{Rgba, Rgba32FImage};
    use texture_compressor::{Effort, Format, ImageView, Settings, encode_into};
    use vela_bake::maps::{coverage_scale, encode_bc, repeat_half};
    let row = Rgba32FImage::from_fn(8, 1, |x, _| Rgba([f32::from(x == 0); 4]));
    let mip = repeat_half(&row);
    assert_eq!(mip.get_pixel(3, 0)[3], 0.125);
    assert!(coverage_scale(&mip, 0.5, 0.25) > 1.);
    let rgba: Vec<_> = (0..256 * 257 * 4).map(|i| (i * 37) as u8).collect();
    let mut serial = vec![0; 64 * 65 * 16];
    let mut parallel = serial.clone();
    for format in [Format::Bc5, Format::Bc7] {
        let settings = Settings::new(format, Effort::Fast);
        encode_into(
            ImageView::rgba8(&rgba, 256, 257, 1024)?,
            &settings,
            &mut serial,
        )?;
        encode_bc(&rgba, 256, 257, &settings, &mut parallel)?;
        assert_eq!(serial, parallel);
    }
    Ok(())
}

#[cfg(all(feature = "texture-buckets", feature = "png"))]
#[test]
fn resolution_buckets_preserve_references_and_legacy_files() -> Result<()> {
    use image::RgbaImage;
    use vela::asset::{BUCKET, Slot, Surface};
    let maps = [
        RgbaImage::new(32, 32),
        RgbaImage::new(4, 4),
        RgbaImage::new(8, 8),
    ];
    let mut bake = Bake {
        materials: [1, 2, 3, 1, 0]
            .map(|id| Surface {
                maps: [id, 0, 0, 0],
                ..Surface::default()
            })
            .into(),
        ..Bake::default()
    };
    vela_bake::maps::bucket(&mut bake, Slot::Base, &maps)?;
    let mut bytes = bake.encode()?;
    let asset = Asset::read(&bytes)?;
    assert_eq!(asset.images[0].as_ref().context("small")?.header.width, 8);
    assert_eq!(asset.images[5].as_ref().context("large")?.header.width, 32);
    assert_eq!(
        asset
            .materials
            .iter()
            .map(|s| s.maps[0])
            .collect::<Vec<_>>(),
        [BUCKET | 1, 1, 2, BUCKET | 1, 0]
    );
    bytes[4] = 1;
    assert!(Asset::read(&bytes).is_err());
    let mut single = Bake::default();
    vela_bake::maps::bucket(&mut single, Slot::Base, &maps[..1])?;
    assert_eq!(single.encode()?[4], 1);
    Ok(())
}

#[test]
fn meshlets_recover_each_original_triangle() -> Result<()> {
    let source = Geometry::sphere_geometry(1., 32, 16)?;
    let bake = Bake {
        geometries: vec![source.clone()],
        ..Bake::default()
    };
    let bytes = bake.encode()?;
    assert_eq!(bytes, bake.encode()?);
    #[cfg(feature = "async-asset")]
    {
        let cache = vela::asset::cache::ResourceCache::default();
        let a = cache.decode(bytes.clone())?;
        let b = cache.decode(bytes.clone())?;
        assert_eq!(a.geometries[0].key(), b.geometries[0].key());
    }
    let unaligned = [&[1][..], &bytes].concat();
    let asset = Asset::read(&unaligned[1..])?;
    let mesh = &asset.geometries[0];
    let clusters = mesh.clusters().context("meshlets")?;
    assert!(clusters.len() > 1);
    let sources = clusters.source_triangles.as_deref().context("source IDs")?;
    assert_eq!(sources.len() * 3, source.indices().len());
    let mut seen = vec![false; sources.len()];
    for (&face, tri) in sources.iter().zip(mesh.indices().as_chunks::<3>().0) {
        assert!(!std::mem::replace(&mut seen[face as usize], true));
        let original = source.indices().as_chunks::<3>().0[face as usize];
        assert_eq!(
            tri.map(|i| mesh.vertices()[i as usize].position),
            original.map(|i| source.vertices()[i as usize].position)
        );
    }
    let offset = bytes.len() - 8 * sources.len();
    for shift in [0, 9, 18, 23] {
        let mut bad = bytes.clone();
        bad[offset..offset + 4].copy_from_slice(&(511u32 << shift).to_le_bytes());
        assert!(Asset::read(&bad).is_err());
    }
    for i in [0, 4, 8, 12, 16, 20, 24] {
        let mut bad = bytes.clone();
        bad[i..i + 4].fill(255);
        assert!(Asset::read(&bad).is_err());
    }
    assert!(Asset::read(&bytes[..bytes.len() - 1]).is_err());
    assert!(Asset::read(&[&bytes[..], &[0]].concat()).is_err());
    Ok(())
}

#[test]
fn index_validation_matches_scalar_including_tails() {
    let words = [
        0,
        1,
        2,
        3,
        4,
        3,
        1,
        2,
        0,
        4,
        8,
        9,
        1,
        3,
        1,
        0,
        7,
        0,
        u32::MAX,
    ];
    for lane in 0..words.len() {
        let mut invalid = [1; 19];
        invalid[lane] = u32::MAX;
        assert!(!indices_valid(&invalid, u32::MAX));
    }
    for len in 0..=words.len() {
        for limit in [0, 1, 4, 5, u32::MAX] {
            assert_eq!(
                indices_valid(&words[..len], limit),
                words[..len].iter().all(|&i| i < limit)
            );
        }
    }
}

#[cfg(feature = "obj")]
#[test]
fn obj_groups() -> Result<()> {
    let bake = Bake::obj(b"v 0 0 0\nv 1 0 0\nv 0 1 0\no A\nf 1 2 3\no B\nf 3 2 1\n")?;
    let bytes = bake.encode()?;
    let asset = Asset::read(&bytes)?;
    let mut scene = Scene::new();
    asset.instantiate(&mut scene)?;
    assert_eq!(scene.iter::<Mesh>().count(), 2);
    assert!(scene.get_object_by_name("B").is_some());
    Ok(())
}

/// Glass took the free value of the word, so the format stays as it is.
#[test]
fn every_alpha_mode_survives_the_file() -> Result<()> {
    let mut bake = Bake {
        materials: [0, 1, 2, 3]
            .map(|alpha| vela::asset::Surface {
                alpha,
                ..Default::default()
            })
            .into(),
        ..Bake::default()
    };
    let bytes = bake.encode()?;
    let read = Asset::read(&bytes)?;
    let modes: Vec<u32> = read.materials.iter().map(|m| m.alpha).collect();
    assert_eq!(modes, [0, 1, 2, 3]);
    bake.materials[3].alpha = 4;
    assert!(bake.encode().is_err());
    Ok(())
}

#[cfg(feature = "png")]
#[test]
fn array_layers_interleave_by_mip_and_borrow_the_file() -> Result<()> {
    use image::{Rgba, RgbaImage};
    use vela::asset::{Slot, Surface};
    use vela_bake::maps::compress;
    let src =
        [[250, 33, 80, 255], [50, 100, 220, 127]].map(|c| RgbaImage::from_pixel(7, 11, Rgba(c)));
    let mut bake = Bake {
        materials: vec![Surface {
            maps: [2, 0, 0, 0],
            ..Surface::default()
        }],
        ..Bake::default()
    };
    bake.textures[0] = Some(compress(Slot::Base, &src)?);
    let bytes = bake.encode()?;
    let asset = Asset::read(&bytes)?;
    let image = asset.images[0].as_ref().context("base")?;
    assert_eq!(
        (image.header.width, image.header.height, image.header.layers),
        (8, 12, 2)
    );
    for (layer, src) in src.iter().enumerate() {
        let single = compress(Slot::Base, std::slice::from_ref(src))?;
        let mut data = single.bytes.as_slice();
        for mip in &image.levels {
            assert!(bytes.as_ptr_range().contains(&mip.as_ptr()));
            let n = mip.len() / 2;
            assert_eq!(&mip[layer * n..][..n], &data[..n]);
            data = &data[n..];
        }
        assert!(data.is_empty());
    }
    bake.materials[0].maps[0] = 3;
    assert!(bake.encode().is_err());
    Ok(())
}

#[cfg(feature = "hdr")]
#[test]
fn compressed_furnace_keeps_hdr_in_all_faces_and_mips() -> Result<()> {
    use texture_compressor::{Format, decode_bc6h};
    use vela::asset::Slot;
    let i = Slot::Environment as usize;
    let mut bake = Bake::default();
    bake.textures[i] = Some(vela_bake::environment::compress(
        &[[4., 1., 0.5]],
        [1, 1],
        8,
        16,
    )?);
    let bytes = bake.encode()?;
    let asset = Asset::read(&bytes)?;
    assert!(asset.diffuse.context("SH")?[0][0] > 1.);
    let cube = asset.images[i].as_ref().context("probe")?;
    assert_eq!(
        cube.levels.iter().map(|v| v.len()).collect::<Vec<_>>(),
        [384, 96, 96, 96]
    );
    for block in cube.levels.iter().flat_map(|mip| mip.as_chunks::<16>().0) {
        let rgb = decode_bc6h(block, Format::Bc6hUf16)?[0];
        for (actual, expected) in rgb.into_iter().zip([0x4400, 0x3c00, 0x3800]) {
            assert!(actual.abs_diff(expected) < 50, "{rgb:x?}");
        }
    }
    Ok(())
}

#[cfg(feature = "gltf")]
#[test]
fn embedded_gltf_and_glb_share_mesh_and_materials() -> Result<()> {
    use base64::{Engine, engine::general_purpose::STANDARD};
    use image::ImageEncoder;
    use vela_bake::gltf::import;
    let mut png = Vec::with_capacity(256);
    image::codecs::png::PngEncoder::new(&mut png).write_image(
        &[128; 60],
        5,
        3,
        image::ExtendedColorType::Rgba8,
    )?;
    let mut bin = Vec::with_capacity(64);
    bin.extend_from_slice(bytemuck::cast_slice(&[
        0f32, 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 1.,
    ]));
    bin.extend([0, 1, 2, 0]);
    let json=r#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":64@URI@}],
    "bufferViews":[{"buffer":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":24},{"buffer":0,"byteOffset":60,"byteLength":3}],
    "accessors":[{"bufferView":0,"componentType":5126,"type":"VEC3","count":3,"min":[0,0,0],"max":[1,1,0]},{"bufferView":1,"componentType":5126,"type":"VEC2","count":3},{"bufferView":2,"componentType":5121,"type":"SCALAR","count":3}],
    "images":[{"uri":"data:image/png;base64,@PNG@"}],"textures":[{"source":0}],
    "materials":[{"doubleSided":true,"normalTexture":{"index":0},"occlusionTexture":{"index":0},"pbrMetallicRoughness":{"baseColorTexture":{"index":0},"metallicRoughnessTexture":{"index":0}}}],
    "meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},"indices":2,"material":0}]}],
    "nodes":[{"translation":[1,2,3],"children":[1,2]},{"mesh":0,"name":"A"},{"mesh":0,"name":"B"}],"scenes":[{"nodes":[0]}],"scene":0}"#.replace("@PNG@",&STANDARD.encode(png));
    let text = json.replace(
        "@URI@",
        &format!(
            r#", "uri":"data:application/octet-stream;base64,{}""#,
            STANDARD.encode(&bin)
        ),
    );
    let baked = import(text.as_bytes(), None)?.encode()?;
    // All four slots must agree on a single UV stream. The extension overrides
    // the fallback set; rotate (1,0) after scaling, before applying the offset.
    let transformed = text
        .replace(r#""asset":"#, r#""extensionsRequired":["KHR_texture_transform"],"extensionsUsed":["KHR_texture_transform"],"asset":"#)
        .replace(r#""TEXCOORD_0":1"#, r#""TEXCOORD_1":1"#)
        .replace(r#"{"index":0}"#, r#"{"index":0,"extensions":{"KHR_texture_transform":{"texCoord":1,"rotation":1.57079632679,"offset":[0.25,0.5],"scale":[2,3]}}}"#);
    let rotated = import(transformed.as_bytes(), None)?;
    let uvs = rotated.geometries[0].uvs().context("transformed UVs")?;
    for (actual, expected) in uvs.iter().zip([[0.25, 0.5], [0.25, -1.5], [3.25, 0.5]]) {
        assert!(Vec2::from_array(*actual).abs_diff_eq(Vec2::from_array(expected), 1e-6));
    }
    // The first texture in the text is the normal map. Another set or another
    // scale costs only that map.
    for (from, to) in [
        (r#""texCoord":1"#, r#""texCoord":0"#),
        (r#""scale":[2,3]"#, r#""scale":[2,4]"#),
    ] {
        let conflicting = import(transformed.replacen(from, to, 1).as_bytes(), None)?;
        assert_eq!(conflicting.materials[0].maps, [1, 0, 1, 0]);
        assert_eq!(conflicting.warnings.len(), 1);
        assert_eq!(conflicting.geometries[0].uvs(), Some(uvs));
    }
    let mut chunk = json.replace("@URI@", "").into_bytes();
    chunk.resize(chunk.len().next_multiple_of(4), b' ');
    let size = 28 + chunk.len() + bin.len();
    let mut glb = Vec::with_capacity(size);
    glb.extend_from_slice(bytemuck::cast_slice(&[
        0x46546c67u32,
        2,
        size as u32,
        chunk.len() as u32,
        0x4e4f534a,
    ]));
    glb.extend(chunk);
    glb.extend_from_slice(bytemuck::cast_slice(&[64u32, 0x004e4942]));
    glb.extend(bin);
    assert_eq!(baked, import(&glb, None)?.encode()?);
    assert!(import(&glb[..12], None).is_err());
    assert!(import(b"glTF\x02\0\0\0\0\0\0\0", None).is_err());
    assert!(import(br#"{"asset":{"version":"2.0"},"images":[{}]}"#, None).is_err());
    let asset = Asset::read(&baked)?;
    assert_eq!(asset.geometries.len(), 1);
    assert_eq!(asset.materials[0].maps, [1, 1, 1, 0]);
    assert_eq!(
        asset.images[0]
            .as_ref()
            .context("base")?
            .levels
            .iter()
            .map(|x| x.len())
            .collect::<Vec<_>>(),
        [32, 16, 16, 16]
    );
    let mut scene = Scene::new();
    let ids = asset.instantiate(&mut scene)?;
    scene.update_world();
    assert_eq!(scene.parent(ids[2])?, Some(ids[0]));
    assert_eq!(
        scene
            .world_matrix(ids[1])
            .context("world")?
            .transform_point3(Vec3::ZERO),
        Vec3::new(1., 2., 3.)
    );
    assert_eq!(
        scene.get::<Mesh>(ids[1]).context("A")?.geometry.key(),
        scene.get::<Mesh>(ids[2]).context("B")?.geometry.key()
    );
    let last = glb.len() - 2;
    glb[last] = 3;
    assert!(import(&glb, None).is_err());
    assert!(import(text.replace("[1,2]", "[0,2]").as_bytes(), None).is_err());
    Ok(())
}

#[cfg(any(feature = "profile-astc", feature = "profile-etc2"))]
#[test]
fn mobile_profiles_keep_rgba_mips_and_validate_tags() -> Result<()> {
    use image::{Rgba, RgbaImage};
    use vela::asset::{Header, Profile, Slot};
    let layers = [RgbaImage::from_pixel(7, 5, Rgba([10, 30, 230, 83]))];
    let profiles = [
        #[cfg(feature = "profile-astc")]
        Profile::Astc,
        #[cfg(feature = "profile-etc2")]
        Profile::Etc2,
    ];
    for profile in profiles {
        let mut bake = Bake {
            profile,
            ..Bake::default()
        };
        bake.textures[0] = Some(vela_bake::maps::compress_profile(
            Slot::Base,
            &layers,
            profile,
        )?);
        let mut data = bake.encode()?;
        let asset = Asset::read(&data)?;
        let image = asset.images[0].as_ref().context("base")?;
        assert_eq!(image.header.profile(), Some(profile));
        assert_eq!(
            image.levels.iter().map(|m| m.len()).collect::<Vec<_>>(),
            [64, 16, 16, 16]
        );
        let block = image.levels[3];
        match profile {
            Profile::Astc => {
                let bits = u128::from_le_bytes(block.try_into()?);
                assert_eq!(bits & 2047, 0x42);
                assert_eq!((bits >> 13) & 15, 12);
                assert_eq!(
                    (bits >> 17) as u64,
                    u64::from_le_bytes([10, 10, 30, 30, 230, 230, 83, 83])
                );
            }
            Profile::Etc2 => {
                assert_eq!(block[0], 83);
                assert_eq!(block[1], 0);
                assert_eq!(block[11] & 3, 0);
            }
            Profile::Bc | Profile::Plain => anyhow::bail!("wrong profile"),
        }
        data[size_of::<Header>() + 1] = 99;
        assert!(Asset::read(&data).is_err());
    }
    Ok(())
}

#[cfg(feature = "gltf")]
#[test]
fn normal_y_conversion() {
    for len in 0..65 {
        let mut rgba: Vec<_> = (0..len).collect();
        let mut expected = rgba.clone();
        for p in expected.as_chunks_mut::<4>().0 {
            p[1] = 255 - p[1];
        }
        vela_bake::gltf::materials::flip_green(&mut rgba);
        assert_eq!(rgba, expected);
    }
}

#[cfg(feature = "scene")]
#[test]
fn scene_components_round_trip() -> Result<()> {
    use vela::asset::{Node, components::*};
    let mut bake = Bake::default();
    for (kind, value, params) in [
        (CAMERA, 55., [0.01, 100.]),
        (SUN, 3., [0.01, 0.]),
        (POINT, 8., [0., 0.]),
        (SPOT, 6., [0.5, 0.1]),
        (AREA, 10., [2., 1.]),
        (WORLD, 0.1, [0., 0.]),
        (VIEW_COLOR, -1.25, [1.05, 0.]),
    ] {
        let color = if kind == VIEW_COLOR {
            [
                ViewTransform::Agx as u32 as f32,
                ViewLook::MediumHighContrast as u32 as f32,
                0.,
            ]
        } else {
            [1f32, 0.5, 0.]
        };
        let node = Node::default();
        let component = Component {
            node: u32::try_from(bake.nodes.len() + 1)?,
            kind: vela::asset::components::ComponentKind::from_code(kind),
            color,
            value,
            params,
            aspect: f32::from(kind == CAMERA),
        };
        component.validate(&node)?;
        bake.nodes.push((node, "obj".to_owned()));
        bake.components.push(component);
    }
    let mut data = bake.encode()?;
    let asset = Asset::read(&data)?;
    assert_eq!(asset.components, bake.components);
    let mut scene = Scene::new();
    let objects = asset.instantiate(&mut scene)?;
    assert_eq!(scene.iter::<Camera>().count(), 1);
    assert_eq!(scene.iter::<PointLight>().count(), 1);
    assert_eq!(scene.iter::<SpotLight>().count(), 1);
    assert_eq!(scene.iter::<RectAreaLight>().count(), 1);
    let area = scene.get::<RectAreaLight>(objects[4]).context("area")?;
    assert_eq!((area.width, area.height, area.intensity), (2., 1., 10.));
    assert_eq!(scene.iter::<HemisphereLight>().count(), 1);
    let cm = asset.color_management().context("color management")?;
    assert_eq!(
        cm,
        ColorManagement {
            view_transform: ViewTransform::Agx,
            look: ViewLook::MediumHighContrast,
            exposure: -1.25,
            gamma: 1.05,
        }
    );
    assert_eq!(scene.get::<ColorManagement>(objects[6]), Some(&cm));
    assert_eq!(
        scene.get::<Component>(objects[4]),
        Some(&asset.components[4])
    );
    assert_eq!(
        scene
            .get::<DirectionalLight>(objects[1])
            .context("sun")?
            .target,
        Vec3::NEG_Z
    );
    #[cfg(feature = "async-asset")]
    assert_eq!(
        vela::asset::cache::ResourceCache::default()
            .decode(data.clone())?
            .components,
        asset.components
    );
    let offset = data.len() - size_of::<Component>();
    data[offset..offset + 4].fill(0);
    assert!(Asset::read(&data).is_err());
    assert!(Asset::read(&data[..offset]).is_err());
    Ok(())
}

#[cfg(feature = "scene")]
#[test]
fn gltf_scene_cameras_and_punctual_lights_round_trip() -> Result<()> {
    let gltf_json = r#"{
        "asset": { "version": "2.0" },
        "extensionsUsed": ["KHR_lights_punctual"],
        "extensions": {
            "KHR_lights_punctual": {
                "lights": [
                    { "name": "Sun", "type": "directional", "color": [1.0, 0.9, 0.8], "intensity": 4.0 },
                    { "name": "Bulb", "type": "point", "color": [0.2, 0.6, 1.0], "intensity": 12.0 },
                    { "name": "Lamp", "type": "spot", "color": [1.0, 0.5, 0.25], "intensity": 20.0,
                      "spot": { "innerConeAngle": 0.2, "outerConeAngle": 0.5 } }
                ]
            }
        },
        "cameras": [
            { "name": "MainCam", "type": "perspective",
              "perspective": { "aspectRatio": 1.5, "yfov": 1.0471976, "znear": 0.1, "zfar": 250.0 } }
        ],
        "nodes": [
            { "name": "Rig", "translation": [2.0, 3.0, 4.0], "children": [1, 2, 3, 4] },
            { "name": "CamNode", "translation": [0.0, 1.0, 0.0], "camera": 0 },
            { "name": "SunNode", "extensions": { "KHR_lights_punctual": { "light": 0 } } },
            { "name": "PointNode", "translation": [1.0, 0.0, -2.0], "extensions": { "KHR_lights_punctual": { "light": 1 } } },
            { "name": "SpotNode", "translation": [-1.0, 2.0, 0.0], "extensions": { "KHR_lights_punctual": { "light": 2 } } }
        ],
        "scenes": [{ "nodes": [0] }],
        "scene": 0
    }"#;
    let bake = vela_bake::gltf::import(gltf_json.as_bytes(), None)?;
    assert_eq!(bake.components.len(), 4);
    let data = bake.encode()?;
    let asset = Asset::read(&data)?;
    let mut scene = Scene::new();
    asset.instantiate(&mut scene)?;
    scene.update_world();

    let (cam_id, cam) = scene.iter::<Camera>().next().context("camera")?;
    let cam_pos = Vec3::from(scene.slot_world(cam_id).context("cam world")?.translation);
    assert!((cam_pos - Vec3::new(2.0, 4.0, 4.0)).length() < 1e-4);
    assert!(
        matches!(cam.projection, vela::view::Projection::Perspective { fov } if (fov - 60.0).abs() < 1e-3)
    );
    assert!((cam.near - 0.1).abs() < 1e-5);
    assert!((cam.far - 250.0).abs() < 1e-3);

    let (_, sun) = scene.iter::<DirectionalLight>().next().context("sun")?;
    assert!((sun.intensity - 4.0).abs() < 1e-4);
    assert!((sun.color - Vec3::new(1.0, 0.9, 0.8)).length() < 1e-4);

    let (pt_id, pt) = scene.iter::<PointLight>().next().context("point")?;
    let pt_pos = Vec3::from(scene.slot_world(pt_id).context("pt world")?.translation);
    assert!((pt_pos - Vec3::new(3.0, 3.0, 2.0)).length() < 1e-4);
    assert!((pt.intensity - 12.0).abs() < 1e-3);

    let (_, sp) = scene.iter::<SpotLight>().next().context("spot")?;
    assert!((sp.intensity - 20.0).abs() < 1e-3);
    assert!((sp.angle - 0.5).abs() < 1e-4);
    assert!((sp.penumbra - 0.6).abs() < 1e-4);
    Ok(())
}

#[test]
fn vela_v5_dag_and_instantiate_with_lods_roundtrip() -> Result<()> {
    let fine = Geometry::sphere_geometry(1.0, 16, 8)?;
    let coarse = Geometry::sphere_geometry(1.0, 8, 4)?;
    let bake = Bake {
        build_dag: true,
        materials: vec![vela::asset::Surface::default()],
        geometries: vec![fine, coarse],
        nodes: vec![
            (
                vela::asset::Node {
                    geometry: 1,
                    material: 1,
                    ..Default::default()
                },
                "Hero".into(),
            ),
            (
                vela::asset::Node {
                    geometry: 2,
                    material: 1,
                    ..Default::default()
                },
                "Hero_LOD1".into(),
            ),
        ],
        ..Bake::default()
    };
    let bytes = bake.encode()?;
    let asset = Asset::read(&bytes)?;
    let dag = asset.geometries[0]
        .dag()
        .context("expected serialized ClusterDag")?;
    assert!(!dag.clusters.is_empty());
    assert!(!dag.groups.is_empty());
    assert!(!dag.tiles.is_empty());
    assert!(
        dag.cluster_uvs(0)
            .context("missing offline UVs")?
            .any(|uv| uv != [0.; 2])
    );
    #[cfg(feature = "async-asset")]
    {
        let cache = vela::asset::cache::ResourceCache::default();
        let mut flat = bake;
        flat.build_dag = false;
        let indexed = cache.decode(flat.encode()?)?;
        let virtualized = cache.decode(bytes.clone())?;
        assert!(indexed.geometries[0].dag().is_none());
        assert_eq!(virtualized.geometries[0].dag(), Some(dag));
    }

    let mut scene = vela::scene::Scene::new();
    let objs = asset.instantiate_with_lods(&mut scene, &[0.05])?;
    let hero_mesh = scene
        .get::<vela::geometry::Mesh>(objs[0])
        .context("hero mesh")?;
    assert_eq!(hero_mesh.lods().count(), 1);
    assert_eq!(
        objs[1], objs[0],
        "folded LOD carrier slot must redirect to the live base handle"
    );
    assert!(scene.contains(objs[1]));
    assert_eq!(scene.iter::<vela::geometry::Mesh>().count(), 1);

    let mut scene2 = vela::scene::Scene::new();
    let res = asset.instantiate_with_lod_options(
        &mut scene2,
        vela::asset::LodInstantiateOptions {
            thresholds: &[vela::asset::LodTierThreshold::RelativeToRadius(0.1)],
            bias: 1.5,
            tier_biases: &[2.0],
        },
    )?;
    assert_eq!(res.attached_levels, 1);
    assert_eq!(res.objects[0], Some(res.resolved[0]));
    assert_eq!(res.objects[1], None);
    assert_eq!(res.resolved[1], res.resolved[0]);
    let hero2 = scene2
        .get::<vela::geometry::Mesh>(res.resolved[0])
        .context("hero2 mesh")?;
    let expected_err = (0.1 * hero2.radius.max(1e-4)) / (1.5 * 2.0);
    let actual_err = hero2.lods().next().context("lod1")?.0;
    assert!(
        (actual_err - expected_err).abs() < 1e-5,
        "expected radius-relative biased error {expected_err}, got {actual_err}"
    );
    Ok(())
}

#[cfg(all(feature = "profile-bc", feature = "png"))]
#[test]
fn bc1_codec_halves_opaque_albedo_payload() -> Result<()> {
    use image::{Rgba, RgbaImage};
    use vela::asset::{ImageCodec, Profile, Slot};
    let img = RgbaImage::from_pixel(16, 16, Rgba([200, 120, 60, 255]));
    let bc7 = vela_bake::maps::compress_layers_with_options(
        Slot::Base,
        &[&img],
        &vela_bake::maps::CompressOptions {
            profile: Profile::Bc,
            effort: vela_bake::BakeEffort::Fast.to_compressor(),
            masks: &[],
            toksvig_in: None,
            toksvig_strength: 0.0,
            compress_bc1: false,
        },
        None,
    )?;
    let bc1 = vela_bake::maps::compress_layers_with_options(
        Slot::Base,
        &[&img],
        &vela_bake::maps::CompressOptions {
            profile: Profile::Bc,
            effort: vela_bake::BakeEffort::Fast.to_compressor(),
            masks: &[],
            toksvig_in: None,
            toksvig_strength: 0.0,
            compress_bc1: true,
        },
        None,
    )?;
    assert_eq!(bc1.header.codec(), Some(ImageCodec::Bc1));
    assert_eq!(bc1.bytes.len() * 2, bc7.bytes.len());
    let mut bake = Bake {
        materials: vec![vela::asset::Surface {
            maps: [1, 0, 0, 0],
            ..Default::default()
        }],
        ..Bake::default()
    };
    bake.textures[0] = Some(bc1);
    let encoded = bake.encode()?;
    let asset = Asset::read(&encoded)?;
    assert_eq!(
        asset.images[0]
            .as_ref()
            .context("bc1 image")?
            .header
            .codec(),
        Some(ImageCodec::Bc1)
    );
    Ok(())
}

#[cfg(all(feature = "texture-buckets-4", feature = "png"))]
#[test]
fn four_resolution_buckets_eliminate_upscale_waste() -> Result<()> {
    use image::RgbaImage;
    use vela::asset::{BUCKET_FLAGS, Slot, Surface};
    let maps = [
        RgbaImage::new(4, 4),
        RgbaImage::new(8, 8),
        RgbaImage::new(16, 16),
        RgbaImage::new(32, 32),
    ];
    let mut bake = Bake {
        materials: [1, 2, 3, 4]
            .map(|id| Surface {
                maps: [id, 0, 0, 0],
                ..Surface::default()
            })
            .into(),
        ..Bake::default()
    };
    vela_bake::maps::bucket_with_options(
        &mut bake,
        Slot::Base,
        &maps,
        (vela_bake::BakeEffort::Fast.to_compressor(), false, 4),
        vela_bake::maps::ToksvigArgs {
            input: None,
            strength: 0.0,
            output: None,
        },
    )?;
    for tier in 0..4 {
        let tex = bake.textures[tier * 5].as_ref().context("tier texture")?;
        assert_eq!(tex.upscale_waste_bytes, 0);
        assert_eq!(tex.header.width, 4 << tier);
    }
    let bytes = bake.encode()?;
    let asset = Asset::read(&bytes)?;
    let ids: Vec<u32> = asset.materials.iter().map(|s| s.maps[0]).collect();
    assert_eq!(
        ids,
        vec![
            1 | BUCKET_FLAGS[0],
            1 | BUCKET_FLAGS[1],
            1 | BUCKET_FLAGS[2],
            1 | BUCKET_FLAGS[3],
        ]
    );
    Ok(())
}

#[cfg(all(feature = "profile-bc", feature = "texture-buckets", feature = "scene"))]
#[test]
fn bc1_splits_opaque_and_alpha_buckets_and_validates_sidecar() -> Result<()> {
    use image::{Rgba, RgbaImage};
    use vela::asset::{
        Asset, ImageCodec, Node, Profile, Slot, Surface,
        components::{AREA, ActiveCamera, CAMERA, Component, ViewLook, ViewTransform},
    };
    use vela_bake::{
        Bake,
        gltf_scene::import_vela_scene_json,
        maps::{ToksvigArgs, bucket_with_options, is_layer_opaque_scalar, is_layer_opaque_simd},
    };

    // 1. SIMD vs scalar opacity scan parity across unaligned widths and single-alpha pixels.
    let mut img_ok = RgbaImage::from_pixel(37, 19, Rgba([120, 80, 40, 255]));
    assert!(is_layer_opaque_simd(&img_ok));
    assert_eq!(
        is_layer_opaque_simd(&img_ok),
        is_layer_opaque_scalar(&img_ok)
    );
    img_ok.put_pixel(36, 18, Rgba([120, 80, 40, 253]));
    assert!(!is_layer_opaque_simd(&img_ok));
    assert_eq!(
        is_layer_opaque_simd(&img_ok),
        is_layer_opaque_scalar(&img_ok)
    );

    // 2. Opaque + single alpha layer in same resolution tier splits into BC1 + BC7 buckets!
    let mut bake = Bake {
        profile: Profile::Bc,
        ..Bake::default()
    };
    let mut layers = Vec::with_capacity(9);
    for i in 0..8u8 {
        layers.push(RgbaImage::from_pixel(64, 64, Rgba([i * 25, 100, 150, 255])));
        bake.materials.push(Surface {
            maps: [u32::from(i) + 1, 0, 0, 0],
            ..Surface::default()
        });
        bake.material_names.push(format!("opaque_mat_{i}"));
    }
    let mut stencil = RgbaImage::from_pixel(64, 64, Rgba([200, 200, 200, 255]));
    stencil.put_pixel(4, 4, Rgba([200, 200, 200, 128]));
    layers.push(stencil);
    bake.materials.push(Surface {
        maps: [9, 0, 0, 0],
        alpha: 2,
        ..Surface::default()
    });
    bake.material_names.push("door_hermetic_stencil".into());

    bucket_with_options(
        &mut bake,
        Slot::Base,
        &layers,
        (texture_compressor::Effort::Fast, true, 2),
        ToksvigArgs {
            input: None,
            strength: 0.0,
            output: None,
        },
    )?;

    let t0 = bake.textures[0]
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("missing T0"))?;
    let t1 = bake.textures[5]
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("missing T1"))?;
    let codecs = [t0.header.codec(), t1.header.codec()];
    assert!(
        codecs.contains(&Some(ImageCodec::Bc1)) && codecs.contains(&Some(ImageCodec::Default)),
        "expected BC1 opaque bucket + BC7 alpha bucket, got {codecs:?}"
    );
    let bc1_bucket = if t0.header.codec() == Some(ImageCodec::Bc1) {
        t0
    } else {
        t1
    };
    let bc7_bucket = if t0.header.codec() == Some(ImageCodec::Bc1) {
        t1
    } else {
        t0
    };
    assert_eq!(bc1_bucket.header.layers, 8);
    assert_eq!(bc7_bucket.header.layers, 1);
    assert!(
        bc7_bucket
            .bc1_blocked_by
            .iter()
            .any(|s| s == "door_hermetic_stencil")
    );

    // 3. Strict import_vela_scene_json validation + PascalCase enums + active_camera + cast_shadow.
    let mut scene_bake = Bake::default();
    scene_bake.nodes.push((Node::default(), "CamSpawn".into()));
    scene_bake.components.push(Component {
        node: 1,
        kind: vela::asset::components::ComponentKind::from_code(CAMERA),
        color: [0.0; 3],
        value: 60.0,
        params: [0.1, 100.0],
        aspect: 16.0 / 9.0,
    });
    let bad_world = serde_json::json!({ "world": { "intensity": 0.5 } });
    assert!(import_vela_scene_json(&mut scene_bake, &bad_world).is_err());
    let bad_look = serde_json::json!({ "color_management": { "look": "BogusLook" } });
    assert!(import_vela_scene_json(&mut scene_bake, &bad_look).is_err());

    let good = serde_json::json!({
        "active_camera": "CamSpawn",
        "world": { "color": [0.1, 0.12, 0.15], "strength": 0.4 },
        "color_management": {
            "view_transform": "KhronosPbrNeutral",
            "look": "MediumHighContrast",
            "exposure": -0.5,
            "gamma": 1.0
        },
        "area_lights": [{
            "name": "FluorescentTube",
            "position": [0.0, 2.5, 0.0],
            "color": [1.0, 0.95, 0.9],
            "intensity": 12.0,
            "width": 1.2,
            "height": 0.15,
            "range": 10.0,
            "cast_shadow": true
        }]
    });
    import_vela_scene_json(&mut scene_bake, &good)?;
    let mut raw = Vec::new();
    let _ = scene_bake.write(&mut raw)?;
    let parsed = Asset::read(&raw)?;
    assert_eq!(parsed.active_camera_index(), Some(0));
    let area = parsed
        .components
        .iter()
        .find(|c| c.kind_code() == AREA)
        .ok_or_else(|| anyhow::anyhow!("missing area light"))?;
    assert!(area.cast_shadow());
    let cm = parsed
        .components
        .iter()
        .find_map(Component::color_management)
        .ok_or_else(|| anyhow::anyhow!("missing color_management"))?;
    assert_eq!(cm.view_transform, ViewTransform::KhronosPbrNeutral);
    assert_eq!(cm.look, ViewLook::MediumHighContrast);
    let mut scene = vela::prelude::Scene::new();
    let objs = parsed.instantiate(&mut scene)?;
    assert!(scene.get::<ActiveCamera>(objs[0]).is_some());
    let rect_obj = objs[area.node as usize - 1];
    let rect = scene
        .get::<vela::lights::RectAreaLight>(rect_obj)
        .ok_or_else(|| anyhow::anyhow!("missing attached RectAreaLight"))?;
    assert!(rect.cast_shadow);
    Ok(())
}

#[cfg(feature = "scene")]
#[test]
fn scene_sidecar_imports_extra_point_lights_and_shadow_overrides() -> Result<()> {
    use vela::asset::components::POINT;
    let mut bake = vela_bake::Bake::default();
    let sidecar = serde_json::json!({
        "extra_point_lights": [
            {
                "name": "EmergencyTube_01",
                "position": [1.0, 2.5, -4.0],
                "color": [1.0, 0.2, 0.1],
                "intensity": 10.0,
                "range": 12.0,
                "cast_shadow": false
            },
            {
                "name": "BunkerBulb_02",
                "position": [3.0, 2.8, -8.0],
                "power": 60.0,
                "range": 15.0,
                "cast_shadow": true
            }
        ],
        "light_shadows": {
            "EmergencyTube_01": true
        }
    });
    vela_bake::gltf_scene::import_vela_scene_json(&mut bake, &sidecar)?;
    let pts: Vec<_> = bake
        .components
        .iter()
        .filter(|c| c.kind_code() == POINT)
        .collect();
    assert_eq!(pts.len(), 2);
    assert!(
        pts[0].cast_shadow(),
        "light_shadows override must apply to extra_point_lights"
    );
    assert!((pts[0].value - 10.0 * 4.0 * core::f32::consts::PI).abs() < 1e-3);
    assert!(pts[1].cast_shadow());
    assert!((pts[1].value - 60.0).abs() < 1e-3);
    Ok(())
}

#[cfg(feature = "compress-geometry")]
#[test]
fn compressed_geometry_payload_shrinks_roundtrips_and_validates_decoded_length_before_alloc()
-> Result<()> {
    use vela::asset::{
        Asset, AssetError, COMPRESS_SHUFFLE4_DEFLATE, COMPRESSED, CompressedMeshHeader, Header,
        MeshHeader, Node, Surface,
        compress::{shuffle4_simd, unshuffle4_simd},
    };
    use vela::geometry::{Geometry, Vertex};
    use vela::glam::Vec3;

    // Build two realistic curved + beveled geometry-only meshes with normals & custom UVs
    // (mirroring standalone fixture catalogs).
    let basin = Geometry::surface_with_uvs(48, 48, |u, v| {
        let theta = u * std::f32::consts::TAU;
        let phi = v * std::f32::consts::PI * 0.5;
        let n = Vec3::new(phi.sin() * theta.cos(), phi.cos(), phi.sin() * theta.sin()).normalize();
        let pos = Vec3::new(n.x * 0.45, n.y * 0.25 + 0.85, n.z * 0.30);
        (Vertex::new(pos, n), [u * 2.0, v * 1.5])
    })?;
    let cabinet = Geometry::beveled_box(0.8, 0.75, 0.5, 0.008)?;

    let make_bake = |compress: bool| {
        let mut bake = vela_bake::Bake {
            compress_geometry: compress,
            materials: vec![Surface::default()],
            geometries: vec![basin.clone(), cabinet.clone()],
            nodes: vec![
                (
                    Node {
                        parent: 0,
                        geometry: 1,
                        material: 1,
                        ..Node::default()
                    },
                    "basin".into(),
                ),
                (
                    Node {
                        parent: 0,
                        geometry: 2,
                        material: 1,
                        ..Node::default()
                    },
                    "cabinet".into(),
                ),
            ],
            ..vela_bake::Bake::default()
        };
        bake.profile = vela::asset::Profile::Bc;
        bake
    };

    let mut plain_bytes = Vec::new();
    let (plain_asset, plain_stats) = make_bake(false).write_with_stats(&mut plain_bytes)?;
    assert_eq!(plain_stats.packed_bytes, plain_stats.decoded_bytes);

    let mut packed_bytes = Vec::new();
    let (packed_asset, packed_stats) = make_bake(true).write_with_stats(&mut packed_bytes)?;
    assert_eq!(packed_stats.decoded_bytes, plain_stats.decoded_bytes);
    assert!(
        packed_stats.packed_bytes * 2 < packed_stats.decoded_bytes,
        "expected >2x geometry compression ratio, got {} / {}",
        packed_stats.packed_bytes,
        packed_stats.decoded_bytes
    );
    // Exact round-trip parity: vertices, UVs, indices, clusters, and node names match bit-for-bit.
    assert_eq!(packed_asset.nodes.len(), plain_asset.nodes.len());
    for (a, b) in packed_asset.nodes.iter().zip(&plain_asset.nodes) {
        assert_eq!(a.1, b.1);
    }
    assert_eq!(packed_asset.geometries.len(), plain_asset.geometries.len());
    for (g_p, g_u) in packed_asset.geometries.iter().zip(&plain_asset.geometries) {
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(g_p.vertices()),
            bytemuck::cast_slice::<_, u8>(g_u.vertices())
        );
        assert_eq!(g_p.uvs(), g_u.uvs());
        assert_eq!(g_p.indices(), g_u.indices());
        assert_eq!(g_p.bounds().center, g_u.bounds().center);
        assert_eq!(g_p.bounds().half_size, g_u.bounds().half_size);
    }
    assert!(packed_bytes.len() < plain_bytes.len() / 2);

    // Decoded-length limit checked before allocation: tight limit rejects without decompressing.
    assert_eq!(
        Asset::read_with_limit(&packed_bytes, 64).err(),
        Some(AssetError::Size)
    );
    assert!(Asset::read_with_limit(&packed_bytes, packed_stats.decoded_bytes).is_ok());

    // Crafted malicious header claiming 2 GiB decoded_bytes must fail with Size before allocating.
    let mut bomb = packed_bytes.clone();
    let ch_off = size_of::<Header>() + size_of::<Surface>() + size_of::<MeshHeader>();
    let mh: MeshHeader =
        bytemuck::pod_read_unaligned(&bomb[size_of::<Header>() + size_of::<Surface>()..ch_off]);
    assert_ne!(mh.attributes & COMPRESSED, 0);
    let mut ch: CompressedMeshHeader =
        bytemuck::pod_read_unaligned(&bomb[ch_off..ch_off + size_of::<CompressedMeshHeader>()]);
    assert_eq!(ch.codec, COMPRESS_SHUFFLE4_DEFLATE);
    ch.decoded_bytes = 2u32 << 30;
    bomb[ch_off..ch_off + size_of::<CompressedMeshHeader>()]
        .copy_from_slice(bytemuck::bytes_of(&ch));
    assert_eq!(Asset::read(&bomb).err(), Some(AssetError::Size));

    // Corrupted payload bytes must fail cleanly with Geometry.
    let mut corrupt = packed_bytes.clone();
    let pay_off = ch_off + size_of::<CompressedMeshHeader>();
    corrupt[pay_off] ^= 0xFF;
    corrupt[pay_off + 1] ^= 0xAA;
    assert!(Asset::read(&corrupt).is_err());

    // SIMD shuffle4/unshuffle4 round-trip across sizes covering aligned blocks and scalar tails.
    for words in [1usize, 3, 4, 5, 15, 16, 17, 31, 32, 33, 100] {
        let src: Vec<u8> = (0..words * 4)
            .map(|i| (i.wrapping_mul(37) ^ 0xA5) as u8)
            .collect();
        let mut shuf = vec![0u8; src.len()];
        let mut back = vec![0u8; src.len()];
        shuffle4_simd(&src, &mut shuf);
        unshuffle4_simd(&shuf, &mut back);
        assert_eq!(back, src, "shuffle4/unshuffle4 mismatch for {words} words");
    }
    Ok(())
}

#[cfg(feature = "volume")]
#[test]
fn volume_stream_concave_bowl_bake_roundtrip_and_clip() -> Result<()> {
    use vela::{
        asset::{Asset, AssetError, Header, MeshHeader, Node, Surface, VOLUME, VolumeHeader},
        geometry::{
            Geometry, Vertex,
            clip::{ClipPlane, CutFaceStyle, SurfacePart, clip_surface_with_volume},
            volume::tet_signed_det,
        },
        glam::Vec3,
    };

    // Build a closed thin-walled concave bowl with independent seam UVs (UV seams at col=0/col=segs).
    let segs = 16usize;
    let rings = 6usize;
    let mut verts = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();
    // Bottom center outer (0) and inner (1).
    verts.push(Vertex::new(Vec3::new(0.0, 0.0, 0.0), Vec3::NEG_Y));
    uvs.push([0.5, 0.0]);
    verts.push(Vertex::new(Vec3::new(0.0, 0.08, 0.0), Vec3::Y));
    uvs.push([0.5, 0.0]);
    let stride = segs + 1;
    let outer_start = verts.len();
    for r in 0..rings {
        let t = (r + 1) as f32 / rings as f32;
        let y = t * t * 0.6;
        let rad = 0.2 + 0.55 * t.sqrt();
        for c in 0..=segs {
            let a = (c % segs) as f32 / segs as f32 * std::f32::consts::TAU;
            verts.push(Vertex::new(
                Vec3::new(rad * a.cos(), y, rad * a.sin()),
                Vec3::new(a.cos(), 0.0, a.sin()),
            ));
            uvs.push([c as f32 / segs as f32, t]);
        }
    }
    let inner_start = verts.len();
    for r in 0..rings {
        let t = (r + 1) as f32 / rings as f32;
        let y = 0.08 + t * t * 0.52;
        let rad = 0.14 + 0.55 * t.sqrt();
        for c in 0..=segs {
            let a = (c % segs) as f32 / segs as f32 * std::f32::consts::TAU;
            verts.push(Vertex::new(
                Vec3::new(rad * a.cos(), y, rad * a.sin()),
                Vec3::new(-a.cos(), 0.0, -a.sin()),
            ));
            uvs.push([c as f32 / segs as f32, t]);
        }
    }
    let o_at = |r: usize, c: usize| (outer_start + r * stride + c) as u32;
    let i_at = |r: usize, c: usize| (inner_start + r * stride + c) as u32;
    for c in 0..segs {
        indices.extend_from_slice(&[0, o_at(0, c), o_at(0, c + 1)]);
        indices.extend_from_slice(&[1, i_at(0, c + 1), i_at(0, c)]);
    }
    for r in 0..(rings - 1) {
        for c in 0..segs {
            let (oa, ob, oc, od) = (
                o_at(r, c),
                o_at(r, c + 1),
                o_at(r + 1, c + 1),
                o_at(r + 1, c),
            );
            indices.extend_from_slice(&[oa, od, oc, oa, oc, ob]);
            let (ia, ib, ic, id) = (
                i_at(r, c),
                i_at(r, c + 1),
                i_at(r + 1, c + 1),
                i_at(r + 1, c),
            );
            indices.extend_from_slice(&[ia, ic, id, ia, ib, ic]);
        }
    }
    let top = rings - 1;
    for c in 0..segs {
        let (oa, ob, ia, ib) = (
            o_at(top, c),
            o_at(top, c + 1),
            i_at(top, c),
            i_at(top, c + 1),
        );
        indices.extend_from_slice(&[oa, ia, ib, oa, ib, ob]);
    }
    let bowl = Geometry::new(verts, indices)?.with_uvs(uvs)?;

    // Test both uncompressed and COMPRESSED + VOLUME round-trips!
    for compress in [false, true] {
        let mut bake = Bake {
            build_volume: true,
            compress_geometry: compress,
            ..Default::default()
        };
        bake.materials.push(Surface::default());
        bake.geometries.push(bowl.clone());
        bake.nodes.push((
            Node {
                geometry: 1,
                material: 1,
                ..Node::default()
            },
            "bowl".into(),
        ));
        let mut bytes = Vec::new();
        bake.write(&mut bytes)?;

        let asset = Asset::read(&bytes)?;
        let vol = asset
            .volume(0)
            .ok_or_else(|| anyhow::anyhow!("missing baked volume (compress={compress})"))?;
        assert!(!vol.tetrahedra.is_empty());
        let loaded_pos: Vec<[f32; 3]> = asset.geometries[0]
            .vertices()
            .iter()
            .map(|v| v.position)
            .collect();
        vol.validate(&loaded_pos)?;
        // Verify total tetrahedral volume matches bowl signed surface volume!
        let tet_vol: f64 = vol
            .tetrahedra
            .iter()
            .map(|&t| {
                let p = |i: u32| vol.position(&loaded_pos, i).unwrap_or([0.0; 3]);
                tet_signed_det(p(t[0]), p(t[1]), p(t[2]), p(t[3])) / 6.0
            })
            .sum();
        let surf_vol: f64 = asset.geometries[0]
            .indices()
            .as_chunks::<3>()
            .0
            .iter()
            .map(|tri| {
                let a = Vec3::from(loaded_pos[tri[0] as usize]).as_dvec3();
                let b = Vec3::from(loaded_pos[tri[1] as usize]).as_dvec3();
                let c = Vec3::from(loaded_pos[tri[2] as usize]).as_dvec3();
                a.cross(b).dot(c) / 6.0
            })
            .sum();
        assert!(
            (tet_vol - surf_vol).abs() / surf_vol < 1e-4,
            "volume mismatch (compress={compress}): tet={tet_vol:.6} surf={surf_vol:.6}"
        );

        // Clip the loaded bowl with its baked conforming volume!
        let plane =
            ClipPlane::from_point_normal(Vec3::new(0.1, 0.3, 0.0), Vec3::new(0.7, 0.7, 0.0))?;
        let cut = clip_surface_with_volume(
            &[SurfacePart {
                geometry: &asset.geometries[0],
                material_id: 0,
            }],
            &loaded_pos,
            Some(vol),
            &[plane],
            |_| CutFaceStyle {
                material_id: 7,
                ..Default::default()
            },
        )?;
        assert!(cut.parts.iter().any(|p| p.material_id == 0));
        assert!(cut.parts.iter().any(|p| p.material_id == 7));

        // On uncompressed asset, invert one tetrahedron in the raw bytes -> Asset::read MUST reject!
        if !compress {
            let mut bad = bytes.clone();
            let mh_off = size_of::<Header>() + size_of::<Surface>();
            let mh: MeshHeader =
                bytemuck::pod_read_unaligned(&bad[mh_off..mh_off + size_of::<MeshHeader>()]);
            assert_ne!(mh.attributes & VOLUME, 0);
            let vh_off = mh_off
                + size_of::<MeshHeader>()
                + vela::asset::expected_mesh_payload_bytes(mh)
                    .ok_or_else(|| anyhow::anyhow!("expected_mesh_payload_bytes failed"))?;
            let vh: VolumeHeader =
                bytemuck::pod_read_unaligned(&bad[vh_off..vh_off + size_of::<VolumeHeader>()]);
            let first_tet_off =
                vh_off + size_of::<VolumeHeader>() + (vh.extra_positions as usize) * 12;
            let mut tet: [u32; 4] =
                bytemuck::pod_read_unaligned(&bad[first_tet_off..first_tet_off + 16]);
            tet.swap(1, 2); // Invert orientation (negative determinant)
            bad[first_tet_off..first_tet_off + 16].copy_from_slice(bytemuck::bytes_of(&tet));
            assert_eq!(
                Asset::read(&bad).err(),
                Some(AssetError::Geometry),
                "inverted tetrahedron must be rejected by Asset::read"
            );
        }
    }
    Ok(())
}
