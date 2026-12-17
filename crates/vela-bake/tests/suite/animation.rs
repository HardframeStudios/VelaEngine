#![cfg(feature = "animation")]
use anyhow::{Context, Result};
use base64::{Engine, engine::general_purpose::STANDARD};
use vela::animation::{Pose, archive::AnimationAsset};

#[test]
fn skin_consumes_only_the_required_inverse_binds() -> Result<()> {
    use vela::glam::{Mat4, Vec3};
    let matrices = [
        Mat4::IDENTITY.to_cols_array(),
        Mat4::from_translation(Vec3::X).to_cols_array(),
    ];
    let json = r#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":128,"uri":"data:application/octet-stream;base64,@DATA@"}],
    "bufferViews":[{"buffer":0,"byteLength":128}],
    "accessors":[{"bufferView":0,"componentType":5126,"type":"MAT4","count":2}],
    "nodes":[{"children":[1,2]},{},{}],"skins":[{"joints":[0],"inverseBindMatrices":0}]}"#
        .replace("@DATA@", &STANDARD.encode(bytemuck::cast_slice(&matrices)));
    let asset = vela_bake::animation::import(json.as_bytes(), None)?;
    assert_eq!(asset.skins[0].inverse_bind, [Mat4::IDENTITY]);
    let short = json.replace("\"joints\":[0]", "\"joints\":[0,1,2]");
    assert!(vela_bake::animation::import(short.as_bytes(), None).is_err());
    Ok(())
}

#[test]
fn gltf_rig_flat_corners_and_morph_roundtrip() -> Result<()> {
    let mut bytes = Vec::with_capacity(176);
    bytes.extend_from_slice(bytemuck::cast_slice(&[
        0f32, 0., 0., 1., 0., 0., 0., 1., 0.,
    ]));
    bytes.extend([0u8; 12]);
    bytes.extend_from_slice(bytemuck::cast_slice(&[[1f32, 0., 0., 0.]; 3]));
    bytes.extend_from_slice(bytemuck::cast_slice(&[
        2f32, 0., 0., 0., 0., 0., 0., 0., 0.,
    ]));
    bytes.extend_from_slice(bytemuck::cast_slice(&[
        0f32, 2., 0., 1., 0., 0., 0., 2., 0., 0.,
    ]));
    bytes.extend([2, 0, 1, 0]);
    let json=r#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":176,"uri":"data:application/octet-stream;base64,@DATA@"}],
    "bufferViews":[{"buffer":0,"byteLength":176}],"accessors":[
    {"bufferView":0,"componentType":5126,"type":"VEC3","count":3,"min":[0,0,0],"max":[1,1,0]},
    {"bufferView":0,"byteOffset":36,"componentType":5121,"type":"VEC4","count":3},
    {"bufferView":0,"byteOffset":48,"componentType":5126,"type":"VEC4","count":3},
    {"bufferView":0,"byteOffset":96,"componentType":5126,"type":"VEC3","count":3,"min":[0,0,0],"max":[2,0,0]},
    {"bufferView":0,"byteOffset":132,"componentType":5126,"type":"SCALAR","count":2,"min":[0],"max":[2]},
    {"bufferView":0,"byteOffset":140,"componentType":5126,"type":"SCALAR","count":2},
    {"bufferView":0,"byteOffset":148,"componentType":5126,"type":"VEC3","count":2},
    {"bufferView":0,"byteOffset":172,"componentType":5121,"type":"SCALAR","count":3}],
    "meshes":[{"weights":[0.1],"primitives":[{"attributes":{"POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2},"indices":7,"targets":[{"POSITION":3}]}]}],
    "nodes":[{"name":"joint"},{"name":"helper","children":[0]},{"mesh":0,"skin":0,"weights":[0.2]}],"skins":[{"joints":[0]}],
    "animations":[{"samplers":[{"input":4,"output":5},{"input":4,"output":6}],"channels":[{"sampler":0,"target":{"node":2,"path":"weights"}},{"sampler":1,"target":{"node":1,"path":"translation"}}]}]}"#.replace("@DATA@",&STANDARD.encode(bytes));
    let asset = vela_bake::animation::import(json.as_bytes(), None)?;
    let mut bundle = Vec::with_capacity(1024);
    asset.write(&mut bundle)?;
    let asset = AnimationAsset::read(&bundle)?;
    assert_eq!(asset.skins[0].joints, [1]);
    assert_eq!(asset.meshes[0].morphs.deltas[1].position.x, 2.);
    // This target crosses the opposite edge and reverses the flat face.
    assert!(
        asset.meshes[0]
            .morphs
            .deltas
            .iter()
            .all(|d| d.normal.z == -2.)
    );
    let [min, max] = asset.meshes[0].envelope.context("missing baked envelope")?;
    assert!(min.x <= 0. && max.x >= 4., "parent translation + morph");
    let bounds = vela::geometry::Geometry::try_from(&asset.meshes[0])?.bounds();
    assert!(bounds.center.x + bounds.half_size.x >= 4.);
    let mut pose = Pose::new(asset.skeleton.clone());
    assert_eq!(pose.weights, [0.2]);
    asset.clips[0].sample(1., &mut pose)?;
    assert_eq!(asset.meshes[0].weights(&pose), [0.5]);
    assert_eq!(pose.world[1].w_axis.x, 1.);
    // Add a cubic overshoot between two identical endpoints, plus rotation.
    use vela::{
        animation::{AnimationClip, AnimationTrack, Channel, Interpolation},
        glam::Vec4,
    };
    let mut asset = asset;
    let cubic = AnimationTrack::compress(
        Channel::Translation,
        0,
        Interpolation::Cubic,
        &[0., 2.],
        &[
            Vec4::ZERO,
            Vec4::ZERO,
            60. * Vec4::Y,
            -60. * Vec4::Y,
            Vec4::ZERO,
            Vec4::ZERO,
        ],
    )?;
    let rotation = AnimationTrack::compress(
        Channel::Rotation,
        1,
        Interpolation::Linear,
        &[0., 2.],
        &[Vec4::W, Vec4::Z],
    )?;
    asset.clips.push(std::sync::Arc::new(AnimationClip::new(
        "arc",
        vec![cubic, rotation],
    )));
    vela_bake::animation::envelope::bake(&mut asset)?;
    let [min, max] = asset.meshes[0].envelope.context("missing arc envelope")?;
    for i in 0..=32 {
        asset.clips[1].sample(i as f32 / 16., &mut pose)?;
        let p = pose.world[1].transform_point3(vela::glam::Vec3::X);
        assert!(min.cmple(p).all() && max.cmpge(p).all());
    }
    assert!(max.y >= 31.);
    // A v1 bundle has no presence flag or bounds before the vertex count.
    let mut legacy = bundle.clone();
    legacy[..8].copy_from_slice(vela::animation::archive::LEGACY_MAGIC);
    let payload = 3 * 4 + 3 * (24 + 4 + 24 + 24);
    let end = legacy.len() - payload;
    legacy.drain(end - 28..end);
    let old = AnimationAsset::read(&legacy)?;
    assert!(old.meshes[0].envelope.is_none());
    assert_eq!(old.meshes[0].indices, asset.meshes[0].indices);
    assert!(AnimationAsset::read(&bundle[..bundle.len() - 1]).is_err());
    bundle[8..12].fill(255);
    assert!(AnimationAsset::read(&bundle).is_err());
    assert!(
        vela_bake::animation::import(
            json.replace("\"output\":6", "\"output\":5").as_bytes(),
            None
        )
        .is_err()
    );
    Ok(())
}
