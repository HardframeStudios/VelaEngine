#![cfg(feature = "animation")]
use anyhow::Result;
use base64::{Engine, engine::general_purpose::STANDARD};
use vela::animation::{Pose, archive::AnimationAsset};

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
    let mut pose = Pose::new(asset.skeleton.clone());
    assert_eq!(pose.weights, [0.2]);
    asset.clips[0].sample(1., &mut pose)?;
    assert_eq!(asset.meshes[0].weights(&pose), [0.5]);
    assert_eq!(pose.world[1].w_axis.x, 1.);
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
