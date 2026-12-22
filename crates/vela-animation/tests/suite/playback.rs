use glam::{Quat, Vec3, Vec4};
use vela_animation::*;

#[cfg(feature = "skinning")]
#[test]
fn invalid_binds_do_not_publish_partial_palettes() -> Result<()> {
    use glam::Mat4;
    let mut pose = Pose::new(Skeleton::new(vec![Joint::default(), Joint::default()])?.into());
    let mut skin = Skin::bind(&pose, vec![0, 1], Mat4::IDENTITY)?;
    let mut palette = BonePalette::new(2);
    palette.update(&skin, Some(&pose), Mat4::IDENTITY)?;
    pose.world[0] = Mat4::from_translation(Vec3::X);
    palette.update(&skin, Some(&pose), Mat4::IDENTITY)?;
    let before = palette.current.clone();
    pose.world[0] = Mat4::from_translation(Vec3::Y);
    for invalid in [
        Mat4::NAN,
        Mat4::ZERO,
        Mat4::from_scale(Vec3::new(1., f32::NAN, 1.)),
        Mat4::from_scale(Vec3::new(0., 1., 1.)),
        Mat4::from_translation(Vec3::splat(f32::INFINITY)),
    ] {
        assert!(Skin::bind(&pose, vec![0], invalid).is_err());
        skin.inverse_bind[1] = invalid;
        assert_eq!(
            palette.update(&skin, Some(&pose), Mat4::IDENTITY),
            Err(AnimationError::Transform)
        );
        assert_eq!(palette.current, before);
        assert_eq!(palette.previous, [Mat4::IDENTITY; 2]);
        assert!(palette.initialized);
    }
    skin.inverse_bind[1] = Mat4::from_translation(Vec3::splat(f32::MAX));
    pose.world[1] = Mat4::from_scale(Vec3::splat(2.));
    assert!(palette.update(&skin, Some(&pose), Mat4::IDENTITY).is_err());
    assert_eq!(palette.current, before);
    pose.world[1] = Mat4::NAN;
    assert!(Skin::bind(&pose, vec![1], Mat4::IDENTITY).is_err());
    Ok(())
}

#[test]
fn rotation_packets_preserve_short_arcs_seeks_and_tail_keys() -> Result<()> {
    let joints = (0..9).map(|_| Joint::default()).collect();
    let mut pose = Pose::new(Skeleton::new(joints)?.into());
    let mut tracks = Vec::with_capacity(9);
    for i in 0..9 {
        let a = Quat::from_rotation_z(0.1 * i as f32);
        let b = match i % 3 {
            0 => -a,
            1 => a * Quat::from_rotation_y(0.0001),
            _ => -Quat::from_rotation_x(2.3),
        };
        let keys = [a, b, Quat::from_rotation_y(0.5)].map(|q| Vec4::from_array(q.to_array()));
        tracks.push(AnimationTrack::compress(
            Channel::Rotation,
            i,
            Interpolation::Linear,
            &[0., 0.2 + i as f32 * 0.1, 2.],
            &keys,
        )?);
    }
    let clip = AnimationClip::new("turn", tracks);
    for time in [0., 0.75, 2., 0.3, -1., f32::NAN] {
        clip.sample_local(time, &mut pose)?;
        for (track, local) in clip.tracks.iter().zip(&pose.local) {
            let actual = Vec4::from_array(local.rotation.to_array());
            assert!(actual.abs_diff_eq(track.sample(time), 1e-6));
        }
    }
    Ok(())
}

#[test]
fn compressed_tracks_keep_boundaries_and_tangents() -> Result<()> {
    let t = |mode, keys: &[Vec4]| {
        AnimationTrack::compress(Channel::Translation, 0, mode, &[0., 2.], keys)
    };
    let step = t(Interpolation::Step, &[Vec4::ZERO, Vec4::ONE])?;
    assert_eq!(step.sample(1.9999), Vec4::ZERO);
    assert_eq!(step.sample(2.), Vec4::ONE);
    let cubic = t(
        Interpolation::Cubic,
        &[
            Vec4::ZERO,
            Vec4::ZERO,
            Vec4::X,
            Vec4::ZERO,
            Vec4::ONE,
            Vec4::ZERO,
        ],
    )?;
    assert!(
        cubic
            .sample(1.)
            .abs_diff_eq(Vec4::new(0.75, 0.5, 0.5, 0.5), 0.0001)
    );
    let constant = t(Interpolation::Linear, &[Vec4::X; 2])?;
    assert_eq!(constant.times.len(), 1);
    assert_eq!(constant.duration, 2.);
    let q = AnimationTrack::compress(
        Channel::Rotation,
        0,
        Interpolation::Linear,
        &[0., 1.],
        &[Vec4::W, -Vec4::W],
    )?;
    assert!(Quat::from_array(q.sample(0.5).to_array()).abs_diff_eq(Quat::IDENTITY, 1e-5));
    let a = Vec3::new(-8., 0., -1.).extend(0.);
    let b = Vec3::new(4., -10., 7.).extend(0.);
    let linear = t(Interpolation::Linear, &[a, b])?;
    assert!(linear.sample(0.5).abs_diff_eq(a.lerp(b, 0.25), 1e-5));
    assert!(
        AnimationTrack::compress(Channel::Scale, 0, Interpolation::Linear, &[0., 0.], &[a, b])
            .is_err()
    );
    assert!(
        Skeleton::new(vec![Joint {
            parent: Some(0),
            ..Default::default()
        }])
        .is_err()
    );
    Ok(())
}

#[cfg(feature = "collision")]
#[test]
fn high_speed_sweep_slides_without_sticking() {
    use collision::Aabb;
    let mut body = Aabb {
        center: Vec3::ZERO,
        half: Vec3::splat(0.5),
    };
    let wall = Aabb {
        center: Vec3::X * 5.,
        half: Vec3::new(0.125, 100., 100.),
    };
    let floor = Aabb {
        center: -Vec3::Y * 2.,
        half: Vec3::new(100., 0.5, 100.),
    };
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let delta = Vec3::new(1., invalid, 1.);
        assert!(body.sweep(wall, delta).is_none());
        assert_eq!(body.move_and_slide(&[wall], delta).displacement, Vec3::ZERO);
        assert_eq!(body.center, Vec3::ZERO);
    }
    let hit = body.sweep(wall, Vec3::X * 100.);
    assert_eq!(hit.map(|h| h.contact.normal), Some(-Vec3::X));
    let movement = body.move_and_slide(&[wall, floor], Vec3::new(100., -10., 3.));
    assert!(
        movement
            .displacement
            .abs_diff_eq(Vec3::new(4.375, -1., 3.), 1e-5)
    );
    assert_eq!(movement.normals, Vec3::Y - Vec3::X);
    assert!(body.sweep(wall, Vec3::Z).is_none());
    assert!(body.sweep(wall, -Vec3::X).is_none());
    assert!(body.sweep(wall, Vec3::ZERO).is_none());
    assert_eq!(body.sweep(wall, Vec3::X).map(|h| h.fraction), Some(0.));
    body.center.x += 0.25;
    assert_eq!(
        body.move_and_slide(&[wall], Vec3::ZERO).displacement,
        -Vec3::X * 0.25
    );
}

#[cfg(feature = "collision")]
#[test]
fn touching_inside_and_corner_miss() {
    use collision::{Aabb, Sphere};
    let obstacle = Aabb {
        center: Vec3::ZERO,
        half: Vec3::ONE,
    };
    let sphere = Sphere {
        center: Vec3::ZERO,
        radius: 0.5,
    };
    assert_eq!(sphere.contact_box(obstacle).map(|c| c.depth), Some(1.5));
    assert!(
        Sphere {
            center: Vec3::splat(1.4),
            ..sphere
        }
        .contact_box(obstacle)
        .is_none()
    );
    assert_eq!(
        Sphere {
            center: 1.5 * Vec3::X,
            ..sphere
        }
        .contact_box(obstacle)
        .map(|c| c.depth),
        Some(0.)
    );
}

#[cfg(all(feature = "blending", feature = "skinning"))]
#[test]
fn layered_mixer_subtree_mask_and_trusted_palette() -> Result<()> {
    use glam::Mat4;
    use std::sync::Arc;
    let skel = Arc::new(Skeleton::new(vec![
        Joint {
            name: "root".into(),
            parent: None,
            rest: Local::default(),
        },
        Joint {
            name: "leg".into(),
            parent: Some(0),
            rest: Local::default(),
        },
        Joint {
            name: "spine".into(),
            parent: Some(0),
            rest: Local::default(),
        },
        Joint {
            name: "arm".into(),
            parent: Some(2),
            rest: Local::default(),
        },
    ])?);
    assert_eq!(skel.find_joint("spine"), Some(2));
    assert_eq!(skel.subtree_mask(2), vec![false, false, true, true]);
    let upper = skel.subtree_weights(2);

    let base_clip = Arc::new(AnimationClip::new(
        "base",
        vec![AnimationTrack::compress(
            Channel::Translation,
            1,
            Interpolation::Linear,
            &[0.0, 1.0],
            &[Vec4::ZERO, Vec4::new(2.0, 0.0, 0.0, 0.0)],
        )?],
    ));
    let upper_clip = Arc::new(AnimationClip::new(
        "aim",
        vec![AnimationTrack::compress(
            Channel::Translation,
            3,
            Interpolation::Linear,
            &[0.0, 1.0],
            &[Vec4::new(0.0, 5.0, 0.0, 0.0), Vec4::new(0.0, 5.0, 0.0, 0.0)],
        )?],
    ));
    let recoil_clip = Arc::new(AnimationClip::new(
        "recoil",
        vec![AnimationTrack::compress(
            Channel::Translation,
            3,
            Interpolation::Linear,
            &[0.0, 1.0],
            &[
                Vec4::new(0.0, 0.0, -0.5, 0.0),
                Vec4::new(0.0, 0.0, -0.5, 0.0),
            ],
        )?],
    ));

    let mut mixer = AnimationMixer::new(skel.clone(), base_clip)?;
    mixer.add_layer(AnimationLayer {
        clip: upper_clip,
        time: 0.0,
        speed: 1.0,
        looping: true,
        weight: 1.0,
        blend: LayerBlend::Override,
        mask: upper.clone(),
        reference: None,
    });
    mixer.add_layer(AnimationLayer {
        clip: recoil_clip,
        time: 0.0,
        speed: 1.0,
        looping: true,
        weight: 1.0,
        blend: LayerBlend::Additive,
        mask: upper,
        reference: None,
    });
    mixer.update(0.5, AnimationLod::default())?;
    assert!((mixer.pose.local[1].translation.x - 1.0).abs() < 1e-3);
    assert!((mixer.pose.local[3].translation.y - 5.0).abs() < 1e-3);
    assert!((mixer.pose.local[3].translation.z + 0.5).abs() < 1e-3);

    mixer.layers.remove(0); // no override to hide an incorrectly doubled additive delta
    mixer.update(0., AnimationLod::default())?;
    mixer.play(Arc::clone(&mixer.clip), 1.);
    mixer.update(0., AnimationLod::default())?;
    assert!((mixer.pose.local[3].translation.z + 0.5).abs() < 1e-3);

    let lod = AnimationLod::for_screen_height_with(60.0, 0, AnimationLodThresholds::default());
    assert_eq!(lod.stride, 2);

    let rest = Pose::new(skel);
    let skin = Skin::bind(&rest, vec![0, 1, 2, 3], Mat4::IDENTITY)?;
    let mut palette = BonePalette::new(4);
    palette.update_trusted(&skin, Some(&mixer.pose), Mat4::IDENTITY)?;
    assert!(palette.initialized);
    Ok(())
}

#[cfg(feature = "archive")]
#[test]
fn vanim_v3_roundtrips_uvs_and_v2_when_untextured()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    use std::sync::Arc;
    use vela_animation::archive::{AnimationAsset, Primitive};
    let skel = Arc::new(Skeleton::new(vec![Joint {
        name: "root".into(),
        parent: None,
        rest: Local::default(),
    }])?);
    let clip = Arc::new(AnimationClip::new("idle", vec![]));
    let prim_uv = Primitive {
        envelope: None,
        node: 0,
        skin: None,
        weight_offset: 0,
        vertices: vec![
            SurfacePoint {
                position: Vec3::ZERO,
                normal: Vec3::Y,
            },
            SurfacePoint {
                position: Vec3::X,
                normal: Vec3::Y,
            },
            SurfacePoint {
                position: Vec3::Y,
                normal: Vec3::Y,
            },
        ],
        uvs: vec![[0.0, 0.0], [0.75, 0.25], [0.125, 1.0]],
        indices: vec![0, 1, 2],
        influences: vec![],
        morphs: Default::default(),
        material: None,
    };
    let asset = AnimationAsset {
        skeleton: skel,
        clips: vec![clip],
        skins: vec![],
        meshes: vec![prim_uv],
    };
    let mut bytes = Vec::new();
    asset.write(&mut bytes)?;
    assert_eq!(&bytes[..8], b"VANIM\0\x03\0");
    let decoded = AnimationAsset::read(&bytes)?;
    assert_eq!(decoded.meshes[0].uvs.len(), 3);
    assert!((decoded.meshes[0].uvs[1][0] - 0.75).abs() < 1e-4);
    assert!((decoded.meshes[0].uvs[1][1] - 0.25).abs() < 1e-4);

    let mut plain = asset;
    plain.meshes[0].uvs.clear();
    let mut v2 = Vec::new();
    plain.write(&mut v2)?;
    assert_eq!(&v2[..8], b"VANIM\0\x02\0");
    let decoded_v2 = AnimationAsset::read(&v2)?;
    assert!(decoded_v2.meshes[0].uvs.is_empty());
    Ok(())
}

#[cfg(feature = "archive")]
#[test]
fn vanim_v4_roundtrips_primitive_material_metadata()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    use std::sync::Arc;
    use vela_animation::archive::{AnimationAsset, MAGIC_V4, Primitive, PrimitiveMaterial};
    let skel = Arc::new(Skeleton::new(vec![Joint {
        name: "root".into(),
        parent: None,
        rest: Local::default(),
    }])?);
    let mat = PrimitiveMaterial {
        name: "jacket_fabric".into(),
        base_color: [0.35, 0.28, 0.22, 1.0],
        roughness: 0.78,
        metalness: 0.05,
        emissive: [0.01, 0.0, 0.0],
        double_sided: true,
    };
    let asset = AnimationAsset {
        skeleton: skel,
        clips: vec![Arc::new(AnimationClip::new("idle", vec![]))],
        skins: vec![],
        meshes: vec![Primitive {
            envelope: None,
            node: 0,
            skin: None,
            weight_offset: 0,
            vertices: vec![
                SurfacePoint {
                    position: Vec3::ZERO,
                    normal: Vec3::Y,
                },
                SurfacePoint {
                    position: Vec3::X,
                    normal: Vec3::Y,
                },
                SurfacePoint {
                    position: Vec3::Y,
                    normal: Vec3::Y,
                },
            ],
            indices: vec![0, 1, 2],
            influences: vec![],
            morphs: Default::default(),
            uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            material: Some(mat.clone()),
        }],
    };
    let mut bytes = Vec::new();
    asset.write(&mut bytes)?;
    assert_eq!(&bytes[..8], MAGIC_V4);
    let decoded = AnimationAsset::read(&bytes)?;
    assert_eq!(decoded.meshes[0].material.as_ref(), Some(&mat));
    assert_eq!(decoded.meshes[0].uvs.len(), 3);
    Ok(())
}

#[test]
fn pose_solver_writes_world_and_topological_chain_sync() -> Result<()> {
    use glam::Mat4;
    use std::sync::Arc;
    let skel = Arc::new(Skeleton::new(vec![
        Joint {
            name: "pelvis".into(),
            parent: None,
            rest: Local::default(),
        },
        Joint {
            name: "spine".into(),
            parent: Some(0),
            rest: Local {
                translation: Vec3::Y,
                ..Local::default()
            },
        },
        Joint {
            name: "head".into(),
            parent: Some(1),
            rest: Local {
                translation: Vec3::Y * 0.5,
                ..Local::default()
            },
        },
    ])?);

    struct DirectWorldRagdoll;
    impl PoseSolver for DirectWorldRagdoll {
        fn writes_world(&self) -> bool {
            true
        }
        fn solve(&mut self, pose: &mut Pose, _actor: Mat4, _dt: f32) -> Result<()> {
            let target_pelvis = Mat4::from_rotation_translation(
                Quat::from_rotation_z(0.5),
                Vec3::new(1.0, 2.0, 3.0),
            );
            pose.solve_topological(
                |i, _parent, _parent_world, _local| {
                    if i == 0 { Some(target_pelvis) } else { None }
                },
            );
            Ok(())
        }
    }

    let mut pose = Pose::new(skel);
    pose.solve(&mut DirectWorldRagdoll, Mat4::IDENTITY, 1.0 / 60.0)?;
    // If Pose::solve had redundantly re-composed from untouched `local[0]`, world[0] would be IDENTITY!
    assert!((pose.world[0].w_axis.truncate() - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-5);
    let expected_head = pose.world[0] * Mat4::from_translation(Vec3::Y * 1.5);
    assert!((pose.world[2].w_axis.truncate() - expected_head.w_axis.truncate()).length() < 1e-5);

    // Sync local from world and verify compose() reproduces the exact same world transforms.
    pose.sync_local_from_world();
    let saved = pose.world.clone();
    pose.compose();
    for (a, b) in saved.iter().zip(&pose.world) {
        assert!((a.w_axis - b.w_axis).length() < 1e-4);
    }

    // Direct chain override sets both world and parent-relative local without external scratch buffer.
    let target_spine = Mat4::from_translation(Vec3::new(2.0, 4.0, 3.0));
    pose.set_world_from_chain(1, target_spine)?;
    assert!((pose.world[1].w_axis.truncate() - Vec3::new(2.0, 4.0, 3.0)).length() < 1e-5);
    let recomposed = pose.world[0] * pose.local[1].matrix();
    assert!((recomposed.w_axis.truncate() - Vec3::new(2.0, 4.0, 3.0)).length() < 1e-4);
    Ok(())
}
