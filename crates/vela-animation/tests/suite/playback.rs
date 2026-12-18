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
