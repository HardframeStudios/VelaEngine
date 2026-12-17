use glam::{Quat, Vec3, Vec4};
use vela_animation::*;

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
