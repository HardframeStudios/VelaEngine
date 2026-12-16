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
