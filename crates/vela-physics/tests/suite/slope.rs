use glam::{Quat, Vec3};
use vela_physics::{
    Collider, Filter, OrientedBox, Shape, SpatialWorld,
    articulated::{ArticulatedBody, JointKind, Link, LinkShape, SpatialInertia},
};

#[test]
pub fn a_partially_loaded_support_stays_on_the_slope() {
    let tilt = Quat::from_rotation_z(30.0_f32.to_radians());
    let normal = tilt * Vec3::Y;
    let world = SpatialWorld::new(vec![Collider::new(
        1,
        Shape::OrientedBox(OrientedBox::new(-normal, Vec3::splat(1.0), tilt)),
    )]);
    let link = Link::new(
        None,
        Vec3::ZERO,
        JointKind::Fixed,
        SpatialInertia::sphere(1.0, 0.1),
        LinkShape::Sphere {
            offset: Vec3::ZERO,
            radius: 0.1,
        },
    )
    .with_friction(0.65);
    let start = normal * 0.0999;
    let mut body = ArticulatedBody::new(vec![link], start, Quat::IDENTITY);
    body.root_vel.lin = (normal * 0.1).into();
    body.step_world(&world, Filter::default(), 1.0 / 30.0);
    let lift = (body.root_pos - start).dot(normal);
    assert!(lift.abs() < 1e-5, "lift {lift} m");
}
