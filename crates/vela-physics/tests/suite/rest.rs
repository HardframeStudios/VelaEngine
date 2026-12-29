use glam::{Quat, Vec3};
use vela_physics::{
    Aabb, Collider, Filter, Shape, SpatialWorld,
    articulated::{ArticulatedBody, JointKind, Link, LinkShape, SpatialInertia},
};

#[test]
pub fn a_supported_body_does_not_drop_a_link_across_a_small_gap() {
    let floor = SpatialWorld::new(vec![Collider::new(
        1,
        Shape::Box(Aabb {
            center: -Vec3::Y,
            half: Vec3::ONE,
        }),
    )]);
    let arm = |parent, side: f32| {
        let axis = Vec3::X * side;
        let mut inertia = SpatialInertia::sphere(1.0, 0.1);
        inertia.com = (axis * 0.2).into();
        Link::new(
            parent,
            Vec3::ZERO,
            JointKind::Spherical,
            inertia,
            LinkShape::Capsule {
                a: axis * 0.1,
                b: axis * 0.3,
                radius: 0.1,
            },
        )
    };
    let mut body = ArticulatedBody::new(
        vec![arm(None, -1.0), arm(Some(0), 1.0)],
        Vec3::Y * 0.0999,
        Quat::IDENTITY,
    );
    body.step_world(&floor, Filter::default(), 1.0 / 30.0);
    body.links[1].q_quat = Quat::from_rotation_z(0.002);
    body.step_world(&floor, Filter::default(), 1.0 / 30.0);
    let tip = body.links[1].world_pos + body.links[1].world_rot * (Vec3::X * 0.3);
    assert!(tip.y > 0.099, "tip {tip:?}");
}
