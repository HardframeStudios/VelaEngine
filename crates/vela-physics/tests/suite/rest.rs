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

#[test]
pub fn a_replaced_edge_contact_does_not_roll_a_capsule() {
    let mut tiles = Vec::with_capacity(8);
    for x in 1..=4 {
        for z in 3..=4 {
            tiles.push(Collider::new(
                x * 10 + z,
                Shape::Box(Aabb {
                    center: Vec3::new(x as f32 + 0.5, -5.0, z as f32 + 0.5) * 0.1,
                    half: Vec3::new(0.05, 0.5, 0.05),
                }),
            ));
        }
    }
    let floor = SpatialWorld::new(tiles);
    let link = Link::new(
        None,
        Vec3::ZERO,
        JointKind::Fixed,
        SpatialInertia::capsule_y(5.0, 0.16, 0.08),
        LinkShape::Capsule {
            a: -Vec3::Y * 0.16,
            b: Vec3::Y * 0.16,
            radius: 0.08,
        },
    );
    let start = Vec3::new(0.32879895, 0.08, 0.40027016);
    let rot =
        Quat::from_rotation_y(4.4940844e-6) * Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
    let mut body = ArticulatedBody::new(vec![link], start, rot);
    for _ in 0..60 {
        body.step_world(&floor, Filter::default(), 1.0 / 30.0);
    }
    let drift = (body.root_pos.z - start.z).abs();
    assert!(drift < 0.0001, "drift {drift}");
}

#[test]
pub fn gravity_only_works_over_the_clipped_swing() {
    let link = |parent, offset| {
        let mut inertia = SpatialInertia::sphere(1.0, 0.1);
        inertia.com = (Vec3::X * 0.25).into();
        Link::new(
            parent,
            offset,
            JointKind::Spherical,
            inertia,
            LinkShape::None,
        )
    };
    let mut body = ArticulatedBody::new(
        vec![
            link(None, Vec3::ZERO),
            link(Some(0), Vec3::ZERO),
            link(Some(1), Vec3::X * 0.5),
        ],
        Vec3::ZERO,
        Quat::IDENTITY,
    );
    body.fixed_base = true;
    body.config.linear_damping = 0.0;
    body.config.angular_damping_rate = 0.0;
    body.config.max_angular_speed = 1.0;
    body.links[1].qd = -Vec3::Z * 4.0;
    body.update_kinematics();
    let energy = |body: &ArticulatedBody| {
        body.links[1..]
            .iter()
            .map(|l| {
                let at = l.world_pos + l.world_rot * Vec3::from(l.inertia.com);
                let spin = l.v_local.ang;
                0.5 * (l.velocity_at(at).length_squared() + spin.dot(l.inertia.inertia * spin))
                    + 9.81 * at.y
            })
            .sum::<f32>()
    };
    let initial = energy(&body);
    let dt = 1.0 / 240.0;
    body.step_world(&SpatialWorld::new(Vec::new()), Filter::default(), dt);
    assert!((body.links[1].q_quat.to_scaled_axis().length() - dt).abs() < 1e-6);
    assert!(body.links[1].qd.length() > 3.9);
    let gain = energy(&body) - initial;
    assert!(gain.abs() < 0.001, "gain {gain}");
}
