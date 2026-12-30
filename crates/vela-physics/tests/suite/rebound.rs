use glam::Vec3;
use vela_physics::{
    Aabb, Collider, Shape, SpatialWorld, Sphere,
    dynamics::{Body, Dynamics},
    solver::Distance,
};

#[test]
pub fn a_stretched_link_does_not_accelerate_a_rebound() {
    let world = SpatialWorld::new(vec![Collider::new(
        1,
        Shape::Box(Aabb {
            center: -Vec3::Y,
            half: Vec3::ONE,
        }),
    )]);
    let ball = |y, speed| Body {
        sphere: Sphere {
            center: Vec3::Y * y,
            radius: 0.1,
        },
        velocity: Vec3::Y * speed,
        inverse_mass: 1.,
        restitution: 1.,
        friction: 0.,
    };
    let mut sim = Dynamics {
        bodies: vec![ball(0.22, -4.), ball(1.22, -1.)],
        constraints: vec![Distance {
            a: 0,
            b: 1,
            length: 1.,
        }],
        ..Dynamics::default()
    };
    // The lower ball bounces late. The link is still stretched, but already closing.
    sim.step(&world, Vec3::ZERO, 1. / 30., 1);
    let [a, b] = [sim.bodies[0], sim.bodies[1]];
    assert!((a.sphere.center.distance(b.sphere.center) - 1.).abs() < 1e-6);
    assert!(a.velocity.y > 0.);
    assert!(a.velocity.length_squared() + b.velocity.length_squared() <= 17.00001);
}
