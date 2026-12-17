#![cfg(feature = "spatial")]
use glam::Vec3;
use vela_physics::*;
fn block(id: u32, center: Vec3, half: Vec3) -> Collider {
    Collider::new(id, Shape::Box(Aabb { center, half }))
}
fn capsule() -> Capsule {
    Capsule {
        center: Vec3::Y,
        half_segment: 0.65,
        radius: 0.35,
    }
}
#[test]
fn packets_and_queries_match_brute_force() {
    for count in [0, 1, 3, 5, 6, 7, 17, 71, 257] {
        let mut world = SpatialWorld::new(
            (0..count)
                .map(|i| {
                    block(
                        i,
                        Vec3::new((i % 8) as f32, 0., (i / 8) as f32),
                        Vec3::splat(0.36),
                    )
                })
                .collect(),
        );
        world.dynamic = vec![Collider {
            id: 400,
            shape: Shape::Sphere(Sphere {
                center: Vec3::Y,
                radius: 0.5,
            }),
            layers: 2,
        }];
        for i in 0..35 {
            let q = Aabb {
                center: Vec3::new((i % 8) as f32, 0., i as f32),
                half: Vec3::new(1.2, 3., 1.7),
            };
            for node in &world.nodes {
                let b = &node.bounds;
                assert_eq!(
                    b.mask(q.center - q.half, q.center + q.half),
                    b.scalar(q.center - q.half, q.center + q.half)
                );
            }
            let f = Filter {
                ignore: Some(i),
                layers: if i % 2 == 0 { 1 } else { 2 },
            };
            let brute = world
                .colliders
                .iter()
                .chain(&world.dynamic)
                .filter(|c| f.accepts(c));
            let mut want: Vec<_> = brute
                .clone()
                .filter(|c| q.overlaps(c.shape.bounds()))
                .map(|c| c.id)
                .collect();
            let mut found = Vec::with_capacity(want.len());
            world.query(q, f, |c| found.push(c.id));
            want.sort();
            found.sort();
            assert_eq!(found, want);
            let ray = Ray {
                origin: q.center + Vec3::Y * 5.,
                direction: Vec3::NEG_Y,
            };
            let hit = brute
                .filter_map(|c| ray.hit(c, 20.))
                .min_by(|a, b| a.distance.total_cmp(&b.distance));
            assert_eq!(
                world
                    .raycast(ray.origin, ray.direction * 2., 20., f)
                    .map(|h| h.id),
                hit.map(|h| h.id)
            );
        }
    }
}
#[test]
fn continuous_face_edge_corner_and_penetration() {
    let c = capsule();
    let wall = block(1, Vec3::X * 5., Vec3::new(0.005, 2., 1.)).shape;
    let Some(hit) = c.sweep(wall, Vec3::X * 1000.) else {
        panic!("tunnel")
    };
    assert!((hit.fraction * 1000. - 4.645).abs() < 1e-4);
    let corner = Capsule {
        center: Vec3::new(0., 2.95, 1.3),
        ..c
    };
    assert!(corner.sweep(wall, Vec3::X * 10.).is_none());
    let plane = Shape::Triangle([
        Vec3::new(-5., 0., -5.),
        Vec3::new(5., 0., -5.),
        Vec3::new(0., 0., 5.),
    ]);
    assert!(c.sweep(plane, Vec3::X).is_none());
    let buried = Capsule {
        center: Vec3::Y * 0.8,
        ..c
    };
    assert!(
        buried
            .sweep(plane, Vec3::ZERO)
            .is_some_and(|h| h.contact.depth > 0.19)
    );
    let obstacle = Shape::Capsule(Capsule {
        center: c.center + Vec3::X * 2.,
        ..c
    });
    assert!(
        c.sweep(obstacle, Vec3::X * 5.)
            .is_some_and(|h| (h.fraction - 0.26).abs() < 1e-5)
    );
    let world = SpatialWorld::new(vec![Collider::new(22, plane), Collider::new(33, obstacle)]);
    assert!(
        world
            .raycast(Vec3::Y, Vec3::NEG_Y, 2., Default::default())
            .is_some_and(|h| h.id == 22 && h.normal.y > 0.99)
    );
    assert!(
        world
            .raycast(Vec3::Y, Vec3::X, 2., Default::default())
            .is_some_and(|h| h.id == 33 && (h.distance - 1.65).abs() < 1e-5)
    );
}
#[test]
fn touching_cast_uses_only_normal_motion() {
    let floor = block(0, -Vec3::Y, Vec3::new(2048., 1., 2.)).shape;
    for x in [-1024., 0., 1024.] {
        let cast = |y| capsule().sweep(floor, Vec3::new(x, y, 0.));
        assert!(cast(-0.001).is_some_and(|h| h.fraction == 0. && h.contact.normal == Vec3::Y));
        assert!(cast(0.).is_none());
        assert!(cast(0.001).is_none());
    }
}

#[cfg(feature = "character")]
#[test]
fn landing_then_sliding_off_an_edge_does_not_grant_a_jump() {
    let world = SpatialWorld::new(vec![block(0, -Vec3::Y, Vec3::ONE)]);
    for skin in [0., 0.001] {
        let mut player = Character::new(capsule());
        player.skin = skin;
        let dt = 1. / 60.;
        player.step(&world, Vec3::X * 3., false, dt);
        assert!((player.feet().x - 3.).abs() < 1e-5);
        assert!(player.ground.is_none());
        assert!(player.step(&world, Vec3::ZERO, true, dt).y < 0.);
        player.body = capsule();
        player.step(&world, Vec3::ZERO, false, dt);
        assert!(player.ground.is_some());
        assert!(player.step(&world, Vec3::ZERO, true, dt).y > 0.);
    }
}

#[cfg(feature = "character")]
#[test]
fn support_slide_jump_land_and_slopes() {
    let world = SpatialWorld::new(vec![
        block(0, -Vec3::Y, Vec3::new(20., 1., 20.)),
        block(1, Vec3::X * 3., Vec3::new(1., 5., 10.)),
    ]);
    let mut player = Character::new(capsule());
    let dt = 1. / 120.;
    player.step(&world, Vec3::ZERO, false, dt);
    assert!(player.ground.is_some());
    player.step(&world, Vec3::new(5., 0., 2.), false, dt);
    assert!((player.feet().z - 2.).abs() < 1e-3 && player.feet().x < 1.65);
    player.step(&world, Vec3::ZERO, true, dt);
    assert!(player.ground.is_none() && player.feet().y > 0.04);
    for _ in 0..120 {
        player.step(&world, Vec3::ZERO, false, dt);
    }
    assert!(player.ground.is_some() && player.feet().y.abs() < 0.002);
    for slope in [0.4, 1.5] {
        let ramp = SpatialWorld::new(vec![Collider::new(
            0,
            Shape::Triangle([
                Vec3::new(-10., -10. * slope, -10.),
                Vec3::new(10., 10. * slope, -10.),
                Vec3::new(0., 0., 10.),
            ]),
        )]);
        let mut player = Character::new(capsule());
        for _ in 0..60 {
            player.step(&ramp, Vec3::X * 0.02, false, dt);
        }
        if slope < 1. {
            assert!(
                player.ground.is_some() && player.feet().y > 0.4,
                "{player:?}"
            );
        } else {
            assert!(
                player.ground.is_none() && player.feet().x < 0.,
                "{player:?}"
            );
        }
    }
}
#[cfg(feature = "dynamics")]
#[test]
fn pinned_link_and_bounce() {
    use vela_physics::{dynamics::*, solver::Distance};
    let world = SpatialWorld::new(vec![block(0, -Vec3::Y, Vec3::new(20., 1., 20.))]);
    let mut ball = Body {
        sphere: Sphere {
            center: Vec3::Y,
            radius: 0.2,
        },
        inverse_mass: 1.,
        restitution: 0.5,
        friction: 0.3,
        velocity: Vec3::NEG_Y * 100.,
    };
    ball.move_in(&world, ball.velocity * 0.02, Default::default());
    assert!(ball.velocity.y > 49. && ball.sphere.center.y > 0.2);
    ball.velocity = Vec3::ZERO;
    let mut sim = Dynamics {
        bodies: vec![
            Body {
                inverse_mass: 0.,
                ..ball
            },
            ball,
        ],
        constraints: vec![Distance {
            a: 0,
            b: 1,
            length: 1.,
        }],
        ..Default::default()
    };
    sim.step(&world, Vec3::ZERO, 0.01, 2);
    assert_eq!(sim.bodies[0].sphere.center, ball.sphere.center);
    assert!((sim.bodies[1].sphere.center.distance(ball.sphere.center) - 1.).abs() < 1e-5);
}

#[test]
fn distant_capsule_rays_keep_radius_and_reject_corner_misses() {
    let world = SpatialWorld::new(vec![Collider::new(1, Shape::Capsule(capsule()))]);
    let start = Vec3::new(-10000., 1., 0.);
    let hit = world.raycast(start, Vec3::X, 10000., Filter::default());
    assert!(hit.is_some_and(|h| (h.distance - 9999.65).abs() < 0.001 && h.normal == -Vec3::X));
    assert!(
        world
            .raycast(
                start + Vec3::new(0., 0.95, 0.3),
                Vec3::X,
                10001.,
                Filter::default()
            )
            .is_none()
    );
}
