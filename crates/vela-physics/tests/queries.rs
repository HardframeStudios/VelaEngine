#![cfg(feature = "spatial")]
use glam::Vec3;
use vela_physics::*;
#[path = "suite/precision.rs"]
pub mod precision;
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
#[cfg(feature = "character")]
#[test]
fn supported_steps_require_clearance_and_a_reachable_tread() {
    for (height, roof, limit, pass) in [
        (0.23, false, 0.3, true),
        (0.23, true, 0.3, false),
        (0.5, false, 0.3, false),
        (0.23, false, 0., false),
    ] {
        let world = SpatialWorld::new(vec![
            block(0, -Vec3::Y, Vec3::new(10., 1., 10.)),
            block(1, Vec3::new(2., height - 1., 0.), Vec3::ONE),
            block(
                2,
                Vec3::Y * if roof { 3.08 } else { 8. },
                Vec3::new(10., 1., 10.),
            ),
        ]);
        let mut walker = Character::new(capsule());
        walker.step_height = limit;
        walker.step(&world, Vec3::ZERO, false, 1. / 60.);
        for _ in 0..90 {
            let d = walker.step(&world, Vec3::X * 0.02, false, 1. / 60.);
            assert!(d.x <= 0.02001, "{walker:?}");
        }
        let feet = walker.feet();
        if pass {
            assert!(
                feet.x > 1.5 && (feet.y - height).abs() < 0.005,
                "{walker:?}"
            );
        } else {
            assert!(feet.x < 0.75 && feet.y < 0.005, "{walker:?}");
        }
        assert!(walker.ground.is_some());
        walker.gravity = f32::NAN;
        assert_eq!(walker.step(&world, Vec3::X, true, 0.01), Vec3::ZERO);
        assert_eq!(walker.feet(), feet);
    }
}

#[cfg(feature = "dynamics")]
#[test]
fn gravity_alone_cannot_launch_a_resting_elastic_sphere() {
    use vela_physics::dynamics::{Body, Dynamics};
    let world = SpatialWorld::new(vec![block(0, -Vec3::Y, Vec3::ONE)]);
    let rest = Vec3::Y * 0.5;
    let mut sim = Dynamics {
        bodies: vec![Body {
            sphere: Sphere {
                center: rest,
                radius: 0.5,
            },
            velocity: Vec3::ZERO,
            inverse_mass: 1.,
            restitution: 1.,
            friction: 0.,
        }],
        ..Default::default()
    };
    for hz in [30., 15., 60., 120.] {
        let dt = 1. / hz;
        for _ in 0..90 {
            sim.step(&world, Vec3::NEG_Y * 19.6, dt, 0);
            assert_eq!(sim.bodies[0].velocity, Vec3::ZERO);
            assert_eq!(sim.bodies[0].sphere.center, rest);
        }
    }
    sim.bodies[0].velocity = Vec3::NEG_Y * 3.;
    sim.step(&world, Vec3::NEG_Y * 19.6, 1. / 30., 0);
    // It leaves at 3 and gravity slows it for the rest of the tick.
    assert!((sim.bodies[0].velocity.y - (3. - 19.6 / 30.)).abs() < 1e-5);
    assert!(sim.bodies[0].sphere.center.y > rest.y);
}

#[cfg(feature = "character")]
#[test]
fn clearance_cannot_push_a_capsule_through_a_narrow_gap() {
    for gap in [0., 0.00025, 0.002] {
        let side = Vec3::X * (1.5 + gap);
        let world = SpatialWorld::new(vec![
            block(0, -Vec3::Y, Vec3::new(4., 1., 8.)),
            block(1, Vec3::Y * (3. + gap), Vec3::new(4., 1., 8.)),
            block(2, side, Vec3::new(1., 4., 8.)),
            block(3, -side, Vec3::new(1., 4., 8.)),
        ]);
        let mut player = Character::new(Capsule {
            center: Vec3::Y,
            half_segment: 0.5,
            radius: 0.5,
        });
        for x in [1., -1., 1.] {
            for slide in [0., 0.5] {
                let motion = player.step(&world, Vec3::new(x, 0., slide), false, 1. / 30.);
                assert!((motion.z - slide).abs() < 1e-5, "{motion:?}");
                assert!(player.ground.is_some());
                assert!(player.body.center.x.abs() <= gap + 1e-6, "{player:?}");
                assert!((1. - 1e-6..=1. + gap + 1e-6).contains(&player.body.center.y));
            }
        }
    }
}

#[cfg(feature = "dynamics")]
#[test]
fn positional_links_do_not_bounce_or_amplify_spawn_errors() {
    use vela_physics::{dynamics::Body, solver::Distance};
    let world = SpatialWorld::new(vec![block(0, -Vec3::Y, Vec3::new(20., 1., 20.))]);
    let mut ball = Body {
        sphere: Sphere {
            center: Vec3::Y,
            radius: 0.2,
        },
        velocity: Vec3::X,
        inverse_mass: 1.,
        restitution: 1.,
        friction: 1.,
    };
    let travel = ball.move_projected(&world, Vec3::new(1., -2., 0.), Filter::default());
    assert!(travel.abs_diff_eq(Vec3::X, 1e-4));
    assert_eq!(ball.velocity, Vec3::X);
    ball.velocity = -Vec3::Y * 0.2;
    ball.move_in(&world, -Vec3::Y * 0.01, Filter::default());
    assert_eq!(ball.velocity, Vec3::ZERO);
    let pin = Body {
        inverse_mass: 0.,
        sphere: Sphere {
            center: Vec3::Y * 10.,
            radius: 0.2,
        },
        ..ball
    };
    let mut bodies = [pin, ball];
    Distance {
        a: 0,
        b: 1,
        length: 1.,
    }
    .solve(&mut bodies, &world, Filter::default(), 1e-8);
    assert_eq!(bodies[0].sphere.center, pin.sphere.center);
    assert!(bodies[1].velocity.length() <= 50.001);
}

#[test]
fn packet_trace_retests_later_lanes_when_the_visitor_changes_range() {
    let world = SpatialWorld::new(
        (1..=8)
            .map(|i| block(i, Vec3::X * i as f32, Vec3::splat(0.1)))
            .collect(),
    );
    let ray = Ray {
        origin: Vec3::ZERO,
        direction: Vec3::X,
    };
    let mut seen = Vec::with_capacity(8);
    world.trace(0, ray, 1., &mut |c, _| {
        seen.push(c.id);
        if c.id == 1 { 8. } else { 3. }
    });
    assert_eq!(seen, [1, 2, 3]);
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
            surface: 0,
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
fn closed_endpoints_match_for_static_and_moving_boxes() {
    for (center, half, x, radius, expected) in
        [(1., 0.1, 1.2, 0.1, true), (1., 1., -1e-8, 0., false)]
    {
        let mut world = SpatialWorld::new(vec![block(0, Vec3::X * center, Vec3::splat(half))]);
        world.dynamic = vec![block(1, Vec3::X * center, Vec3::splat(half))];
        let q = Aabb {
            center: Vec3::X * x,
            half: Vec3::splat(radius),
        };
        let mut hits = [false; 2];
        world.query(q, Filter::default(), |c| hits[c.id as usize] = true);
        assert_eq!(hits, [expected; 2]);
        assert_eq!(q.overlaps(world.dynamic[0].shape.bounds()), expected);
    }
}

#[test]
fn a_single_time_ulp_can_span_a_thin_wall() {
    for (direction, range) in [(Vec3::X, 1e8), (-Vec3::X, 1e8), (Vec3::X, 1e20)] {
        let body = Capsule {
            center: Vec3::Y - direction * range,
            ..capsule()
        };
        let wall = block(1, -direction * 2., Vec3::new(0.001, 2., 1.));
        let world = SpatialWorld::new(vec![wall]);
        let delta = direction * (2. * range);
        let hit = world.sweep_capsule(body, delta, Filter::default());
        assert!(
            hit.is_some_and(|(_, h)| {
                (h.fraction - 0.5).abs() <= f32::EPSILON
                    && h.contact.normal == -direction
                    && (body.center + delta * h.fraction).dot(direction) <= -2.
            }),
            "{hit:?}"
        );
        let miss = Capsule {
            center: body.center + Vec3::new(0., 1.95, 1.3),
            ..body
        };
        assert!(miss.sweep(wall.shape, delta).is_none());
    }
}

#[cfg(feature = "character")]
#[test]
fn simultaneous_steep_contact_does_not_hide_support() {
    for floor_id in [0, 1] {
        let world = SpatialWorld::new(vec![
            block(floor_id, -Vec3::Y, Vec3::ONE),
            Collider::new(
                1 - floor_id,
                Shape::Sphere(Sphere {
                    center: Vec3::new(0.8, -0.1, 0.),
                    radius: 0.5,
                }),
            ),
        ]);
        let mut player = Character::new(Capsule {
            center: Vec3::Y,
            half_segment: 0.5,
            radius: 0.5,
        });
        player.skin = 0.;
        player.gravity = 0.;
        player.step(&world, Vec3::ZERO, false, 0.01);
        assert_eq!(player.ground, Some(Vec3::Y));
        assert!(player.step(&world, Vec3::ZERO, true, 0.01).y > 0.);

        // The floor within snap distance is not support through a nearer blocker.
        player.body.center = Vec3::Y * 1.05;
        player.ground = Some(Vec3::Y);
        player.vertical_speed = 0.;
        let mut blocked = world;
        blocked.colliders[0] = block(floor_id, -Vec3::Y * 1.05, Vec3::ONE);
        blocked.rebuild();
        player.step(&blocked, Vec3::ZERO, false, 0.01);
        assert!(player.ground.is_none());
    }
}

#[cfg(feature = "dynamics")]
#[test]
fn blocked_link_correction_keeps_only_free_velocity() {
    use vela_physics::{dynamics::Body, solver::Distance};
    let world = SpatialWorld::new(vec![block(0, -Vec3::Y, Vec3::splat(1.))]);
    let ball = Body {
        sphere: Sphere {
            center: Vec3::Y * 0.7,
            radius: 0.2,
        },
        velocity: Vec3::ZERO,
        inverse_mass: 1.,
        restitution: 0.,
        friction: 0.,
    };
    let mut pin = Body {
        inverse_mass: 0.,
        ..ball
    };
    pin.sphere.center = Vec3::new(0.25, -1., 0.);
    let mut bodies = [ball, pin];
    let link = Distance {
        a: 0,
        b: 1,
        length: 0.,
    };
    link.solve(&mut bodies, &world, Filter::default(), 0.01);
    assert!(bodies[0].sphere.center.y >= 0.2);
    assert!(
        bodies[0].velocity.abs_diff_eq(Vec3::X * 25., 1e-4),
        "{bodies:?}"
    );
    assert_eq!(bodies[1].velocity, Vec3::ZERO);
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

#[test]
fn packet_padding_does_not_enlarge_plain_overlap_queries() {
    let mut world = SpatialWorld::new(vec![block(1, Vec3::ZERO, Vec3::ONE)]);
    world.dynamic = vec![block(2, Vec3::ZERO, Vec3::ONE)];
    for (x, expected) in [
        (-1_f32.next_up(), 0),
        (-1., 2),
        (0., 2),
        (1., 2),
        (1_f32.next_up(), 0),
    ] {
        let point = Aabb {
            center: x * Vec3::X,
            half: Vec3::ZERO,
        };
        let mut hits = 0;
        world.query(point, Filter::default(), |_| hits += 1);
        assert_eq!(hits, expected);
    }
}
#[test]
fn swept_packets_keep_contacts_after_world_space_rounding() {
    for axis in [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
    ] {
        for scale in [1., 1024.] {
            let center = axis * (1048576. * scale);
            let body = Capsule {
                center,
                half_segment: if axis.y == 0. { 0.5 * scale } else { 0. },
                radius: 0.125 * scale,
            };
            let delta = axis * (0.11 * scale);
            let wall = block(
                7,
                center + axis * (0.25 * scale),
                Vec3::splat((0.125 - 0.11 * 0.6143799) * scale),
            );
            let direct = body.sweep(wall.shape, delta);
            assert!(direct.is_some_and(|h| (h.fraction - 0.6143799).abs() < 1e-5));
            let bounds = body.bounds().swept(delta);
            for p in [center, center + delta] {
                assert!(
                    (bounds.center - bounds.half)
                        .cmple(p - body.bounds().half)
                        .all()
                );
                assert!(
                    (bounds.center + bounds.half)
                        .cmpge(p + body.bounds().half)
                        .all()
                );
            }
            let mut tree = SpatialWorld::new(
                (0..64)
                    .map(|i| {
                        if i == 7 {
                            wall
                        } else {
                            block(i, Vec3::splat(i as f32), Vec3::ONE)
                        }
                    })
                    .collect(),
            );
            for world in [&tree, &SpatialWorld::new(vec![wall])] {
                // The near face is at 0.19258, but rounds to 0.25 if the
                // packet is built without accounting for lost precision.
                let hit = world.raycast(center, axis, 0.2 * scale, Filter::default());
                assert!(hit.is_some_and(|h| h.id == wall.id));
                assert_eq!(
                    world
                        .sweep_capsule(body, delta, Filter::default())
                        .map(|(_, h)| h.fraction),
                    direct.map(|h| h.fraction)
                );
            }
            tree.colliders.clear();
            tree.rebuild();
            tree.dynamic = vec![wall];
            assert_eq!(
                tree.sweep_capsule(body, delta, Filter::default())
                    .map(|(_, h)| h.fraction),
                direct.map(|h| h.fraction)
            );
        }
    }
    let b = Aabb {
        center: -16. * Vec3::X,
        half: Vec3::splat(0.25000024),
    };
    let swept = b.swept(16. * Vec3::X);
    assert!(swept.center.x + swept.half.x >= b.half.x);
}

#[cfg(feature = "character")]
#[test]
fn wall_clips_only_the_blocked_ramp_rise() {
    let dt = 0.05;
    for grade_z in [0., 0.25] {
        let point = |x, z| Vec3::new(x, 0.5 * x + grade_z * z, z);
        let normal = Vec3::new(-0.5, 1., -grade_z).normalize();
        let world = SpatialWorld::new(vec![
            Collider::new(
                0,
                Shape::Triangle([point(-8., -8.), point(8., -8.), point(0., 8.)]),
            ),
            block(1, Vec3::X * 1.5, Vec3::new(1., 8., 8.)),
        ]);
        for skin in [0., 0.001] {
            let mut player = Character::new(Capsule {
                center: point(-0.5, 0.) + Vec3::Y * (0.5 + (0.5 + skin) / normal.y),
                half_segment: 0.5,
                radius: 0.5,
            });
            player.skin = skin;
            player.ground = Some(normal);

            // Only the half stride before impact earns any height.
            let d = player.step(&world, Vec3::X, false, dt);
            assert!(
                (d.x - (0.5 - skin)).abs() < 1e-5 && (d.y - 0.5 * d.x).abs() < 1e-5,
                "{d:?}"
            );
            assert!(player.ground.is_some());
            let blocked = player.body.center;
            for _ in 0..16 {
                player.step(&world, Vec3::X, false, dt);
                assert!(
                    player.ground.is_some() && player.vertical_speed == 0.,
                    "{player:?}"
                );
            }
            assert!(player.body.center.abs_diff_eq(blocked, 1e-5));

            let d = player.step(&world, Vec3::X + Vec3::Z, false, dt);
            assert!(d.abs_diff_eq(Vec3::new(0., grade_z, 1.), 1e-5), "{d:?}");
            assert!(player.ground.is_some());
            for (jump, speed) in [(true, 5.22), (false, 4.24)] {
                let d = player.step(&world, Vec3::X, jump, dt);
                // The rise follows the mean speed of the tick.
                let mean = speed + 0.5 * player.gravity * dt;
                assert!((d.y - mean * dt).abs() < 1e-5, "{d:?}");
                assert!(player.ground.is_none());
            }
        }
    }
}

#[cfg(feature = "character")]
#[test]
fn steep_contacts_preserve_airborne_rise_but_cannot_lift_a_walker() {
    let ramp = SpatialWorld::new(vec![Collider::new(
        1,
        Shape::Triangle([
            Vec3::new(-10., -15., -10.),
            Vec3::new(10., 15., -10.),
            Vec3::new(0., 0., 10.),
        ]),
    )]);
    let mut body = capsule();
    body.center.y = body.half_segment + body.radius * 3.25_f32.sqrt();
    let mut player = Character::new(body);
    player.ground = Some(Vec3::Y);
    for (jump, speed) in [(true, 5.22), (false, 4.24), (false, 3.26)] {
        let d = player.step(&ramp, Vec3::new(0.6, 0., 0.1), jump, 0.05);
        assert!((player.vertical_speed - speed).abs() < 1e-5);
        // The rise follows the mean speed of the tick, half a gravity step above the last.
        let mean = speed + 0.5 * player.gravity * 0.05;
        assert!(
            (d.y - mean * 0.05).abs() < 1e-5 && (d.z - 0.1).abs() < 1e-5,
            "{d:?}"
        );
        assert!(player.ground.is_none());
    }
    let mut walker = Character::new(body);
    walker.gravity = 0.;
    for _ in 0..120 {
        walker.step(&ramp, Vec3::X * 0.02, false, 0.05);
    }
    assert!((walker.body.center.y - body.center.y).abs() < 1e-5);
    assert!(walker.body.center.x <= 0. && walker.ground.is_none());
}

#[test]
fn crossing_triangle_resolves_through_the_nearest_prism_face() {
    let [a, b, c] = [Vec3::new(0., 0., -4.), Vec3::new(0., 0., 4.), 4. * Vec3::X];
    for tri in [Shape::Triangle([a, b, c]), Shape::Triangle([c, b, a])] {
        for (x, y, normal, depth) in [
            (0.01, 0., Vec3::NEG_X, 0.26),
            (0., 0.1, Vec3::NEG_X, 0.25),
            (1.5, 0.1, Vec3::Y, 1.15),
            (1.5, -0.1, Vec3::NEG_Y, 1.15),
        ] {
            let mut body = Capsule {
                center: Vec3::new(x, y, 0.),
                half_segment: 1.,
                radius: 0.25,
            };
            let hit = body.sweep(tri, Vec3::ZERO);
            assert!(
                hit.is_some_and(
                    |h| h.contact.normal == normal && (h.contact.depth - depth).abs() < 1e-5
                ),
                "{hit:?}"
            );
            body.center += normal * depth;
            assert!(body.separation(tri).is_some_and(|h| h.depth.abs() < 1e-5));
            body.center += normal * 0.001;
            assert!(body.separation(tri).is_some_and(|h| h.depth < 0.));
        }
    }
}

#[test]
fn oriented_box_matches_axis_aligned_and_triangle_door_across_rotations() {
    use glam::Quat;
    let half = Vec3::new(0.45, 1.05, 0.04);
    let local = Aabb {
        center: Vec3::new(0.45, 1.05, 0.),
        half,
    };
    let hinge = Vec3::new(2.0, 0.0, -1.5);

    // Build the exact 12-triangle mesh of a transformed box for reference checks.
    let box_triangles = |b: OrientedBox| -> Vec<Collider> {
        let q = b.rotation.normalize();
        let h = b.half;
        let corners = [
            Vec3::new(-h.x, -h.y, -h.z),
            Vec3::new(h.x, -h.y, -h.z),
            Vec3::new(h.x, h.y, -h.z),
            Vec3::new(-h.x, h.y, -h.z),
            Vec3::new(-h.x, -h.y, h.z),
            Vec3::new(h.x, -h.y, h.z),
            Vec3::new(h.x, h.y, h.z),
            Vec3::new(-h.x, h.y, h.z),
        ]
        .map(|p| b.center + q * p);
        let faces = [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ];
        faces
            .into_iter()
            .map(|[i, j, k]| {
                Collider::new(1, Shape::Triangle([corners[i], corners[j], corners[k]]))
            })
            .collect()
    };

    // Identity rotation matches Shape::Box identically.
    let aligned_aabb = Aabb {
        center: hinge + local.center,
        half,
    };
    let aligned_obb = OrientedBox::from_transform(local, hinge, Quat::IDENTITY);
    for offset in [
        Vec3::new(0.8, 0.5, 0.6),
        Vec3::new(0.0, 0.0, 0.15),
        Vec3::new(0.42, 1.3, 0.02),
        Vec3::new(0.55, 1.3, 0.02),
        Vec3::new(0.02, 0.02, 0.01),
    ] {
        let cap = Capsule {
            center: aligned_aabb.center + offset,
            half_segment: 0.55,
            radius: 0.3,
        };
        let ca = cap.separation(Shape::Box(aligned_aabb));
        let co = cap.separation(Shape::OrientedBox(aligned_obb));
        assert!(
            ca.zip(co).is_some_and(|(a, o)| {
                a.normal.abs_diff_eq(o.normal, 1e-5) && (a.depth - o.depth).abs() < 1e-5
            }),
            "offset={offset:?} box={ca:?} obb={co:?}"
        );
    }

    // Test yawed hinged door and arbitrarily tilted OBBs against 12-triangle mesh.
    let rotations = [
        Quat::from_rotation_y(0.0),
        Quat::from_rotation_y(0.45),
        Quat::from_rotation_y(std::f32::consts::FRAC_PI_4),
        Quat::from_rotation_y(1.2),
        Quat::from_euler(glam::EulerRot::YXZ, 0.7, 0.35, -0.4),
    ];
    for q in rotations {
        let obb = OrientedBox::from_transform(local, hinge, q);
        let mut obb_world = SpatialWorld::default();
        obb_world
            .dynamic
            .push(Collider::new(1, Shape::OrientedBox(obb)));
        let tri_world = SpatialWorld {
            dynamic: box_triangles(obb),
            ..SpatialWorld::default()
        };

        // Raycasts from surrounding directions + interior start.
        for &(o, d) in &[
            (obb.center + Vec3::new(0., 0.1, 2.0), Vec3::NEG_Z),
            (
                obb.center + Vec3::new(2.0, -0.2, 2.0),
                Vec3::new(-1., 0.05, -1.),
            ),
            (
                obb.center + Vec3::new(-1.5, 0.4, -1.5),
                Vec3::new(1., -0.1, 1.),
            ),
            (obb.center + Vec3::new(0., 3.0, 0.), Vec3::NEG_Y),
            (obb.center + Vec3::new(3.0, 3.0, 3.0), Vec3::X),
        ] {
            let ho = obb_world.raycast(o, d, 10., Filter::default());
            let ht = tri_world.raycast(o, d, 10., Filter::default());
            match (ho, ht) {
                (Some(a), Some(b)) => {
                    assert!(
                        (a.distance - b.distance).abs() < 1e-4
                            && a.normal.abs_diff_eq(b.normal, 1e-4)
                            && a.point.abs_diff_eq(b.point, 1e-4),
                        "q={q:?} o={o:?} d={d:?} obb={a:?} tri={b:?}"
                    );
                }
                (None, None) => {}
                other => panic!("ray mismatch q={q:?} o={o:?} d={d:?}: {other:?}"),
            }
        }
        // Ray starting strictly inside returns distance 0 and -dir normal.
        let inside = obb_world.raycast(obb.center, Vec3::X, 5., Filter::default());
        assert!(
            inside.is_some_and(|h| h.distance == 0. && h.normal.abs_diff_eq(Vec3::NEG_X, 1e-5)),
            "inside={inside:?}"
        );

        // Swept capsule against OBB vs 12-triangle door (both short and long casts).
        for &(start_off, delta) in &[
            (Vec3::new(0., 0., 1.8), Vec3::new(0., 0., -3.0)),
            (Vec3::new(1.5, 0.2, 1.5), Vec3::new(-3.0, -0.1, -3.0)),
            (Vec3::new(-1.2, -0.3, 1.2), Vec3::new(2.4, 0.2, -2.4)),
            (Vec3::new(0., 0., 5000.), Vec3::new(0., 0., -10000.)),
        ] {
            let body = Capsule {
                center: obb.center + start_off,
                half_segment: 0.55,
                radius: 0.28,
            };
            let ho = obb_world.sweep_capsule(body, delta, Filter::default());
            let ht = tri_world.sweep_capsule(body, delta, Filter::default());
            match (ho, ht) {
                (Some((_, a)), Some((_, b))) => {
                    assert!(
                        (a.fraction - b.fraction).abs() < 2e-3
                            && a.contact.normal.dot(b.contact.normal) > 0.99,
                        "sweep mismatch q={q:?} start={start_off:?} obb={a:?} tri={b:?}"
                    );
                }
                (None, None) => {}
                other => panic!("sweep hit mismatch q={q:?}: {other:?}"),
            }
        }

        // Deep penetration separation resolves cleanly outside the OBB in one push.
        for pen in [
            Vec3::ZERO,
            Vec3::new(0.1, 0.2, 0.01),
            Vec3::new(-0.2, -0.4, -0.02),
            q * Vec3::new(0.4, 0.9, 0.03),
        ] {
            let mut body = Capsule {
                center: obb.center + pen,
                half_segment: 0.55,
                radius: 0.28,
            };
            let c = body.separation(Shape::OrientedBox(obb));
            assert!(
                c.is_some_and(|c| c.depth > 0. && c.normal.is_normalized()),
                "{c:?}"
            );
            if let Some(c) = c {
                body.center += c.normal * (c.depth + 1e-4);
                let after = body.separation(Shape::OrientedBox(obb));
                assert!(
                    after.is_some_and(|a| a.depth <= 1e-3),
                    "did not separate: pen={pen:?} push={c:?} after={after:?}"
                );
            }
        }
    }

    // Static BVH with oriented boxes exercises SIMD Packet::ray_mask (including AArch64 NEON).
    let static_obbs: Vec<_> = (0..64)
        .map(|i| {
            let x = (i % 8) as f32 * 3.0;
            let z = (i / 8) as f32 * 3.0;
            Collider::new(
                i as u32,
                Shape::OrientedBox(OrientedBox::from_transform(
                    local,
                    Vec3::new(x, 0., z),
                    Quat::from_rotation_y(i as f32 * 0.21),
                )),
            )
        })
        .collect();
    let bvh = SpatialWorld::new(static_obbs);
    let hit = bvh.raycast(Vec3::new(0.45, 1.0, -3.0), Vec3::Z, 20., Filter::default());
    assert!(hit.is_some_and(|h| h.id == 0 && h.distance > 0.), "{hit:?}");
}

#[cfg(feature = "character")]
#[test]
fn character_slides_along_angled_hinged_door_without_snagging() {
    use glam::Quat;
    let floor = Collider::new(
        0,
        Shape::Box(Aabb {
            center: Vec3::new(0., -0.5, 0.),
            half: Vec3::new(20., 0.5, 20.),
        }),
    );
    let mut world = SpatialWorld::new(vec![floor]);
    let door = OrientedBox::from_transform(
        Aabb {
            center: Vec3::new(0.5, 1.0, 0.),
            half: Vec3::new(0.5, 1.0, 0.05),
        },
        Vec3::new(0., 0., 0.),
        Quat::from_rotation_y(std::f32::consts::FRAC_PI_4),
    );
    world
        .dynamic
        .push(Collider::new(1, Shape::OrientedBox(door)));
    let mut player = Character::new(Capsule {
        center: Vec3::new(0.35, 1.0, 0.9),
        half_segment: 0.65,
        radius: 0.35,
    });
    for _ in 0..30 {
        player.step(&world, Vec3::new(0., 0., -0.08), false, 1. / 60.);
    }
    // Player should slide diagonally along the 45-degree door leaf rather than tunneling through.
    assert!(
        player.body.center.x > 0.5,
        "expected diagonal slide along hinged leaf: {:?}",
        player.body.center
    );
    assert!(
        player
            .body
            .separation(Shape::OrientedBox(door))
            .is_some_and(|c| c.depth <= 1e-3),
        "character penetrated door"
    );
}

#[cfg(feature = "character")]
#[test]
fn character_climbs_multi_id_stairs_diagonally_and_reports_rejections() {
    // Floor (id=1), riser step 1 (id=2), separate top landing collider (id=3)
    let world = SpatialWorld::new(vec![
        Collider::new(
            1,
            Shape::Box(Aabb {
                center: Vec3::new(0., -0.5, 0.),
                half: Vec3::new(10., 0.5, 10.),
            }),
        ),
        Collider::new(
            2,
            Shape::Box(Aabb {
                center: Vec3::new(1.2, 0.1, 0.),
                half: Vec3::new(0.2, 0.1, 2.0),
            }),
        ),
        Collider::new(
            3,
            Shape::Box(Aabb {
                center: Vec3::new(2.4, 0.2, 0.),
                half: Vec3::new(1.0, 0.2, 2.0),
            }),
        ),
    ]);
    let mut ch = Character::new(Capsule {
        center: Vec3::new(0.5, 0.91, -0.5),
        radius: 0.35,
        half_segment: 0.55,
    });
    ch.step_height = 0.28;
    // Settle on floor first
    for _ in 0..5 {
        ch.step(&world, Vec3::ZERO, false, 1. / 60.);
    }
    assert!(ch.ground.is_some());
    // Walk diagonally across riser (id=2) onto separate landing (id=3)
    for _ in 0..80 {
        ch.step(&world, Vec3::new(0.035, 0., 0.015), false, 1. / 60.);
    }
    assert!(
        ch.feet().y > 0.35,
        "character should climb onto separate-collider landing, feet.y={}",
        ch.feet().y
    );
    assert!(
        matches!(
            ch.last_climb,
            Some(vela_physics::character::ClimbOutcome::Climbed { .. })
        ),
        "expected recorded ClimbOutcome::Climbed, got {:?}",
        ch.last_climb
    );

    // Tall wall (0.6m > step_height 0.28m) records a rejection reason
    let wall_world = SpatialWorld::new(vec![
        Collider::new(
            1,
            Shape::Box(Aabb {
                center: Vec3::new(0., -0.5, 0.),
                half: Vec3::new(10., 0.5, 10.),
            }),
        ),
        Collider::new(
            2,
            Shape::Box(Aabb {
                center: Vec3::new(1.0, 0.5, 0.),
                half: Vec3::new(0.2, 0.5, 2.0),
            }),
        ),
    ]);
    let mut blocked = Character::new(Capsule {
        center: Vec3::new(0.4, 0.91, 0.),
        radius: 0.35,
        half_segment: 0.55,
    });
    blocked.step_height = 0.28;
    for _ in 0..5 {
        blocked.step(&wall_world, Vec3::ZERO, false, 1. / 60.);
    }
    for _ in 0..10 {
        blocked.step(&wall_world, Vec3::new(0.05, 0., 0.), false, 1. / 60.);
    }
    assert!(
        matches!(
            blocked.last_climb,
            Some(vela_physics::character::ClimbOutcome::Rejected(_))
        ),
        "expected ClimbOutcome::Rejected on tall wall, got {:?}",
        blocked.last_climb
    );
}

#[cfg(feature = "dynamics")]
#[test]
fn fast_unswept_dynamics_preserves_chain_length_and_blocks_floor() {
    let world = SpatialWorld::new(vec![Collider::new(
        1,
        Shape::Box(Aabb {
            center: Vec3::new(0., -0.5, 0.),
            half: Vec3::new(10., 0.5, 10.),
        }),
    )]);
    let mut sim = vela_physics::dynamics::Dynamics::default();
    sim.config.swept_constraints = false;
    sim.config.island_broadphase = true;
    for i in 0..12 {
        sim.bodies.push(vela_physics::dynamics::Body {
            sphere: Sphere {
                center: Vec3::new(i as f32 * 0.25, 1.2, 0.),
                radius: 0.08,
            },
            velocity: Vec3::ZERO,
            inverse_mass: if i == 0 { 0. } else { 1. },
            restitution: 0.1,
            friction: 0.4,
        });
        if i > 0 {
            sim.constraints.push(vela_physics::solver::Distance {
                a: i - 1,
                b: i,
                length: 0.25,
            });
        }
    }
    for _ in 0..120 {
        sim.step(&world, Vec3::new(0., -9.8, 0.), 1. / 60., 6);
    }
    for b in &sim.bodies {
        assert!(b.sphere.center.is_finite());
        assert!(
            b.sphere.center.y >= b.sphere.radius - 0.02,
            "chain link fell through floor: y={}",
            b.sphere.center.y
        );
    }
}

#[test]
fn narrowphase_handles_degenerate_triangle_and_nan_aabb() {
    let p =
        vela_physics::narrowphase::point_triangle(Vec3::ONE, [Vec3::ZERO, Vec3::ZERO, Vec3::ZERO]);
    assert!(p.is_finite());
    let a = Aabb {
        center: Vec3::new(f32::NAN, 0., 0.),
        half: Vec3::ONE,
    };
    let b = Aabb {
        center: Vec3::ZERO,
        half: Vec3::ONE,
    };
    assert!(a.contact(b).is_none());
}

#[test]
fn spatial_hash_3d_matches_brute_force_and_benchmarks_corridor42_coils() {
    use std::collections::HashSet;
    use std::time::Instant;
    use vela_physics::SpatialHash3D;

    // 1. Exact parity test including negative coords, dense coils, and coincident nodes
    let mut pts = Vec::with_capacity(420);
    for i in 0..400 {
        let t = i as f32 * 0.23;
        pts.push(Vec3::new(
            (t * 1.7).sin() * 1.8 - 5.0,
            (t * 0.9).cos() * 1.2 - 2.0,
            (t * 1.3).sin() * 1.5 + 3.0,
        ));
    }
    // Add 20 coincident nodes at negative origin boundary
    for _ in 0..20 {
        pts.push(Vec3::new(-0.0001, 0.0, -0.0001));
    }
    let radius = 0.38;
    let r2 = radius * radius;
    let mut brute = HashSet::new();
    for i in 0..pts.len() {
        for j in (i + 1)..pts.len() {
            if pts[i].distance_squared(pts[j]) < r2 {
                brute.insert((i, j));
            }
        }
    }
    let mut hash = SpatialHash3D::with_capacity(pts.len());
    let mut got = HashSet::new();
    let count = hash.for_each_pair(&pts, radius, |i, j, delta, d2| {
        let pair = if i < j { (i, j) } else { (j, i) };
        assert!(got.insert(pair), "duplicate pair {pair:?}");
        assert!((delta - (pts[i] - pts[j])).length_squared() < 1e-10);
        assert!((d2 - delta.length_squared()).abs() < 1e-6);
    });
    assert_eq!(count, brute.len());
    assert_eq!(got, brute);

    // 2. Benchmark Corridor 42 scale: 4,800 coiled chain nodes (120 chains x 40 nodes)
    let mut coil = Vec::with_capacity(4800);
    for c in 0..120 {
        let ox = (c % 12) as f32 * 0.45 - 2.5;
        let oz = (c / 12) as f32 * 0.45 - 2.0;
        for k in 0..40 {
            let a = k as f32 * 0.55;
            coil.push(Vec3::new(
                ox + a.cos() * 0.14,
                0.05 + k as f32 * 0.035,
                oz + a.sin() * 0.14,
            ));
        }
    }
    let mut h4800 = SpatialHash3D::with_capacity(coil.len());
    let mut total_pairs = 0usize;
    // Warmup
    total_pairs += h4800.for_each_pair(&coil, 0.16, |_, _, _, _| {});
    let iters = 30;
    let t0 = Instant::now();
    for _ in 0..iters {
        total_pairs += h4800.for_each_pair(&coil, 0.16, |i, j, _, d2| {
            std::hint::black_box((i, j, d2));
        });
    }
    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    println!(
        "POC SpatialHash3D (4,800 Corridor-42 chain nodes): {:.1} us/step ({} pairs/step)",
        us,
        total_pairs / (iters + 1)
    );
}

#[cfg(feature = "character")]
#[test]
fn character_climbs_open_riser_narrow_treads_grazing_walls_and_conduits() {
    // 1. Open-riser 6.5 cm steel diamond-plate treads with 19 cm air gaps between steps.
    let mut colliders = vec![Collider::new(
        1,
        Shape::Box(Aabb {
            center: Vec3::new(0., -0.5, 0.),
            half: Vec3::new(20., 0.5, 5.),
        }),
    )];
    let mut id = 10u32;
    for step in 0..4 {
        let x0 = 1.0 + step as f32 * 0.255;
        let y_top = (step + 1) as f32 * 0.17;
        // Thin 6.5 cm deep open-riser steel tread (no solid riser backing!)
        colliders.push(Collider::new(
            id,
            Shape::Box(Aabb {
                center: Vec3::new(x0 + 0.0325, y_top - 0.01, 0.),
                half: Vec3::new(0.0325, 0.01, 1.0),
            }),
        ));
        id += 1;
    }
    // Top landing after the 4 narrow open-riser treads
    colliders.push(Collider::new(
        id,
        Shape::Box(Aabb {
            center: Vec3::new(3.0, 0.68 - 0.05, 0.),
            half: Vec3::new(1.0, 0.05, 1.0),
        }),
    ));
    let world = SpatialWorld::new(colliders);
    let mut c = Character::new(Capsule {
        center: Vec3::new(0.3, 0.901, 0.),
        half_segment: 0.55,
        radius: 0.35,
    });
    c.step_height = 0.25;
    let dt = 1. / 60.;
    for _ in 0..95 {
        c.step(&world, Vec3::new(1.6 * dt, 0., 0.), false, dt);
    }
    assert!(
        c.feet().y >= 0.64 && c.feet().x >= 1.9,
        "failed to climb open-riser 6.5 cm treads: feet={:?}, last={:?}",
        c.feet(),
        c.last_climb
    );

    // 2 & 3. Grazing slightly tilted side wall (|normal.y| ~ 1e-4) + diagonal wall-brushing climb.
    let mut wall_colliders = vec![
        Collider::new(
            1,
            Shape::Box(Aabb {
                center: Vec3::new(0., -0.5, 0.),
                half: Vec3::new(10., 0.5, 10.),
            }),
        ),
        Collider::new(
            2,
            Shape::Box(Aabb {
                center: Vec3::new(2.0, 0.09, 0.),
                half: Vec3::new(1.0, 0.09, 2.0),
            }),
        ),
        Collider::new(
            3,
            Shape::Box(Aabb {
                center: Vec3::new(2.3, 0.18, 0.),
                half: Vec3::new(0.7, 0.18, 2.0),
            }),
        ),
        // Slightly tilted grazing stairwell wall at z = 0.352 (normal.y ~ -2e-4 and +2e-4)
        Collider::new(
            4,
            Shape::Triangle([
                Vec3::new(-2., 0., 0.352),
                Vec3::new(5., 0., 0.352),
                Vec3::new(5., 3., 0.3514),
            ]),
        ),
        Collider::new(
            5,
            Shape::Triangle([
                Vec3::new(-2., 0., 0.352),
                Vec3::new(5., 3., 0.3514),
                Vec3::new(-2., 3., 0.3514),
            ]),
        ),
        // Second grazing panel tilted slightly upward (+3e-4)
        Collider::new(
            6,
            Shape::Triangle([
                Vec3::new(-2., 0., 0.353),
                Vec3::new(5., 0., 0.353),
                Vec3::new(5., 3., 0.354),
            ]),
        ),
    ];
    // 4. Add a 1.6 cm protruding wall conduit just above shoulder height along the +Z wall
    //    (capsule head is at y=1.80, shoulder hemisphere starts at y=1.45, so at y=1.82
    //     it hangs over the shoulder during +up without blocking horizontal spawn).
    wall_colliders.push(Collider::new(
        7,
        Shape::Triangle([
            Vec3::new(-2.0, 1.82, 0.335),
            Vec3::new(5.0, 1.82, 0.335),
            Vec3::new(5.0, 1.86, 0.352),
        ]),
    ));
    wall_colliders.push(Collider::new(
        8,
        Shape::Triangle([
            Vec3::new(-2.0, 1.82, 0.335),
            Vec3::new(5.0, 1.86, 0.352),
            Vec3::new(-2.0, 1.86, 0.352),
        ]),
    ));
    let wall_world = SpatialWorld::new(wall_colliders);
    let mut brushed = Character::new(Capsule {
        center: Vec3::new(0.5, 0.901, -0.02),
        half_segment: 0.55,
        radius: 0.35,
    });
    brushed.step_height = 0.25;
    // Walk at ~20 deg into the +Z wall while climbing both steps
    let vx = 1.6 * 20_f32.to_radians().cos();
    let vz = 1.6 * 20_f32.to_radians().sin();
    for _ in 0..80 {
        brushed.step(&wall_world, Vec3::new(vx * dt, 0., vz * dt), false, dt);
    }
    assert!(
        brushed.feet().y >= 0.34,
        "grazing wall / wall-brush / conduit blocked stair climb: feet={:?}, last={:?}",
        brushed.feet(),
        brushed.last_climb
    );

    // Real low ceiling must still strictly reject with BlockedHeadroom!
    let ceil_world = SpatialWorld::new(vec![
        Collider::new(
            1,
            Shape::Box(Aabb {
                center: Vec3::new(0., -0.5, 0.),
                half: Vec3::new(10., 0.5, 10.),
            }),
        ),
        Collider::new(
            2,
            Shape::Box(Aabb {
                center: Vec3::new(1.5, 0.1, 0.),
                half: Vec3::new(0.5, 0.1, 2.0),
            }),
        ),
        // Real horizontal ceiling directly above the capsule head (feet 0 -> head 1.80)
        Collider::new(
            3,
            Shape::Box(Aabb {
                center: Vec3::new(0.5, 1.8515, 0.),
                half: Vec3::new(3.0, 0.05, 3.0),
            }),
        ),
    ]);
    let mut low_ceil = Character::new(Capsule {
        center: Vec3::new(0.64, 0.901, 0.),
        half_segment: 0.55,
        radius: 0.35,
    });
    low_ceil.step_height = 0.25;
    let out = low_ceil.try_climb(
        &ceil_world,
        Vec3::new(0.1, 0., 0.),
        45_f32.to_radians().cos(),
        Some(Vec3::NEG_X),
    );
    assert_eq!(
        out,
        vela_physics::character::ClimbOutcome::Rejected(
            vela_physics::character::ClimbRejection::BlockedHeadroom
        ),
        "real low ceiling must reject with BlockedHeadroom, got {:?}",
        out
    );
}

#[test]
fn sphere_triangle_fast_path_and_raycast_any_match_reference() {
    let tri = [
        Vec3::new(0., 0., 0.),
        Vec3::new(2., 0., 0.),
        Vec3::new(0., 0., 2.),
    ];
    let s_hit = Sphere {
        center: Vec3::new(0.5, 0.2, 0.5),
        radius: 0.3,
    };
    let c1 = s_hit.contact_triangle(tri);
    let c2 = Capsule::from(s_hit).separation(Shape::Triangle(tri));
    assert!(c1.is_some() && c2.is_some());
    if let (Some(a), Some(b)) = (c1, c2) {
        assert!((a.depth - b.depth).abs() < 1e-6);
        assert!((a.normal - b.normal).length() < 1e-6);
    }
    // Separated sphere: contact_triangle -> None, Capsule::separation -> negative depth
    let s_sep = Sphere {
        center: Vec3::new(0.5, 1.0, 0.5),
        radius: 0.3,
    };
    assert!(s_sep.contact_triangle(tri).is_none());
    assert!(
        Capsule::from(s_sep)
            .separation(Shape::Triangle(tri))
            .is_some_and(|c| c.depth < 0.)
    );
    // Degenerate triangle returns None
    let degen = [Vec3::ZERO, Vec3::X, Vec3::X * 2.];
    assert!(s_hit.contact_triangle(degen).is_none());
    assert!(
        Capsule::from(s_hit)
            .separation(Shape::Triangle(degen))
            .is_none()
    );

    // SpatialWorld::raycast_any vs raycast().is_some() across static + dynamic
    let mut world = SpatialWorld::new(vec![
        Collider::new(1, Shape::Triangle(tri)),
        Collider::new(
            2,
            Shape::Box(Aabb {
                center: Vec3::new(4., 0.5, 0.),
                half: Vec3::splat(0.5),
            }),
        ),
    ]);
    world.dynamic.push(Collider::new(
        99,
        Shape::Sphere(Sphere {
            center: Vec3::new(-3., 0.5, 0.),
            radius: 0.4,
        }),
    ));
    let rays = [
        (Vec3::new(0.5, 2., 0.5), Vec3::NEG_Y, 5.0),
        (Vec3::new(0.5, 2., 0.5), Vec3::Y, 5.0),
        (Vec3::new(0., 0.5, 0.), Vec3::X, 10.0),
        (Vec3::new(0., 0.5, 0.), Vec3::NEG_X, 10.0),
        (Vec3::new(0., 0.5, 0.), Vec3::NEG_X, 1.0),
        (Vec3::new(0., 0.5, 0.), Vec3::ZERO, 10.0),
    ];
    for (o, d, lim) in rays {
        assert_eq!(
            world.raycast_any(o, d, lim, Filter::default()),
            world.raycast(o, d, lim, Filter::default()).is_some(),
            "raycast_any mismatch for ({o:?}, {d:?}, {lim})"
        );
    }
}

#[test]
fn spatial_hash_project_built_separates_non_bonded_pairs() {
    use glam::Vec3A;
    let mut pts = vec![
        Vec3A::new(0.0, 0.0, 0.0),
        Vec3A::new(0.04, 0.0, 0.0),  // bonded to 0
        Vec3A::new(0.02, 0.01, 0.0), // separate worm colliding with 0 & 1
    ];
    let worm_of = [0u16, 0, 1];
    let mut hash = SpatialHash3D::with_capacity(pts.len());
    hash.build_a(&pts, 0.12);
    let active = hash.project_built(&mut pts, 0.10, 0.11, |i, j, delta, d2| {
        if i.abs_diff(j) == 1 && worm_of[i] == worm_of[j] {
            return Vec3A::ZERO;
        }
        let d = d2.sqrt().max(1e-6);
        delta * ((0.10 - d) * 0.5 / d)
    });
    assert!(active >= 1);
    assert!((pts[0] - pts[2]).length() >= 0.095 || (pts[1] - pts[2]).length() >= 0.095);
}

#[cfg(feature = "voxel-cache")]
#[test]
fn voxel_plane_patch_cache_merges_dense_tris_and_prevents_floor_tunneling() {
    // 2,000 coplanar micro-triangles forming a zero-thickness floor at y = 0.0
    let mut tris = Vec::with_capacity(2000);
    let mut id = 1u32;
    for ix in 0..50 {
        for iz in 0..20 {
            let x0 = ix as f32 * 0.02;
            let z0 = iz as f32 * 0.05;
            tris.push(Collider::new(
                id,
                Shape::Triangle([
                    Vec3::new(x0, 0., z0),
                    Vec3::new(x0, 0., z0 + 0.05),
                    Vec3::new(x0 + 0.02, 0., z0),
                ]),
            ));
            id += 1;
            tris.push(Collider::new(
                id,
                Shape::Triangle([
                    Vec3::new(x0 + 0.02, 0., z0),
                    Vec3::new(x0, 0., z0 + 0.05),
                    Vec3::new(x0 + 0.02, 0., z0 + 0.05),
                ]),
            ));
            id += 1;
        }
    }
    let mut world = SpatialWorld::new(tris);
    let mut cache = vela_physics::PlanePatchCache::default();
    let r = 0.047;
    // Sphere started above floor (old_p.y = 0.05), got crushed far below zero-thickness floor (p.y = -0.06)!
    let res = cache.resolve_sphere(
        &world,
        Filter::default(),
        Vec3::new(0.2, 0.05, 0.2),
        Vec3::new(0.2, -0.06, 0.2),
        r,
    );
    assert!(res.hits >= 1);
    assert!(
        res.position.y >= r - 1e-4,
        "sphere tunneled through zero-thickness floor: {:?}",
        res
    );
    assert!(res.normal.is_some_and(|n| n.y > 0.99));
    // Verify 2,000 micro-tris collapsed into a single 4-wide block (<= 1 patch)
    assert!(cache.blocks.len() <= 2 && cache.blocks.iter().all(|b| b.active_mask == 1));

    // World rebuild invalidates epoch cleanly
    let old_epoch = cache.world_epoch;
    world.rebuild();
    assert_ne!(world.epoch, old_epoch);
    let _ = cache.resolve_sphere(
        &world,
        Filter::default(),
        Vec3::new(0.2, 0.05, 0.2),
        Vec3::new(0.2, 0.02, 0.2),
        r,
    );
    assert_eq!(cache.world_epoch, world.epoch);
}

#[cfg(all(feature = "voxel-cache", feature = "crawlers", feature = "character"))]
#[test]
fn voxel_cache_doorway_dynamic_support_and_simd_bench() {
    use glam::{Quat, Vec3A};
    use std::time::Instant;
    use vela_physics::{
        Aabb, Capsule, Character, Collider, Filter, OrientedBox, PlanePatchCache, PlanePatchConfig,
        Shape, SpatialHash3D, SpatialWorld,
        crawlers::chain::{
            ChainLocomotionConfig, ChainState, ChainStepInput, ScatterConfig, StackedContactConfig,
            project_chain_contacts, scatter_chains, step_chain_locomotion,
        },
        voxel_cache::{resolve_blocks_scalar, resolve_blocks_with_limit},
    };

    // 1. Coplanar triangles separated by a 0.12 m doorway gap MUST NOT merge across the gap.
    let wall_a = Shape::Triangle([
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.25, 0.0),
        Vec3::new(0.0, 0.0, 0.08),
    ]);
    let wall_b = Shape::Triangle([
        Vec3::new(0.0, 0.0, 0.20),
        Vec3::new(0.0, 0.25, 0.20),
        Vec3::new(0.0, 0.0, 0.28),
    ]);
    let floor = Shape::Box(Aabb {
        center: Vec3::new(0.2, -0.05, 0.14),
        half: Vec3::new(1.0, 0.05, 1.0),
    });
    let tall_wall = Shape::Box(Aabb {
        center: Vec3::new(0.55, 1.0, 0.14),
        half: Vec3::new(0.05, 1.0, 1.0), // unclamped top_y = 2.0 across multiple voxels!
    });
    let obb = Shape::OrientedBox(OrientedBox {
        center: Vec3::new(-0.6, 0.2, 0.0),
        half: Vec3::new(0.15, 0.2, 0.15),
        rotation: Quat::from_rotation_y(0.5),
    });
    let pillar = Shape::Capsule(Capsule {
        center: Vec3::new(0.2, 0.5, -0.6),
        half_segment: 0.4,
        radius: 0.12,
    });
    let mut world = SpatialWorld::new(vec![
        Collider::new(1, wall_a),
        Collider::new(2, wall_b),
        Collider::new(3, floor),
        Collider::new(4, tall_wall),
        Collider::new(5, obb),
        Collider::new(6, pillar),
    ]);
    world.rebuild();
    let mut cache = PlanePatchCache::new(PlanePatchConfig {
        cell_size: 0.4,
        ..Default::default()
    });

    // Sphere passing straight through the 0.12 m doorway gap at z=0.14, x=0.0 must NOT hit merged wall!
    let res_gap = cache.resolve_sphere(
        &world,
        Filter::default(),
        Vec3::new(-0.08, 0.12, 0.14),
        Vec3::new(0.0, 0.12, 0.14),
        0.04,
    );
    assert_eq!(
        res_gap.hits, 0,
        "doorway gap was bridged by coplanar merge!"
    );

    // 2. support_for_sphere prefers tall wall over floor and reports unclamped top_y (2.0) rise!
    let sup = cache.support_for_sphere(
        &world,
        Filter::default(),
        Vec3A::new(0.47, 0.05, 0.14),
        0.08,
        0.45,
    );
    let (n, rise) = sup.unwrap_or((Vec3A::ZERO, -1.0));
    assert!(n.x < -0.9, "expected wall normal (-X), got {n:?}");
    assert!(
        (rise - 1.95).abs() < 0.05,
        "expected unclamped wall rise ~1.95, got {rise}"
    );

    // 3. Static OBB & Capsule + Live dynamic hinged door (without bumping world.epoch!).
    let res_obb = cache.resolve_sphere(
        &world,
        Filter::default(),
        Vec3::new(-0.2, 0.2, 0.0),
        Vec3::new(-0.48, 0.2, 0.0),
        0.1,
    );
    assert!(
        res_obb.hits > 0,
        "static OBB must be resolved by PlanePatchCache"
    );

    let res_cap = cache.resolve_sphere(
        &world,
        Filter::default(),
        Vec3::new(0.2, 0.5, -0.3),
        Vec3::new(0.2, 0.5, -0.45),
        0.08,
    );
    assert!(
        res_cap.hits > 0,
        "static Capsule must be resolved by PlanePatchCache"
    );

    world.dynamic.push(Collider::new(
        99,
        Shape::OrientedBox(OrientedBox {
            center: Vec3::new(0.0, 0.15, 0.14),
            half: Vec3::new(0.03, 0.2, 0.1),
            rotation: Quat::IDENTITY,
        }),
    ));
    let res_door = cache.resolve_sphere(
        &world,
        Filter::default(),
        Vec3::new(-0.08, 0.12, 0.14),
        Vec3::new(0.0, 0.12, 0.14),
        0.04,
    );
    assert!(
        res_door.hits > 0,
        "live world.dynamic door must block doorway immediately"
    );

    // 4. Downhill climb suppression + N=80 > 64 chain locomotion + scatter_chains + stacked contacts.
    let n_beads = 80usize;
    let pts: Vec<Vec3A> = (0..n_beads)
        .map(|i| Vec3A::new(0.0, 2.0, -(i as f32) * 0.1))
        .collect();
    let mut vels = vec![Vec3A::ZERO; n_beads];
    let sups = vec![Some((Vec3A::NEG_Z, 1.5)); n_beads]; // pressing into a stair riser wall!
    let mut rest = vec![0.1; n_beads - 1];
    let state = ChainState {
        phase: 0.0,
        frequency: 6.0,
        axis: Vec3A::X,
        tint: 0.2,
        heading: Vec3A::Z,
    };
    let cfg = ChainLocomotionConfig::default();
    let mut pts_up = pts.clone();
    let mut st_up = state;
    step_chain_locomotion(
        &mut pts_up,
        &vels,
        &sups,
        &mut rest,
        &mut st_up,
        ChainStepInput::new(Vec3A::new(0.0, 3.0, 5.0), 0.5, 1.0 / 60.0, 1.0),
        &cfg,
    );
    let mut pts_down = pts.clone();
    let mut st_down = state;
    step_chain_locomotion(
        &mut pts_down,
        &vels,
        &sups,
        &mut rest,
        &mut st_down,
        ChainStepInput::new(Vec3A::new(0.0, 0.0, 5.0), 0.5, 1.0 / 60.0, 1.0),
        &cfg,
    );
    assert!(
        pts_up[0].y > pts_down[0].y + 1e-4,
        "downhill climb suppression should keep head lower than uphill ({} vs {})",
        pts_down[0].y,
        pts_up[0].y
    );
    assert!(pts_down.iter().all(|p| p.is_finite()));

    scatter_chains(
        &pts,
        &mut vels,
        &[state],
        n_beads,
        Vec3A::ZERO,
        4.0,
        &ScatterConfig::default(),
    );
    assert!(
        vels[0].length() > 0.1,
        "scatter_chains should impart velocity"
    );

    let mut stack_pts = vec![Vec3A::new(0.0, 0.0, 0.0), Vec3A::new(0.0, 0.05, 0.0)];
    let stack_prev = stack_pts.clone();
    let mut hash = SpatialHash3D::new();
    hash.build_a(&stack_pts, 0.2);
    let contacts = project_chain_contacts(
        &hash,
        &mut stack_pts,
        &stack_prev,
        &[0, 1],
        &[Vec3A::X, Vec3A::Z],
        &StackedContactConfig::default(),
    );
    assert!(contacts > 0);
    assert!(
        stack_pts[1].z > 0.0,
        "upper worm should receive riding thrust along its +Z heading"
    );

    // 5. Character coyote jump + landing speed event.
    let floor_world = SpatialWorld::new(vec![Collider::new(
        1,
        Shape::Box(Aabb {
            center: Vec3::new(0.0, -0.5, 0.0),
            half: Vec3::new(10.0, 0.5, 10.0),
        }),
    )]);
    let mut ch = Character::new(Capsule {
        center: Vec3::new(0.0, 3.0, 0.0),
        half_segment: 0.5,
        radius: 0.35,
    });
    let mut landed = 0.0f32;
    for _ in 0..120 {
        let out = ch.step_with_outcome(&floor_world, Vec3::ZERO, false, 1.0 / 60.0);
        if out.landed_speed > 0.0 {
            landed = out.landed_speed;
            break;
        }
    }
    assert!(
        landed > 4.0,
        "expected touchdown impact speed > 4 m/s, got {landed}"
    );
    // Step off / airborne coyote jump:
    ch.body.center.y += 1.0;
    ch.ground = None;
    ch.vertical_speed = -1.0;
    ch.jump_ungrounded();
    assert_eq!(ch.vertical_speed, ch.jump_speed);
    let moved = ch.step(&floor_world, Vec3::ZERO, false, 1.0 / 60.0);
    assert!(
        moved.y > 0.0,
        "jump_ungrounded should launch upward on next step"
    );

    // 6. SIMD vs scalar parity + benchmark on resolve_blocks_with_limit.
    let blocks = &cache.blocks;
    if !blocks.is_empty() {
        let old_p = Vec3::new(0.2, 0.08, 0.14);
        let cur_p = Vec3::new(0.2, 0.02, 0.14);
        let r_simd = resolve_blocks_with_limit(blocks, old_p, cur_p, 0.05, -0.025, 0.25);
        let r_scal = resolve_blocks_scalar(blocks, old_p, cur_p, 0.05, -0.025, 0.25);
        assert_eq!(r_simd.hits, r_scal.hits);
        assert!((r_simd.position - r_scal.position).length() < 1e-5);

        let iters = 50_000usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            std::hint::black_box(resolve_blocks_scalar(
                blocks, old_p, cur_p, 0.05, -0.025, 0.25,
            ));
        }
        let dt_scal = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let t1 = Instant::now();
        for _ in 0..iters {
            std::hint::black_box(resolve_blocks_with_limit(
                blocks, old_p, cur_p, 0.05, -0.025, 0.25,
            ));
        }
        let dt_simd = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!(
            "PlanePatchCache resolve_blocks ({} blocks): scalar={dt_scal:.4} us | SIMD={dt_simd:.4} us ({:.2}x)",
            blocks.len(),
            dt_scal / dt_simd.max(1e-9),
        );
    }
}

#[test]
fn oriented_capsule_surface_tags_and_query_batch_parity() {
    use glam::Quat;
    use vela_physics::{OrientedBox, OrientedCapsule, TriangleSurface};

    // 1. Collider::surface fits in existing padding (zero size bloat vs Shape + 16B).
    assert!(core::mem::size_of::<Collider>() <= core::mem::size_of::<Shape>() + 16);

    // 2. OrientedCapsule narrowphase, raycast, overlap, sweep.
    let oc = OrientedCapsule::from_transform(
        Vec3::new(0.0, 1.0, 0.0),
        0.5,
        0.2,
        Quat::from_rotation_z(core::f32::consts::FRAC_PI_4),
    );
    assert!(oc.valid());
    let floor_tri = [
        Vec3::new(-4.0, 0.4, -4.0),
        Vec3::new(4.0, 0.4, -4.0),
        Vec3::new(0.0, 0.4, 4.0),
    ];
    let tri_col = Collider::new(7, Shape::Triangle(floor_tri)).with_surface(42);
    let ts = TriangleSurface::from_collider(&tri_col);
    assert!(ts.is_some());
    if let Some(ts) = ts {
        assert_eq!(ts.surface, 42);
        assert!(ts.normal.y.abs() > 0.99);
    }
    let world = SpatialWorld::new(vec![
        tri_col,
        Collider::new(8, Shape::OrientedCapsule(oc)).with_surface(99),
    ]);
    let ray = Ray {
        origin: Vec3::new(0.0, 2.5, 0.0),
        direction: Vec3::NEG_Y,
    };
    let hit = ray
        .hit(&world.colliders[0], 10.0)
        .or_else(|| world.raycast(ray.origin, ray.direction, 10.0, Filter::default()));
    assert!(hit.is_some());
    let oc_hit = world.raycast(
        Vec3::new(0.0, 1.0, 2.0),
        Vec3::NEG_Z,
        5.0,
        Filter::default(),
    );
    assert!(oc_hit.is_some());
    if let Some(h) = oc_hit {
        assert_eq!(h.id, 8);
        assert_eq!(h.surface, 99);
    }

    let probe_oc = OrientedCapsule::new(Vec3::new(0.0, 0.55, 0.0), Vec3::new(0.4, 0.95, 0.0), 0.2);
    let mut overlaps = 0usize;
    world.overlap_oriented_capsule(probe_oc, Filter::default(), |_, ct| {
        assert!(ct.depth >= 0.0);
        overlaps += 1;
    });
    assert!(overlaps >= 1);
    let sw = world.sweep_oriented_capsule(
        OrientedCapsule::new(Vec3::new(0.0, 2.0, 0.0), Vec3::new(0.4, 2.4, 0.0), 0.15),
        Vec3::new(0.0, -3.0, 0.0),
        Filter::default(),
    );
    assert!(sw.is_some());

    // 3. SpatialWorld::query_with_bounds & query_batch exact parity against single queries.
    let mut tris = Vec::with_capacity(1200);
    for i in 0..1200u32 {
        let gx = (i % 40) as f32 * 0.5;
        let gz = (i / 40) as f32 * 0.5;
        tris.push(
            Collider::new(
                i + 1,
                Shape::Triangle([
                    Vec3::new(gx, 0.0, gz),
                    Vec3::new(gx + 0.5, 0.0, gz),
                    Vec3::new(gx, 0.0, gz + 0.5),
                ]),
            )
            .with_surface((i % 5) + 1),
        );
    }
    let mut big_world = SpatialWorld::new(tris);
    big_world.dynamic.push(Collider::new(
        9000,
        Shape::OrientedBox(OrientedBox::new(
            Vec3::new(5.0, 0.5, 5.0),
            Vec3::new(0.4, 1.0, 0.05),
            Quat::from_rotation_y(0.5),
        )),
    ));
    let mut boxes = Vec::with_capacity(21);
    for k in 0..21 {
        let x = 4.5 + (k % 3) as f32 * 0.4;
        let z = 4.5 + (k / 3) as f32 * 0.3;
        boxes.push(Aabb {
            center: Vec3::new(x, 0.1, z),
            half: Vec3::new(0.25, 0.25, 0.25),
        });
    }
    let mut single_pairs = Vec::new();
    for (qi, &b) in boxes.iter().enumerate() {
        big_world.query_with_bounds(b, Filter::default(), |c, bounds| {
            assert!(b.overlaps(bounds));
            single_pairs.push((qi, c.id));
        });
    }
    let mut batch_pairs = Vec::new();
    big_world.query_batch(&boxes, Filter::default(), |qi, c, bounds| {
        assert!(boxes[qi].overlaps(bounds));
        batch_pairs.push((qi, c.id));
    });
    single_pairs.sort_unstable();
    batch_pairs.sort_unstable();
    assert_eq!(single_pairs, batch_pairs);
    assert!(!batch_pairs.is_empty());
}

#[cfg(feature = "voxel-cache")]
#[test]
fn voxel_cache_dynamic_culling_bevel_reject_and_batch_parity() {
    use glam::{Quat, Vec3A};
    use vela_physics::{OrientedBox, PlanePatchCache, PlanePatchConfig};

    // PlanePatchCache: SIMD dynamic culling parity, min_wall_rise bevel reject, scratch cap.
    let mut door_world = SpatialWorld::new(vec![
        Collider::new(
            1,
            Shape::Box(Aabb {
                center: Vec3::new(0.0, -0.1, 0.0),
                half: Vec3::new(20.0, 0.1, 20.0),
            }),
        ),
        // Tiny 2cm bevel step on the floor (should be rejected when min_wall_rise = 0.08)
        Collider::new(
            2,
            Shape::Box(Aabb {
                center: Vec3::new(0.5, 0.01, 0.0),
                half: Vec3::new(0.05, 0.01, 1.0),
            }),
        ),
    ]);
    for d in 0..30u32 {
        door_world.dynamic.push(Collider::new(
            100 + d,
            Shape::OrientedBox(OrientedBox::new(
                Vec3::new((d as f32) * 3.0 + 1.0, 1.0, 0.0),
                Vec3::new(0.45, 1.0, 0.05),
                Quat::from_rotation_y(d as f32 * 0.2),
            )),
        ));
    }
    let mut cache = PlanePatchCache::new(PlanePatchConfig {
        min_wall_rise: 0.08,
        ..PlanePatchConfig::default()
    });
    // Near the 2cm bevel at x=0.42, y=0.05: rise = 0.02 - 0.05 = 0 < 0.08 -> must return floor (+Y), not wall!
    let sup = cache.support_for_sphere(
        &door_world,
        Filter::default(),
        Vec3A::new(0.42, 0.05, 0.0),
        0.08,
        0.55,
    );
    assert!(sup.is_some());
    if let Some((n, _rise)) = sup {
        assert!(
            n.y > 0.8,
            "bevel sliver should not hijack floor support, got {n:?}"
        );
    }

    // Batch resolve parity vs single resolve
    let prev = vec![
        Vec3A::new(0.0, 0.12, 0.0),
        Vec3A::new(0.95, 0.5, 0.0),
        Vec3A::new(10.0, 0.12, 0.0),
    ];
    let mut pts_batch = vec![
        Vec3A::new(0.0, 0.02, 0.0),
        Vec3A::new(1.0, 0.5, 0.0),
        Vec3A::new(10.0, 0.02, 0.0),
    ];
    let mut pts_single = pts_batch.clone();
    let radii = [0.05f32; 3];
    let hits_batch = cache.resolve_spheres_a(
        &door_world,
        Filter::default(),
        &prev,
        &mut pts_batch,
        &radii,
        None,
    );
    let mut hits_single = 0usize;
    for i in 0..prev.len() {
        let r = cache.resolve_sphere(
            &door_world,
            Filter::default(),
            Vec3::from(prev[i]),
            Vec3::from(pts_single[i]),
            radii[i],
        );
        pts_single[i] = Vec3A::from(r.position);
        if r.hits > 0 {
            hits_single += 1;
        }
    }
    assert_eq!(hits_batch, hits_single);
    for (a, b) in pts_batch.iter().zip(&pts_single) {
        assert!((*a - *b).length() < 1e-5);
    }
    let mut sup_batch = vec![None; prev.len()];
    cache.support_for_spheres_a(
        &door_world,
        Filter::default(),
        &pts_batch,
        0.08,
        0.55,
        &mut sup_batch,
    );
    assert!(sup_batch[0].is_some());
}

#[cfg(feature = "crawlers")]
#[test]
fn chain_speed_scale_and_severed_chunk_contacts() {
    use glam::Vec3A;
    use vela_physics::{
        SpatialHash3D,
        crawlers::chain::{
            ChainContactOptions, ChainLocomotionConfig, ChainState, ChainStepInput,
            StackedContactConfig, project_chain_contacts_with, step_chain_locomotion,
        },
    };

    // Crawlers: speed_scale & severed chunk contact discontinuity + dead mask
    let cfg = ChainLocomotionConfig::default();
    let mut p_fast = vec![
        Vec3A::new(0.0, 0.05, 0.0),
        Vec3A::new(0.0, 0.05, -0.08),
        Vec3A::new(0.0, 0.05, -0.16),
    ];
    let mut p_slow = p_fast.clone();
    let vels = vec![Vec3A::ZERO; 3];
    let sups = vec![Some((Vec3A::Y, 0.0)); 3];
    let mut rest = vec![0.08; 2];
    let mut s_fast = ChainState {
        phase: 0.0,
        frequency: 8.0,
        axis: Vec3A::X,
        tint: 0.2,
        heading: Vec3A::Z,
    };
    let mut s_slow = s_fast;
    step_chain_locomotion(
        &mut p_fast,
        &vels,
        &sups,
        &mut rest,
        &mut s_fast,
        ChainStepInput::new(Vec3A::new(0.0, 0.05, 5.0), 0.2, 1.0 / 60.0, 1.0).with_speed_scale(2.0),
        &cfg,
    );
    step_chain_locomotion(
        &mut p_slow,
        &vels,
        &sups,
        &mut rest,
        &mut s_slow,
        ChainStepInput::new(Vec3A::new(0.0, 0.05, 5.0), 0.2, 1.0 / 60.0, 1.0)
            .with_speed_scale(0.25),
        &cfg,
    );
    assert!(p_fast[0].z > p_slow[0].z);

    // Severed halves in same chain_of=[0, 0] with distinct chunk_of=[0, 1] MUST collide!
    let mut cut_pts = vec![Vec3A::new(0.0, 0.0, 0.0), Vec3A::new(0.0, 0.04, 0.0)];
    let cut_prev = cut_pts.clone();
    let mut hash = SpatialHash3D::new();
    hash.build_a(&cut_pts, 0.2);
    let cut_hits = project_chain_contacts_with(
        &hash,
        &mut cut_pts,
        &cut_prev,
        &[0, 0],
        &[Vec3A::Z],
        &StackedContactConfig::default(),
        ChainContactOptions {
            chunk_of: Some(&[0, 1]),
            friction_of: Some(&[0.8, 0.8]),
            dead_of: Some(&[true, true]),
        },
    );
    assert!(cut_hits > 0, "severed chunks must collide across the cut");
    assert!(
        cut_pts[1].z.abs() < 1e-6,
        "dead chunk must not get riding thrust"
    );
}

#[cfg(feature = "articulated")]
#[test]
fn articulated_featherstone_aba_21_link_ragdoll_motors_and_contacts() {
    use glam::Quat;
    use vela_physics::articulated::{
        ArticulatedBody, JointKind, JointLimits, JointMotor, Link, LinkShape, SpatialInertia,
    };

    // Build a 21-link humanoid articulated body (pelvis + spine + head + 2 arms + 2 legs).
    let mut links = Vec::with_capacity(21);
    links.push(Link::new(
        None,
        Vec3::ZERO,
        JointKind::Fixed,
        SpatialInertia::capsule_y(14.0, 0.12, 0.14),
        LinkShape::Capsule {
            a: Vec3::new(0.0, -0.1, 0.0),
            b: Vec3::new(0.0, 0.1, 0.0),
            radius: 0.14,
        },
    ));
    for i in 1..21usize {
        let parent = match i {
            1 => 0,
            2 => 1,
            3 => 2,
            4 => 3,
            5 => 2,
            6 => 5,
            7 => 6,
            8 => 7,
            9 => 2,
            10 => 9,
            11 => 10,
            12 => 11,
            13 => 0,
            14 => 13,
            15 => 14,
            16 => 15,
            17 => 0,
            18 => 17,
            19 => 18,
            _ => 19,
        };
        let offset = match i {
            1..=4 => Vec3::new(0.0, 0.18, 0.0),
            5 => Vec3::new(-0.2, 0.1, 0.0),
            9 => Vec3::new(0.2, 0.1, 0.0),
            6..=8 | 10..=12 => Vec3::new(0.0, -0.22, 0.0),
            13 => Vec3::new(-0.12, -0.08, 0.0),
            17 => Vec3::new(0.12, -0.08, 0.0),
            _ => Vec3::new(0.0, -0.28, 0.0),
        };
        let (joint, limits, motor) = if i % 2 == 0 {
            (
                JointKind::Revolute { axis: Vec3::X },
                JointLimits::Revolute {
                    min: -1.4,
                    max: 1.4,
                },
                JointMotor {
                    target_angle: 0.25,
                    stiffness: 60.0,
                    damping: 6.0,
                    max_torque: 80.0,
                    ..JointMotor::default()
                },
            )
        } else {
            (
                JointKind::Spherical,
                JointLimits::Spherical {
                    swing_x: 1.2,
                    swing_z: 1.2,
                    twist_min: -0.9,
                    twist_max: 0.9,
                },
                JointMotor {
                    target_quat: Quat::IDENTITY,
                    stiffness: 50.0,
                    damping: 5.0,
                    max_torque: 80.0,
                    ..JointMotor::default()
                },
            )
        };
        links.push(
            Link::new(
                Some(parent),
                offset,
                joint,
                SpatialInertia::capsule_y(3.0, 0.1, 0.06),
                LinkShape::Capsule {
                    a: Vec3::new(0.0, -0.1, 0.0),
                    b: Vec3::new(0.0, 0.1, 0.0),
                    radius: 0.06,
                },
            )
            .with_limits(limits)
            .with_motor(motor),
        );
    }

    let floor = SpatialWorld::new(vec![Collider::new(
        1,
        Shape::Box(Aabb {
            center: Vec3::new(0.0, -0.5, 0.0),
            half: Vec3::new(20.0, 0.5, 20.0),
        }),
    )]);

    let mut ragdoll = ArticulatedBody::new(links, Vec3::new(0.0, 1.5, 0.0), Quat::IDENTITY);
    ragdoll.self_pairs = vec![(8, 12), (16, 20)];

    for _ in 0..120 {
        ragdoll.step_world(&floor, Filter::default(), 1.0 / 120.0);
    }
    assert!(ragdoll.root_pos.is_finite());
    assert!(
        ragdoll.root_pos.y > -0.15 && ragdoll.root_pos.y < 2.0,
        "ragdoll should settle stably on floor, got root_pos={:?}",
        ragdoll.root_pos
    );
    for (idx, l) in ragdoll.links.iter().enumerate() {
        assert!(l.world_pos.is_finite(), "link {idx} non-finite pos");
        assert!(
            l.world_pos.y > -0.25,
            "link {idx} fell through floor: {:?}",
            l.world_pos
        );
    }

    // Verify O(depth) external impulse imparts upward velocity cleanly
    let pre_vy = ragdoll.point_velocity(4, ragdoll.links[4].world_pos).y;
    ragdoll.apply_world_impulse(4, Vec3::new(0.0, 5.0, 0.0), ragdoll.links[4].world_pos);
    let post_vy = ragdoll.point_velocity(4, ragdoll.links[4].world_pos).y;
    assert!(
        post_vy > pre_vy + 0.1,
        "impulse on head link must increase upward velocity ({pre_vy} -> {post_vy})"
    );
}

#[cfg(feature = "articulated")]
#[test]
fn articulated_spatial_dot_nan_padding_and_solver_invariants() {
    use glam::{Quat, Vec3A};
    use vela_physics::articulated::{
        ArticulatedBody, JointKind, JointLimits, JointMotor, Link, LinkShape, SpatialInertia,
        SpatialVec,
    };

    // 1. SpatialVec::dot must never read uninitialized/NaN Vec3A lane 3 padding.
    let mut a = SpatialVec::new(Vec3A::new(1.0, 2.0, 3.0), Vec3A::new(4.0, 5.0, 6.0));
    let mut b = SpatialVec::new(Vec3A::new(-2.0, 0.5, 1.0), Vec3A::new(0.25, -1.0, 2.0));
    let nan_bits = f32::NAN.to_bits();
    // SAFETY: Vec3A has size 16 / align 16 with 4th f32 lane padding.
    unsafe {
        (&mut a.ang as *mut Vec3A as *mut u32)
            .add(3)
            .write(nan_bits);
        (&mut a.lin as *mut Vec3A as *mut u32)
            .add(3)
            .write(nan_bits);
        (&mut b.ang as *mut Vec3A as *mut u32)
            .add(3)
            .write(nan_bits);
        (&mut b.lin as *mut Vec3A as *mut u32)
            .add(3)
            .write(nan_bits);
    }
    let d = a.dot(b);
    let expected = 1.0 * -2.0 + 2.0 * 0.5 + 3.0 * 1.0 + 4.0 * 0.25 + -5.0 + 6.0 * 2.0;
    assert!(
        d.is_finite() && (d - expected).abs() < 1e-5,
        "got {d}, expected {expected}"
    );

    let empty = SpatialWorld::new(vec![]);

    // 2. Cross-branch impulse propagation updates sibling link velocity after flush_velocities().
    let sphere_inertia = SpatialInertia::sphere(2.0, 0.2);
    let child_inertia = SpatialInertia::sphere(1.0, 0.15);
    let links = vec![
        Link::new(
            None,
            Vec3::ZERO,
            JointKind::Fixed,
            sphere_inertia,
            LinkShape::Sphere {
                offset: Vec3::ZERO,
                radius: 0.2,
            },
        ),
        Link::new(
            Some(0),
            Vec3::new(-0.5, 0.0, 0.0),
            JointKind::Revolute { axis: Vec3::Z },
            child_inertia,
            LinkShape::Sphere {
                offset: Vec3::ZERO,
                radius: 0.15,
            },
        ),
        Link::new(
            Some(0),
            Vec3::new(0.5, 0.0, 0.0),
            JointKind::Revolute { axis: Vec3::Z },
            child_inertia,
            LinkShape::Sphere {
                offset: Vec3::ZERO,
                radius: 0.15,
            },
        ),
    ];
    let mut body = ArticulatedBody::new(links, Vec3::new(0.0, 2.0, 0.0), Quat::IDENTITY);
    body.config.gravity = [0.0; 3];
    body.step_world(&empty, Filter::default(), 1.0 / 120.0);
    let left_pos = body.links[1].world_pos;
    let right_pos = body.links[2].world_pos;
    body.apply_world_impulse(1, Vec3::new(0.0, 4.0, 0.0), left_pos);
    body.flush_velocities();
    let v_right = body.point_velocity(2, right_pos);
    assert!(
        v_right.length() > 1e-3,
        "impulse on left branch must propagate across root to right branch, got {v_right:?}"
    );

    let floor = SpatialWorld::new(vec![Collider::new(
        1,
        Shape::Box(Aabb {
            center: Vec3::new(0.0, -0.5, 0.0),
            half: Vec3::new(20.0, 0.5, 20.0),
        }),
    )]);

    // 3. Restitution bounce survives multi-iteration PGS solver.
    let mut ball_link = Link::new(
        None,
        Vec3::ZERO,
        JointKind::Fixed,
        SpatialInertia::sphere(1.0, 0.2),
        LinkShape::Sphere {
            offset: Vec3::ZERO,
            radius: 0.2,
        },
    );
    ball_link.restitution = 0.8;
    let mut ball = ArticulatedBody::new(vec![ball_link], Vec3::new(0.0, 0.19, 0.0), Quat::IDENTITY);
    ball.config.gravity = [0.0; 3];
    ball.root_vel.lin = Vec3A::new(0.0, -5.0, 0.0);
    ball.step_world(&floor, Filter::default(), 1.0 / 120.0);
    let vy_after = ball.root_vel.lin.y;
    assert!(
        vy_after > 3.5,
        "restitution=0.8 bounce from -5 m/s must rebound near +4 m/s, got {vy_after}"
    );

    // 4. Split-impulse penetration recovery lifts body out of floor without injecting upward rebound velocity.
    let mut sunk_link = Link::new(
        None,
        Vec3::ZERO,
        JointKind::Fixed,
        SpatialInertia::sphere(1.0, 0.2),
        LinkShape::Sphere {
            offset: Vec3::ZERO,
            radius: 0.2,
        },
    );
    sunk_link.restitution = 0.0;
    let mut sunk = ArticulatedBody::new(vec![sunk_link], Vec3::new(0.0, 0.12, 0.0), Quat::IDENTITY);
    sunk.config.gravity = [0.0; 3];
    sunk.step_world(&floor, Filter::default(), 1.0 / 60.0);
    assert!(
        sunk.root_pos.y > 0.13,
        "split impulse must depenetrate sunk sphere upward, got y={}",
        sunk.root_pos.y
    );
    assert!(
        sunk.root_vel.lin.y.abs() < 1e-2,
        "split impulse must not inject persistent upward velocity, got {}",
        sunk.root_vel.lin.y
    );

    // 5. Spherical swing limit under 180° twist stays finite and bounded under implicit damping.
    let mut twisted = ArticulatedBody::new(
        vec![
            Link::new(
                None,
                Vec3::ZERO,
                JointKind::Fixed,
                SpatialInertia::sphere(5.0, 0.2),
                LinkShape::Sphere {
                    offset: Vec3::ZERO,
                    radius: 0.2,
                },
            ),
            Link::new(
                Some(0),
                Vec3::new(0.0, -0.4, 0.0),
                JointKind::Spherical,
                SpatialInertia::sphere(0.2, 0.05),
                LinkShape::Sphere {
                    offset: Vec3::ZERO,
                    radius: 0.1,
                },
            )
            .with_limits(JointLimits::Spherical {
                swing_x: 0.4,
                swing_z: 0.4,
                twist_min: -0.5,
                twist_max: 0.5,
            })
            .with_motor(JointMotor {
                target_quat: Quat::IDENTITY,
                stiffness: 200.0,
                damping: 20.0,
                max_torque: 100.0,
                ..JointMotor::default()
            }),
        ],
        Vec3::new(0.0, 2.0, 0.0),
        Quat::IDENTITY,
    );
    twisted.links[1].q_quat =
        Quat::from_rotation_y(std::f32::consts::PI) * Quat::from_rotation_x(1.2);
    for _ in 0..30 {
        twisted.step_world(&empty, Filter::default(), 1.0 / 120.0);
    }
    assert!(twisted.links[1].q_quat.is_finite() && twisted.links[1].world_pos.is_finite());
}

#[test]
fn soa_batch_mask_matches_scalar_overlap_for_every_limit() {
    use vela_physics::broadphase::{SoaBoxes64, test_soa_queries_64};

    // Irregular coordinates from a small LCG; limits of every residue reach each SIMD tail.
    let mut seed = 0x9E37_79B9u32;
    let mut next = |scale: f32| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * scale
    };
    let mut hits = 0u32;
    for round in 0..32u64 {
        let mut min = [[0f32; 64]; 3];
        let mut max = [[0f32; 64]; 3];
        for (min, max) in min.iter_mut().zip(&mut max) {
            for (min, max) in min.iter_mut().zip(max) {
                *min = next(7.3);
                *max = *min + next(2.9).abs();
            }
        }
        let cmin = [next(5.1), next(5.1), next(5.1)];
        let cmax = cmin.map(|v| v + 2.37);
        let q = SoaBoxes64 {
            min_x: &min[0],
            max_x: &max[0],
            min_y: &min[1],
            max_y: &max[1],
            min_z: &min[2],
            max_z: &max[2],
        };
        // Bits above `limit` stay set on purpose: they must never be reported.
        let active = !(0x8421_0842_1084_2108u64 >> (round % 5));
        for limit in 0..=65usize {
            let expected = (0..limit.min(64))
                .filter(|&i| active >> i & 1 != 0)
                .filter(|&i| (0..3).all(|a| cmin[a] <= max[a][i] && cmax[a] >= min[a][i]))
                .fold(0u64, |mask, i| mask | 1 << i);
            let mask = test_soa_queries_64(cmin, cmax, active, limit, &q);
            assert_eq!(mask, expected, "round {round}, limit {limit}");
            hits += mask.count_ones();
        }
    }
    assert!(hits > 0);
}

#[test]
fn oriented_capsule_ray_narrowphase_sweep_long_and_soa_clamp() {
    use glam::Quat;
    use vela_physics::broadphase::{SoaBoxes64, test_soa_queries_64};
    use vela_physics::narrowphase::oriented_capsule_oriented_box;
    use vela_physics::{Aabb, OrientedBox, OrientedCapsule, Ray, Shape};

    // 1. Inside-origin ray hit on OrientedCapsule returns t = 0 with -dir normal.
    let cap = OrientedCapsule::from_transform(Vec3::new(2.0, 3.0, 4.0), 1.0, 0.5, Quat::IDENTITY);
    let inside = Ray {
        origin: Vec3::new(2.0, 3.1, 4.0),
        direction: Vec3::X,
    };
    assert_eq!(inside.oriented_capsule(cap), Some((0.0, -Vec3::X)));

    // 2. Distant 10 km ray grazing OrientedCapsule remains cancellation-free.
    let far_cap =
        OrientedCapsule::from_transform(Vec3::new(10_000.0, 0.0, 0.0), 1.0, 0.5, Quat::IDENTITY);
    let far_ray = Ray {
        origin: Vec3::ZERO,
        direction: Vec3::X,
    };
    let (t, n) = far_ray
        .oriented_capsule(far_cap)
        .unwrap_or((0.0, Vec3::ZERO));
    assert!((t - 9_999.5).abs() < 1e-2, "t={t}");
    assert!(n.x < -0.99);

    // 3. OrientedCapsule vs OrientedBox reports exact tip contact point (not midpoint).
    let obb = OrientedBox::from_transform(
        Aabb {
            center: Vec3::ZERO,
            half: Vec3::splat(1.0),
        },
        Vec3::ZERO,
        Quat::IDENTITY,
    );
    let tilted = OrientedCapsule::from_transform(
        Vec3::new(0.0, 2.1, 0.0),
        1.0,
        0.5,
        Quat::from_rotation_z(0.5),
    );
    let Some((_, point)) = oriented_capsule_oriented_box(tilted, obb) else {
        panic!("tilted capsule should touch box");
    };
    assert!(
        (point.y - 1.0).abs() < 0.25,
        "contact point should lie near top face y=1, got {point:?}"
    );

    // 4. OrientedCapsule::sweep_long accurate over 10 km.
    let box_shape = Shape::Box(Aabb {
        center: Vec3::new(10_000.0, 0.0, 0.0),
        half: Vec3::splat(2.0),
    });
    let start_cap =
        OrientedCapsule::from_transform(Vec3::ZERO, 0.5, 0.5, Quat::from_rotation_z(0.25));
    let hit_long = start_cap.sweep_long(box_shape, Vec3::new(10_050.0, 0.0, 0.0));
    assert!(
        hit_long.is_some(),
        "OrientedCapsule::sweep_long must detect 10 km box"
    );

    // 5. test_soa_queries_64 clamps padded > 64 without panicking or OOB.
    let mut min_x = [9995.0f32; 64];
    let min_y = [-5.0f32; 64];
    let min_z = [-5.0f32; 64];
    let mut max_x = [10005.0f32; 64];
    let max_y = [5.0f32; 64];
    let max_z = [5.0f32; 64];
    min_x[1] = -100.0;
    max_x[1] = -90.0;
    let q = SoaBoxes64 {
        min_x: &min_x,
        min_y: &min_y,
        min_z: &min_z,
        max_x: &max_x,
        max_y: &max_y,
        max_z: &max_z,
    };
    let mask = test_soa_queries_64([9998.0, -2.0, -2.0], [10002.0, 2.0, 2.0], 0b11, 999, &q);
    assert_eq!(mask, 0b01);
}

#[cfg(feature = "articulated")]
#[test]
fn articulated_ragdoll_stack_damping_energy_and_moving_floor() {
    use glam::Quat;
    use vela_physics::articulated::{
        ArticulatedBody, ArticulatedConfig, JointKind, Link, LinkShape, SpatialInertia,
    };

    let empty = SpatialWorld::new(vec![]);
    let filter = Filter::default();

    // 1. `angular_damping_rate` is a scale-independent decay rate in 1/s.
    let mut final_spin = [0.0_f32; 2];
    for (idx, &radius) in [0.05_f32, 0.5_f32].iter().enumerate() {
        let mut b = ArticulatedBody::new(
            vec![Link::new(
                None,
                Vec3::ZERO,
                JointKind::Fixed,
                SpatialInertia::sphere(2.0, radius),
                LinkShape::Sphere {
                    offset: Vec3::ZERO,
                    radius,
                },
            )],
            Vec3::ZERO,
            Quat::IDENTITY,
        );
        b.config = ArticulatedConfig {
            gravity: [0.0; 3],
            linear_damping: 0.0,
            angular_damping_rate: 2.0,
            ..ArticulatedConfig::default()
        };
        b.root_vel.ang = Vec3::new(0.0, 10.0, 0.0).into();
        b.update_kinematics();
        for _ in 0..30 {
            b.step_world(&empty, filter, 1.0 / 60.0);
        }
        final_spin[idx] = b.root_vel.ang.length();
    }
    let expected_spin = 10.0 * (-2.0_f32 * 0.5).exp();
    assert!(
        (final_spin[0] - final_spin[1]).abs() < 1e-4
            && (final_spin[0] - expected_spin).abs() < 0.08,
        "angular_damping_rate must be scale-independent in 1/s: got {final_spin:?}, ref {expected_spin:.3}"
    );

    // 2. Flat elastic capsule dropped from 1.8 m rebounds cleanly without energy loss.
    let floor = SpatialWorld::new(vec![Collider::new(
        1,
        Shape::Box(Aabb {
            center: Vec3::new(0.0, -1.0, 0.0),
            half: Vec3::new(20.0, 1.0, 20.0),
        }),
    )]);
    let mut cap = ArticulatedBody::new(
        vec![
            Link::new(
                None,
                Vec3::ZERO,
                JointKind::Fixed,
                SpatialInertia::capsule_y(4.0, 0.18, 0.08),
                LinkShape::Capsule {
                    a: Vec3::new(0.0, -0.18, 0.0),
                    b: Vec3::new(0.0, 0.18, 0.0),
                    radius: 0.08,
                },
            )
            .with_friction(0.65)
            .with_restitution(1.0),
        ],
        Vec3::new(0.0, 1.8, 0.0),
        Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
    );
    cap.config.linear_damping = 0.0;
    cap.config.angular_damping_rate = 0.0;
    cap.update_kinematics();
    let mut fell = false;
    let mut peak = 0.0_f32;
    for _ in 0..240 {
        cap.step_world(&floor, filter, 1.0 / 120.0);
        if cap.root_pos.y < 0.2 {
            fell = true;
        }
        if fell {
            peak = peak.max(cap.root_pos.y);
        }
    }
    assert!(
        (peak - 1.8).abs() < 0.02,
        "flat elastic capsule rebound should reach ~1.8 m, got {peak:.4} m"
    );

    // 3. Moving conveyor floor (+2 m/s along +X) accelerates a resting capsule to match its speed.
    let mut conv = SpatialWorld::new(vec![]);
    conv.dynamic.push(Collider::new(
        10,
        Shape::Box(Aabb {
            center: Vec3::new(0.0, -0.5, 0.0),
            half: Vec3::new(10.0, 0.5, 5.0),
        }),
    ));
    let mut rider = ArticulatedBody::new(
        vec![
            Link::new(
                None,
                Vec3::ZERO,
                JointKind::Fixed,
                SpatialInertia::capsule_y(4.0, 0.18, 0.08),
                LinkShape::Capsule {
                    a: Vec3::new(0.0, -0.18, 0.0),
                    b: Vec3::new(0.0, 0.18, 0.0),
                    radius: 0.08,
                },
            )
            .with_friction(0.65)
            .with_restitution(0.0),
        ],
        Vec3::new(0.0, 0.08, 0.0),
        Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
    );
    rider.update_kinematics();
    for _ in 0..15 {
        rider.step_world(&conv, filter, 1.0 / 60.0);
    }
    let x0 = rider.root_pos.x;
    for step in 1..=60 {
        let fx = 2.0 * (step as f32) / 60.0;
        conv.dynamic[0].shape = Shape::Box(Aabb {
            center: Vec3::new(fx, -0.5, 0.0),
            half: Vec3::new(10.0, 0.5, 5.0),
        });
        rider.step_world(&conv, filter, 1.0 / 60.0);
    }
    let vx = (rider.root_rot * Vec3::from(rider.root_vel.lin)).x;
    assert!(
        rider.root_pos.x - x0 > 1.5 && (vx - 2.0).abs() < 0.05,
        "moving floor must carry capsule at ~2 m/s: dx={:.3}, vx={vx:.3}",
        rider.root_pos.x - x0
    );
}

#[cfg(feature = "voxel-cache")]
#[test]
fn voxel_cache_static_eviction_preserves_dynamic_blocks_in_single_and_batch_queries() {
    use glam::Vec3A;
    use vela_physics::{PlanePatchCache, PlanePatchConfig};

    let mut world = SpatialWorld::new(Vec::new());
    world.dynamic.push(Collider::new(
        1,
        Shape::Box(Aabb {
            center: Vec3::ZERO,
            half: Vec3::ONE,
        }),
    ));

    let cfg = PlanePatchConfig {
        max_voxels: 16,
        ..PlanePatchConfig::default()
    };
    let mut cache = PlanePatchCache::new(cfg);
    let filter = Filter::default();

    // Exact Corridor-42 repro: sync world + dynamic, fill 16 distinct negative-Y cells,
    // then probe above the dynamic unit-half-size box in a 17th cell triggering eviction.
    cache.sync_world(&world, filter);
    cache.sync_dynamic(&world, filter);
    assert!(!cache.dynamic_blocks.is_empty());
    let cell = cfg.cell_size;
    for k in 1..=16 {
        let p = Vec3A::new(0.0, -(k as f32) * cell - 0.5, 0.0);
        let _ = cache.support_for_sphere_synced(&world, filter, p, 0.1, 0.5);
    }
    let support =
        cache.support_for_sphere_synced(&world, filter, Vec3A::new(0.0, 1.05, 0.0), 0.1, 0.5);
    let Some((normal, _)) = support else {
        panic!("static eviction must preserve synced dynamic floor");
    };
    assert!(
        normal.y > 0.9,
        "expected upward floor normal, got {normal:?}"
    );

    // Batch queries on a fresh cache + triggering mid-batch static eviction must keep
    // dynamic blocks alive for the remainder of the batch.
    let mut batch_cache = PlanePatchCache::new(cfg);
    let mut pts = Vec::with_capacity(20);
    for k in 1..=18 {
        pts.push(Vec3A::new(0.0, -(k as f32) * cell - 0.5, 0.0));
    }
    pts.push(Vec3A::new(0.0, 1.05, 0.0));
    pts.push(Vec3A::new(0.2, 1.05, -0.2));
    let mut supports = vec![None; pts.len()];
    batch_cache.support_for_spheres_a(&world, filter, &pts, 0.1, 0.5, &mut supports);
    assert!(
        supports[18].is_some(),
        "batch support lost dynamic floor after eviction"
    );
    assert!(
        supports[19].is_some(),
        "batch support lost dynamic floor on tail item"
    );

    let mut resolve_cache = PlanePatchCache::new(cfg);
    let mut prev = pts.clone();
    let mut next = pts.clone();
    prev[18] = Vec3A::new(0.0, 1.25, 0.0);
    next[18] = Vec3A::new(0.0, 0.95, 0.0);
    prev[19] = Vec3A::new(0.2, 1.25, -0.2);
    next[19] = Vec3A::new(0.2, 0.95, -0.2);
    let mut res_sup = vec![None; pts.len()];
    let hits = resolve_cache.resolve_spheres_a(
        &world,
        filter,
        &prev,
        &mut next,
        &[0.1],
        Some(&mut res_sup),
    );
    assert!(
        hits >= 2,
        "batch resolve must keep dynamic floor after eviction, hits={hits}"
    );
    assert!(
        next[18].y >= 1.09,
        "sphere 18 fell through dynamic box: {}",
        next[18].y
    );
    assert!(
        next[19].y >= 1.09,
        "sphere 19 fell through dynamic box: {}",
        next[19].y
    );
}

#[cfg(feature = "articulated")]
#[path = "suite/slope.rs"]
pub mod slope;

#[cfg(feature = "dynamics")]
#[path = "suite/rebound.rs"]
pub mod rebound;

#[cfg(feature = "articulated")]
#[path = "suite/rest.rs"]
pub mod rest;

#[cfg(feature = "voxel-cache")]
#[path = "suite/voxel_filter.rs"]
pub mod voxel_filter;
