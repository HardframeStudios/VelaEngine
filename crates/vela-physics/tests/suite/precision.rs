//! Contacts at awkward sizes and far from the origin, where one `f32` step exceeds any fixed
//! tolerance. Inputs are random on purpose: 0.5 and 0.125 round exactly and hide the defects.
use glam::{Quat, Vec3};
use vela_physics::*;

pub struct Rng(pub u64);
impl Rng {
    pub fn range(&mut self, low: f32, high: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        low + (high - low) * ((self.0 >> 40) as f32 / (1_u32 << 24) as f32)
    }
    pub fn vec(&mut self, low: f32, high: f32) -> Vec3 {
        Vec3::new(
            self.range(low, high),
            self.range(low, high),
            self.range(low, high),
        )
    }
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for last in (1..items.len()).rev() {
            let other = self.range(0., last as f32 + 0.99) as usize;
            items.swap(last, other.min(last));
        }
    }
}

const DISTANCES: [f32; 5] = [5., 20., 200., 2000., 10_000.];

/// Exact penetration of the represented boxes.
fn overlap(a: Aabb, b: Aabb) -> f64 {
    (0..3)
        .map(|i| {
            let [ac, bc, ah, bh] = [a.center[i], b.center[i], a.half[i], b.half[i]].map(f64::from);
            ah + bh - (ac - bc).abs()
        })
        .fold(f64::INFINITY, f64::min)
}

/// Cyclic axes and a mirror: floors, ceilings and walls from one floor layout.
#[derive(Clone, Copy)]
struct Facing(usize, f32);
impl Facing {
    fn extent(self, v: Vec3) -> Vec3 {
        match self.0 {
            0 => v,
            1 => Vec3::new(v.y, v.z, v.x),
            _ => Vec3::new(v.z, v.x, v.y),
        }
    }
    fn point(self, v: Vec3) -> Vec3 {
        self.extent(v) * self.1
    }
}

#[test]
fn boxes_leave_and_slide_along_random_walls() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for case in 0..50_000 {
        let wall = Aabb {
            center: Vec3::X * rng.range(0.1, 2000.),
            half: Vec3::new(rng.range(0.05, 0.5), 10., 1000.),
        };
        let half = Vec3::new(rng.range(0.2, 0.5), 0.9, rng.range(0.2, 0.5));
        let gap = rng.range(0.01, 0.5);
        let mut body = Aabb {
            center: Vec3::X * (wall.center.x - wall.half.x - half.x - gap),
            half,
        };
        body.move_and_slide(&[wall], Vec3::new(1., 0., 0.1));
        assert!(
            body.contact(wall).is_none_or(|c| c.depth <= 0.),
            "case {case}"
        );
        let slide = body.move_and_slide(&[wall], Vec3::new(0.1, 0., 0.1));
        assert!(slide.displacement.z > 0.099, "case {case}: {slide:?}");
        let away = body.move_and_slide(&[wall], Vec3::X * -0.1);
        assert!(away.displacement.x < -0.099, "case {case}: {away:?}");
    }
}

#[test]
fn boxes_cross_seams_in_every_orientation() {
    for distance in DISTANCES {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        for case in 0..120 {
            let facing = Facing(case % 3, if case % 2 == 0 { 1. } else { -1. });
            let size = rng.range(0.5, 2.);
            let origin = rng.vec(-distance, distance);
            let mut tiles = Vec::with_capacity(36);
            for i in 0..12 {
                for j in 0..3 {
                    let thick = rng.range(0.1, 0.6);
                    let offset = Vec3::new((i as f32 + 0.5) * size, -thick, (j as f32 - 1.) * size);
                    tiles.push(Aabb {
                        center: facing.point(origin + offset),
                        half: facing.extent(Vec3::new(size * 0.5, thick, size * 0.5)),
                    });
                }
            }
            rng.shuffle(&mut tiles);
            let half = Vec3::new(rng.range(0.1, 0.5), rng.range(0.5, 1.), rng.range(0.1, 0.5));
            let mut body = Aabb {
                center: facing.point(origin + Vec3::new(size, half.y + 0.1, 0.)),
                half: facing.extent(half),
            };
            let step = Vec3::new(rng.range(0.02, 0.05), -rng.range(0.002, 0.05), 0.);
            let along = facing.point(Vec3::X);
            let end = facing.point(origin).dot(along) + 10. * size;
            let limit = (10. * size / step.x * 1.1) as usize + 60;
            let frames = (0..limit)
                .take_while(|_| {
                    let moved = body.move_and_slide(&tiles, facing.point(step));
                    assert_eq!(
                        moved.normals.dot(along),
                        0.,
                        "ghost edge at {distance} m, case {case}: {moved:?}"
                    );
                    body.center.dot(along) < end
                })
                .count();
            assert!(frames < limit, "stuck at {distance} m, case {case}");
            let height = body.center.dot(facing.point(Vec3::Y));
            assert!(height > facing.point(origin).dot(facing.point(Vec3::Y)));
        }
    }
}

#[test]
fn boxes_follow_a_rising_floor_and_a_moved_origin() {
    let mut rng = Rng(0x9898);
    for case in 0..100 {
        let size = rng.range(0.5, 2.);
        let height = rng.range(-5., 5.);
        let mut x = rng.range(-1500., 1500.);
        let mut tiles: Vec<_> = (0..24)
            .map(|i| {
                let thick = rng.range(0.5, 0.9);
                Aabb {
                    center: Vec3::new(x + (i as f32 + 0.5) * size, height - thick, 0.),
                    half: Vec3::new(size * 0.5, thick, 5.),
                }
            })
            .collect();
        rng.shuffle(&mut tiles);
        let mut body = Aabb {
            center: Vec3::new(x + size, height + 1., 0.),
            half: Vec3::new(0.3, 0.9, 0.3),
        };
        let step = Vec3::new(rng.range(0.01, 0.05), -0.02, 0.);
        for frame in 0..300 {
            if body.center.x > x + 22. * size {
                break;
            }
            let shift = if frame % 20 == 19 {
                -1024_f32.copysign(x)
            } else {
                0.
            };
            x += shift;
            body.center.x += shift;
            let top = height
                + if case % 2 == 0 {
                    0.01 * frame as f32
                } else {
                    0.
                };
            for tile in &mut tiles {
                tile.center.x += shift;
                tile.center.y = top - tile.half.y;
            }
            let moved = body.move_and_slide(&tiles, step);
            assert_eq!(moved.normals.x, 0., "case {case}, frame {frame}: {moved:?}");
        }
    }
}

#[test]
fn random_worlds_keep_boxes_out() {
    let mut rng = Rng(0x0bad_cafe_0000_0003);
    let mut moves = 0;
    let mut worst = 0_f64;
    for _ in 0..200_000 {
        let boxes: [Aabb; 12] = std::array::from_fn(|_| Aabb {
            center: rng.vec(-6., 6.),
            half: rng.vec(0.1, 1.5),
        });
        let mut body = Aabb {
            center: rng.vec(-6., 6.),
            half: rng.vec(0.1, 0.5),
        };
        if boxes.iter().any(|&b| body.contact(b).is_some()) {
            continue;
        }
        for _ in 0..4 {
            body.move_and_slide(&boxes, rng.vec(-4., 4.));
            moves += 1;
            worst = boxes
                .iter()
                .map(|&b| overlap(body, b))
                .fold(worst, f64::max);
        }
    }
    assert!(moves > 700_000);
    assert!(worst < 1.3e-7, "{worst:e} m after {moves} moves");
}

#[test]
fn a_point_rests_on_a_zero_thickness_floor() {
    // Short falls near the origin are the hard case: the start is finer than the floor.
    for distance in [1., 10., 200., 2000., 10_000.] {
        let mut rng = Rng(0x55);
        for case in 0..10_000 {
            let floor = Aabb {
                center: Vec3::Y * rng.range(-distance, distance),
                half: Vec3::new(10., 0., 10.),
            };
            let mut point = Aabb {
                center: floor.center + Vec3::Y * rng.range(0.1, 1.),
                half: Vec3::ZERO,
            };
            let fall = Vec3::new(0.01, -rng.range(0.01, 0.1), 0.);
            for _ in 0..120 {
                point.move_and_slide(&[floor], fall);
            }
            assert!(
                point.center.y >= floor.center.y,
                "case {case} at {distance} m: {} fell below {}",
                point.center.y,
                floor.center.y
            );
        }
    }
}

#[test]
fn infinite_and_invalid_boxes_stay_defined() {
    let floor = Aabb {
        center: Vec3::NEG_Y,
        half: Vec3::new(f32::INFINITY, 1., f32::INFINITY),
    };
    let mut body = Aabb {
        center: Vec3::new(3.3, 1.7, 0.),
        half: Vec3::splat(0.3),
    };
    for _ in 0..100 {
        body.move_and_slide(&[floor], Vec3::new(0.01, -0.1, 0.));
    }
    assert!(body.center.abs_diff_eq(Vec3::new(4.3, 0.3, 0.), 1e-4));
    let broken = Aabb {
        center: Vec3::splat(f32::NAN),
        half: Vec3::ONE,
    };
    let everywhere = Aabb {
        center: Vec3::ZERO,
        half: Vec3::INFINITY,
    };
    for obstacle in [broken, everywhere] {
        let moved = body.move_and_slide(&[obstacle], Vec3::X);
        assert!(body.center.is_finite(), "{obstacle:?}: {moved:?}");
        assert_eq!(moved.normals, Vec3::ZERO);
    }
    // A capsule sunk into an endless floor is still pushed out while it slides.
    let sunk = Capsule {
        center: Vec3::Y * 0.2,
        half_segment: 0.,
        radius: 0.3,
    };
    let hit = sunk.sweep(Shape::Box(floor), Vec3::X);
    assert!(hit.is_some_and(|h| h.contact.depth > 0.09), "{hit:?}");
}

/// The packet test may only discard boxes that the exact test would ignore.
#[test]
fn swept_packets_keep_every_exact_hit() {
    let mut rng = Rng(0x4242);
    for case in 0..20_000 {
        let scale = [1., 100., 2000., 1e5][case % 4];
        let origin = rng.vec(-scale, scale);
        let boxes: [Aabb; 30] = std::array::from_fn(|_| Aabb {
            center: origin + rng.vec(-6., 6.),
            half: rng.vec(0., 1.5),
        });
        let body = Aabb {
            center: origin + rng.vec(-6., 6.),
            half: rng.vec(0., 0.5),
        };
        let delta = rng.vec(-3., 3.);
        let exact = |b: Aabb| body.sweep_face(b, delta);
        let mut packets = Vec::with_capacity(boxes.len());
        body.visit_swept(&boxes, delta, |b| packets.extend(exact(b)));
        let all: Vec<_> = boxes.iter().filter_map(|&b| exact(b)).collect();
        assert_eq!(packets, all, "case {case}");
    }
}

fn wall(rng: &mut Rng, distance: f32, yaw: bool) -> (Shape, Vec3, Vec3, f32) {
    let center = Vec3::new(
        rng.range(-distance, distance),
        0.,
        rng.range(-distance, distance),
    );
    let half = Vec3::new(rng.range(0.05, 0.5), 10., 100.);
    let rotation = Quat::from_rotation_y(if yaw { rng.range(0.1, 1.4) } else { 0. });
    let shape = if yaw {
        Shape::OrientedBox(OrientedBox::new(center, half, rotation))
    } else {
        Shape::Box(Aabb { center, half })
    };
    let radius = rng.range(0.1, 0.5);
    let normal = rotation * Vec3::X;
    let start = center - normal * (half.x + radius + rng.range(0.02, 0.5));
    (shape, normal, start, radius)
}

#[test]
fn capsule_casts_hit_once_and_then_let_go() {
    for distance in DISTANCES {
        let mut rng = Rng(0x77);
        for case in 0..20_000 {
            let (shape, normal, center, radius) = wall(&mut rng, distance, case % 2 == 1);
            let side = Vec3::new(-normal.z, 0., normal.x);
            let label = format!("{distance} m, case {case}");
            let capsule = Capsule {
                center,
                half_segment: 0.6,
                radius,
            };
            let oriented = OrientedCapsule::from(capsule);
            for delta in [normal, normal + side * 0.7 + Vec3::Y * 0.3] {
                let Some(hit) = capsule.sweep(shape, delta) else {
                    panic!("capsule passed through: {label}");
                };
                let step = delta * hit.fraction;
                let resting = Capsule {
                    center: center + step,
                    ..capsule
                };
                assert!(resting.sweep(shape, -normal).is_none(), "{label}");
                let Some(hit) = oriented.sweep(shape, delta) else {
                    panic!("oriented capsule passed through: {label}");
                };
                let step = delta * hit.fraction;
                let resting = OrientedCapsule {
                    a: oriented.a + step,
                    b: oriented.b + step,
                    radius,
                };
                assert!(resting.sweep(shape, -normal).is_none(), "{label}");
            }
            // The long-cast path measures in a local frame but must know the world error.
            if let Some(hit) = capsule.sweep(shape, normal) {
                let resting = Capsule {
                    center: center + normal * hit.fraction,
                    ..capsule
                };
                assert!(resting.sweep(shape, normal * -5000.).is_none(), "{label}");
            }
        }
    }
}

#[cfg(feature = "character")]
#[test]
fn characters_walk_and_slide_far_from_the_origin() {
    for distance in DISTANCES {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        for case in 0..60 {
            let size = rng.range(0.5, 2.);
            let (x, y) = (
                rng.range(-distance, distance),
                rng.range(-distance, distance),
            );
            let floor = (0..12).flat_map(|i| {
                let (left, right) = (x + i as f32 * size, x + (i + 1) as f32 * size);
                let [a, b, c, d] = [(left, -5.), (right, -5.), (right, 5.), (left, 5.)]
                    .map(|(x, z)| Vec3::new(x, y, z));
                let slab = Aabb::from_min_max(a - Vec3::Y * (0.1 + 0.04 * i as f32), c);
                if case % 2 == 0 {
                    [Some(Shape::Box(slab)), None]
                } else {
                    [Shape::Triangle([a, c, b]), Shape::Triangle([a, d, c])].map(Some)
                }
            });
            let colliders = floor
                .flatten()
                .zip(0..)
                .map(|(shape, id)| Collider::new(id, shape));
            let world = SpatialWorld::new(colliders.collect());
            let mut walker = Character::new(Capsule {
                center: Vec3::new(x + size, y + 1., 0.),
                half_segment: 0.6,
                radius: 0.3,
            });
            for _ in 0..40 {
                walker.step(&world, Vec3::ZERO, false, 1. / 60.);
            }
            let start = walker.body.center.x;
            let frames = (9. * size / 0.05) as usize;
            for _ in 0..frames {
                walker.step(&world, Vec3::X * 0.05, false, 1. / 60.);
            }
            let walked = walker.body.center.x - start;
            assert!(
                walked > 0.9 * 0.05 * frames as f32 && walker.ground.is_some(),
                "{distance} m, case {case}: walked {walked} of {}",
                9. * size
            );

            let (shape, normal, center, radius) = wall(&mut rng, distance, case % 2 == 1);
            let side = Vec3::new(-normal.z, 0., normal.x);
            let world = SpatialWorld::new(vec![Collider::new(0, shape)]);
            let mut walker = Character::new(Capsule {
                center,
                half_segment: 0.6,
                radius,
            });
            walker.gravity = 0.;
            let mut push = |motion: Vec3| {
                let start = walker.body.center;
                for _ in 0..30 {
                    walker.step(&world, motion, false, 1. / 60.);
                }
                walker.body.center - start
            };
            push(normal * 0.1);
            let slid = push((normal + side) * 0.1).dot(side);
            assert!(slid > 2.7, "{distance} m, case {case}: slid {slid}");
            let left = push(normal * -0.1).dot(-normal);
            assert!(left > 2.7, "{distance} m, case {case}: left {left}");
        }
    }
}
