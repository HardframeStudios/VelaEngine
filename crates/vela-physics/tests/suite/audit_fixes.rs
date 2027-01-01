//! Regression tests for audit fixes C083, C260, C125, and C045.
use glam::Vec3;
use vela_physics::*;

#[test]
pub fn spatial_hash_scan_ranges_reject_oob_and_truncated_slices() {
    let mut hash = SpatialHash3D::new();
    let mut hits = Vec::with_capacity(16);

    // Empty hash with wide range that would enter SIMD 4/8-lane loops if unguarded.
    hash.scan_pure_range([0.0; 3], 100.0, 0..16, |idx, _, _| hits.push(idx));
    hash.scan_mixed_range([0.0; 3], [0, 0, 0], 100.0, 0..16, |idx, _, _| {
        hits.push(idx)
    });
    assert!(hits.is_empty());

    let pts: Vec<Vec3> = (0..12)
        .map(|i| Vec3::new(i as f32 * 0.05, 0.02, 0.03))
        .collect();
    hash.build(&pts, 1.0);

    // Valid in-bounds scans find all points.
    hash.scan_pure_range([0.0; 3], 4.0, 0..12, |idx, _, _| hits.push(idx));
    assert_eq!(hits.len(), 12);
    hits.clear();
    hash.scan_mixed_range([0.0; 3], [0, 0, 0], 4.0, 0..12, |idx, _, _| hits.push(idx));
    assert_eq!(hits.len(), 12);
    hits.clear();

    // Out-of-bounds and inverted ranges return safely without panicking or emitting OOB indices.
    let rev = std::ops::Range { start: 8, end: 4 };
    for range in [0..100, 12..20, 50..60, rev, 0..usize::MAX] {
        hash.scan_pure_range([0.0; 3], 100.0, range.clone(), |idx, _, _| hits.push(idx));
        hash.scan_mixed_range([0.0; 3], [0, 0, 0], 100.0, range, |idx, _, _| {
            hits.push(idx)
        });
    }
    assert!(hits.is_empty());

    // Truncated position slice: out-of-range scan returns empty, in-range prefix stays safe.
    hash.sy.truncate(3);
    hash.scan_pure_range([0.0; 3], 100.0, 0..12, |idx, _, _| hits.push(idx));
    hash.scan_mixed_range([0.0; 3], [0, 0, 0], 100.0, 0..12, |idx, _, _| {
        hits.push(idx)
    });
    assert!(hits.is_empty());
    hash.scan_pure_range([0.0; 3], 100.0, 0..3, |idx, _, _| hits.push(idx));
    assert!(hits.iter().all(|&i| i < 3));
    hits.clear();

    // Cleared position slice returns empty even for 0..1.
    hash.sz.clear();
    hash.scan_pure_range([0.0; 3], 100.0, 0..1, |idx, _, _| hits.push(idx));
    hash.scan_mixed_range([0.0; 3], [0, 0, 0], 100.0, 0..1, |idx, _, _| hits.push(idx));
    assert!(hits.is_empty());

    // Truncated cell-coordinate slice rejects OOB mixed scans and allows in-bounds prefix.
    hash.build(&pts, 1.0);
    hash.scz.truncate(2);
    hash.scan_mixed_range([0.0; 3], [0, 0, 0], 100.0, 0..12, |idx, _, _| {
        hits.push(idx)
    });
    assert!(hits.is_empty());
    hash.scan_mixed_range([0.0; 3], [0, 0, 0], 100.0, 0..2, |idx, _, _| hits.push(idx));
    assert!(hits.iter().all(|&i| i < 2));
}

#[cfg(feature = "articulated")]
#[test]
pub fn articulated_angular_damping_is_radius_independent_and_never_flips_sign() {
    use glam::{Quat, Vec3A};
    use vela_physics::articulated::{ArticulatedBody, JointKind, Link, LinkShape, SpatialInertia};

    let empty = SpatialWorld::new(vec![]);
    let dt = 1.0 / 30.0;
    let ang_damp = 0.08_f32;
    let w0 = 10.0_f32;
    let expected = w0 * (-ang_damp * dt).exp();

    let make_body = |radius: f32| {
        let link = Link::new(
            None,
            Vec3::ZERO,
            JointKind::Fixed,
            SpatialInertia::capsule_y(1.0, 0.25, radius),
            LinkShape::Capsule {
                a: Vec3::new(0.0, -0.25, 0.0),
                b: Vec3::new(0.0, 0.25, 0.0),
                radius,
            },
        );
        let mut body = ArticulatedBody::new(vec![link], Vec3::ZERO, Quat::IDENTITY);
        body.config.gravity = [0.0; 3];
        body.config.linear_damping = 0.0;
        body.config.angular_damping = ang_damp;
        body.root_vel.ang = Vec3A::new(0.0, w0, 0.0);
        body
    };

    let mut small = make_body(0.05);
    let mut large = make_body(0.5);
    small.step_world(&empty, Filter::default(), dt);
    large.step_world(&empty, Filter::default(), dt);

    let ws = small.root_vel.ang.y;
    let wl = large.root_vel.ang.y;
    assert!(
        ws > 0.0,
        "small capsule angular velocity flipped sign: {ws}"
    );
    assert!(
        (ws - expected).abs() < 1e-4,
        "small capsule r=0.05 got {ws}, expected ~{expected}"
    );
    assert!(
        (wl - expected).abs() < 1e-4,
        "large capsule r=0.5 got {wl}, expected ~{expected}"
    );
    assert!(
        (ws - wl).abs() < 1e-5,
        "angular damping must be radius-independent: r=0.05 -> {ws}, r=0.5 -> {wl}"
    );

    // Extreme angular damping and non-zero CoM offset must still decay monotonically without flip.
    let mut heavy_damp = make_body(0.05);
    heavy_damp.links[0].inertia.com = Vec3A::new(0.08, 0.12, -0.04);
    heavy_damp.config.angular_damping = 100.0;
    heavy_damp.root_vel.lin = -heavy_damp
        .root_vel
        .ang
        .cross(heavy_damp.links[0].inertia.com);
    heavy_damp.step_world(&empty, Filter::default(), dt);
    assert!(
        heavy_damp.root_vel.ang.y >= 0.0 && heavy_damp.root_vel.ang.y < w0,
        "extreme damping flipped or blew up: {:?}",
        heavy_damp.root_vel.ang
    );
}

#[test]
pub fn ray_triangle_watertight_across_4000_shared_edge_rays() {
    let p0 = Vec3::new(-1.3, 0.2, -0.7);
    let p1 = Vec3::new(1.7, 0.4, -0.9);
    let p2 = Vec3::new(1.1, 0.1, 1.5);
    let p3 = p0 + (p2 - p1);

    let pairs = [
        ([p0, p1, p2], [p0, p2, p3]),
        ([p1, p2, p0], [p2, p3, p0]),
        ([p0, p1, p2], [p2, p0, p3]),
    ];

    for (pair_idx, (t0, t1)) in pairs.into_iter().enumerate() {
        let world = SpatialWorld::new(vec![
            Collider::new(1, Shape::Triangle(t0)),
            Collider::new(2, Shape::Triangle(t1)),
        ]);
        let mut misses = 0usize;
        for i in 0..4_000usize {
            let s = (i as f32 + 0.5) / 4_000.0;
            let target = p0.lerp(p2, s);
            let angle = i as f32 * 0.618_034 * std::f32::consts::TAU;
            let dist = match i % 4 {
                0 => 2.5,
                1 => 17.0,
                2 => 95.0,
                _ => 420.0,
            };
            let side = if i % 2 == 0 { 1.0 } else { -1.0 };
            let offset = Vec3::new(
                angle.cos() * dist * 0.35,
                side * dist * 0.85,
                angle.sin() * dist * 0.35,
            );
            let origin = target + offset;
            let dir = (target - origin).normalize();
            let ray = Ray {
                origin,
                direction: dir,
            };
            let h0 = ray.triangle(t0);
            let h1 = ray.triangle(t1);
            let direct = h0.or(h1);
            let world_hit = world.raycast(origin, dir, dist * 2.0, Filter::default());
            if direct.is_none() || world_hit.is_none() {
                misses += 1;
            }
            if let Some((t, n)) = direct {
                assert!(t >= 0.0 && t.is_finite());
                assert!(n.dot(dir) < 0.0, "normal must oppose ray direction");
            }
        }
        assert_eq!(
            misses, 0,
            "shared-edge pair {pair_idx} missed {misses}/4000 rays"
        );
    }

    // Ray pointing away from the quad must not hit, and ray outside the quad must miss.
    let away = Ray {
        origin: Vec3::new(0.0, 2.0, 0.0),
        direction: Vec3::Y,
    };
    assert!(away.triangle([p0, p1, p2]).is_none());
    let outside = Ray {
        origin: Vec3::new(10.0, 2.0, 10.0),
        direction: Vec3::NEG_Y,
    };
    assert!(outside.triangle([p0, p1, p2]).is_none());
    assert!(outside.triangle([p0, p2, p3]).is_none());
}

#[cfg(feature = "crawlers")]
#[test]
pub fn colony_shift_origin_moves_blocks_walls_and_preserves_simulation() {
    use glam::Vec3A;
    use vela_physics::crawlers::{Block, Colony, Settings};

    let cfg = Settings {
        count: 8,
        settle_ticks: 4,
        ceiling: Some(1.5),
        ..Default::default()
    };
    let blocks = [Block::new([0.8, -0.5], [0.4, 0.4], 1.2)];
    let Some(mut ref_sim) = Colony::new(cfg, &blocks) else {
        panic!("valid reference colony");
    };
    let Some(mut shifted_sim) = Colony::new(cfg, &blocks) else {
        panic!("valid shifted colony");
    };

    let delta = Vec3A::new(120.0, 4.5, -85.0);
    shifted_sim.shift_origin(delta);

    assert!((shifted_sim.origin - delta).length() < 1e-5);
    assert!((shifted_sim.grid.origin - (ref_sim.grid.origin + delta)).length() < 1e-5);
    assert!((shifted_sim.blocks[0].center - glam::Vec2::new(120.8, -85.5)).length() < 1e-5);
    assert!((shifted_sim.blocks[0].height - 5.7).abs() < 1e-5);

    let goal = Vec3A::new(2.0, 0.0, 1.0);
    for _ in 0..20 {
        ref_sim.step(goal);
        shifted_sim.step(goal + delta);
    }

    let wall = cfg.limit - cfg.radius;
    let max_y = 1.5 - cfg.radius;
    for (&pr, &ps) in ref_sim.points.iter().zip(&shifted_sim.points) {
        assert!(
            (ps - (pr + delta)).length() < 5e-3,
            "shifted bead drifted from reference: ref+delta={:?} vs shifted={:?}",
            pr + delta,
            ps
        );
        let rel = ps - shifted_sim.origin;
        assert!(rel.x.abs() <= wall + 1e-4 && rel.z.abs() <= wall + 1e-4);
        assert!(rel.y >= cfg.radius - 1e-4 && rel.y <= max_y + 1e-4);
        let (dist, _) = shifted_sim.blocks[0].surface(ps);
        assert!(
            dist >= cfg.radius - 1e-3,
            "bead penetrated shifted block: dist={dist}"
        );
    }
}
