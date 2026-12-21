use anyhow::Context;
use vela::{
    crawlers::View,
    glam::{Vec2, Vec3, Vec3A},
    physics::{
        Aabb, SphereGrid,
        crawlers::{Block, Colony, HZ, POINTS, Settings},
    },
};

const DOCK: Block = Block::new([-3.45, -0.65], [1.26, 1.35], 1.05);
const PIER: Block = Block::new([2.8, -1.2], [0.52; 2], 2.16);

#[test]
fn contacts_cross_cell_corners_once_and_reset() -> anyhow::Result<()> {
    let bounds = Aabb {
        center: Vec3::ZERO,
        half: Vec3::new(0.5, 0.75, 1.),
    };
    assert!(SphereGrid::new(bounds, 0., 4).is_none());
    let Settings { radius, limit, .. } = Settings::default();
    let mut grid = SphereGrid::new(bounds, radius, 1).context("sphere grid")?;
    let corner = grid.origin + Vec3A::splat(grid.diameter * 3.);
    let mut points = [
        corner - Vec3A::splat(0.01),
        corner + Vec3A::splat(0.01),
        Vec3A::splat(-limit),
        Vec3A::splat(limit),
    ];
    for _ in 0..2 {
        assert_eq!(grid.separate(&mut points), 1);
        assert!((points[0].distance(points[1]) - 2. * radius).abs() < 1e-5);
        points[1] = points[0];
    }
    assert_eq!(grid.separate(&mut []), 0);
    assert!(grid.occupied.is_empty());
    Ok(())
}

#[test]
fn lure_hits_the_rendered_surfaces() -> anyhow::Result<()> {
    let mut view = View::new([1600, 900]);
    let cursor = Vec2::new(800., 450.);
    for target in [Vec3A::ZERO, DOCK.top(), PIER.top()] {
        view.focus = target.into();
        assert!(
            view.aim(cursor, &[DOCK, PIER], 7.)?
                .is_some_and(|p| p.distance(target) < 1e-3)
        );
    }
    Ok(())
}

#[test]
fn scatter_regroup_and_climb() -> anyhow::Result<()> {
    let mut sim = Colony::new(
        Settings {
            count: 32,
            ..Default::default()
        },
        &[DOCK, PIER],
    )
    .context("colony")?;
    sim.pending_blast = Some(sim.center);
    let spread =
        |s: &Colony| s.points.iter().map(|p| p.length()).sum::<f32>() / s.points.len() as f32;
    for _ in 0..40 {
        sim.step(Vec3A::ZERO);
    }
    assert!(spread(&sim) > 2., "scatter {}", spread(&sim));
    for _ in 0..180 {
        sim.step(Vec3A::ZERO);
    }
    assert!(spread(&sim) < 1.2, "spread {}", spread(&sim));
    for _ in 0..180 {
        sim.step(DOCK.top());
    }
    assert!(
        sim.center.distance(DOCK.top()) < 0.6,
        "center {}",
        sim.center
    );
    assert!(
        sim.points
            .iter()
            .all(|p| p.is_finite() && p.y >= sim.settings.radius)
    );
    Ok(())
}

#[test]
fn unsupported_muscles_deform_without_propelling_the_chain() -> anyhow::Result<()> {
    let cfg = Settings {
        count: 1,
        settle_ticks: 0,
        ..Default::default()
    };
    let mut sim = Colony::new(cfg, &[]).context("colony")?;
    for (i, p) in sim.points.iter_mut().enumerate() {
        *p = Vec3A::new((i as f32 - 6.5) * cfg.link, 4., 0.);
    }
    for i in 1..=24 {
        let before = sim.points.as_chunks::<POINTS>().0[0];
        sim.step(Vec3A::Z * 5.);
        assert_eq!(sim.previous, before);
        let fall = cfg.gravity * (i * (i + 1)) as f32 / (2. * HZ * HZ);
        assert!(
            sim.center.distance(Vec3A::Y * (4. - fall)) < 0.0001,
            "freefall {}",
            sim.center
        );
    }
    assert!(sim.points.iter().any(|p| p.z.abs() > 0.01));
    for pair in sim.points.windows(2) {
        let strain = pair[0].distance(pair[1]) / cfg.link;
        assert!((0.78..1.12).contains(&strain));
    }
    let before = sim.points.clone();
    sim.scatter(sim.center);
    assert_eq!(sim.points, before);
    assert_eq!(sim.velocities.len(), POINTS);
    Ok(())
}

#[test]
fn colony_ceiling_shift_origin_scatter_scaled_and_chain_primitives() -> anyhow::Result<()> {
    use vela::physics::crawlers::{
        ChainLocomotionConfig, ChainState, Spine, SpinePackParams, WormFrame, pack_chain_spines,
        solve_chain_links, step_chain_locomotion,
    };
    let ceiling = 0.85;
    let cfg = Settings {
        count: 8,
        settle_ticks: 4,
        ceiling: Some(ceiling),
        ..Default::default()
    };
    let mut sim = Colony::new(cfg, &[Block::new([0., 0.], [0.5, 0.5], 2.0)]).context("colony")?;
    for _ in 0..10 {
        sim.step(Vec3A::new(0., 3.0, 0.));
        for &p in &sim.points {
            assert!(
                p.y <= ceiling - cfg.radius + 1e-4,
                "bead poked above ceiling: y={} > {}",
                p.y,
                ceiling - cfg.radius
            );
        }
    }
    // scatter_scaled leaves settings.scatter_speed untouched
    let orig_speed = sim.settings.scatter_speed;
    sim.scatter_scaled(sim.center, 2.5);
    assert_eq!(sim.settings.scatter_speed, orig_speed);

    // shift_origin translates points, previous, center, target, manual, blast, pending_blast
    sim.manual = Some(Vec3A::new(1., 2., 3.));
    sim.pending_blast = Some(Vec3A::new(-1., 0., 2.));
    let before_p0 = sim.points[0];
    let before_center = sim.center;
    let delta = Vec3A::new(0., 0., -10.0);
    sim.shift_origin(delta);
    assert!((sim.points[0] - (before_p0 + delta)).length() < 1e-5);
    assert!((sim.center - (before_center + delta)).length() < 1e-5);
    assert_eq!(sim.manual, Some(Vec3A::new(1., 2., -7.)));
    assert_eq!(sim.pending_blast, Some(Vec3A::new(-1., 0., -8.)));

    // Reusable variable-length SIMD chain primitives (N = 20, arbitrary dt)
    let n = 20usize;
    let link = 0.1;
    let mut pts: Vec<Vec3A> = (0..n)
        .map(|i| Vec3A::new(i as f32 * link * 1.05, 0.05, 0.))
        .collect();
    let mut pts_ref = pts.clone();
    let prev = pts.clone();
    let vels = vec![Vec3A::ZERO; n];
    let supports = vec![Some((Vec3A::Y, 0.)); n];
    let mut rest = vec![link; n - 1];
    solve_chain_links(&mut pts, &rest, 10);
    // Exact scalar reference for SIMD parity check on N = 20
    for pass in 0..10 {
        let mut k = pass & 1;
        while k + 1 < n {
            let d = pts_ref[k + 1] - pts_ref[k];
            let l = d.length().max(f32::EPSILON);
            let corr = d * ((l - rest[k]) * 0.5 / l);
            pts_ref[k] += corr;
            pts_ref[k + 1] -= corr;
            k += 2;
        }
    }
    for (a, b) in pts.iter().zip(&pts_ref) {
        assert!(
            a.distance(*b) < 1e-6,
            "SIMD vs scalar mismatch: {a:?} vs {b:?}"
        );
    }
    for w in pts.windows(2) {
        let len = w[0].distance(w[1]);
        assert!((len - link).abs() < 0.01, "link error len={len}");
    }
    let mut state = ChainState {
        phase: 0.,
        frequency: 7.,
        axis: Vec3A::Z,
        tint: 0.5,
        heading: Vec3A::NEG_X,
    };
    let loc_cfg = ChainLocomotionConfig {
        link,
        ..Default::default()
    };
    step_chain_locomotion(
        &mut pts,
        &vels,
        &supports,
        &mut rest,
        &mut state,
        vela::physics::crawlers::ChainStepInput {
            goal: Vec3A::new(-5., 0., 0.),
            time: 0.25,
            dt: 1. / 90.,
            ready: 1.,
        },
        &loc_cfg,
    );
    let mut head_frame: Option<WormFrame> = None;
    let mut spines = vec![[[0.; 4]; 3]; n];
    let written = pack_chain_spines(
        &prev,
        &pts,
        SpinePackParams {
            alpha: 0.5,
            tint: 0.4,
            frequency: 7.,
            fallback_axis: Vec3A::Z,
        },
        &mut head_frame,
        &mut spines,
    );
    assert_eq!(written, n);
    assert!(head_frame.is_some());
    assert_eq!(size_of::<Spine>(), 48);
    // Tangent must point head -> tail (`chain[i+1] - chain[i]`), matching crawlers[_hdr].glsl.
    let head0 = prev[0].lerp(pts[0], 0.5);
    let head1 = prev[1].lerp(pts[1], 0.5);
    let t0 = Vec3A::new(spines[0][1][0], spines[0][1][1], spines[0][1][2]);
    assert!(
        t0.dot((head1 - head0).normalize()) > 0.99,
        "head tangent must point head -> tail: t0={t0:?}, seg={:?}",
        head1 - head0
    );
    Ok(())
}
