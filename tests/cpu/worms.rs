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
