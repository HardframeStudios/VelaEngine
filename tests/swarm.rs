#![cfg(all(feature = "navigation", feature = "events"))]
#[path = "../examples/swarm/colony.rs"]
pub mod colony;
#[path = "../examples/swarm/planet.rs"]
pub mod planet;
use colony::Colony;
use vela::glam::Vec3A;

#[cfg(feature = "devtools")]
#[path = "../examples/swarm/render.rs"]
pub mod render;

#[test]
#[cfg(feature = "devtools")]
fn macro_camera_keeps_a_moving_target_centered_and_selects_the_front_side()
-> Result<(), &'static str> {
    use vela::glam::{Quat, Vec2, Vec3};
    let mut sim = Colony::new(256, 1);
    let mut view = render::View {
        rotation: Quat::IDENTITY,
        zoom: 720.,
        size: Vec2::new(1600., 900.),
    };
    let center = view.center();
    sim.rate = 15. / view.zoom;
    for _ in 0..10 {
        sim.step(sim.rate / 60.);
        let pos = sim.beetles().nth(42).ok_or("missing subject")?.position;
        view.align(view.rotation * Vec3::Z, pos.into());
        assert_eq!(view.pick(center, &mut sim), Some(42));
        assert!(
            view.surface(center)
                .is_some_and(|p| p.distance(pos) * view.radius() < 0.3)
        );
    }
    view.zoom = 1.;
    assert!(view.surface(Vec2::ZERO).is_none());
    // At orbital scale a subpixel subject must not become a clickable light.
    view.size = Vec2::new(120., 80.);
    assert_eq!(view.pick(view.center(), &mut sim), None);
    assert_eq!(render::View::coverage(4., 1.), 1.);
    assert_eq!(render::View::coverage(4., -1.), 0.);
    assert!(render::View::coverage(1., 1.) < render::View::coverage(2., 1.));
    Ok(())
}

#[test]
fn globe_is_closed_and_every_route_reaches_a_source() {
    let mut sim = Colony::new(1, 1);
    assert_eq!(sim.next_species(0), 0);
    sim.lure(Some(Vec3A::NEG_Y));
    let map = &sim.map;
    assert_eq!(map.cells.len(), 4098);
    for (i, c) in map.cells.iter().enumerate() {
        assert!(c.p.is_normalized());
        assert!(matches!(c.adjacent.len(), 4 | 6));
        assert!(
            c.adjacent
                .iter()
                .all(|&j| map.cells[j].adjacent.contains(&i))
        );
        for (field, sources) in map.flow.iter().zip(&map.sites) {
            let mut at = i;
            for _ in 0..map.cells.len() {
                let next = field[at];
                if next == at {
                    break;
                }
                assert!(map.cells[at].adjacent.contains(&next));
                at = next;
            }
            assert!(sources.contains(&at));
        }
    }
    sim.lure(None);
    assert!(sim.map.sites[planet::LURE].is_empty());
}

#[test]
fn isolated_beetle_responds_to_scent_and_recovers_from_exhaustion() {
    use colony::mind::Activity;
    let mut sim = Colony::new(1, 1);
    sim.lure(Some(Vec3A::Y));
    sim.step(1. / 60.);
    let state = sim.beetles().next().map(|b| (b.position, b.mind.activity));
    assert_eq!(state.map(|s| s.1), Some(Activity::FollowScent));
    for group in &mut sim.groups {
        for b in &mut group
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .bugs
        {
            b.mind.energy = 0.;
        }
    }
    sim.step(1. / 60.);
    assert_eq!(
        sim.beetles().next().map(|b| b.mind.activity),
        Some(Activity::Rest)
    );
    assert_eq!(state.map(|s| s.0), sim.beetles().next().map(|b| b.position));
    sim.lure(None);
    for _ in 0..6 {
        sim.step(0.2);
    }
    assert!(sim.beetles().all(|b| b.mind.energy > 0.9
        && b.mind.activity != Activity::Rest
        && b.mind.decisions >= 3));
}

#[test]
fn tiny_scout_escorts_giant_as_it_charges_and_raids() -> Result<(), &'static str> {
    use colony::mind::Activity;
    let mut sim = Colony::new(colony::NAMES.len(), 1);
    let sap = sim.map.sites[planet::SAP][0];
    let hive = sim.map.sites[planet::HIVES][0];
    let mut sizes = [0.; 2];
    for (site, goal) in [(sap, Activity::Siege), (hive, Activity::Rest)] {
        let cell = &sim.map.cells[site];
        let batch = sim.groups[0]
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (index, bug) in batch.bugs.iter_mut().skip(4).enumerate() {
            bug.cell = site;
            bug.position = (cell.p + cell.east * (index as f32 * 0.009)).normalize();
            bug.heading = cell.north;
            sizes[index] = bug.scale();
        }
        sim.step(1. / 60.);
        let mut pair = sim.beetles().skip(4);
        let scout = pair.next().ok_or("missing scout")?;
        let giant = pair.next().ok_or("missing giant")?;
        assert_eq!(scout.mind.activity, Activity::Escort);
        assert_eq!(giant.mind.activity, goal);
        assert_eq!(giant.cargo, site == sap);
        assert_eq!(giant.mind.missions, u32::from(site == hive));
    }
    assert!(sizes[1] > 8. * sizes[0]);
    assert!(sim.focus_zoom(4) > sim.focus_zoom(5));
    Ok(())
}

#[test]
fn every_beetle_moves_and_worker_count_does_not_change_the_swarm() {
    let n = colony::BATCH * 2 + 3;
    let mut one = Colony::new(n, 1);
    let mut many = Colony::new(n, 3);
    let mut id = 0;
    for _ in colony::NAMES {
        let role = one.beetles().nth(id).map(|b| b.kind as usize);
        id = one.next_species(id);
        assert_eq!(
            one.beetles().nth(id).map(|b| b.kind as usize),
            role.map(|k| (k + 1) % colony::NAMES.len())
        );
    }
    assert_eq!(id, 0);
    let before: Vec<_> = one.beetles().map(|b| b.position).collect();
    for _ in 0..14 {
        one.step(1. / 60.);
        many.step(1. / 60.);
    }
    assert_eq!(one.stats, many.stats);
    assert!(one.stats.pursuits > 0 && one.stats.deliveries > 0 && one.stats.pickups > 0);
    assert_eq!(many.beetles().count(), n);
    for ((a, b), start) in one.beetles().zip(many.beetles()).zip(before) {
        assert_ne!(a.position, start);
        assert_eq!(
            (a.mind.dna, a.mind.activity, a.mind.decisions, a.mind.energy),
            (b.mind.dna, b.mind.activity, b.mind.decisions, b.mind.energy)
        );
        assert!((0.0..=1.0).contains(&a.mind.energy));
        assert!(a.position.is_normalized() && a.heading.is_normalized());
        assert_eq!(
            (a.position, a.heading, a.cargo, a.cell),
            (b.position, b.heading, b.cargo, b.cell)
        );
    }
}
