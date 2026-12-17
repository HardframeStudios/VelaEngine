#![cfg(feature = "gameplay")]
#[path = "../examples/swarm/colony.rs"]
pub mod colony;
#[path = "../examples/swarm/planet.rs"]
pub mod planet;
use colony::Colony;
use vela::glam::Vec3A;

#[test]
fn globe_is_closed_and_every_route_reaches_a_source() {
    let mut sim = Colony::new(1, 1);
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
fn every_beetle_moves_and_worker_count_does_not_change_the_swarm() {
    let n = colony::BATCH * 2 + 3;
    let mut one = Colony::new(n, 1);
    let mut many = Colony::new(n, 3);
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
        assert!(a.position.is_normalized() && a.heading.is_normalized());
        assert_eq!(
            (a.position, a.heading, a.cargo, a.cell),
            (b.position, b.heading, b.cargo, b.cell)
        );
    }
}
