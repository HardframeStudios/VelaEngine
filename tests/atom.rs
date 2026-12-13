//! Physics contracts for the Atom example.
#[path = "../examples/atom_sim/lattice.rs"]
pub mod lattice;
#[path = "../examples/atom_sim/pool.rs"]
pub mod pool;

use lattice::{CELL, CUTOFF, Crystal, ELEMENTS, fcc, pair};
use vela::prelude::*;

#[test]
fn fcc_coordination_and_thermal_initialization() {
    let sites = fcc(256);
    let nearest = CELL * CELL * 0.5;
    let mut max_neighbors = 0;
    for &p in &sites {
        let mut neighbors = 0;
        for &q in &sites {
            let r2 = p.distance_squared(q);
            assert!(p == q || r2 >= nearest - 1e-5);
            neighbors += usize::from((r2 - nearest).abs() < 1e-5);
        }
        max_neighbors = max_neighbors.max(neighbors);
    }
    assert_eq!(max_neighbors, 12);
    assert_eq!(fcc(16_384).len(), 16_384);
    for element in ELEMENTS {
        for n in [1, 2, 3, 67] {
            let mut crystal = Crystal::new(element, n, 15.0);
            assert_eq!(crystal.positions.len(), n);
            let initial = if n == 1 { 0.0 } else { 15.0 };
            assert!((crystal.temperature() - initial).abs() < 1e-4);
            assert!(crystal.velocities.iter().sum::<Vec3>().length() < 1e-4);
            crystal.step();
            assert!(crystal.energy_mev_per_atom().is_finite());
            if n == 1 {
                assert_eq!(crystal.positions, [Vec3::ZERO]);
            }
        }
    }
}

#[test]
fn pair_force_matches_energy_and_free_crystal_conserves_it() {
    assert!(pair(1.0).1 > 0.0);
    assert!(pair(1.5 * 1.5).1 < 0.0);
    assert_eq!(pair(CUTOFF * CUTOFF), (0.0, 0.0));
    for r in [1.06_f32, 1.3, 2.35] {
        let h = 0.0005;
        let slope = (pair((r + h).powi(2)).0 - pair((r - h).powi(2)).0) / (2.0 * h);
        assert!((slope + r * pair(r * r).1).abs() < 0.002);
    }
    let mut crystal = Crystal::new(ELEMENTS[2], 64, 35.0);
    let energy = crystal.energy_mev_per_atom();
    let initial = crystal.positions.clone();
    for _ in 0..1000 {
        crystal.step();
        assert!((crystal.energy_mev_per_atom() - energy).abs() < 0.01);
    }
    assert_ne!(
        initial, crystal.reference,
        "must exercise neighbor list rebuilds"
    );
    assert!(crystal.velocities.iter().sum::<Vec3>().length() < 1e-4);
    for (&p, &force) in crystal.positions.iter().zip(&crystal.forces) {
        let exact: Vec3 = crystal
            .positions
            .iter()
            .filter(|&&q| q != p)
            .map(|&q| (p - q) * pair(p.distance_squared(q)).1)
            .sum();
        assert!(exact.distance(force) < 1e-4);
    }
}
