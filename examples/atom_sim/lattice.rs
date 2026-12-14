//! Free-surface, monatomic FCC crystallites. Internal Lennard-Jones units:
//! length σ, energy ε, mass m, time σ√(m/ε). No springs to prescribed sites.
use crate::pool::Rng;
use std::collections::HashMap;
use vela::glam::{Mat3, Vec3};

#[derive(Clone, Copy, Debug)]
pub struct Element {
    pub isotope: &'static str,
    pub protons: usize,
    pub nucleons: usize,
    pub mass_u: f32,
    pub sigma_angstrom: f32,
    pub epsilon_kelvin: f32,
}

// Representative noble-gas 12-6 parameters, not an equation of state.
pub const ELEMENTS: [Element; 4] = [
    Element {
        isotope: "Ne-20",
        protons: 10,
        nucleons: 20,
        mass_u: 19.9924,
        sigma_angstrom: 2.789,
        epsilon_kelvin: 35.6,
    },
    Element {
        isotope: "Ar-40",
        protons: 18,
        nucleons: 40,
        mass_u: 39.9624,
        sigma_angstrom: 3.405,
        epsilon_kelvin: 119.8,
    },
    Element {
        isotope: "Kr-84",
        protons: 36,
        nucleons: 84,
        mass_u: 83.9115,
        sigma_angstrom: 3.624,
        epsilon_kelvin: 171.0,
    },
    Element {
        isotope: "Xe-132",
        protons: 54,
        nucleons: 132,
        mass_u: 131.9042,
        sigma_angstrom: 4.10,
        epsilon_kelvin: 221.0,
    },
];

impl Element {
    pub fn time_unit_ps(self) -> f32 {
        // Å to pm; k_B / u = 8314.46 m² s⁻² K⁻¹, and 1 m/s = 1 pm/ps.
        100.0 * self.sigma_angstrom * (self.mass_u / (8314.463 * self.epsilon_kelvin)).sqrt()
    }
}

pub const MAX_ATOMS: usize = 16_384;
pub const STEP_PS: f32 = 0.01;
pub const CUTOFF: f32 = 2.5;
pub const SKIN: f32 = 0.35;
pub const LIST_RADIUS: f32 = CUTOFF + SKIN;
// Low-temperature FCC conventional cell edge in units of σ.
pub const CELL: f32 = 1.56;

/// The even sublattice of a simple cubic grid of half-cell spacing is FCC.
/// Trim only the last layer for non-magic counts, then center the free cluster.
pub fn fcc(count: usize) -> Vec<Vec3> {
    let mut side = 1_usize;
    while (side * side * side).div_ceil(2) < count {
        side += 1;
    }
    let rows = if side * (side - 1) * side >= 2 * count {
        side - 1
    } else {
        side
    };
    let mut p = Vec::with_capacity(count);
    for z in 0..side {
        for y in 0..rows {
            for x in ((y + z) % 2..side).step_by(2) {
                p.push(Vec3::new(x as f32, y as f32, -(z as f32)) * (0.5 * CELL));
                if p.len() == count {
                    remove_mean(&mut p);
                    return p;
                }
            }
        }
    }
    p
}

pub fn remove_mean(values: &mut [Vec3]) {
    let mean = Vec3::from_array(std::array::from_fn(|axis| {
        (values.iter().map(|v| v[axis] as f64).sum::<f64>() / values.len() as f64) as f32
    }));
    for value in values {
        *value -= mean;
    }
}

/// Lennard-Jones potential and radial force divided by distance, before shifting.
#[inline]
pub const fn lj(r2: f32) -> (f32, f32) {
    let inv = 1.0 / r2;
    let q = inv * inv * inv;
    (4.0 * q * (q - 1.0), 24.0 * inv * q * (2.0 * q - 1.0))
}

/// Subtract the tangent in r² at the cutoff. Both energy and force go to
/// zero continuously there, without a square root in the inner loop.
#[inline]
pub fn pair(r2: f32) -> (f32, f32) {
    const RC2: f32 = CUTOFF * CUTOFF;
    const EDGE: (f32, f32) = lj(RC2);
    if r2 >= RC2 {
        return (0.0, 0.0);
    }
    let (u, f) = lj(r2);
    (u - EDGE.0 + 0.5 * EDGE.1 * (r2 - RC2), f - EDGE.1)
}

pub struct Crystal {
    pub element: Element,
    pub positions: Vec<Vec3>,
    pub velocities: Vec<Vec3>,
    pub forces: Vec<Vec3>,
    pub neighbors: Vec<Vec<usize>>,
    pub reference: Vec<Vec3>,
    pub potential: f64,
    pub steps: u64,
}

impl Crystal {
    pub fn new(element: Element, count: usize, kelvin: f32) -> Self {
        let count = count.clamp(1, MAX_ATOMS);
        let positions = fcc(count);
        let mut crystal = Self {
            element,
            positions,
            velocities: vec![Vec3::ZERO; count],
            forces: vec![Vec3::ZERO; count],
            neighbors: vec![Vec::new(); count],
            reference: Vec::with_capacity(count),
            potential: 0.0,
            steps: 0,
        };
        crystal.thermalize(kelvin);
        crystal.compute_forces();
        crystal
    }

    pub fn degrees_of_freedom(&self) -> usize {
        match self.positions.len() {
            0 | 1 => 0,
            2 => 1,
            n => 3 * n - 6,
        }
    }

    /// Maxwell velocities with rigid translation and rotation removed. Only
    /// initialization changes the energy; subsequent motion is microcanonical.
    pub fn thermalize(&mut self, kelvin: f32) {
        if self.degrees_of_freedom() == 0 || kelvin == 0.0 {
            self.velocities.fill(Vec3::ZERO);
            return;
        }
        let mut rng = Rng::new(0x5645_4c41_4643_4301);
        let mut normal = || {
            let radius = (-2.0 * (1.0 - rng.f32()).ln()).sqrt();
            radius * (std::f32::consts::TAU * rng.f32()).cos()
        };
        for v in &mut self.velocities {
            *v = Vec3::new(normal(), normal(), normal());
        }
        remove_mean(&mut self.velocities);
        if self.positions.len() == 2 {
            let axis = (self.positions[1] - self.positions[0]).normalize();
            for v in &mut self.velocities {
                *v = axis * v.dot(axis);
            }
        } else {
            let mut inertia = Mat3::ZERO;
            let mut angular = Vec3::ZERO;
            for (&p, &v) in self.positions.iter().zip(&self.velocities) {
                angular += p.cross(v);
                inertia += Mat3::IDENTITY * p.length_squared()
                    - Mat3::from_cols(p * p.x, p * p.y, p * p.z);
            }
            let omega = inertia.inverse() * angular;
            for (&p, v) in self.positions.iter().zip(&mut self.velocities) {
                *v -= omega.cross(p);
            }
        }
        let scale = (kelvin / self.temperature()).sqrt();
        for v in &mut self.velocities {
            *v *= scale;
        }
    }

    /// Run a brief velocity-rescaled equilibration burst so kinetic and potential energy
    /// partition across lattice modes before microcanonical integration begins.
    pub fn equilibrate(&mut self, kelvin: f32) {
        if self.degrees_of_freedom() == 0 || kelvin <= 0.0 {
            return;
        }
        for _ in 0..3 {
            for _ in 0..15 {
                self.step();
            }
            remove_mean(&mut self.velocities);
            if self.positions.len() > 2 {
                let mut inertia = Mat3::ZERO;
                let mut angular = Vec3::ZERO;
                for (&p, &v) in self.positions.iter().zip(&self.velocities) {
                    angular += p.cross(v);
                    inertia += Mat3::IDENTITY * p.length_squared()
                        - Mat3::from_cols(p * p.x, p * p.y, p * p.z);
                }
                let det = inertia.determinant();
                if det.is_finite() && det.abs() > 1e-8 {
                    let omega = inertia.inverse() * angular;
                    for (&p, v) in self.positions.iter().zip(&mut self.velocities) {
                        *v -= omega.cross(p);
                    }
                }
            }
            let cur_t = self.temperature();
            if cur_t > 1e-6 {
                let scale = (kelvin / cur_t).sqrt();
                for v in &mut self.velocities {
                    *v *= scale;
                }
            }
        }
        self.steps = 0;
    }

    pub fn kinetic(&self) -> f64 {
        0.5 * self
            .velocities
            .iter()
            .map(|v| v.length_squared() as f64)
            .sum::<f64>()
    }

    pub fn temperature(&self) -> f32 {
        2.0 * self.kinetic() as f32 * self.element.epsilon_kelvin
            / self.degrees_of_freedom().max(1) as f32
    }

    pub fn energy_mev_per_atom(&self) -> f64 {
        (self.kinetic() + self.potential) * self.element.epsilon_kelvin as f64 * 0.08617333
            / self.positions.len() as f64
    }

    /// Sparse cells also handle evaporated atoms without allocating empty space.
    /// Store each pair once; fixed offset and index order keep sums reproducible.
    pub fn rebuild_neighbors(&mut self) {
        let mut cells: HashMap<[i32; 3], Vec<usize>> = HashMap::new();
        for (i, p) in self.positions.iter().enumerate() {
            let key = (*p / LIST_RADIUS).floor().to_array().map(|v| v as i32);
            cells.entry(key).or_default().push(i);
            self.neighbors[i].clear();
        }
        for (&[cx, cy, cz], indices) in &cells {
            for z in -1..=1 {
                for y in -1..=1 {
                    for x in -1..=1 {
                        let Some(other) = cells.get(&[cx + x, cy + y, cz + z]) else {
                            continue;
                        };
                        for &i in indices {
                            let p = self.positions[i];
                            for &j in other {
                                if j > i
                                    && p.distance_squared(self.positions[j])
                                        < LIST_RADIUS * LIST_RADIUS
                                {
                                    self.neighbors[i].push(j);
                                }
                            }
                        }
                    }
                }
            }
        }
        self.reference.clone_from(&self.positions);
    }

    pub fn compute_forces(&mut self) {
        // No pair can cross the skin until one partner travels at least half of it.
        if self.reference.is_empty()
            || self
                .positions
                .iter()
                .zip(&self.reference)
                .any(|(p, q)| p.distance_squared(*q) >= 0.25 * SKIN * SKIN)
        {
            self.rebuild_neighbors();
        }
        self.forces.fill(Vec3::ZERO);
        self.potential = 0.0;
        for (i, neighbors) in self.neighbors.iter().enumerate() {
            let mut force = Vec3::ZERO;
            let mut energy = 0.0;
            let p = self.positions[i];
            for &j in neighbors {
                let delta = p - self.positions[j];
                let (u, factor) = pair(delta.length_squared());
                let f = delta * factor;
                force += f;
                self.forces[j] -= f;
                energy += u;
            }
            self.forces[i] += force;
            self.potential += energy as f64;
        }
    }

    /// Velocity Verlet with a fixed physical timestep, independent of display FPS.
    pub fn step(&mut self) {
        let dt = STEP_PS / self.element.time_unit_ps();
        for ((p, v), f) in self
            .positions
            .iter_mut()
            .zip(&mut self.velocities)
            .zip(&self.forces)
        {
            *v += *f * (0.5 * dt);
            *p += *v * dt;
        }
        self.compute_forces();
        for (v, f) in self.velocities.iter_mut().zip(&self.forces) {
            *v += *f * (0.5 * dt);
        }
        self.steps += 1;
    }
}
