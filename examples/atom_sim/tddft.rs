//! Shared illustrative four-orbital Kohn-Sham valence pseudo-potential solver and enlarged
//! nuclear model. These run on their own clock, not as forces on the crystal.
use crate::pool::*;
use std::{f32::consts::PI, sync::Arc};
use vela::prelude::*;

pub const RADIAL_POINTS: usize = 256;

/// Real angular basis for a *complete* s + p shell. Summing the equally
/// occupied p densities gives (x²+y²+z²)/r², rather than two isolated lobes.
#[inline]
pub fn angular(orb: usize, p: Vec3, r: f32) -> f32 {
    if orb == 0 { 1.0 } else { p[orb - 1] / r }
}

/// Fast 1D radial finite-difference Kohn-Sham SCF solver (`O(256)` Thomas backward-Euler
/// imaginary-time propagation) returning converged `(u_s, u_p)` where `u(r) = r R(r)`.
pub fn solve_radial_scf_1d() -> ([f32; RADIAL_POINTS], [f32; RADIAL_POINTS]) {
    let dr = BOHR_HALF / (RADIAL_POINTS + 1) as f32;
    let inv_dr2 = 1.0 / (dr * dr);
    let slater_cx = 0.30 * (3.0 / PI).cbrt();
    let dt = 0.4_f32;

    let mut r_grid = [0.0_f32; RADIAL_POINTS];
    let mut u_s = [0.0_f32; RADIAL_POINTS];
    let mut u_p = [0.0_f32; RADIAL_POINTS];
    for k in 0..RADIAL_POINTS {
        let r = (k + 1) as f32 * dr;
        r_grid[k] = r;
        u_s[k] = r * (-0.75 * r).exp();
        u_p[k] = r * r * (-0.45 * r).exp();
    }
    let normalize = |u: &mut [f32; RADIAL_POINTS]| {
        let norm2: f32 = u.iter().map(|&v| v * v).sum::<f32>() * dr;
        let inv = 1.0 / norm2.max(1e-12).sqrt();
        for v in u.iter_mut() {
            *v *= inv;
        }
    };
    normalize(&mut u_s);
    normalize(&mut u_p);

    let mut rho = [0.0_f32; RADIAL_POINTS];
    let mut phi = [0.0_f32; RADIAL_POINTS];
    let mut v_eff = [0.0_f32; RADIAL_POINTS];
    let mut c_prime = [0.0_f32; RADIAL_POINTS];
    let mut d_prime = [0.0_f32; RADIAL_POINTS];

    for iter in 0..80 {
        for k in 0..RADIAL_POINTS {
            let r = r_grid[k];
            let new_rho = (0.25 * u_s[k] * u_s[k] + 0.75 * u_p[k] * u_p[k]) / (4.0 * PI * r * r);
            rho[k] = if iter == 0 {
                new_rho
            } else {
                0.5 * rho[k] + 0.5 * new_rho
            };
        }

        // Exact 1D radial Hartree integral: Phi(r) = (1/r) int_0^r 4pi r'^2 rho dr' + int_r^R 4pi r' rho dr'.
        let mut q_in = 0.0_f32;
        for k in 0..RADIAL_POINTS {
            let r = r_grid[k];
            q_in += 4.0 * PI * r * r * rho[k] * dr;
            phi[k] = q_in / r;
        }
        let mut ext = 0.0_f32;
        for k in (0..RADIAL_POINTS).rev() {
            phi[k] += ext;
            ext += 4.0 * PI * r_grid[k] * rho[k] * dr;
        }

        for k in 0..RADIAL_POINTS {
            let r = r_grid[k];
            let inv_soft = 1.0 / (r * r + 0.85 * 0.85).sqrt();
            let wall_u = ((r - 23.5) / 3.5).max(0.0);
            let u2 = wall_u * wall_u;
            let v_wall = 1.6 * u2 * u2;
            v_eff[k] = (-1.16 * inv_soft + v_wall + 0.14 * phi[k]
                - slater_cx * rho[k].max(0.0).cbrt())
            .clamp(-2.0, 2.0);
        }

        // Unconditionally stable SPD backward-Euler Thomas solve `(I + dt * H_l) u_new = u_old`.
        let off = -0.5 * dt * inv_dr2;
        for (l, u) in [(0.0_f32, &mut u_s), (1.0_f32, &mut u_p)] {
            let cent = 0.5 * l * (l + 1.0);
            for k in 0..RADIAL_POINTS {
                let r = r_grid[k];
                let diag = 1.0 + dt * (inv_dr2 + cent / (r * r) + v_eff[k]);
                if k == 0 {
                    c_prime[0] = off / diag;
                    d_prime[0] = u[0] / diag;
                } else {
                    let denom = diag - off * c_prime[k - 1];
                    c_prime[k] = off / denom;
                    d_prime[k] = (u[k] - off * d_prime[k - 1]) / denom;
                }
            }
            u[RADIAL_POINTS - 1] = d_prime[RADIAL_POINTS - 1];
            for k in (0..(RADIAL_POINTS - 1)).rev() {
                u[k] = d_prime[k] - c_prime[k] * u[k + 1];
            }
            normalize(u);
        }
    }
    (u_s, u_p)
}

pub struct TddftAtom {
    pub pool: WorkerPool,
    pub psi_re: Arc<Vec<f32>>,
    pub psi_im: Arc<Vec<f32>>,
    pub wave_scratch: Arc<Vec<f32>>,
    pub rho: Arc<Vec<f32>>,
    pub vis_rho: Arc<Vec<f32>>,
    pub cur_x: Arc<Vec<f32>>,
    pub cur_y: Arc<Vec<f32>>,
    pub cur_z: Arc<Vec<f32>>,
    pub phi_hartree: Arc<Vec<f32>>,
    pub v_ks: Arc<Vec<f32>>,
    pub vis_peak: f32,
    pub nuclear_cm: Vec3,
    pub nuclear_quad: [f32; 6],
    pub hellmann_feynman: Vec3,
    /// Optional external electric field in Hartree atomic units (`Vec3::ZERO` disables dipole term).
    pub em_field_au: Vec3,
    pub electron_shards: Vec<Vec<ElectronState>>,
    pub nucleons: Vec<NucleonBody>,
    pub nuclear_rng: Rng,
}

impl TddftAtom {
    pub fn new(threads: usize) -> Self {
        let pool = WorkerPool::new(threads);
        let workers = pool.count;
        Self {
            pool,
            psi_re: Arc::new(vec![0.0; WAVE_CELLS]),
            psi_im: Arc::new(vec![0.0; WAVE_CELLS]),
            wave_scratch: Arc::new(vec![0.0; WAVE_CELLS]),
            rho: Arc::new(vec![0.0; GRID_CELLS]),
            vis_rho: Arc::new(vec![0.0; GRID_CELLS]),
            cur_x: Arc::new(vec![0.0; GRID_CELLS]),
            cur_y: Arc::new(vec![0.0; GRID_CELLS]),
            cur_z: Arc::new(vec![0.0; GRID_CELLS]),
            phi_hartree: Arc::new(vec![0.0; GRID_CELLS]),
            v_ks: Arc::new(vec![0.0; GRID_CELLS]),
            vis_peak: 1.0,
            nuclear_cm: Vec3::ZERO,
            nuclear_quad: [0.0; 6],
            hellmann_feynman: Vec3::ZERO,
            em_field_au: Vec3::ZERO,
            electron_shards: (0..workers).map(|_| Vec::new()).collect(),
            nucleons: Vec::new(),
            nuclear_rng: Rng::new(0x8436_4872_1370_2026),
        }
    }

    /// Set analytical `1/r` monopole Dirichlet boundary values on the 6 outer faces of `phi_hartree`,
    /// then run parallel in-place 2-color Red-Black SOR solving ∇²Φ_H = -4πρ in Bohr units.
    pub fn solve_hartree_poisson(&mut self, sweeps: usize) {
        let Some(phi_slice) = Arc::get_mut(&mut self.phi_hartree) else {
            return;
        };
        let cm_bohr = self.nuclear_cm * 2.2;
        for iz in 0..GRID {
            let z_edge = iz == 0 || iz == GRID - 1;
            for iy in 0..GRID {
                let y_edge = iy == 0 || iy == GRID - 1;
                let row = iz * GRID_SLICE + iy * GRID;
                if z_edge || y_edge {
                    for ix in 0..GRID {
                        let r = (index_to_bohr(ix, iy, iz) - cm_bohr).length().max(1.0);
                        phi_slice[row + ix] = 1.0 / r;
                    }
                } else {
                    let r0 = (index_to_bohr(0, iy, iz) - cm_bohr).length().max(1.0);
                    let r1 = (index_to_bohr(GRID - 1, iy, iz) - cm_bohr)
                        .length()
                        .max(1.0);
                    phi_slice[row] = 1.0 / r0;
                    phi_slice[row + GRID - 1] = 1.0 / r1;
                }
            }
        }

        let phi_ptr = MutFieldPtr(phi_slice.as_mut_ptr());
        let dx = (2.0 * BOHR_HALF) / (GRID - 1) as f32;
        let four_pi_dx2 = 4.0 * PI * dx * dx;
        let omega = 1.85_f32;

        for _ in 0..sweeps {
            for color in 0..2 {
                for wid in 0..self.pool.count {
                    let (z_start, z_end) = self.pool.z_ranges[wid];
                    let _ = self.pool.senders[wid].send(WorkerJob::RedBlackSor {
                        z_start,
                        z_end,
                        color,
                        four_pi_dx2,
                        omega,
                        phi: phi_ptr,
                        rho: Arc::clone(&self.rho),
                    });
                }
                for _ in 0..self.pool.count {
                    let _ = self.pool.replies.recv();
                }
            }
        }
    }

    /// Parallel build of 3D Kohn-Sham effective potential V_KS(r, t) = V_nuc + V_H[ρ] + V_X[ρ] + r·E(t).
    pub fn update_kohn_sham_potential(&mut self, em_field_au: Vec3) {
        let Some(v_slice) = Arc::get_mut(&mut self.v_ks) else {
            return;
        };
        let v_ptr = MutFieldPtr(v_slice.as_mut_ptr());
        let cm_bohr = self.nuclear_cm * 2.2;
        let quad = self.nuclear_quad.map(|q| q * 4.8);
        for wid in 0..self.pool.count {
            let (z_start, z_end) = self.pool.full_z_ranges[wid];
            let _ = self.pool.senders[wid].send(WorkerJob::KohnShamPotential {
                z_start,
                z_end,
                cm_bohr,
                quad,
                em_field_au,
                phi: Arc::clone(&self.phi_hartree),
                rho: Arc::clone(&self.rho),
                v_ks: v_ptr,
            });
        }
        for _ in 0..self.pool.count {
            let _ = self.pool.replies.recv();
        }
    }

    /// Parallel zero-copy 3D Hamiltonian action (-1/2 ∇² + V_KS) across all 4 Kohn-Sham orbitals.
    /// Real-time leapfrog updates `psi_re` or `psi_im` directly in-place; imaginary-time writes
    /// into `wave_scratch` and swaps `Arc`s without any `memcpy`.
    pub fn dispatch_hamiltonian(
        &mut self,
        real_target: bool,
        dt_signed: f32,
        imaginary_time: bool,
    ) {
        let dx = (2.0 * BOHR_HALF) / (GRID - 1) as f32;
        let kin_coeff = 0.5 / (dx * dx);

        let (target_ptr, source_arc) = if imaginary_time {
            let Some(scratch) = Arc::get_mut(&mut self.wave_scratch) else {
                return;
            };
            (MutFieldPtr(scratch.as_mut_ptr()), Arc::clone(&self.psi_re))
        } else if real_target {
            let Some(re) = Arc::get_mut(&mut self.psi_re) else {
                return;
            };
            (MutFieldPtr(re.as_mut_ptr()), Arc::clone(&self.psi_im))
        } else {
            let Some(im) = Arc::get_mut(&mut self.psi_im) else {
                return;
            };
            (MutFieldPtr(im.as_mut_ptr()), Arc::clone(&self.psi_re))
        };

        for wid in 0..self.pool.count {
            let (z_start, z_end) = self.pool.z_ranges[wid];
            let _ = self.pool.senders[wid].send(WorkerJob::HamiltonianStep {
                z_start,
                z_end,
                dt_signed,
                imaginary_time,
                kin_coeff,
                target: target_ptr,
                source: Arc::clone(&source_arc),
                v_ks: Arc::clone(&self.v_ks),
            });
        }
        drop(source_arc);

        for _ in 0..self.pool.count {
            let _ = self.pool.replies.recv();
        }
        if imaginary_time {
            std::mem::swap(&mut self.psi_re, &mut self.wave_scratch);
        }
    }

    /// Gram-Schmidt Pauli exclusion orthonormalization `<Ψ_a | Ψ_b> = δ_ab`.
    pub fn orthonormalize_gram_schmidt(&mut self) {
        let dx = (2.0 * BOHR_HALF) / (GRID - 1) as f32;
        let dvol = dx * dx * dx;
        let Some(re) = Arc::get_mut(&mut self.psi_re) else {
            return;
        };
        for a in 0..NUM_ORBITALS {
            let a_off = a * GRID_CELLS;
            for b in 0..a {
                let b_off = b * GRID_CELLS;
                let mut dot = 0.0_f32;
                for i in 0..GRID_CELLS {
                    dot += re[b_off + i] * re[a_off + i];
                }
                dot *= dvol;
                for i in 0..GRID_CELLS {
                    re[a_off + i] -= dot * re[b_off + i];
                }
            }
            let mut norm2 = 0.0_f32;
            for i in 0..GRID_CELLS {
                norm2 += re[a_off + i] * re[a_off + i];
            }
            norm2 *= dvol;
            if norm2 > 1e-12 && norm2.is_finite() {
                let inv = 1.0 / norm2.sqrt();
                for i in 0..GRID_CELLS {
                    re[a_off + i] *= inv;
                }
            }
        }
    }

    /// Startup SCF spherical harmonic symmetry projection + Gram-Schmidt Pauli orthonormalization.
    pub fn project_and_orthonormalize_scf(&mut self) {
        const BINS: usize = GRID / 2;
        let Some(re) = Arc::get_mut(&mut self.psi_re) else {
            return;
        };

        for orb in 0..NUM_ORBITALS {
            let off = orb * GRID_CELLS;
            let mut num = [0.0_f32; BINS];
            let mut den = [0.0_f32; BINS];
            for iz in 1..(GRID - 1) {
                for iy in 1..(GRID - 1) {
                    for ix in 1..(GRID - 1) {
                        let p = index_to_bohr(ix, iy, iz);
                        let r = p.length();
                        if r < 1e-4 || r >= BOHR_HALF {
                            continue;
                        }
                        let bin = ((r / BOHR_HALF) * (BINS - 1) as f32).round() as usize;
                        let bin = bin.min(BINS - 1);
                        let y_lm = angular(orb, p, r);
                        let g = off + grid_index(ix, iy, iz);
                        num[bin] += re[g] * y_lm;
                        den[bin] += y_lm * y_lm;
                    }
                }
            }
            for b in 0..BINS {
                num[b] = if den[b] > 1e-8 { num[b] / den[b] } else { 0.0 };
            }
            if orb == 0 && den[0] <= 1e-8 {
                num[0] = num[1];
            }
            for iz in 1..(GRID - 1) {
                for iy in 1..(GRID - 1) {
                    for ix in 1..(GRID - 1) {
                        let p = index_to_bohr(ix, iy, iz);
                        let r = p.length();
                        let g = off + grid_index(ix, iy, iz);
                        if r >= BOHR_HALF {
                            re[g] = 0.0;
                            continue;
                        }
                        if r < 1e-4 {
                            re[g] = if orb == 0 { num[0] } else { 0.0 };
                            continue;
                        }
                        let fb =
                            ((r / BOHR_HALF) * (BINS - 1) as f32).clamp(0.0, (BINS - 2) as f32);
                        let b0 = fb as usize;
                        let frac = fb - b0 as f32;
                        let radial = num[b0] * (1.0 - frac) + num[b0 + 1] * frac;
                        let y_lm = angular(orb, p, r);
                        re[g] = radial * y_lm;
                    }
                }
            }
        }
        self.orthonormalize_gram_schmidt();
    }

    /// Parallel zero-copy evaluation of density ρ(r,t), shell-balanced density, and current J.
    pub fn update_density_and_current(&mut self) {
        let (Some(rho), Some(vis), Some(jx), Some(jy), Some(jz)) = (
            Arc::get_mut(&mut self.rho),
            Arc::get_mut(&mut self.vis_rho),
            Arc::get_mut(&mut self.cur_x),
            Arc::get_mut(&mut self.cur_y),
            Arc::get_mut(&mut self.cur_z),
        ) else {
            return;
        };
        let out_rho = MutFieldPtr(rho.as_mut_ptr());
        let out_vis = MutFieldPtr(vis.as_mut_ptr());
        let out_jx = MutFieldPtr(jx.as_mut_ptr());
        let out_jy = MutFieldPtr(jy.as_mut_ptr());
        let out_jz = MutFieldPtr(jz.as_mut_ptr());

        let dx = (2.0 * BOHR_HALF) / (GRID - 1) as f32;
        let inv_2dx = 0.5 / dx;
        for wid in 0..self.pool.count {
            let (z_start, z_end) = self.pool.z_ranges[wid];
            let _ = self.pool.senders[wid].send(WorkerJob::DensityCurrent {
                z_start,
                z_end,
                inv_2dx,
                psi_re: Arc::clone(&self.psi_re),
                psi_im: Arc::clone(&self.psi_im),
                out_rho,
                out_vis,
                out_jx,
                out_jy,
                out_jz,
            });
        }

        let mut peak = 1e-9_f32;
        for _ in 0..self.pool.count {
            if let Ok(WorkerDone::DensityCurrent { max_vis }) = self.pool.replies.recv()
                && max_vis > peak
            {
                peak = max_vis;
            }
        }
        self.vis_peak = peak;

        // Hellmann-Feynman electronic back-reaction force ∫ ρ(r) (-∇_R V_nuc) dV acting on the nucleus
        let dvol = dx * dx * dx * 8.0;
        let cm_bohr = self.nuclear_cm * 2.2;
        let mut hf = Vec3::ZERO;
        for iz in (2..GRID - 2).step_by(2) {
            for iy in (2..GRID - 2).step_by(2) {
                for ix in (2..GRID - 2).step_by(2) {
                    let g = grid_index(ix, iy, iz);
                    let p = index_to_bohr(ix, iy, iz) - cm_bohr;
                    let inv = 1.0 / (p.length_squared() + 0.85 * 0.85).sqrt();
                    hf += p * (1.16 * rho[g] * inv * inv * inv * dvol);
                }
            }
        }
        self.hellmann_feynman = hf;
    }

    /// Converge 4 valence pseudo-orbitals using a fast 1D radial Kohn-Sham SCF seed followed
    /// by 16 parallel 3D imaginary-time cleanup steps on the 64³ lattice.
    pub fn converge_scf(&mut self) {
        let (u_s, u_p) = solve_radial_scf_1d();
        let dr = BOHR_HALF / (RADIAL_POINTS + 1) as f32;
        let sample_u = |table: &[f32; RADIAL_POINTS], r: f32| -> f32 {
            let f = r / dr - 1.0;
            if f <= 0.0 {
                return table[0] * (r / dr);
            }
            let k = f as usize;
            if k + 1 >= RADIAL_POINTS {
                return 0.0;
            }
            let t = f - k as f32;
            table[k] * (1.0 - t) + table[k + 1] * t
        };

        if let Some(re) = Arc::get_mut(&mut self.psi_re) {
            re.fill(0.0);
            let s0 = u_s[0] / dr;
            for iz in 1..(GRID - 1) {
                for iy in 1..(GRID - 1) {
                    for ix in 1..(GRID - 1) {
                        let p = index_to_bohr(ix, iy, iz);
                        let r = p.length();
                        if r >= BOHR_HALF {
                            continue;
                        }
                        let g = grid_index(ix, iy, iz);
                        if r < 1e-4 {
                            re[g] = s0;
                            continue;
                        }
                        re[g] = sample_u(&u_s, r) / r;
                        let rp_over_r = sample_u(&u_p, r) / (r * r);
                        for axis in 0..3 {
                            re[(axis + 1) * GRID_CELLS + g] = p[axis] * rp_over_r;
                        }
                    }
                }
            }
        }
        self.orthonormalize_gram_schmidt();

        for iter in 0..16 {
            if iter % 4 == 0 {
                self.update_density_and_current();
                self.solve_hartree_poisson(10);
                self.update_kohn_sham_potential(Vec3::ZERO);
            }
            self.dispatch_hamiltonian(true, 0.12, true);
            self.orthonormalize_gram_schmidt();
        }
        self.update_density_and_current();
        self.solve_hartree_poisson(16);
        self.update_kohn_sham_potential(self.em_field_au);
    }
}

/// System 1 (FixedUpdate -30): O(N²) Yukawa strong-force + Coulomb + Hellmann-Feynman MD.
pub fn step_yukawa_nucleus(world: &mut World) {
    let dt = world.time.delta_seconds().clamp(0.0, 0.03);
    let Some(atom) = world.resources.get_mut::<TddftAtom>() else {
        return;
    };

    let substeps = 14_usize;
    let h = dt / substeps as f32;
    let n = atom.nucleons.len();
    let hf_per = atom.hellmann_feynman * (0.25 / n.max(1) as f32);

    for _ in 0..substeps {
        for b in &mut atom.nucleons {
            let r = b.pos.length();
            let confine = if r > 0.135 { 54.0 } else { 5.5 };
            b.force = -b.pos * confine + hf_per;
        }
        for i in 0..n {
            let (head, tail) = atom.nucleons.split_at_mut(i + 1);
            let bi = &mut head[i];
            let pi = bi.pos;
            let qi = bi.is_proton;
            let mut fi = Vec3::ZERO;
            for bj in tail {
                let delta = pi - bj.pos;
                let r2 = delta.length_squared() + 0.000_28;
                let r = r2.sqrt();
                let dir = delta / r;
                let rep = 0.072 * (1.0 + 36.0 * r) * (-36.0 * r).exp() / r2;
                let iso = if qi != bj.is_proton { 1.24 } else { 0.88 };
                let att = 0.022 * iso * (1.0 + 18.0 * r) * (-18.0 * r).exp() / r2;
                let coul = if qi && bj.is_proton { 0.0032 / r2 } else { 0.0 };
                let f = dir * (rep - att + coul).clamp(-15.0, 15.0);
                fi += f;
                bj.force -= f;
            }
            bi.force += fi;
        }
        for b in &mut atom.nucleons {
            let kick = atom.nuclear_rng.unit_dir() * 0.024;
            b.vel = (b.vel + b.force * h) * 0.978 + kick * h.sqrt();
            let sp = b.vel.length();
            if sp > 0.85 {
                b.vel *= 0.85 / sp;
            }
            b.pos += b.vel * h;
            let r = b.pos.length();
            if r > 0.168 {
                b.pos *= 0.168 / r;
                b.vel *= -0.4;
            }
        }
    }

    let mut cm = Vec3::ZERO;
    let mut quad = [0.0_f32; 6];
    let mut p_count = 0.0_f32;
    for b in &atom.nucleons {
        if b.is_proton {
            cm += b.pos;
            let r2 = b.pos.length_squared();
            quad[0] += 3.0 * b.pos.x * b.pos.x - r2;
            quad[1] += 3.0 * b.pos.y * b.pos.y - r2;
            quad[2] += 3.0 * b.pos.z * b.pos.z - r2;
            quad[3] += 3.0 * b.pos.x * b.pos.y;
            quad[4] += 3.0 * b.pos.x * b.pos.z;
            quad[5] += 3.0 * b.pos.y * b.pos.z;
            p_count += 1.0;
        }
    }
    if p_count > 0.0 {
        atom.nuclear_cm = cm / p_count;
        for q in &mut quad {
            *q /= p_count;
        }
        atom.nuclear_quad = quad;
    }
}

/// System 2 (FixedUpdate -20): Parallel 64³ Red-Black SOR Hartree-Poisson + Slater Exchange potential.
pub fn step_kohn_sham_fields(world: &mut World) {
    let Some(atom) = world.resources.get_mut::<TddftAtom>() else {
        return;
    };
    let field = atom.em_field_au;
    atom.solve_hartree_poisson(POISSON_SWEEPS);
    atom.update_kohn_sham_potential(field);
}

/// System 3 (FixedUpdate -10): Zero-copy in-place staggered real/imaginary Schrödinger FDTD.
pub fn step_schrodinger_fdtd(world: &mut World) {
    let Some(atom) = world.resources.get_mut::<TddftAtom>() else {
        return;
    };
    for _ in 0..TDSE_SUBSTEPS {
        atom.dispatch_hamiltonian(true, DT_QUANTUM, false);
        atom.dispatch_hamiltonian(false, -DT_QUANTUM, false);
    }
    atom.update_density_and_current();
}

/// System 4 (FixedUpdate 0): Advect and refresh density samples via probability current + Metropolis.
pub fn step_quantum_electrons(world: &mut World) {
    let dt_au = TDSE_SUBSTEPS as f32 * DT_QUANTUM;
    let Some(atom) = world.resources.get_mut::<TddftAtom>() else {
        return;
    };
    let workers = atom.pool.count;
    for wid in 0..workers {
        let shard = std::mem::take(&mut atom.electron_shards[wid]);
        let _ = atom.pool.senders[wid].send(WorkerJob::Electrons {
            worker_id: wid,
            dt_au,
            vis_peak: atom.vis_peak,
            rho: Arc::clone(&atom.rho),
            vis_rho: Arc::clone(&atom.vis_rho),
            jx: Arc::clone(&atom.cur_x),
            jy: Arc::clone(&atom.cur_y),
            jz: Arc::clone(&atom.cur_z),
            shard,
        });
    }
    for _ in 0..workers {
        if let Ok(WorkerDone::Electrons { worker_id, shard }) = atom.pool.replies.recv() {
            atom.electron_shards[worker_id] = shard;
        }
    }
}
