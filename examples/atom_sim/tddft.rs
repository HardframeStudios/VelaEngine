//! 64³ 3D Time-Dependent Kohn-Sham (TDDFT) Schrödinger-Poisson & 84-nucleon Yukawa solvers.
use crate::pool::*;
use std::{f32::consts::PI, sync::Arc};
use vela::prelude::*;

pub struct TddftAtom {
    pub pool: WorkerPool,
    pub psi_ref: Vec<f32>,
    pub psi_re: Arc<Vec<f32>>,
    pub psi_im: Arc<Vec<f32>>,
    pub wave_scratch: Arc<Vec<f32>>,
    pub rho: Arc<Vec<f32>>,
    pub vis_rho: Arc<Vec<f32>>,
    pub gauge_field: Arc<Vec<f32>>,
    pub cur_x: Arc<Vec<f32>>,
    pub cur_y: Arc<Vec<f32>>,
    pub cur_z: Arc<Vec<f32>>,
    pub phi_hartree: Arc<Vec<f32>>,
    pub phi_scratch: Arc<Vec<f32>>,
    pub v_ks: Arc<Vec<f32>>,
    pub vis_peak: f32,
    pub nuclear_cm: Vec3,
    pub nuclear_quad: [f32; 6],
    pub hellmann_feynman: Vec3,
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
            psi_ref: vec![0.0; WAVE_CELLS],
            psi_re: Arc::new(vec![0.0; WAVE_CELLS]),
            psi_im: Arc::new(vec![0.0; WAVE_CELLS]),
            wave_scratch: Arc::new(vec![0.0; WAVE_CELLS]),
            rho: Arc::new(vec![0.0; GRID_CELLS]),
            vis_rho: Arc::new(vec![0.0; GRID_CELLS]),
            gauge_field: Arc::new(vec![0.0; GRID_CELLS]),
            cur_x: Arc::new(vec![0.0; GRID_CELLS]),
            cur_y: Arc::new(vec![0.0; GRID_CELLS]),
            cur_z: Arc::new(vec![0.0; GRID_CELLS]),
            phi_hartree: Arc::new(vec![0.0; GRID_CELLS]),
            phi_scratch: Arc::new(vec![0.0; GRID_CELLS]),
            v_ks: Arc::new(vec![0.0; GRID_CELLS]),
            vis_peak: 1.0,
            nuclear_cm: Vec3::ZERO,
            nuclear_quad: [0.0; 6],
            hellmann_feynman: Vec3::ZERO,
            electron_shards: (0..workers).map(|_| Vec::new()).collect(),
            nucleons: Vec::with_capacity(NUCLEON_COUNT),
            nuclear_rng: Rng::new(0x8436_4872_1370_2026),
        }
    }

    /// Parallel 3D Hartree-Poisson relaxation sweeps solving ∇²Φ_H = -4πρ in Bohr units.
    pub fn solve_hartree_poisson(&mut self, sweeps: usize) {
        let dx = (2.0 * BOHR_HALF) / (GRID - 1) as f32;
        let four_pi_dx2 = 4.0 * PI * dx * dx;
        for s in 0..sweeps {
            let omega = if s == 0 { 1.0 } else { 0.92 };
            for wid in 0..self.pool.count {
                let (z_start, z_end) = self.pool.z_ranges[wid];
                let out = std::mem::take(&mut self.pool.poisson_slabs[wid]);
                let _ = self.pool.senders[wid].send(WorkerJob::Poisson {
                    worker_id: wid,
                    z_start,
                    z_end,
                    four_pi_dx2,
                    omega,
                    phi: Arc::clone(&self.phi_hartree),
                    rho: Arc::clone(&self.rho),
                    out,
                });
            }
            let Some(dst) = Arc::get_mut(&mut self.phi_scratch) else {
                return;
            };
            for _ in 0..self.pool.count {
                if let Ok(WorkerDone::Poisson {
                    worker_id,
                    z_start,
                    out,
                }) = self.pool.replies.recv()
                {
                    let start = z_start * GRID_SLICE;
                    dst[start..start + out.len()].copy_from_slice(&out);
                    self.pool.poisson_slabs[worker_id] = out;
                }
            }
            std::mem::swap(&mut self.phi_hartree, &mut self.phi_scratch);
        }
    }

    /// Builds 3D Kohn-Sham effective potential V_KS(r, t) = V_nuc(r, {R_p}) + V_H[ρ] + V_X[ρ] + r·E(t) in Hartree units.
    pub fn update_kohn_sham_potential(&mut self, em_field_au: Vec3) {
        let Some(v_ks) = Arc::get_mut(&mut self.v_ks) else {
            return;
        };
        // Scale nuclear world displacement & quadrupole moments into inner Bohr core scale
        let cm = self.nuclear_cm * 2.2;
        let [qxx, qyy, qzz, qxy, qxz, qyz] = self.nuclear_quad.map(|q| q * 4.8);
        let phi = &self.phi_hartree;
        let rho = &self.rho;
        let slater_cx = 0.30 * (3.0 / PI).cbrt();

        for iz in 0..GRID {
            for iy in 0..GRID {
                let row = iz * GRID_SLICE + iy * GRID;
                for ix in 0..GRID {
                    let p = index_to_bohr(ix, iy, iz);
                    let d = p - cm;
                    let r2 = d.length_squared();
                    let r = r2.sqrt();
                    let soft2 = r2 + 0.85 * 0.85;
                    let inv_soft = 1.0 / soft2.sqrt();
                    let rq = d.x * d.x * qxx
                        + d.y * d.y * qyy
                        + d.z * d.z * qzz
                        + 2.0 * (d.x * d.y * qxy + d.x * d.z * qxz + d.y * d.z * qyz);
                    let inv_soft5 = inv_soft * inv_soft * inv_soft * inv_soft * inv_soft;
                    // Pure screened 1/r nuclear Coulomb potential + live nuclear quadrupole coupling (zero harmonic trap!)
                    let v_nuc = -1.16 * inv_soft - 0.85 * rq * inv_soft5;
                    // Soft outer boundary wall only outside r > 23.5 a_0 preventing box reflections
                    let wall_u = ((r - 23.5) / 3.5).max(0.0);
                    let v_wall = 1.6 * wall_u * wall_u * wall_u * wall_u;
                    let g = row + ix;
                    let v_hx = 0.14 * phi[g] - slater_cx * rho[g].max(0.0).cbrt();
                    let v_laser = p.dot(em_field_au);
                    v_ks[g] = (v_nuc + v_wall + v_hx + v_laser).clamp(-2.0, 2.0);
                }
            }
        }
    }

    /// Parallel 3D Hamiltonian action (-1/2 ∇² + V_KS) across all 4 Kohn-Sham 3D orbitals.
    pub fn dispatch_hamiltonian(
        &mut self,
        real_target: bool,
        dt_signed: f32,
        imaginary_time: bool,
    ) {
        let dx = (2.0 * BOHR_HALF) / (GRID - 1) as f32;
        let kin_coeff = 0.5 / (dx * dx);
        let (target_arc, source_arc) = if imaginary_time || real_target {
            (
                Arc::clone(&self.psi_re),
                if imaginary_time {
                    Arc::clone(&self.psi_re)
                } else {
                    Arc::clone(&self.psi_im)
                },
            )
        } else {
            (Arc::clone(&self.psi_im), Arc::clone(&self.psi_re))
        };

        for wid in 0..self.pool.count {
            let (z_start, z_end) = self.pool.z_ranges[wid];
            let out = std::mem::take(&mut self.pool.wave_slabs[wid]);
            let _ = self.pool.senders[wid].send(WorkerJob::HamiltonianStep {
                worker_id: wid,
                z_start,
                z_end,
                dt_signed,
                imaginary_time,
                kin_coeff,
                target: Arc::clone(&target_arc),
                source: Arc::clone(&source_arc),
                v_ks: Arc::clone(&self.v_ks),
                out,
            });
        }
        drop(target_arc);
        drop(source_arc);

        let Some(scratch) = Arc::get_mut(&mut self.wave_scratch) else {
            return;
        };
        for _ in 0..self.pool.count {
            if let Ok(WorkerDone::HamiltonianStep {
                worker_id,
                z_start,
                out,
            }) = self.pool.replies.recv()
            {
                let slab_cells = out.len() / NUM_ORBITALS;
                for orb in 0..NUM_ORBITALS {
                    let dst_start = orb * GRID_CELLS + z_start * GRID_SLICE;
                    let src_start = orb * slab_cells;
                    scratch[dst_start..dst_start + slab_cells]
                        .copy_from_slice(&out[src_start..src_start + slab_cells]);
                }
                self.pool.wave_slabs[worker_id] = out;
            }
        }
        if imaginary_time || real_target {
            std::mem::swap(&mut self.psi_re, &mut self.wave_scratch);
        } else {
            std::mem::swap(&mut self.psi_im, &mut self.wave_scratch);
        }
    }

    /// Startup SCF spherical harmonic symmetry projection + Gram-Schmidt Pauli orthonormalization.
    pub fn project_and_orthonormalize_scf(&mut self) {
        const BINS: usize = 128;
        let dx = (2.0 * BOHR_HALF) / (GRID - 1) as f32;
        let dvol = dx * dx * dx;
        let Some(re) = Arc::get_mut(&mut self.psi_re) else {
            return;
        };

        // Project radial profile onto exact spherical harmonic Y_{l,0} eliminating cubic grid anisotropy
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
                        let u = p.y / r;
                        let y_lm = if orb < 3 {
                            u
                        } else {
                            0.5 * (3.0 * u * u - 1.0)
                        };
                        let g = off + grid_index(ix, iy, iz);
                        num[bin] += re[g] * y_lm;
                        den[bin] += y_lm * y_lm;
                    }
                }
            }
            for b in 0..BINS {
                num[b] = if den[b] > 1e-8 { num[b] / den[b] } else { 0.0 };
            }
            for iz in 1..(GRID - 1) {
                for iy in 1..(GRID - 1) {
                    for ix in 1..(GRID - 1) {
                        let p = index_to_bohr(ix, iy, iz);
                        let r = p.length();
                        let g = off + grid_index(ix, iy, iz);
                        if r < 1e-4 || r >= BOHR_MAX {
                            re[g] = 0.0;
                            continue;
                        }
                        let fb =
                            ((r / BOHR_HALF) * (BINS - 1) as f32).clamp(0.0, (BINS - 2) as f32);
                        let b0 = fb as usize;
                        let frac = fb - b0 as f32;
                        let radial = num[b0] * (1.0 - frac) + num[b0 + 1] * frac;
                        let u = p.y / r;
                        let y_lm = if orb < 3 {
                            u
                        } else {
                            0.5 * (3.0 * u * u - 1.0)
                        };
                        re[g] = radial * y_lm;
                    }
                }
            }
        }

        // Gram-Schmidt Pauli exclusion orthonormalization <Ψ_a | Ψ_b> = δ_ab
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

    /// Parallel evaluation of density ρ(r,t), shell-balanced density, gauge-projected amplitude, and current J.
    pub fn update_density_and_current(&mut self) {
        let mut cos_g = [1.0_f32; NUM_ORBITALS];
        let mut sin_g = [0.0_f32; NUM_ORBITALS];
        for orb in 0..NUM_ORBITALS {
            let off = orb * GRID_CELLS;
            let mut ov_r = 0.0_f32;
            let mut ov_i = 0.0_f32;
            for i in (0..GRID_CELLS).step_by(4) {
                let r0 = self.psi_ref[off + i];
                ov_r += r0 * self.psi_re[off + i];
                ov_i += r0 * self.psi_im[off + i];
            }
            let mag = (ov_r * ov_r + ov_i * ov_i).sqrt();
            if mag > 1e-8 {
                cos_g[orb] = ov_r / mag;
                sin_g[orb] = ov_i / mag;
            }
        }

        let dx = (2.0 * BOHR_HALF) / (GRID - 1) as f32;
        let inv_2dx = 0.5 / dx;
        for wid in 0..self.pool.count {
            let (z_start, z_end) = self.pool.z_ranges[wid];
            let (out_rho, out_vis, out_gauge, out_jx, out_jy, out_jz) =
                std::mem::take(&mut self.pool.dc_slabs[wid]);
            let _ = self.pool.senders[wid].send(WorkerJob::DensityCurrent {
                worker_id: wid,
                z_start,
                z_end,
                inv_2dx,
                cos_g,
                sin_g,
                psi_re: Arc::clone(&self.psi_re),
                psi_im: Arc::clone(&self.psi_im),
                out_rho,
                out_vis,
                out_gauge,
                out_jx,
                out_jy,
                out_jz,
            });
        }

        let (Some(rho), Some(vis), Some(gauge), Some(jx), Some(jy), Some(jz)) = (
            Arc::get_mut(&mut self.rho),
            Arc::get_mut(&mut self.vis_rho),
            Arc::get_mut(&mut self.gauge_field),
            Arc::get_mut(&mut self.cur_x),
            Arc::get_mut(&mut self.cur_y),
            Arc::get_mut(&mut self.cur_z),
        ) else {
            return;
        };

        let mut peak = 1e-9_f32;
        for _ in 0..self.pool.count {
            if let Ok(WorkerDone::DensityCurrent {
                worker_id,
                z_start,
                max_vis,
                out_rho,
                out_vis,
                out_gauge,
                out_jx,
                out_jy,
                out_jz,
            }) = self.pool.replies.recv()
            {
                let start = z_start * GRID_SLICE;
                let end = start + out_rho.len();
                rho[start..end].copy_from_slice(&out_rho);
                vis[start..end].copy_from_slice(&out_vis);
                gauge[start..end].copy_from_slice(&out_gauge);
                jx[start..end].copy_from_slice(&out_jx);
                jy[start..end].copy_from_slice(&out_jy);
                jz[start..end].copy_from_slice(&out_jz);
                if max_vis > peak {
                    peak = max_vis;
                }
                self.pool.dc_slabs[worker_id] =
                    (out_rho, out_vis, out_gauge, out_jx, out_jy, out_jz);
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

    /// Startup Imaginary-Time Kohn-Sham SCF solver converging true discrete 3D Coulombic eigenstates.
    pub fn converge_scf(&mut self) {
        if let Some(re) = Arc::get_mut(&mut self.psi_re) {
            for iz in 1..(GRID - 1) {
                for iy in 1..(GRID - 1) {
                    for ix in 1..(GRID - 1) {
                        let p = index_to_bohr(ix, iy, iz);
                        let r = p.length();
                        if r < 1e-4 || r >= BOHR_MAX {
                            continue;
                        }
                        let u = p.y / r;
                        let g = grid_index(ix, iy, iz);
                        // Coulombic radial trial shells in Bohr radii a_0 for 2p, 3p, 4p, and 3d
                        re[g] = r * (-0.50 * r).exp() * u;
                        re[GRID_CELLS + g] = r * (4.0 - 0.66 * r) * (-0.33 * r).exp() * u;
                        re[2 * GRID_CELLS + g] =
                            r * (8.0 - 2.25 * r + 0.125 * r * r) * (-0.25 * r).exp() * u;
                        re[3 * GRID_CELLS + g] =
                            r * r * (-0.33 * r).exp() * (0.5 * (3.0 * u * u - 1.0));
                    }
                }
            }
        }
        self.project_and_orthonormalize_scf();
        self.psi_ref.copy_from_slice(&self.psi_re);
        self.update_density_and_current();

        for iter in 0..24 {
            if iter % 4 == 0 {
                self.solve_hartree_poisson(6);
                self.update_kohn_sham_potential(Vec3::ZERO);
            }
            self.dispatch_hamiltonian(true, 0.055, true);
            self.project_and_orthonormalize_scf();
        }
        self.psi_ref.copy_from_slice(&self.psi_re);
        self.update_density_and_current();
        self.solve_hartree_poisson(10);
        self.update_kohn_sham_potential(Vec3::ZERO);
    }
}

/// System 1 (FixedUpdate -30): 84-nucleon O(N²) Yukawa strong-force + Coulomb + Hellmann-Feynman MD.
pub fn step_yukawa_nucleus(world: &mut World) {
    let dt = world.time.delta_seconds().clamp(0.0, 0.03);
    let Some(atom) = world.resources.get_mut::<TddftAtom>() else {
        return;
    };
    for b in &mut atom.nucleons {
        b.prev_pos = b.pos;
    }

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

/// System 2 (FixedUpdate -20): Parallel 64³ Hartree-Poisson + Slater Exchange + EM Kohn-Sham potential.
pub fn step_kohn_sham_fields(world: &mut World) {
    let t = world.time.elapsed().as_secs_f32();
    let Some(atom) = world.resources.get_mut::<TddftAtom>() else {
        return;
    };
    atom.solve_hartree_poisson(POISSON_SWEEPS);
    // Gentle resonant electromagnetic wave in atomic units (e E_0 a_0 ~ 0.0025 Hartree) driving 4p <-> 3d dipole sloshing
    let env = 0.5 - 0.5 * (t * 0.45).cos();
    let em_au = Vec3::new(
        0.0012 * (t * 1.9).cos(),
        0.0026 * (t * 1.4).sin(),
        0.0012 * (t * 1.9).sin(),
    ) * env;
    atom.update_kohn_sham_potential(em_au);
}

/// System 3 (FixedUpdate -10): Strictly symplectic Visscher 3D Kohn-Sham Schrödinger FDTD (exact staggered unitarity).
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

/// System 4 (FixedUpdate 0): Parallel 14,336-electron 3D De Broglie–Bohm + Nelson + Metropolis dynamics.
pub fn step_quantum_electrons(world: &mut World) {
    let dt_au = (world.time.delta_seconds().clamp(0.0, 0.03)) * 22.0;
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
            gauge: Arc::clone(&atom.gauge_field),
            jx: Arc::clone(&atom.cur_x),
            jy: Arc::clone(&atom.cur_y),
            jz: Arc::clone(&atom.cur_z),
            phi: Arc::clone(&atom.phi_hartree),
            shard,
        });
    }
    for _ in 0..workers {
        if let Ok(WorkerDone::Electrons { worker_id, shard }) = atom.pool.replies.recv() {
            atom.electron_shards[worker_id] = shard;
        }
    }
}
