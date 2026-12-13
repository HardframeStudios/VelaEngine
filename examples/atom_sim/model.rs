//! Shared, full-volume density template. The nucleus is enlarged for visibility.
use crate::{lattice::Element, pool::*, tddft::TddftAtom};
use std::{f32::consts::PI, sync::Arc};
use vela::prelude::*;

pub fn init_tddft_atom(threads: usize, element: Element) -> TddftAtom {
    let mut atom = TddftAtom::new(threads);
    let workers = atom.pool.count;
    atom.converge_scf();

    let mut rng = Rng::new(0xA704_2026_1370_5309);
    let golden = PI * (3.0 - 5.0_f32.sqrt());
    for i in 0..element.nucleons {
        let shell = ((i as f32 + 0.5) / element.nucleons as f32).cbrt();
        let y = 1.0 - (2.0 * ((i * 13) % element.nucleons) as f32 + 1.0) / element.nucleons as f32;
        let r_xy = (1.0 - y * y).max(0.0).sqrt();
        let (s, c) = (golden * i as f32).sin_cos();
        let pos = Vec3::new(r_xy * c, y, r_xy * s) * (0.042 + 0.102 * shell);
        atom.nucleons.push(NucleonBody {
            prev_pos: pos,
            pos,
            vel: rng.unit_dir() * 0.08,
            force: Vec3::ZERO,
            is_proton: i < element.protons,
        });
    }

    let dx = (2.0 * BOHR_HALF) / (GRID - 1) as f32;
    let inv_dx = 1.0 / dx;
    let inv_peak = 1.0 / atom.vis_peak.max(1e-9);

    // A trilinear density is a mixture of grid-centered tent functions. Pick
    // a node by its probability mass, then sample each tent as U(0,1)-U(0,1).
    let mut mass = 0.0;
    let cdf: Vec<_> = atom
        .rho
        .iter()
        .map(|&rho| {
            mass += rho as f64;
            mass
        })
        .collect();
    for i in 0..DENSITY_SAMPLES {
        let pos_bohr = loop {
            let sample = rng.f32() as f64 * mass;
            let g = cdf.partition_point(|&value| value <= sample);
            let center = index_to_bohr(g % GRID, (g / GRID) % GRID, g / GRID_SLICE);
            let mut tent = || rng.f32() - rng.f32();
            let p = center + dx * Vec3::new(tent(), tent(), tent());
            if p.length_squared() <= BOHR_MAX * BOHR_MAX {
                break p;
            }
        };
        let d =
            (sample_scalar_trilinear(pos_bohr, inv_dx, &atom.vis_rho) * inv_peak).clamp(0.0, 1.0);
        let world_pos = bohr_to_world(pos_bohr);
        let sub_seed = rng.next_u64() ^ (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        atom.electron_shards[i % workers].push(ElectronState {
            prev_world: world_pos,
            pos_bohr,
            world_pos,
            density: d,
            rng: Rng::new(sub_seed),
        });
    }
    atom
}

/// Hue encodes distance from the nucleus, not the arbitrary sign of an orbital.
#[inline]
pub fn electron_material(e: &ElectronState) -> Material {
    let radius = e.world_pos.length() / WORLD_RADIUS;
    let core = (1.0 - radius * radius).max(0.0);
    let intensity = core * core * (0.4 + 0.6 * e.density);
    Material {
        color: Vec3::new(0.025, 0.10, 0.48).lerp(Vec3::new(0.36, 0.94, 1.0), intensity),
        emission: Vec3::new(0.002, 0.009, 0.065) + Vec3::new(0.12, 0.48, 0.68) * intensity,
        roughness: 0.46,
        metallic: 0.05,
    }
}

pub fn pack_atom_cloud(
    atom: &TddftAtom,
    lod_density: f32,
    mut spheres: Vec<Sphere>,
) -> Arc<CloudData> {
    spheres.clear();
    spheres.reserve(1 + atom.nucleons.len() + DENSITY_SAMPLES);

    spheres.push(Sphere::new(
        Vec3::ZERO,
        0.048,
        Material {
            color: Vec3::new(1.0, 0.30, 0.08),
            emission: Vec3::new(1.10, 0.25, 0.05),
            roughness: 0.35,
            metallic: 0.10,
        },
    ));

    let proton_mat = Material {
        color: Vec3::new(0.98, 0.16, 0.05),
        emission: Vec3::new(0.56, 0.08, 0.02),
        roughness: 0.25,
        metallic: 0.15,
    };
    let neutron_mat = Material {
        color: Vec3::new(0.42, 0.68, 1.00),
        emission: Vec3::new(0.08, 0.16, 0.36),
        roughness: 0.25,
        metallic: 0.34,
    };
    // Stride 37 is coprime to each isotope mass number and interleaves protons and neutrons evenly in every LOD prefix.
    for k in 0..atom.nucleons.len() {
        let b = atom.nucleons[(k * 37) % atom.nucleons.len()];
        let mat = if b.is_proton { proton_mat } else { neutron_mat };
        spheres.push(Sphere::new(b.pos, 0.033, mat));
    }

    for e in atom.electron_shards.iter().flatten() {
        let radius = 0.011 + 0.010 * e.density.sqrt();
        spheres.push(Sphere::new(e.world_pos, radius, electron_material(e)));
    }

    let pinned = (1 + atom.nucleons.len()) as u32;
    Arc::new(CloudData::new(spheres).with_lod(pinned, lod_density))
}

/// At crystal scale show the Lennard-Jones diameter σ, plus density samples
/// outside it. Omit hidden samples and preserve their projected LOD fraction.
pub fn surface_cloud(data: &CloudData, element: Element, radius: f32) -> Arc<CloudData> {
    let color = match element.protons {
        10 => Vec3::new(0.95, 0.30, 0.11),
        18 => Vec3::new(0.38, 0.20, 0.95),
        36 => Vec3::new(0.045, 0.44, 0.90),
        _ => Vec3::new(0.07, 0.72, 0.60),
    };
    let mut spheres = Vec::with_capacity(1 + DENSITY_SAMPLES / 8);
    spheres.push(Sphere::new(
        Vec3::ZERO,
        radius,
        Material {
            color,
            emission: color * 0.025,
            roughness: 0.32,
            metallic: 0.23,
        },
    ));
    spheres.extend(
        data.spheres[data.pinned_prefix as usize..]
            .iter()
            .copied()
            .filter(|s| s.center_vec().length_squared() > radius * radius),
    );
    let density = data.lod_density * (spheres.len() - 1) as f32 / DENSITY_SAMPLES as f32;
    Arc::new(CloudData::new(spheres).with_lod(1, density))
}
