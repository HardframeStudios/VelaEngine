//! Offline conforming positive-tetrahedra volume builder for `vela-bake --volume`.
//!
//! Shares the mesh's own vertex positions (welding UV-seam duplicates by mapping to canonical
//! mesh vertex indices `< vertices.len()`) so zero surface positions are duplicated.
//! Handles:
//! 1. Star-shaped / convex closed meshes (1 interior centroid Steiner point)
//! 2. Thin-walled concave shells such as bowls/basins (paired opposite-wall prisms split via
//!    Dompierre's consistent-diagonal 3-tet rule with boundary-rim diagonal matching + 8-tet
//!    prism centroid fallback)
//! 3. General closed concave polyhedra (3D ear-clipping + star-cavity completion)

use anyhow::{Result, bail};
use std::collections::{HashMap, HashSet};
use vela::{
    geometry::{
        Geometry,
        volume::{VolumeMesh, split_prism_conforming, tet_signed_det},
    },
    glam::Vec3,
};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct QuantPos([i32; 3]);

pub fn quantize_pos(p: [f32; 3], scale: f32) -> QuantPos {
    QuantPos([
        (p[0] * scale).round() as i32,
        (p[1] * scale).round() as i32,
        (p[2] * scale).round() as i32,
    ])
}

/// Weld spatially coinciding vertices (UV seams, hard edges) onto a canonical mesh vertex index
/// `< positions.len()`, returning `(rep_of_vertex, deduplicated_triangles)`.
pub fn weld_topology(positions: &[[f32; 3]], indices: &[u32]) -> (Vec<u32>, Vec<[u32; 3]>) {
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for &p in positions {
        let v = Vec3::from(p);
        lo = lo.min(v);
        hi = hi.max(v);
    }
    let diag = (hi - lo).length().max(1e-3);
    let scale = 1e5 / diag;
    let mut map: HashMap<QuantPos, u32> = HashMap::with_capacity(positions.len());
    let mut rep = Vec::with_capacity(positions.len());
    for (idx, &p) in positions.iter().enumerate() {
        let key = quantize_pos(p, scale);
        let canon = *map.entry(key).or_insert(idx as u32);
        rep.push(canon);
    }
    let mut tris = Vec::with_capacity(indices.len() / 3);
    for tri in indices.as_chunks::<3>().0 {
        let a = rep[tri[0] as usize];
        let b = rep[tri[1] as usize];
        let c = rep[tri[2] as usize];
        if a != b && b != c && c != a {
            tris.push([a, b, c]);
        }
    }
    (rep, tris)
}

pub fn signed_mesh_volume(positions: &[[f32; 3]], tris: &[[u32; 3]]) -> f64 {
    let mut vol = 0.0_f64;
    for &[a, b, c] in tris {
        let va = Vec3::from(positions[a as usize]).as_dvec3();
        let vb = Vec3::from(positions[b as usize]).as_dvec3();
        let vc = Vec3::from(positions[c as usize]).as_dvec3();
        vol += va.cross(vb).dot(vc) / 6.0;
    }
    vol
}

/// Stage 1: Star-shaped / convex kernel fast path (1 Steiner point at volume-weighted centroid).
pub fn try_star_shaped(positions: &[[f32; 3]], tris: &[[u32; 3]]) -> Option<VolumeMesh> {
    let mut area_sum = 0.0_f64;
    let mut centroid = [0.0_f64; 3];
    for &[a, b, c] in tris {
        let pa = Vec3::from(positions[a as usize]).as_dvec3();
        let pb = Vec3::from(positions[b as usize]).as_dvec3();
        let pc = Vec3::from(positions[c as usize]).as_dvec3();
        let area = 0.5 * (pb - pa).cross(pc - pa).length();
        let tri_c = (pa + pb + pc) / 3.0;
        centroid[0] += tri_c.x * area;
        centroid[1] += tri_c.y * area;
        centroid[2] += tri_c.z * area;
        area_sum += area;
    }
    if !area_sum.is_finite() || area_sum <= 1e-12 {
        return None;
    }
    let center = [
        (centroid[0] / area_sum) as f32,
        (centroid[1] / area_sum) as f32,
        (centroid[2] / area_sum) as f32,
    ];
    let c_idx = u32::try_from(positions.len()).ok()?;
    let mut tets = Vec::with_capacity(tris.len());
    for &[a, b, c] in tris {
        // Outward face (a, b, c) forms positive tet [a, c, b, center] when center is strictly inside.
        if tet_signed_det(
            positions[a as usize],
            positions[c as usize],
            positions[b as usize],
            center,
        ) <= 1e-11
        {
            return None;
        }
        tets.push([a, c, b, c_idx]);
    }
    Some(VolumeMesh {
        extra_positions: vec![center],
        tetrahedra: tets,
    })
}

/// Stage 2: Paired thin-walled concave shell prism decomposition with boundary-rim conformity.
pub fn try_thin_shell_prisms(positions: &[[f32; 3]], tris: &[[u32; 3]]) -> Option<VolumeMesh> {
    let n = positions.len();
    let mut active_verts: Vec<u32> = Vec::with_capacity(n);
    let mut seen_v = vec![false; n];
    let mut vnorm = vec![Vec3::ZERO; n];
    let mut tri_set: HashSet<[u32; 3]> = HashSet::with_capacity(tris.len() * 3);

    for &[a, b, c] in tris {
        for v in [a, b, c] {
            if !seen_v[v as usize] {
                seen_v[v as usize] = true;
                active_verts.push(v);
            }
        }
        let pa = Vec3::from(positions[a as usize]);
        let pb = Vec3::from(positions[b as usize]);
        let pc = Vec3::from(positions[c as usize]);
        let fn_ = (pb - pa).cross(pc - pa);
        vnorm[a as usize] += fn_;
        vnorm[b as usize] += fn_;
        vnorm[c as usize] += fn_;
        tri_set.insert([a, b, c]);
        tri_set.insert([b, c, a]);
        tri_set.insert([c, a, b]);
    }
    for &v in &active_verts {
        vnorm[v as usize] = vnorm[v as usize].normalize_or_zero();
    }

    // Match each active vertex to its best opposing-normal partner along -vnorm.
    let mut partner = vec![u32::MAX; n];
    for &vi in &active_verts {
        let i = vi as usize;
        let pi = Vec3::from(positions[i]);
        let ni = vnorm[i];
        if ni.length_squared() < 0.25 {
            continue;
        }
        let mut best_score = f32::INFINITY;
        let mut best_j = u32::MAX;
        for &vj in &active_verts {
            if vi == vj {
                continue;
            }
            let j = vj as usize;
            let nj = vnorm[j];
            let oppose = ni.dot(nj);
            if oppose > -0.35 {
                continue;
            }
            let d = Vec3::from(positions[j]) - pi;
            let dist = d.length();
            if dist < 1e-6 {
                continue;
            }
            let align = (d / dist).dot(ni);
            if align > -0.35 {
                continue;
            }
            let score = dist / ((-align) * (-oppose)).sqrt();
            if score < best_score {
                best_score = score;
                best_j = vj;
            }
        }
        partner[i] = best_j;
    }

    let canon = |mut t: [u32; 3]| {
        t.sort_unstable();
        t
    };
    let mut used_tris: HashSet<[u32; 3]> = HashSet::with_capacity(tris.len());
    let mut extra_positions: Vec<[f32; 3]> = Vec::new();
    let mut tets: Vec<[u32; 4]> = Vec::with_capacity(tris.len() * 2);

    let has_tri = |x: u32, y: u32, z: u32| -> bool {
        tri_set.contains(&[x, y, z]) || tri_set.contains(&[x, z, y])
    };

    for &[a, b, c] in tris {
        if used_tris.contains(&canon([a, b, c])) {
            continue;
        }
        let pa = partner[a as usize];
        let pb = partner[b as usize];
        let pc = partner[c as usize];
        if pa == u32::MAX || pb == u32::MAX || pc == u32::MAX {
            continue;
        }
        if !tri_set.contains(&[pa, pc, pb]) {
            continue;
        }
        let b_pos = [a, c, b];
        let t_pos = [pa, pc, pb];
        if tet_signed_det(
            positions[b_pos[0] as usize],
            positions[b_pos[1] as usize],
            positions[b_pos[2] as usize],
            positions[t_pos[0] as usize],
        ) <= 1e-12
        {
            continue;
        }
        // Check if Dompierre 3-tet split conforms to every boundary rim quad on this prism.
        let mut rim_conflict = false;
        let domp = split_prism_conforming(b_pos, t_pos, |idx| positions[idx as usize]);
        if let Some(split) = domp {
            // Collect edges present inside `split` to check any boundary rim quads.
            for side in 0..3 {
                let s0 = b_pos[side];
                let s1 = b_pos[(side + 1) % 3];
                let u0 = t_pos[side];
                let u1 = t_pos[(side + 1) % 3];
                let diag_a = has_tri(s0, s1, u1) && has_tri(s0, u1, u0); // diagonal s0-u1
                let diag_b = has_tri(s0, s1, u0) && has_tri(s1, u1, u0); // diagonal s1-u0
                if diag_a || diag_b {
                    let has_edge = |p: u32, q: u32| {
                        split.iter().any(|tet| tet.contains(&p) && tet.contains(&q))
                    };
                    if (diag_a && !has_edge(s0, u1)) || (diag_b && !has_edge(s1, u0)) {
                        rim_conflict = true;
                    }
                }
            }
            if !rim_conflict {
                tets.extend_from_slice(&split);
                used_tris.insert(canon([a, b, c]));
                used_tris.insert(canon([pa, pc, pb]));
                continue;
            }
        }
        // Rim-diagonal-conforming 8-tet centroid pyramid decomposition (1 Steiner point).
        let mut sum = [0.0_f64; 3];
        for idx in b_pos.into_iter().chain(t_pos) {
            let p = positions[idx as usize];
            sum[0] += f64::from(p[0]);
            sum[1] += f64::from(p[1]);
            sum[2] += f64::from(p[2]);
        }
        let center = [
            (sum[0] / 6.0) as f32,
            (sum[1] / 6.0) as f32,
            (sum[2] / 6.0) as f32,
        ];
        let cid = u32::try_from(positions.len() + extra_positions.len()).ok()?;
        let mut side_tris: Vec<[u32; 3]> = Vec::with_capacity(8);
        side_tris.push([b_pos[0], b_pos[1], b_pos[2]]);
        side_tris.push([t_pos[0], t_pos[2], t_pos[1]]);
        for side in 0..3 {
            let s0 = b_pos[side];
            let s1 = b_pos[(side + 1) % 3];
            let u0 = t_pos[side];
            let u1 = t_pos[(side + 1) % 3];
            let use_diag_a = if has_tri(s0, s1, u1) && has_tri(s0, u1, u0) {
                true
            } else if has_tri(s0, s1, u0) && has_tri(s1, u1, u0) {
                false
            } else {
                s0.min(u1) < s1.min(u0)
            };
            if use_diag_a {
                side_tris.push([s0, s1, u1]);
                side_tris.push([s0, u1, u0]);
            } else {
                side_tris.push([s0, s1, u0]);
                side_tris.push([s1, u1, u0]);
            }
        }
        let mut local_tets = Vec::with_capacity(8);
        let mut ok = true;
        for f in side_tris {
            let d = tet_signed_det(
                positions[f[0] as usize],
                positions[f[1] as usize],
                positions[f[2] as usize],
                center,
            );
            if d > 1e-12 {
                local_tets.push([f[0], f[1], f[2], cid]);
            } else if d < -1e-12 {
                local_tets.push([f[0], f[2], f[1], cid]);
            } else {
                ok = false;
                break;
            }
        }
        if ok && local_tets.len() == 8 {
            extra_positions.push(center);
            tets.extend_from_slice(&local_tets);
            used_tris.insert(canon([a, b, c]));
            used_tris.insert(canon([pa, pc, pb]));
        }
    }

    if tets.is_empty() {
        return None;
    }
    let mesh_vol = signed_mesh_volume(positions, tris);
    if !mesh_vol.is_finite() || mesh_vol <= 1e-10 {
        return None;
    }
    let tet_vol: f64 = tets
        .iter()
        .map(|&tet| {
            let p = |idx: u32| {
                let i = idx as usize;
                if i < positions.len() {
                    positions[i]
                } else {
                    extra_positions[i - positions.len()]
                }
            };
            tet_signed_det(p(tet[0]), p(tet[1]), p(tet[2]), p(tet[3])) / 6.0
        })
        .sum();
    if (tet_vol - mesh_vol).abs() / mesh_vol > 0.02 {
        return None;
    }
    let vol = VolumeMesh {
        extra_positions,
        tetrahedra: tets,
    };
    vol.validate(positions).ok()?;
    Some(vol)
}

/// Point-in-tetrahedron test (strict/inclusive inside) used by Stage 3 ear-clipping.
pub fn point_in_tet(pt: [f32; 3], t: [[f32; 3]; 4]) -> bool {
    const EPS: f64 = -1e-10;
    tet_signed_det(pt, t[1], t[2], t[3]) >= EPS
        && tet_signed_det(t[0], pt, t[2], t[3]) >= EPS
        && tet_signed_det(t[0], t[1], pt, t[3]) >= EPS
        && tet_signed_det(t[0], t[1], t[2], pt) >= EPS
}

/// Stage 3: General closed concave polyhedron 3D ear-clipping + star-cavity completion.
pub fn try_ear_clipping(positions: &[[f32; 3]], tris: &[[u32; 3]]) -> Option<VolumeMesh> {
    let mut front: Vec<[u32; 3]> = tris.to_vec();
    let mut tets: Vec<[u32; 4]> = Vec::with_capacity(tris.len());
    let mut extra_positions: Vec<[f32; 3]> = Vec::new();

    let max_iters = tris.len().saturating_mul(2).max(16);
    for _ in 0..max_iters {
        if front.len() <= 4 {
            if front.len() == 4 {
                let mut verts: Vec<u32> = front.iter().flatten().copied().collect();
                verts.sort_unstable();
                verts.dedup();
                if verts.len() == 4 {
                    let t = [verts[0], verts[1], verts[2], verts[3]];
                    let d = tet_signed_det(
                        positions[t[0] as usize],
                        positions[t[1] as usize],
                        positions[t[2] as usize],
                        positions[t[3] as usize],
                    );
                    if d > 1e-12 {
                        tets.push(t);
                    } else if d < -1e-12 {
                        tets.push([t[0], t[2], t[1], t[3]]);
                    }
                }
            }
            break;
        }
        // Check if remaining cavity is star-shaped around its centroid.
        if let Some(mut star) = try_star_shaped(positions, &front) {
            let base = (positions.len() + extra_positions.len()) as u32;
            let orig = positions.len() as u32;
            for tet in &mut star.tetrahedra {
                for v in tet.iter_mut() {
                    if *v >= orig {
                        *v = base + (*v - orig);
                    }
                }
            }
            extra_positions.extend(star.extra_positions);
            tets.extend(star.tetrahedra);
            front.clear();
            break;
        }
        // Find a valid positive ear formed by two adjacent triangles sharing directed edge (a, b) / (b, a).
        let mut edge_map: HashMap<(u32, u32), usize> = HashMap::with_capacity(front.len() * 3);
        let mut active_verts: Vec<u32> = Vec::new();
        for (ti, &[a, b, c]) in front.iter().enumerate() {
            edge_map.insert((a, b), ti);
            edge_map.insert((b, c), ti);
            edge_map.insert((c, a), ti);
            active_verts.extend_from_slice(&[a, b, c]);
        }
        active_verts.sort_unstable();
        active_verts.dedup();

        let mut clipped = None;
        'search: for (t0_i, &f0) in front.iter().enumerate() {
            for e in 0..3 {
                let a = f0[e];
                let b = f0[(e + 1) % 3];
                let c = f0[(e + 2) % 3];
                let Some(&t1_i) = edge_map.get(&(b, a)) else {
                    continue;
                };
                if t1_i <= t0_i {
                    continue;
                }
                let f1 = front[t1_i];
                let Some(&d) = f1.iter().find(|&&v| v != a && v != b) else {
                    continue;
                };
                if d == c {
                    continue;
                }
                // Outward triangles (a,b,c) and (b,a,d) enclose interior tet [a,c,b,d] when det > 0.
                let tet = [a, c, b, d];
                let pa = positions[a as usize];
                let pb = positions[b as usize];
                let pc = positions[c as usize];
                let pd = positions[d as usize];
                if tet_signed_det(pa, pc, pb, pd) <= 1e-10 {
                    continue;
                }
                let contains_other = active_verts.iter().any(|&v| {
                    v != a
                        && v != b
                        && v != c
                        && v != d
                        && point_in_tet(positions[v as usize], [pa, pc, pb, pd])
                });
                if !contains_other {
                    clipped = Some((t0_i, t1_i, tet, [a, d, c], [b, c, d]));
                    break 'search;
                }
            }
        }
        let (i0, i1, tet, nf0, nf1) = clipped?;
        tets.push(tet);
        let (hi, lo) = if i0 > i1 { (i0, i1) } else { (i1, i0) };
        front.swap_remove(hi);
        front.swap_remove(lo);
        // Toggle new closing faces (cancel if already present with opposite orientation).
        for nf in [nf0, nf1] {
            let opp = [nf[0], nf[2], nf[1]];
            if let Some(pos) = front.iter().position(|f| {
                *f == opp || *f == [opp[1], opp[2], opp[0]] || *f == [opp[2], opp[0], opp[1]]
            }) {
                front.swap_remove(pos);
            } else {
                front.push(nf);
            }
        }
    }

    if !front.is_empty() || tets.is_empty() {
        return None;
    }
    let vol = VolumeMesh {
        extra_positions,
        tetrahedra: tets,
    };
    vol.validate(positions).ok()?;
    Some(vol)
}

/// Offline conforming tetrahedralizer for a closed manifold surface [`Geometry`].
/// Produces strictly positive tetrahedra sharing `geometry`'s own vertex positions.
pub fn tetrahedralize_geometry(geometry: &Geometry) -> Result<VolumeMesh> {
    let positions: Vec<[f32; 3]> = geometry.vertices().iter().map(|v| v.position).collect();
    tetrahedralize_indexed(&positions, geometry.indices())
}

/// Offline conforming tetrahedralizer over explicit `(positions, indices)`.
pub fn tetrahedralize_indexed(positions: &[[f32; 3]], indices: &[u32]) -> Result<VolumeMesh> {
    if positions.is_empty() || indices.len() < 12 {
        bail!("mesh must be a closed solid with at least 4 triangles");
    }
    let (_rep, tris) = weld_topology(positions, indices);
    if tris.len() < 4 {
        bail!("welded mesh has fewer than 4 non-degenerate triangles");
    }
    let vol = signed_mesh_volume(positions, &tris);
    if !vol.is_finite() || vol <= 1e-10 {
        bail!("mesh signed volume must be positive (got {vol:.4e}); ensure closed outward winding");
    }
    if let Some(v) = try_star_shaped(positions, &tris) {
        return Ok(v);
    }
    if let Some(v) = try_thin_shell_prisms(positions, &tris) {
        return Ok(v);
    }
    if let Some(v) = try_ear_clipping(positions, &tris) {
        return Ok(v);
    }
    bail!("could not build a conforming positive tetrahedralization for this mesh")
}
