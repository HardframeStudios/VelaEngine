//! Offline conforming tetrahedral volume builder for thin-walled concave shells and closed
//! manifold meshes (`vela-bake` feature `volume`).
//!
//! Produces strictly positively oriented tetrahedra (`orient3d_f64 > 0.0`) sharing mesh vertex
//! positions (without welding surface UV seams or material submeshes), ready to embed into a
//! `.vela` `VOLUME` stream and cut at runtime with `vela::geometry::IndexedSurfaceClipper`.

use anyhow::{Result, bail, ensure};
use std::collections::{HashMap, HashSet};
use vela::geometry::{Geometry, TetraVolume, Vertex, orient3d_f64};

/// Configuration for [`build_closed_mesh_volume`] and [`build_paired_shell_volume`].
#[derive(Clone, Copy, Debug)]
pub struct VolumeBuildOptions {
    /// Minimum strictly positive `6 * volume` determinant accepted for a tetrahedron.
    pub min_orient3d: f64,
    /// Quantization scale (units^-1) for identifying shared positions across UV/material seams.
    pub position_quantize: f64,
}

impl Default for VolumeBuildOptions {
    fn default() -> Self {
        Self {
            min_orient3d: 1e-12,
            position_quantize: 1e5,
        }
    }
}

/// Summary metrics reported by the offline tetrahedralizer.
#[derive(Clone, Copy, Debug, Default)]
pub struct VolumeBuildReport {
    pub tetrahedra: usize,
    pub extra_vertices: usize,
    pub min_volume: f64,
    pub total_volume: f64,
}

/// Decompose one triangular prism `(a0, a1, a2) -> (b0, b1, b2)` into 3 conforming tetrahedra
/// using Dompierre's globally consistent minimum-index diagonal rule.
///
/// Adjacent prisms sharing any quad face `(u, v, b_v, b_u)` choose the identical diagonal
/// solely from comparing canonical indices `u < v`, guaranteeing 100% conforming interior faces
/// across arbitrary genus/concave shells with zero Steiner points.
pub fn split_prism_dompierre(
    outer: [u32; 3],
    inner: [u32; 3],
    vertices: &[Vertex],
    min_orient3d: f64,
) -> Result<[[u32; 4]; 3]> {
    split_ordered_prism(outer, inner, outer, vertices, min_orient3d)
}

/// Split along the diagonal from the lower-ranked outer vertex to the higher-ranked inner one.
pub fn split_ordered_prism(
    outer: [u32; 3],
    inner: [u32; 3],
    mut rank: [u32; 3],
    vertices: &[Vertex],
    min_orient3d: f64,
) -> Result<[[u32; 4]; 3]> {
    ensure!(
        outer
            .into_iter()
            .chain(inner)
            .all(|v| (v as usize) < vertices.len()),
        "prism vertex out of range"
    );
    // Cyclically rotate so `a[0]` has the lowest rank (preserving triangle winding).
    let rot = if rank[0] <= rank[1] && rank[0] <= rank[2] {
        0
    } else if rank[1] <= rank[2] {
        1
    } else {
        2
    };
    let a = [outer[rot], outer[(rot + 1) % 3], outer[(rot + 2) % 3]];
    let b = [inner[rot], inner[(rot + 1) % 3], inner[(rot + 2) % 3]];

    rank.rotate_left(rot);
    let mut raw = if rank[1] < rank[2] {
        [
            [a[0], a[1], a[2], b[2]],
            [a[0], a[1], b[2], b[1]],
            [a[0], b[1], b[2], b[0]],
        ]
    } else {
        [
            [a[0], a[1], a[2], b[1]],
            [a[0], a[2], b[2], b[1]],
            [a[0], b[1], b[2], b[0]],
        ]
    };

    for tet in &mut raw {
        let p0 = vertices[tet[0] as usize].position;
        let p1 = vertices[tet[1] as usize].position;
        let p2 = vertices[tet[2] as usize].position;
        let p3 = vertices[tet[3] as usize].position;
        let det = orient3d_f64(p0, p1, p2, p3);
        if det < -min_orient3d {
            tet.swap(1, 2);
        } else if det <= min_orient3d {
            bail!(
                "degenerate or inverted shell prism tetrahedron {:?} (orient3d={det:e})",
                tet
            );
        }
    }
    Ok(raw)
}

/// Build a conforming tetrahedral volume for a thin-walled shell whose `outer_tris` pair
/// vertex-for-vertex with inner-wall vertices via `inner_of_outer[outer_v] = inner_v`.
///
/// Directly references `mesh.vertices()` indices (zero interior Steiner points) while leaving
/// surface UV seams and inner/outer material splits completely untouched.
pub fn build_paired_shell_volume(
    mesh: &Geometry,
    outer_tris: &[[u32; 3]],
    inner_of_outer: &[u32],
    options: VolumeBuildOptions,
) -> Result<(TetraVolume, VolumeBuildReport)> {
    let verts = mesh.vertices();
    ensure!(
        !outer_tris.is_empty(),
        "paired shell has no outer triangles"
    );
    ensure!(
        inner_of_outer.len() >= verts.len(),
        "inner_of_outer mapping shorter than mesh vertex count"
    );

    // Canonicalize duplicate seam positions to one representative vertex index so seam-adjacent
    // prisms share identical vertex IDs in Dompierre's global diagonal ordering!
    let canon = canonical_position_indices(verts, options.position_quantize);

    let mut faces = HashSet::with_capacity(mesh.indices().len() / 3);
    for tri in mesh.indices().as_chunks::<3>().0 {
        let mut face = tri.map(|v| canon[v as usize]);
        face.sort_unstable();
        faces.insert(face);
    }
    let has_face = |mut face: [u32; 3]| {
        face.sort_unstable();
        faces.contains(&face)
    };
    let canonical = |v: u32| {
        canon
            .get(v as usize)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("shell vertex {v} out of range"))
    };

    let mut tets = Vec::with_capacity(outer_tris.len() * 3);
    let mut min_vol = f64::INFINITY;
    let mut total_vol = 0.0f64;

    for &[o0, o1, o2] in outer_tris {
        let outer = [canonical(o0)?, canonical(o1)?, canonical(o2)?];
        let partner = |v: u32| canonical(inner_of_outer[v as usize]);
        let inner = [partner(o0)?, partner(o1)?, partner(o2)?];

        // A side triangle fixes its quad's diagonal. Missing sides (including
        // internal faces) retain the same canonical ordering in both prisms.
        let mut rank = [0; 3];
        for (i, j) in [(0, 1), (1, 2), (2, 0)] {
            let (a, b, c, d) = (outer[i], outer[j], inner[j], inner[i]);
            let ac = has_face([a, b, c]) || has_face([a, c, d]);
            let bd = has_face([a, b, d]) || has_face([b, c, d]);
            ensure!(!(ac && bd), "conflicting shell diagonals on edge {a}-{b}");
            if ac || (!bd && a < b) {
                rank[j] += 1;
            } else {
                rank[i] += 1;
            }
        }
        ensure!(
            rank != [1; 3],
            "cyclic side diagonals on shell prism {outer:?}"
        );
        let prism_tets = split_ordered_prism(outer, inner, rank, verts, options.min_orient3d)?;
        for tet in prism_tets {
            let vol = orient3d_f64(
                verts[tet[0] as usize].position,
                verts[tet[1] as usize].position,
                verts[tet[2] as usize].position,
                verts[tet[3] as usize].position,
            ) / 6.0;
            min_vol = min_vol.min(vol);
            total_vol += vol;
            tets.push(tet);
        }
    }

    let volume = TetraVolume::new(Vec::new(), tets);
    volume.validate(verts)?;
    Ok((
        volume,
        VolumeBuildReport {
            tetrahedra: outer_tris.len() * 3,
            extra_vertices: 0,
            min_volume: min_vol,
            total_volume: total_vol,
        },
    ))
}

/// Map each vertex index to the earliest vertex index sharing the same quantized 3D position.
/// Preserves original surface seams while giving the tetrahedral volume watertight canonical IDs.
pub fn canonical_position_indices(vertices: &[Vertex], quantize: f64) -> Vec<u32> {
    let mut map: HashMap<[i64; 3], u32> = HashMap::with_capacity(vertices.len());
    let mut canon = Vec::with_capacity(vertices.len());
    for (idx, v) in vertices.iter().enumerate() {
        let key = [
            (f64::from(v.position[0]) * quantize).round() as i64,
            (f64::from(v.position[1]) * quantize).round() as i64,
            (f64::from(v.position[2]) * quantize).round() as i64,
        ];
        let rep = *map.entry(key).or_insert(idx as u32);
        canon.push(rep);
    }
    canon
}

/// Point-in-tetrahedron containment check (closed tet, including interior & boundary faces)
/// in `f64` for exact 3D ear-clipping validation.
#[inline]
pub fn point_in_positive_tet(
    p: [f32; 3],
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    d: [f32; 3],
    eps: f64,
) -> bool {
    orient3d_f64(p, b, c, d) >= -eps
        && orient3d_f64(a, p, c, d) >= -eps
        && orient3d_f64(a, b, p, d) >= -eps
        && orient3d_f64(a, b, c, p) >= -eps
}

/// Automatic offline conforming tetrahedralizer for closed outward-wound manifold meshes.
///
/// 1. Fast path: if the closed cavity is star-shaped around its centroid, emits 1 positive tet
///    per surface triangle around 1 interior Steiner centroid (exact boundary conformance).
/// 2. General concave path: iteratively clips valid 3D tetrahedral ears (degree-3 vertices and
///    convex dihedral adjacent face pairs containing no other active cavity vertices) until the
///    remaining cavity is star-shaped or closed, guaranteeing `orient3d_f64 > min_orient3d` for
///    every emitted tetrahedron.
pub fn build_closed_mesh_volume(
    mesh: &Geometry,
    options: VolumeBuildOptions,
) -> Result<(TetraVolume, VolumeBuildReport)> {
    let verts = mesh.vertices();
    let canon = canonical_position_indices(verts, options.position_quantize);
    let (raw_tris, _) = mesh.indices().as_chunks::<3>();
    let mut faces: Vec<[u32; 3]> = Vec::with_capacity(raw_tris.len());
    for &[i0, i1, i2] in raw_tris {
        let a = canon[i0 as usize];
        let b = canon[i1 as usize];
        let c = canon[i2 as usize];
        if a != b && b != c && c != a {
            faces.push([a, b, c]);
        }
    }
    ensure!(faces.len() >= 4, "closed mesh requires at least 4 faces");

    // Helper: test if centroid sees all remaining faces strictly positively.
    let try_star_close = |active: &[[u32; 3]]| -> Option<([f32; 3], Vec<[u32; 4]>)> {
        let mut sum = [0.0f64; 3];
        let mut count = 0usize;
        let mut seen = HashMap::<u32, ()>::with_capacity(active.len());
        for &f in active {
            for v in f {
                if seen.insert(v, ()).is_none() {
                    let p = verts[v as usize].position;
                    sum[0] += f64::from(p[0]);
                    sum[1] += f64::from(p[1]);
                    sum[2] += f64::from(p[2]);
                    count += 1;
                }
            }
        }
        if count == 0 {
            return None;
        }
        let inv = 1.0 / (count as f64);
        let c = [
            (sum[0] * inv) as f32,
            (sum[1] * inv) as f32,
            (sum[2] * inv) as f32,
        ];
        let mut star = Vec::with_capacity(active.len());
        for &[a, b, d] in active {
            // For outward-wound CCW triangle (a, b, d), an interior point c satisfies
            // orient3d(a, b, d, c) < 0 -> positive tet is (a, d, b, c) or (a, b, c, d)!
            // Verify sign directly:
            let pa = verts[a as usize].position;
            let pb = verts[b as usize].position;
            let pd = verts[d as usize].position;
            let det = orient3d_f64(pa, pb, pd, c);
            if det >= -options.min_orient3d {
                return None;
            }
            // Swap (b, d) so orient3d(a, d, b, c) == -det > min_orient3d!
            star.push([a, d, b, u32::MAX]);
        }
        Some((c, star))
    };

    let mut tets: Vec<[u32; 4]> = Vec::with_capacity(faces.len() * 2);
    let mut extra_positions: Vec<[f32; 3]> = Vec::new();

    // Fast path: star-shaped closed mesh.
    if let Some((centroid, mut star)) = try_star_close(&faces) {
        let c_idx = verts.len() as u32;
        extra_positions.push(centroid);
        for t in &mut star {
            t[3] = c_idx;
        }
        tets = star;
    } else {
        // General concave 3D ear-clipping cavity reduction.
        let mut guard = faces.len() * 4 + 64;
        while faces.len() > 4 && guard > 0 {
            guard -= 1;
            if let Some((centroid, mut star)) = try_star_close(&faces) {
                let c_idx = (verts.len() + extra_positions.len()) as u32;
                extra_positions.push(centroid);
                for t in &mut star {
                    t[3] = c_idx;
                }
                tets.extend(star);
                faces.clear();
                break;
            }

            // Collect active vertex set for empty-tet checks.
            let mut active_verts: Vec<u32> = Vec::with_capacity(faces.len());
            for &f in &faces {
                active_verts.extend_from_slice(&f);
            }
            active_verts.sort_unstable();
            active_verts.dedup();

            // Build directed half-edge -> face index map for O(1) neighbor lookup.
            let mut edge_map: HashMap<(u32, u32), usize> = HashMap::with_capacity(faces.len() * 3);
            for (fi, &[a, b, c]) in faces.iter().enumerate() {
                edge_map.insert((a, b), fi);
                edge_map.insert((b, c), fi);
                edge_map.insert((c, a), fi);
            }

            let mut clipped = false;

            // Try degree-3 vertex ears first (removes 3 faces, adds 1 face — strictly reduces cavity!).
            let mut deg: HashMap<u32, Vec<usize>> = HashMap::with_capacity(active_verts.len());
            for (fi, &f) in faces.iter().enumerate() {
                for v in f {
                    deg.entry(v).or_default().push(fi);
                }
            }
            // Deterministic sorted iteration over active vertices.
            for &apex in &active_verts {
                let Some(incident) = deg.get(&apex) else {
                    continue;
                };
                if incident.len() != 3 {
                    continue;
                }
                // Extract the base ring opposite `apex` in CCW order around apex.
                let mut f0 = faces[incident[0]];
                while f0[0] != apex {
                    f0 = [f0[1], f0[2], f0[0]];
                }
                let (u, v) = (f0[1], f0[2]);
                // Find the third vertex w opposite apex on edge (v, apex) -> face (apex, v, w)
                let Some(&f1_idx) = edge_map.get(&(apex, v)) else {
                    continue;
                };
                let mut f1 = faces[f1_idx];
                while f1[0] != apex {
                    f1 = [f1[1], f1[2], f1[0]];
                }
                let w = f1[2];
                if w == u || w == v || w == apex {
                    continue;
                }
                let pa = verts[apex as usize].position;
                let pu = verts[u as usize].position;
                let pv = verts[v as usize].position;
                let pw = verts[w as usize].position;
                // Outward-wound faces (apex, u, v), (apex, v, w), (apex, w, u) form a convex
                // corner iff apex lies on the outward side of (u, v, w) -> orient3d(u, v, w, apex) > 0.
                let det = orient3d_f64(pu, pv, pw, pa);
                if det <= options.min_orient3d {
                    continue;
                }
                let empty = active_verts.iter().all(|&q| {
                    q == apex
                        || q == u
                        || q == v
                        || q == w
                        || !point_in_positive_tet(
                            verts[q as usize].position,
                            pu,
                            pv,
                            pw,
                            pa,
                            options.min_orient3d,
                        )
                });
                if !empty {
                    continue;
                }
                tets.push([u, v, w, apex]);
                let mut remove = incident.clone();
                remove.sort_unstable();
                for &idx in remove.iter().rev() {
                    faces.swap_remove(idx);
                }
                toggle_cavity_face(&mut faces, [u, v, w]);
                clipped = true;
                break;
            }

            if clipped {
                continue;
            }

            // Otherwise clip a convex dihedral edge ear across all 3 edges of each face,
            // preferring ears that cancel >= 1 existing face (strictly shrinking the cavity).
            struct DihedralEar {
                fi: usize,
                fj: usize,
                tet: [u32; 4],
                new0: [u32; 3],
                new1: [u32; 3],
                score: u8,
            }
            let mut best_ear: Option<DihedralEar> = None;
            'ear_search: for fi in 0..faces.len() {
                let f0 = faces[fi];
                for [a, b, c] in [
                    [f0[0], f0[1], f0[2]],
                    [f0[1], f0[2], f0[0]],
                    [f0[2], f0[0], f0[1]],
                ] {
                    let Some(&fj) = edge_map.get(&(b, a)) else {
                        continue;
                    };
                    if fj == fi {
                        continue;
                    }
                    let f1 = faces[fj];
                    let d = if f1[0] != a && f1[0] != b {
                        f1[0]
                    } else if f1[1] != a && f1[1] != b {
                        f1[1]
                    } else {
                        f1[2]
                    };
                    if d == c {
                        continue;
                    }
                    let cancels_adc = has_oriented_face(&faces, [a, c, d]);
                    let cancels_bcd = has_oriented_face(&faces, [b, d, c]);
                    if (edge_map.contains_key(&(c, d)) && !cancels_bcd)
                        || (edge_map.contains_key(&(d, c)) && !cancels_adc)
                    {
                        continue;
                    }
                    // Prioritize ears that cancel existing faces, then ears that drop a
                    // degree-4 endpoint to degree-3 (guaranteeing vertex elimination next step).
                    let deg_a = deg.get(&a).map_or(16, Vec::len).min(16) as u8;
                    let deg_b = deg.get(&b).map_or(16, Vec::len).min(16) as u8;
                    let min_deg = deg_a.min(deg_b);
                    let score = (u8::from(cancels_adc) + u8::from(cancels_bcd)) * 32
                        + if min_deg <= 4 { 16 } else { 0 }
                        + (16 - min_deg);
                    if best_ear.as_ref().is_some_and(|b| b.score >= score) {
                        continue;
                    }
                    let pa = verts[a as usize].position;
                    let pb = verts[b as usize].position;
                    let pc = verts[c as usize].position;
                    let pd = verts[d as usize].position;
                    let det = orient3d_f64(pa, pb, pc, pd);
                    if det >= -options.min_orient3d {
                        continue;
                    }
                    let empty = active_verts.iter().all(|&q| {
                        q == a
                            || q == b
                            || q == c
                            || q == d
                            || !point_in_positive_tet(
                                verts[q as usize].position,
                                pa,
                                pc,
                                pb,
                                pd,
                                options.min_orient3d,
                            )
                    });
                    if !empty {
                        continue;
                    }
                    best_ear = Some(DihedralEar {
                        fi,
                        fj,
                        tet: [a, c, b, d],
                        new0: [a, d, c],
                        new1: [b, c, d],
                        score,
                    });
                    if score >= 64 {
                        break 'ear_search;
                    }
                }
            }
            if let Some(DihedralEar {
                fi,
                fj,
                tet,
                new0,
                new1,
                ..
            }) = best_ear
            {
                tets.push(tet);
                let (hi, lo) = if fi > fj { (fi, fj) } else { (fj, fi) };
                faces.swap_remove(hi);
                faces.swap_remove(lo);
                toggle_cavity_face(&mut faces, new0);
                toggle_cavity_face(&mut faces, new1);
                clipped = true;
            }

            if !clipped {
                bail!(
                    "could not finish conforming tetrahedralization ({} cavity faces remaining); \
                     for thin-walled shells pass paired outer/inner rings to build_paired_shell_volume",
                    faces.len()
                );
            }
        }

        // Close final 4-face tetrahedron directly without Steiner point!
        if faces.len() == 4 {
            let [a, b, c] = faces[0];
            let d = faces[1..]
                .iter()
                .flatten()
                .copied()
                .find(|&v| v != a && v != b && v != c)
                .ok_or_else(|| anyhow::anyhow!("degenerate 4-face closing cavity"))?;
            let pa = verts[a as usize].position;
            let pb = verts[b as usize].position;
            let pc = verts[c as usize].position;
            let pd = verts[d as usize].position;
            let det = orient3d_f64(pa, pb, pc, pd);
            if det > options.min_orient3d {
                tets.push([a, b, c, d]);
            } else if det < -options.min_orient3d {
                tets.push([a, c, b, d]);
            }
            // If |det| <= min_orient3d, the remaining 4 faces form a zero-volume coplanar sliver.
        }
    }

    let volume = TetraVolume::new(extra_positions, tets);
    volume.validate(verts)?;
    let mut min_vol = f64::INFINITY;
    let mut total_vol = 0.0f64;
    for &tet in &volume.tetrahedra {
        let p0 = volume.position(verts, tet[0]).unwrap_or([0.0; 3]);
        let p1 = volume.position(verts, tet[1]).unwrap_or([0.0; 3]);
        let p2 = volume.position(verts, tet[2]).unwrap_or([0.0; 3]);
        let p3 = volume.position(verts, tet[3]).unwrap_or([0.0; 3]);
        let vol = orient3d_f64(p0, p1, p2, p3) / 6.0;
        min_vol = min_vol.min(vol);
        total_vol += vol;
    }
    let report = VolumeBuildReport {
        tetrahedra: volume.tetrahedra.len(),
        extra_vertices: volume.extra_positions.len(),
        min_volume: min_vol,
        total_volume: total_vol,
    };
    Ok((volume, report))
}

#[inline]
pub fn same_oriented_face(f: [u32; 3], target: [u32; 3]) -> bool {
    f == target || f == [target[1], target[2], target[0]] || f == [target[2], target[0], target[1]]
}

#[inline]
pub fn has_oriented_face(faces: &[[u32; 3]], target: [u32; 3]) -> bool {
    faces.iter().any(|&f| same_oriented_face(f, target))
}

/// Insert `face` into the closed cavity boundary, or cancel it if the opposite orientation
/// already exists (strictly shrinking the cavity when an ear shares 3 or 4 boundary faces).
pub fn toggle_cavity_face(faces: &mut Vec<[u32; 3]>, face: [u32; 3]) {
    let opp = [face[0], face[2], face[1]];
    if let Some(pos) = faces.iter().position(|&f| same_oriented_face(f, opp)) {
        faces.swap_remove(pos);
    } else {
        faces.push(face);
    }
}
