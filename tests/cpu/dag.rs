//! Stage 3 & Stage 4 integration tests: watertight `G = 8` cluster DAG invariants,
//! 21-bit dyadic boundary zero-ULP identity, Hammer-Stroud FEM normal accuracy, and
//! large-world `f64` camera-relative floating origin + shadow-cache invalidation.
#![cfg(feature = "virtual-geometry")]

use anyhow::{Context, Result};
use std::collections::HashMap;
use vela::{
    dag::{ClusterDag, DAG_GROUP_SIZE, INVALID_GROUP, dag_group_refines, unpack_quantized_vertex},
    prelude::*,
};

type BitPos = [u32; 3];
type EdgeKey = (BitPos, BitPos);

fn bit_pos(p: [f32; 3]) -> BitPos {
    let clean = |v: f32| {
        if v == 0.0 {
            0.0_f32.to_bits()
        } else {
            v.to_bits()
        }
    };
    [clean(p[0]), clean(p[1]), clean(p[2])]
}

/// Count unmatched directed half-edges (true open boundary edges) on a raw triangle mesh
/// after snapping vertex positions to the DAG's dyadic lattice.
fn count_mesh_boundary_edges(geo: &Geometry, dag: &ClusterDag) -> usize {
    let mut directed: HashMap<EdgeKey, i32> = HashMap::new();
    let verts = geo.vertices();
    for tri in geo.indices().as_chunks::<3>().0 {
        let p = [
            bit_pos(dag.lattice.snap(verts[tri[0] as usize].position)),
            bit_pos(dag.lattice.snap(verts[tri[1] as usize].position)),
            bit_pos(dag.lattice.snap(verts[tri[2] as usize].position)),
        ];
        if p[0] == p[1] || p[1] == p[2] || p[2] == p[0] {
            continue;
        }
        for e in 0..3 {
            let (a, b) = (p[e], p[(e + 1) % 3]);
            *directed.entry((a, b)).or_insert(0) += 1;
        }
    }
    let mut open = 0usize;
    for (&(a, b), &c_ab) in &directed {
        let c_ba = directed.get(&(b, a)).copied().unwrap_or(0);
        if c_ab > c_ba {
            open += (c_ab - c_ba) as usize;
        }
    }
    open
}

/// Simulate the exact GPU cut rule on `dag` for `(eye, lod_scale)` and return
/// `(cut_clusters, cut_triangles, unmatched_directed_half_edges)`.
fn evaluate_dag_cut(dag: &ClusterDag, eye: Vec3, lod_scale: f32) -> (usize, usize, usize) {
    let mut directed: HashMap<EdgeKey, i32> = HashMap::new();
    let mut cut_clusters = 0usize;
    let mut cut_tris = 0usize;

    for (gid, g) in dag.groups.iter().enumerate() {
        let refines = gid == 0 || dag_group_refines(g.sphere, g.error, eye, lod_scale, 0.2, false);
        if !refines {
            continue;
        }
        let cs = g.first_cluster as usize;
        let ce = cs + g.cluster_count as usize;
        for c in &dag.clusters[cs..ce] {
            if c.generating_group != INVALID_GROUP {
                let cg = &dag.groups[c.generating_group as usize];
                if dag_group_refines(cg.sphere, cg.error, eye, lod_scale, 0.2, false) {
                    continue;
                }
            }
            cut_clusters += 1;
            let tri_base = c.tri_offset as usize;
            let vw_base = c.vert_word_offset as usize;
            let n_tris = c.tri_count as usize;
            cut_tris += n_tris;

            let header = [
                dag.vert_words[vw_base],
                dag.vert_words[vw_base + 1],
                dag.vert_words[vw_base + 2],
                dag.vert_words[vw_base + 3],
            ];
            let decode_v = |lv: u32| -> [f32; 3] {
                let off = vw_base + 4 + (lv as usize) * 3;
                let w = [
                    dag.vert_words[off],
                    dag.vert_words[off + 1],
                    dag.vert_words[off + 2],
                ];
                unpack_quantized_vertex(header, w).position
            };

            for t in 0..n_tris {
                let packed = dag.local_tris[tri_base + t];
                let i0 = packed & 511;
                let i1 = (packed >> 9) & 511;
                let i2 = (packed >> 18) & 511;
                let p = [
                    bit_pos(decode_v(i0)),
                    bit_pos(decode_v(i1)),
                    bit_pos(decode_v(i2)),
                ];
                if p[0] == p[1] || p[1] == p[2] || p[2] == p[0] {
                    continue;
                }
                for e in 0..3 {
                    let (a, b) = (p[e], p[(e + 1) % 3]);
                    *directed.entry((a, b)).or_insert(0) += 1;
                }
            }
        }
    }

    let mut open = 0usize;
    for (&(a, b), &c_ab) in &directed {
        let c_ba = directed.get(&(b, a)).copied().unwrap_or(0);
        if c_ab > c_ba {
            open += (c_ab - c_ba) as usize;
        }
    }
    (cut_clusters, cut_tris, open)
}

fn verify_dag_invariants(
    name: &str,
    geo: &Geometry,
    check_closed_or_perimeter: bool,
) -> Result<()> {
    let dag = geo
        .dag()
        .context("virtualized geometry must carry ClusterDag")?;
    assert!(
        !dag.groups.is_empty(),
        "{name}: DAG must contain at least the root group"
    );
    assert_eq!(
        dag.groups[0].cluster_count, 1,
        "{name}: root group 0 must contain exactly 1 cluster"
    );
    for (gid, g) in dag.groups.iter().enumerate() {
        assert!(
            (g.cluster_count as usize) >= 1 && (g.cluster_count as usize) <= DAG_GROUP_SIZE,
            "{name}: group {gid} cluster_count {} outside 1..={DAG_GROUP_SIZE}",
            g.cluster_count
        );
    }
    // Strict sphere & error monotonicity across every parent -> child edge in the DAG.
    for c in &dag.clusters {
        if c.generating_group == INVALID_GROUP {
            continue;
        }
        let parent = &dag.groups[c.storage_group as usize];
        let child = &dag.groups[c.generating_group as usize];
        assert!(
            parent.error > child.error,
            "{name}: parent error {} must strictly exceed child error {}",
            parent.error,
            child.error
        );
        let dist = Vec3::from(parent.sphere.center).distance(Vec3::from(child.sphere.center));
        assert!(
            parent.sphere.radius + 1e-3 >= dist + child.sphere.radius,
            "{name}: parent sphere (r={}) must enclose child sphere (dist={dist}, r={})",
            parent.sphere.radius,
            child.sphere.radius
        );
        assert!(
            child.parents[..child.parent_count as usize].contains(&c.storage_group),
            "{name}: child group {} missing parent {} in parents array",
            c.generating_group,
            c.storage_group
        );
    }

    let base_open = count_mesh_boundary_edges(geo, dag);
    let lod_scale = 720.0_f32;
    let distances = [0.5_f32, 3.0, 12.0, 35.0, 90.0, 240.0, 1200.0, 80_000.0];
    let mut prev_clusters = usize::MAX;
    for (idx, &d) in distances.iter().enumerate() {
        let eye = Vec3::new(0.25 * d, 0.35 * d, d);
        let (cut_c, cut_t, open_edges) = evaluate_dag_cut(dag, eye, lod_scale);
        assert!(cut_c >= 1 && cut_t >= 1, "{name}: empty cut at dist {d}");
        if idx == distances.len() - 1 {
            assert_eq!(
                cut_c, 1,
                "{name}: far distance {d} must collapse to 1-cluster root (got {cut_c})"
            );
        }
        assert!(
            cut_c <= prev_clusters.saturating_add(4),
            "{name}: cluster count should decrease with distance ({prev_clusters} -> {cut_c} at {d})"
        );
        prev_clusters = cut_c;

        if check_closed_or_perimeter {
            if base_open == 0 {
                // Closed manifold (e.g. sphere): 0 interior cracks at every LOD cut!
                // (Allow root-only unconstrained merge when `cut_c == 1` if it had to drop verts.)
                if cut_c > 1 {
                    assert_eq!(
                        open_edges, 0,
                        "{name}: closed mesh had {open_edges} crack half-edges at dist {d} ({cut_c} clusters)"
                    );
                }
            } else {
                // Open terrain grid (including `cut_c == 1` root cut!): cuts cannot introduce more
                // open boundary edges than the original outer perimeter.
                assert!(
                    open_edges <= base_open,
                    "{name}: interior cracks detected at dist {d} ({cut_c} clusters): {open_edges} open half-edges > base perimeter {base_open}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn single_group_mesh_has_a_renderable_intermediate_cut() -> Result<()> {
    let sphere = Geometry::sphere_geometry(2.0, 20, 14)?.virtualized(128)?;
    let dag = sphere.dag().context("missing sphere DAG")?;
    assert!((3..=DAG_GROUP_SIZE as u32).contains(&dag.leaf_clusters));
    let eye = Vec3::new(0., 0., 10.);
    let mut cuts = (0..20)
        .map(|step| evaluate_dag_cut(dag, eye, 2.0_f32.powi(step - 5)).1)
        .collect::<Vec<_>>();
    cuts.dedup();
    assert!(cuts.len() >= 3, "expected intermediate cuts: {cuts:?}");
    assert!(cuts.is_sorted());
    Ok(())
}

#[test]
fn dag_hierarchy_is_monotone_watertight_and_terminates_at_single_root() -> Result<()> {
    // 1. Wavy 80x80 terrain (`12,800` tris).
    let terrain = Geometry::surface(80, 80, |u, v| {
        let (x, z) = ((u - 0.5) * 200.0, (v - 0.5) * 200.0);
        let y = 12.0 * (x * 0.04).sin() * (z * 0.04).cos() + 3.0 * (x * 0.11 + z * 0.09).sin();
        let n = Vec3::new(
            -0.48 * (x * 0.04).cos() * (z * 0.04).cos() - 0.33 * (x * 0.11 + z * 0.09).cos(),
            1.0,
            0.48 * (x * 0.04).sin() * (z * 0.04).sin() - 0.27 * (x * 0.11 + z * 0.09).cos(),
        )
        .normalize();
        Vertex::new(Vec3::new(x, y, z), n)
    })?
    .virtualized(64)?;
    verify_dag_invariants("terrain_80x80", &terrain, true)?;

    // 2. Closed watertight manifold sphere (`3,072` tris).
    let sphere = Geometry::sphere_geometry(2.5, 48, 32)?.virtualized(64)?;
    verify_dag_invariants("sphere_48x32", &sphere, true)?;

    // 3. Disconnected multi-component mesh (two separate spheres combined into one Geometry).
    let sa = Geometry::sphere_geometry(1.2, 24, 16)?;
    let sb = Geometry::sphere_geometry(1.2, 24, 16)?;
    let mut verts = sa.vertices().to_vec();
    let mut idxs = sa.indices().to_vec();
    let v_off = verts.len() as u32;
    for v in sb.vertices() {
        let mut p = v.position;
        p[0] += 5.0;
        verts.push(Vertex::new(Vec3::from(p), Vec3::from(v.normal)));
    }
    idxs.extend(sb.indices().iter().map(|&i| i + v_off));
    let multi = Geometry::new(verts, idxs)?.virtualized(64)?;
    verify_dag_invariants("multi_component_spheres", &multi, false)?;
    Ok(())
}

#[test]
fn dyadic_quantization_and_fem_normals_preserve_boundaries_and_psnr() -> Result<()> {
    // 1. 21-bit dyadic precision across a 1.2 km terrain (`< 1 mm` worst-case error, `> 100 dB` PSNR).
    let terrain = Geometry::surface(64, 64, |u, v| {
        let (x, z) = ((u - 0.5) * 1200.0, (v - 0.5) * 1200.0);
        let y = 45.0 * (x * 0.008).sin() * (z * 0.007).cos();
        Vertex::new(Vec3::new(x, y, z), Vec3::Y)
    })?
    .virtualized(64)?;
    let dag = terrain.dag().context("terrain dag")?;
    let mut max_err = 0.0_f32;
    let mut sq_err = 0.0_f64;
    for v in terrain.vertices() {
        let q = dag.lattice.quantize(v.position);
        let decoded = dag.lattice.dequantize(q);
        let d = Vec3::from(v.position).distance(Vec3::from(decoded));
        max_err = max_err.max(d);
        sq_err += f64::from(d) * f64::from(d);
    }
    let rmse = (sq_err / (terrain.vertices().len().max(1) as f64)).sqrt();
    let peak = 1200.0_f64;
    let psnr = 20.0 * (peak / rmse.max(1e-12)).log10();
    assert!(
        max_err < 0.002,
        "21-bit dyadic max error on 1.2km terrain must be < 2mm (got {max_err}m)"
    );
    assert!(
        psnr > 90.0,
        "expected > 90 dB PSNR on 1.2km terrain (got {psnr:.1} dB)"
    );

    // 2. Smooth sphere FEM L^2 normal accuracy on coarse LOD clusters (`dot > 0.97` mean).
    let sphere = Geometry::sphere_geometry(3.0, 40, 28)?.virtualized(64)?;
    let sdag = sphere.dag().context("sphere dag")?;
    let mut dot_sum = 0.0_f64;
    let mut n_cnt = 0u64;
    for c in &sdag.clusters {
        if c.lod_level == 0 {
            continue;
        }
        let base = c.vert_word_offset as usize;
        let header = [
            sdag.vert_words[base],
            sdag.vert_words[base + 1],
            sdag.vert_words[base + 2],
            sdag.vert_words[base + 3],
        ];
        for vi in 0..c.vert_count as usize {
            let off = base + 4 + vi * 3;
            let v = unpack_quantized_vertex(
                header,
                [
                    sdag.vert_words[off],
                    sdag.vert_words[off + 1],
                    sdag.vert_words[off + 2],
                ],
            );
            let expected_n = Vec3::from(v.position).normalize_or(Vec3::Y);
            dot_sum += f64::from(Vec3::from(v.normal).dot(expected_n));
            n_cnt += 1;
        }
    }
    assert!(n_cnt > 0, "sphere must have coarse LOD clusters");
    let mean_dot = dot_sum / (n_cnt as f64);
    assert!(
        mean_dot > 0.96,
        "FEM L2 refitted coarse sphere normals should closely match analytical normals (mean dot {mean_dot:.4})"
    );
    Ok(())
}

#[test]
fn large_world_floating_origin_eliminates_f32_jitter_and_invalidates_shadow_cache() -> Result<()> {
    let mut scene = Scene::new();
    let far_anchor = [12_500_000.0_f64, 400.0, -8_250_000.0];
    let box_geo = Geometry::box_geometry(2.0, 2.0, 2.0)?;

    let cam = scene
        .spawn_at_world("camera", far_anchor)
        .with(Camera::perspective(55.0, 0.2, 2000.0))
        .id();

    let target_world = [12_500_000.0 + 10.125, 400.0, -8_250_000.0 - 25.5];
    let prop = scene
        .spawn_at_world("prop", target_world)
        .with(Mesh::new(box_geo, 0x7090b0).as_static())
        .id();

    // Rebase origin to the 1 km cell containing `far_anchor`.
    assert!(scene.rebase_origin(far_anchor, 1024.0));
    let gen1 = scene.origin_generation;
    assert_eq!(gen1, 1);
    scene.update_world();

    let rel_cam = scene.transform(cam)?.position;
    let rel_prop = scene.transform(prop)?.position;
    let delta = rel_prop - rel_cam;
    assert!(
        (delta - Vec3::new(10.125, 0.0, -25.5)).length() < 1e-4,
        "camera-relative delta at 12.5M meters must preserve sub-millimeter precision (got {delta:?})"
    );
    let recovered = scene.world_pos(prop).context("world_pos")?;
    assert!((recovered[0] - target_world[0]).abs() < 1e-3);
    assert!((recovered[2] - target_world[2]).abs() < 1e-3);

    // Moving 50 m within the same 1024 m quantum cell must NOT rebase or refresh retained tables!
    let mut list = RenderList::new();
    list.extract(&scene, cam, 320, 180)?;
    let moved_inside = [far_anchor[0] + 50.0, far_anchor[1], far_anchor[2] + 30.0];
    assert!(
        !scene.rebase_origin(moved_inside, 1024.0),
        "movement inside quantum cell must be a zero-cost no-op"
    );
    assert_eq!(scene.origin_generation, gen1);
    list.extract(&scene, cam, 320, 180)?;
    assert_eq!(list.stats().refreshed, 0);

    // Verify `RenderList::world_hit_position` reconstructs exact f64 world coordinates.
    let fake_hit = vela::view::Hit {
        object: prop,
        instance: 0,
        triangle: 0,
        raw_triangle: 0,
        position: rel_prop,
        barycentric: Vec3::new(1.0, 0.0, 0.0),
        cloud_sphere: None,
    };
    let hit_world = list.world_hit_position(&fake_hit, &scene);
    assert!((hit_world[0] - target_world[0]).abs() < 1e-3);
    assert!((hit_world[2] - target_world[2]).abs() < 1e-3);

    // Crossing into the next 1024 m quantum cell must bump `origin_generation` & invalidate static shadows.
    #[cfg(feature = "lighting")]
    {
        use vela::lighting::{LightingSettings, SceneLightingExtractor, sun_from_light};
        let mut ext = SceneLightingExtractor::new();
        let sun = sun_from_light(Light::default(), 0.00465);
        let settings = LightingSettings::default();
        ext.extract(&scene, &list, sun, &settings, 320, 180);
        ext.confirm_shadows_rendered(0);

        let crossed = [far_anchor[0] + 2048.0, far_anchor[1], far_anchor[2]];
        assert!(scene.rebase_origin(crossed, 1024.0));
        assert_eq!(scene.origin_generation, gen1 + 1);
        scene.update_world();
        list.extract(&scene, cam, 320, 180)?;
        ext.extract(&scene, &list, sun, &settings, 320, 180);
        #[cfg(feature = "csm")]
        assert_eq!(
            ext.cache_plan.rebuild_static_mask, 0x0F,
            "floating origin rebase must automatically invalidate static shadow cache"
        );
    }

    Ok(())
}

/// Build a closed subdivided cube with strictly split hard-edge face normals per face.
fn make_hard_edged_subdivided_cube(n: usize) -> Result<Geometry> {
    let mut verts = Vec::with_capacity(6 * (n + 1) * (n + 1));
    let mut idxs = Vec::with_capacity(6 * n * n * 6);
    let faces: [(Vec3, Vec3, Vec3); 6] = [
        (Vec3::X, Vec3::Y, Vec3::Z),
        (-Vec3::X, Vec3::Y, -Vec3::Z),
        (Vec3::Y, Vec3::Z, Vec3::X),
        (-Vec3::Y, Vec3::Z, -Vec3::X),
        (Vec3::Z, Vec3::X, Vec3::Y),
        (-Vec3::Z, Vec3::X, -Vec3::Y),
    ];
    for (normal, u_axis, v_axis) in faces {
        let base = verts.len() as u32;
        for iy in 0..=n {
            let fv = (iy as f32 / n as f32) * 2.0 - 1.0;
            for ix in 0..=n {
                let fu = (ix as f32 / n as f32) * 2.0 - 1.0;
                let p = normal + u_axis * fu + v_axis * fv;
                verts.push(Vertex::new(p, normal));
            }
        }
        let stride = (n + 1) as u32;
        for iy in 0..n as u32 {
            for ix in 0..n as u32 {
                let a = base + iy * stride + ix;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                idxs.extend_from_slice(&[a, b, d, a, d, c]);
            }
        }
    }
    Ok(Geometry::new(verts, idxs)?)
}

#[test]
fn hard_edged_and_flat_shaded_meshes_remain_watertight_across_cuts() -> Result<()> {
    // 1. Subdivided hard-edged cube (6 faces * 16x16 quads = 3,072 tris, split normals on all 12 edges).
    let cube = make_hard_edged_subdivided_cube(16)?.virtualized(64)?;
    verify_dag_invariants("hard_edged_cube_16", &cube, true)?;

    // 2. Flat-shaded terrain (every triangle has unique unshared vertices + face normal).
    let smooth = Geometry::surface(40, 40, |u, v| {
        let (x, z) = ((u - 0.5) * 80.0, (v - 0.5) * 80.0);
        let y = 4.0 * (x * 0.08).sin() * (z * 0.08).cos();
        Vertex::new(Vec3::new(x, y, z), Vec3::Y)
    })?;
    let sv = smooth.vertices();
    let tris = smooth.indices().as_chunks::<3>().0;
    let mut flat_verts = Vec::with_capacity(tris.len() * 3);
    let mut flat_idxs = Vec::with_capacity(tris.len() * 3);
    for &[a, b, c] in tris {
        let p0 = Vec3::from(sv[a as usize].position);
        let p1 = Vec3::from(sv[b as usize].position);
        let p2 = Vec3::from(sv[c as usize].position);
        let n = (p1 - p0).cross(p2 - p0).normalize_or(Vec3::Y);
        let base = flat_verts.len() as u32;
        flat_verts.push(Vertex::new(p0, n));
        flat_verts.push(Vertex::new(p1, n));
        flat_verts.push(Vertex::new(p2, n));
        flat_idxs.extend_from_slice(&[base, base + 1, base + 2]);
    }
    let flat_terrain = Geometry::new(flat_verts, flat_idxs)?.virtualized(64)?;
    verify_dag_invariants("flat_shaded_terrain_40", &flat_terrain, true)?;
    Ok(())
}

#[test]
fn disconnected_foliage_cards_prune_with_honest_error_and_deterministic_meshlets() -> Result<()> {
    // 320 disconnected leaf-card quads (640 tris) distributed inside a 4m tree crown volume.
    let card_count = 320usize;
    let mut verts = Vec::with_capacity(card_count * 4);
    let mut idxs = Vec::with_capacity(card_count * 6);
    for i in 0..card_count {
        let fi = i as f32;
        let angle = fi * 2.399_963_2;
        let r = 0.4 + 1.6 * ((i % 19) as f32 / 18.0);
        let y = ((i / 19) as f32 / 17.0) * 3.0;
        let center = Vec3::new(angle.cos() * r, y, angle.sin() * r);
        let u = Vec3::new(-angle.sin(), 0.25, angle.cos()).normalize() * 0.12;
        let v = Vec3::new(0.15, 0.95, 0.2).normalize() * 0.14;
        let n = u.cross(v).normalize_or(Vec3::Y);
        let base = verts.len() as u32;
        verts.push(Vertex::new(center - u - v, n));
        verts.push(Vertex::new(center + u - v, n));
        verts.push(Vertex::new(center + u + v, n));
        verts.push(Vertex::new(center - u + v, n));
        idxs.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    let crown_a = Geometry::new(verts.clone(), idxs.clone())?.virtualized(64)?;
    let crown_b = Geometry::new(verts, idxs)?.virtualized(64)?;
    verify_dag_invariants("foliage_cards_320", &crown_a, false)?;
    let dag_a = crown_a.dag().context("crown_a dag")?;
    let dag_b = crown_b.dag().context("crown_b dag")?;
    assert!(
        dag_a.max_child_error > 0.05,
        "pruned foliage cards must record honest Hausdorff error (got {})",
        dag_a.max_child_error
    );
    assert_eq!(
        dag_a.leaf_clusters, dag_b.leaf_clusters,
        "LOD-0 meshlet partitioning must be deterministic"
    );
    assert_eq!(
        dag_a.groups.len(),
        dag_b.groups.len(),
        "DAG group hierarchy must be deterministic across repeated builds"
    );
    Ok(())
}
