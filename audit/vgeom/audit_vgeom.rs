//! Audit PoCs: virtual geometry CPU build (clusters, simplification, DAG), ported from agent/audit-vg-build to 25465df.
//!
//! Run one PoC:
//!   cargo test --release -j 6 --test audit_vgeom -- --nocapture --test-threads=1 <name>
//! Each test prints its numbers; none asserts, so the run always completes.

#[path = "common.rs"]
mod common;

use anyhow::{Context, Result};
use common::*;
use std::{collections::HashSet, time::Instant};
use vela::{
    dag::{
        self, DAG_GROUP_SIZE, DagBuildConfig, DyadicLattice, INVALID_GROUP, LevelSimplifyInputs,
        MeshletRaw,
    },
    prelude::*,
    simd::BoundingSphere,
};

#[global_allocator]
static GA: Counting = Counting;

const CLUSTER: u32 = vela::clusters::CLUSTER_TRIANGLES;

fn meshes() -> Result<Vec<(String, Geometry)>> {
    let mut v: Vec<(String, Geometry)> = Vec::with_capacity(12);
    v.push(("garden_ground(0,0) 56x56".into(), garden_ground(0., 0.)?));
    v.push((
        "garden_ground(12,12) 56x56".into(),
        garden_ground(12., 12.)?,
    ));
    v.push(("garden_outcrop(seed 0) 40x40".into(), outcrop(0.0)?));
    v.push(("garden_outcrop(seed 41.1) 40x40".into(), outcrop(41.1)?));
    v.push(("terrain 300x300".into(), terrain(300)?));
    v.push((
        "sphere r2.5 48x32".into(),
        Geometry::sphere_geometry(2.5, 48, 32)?,
    ));
    v.push((
        "flat-shaded outcrop(seed 0)".into(),
        unweld_flat(&outcrop(0.0)?)?,
    ));
    v.push((
        "flat-shaded sphere 32x24".into(),
        unweld_flat(&Geometry::sphere_geometry(1.0, 32, 24)?)?,
    ));
    v.push(("hard-edged box 24x24/face".into(), hard_box(24)?));
    v.push(("cards 64x64".into(), cards(64)?));
    Ok(v)
}

fn sphere_excess(outer: BoundingSphere, inner: BoundingSphere) -> f64 {
    let d = (0..3)
        .map(|k| f64::from(outer.center[k]) - f64::from(inner.center[k]))
        .map(|x| x * x)
        .sum::<f64>()
        .sqrt();
    d + f64::from(inner.radius) - f64::from(outer.radius)
}
fn point_excess(s: BoundingSphere, p: Vec3) -> f64 {
    let d = (0..3)
        .map(|k| f64::from(s.center[k]) - f64::from(p.to_array()[k]))
        .map(|x| x * x)
        .sum::<f64>()
        .sqrt();
    d - f64::from(s.radius)
}

/// A. Structural DAG invariants the GPU cut relies on.
#[test]
fn a_dag_invariants() -> Result<()> {
    for (name, geo) in meshes()? {
        let t0 = Instant::now();
        let vg = geo.virtualized(CLUSTER)?;
        let build_ms = t0.elapsed().as_secs_f64() * 1e3;
        let dag = vg.dag().context("dag")?;
        let ng = dag.groups.len();
        let mut outputs: Vec<Vec<usize>> = vec![Vec::new(); ng];
        for (ci, c) in dag.clusters.iter().enumerate() {
            if c.generating_group != INVALID_GROUP {
                outputs[c.generating_group as usize].push(ci);
            }
        }
        let (mut err_viol, mut sph_viol, mut sph_max) = (0usize, 0usize, 0.0_f64);
        let (mut par_trunc, mut par_max, mut par_missing) = (0usize, 0usize, 0usize);
        let mut no_outputs = 0usize;
        for (g, outs) in outputs.iter().enumerate() {
            if g == 0 {
                continue;
            }
            if outs.is_empty() {
                no_outputs += 1;
            }
            let mut ps: Vec<u32> = outs
                .iter()
                .map(|&ci| dag.clusters[ci].storage_group)
                .collect();
            ps.sort_unstable();
            ps.dedup();
            par_max = par_max.max(ps.len());
            if ps.len() > 16 {
                par_trunc += 1;
            }
            let gg = &dag.groups[g];
            for &p in &ps {
                if !gg.parents[..gg.parent_count as usize].contains(&p) {
                    par_missing += 1;
                }
                let pg = &dag.groups[p as usize];
                if pg.error.partial_cmp(&gg.error) != Some(std::cmp::Ordering::Greater) {
                    err_viol += 1;
                }
                let ex = sphere_excess(pg.sphere, gg.sphere);
                if ex > 0.0 {
                    sph_viol += 1;
                    sph_max = sph_max.max(ex / f64::from(pg.sphere.radius));
                }
            }
        }
        // Root shortcut + tiles.
        let mut root_ex = 0.0_f64;
        let mut mce_viol = 0usize;
        for (g, gg) in dag.groups.iter().enumerate().skip(1) {
            root_ex = root_ex.max(sphere_excess(dag.groups[0].sphere, gg.sphere));
            if gg.error > dag.max_child_error {
                mce_viol += 1;
            }
            let _ = g;
        }
        let (mut tile_sph, mut tile_err) = (0usize, 0usize);
        for t in &dag.tiles {
            for g in &dag.groups[t.group_start as usize..(t.group_start + t.group_count) as usize] {
                if sphere_excess(t.sphere, g.sphere) > 0.0 {
                    tile_sph += 1;
                }
                if g.error > t.max_group_error {
                    tile_err += 1;
                }
            }
        }
        // Vertex containment.
        let (mut cvert, mut cvert_max, mut gvert, mut gvert_max) =
            (0usize, 0.0_f64, 0usize, 0.0_f64);
        let mut box_out = 0usize;
        for c in &dag.clusters {
            let tris = decode_cluster(dag, c);
            let g = &dag.groups[c.storage_group as usize];
            let lo = Vec3::from(c.center) - Vec3::from(c.half);
            let hi = Vec3::from(c.center) + Vec3::from(c.half);
            for t in &tris {
                for &p in t {
                    let e = point_excess(c.sphere, p);
                    if e > 0.0 {
                        cvert += 1;
                        cvert_max = cvert_max.max(e / f64::from(c.sphere.radius.max(1e-30)));
                    }
                    let e = point_excess(g.sphere, p);
                    if e > 0.0 {
                        gvert += 1;
                        gvert_max = gvert_max.max(e);
                    }
                    if p.cmplt(lo).any() || p.cmpgt(hi).any() {
                        box_out += 1;
                    }
                }
            }
        }
        // Group sizes, levels, fill.
        let mut size_hist = [0usize; 17];
        for g in &dag.groups {
            size_hist[(g.cluster_count as usize).min(16)] += 1;
        }
        let max_lod = dag.max_lod as usize;
        let mut lvl = vec![(0usize, 0usize, 0usize, 0usize, 0usize); max_lod + 1];
        for c in &dag.clusters {
            let l = &mut lvl[c.lod_level as usize];
            l.0 += 1;
            l.1 += c.tri_count as usize;
            l.2 += c.vert_count as usize;
            if (c.tri_count as u32) < CLUSTER / 2 {
                l.3 += 1;
            }
        }
        for g in &dag.groups {
            lvl[g.lod_level as usize].4 += 1;
        }
        println!(
            "\n== {name}: {} tris, build {build_ms:.1} ms, {} groups, {} clusters, {} levels, root clusters {}",
            dag.leaf_triangles,
            ng,
            dag.clusters.len(),
            max_lod + 1,
            dag.groups[0].cluster_count
        );
        println!(
            "  monotone: parent.error<=child.error {err_viol}; parent sphere !⊇ child {sph_viol} (max excess {sph_max:.2e} r); root sphere excess {root_ex:.3e}; error>max_child_error {mce_viol}"
        );
        println!(
            "  parents: max distinct {par_max}; groups >16 parents (truncated) {par_trunc}; missing parent links {par_missing}; non-root groups with 0 outputs {no_outputs}"
        );
        println!("  tiles: sphere !⊇ group {tile_sph}; tile err < group err {tile_err}");
        println!(
            "  verts outside cluster sphere {cvert} (max {cvert_max:.2e} r); outside group sphere {gvert} (max {gvert_max:.2e}); outside cluster box {box_out}"
        );
        let hist: Vec<String> = size_hist
            .iter()
            .enumerate()
            .filter(|(_, n)| **n > 0)
            .map(|(k, n)| format!("{k}:{n}"))
            .collect();
        println!("  group size histogram {}", hist.join(" "));
        for (l, (nc, nt, nv, small, ngp)) in lvl.iter().enumerate() {
            if *nc == 0 {
                continue;
            }
            println!(
                "  L{l}: groups {ngp:5} clusters {nc:6} tris {nt:8} tris/cluster {:6.1} verts/cluster {:6.1} clusters<{} tris {:5.1}%",
                *nt as f64 / *nc as f64,
                *nv as f64 / *nc as f64,
                CLUSTER / 2,
                100.0 * *small as f64 / *nc as f64
            );
        }
    }
    Ok(())
}

/// B. Crack / overlap sweep over GPU cuts.
#[test]
fn b_cut_cracks() -> Result<()> {
    for (name, geo) in meshes()? {
        let vg = geo.virtualized(CLUSTER)?;
        let dag = vg.dag().context("dag")?;
        let allowed = original_open_positions(&geo, dag);
        let b = geo.bounds();
        let r = b.half_size.length();
        let dirs = [
            Vec3::new(1.0, 0.4, 0.2),
            Vec3::new(-0.3, 0.6, 1.0),
            Vec3::new(0.2, 1.0, -0.4),
            Vec3::new(-1.0, 0.2, -0.7),
        ];
        let ks = [0.0, 0.05, 0.15, 0.4, 0.8, 1.5, 3.0, 6.0, 12.0, 30.0, 80.0];
        let lod_scale = 935.0_f32; // 1080 px / (2 tan 30°) for a 1 px error budget
        let (mut cuts, mut crack_cuts, mut max_crack, mut dup_cuts) = (0, 0, 0, 0);
        let mut worst: Option<(f32, usize, CutStats)> = None;
        let mut tri_range = (usize::MAX, 0usize);
        for d in dirs {
            for k in ks {
                let eye = b.center + d.normalize() * (k * r);
                let c = cut(dag, eye, lod_scale, 1e-3 * r);
                let s = cut_stats(dag, &c, &allowed);
                cuts += 1;
                tri_range = (tri_range.0.min(s.tris), tri_range.1.max(s.tris));
                if s.crack_half_edges > 0 {
                    crack_cuts += 1;
                    if s.crack_half_edges > max_crack {
                        max_crack = s.crack_half_edges;
                        worst = Some((k, s.clusters, s));
                    }
                }
                if s.dup_half_edges > 0 {
                    dup_cuts += 1;
                }
            }
        }
        // Every cluster of LOD 0 only (finest cut), must be crack-free by construction.
        let leaf: Vec<usize> = (0..dag.clusters.len())
            .filter(|&ci| dag.clusters[ci].generating_group == INVALID_GROUP)
            .collect();
        let ls = cut_stats(dag, &leaf, &allowed);
        println!(
            "== {name}: {cuts} cuts, tris {}..{}, cuts with cracks {crack_cuts} (max {max_crack} crack half-edges), cuts with duplicate half-edges {dup_cuts}; LOD0-only crack half-edges {}",
            tri_range.0, tri_range.1, ls.crack_half_edges
        );
        if let Some((k, nc, s)) = worst {
            println!("   worst cut at distance {k} R: {nc} clusters, {s:?}");
        }
    }
    Ok(())
}

/// C. Claimed group error vs measured Hausdorff distance between a group's member clusters
/// (what is drawn while it refines) and the coarse clusters it generated (what replaces them).
#[test]
fn c_error_honesty() -> Result<()> {
    for (name, geo) in meshes()? {
        let vg = geo.virtualized(CLUSTER)?;
        let dag = vg.dag().context("dag")?;
        let ng = dag.groups.len();
        let mut outputs: Vec<Vec<usize>> = vec![Vec::new(); ng];
        for (ci, c) in dag.clusters.iter().enumerate() {
            if c.generating_group != INVALID_GROUP {
                outputs[c.generating_group as usize].push(ci);
            }
        }
        let step = (ng / 400).max(1);
        let (mut r_mo, mut r_om, mut r_loc) = (Vec::new(), Vec::new(), Vec::new());
        let mut over1 = 0usize;
        let mut over2 = 0usize;
        let mut worst = (0.0_f64, 0usize, 0.0_f32, 0.0_f32, 0.0_f32);
        for g in (1..ng).step_by(step) {
            let gg = &dag.groups[g];
            if outputs[g].is_empty() {
                continue;
            }
            let cs = gg.first_cluster as usize;
            let mut m = Vec::with_capacity(1024);
            let mut child_err = 0.0_f32;
            for c in &dag.clusters[cs..cs + gg.cluster_count as usize] {
                m.extend(decode_cluster(dag, c));
                if c.generating_group != INVALID_GROUP {
                    child_err = child_err.max(dag.groups[c.generating_group as usize].error);
                }
            }
            let mut o = Vec::with_capacity(512);
            for &ci in &outputs[g] {
                o.extend(decode_cluster(dag, &dag.clusters[ci]));
            }
            let h_mo = one_sided_hausdorff(&m, &o);
            let h_om = one_sided_hausdorff(&o, &m);
            let h = h_mo.max(h_om);
            let ratio = f64::from(h) / f64::from(gg.error);
            r_mo.push(f64::from(h_mo) / f64::from(gg.error));
            r_om.push(f64::from(h_om) / f64::from(gg.error));
            let local = (gg.error - child_err * 1.02).max(1e-30);
            r_loc.push(f64::from(h) / f64::from(local));
            if ratio > 1.0 {
                over1 += 1;
            }
            if ratio > 2.0 {
                over2 += 1;
            }
            if ratio > worst.0 {
                worst = (ratio, g, h_mo, h_om, gg.error);
            }
        }
        let n = r_mo.len();
        println!(
            "== {name}: {n} groups sampled; H(members->outputs)/error median {:.2} p90 {:.2} max {:.2}; H(outputs->members)/error median {:.2} p90 {:.2} max {:.2}; H/local-error median {:.2} p90 {:.2}; groups with H>error {over1} ({:.1}%), H>2*error {over2}",
            pct(&mut r_mo, 0.5),
            pct(&mut r_mo, 0.9),
            pct(&mut r_mo, 1.0),
            pct(&mut r_om, 0.5),
            pct(&mut r_om, 0.9),
            pct(&mut r_om, 1.0),
            pct(&mut r_loc, 0.5),
            pct(&mut r_loc, 0.9),
            100.0 * over1 as f64 / n.max(1) as f64
        );
        println!(
            "   worst group {} (lod {}): H(m->o) {:.4e} H(o->m) {:.4e} claimed error {:.4e} ratio {:.2}",
            worst.1, dag.groups[worst.1].lod_level, worst.2, worst.3, worst.4, worst.0
        );
    }
    Ok(())
}

/// D. Scale invariance: the same mesh at scale s must give the same DAG and error/s.
#[test]
fn d_scale_invariance() -> Result<()> {
    for (label, base) in [
        ("garden_outcrop(seed 0)", outcrop(0.0)?),
        ("terrain 120x120", terrain(120)?),
    ] {
        println!("== {label}");
        for s in [1e-4_f32, 1e-3, 1e-2, 1.0, 1e2, 1e3] {
            let g = scaled(&base, s, Vec3::ZERO)?;
            let vg = g.virtualized(CLUSTER)?;
            let dag = vg.dag().context("dag")?;
            let mut lvl_tris = vec![0usize; dag.max_lod as usize + 1];
            for c in &dag.clusters {
                lvl_tris[c.lod_level as usize] += c.tri_count as usize;
            }
            let mut errs: Vec<f64> = dag
                .groups
                .iter()
                .skip(1)
                .map(|gr| f64::from(gr.error) / f64::from(s))
                .collect();
            // Equivalent views: eye and near plane scale with the mesh, so a scale-invariant
            // build must select the same triangle count.
            let b = g.bounds();
            let r = b.half_size.length();
            let mut cut_tris = Vec::with_capacity(3);
            for k in [0.5_f32, 2.0, 8.0] {
                let eye = b.center + Vec3::new(0.3, 0.8, 0.5).normalize() * (k * r);
                let c = cut(dag, eye, 935.0, 1e-3 * r);
                cut_tris.push(
                    c.iter()
                        .map(|&ci| dag.clusters[ci].tri_count as usize)
                        .sum::<usize>(),
                );
            }
            println!(
                "  s={s:>7}: groups {:5} levels {:2} tris/level {:?} error/s median {:.3e} max {:.3e}; cut tris at 0.5R/2R/8R {:?}",
                dag.groups.len(),
                dag.max_lod + 1,
                lvl_tris,
                pct(&mut errs, 0.5),
                pct(&mut errs, 1.0),
                cut_tris
            );
        }
    }
    Ok(())
}

#[derive(Default, Debug)]
struct LevelProf {
    level: usize,
    clusters_in: usize,
    tris_in: usize,
    groups: usize,
    tris_out: usize,
    clusters_out: usize,
    fallback: u8,
    stuck_groups: usize,
    locked_frac: f64,
    open_frac: f64,
    ms_weld: f64,
    ms_open: f64,
    ms_group: f64,
    ms_lock: f64,
    ms_simplify: f64,
    ms_assemble: f64,
}

/// Instrumented replica of `build_cluster_dag`'s level loop (same public calls, same order),
/// recording per-phase times, the monotonic-reduction fallback stage, and stuck groups.
fn profile_levels(geo: &Geometry, cfg: DagBuildConfig) -> (f64, Vec<LevelProf>, usize) {
    let bounds = geo.bounds();
    let lattice = DyadicLattice::from_bounds(bounds);
    let t = Instant::now();
    let (mut cur, _r, _f) = dag::build_lod0_meshlets(geo.vertices(), geo.indices(), bounds, cfg);
    let ms_lod0 = t.elapsed().as_secs_f64() * 1e3;
    let mut level_verts: Vec<Vertex> = geo.vertices().to_vec();
    let max_t = (cfg.max_triangles as usize).clamp(1, 128);
    let group_limit = (cfg.group_size as usize).clamp(2, DAG_GROUP_SIZE);
    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(8);
    let mut out = Vec::with_capacity(16);
    let mut level = 0usize;
    while cur.len() > 1 {
        let target_g = if level < 2 { group_limit.min(8) } else { group_limit };
        let mut p = LevelProf {
            level,
            clusters_in: cur.len(),
            tris_in: cur.iter().map(|c| c.tris.len()).sum(),
            ..Default::default()
        };
        let t = Instant::now();
        let (remap, canon) = dag::weld_positions(&level_verts, &lattice);
        let cc = dag::ClusterCanon::build(&cur, &remap);
        let degrees = cc.degrees(canon as usize);
        p.ms_weld = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let open = dag::detect_open_border_verts(&cur, &remap, &degrees);
        p.ms_open = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let groups = dag::group_level_clusters(&cur, &cc, &degrees, bounds, target_g);
        p.ms_group = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let locked = dag::lock_group_boundaries(&groups, &cc, canon as usize);
        p.ms_lock = t.elapsed().as_secs_f64() * 1e3;
        p.groups = groups.len();
        p.locked_frac = locked.iter().filter(|&&x| x).count() as f64 / f64::from(canon.max(1));
        p.open_frac = open.iter().filter(|&&x| x).count() as f64 / f64::from(canon.max(1));
        let is_final = groups.len() == 1 && cur.len() <= target_g;
        let inp = LevelSimplifyInputs {
            cur_clusters: &cur,
            level_verts: &level_verts,
            pos_remap: &remap,
            locked_canon: &locked,
            open_canon: &open,
            lattice: &lattice,
            cfg,
            workers,
            max_t,
            sheet: dag::SheetTally::of_mesh(geo.vertices(), geo.indices(), 8).axis(),
        };
        let t = Instant::now();
        let mut res = dag::simplify_level_groups(&groups, &inp, is_final, None);
        let mut next: usize = res.iter().map(|r| r.clusters.len()).sum();
        if !is_final && next >= cur.len() {
            p.fallback = 1;
            let agg = (max_t / 2).max(8);
            res = dag::simplify_level_groups(&groups, &inp, false, Some(agg));
            next = res.iter().map(|r| r.clusters.len()).sum();
            if next >= cur.len() {
                p.fallback = 2;
                res = dag::simplify_level_groups(&groups, &inp, true, Some(agg));
                next = res.iter().map(|r| r.clusters.len()).sum();
            }
        }
        p.ms_simplify = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        for (g, r) in groups.iter().zip(&res) {
            let tin: usize = g.iter().map(|&ci| cur[ci].tris.len()).sum();
            let tout: usize = r.clusters.iter().map(|c| c.tris.len()).sum();
            if tout * 2 > tin {
                p.stuck_groups += 1;
            }
        }
        let mut next_verts = Vec::with_capacity(res.iter().map(|r| r.vertices.len()).sum());
        let mut next_clusters: Vec<MeshletRaw> = Vec::with_capacity(next);
        for r in res {
            let base = next_verts.len() as u32;
            next_verts.extend_from_slice(&r.vertices);
            for mut oc in r.clusters {
                for tri in &mut oc.tris {
                    tri[0] += base;
                    tri[1] += base;
                    tri[2] += base;
                }
                next_clusters.push(oc);
            }
        }
        p.ms_assemble = t.elapsed().as_secs_f64() * 1e3;
        p.clusters_out = next_clusters.len();
        p.tris_out = next_clusters.iter().map(|c| c.tris.len()).sum();
        out.push(p);
        level_verts = next_verts;
        cur = next_clusters;
        level += 1;
        if level >= 24 {
            break;
        }
    }
    (ms_lod0, out, cur.len())
}

/// E. Per-level reduction, fallback stages and phase timings (instrumented replica).
#[test]
fn e_level_profile() -> Result<()> {
    let mut list = meshes()?;
    list.push(("terrain 1500x1500 (default)".into(), terrain(1500)?));
    for (name, geo) in list {
        let cfg = DagBuildConfig {
            max_triangles: CLUSTER,
            ..Default::default()
        };
        let (lod0, lv, root_clusters) = profile_levels(&geo, cfg);
        // Parity: the real build must produce the same level cluster counts.
        let vg = geo.virtualized(CLUSTER)?;
        let dag = vg.dag().context("dag")?;
        let mut real = vec![0usize; dag.max_lod as usize + 1];
        for c in &dag.clusters {
            real[c.lod_level as usize] += 1;
        }
        let replica: Vec<usize> = lv
            .iter()
            .map(|p| p.clusters_in)
            .chain([root_clusters])
            .collect();
        println!(
            "== {name}: lod0 {lod0:.1} ms, root clusters {root_clusters}, parity replica==real {}",
            replica == real
        );
        for p in &lv {
            println!(
                "  L{:2} in {:7} cl {:9} tris -> {:7} cl {:9} tris (x{:.3}) groups {:6} stuck {:5} fallback {} | weld {:7.1} open {:7.1} group {:7.1} lock {:6.1} simplify {:8.1} assemble {:6.1} ms",
                p.level,
                p.clusters_in,
                p.tris_in,
                p.clusters_out,
                p.tris_out,
                p.tris_out as f64 / p.tris_in.max(1) as f64,
                p.groups,
                p.stuck_groups,
                p.fallback,
                p.ms_weld,
                p.ms_open,
                p.ms_group,
                p.ms_lock,
                p.ms_simplify,
                p.ms_assemble
            );
        }
    }
    Ok(())
}

/// F. Build throughput and allocation counts; dumps meshes for the meshoptimizer reference.
#[test]
fn f_build_perf() -> Result<()> {
    let runs_for = |tris: usize| if tris <= 600_000 { 15 } else { 5 };
    let dump_dir = std::env::var("AUDIT_DUMP_DIR").ok();
    for n in [256u32, 512, 1024, 1500] {
        let geo = terrain(n)?;
        let tris = geo.indices().len() / 3;
        if let Some(dir) = &dump_dir {
            let mut bytes =
                Vec::with_capacity(8 + geo.vertices().len() * 12 + geo.indices().len() * 4);
            bytes.extend((geo.vertices().len() as u32).to_le_bytes());
            bytes.extend((geo.indices().len() as u32).to_le_bytes());
            for v in geo.vertices() {
                for c in v.position {
                    bytes.extend(c.to_le_bytes());
                }
            }
            for &i in geo.indices() {
                bytes.extend(i.to_le_bytes());
            }
            std::fs::write(format!("{dir}/terrain{n}.bin"), bytes)?;
        }
        let _warm = geo.virtualized(CLUSTER)?;
        let mut ms = Vec::with_capacity(16);
        for _ in 0..runs_for(tris) {
            let t = Instant::now();
            let vg = geo.virtualized(CLUSTER)?;
            ms.push(t.elapsed().as_secs_f64() * 1e3);
            drop(vg);
        }
        count_reset();
        COUNT_ON.store(true, std::sync::atomic::Ordering::Relaxed);
        let vg = geo.virtualized(CLUSTER)?;
        COUNT_ON.store(false, std::sync::atomic::Ordering::Relaxed);
        let (allocs, reallocs, bytes) = count_read();
        let dag = vg.dag().context("dag")?;
        let n_runs = ms.len();
        let med = pct(&mut ms, 0.5);
        println!(
            "terrain {n}x{n}: {tris} tris, {n_runs} runs: median {med:.1} ms (min {:.1} max {:.1}) = {:.2} Mtri/s; allocs {allocs} reallocs {reallocs} ({:.1} per 1k tris), {:.1} MiB requested; groups {} levels {}",
            ms[0],
            ms[n_runs - 1],
            tris as f64 / med / 1e3,
            (allocs + reallocs) as f64 / (tris as f64 / 1e3),
            bytes as f64 / 1048576.0,
            dag.groups.len(),
            dag.max_lod + 1
        );
    }
    Ok(())
}

/// G. Dyadic lattice snap idempotence away from the origin (crack-free reconstruction relies
/// on `snap(snap(p)) == snap(p)` because levels re-quantize already snapped positions).
#[test]
fn g_lattice_idempotence() -> Result<()> {
    for (label, offset, extent) in [
        ("origin, 12 m", 0.0_f32, 12.0_f32),
        ("+1 km, 12 m", 1000.0, 12.0),
        ("+10 km, 12 m", 10_000.0, 12.0),
        ("+10 km, 1.6 km", 10_000.0, 1600.0),
    ] {
        let lo = Vec3::splat(offset);
        let lat = DyadicLattice::from_bounds(Bounds::from_min_max(lo, lo + Vec3::splat(extent)));
        let mut bad = 0usize;
        let mut max_err = 0.0_f32;
        let n = 200_000usize;
        let mut seen = HashSet::with_capacity(16);
        for i in 0..n {
            let f = (i as f32 * 0.618_034).fract();
            let p = [
                offset + f * extent,
                offset + (1.0 - f) * extent,
                offset + 0.5 * extent,
            ];
            let s1 = lat.snap(p);
            let s2 = lat.snap(s1);
            if s1 != s2 {
                bad += 1;
            }
            max_err = max_err.max(Vec3::from(p).distance(Vec3::from(s1)));
            if seen.len() < 4 {
                seen.insert(lat.exp);
            }
        }
        println!(
            "{label}: quantum {:.3e} (exp {}), f32 ulp at offset {:.3e}; snap not idempotent {bad}/{n}; max |p - snap(p)| {max_err:.3e} (quantum/2 = {:.3e})",
            lat.quantum,
            lat.exp,
            (offset.max(extent) * f32::EPSILON),
            lat.quantum * 0.5
        );
    }
    Ok(())
}

type EdgeOwners = std::collections::HashMap<(BitPos, BitPos), Vec<(usize, [Vec3; 3])>>;

fn dag_hash(dag: &vela::dag::ClusterDag) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    let mut eat = |x: u32| {
        h ^= u64::from(x);
        h = h.wrapping_mul(0x100_0000_01b3);
    };
    for &w in &dag.vert_words {
        eat(w);
    }
    for &t in &dag.local_tris {
        eat(t);
    }
    for g in &dag.groups {
        eat(g.error.to_bits());
        eat(g.cluster_count as u32);
    }
    h
}

/// H. Build determinism across core counts (run under different `taskset` masks).
#[test]
fn h_determinism() -> Result<()> {
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    for n in [512u32, 1500] {
        let vg = terrain(n)?.virtualized(CLUSTER)?;
        let dag = vg.dag().context("dag")?;
        println!(
            "cpus {cpus}: terrain {n}: leaf clusters {} groups {} levels {} hash {:016x}",
            dag.leaf_clusters,
            dag.groups.len(),
            dag.max_lod + 1,
            dag_hash(dag)
        );
    }
    Ok(())
}

/// I. Which clusters emit the same directed half-edge twice in a cut (overlap / fold)?
#[test]
fn i_duplicate_edges() -> Result<()> {
    let geo = terrain(300)?;
    let vg = geo.virtualized(CLUSTER)?;
    let dag = vg.dag().context("dag")?;
    let b = geo.bounds();
    let r = b.half_size.length();
    let dirs = [
        Vec3::new(1.0, 0.4, 0.2),
        Vec3::new(-0.3, 0.6, 1.0),
        Vec3::new(0.2, 1.0, -0.4),
        Vec3::new(-1.0, 0.2, -0.7),
    ];
    let mut shown = 0usize;
    for d in dirs {
        for k in [
            0.0_f32, 0.05, 0.15, 0.4, 0.8, 1.5, 3.0, 6.0, 12.0, 30.0, 80.0,
        ] {
            let eye = b.center + d.normalize() * (k * r);
            let c = cut(dag, eye, 935.0, 1e-3 * r);
            let mut owners: EdgeOwners = std::collections::HashMap::with_capacity(c.len() * 400);
            for &ci in &c {
                for t in decode_cluster(dag, &dag.clusters[ci]) {
                    let p = t.map(bits);
                    for e in 0..3 {
                        owners
                            .entry((p[e], p[(e + 1) % 3]))
                            .or_default()
                            .push((ci, t));
                    }
                }
            }
            for (_, v) in owners.iter().filter(|(_, v)| v.len() > 1) {
                if shown >= 6 {
                    break;
                }
                shown += 1;
                println!("dir {d:?} k {k}: directed edge emitted {} times:", v.len());
                for (ci, t) in v {
                    let cl = &dag.clusters[*ci];
                    let n = (t[1] - t[0]).cross(t[2] - t[0]);
                    println!(
                        "   cluster {ci} lod {} storage group {} gen group {} tri normal {:?} area {:.3e}",
                        cl.lod_level,
                        cl.storage_group,
                        cl.generating_group as i64,
                        n.normalize_or_zero(),
                        n.length() * 0.5
                    );
                }
            }
        }
    }
    println!("shown {shown}");
    Ok(())
}

/// J. Terrain 1500: parents fan-out and the root merge.
#[test]
fn j_terrain1500_root() -> Result<()> {
    let geo = terrain(1500)?;
    let vg = geo.virtualized(CLUSTER)?;
    let dag = vg.dag().context("dag")?;
    let ng = dag.groups.len();
    let mut outs: Vec<Vec<usize>> = vec![Vec::new(); ng];
    for (ci, c) in dag.clusters.iter().enumerate() {
        if c.generating_group != INVALID_GROUP {
            outs[c.generating_group as usize].push(ci);
        }
    }
    let mut maxp = 0usize;
    let mut trunc = 0usize;
    for o in &outs {
        let mut ps: Vec<u32> = o.iter().map(|&ci| dag.clusters[ci].storage_group).collect();
        ps.sort_unstable();
        ps.dedup();
        maxp = maxp.max(ps.len());
        if ps.len() > 16 {
            trunc += 1;
        }
    }
    println!("groups {ng}: max distinct parents {maxp}, groups with >16 parents {trunc}");
    let root = &dag.groups[0];
    for ci in root.first_cluster as usize..(root.first_cluster + root.cluster_count as u32) as usize
    {
        let c = &dag.clusters[ci];
        let gg = c.generating_group as usize;
        let g = &dag.groups[gg];
        let mut m = Vec::with_capacity(1024);
        for mc in &dag.clusters
            [g.first_cluster as usize..(g.first_cluster + g.cluster_count as u32) as usize]
        {
            m.extend(decode_cluster(dag, mc));
        }
        let o = decode_cluster(dag, c);
        let area = |t: &[[Vec3; 3]]| {
            t.iter()
                .map(|t| f64::from((t[1] - t[0]).cross(t[2] - t[0]).length()) * 0.5)
                .sum::<f64>()
        };
        println!(
            "root cluster {ci}: {} tris from group {gg} ({} clusters, {} tris): H(m->o) {:.3} H(o->m) {:.3} claimed {:.3}; area {:.4e} -> {:.4e} ({:+.2}%)",
            o.len(),
            g.cluster_count,
            m.len(),
            one_sided_hausdorff(&m, &o),
            one_sided_hausdorff(&o, &m),
            g.error,
            area(&m),
            area(&o),
            100.0 * (area(&o) / area(&m) - 1.0)
        );
    }
    Ok(())
}

/// K. Fold-overs: `Geometry::surface` winds every terrain triangle with n.y < 0 (du x dv), so on
/// this heightfield every output triangle with n.y > 0 is folded over a neighbour.
#[test]
fn k_folds_per_level() -> Result<()> {
    for n in [300u32, 1500] {
        let vg = terrain(n)?.virtualized(CLUSTER)?;
        let dag = vg.dag().context("dag")?;
        let mut lv = vec![(0usize, 0usize, 0.0_f64, 0.0_f64); dag.max_lod as usize + 1];
        for c in &dag.clusters {
            for t in decode_cluster(dag, c) {
                let nrm = (t[1] - t[0]).cross(t[2] - t[0]);
                let a = f64::from(nrm.length()) * 0.5;
                let e = &mut lv[c.lod_level as usize];
                e.0 += 1;
                e.3 += a;
                if nrm.y > 0.0 {
                    e.1 += 1;
                    e.2 += a;
                }
            }
        }
        for (l, (t, f, fa, a)) in lv.iter().enumerate() {
            println!(
                "terrain {n} L{l}: tris {t:8} folded (n.y>0) {f:5} ({:.3}% of tris, {:.4}% of area)",
                100.0 * *f as f64 / (*t).max(1) as f64,
                100.0 * fa / a.max(1e-30)
            );
        }
    }
    Ok(())
}

/// L. `DagGroup::parents` keeps 4 of up to 6 parents: emulate a streamer state that passes
/// `verify_top_down_invariant` (recorded parents) and run the shader cut on it.
#[test]
fn l_parent_truncation_residency() -> Result<()> {
    let geo = terrain(1500)?;
    let vg = geo.virtualized(CLUSTER)?;
    let dag = vg.dag().context("dag")?;
    let ng = dag.groups.len();
    let mut true_parents: Vec<Vec<u32>> = vec![Vec::new(); ng];
    for c in &dag.clusters {
        if c.generating_group != INVALID_GROUP {
            let tp = &mut true_parents[c.generating_group as usize];
            if !tp.contains(&c.storage_group) {
                tp.push(c.storage_group);
            }
        }
    }
    let recorded =
        |g: usize| -> &[u32] { &dag.groups[g].parents[..dag.groups[g].parent_count as usize] };
    let allowed = original_open_positions(&geo, dag);
    let mut tried = 0usize;
    for h in 0..ng {
        if true_parents[h].len() <= 4 || tried >= 3 {
            continue;
        }
        let Some(&p5) = true_parents[h].iter().find(|p| !recorded(h).contains(p)) else {
            continue;
        };
        tried += 1;
        // Smallest non-resident set containing p5 that the streamer allows (closure over recorded parents).
        let mut nonres = vec![false; ng];
        nonres[p5 as usize] = true;
        loop {
            let mut changed = false;
            for g in 1..ng {
                if !nonres[g] && recorded(g).iter().any(|&p| nonres[p as usize]) {
                    nonres[g] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        // Control: the same eviction under the TRUE parent sets (the state the invariant intends).
        let mut nonres_true = vec![false; ng];
        nonres_true[p5 as usize] = true;
        loop {
            let mut changed = false;
            for g in 1..ng {
                if !nonres_true[g] && true_parents[g].iter().any(|&p| nonres_true[p as usize]) {
                    nonres_true[g] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let invariant_ok =
            (0..ng).all(|g| nonres[g] || recorded(g).iter().all(|&p| !nonres[p as usize]));
        let true_ok =
            (0..ng).all(|g| nonres[g] || true_parents[g].iter().all(|&p| !nonres[p as usize]));
        let nonres_count = nonres.iter().filter(|&&x| x).count();
        let hs = dag.groups[h].sphere;
        let mut worst = (0usize, 0usize, 0.0_f32);
        let mut control = (0usize, 0usize);
        for k in [0.5_f32, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0] {
            let eye =
                Vec3::from(hs.center) + Vec3::new(0.0, 1.0, 0.3).normalize() * (k * hs.radius);
            let z_near = 0.1;
            let lod = 935.0;
            let refines = |g: usize| {
                g == 0
                    || vela::dag::dag_group_refines(
                        dag.groups[g].sphere,
                        dag.groups[g].error,
                        eye,
                        lod,
                        z_near,
                        false,
                    )
            };
            let draw = |nr: &[bool]| {
                let mut drawn = Vec::with_capacity(4096);
                for (g, gg) in dag.groups.iter().enumerate() {
                    if !refines(g) || nr[g] {
                        continue;
                    }
                    let first = gg.first_cluster as usize;
                    let members = &dag.clusters[first..first + gg.cluster_count as usize];
                    for (off, cl) in members.iter().enumerate() {
                        let ch = cl.generating_group;
                        if ch != INVALID_GROUP && refines(ch as usize) && !nr[ch as usize] {
                            continue;
                        }
                        drawn.push(first + off);
                    }
                }
                drawn
            };
            let s = cut_stats(dag, &draw(&nonres), &allowed);
            let sc = cut_stats(dag, &draw(&nonres_true), &allowed);
            control = (
                control.0.max(sc.dup_half_edges),
                control.1.max(sc.crack_half_edges),
            );
            if s.dup_half_edges + s.crack_half_edges > worst.0 + worst.1 {
                worst = (s.dup_half_edges, s.crack_half_edges, k);
            }
        }
        println!(
            "group {h} (lod {}) true parents {:?} recorded {:?}; evict p5={p5} -> {nonres_count} non-resident; recorded-parent invariant holds {invariant_ok}, true-parent invariant holds {true_ok}; worst view {:.1} r: duplicate half-edges {} crack half-edges {}; control (true parents, {} non-resident): max duplicate {} crack {}",
            dag.groups[h].lod_level,
            true_parents[h],
            recorded(h),
            worst.2,
            worst.0,
            worst.1,
            nonres_true.iter().filter(|&&x| x).count(),
            control.0,
            control.1
        );
    }
    Ok(())
}

/// Disconnected 2-triangle cards (foliage-like), `n` of them on a jittered grid.
fn cards(n: u32) -> Result<Geometry> {
    let mut verts = Vec::with_capacity((n * n * 4) as usize);
    let mut idx = Vec::with_capacity((n * n * 6) as usize);
    for j in 0..n {
        for i in 0..n {
            let c = Vec3::new(
                i as f32,
                noise(i as f32 * 0.37, j as f32 * 0.41) * 2.0,
                j as f32,
            );
            let a = noise(i as f32 * 1.3, j as f32 * 0.7) * std::f32::consts::TAU;
            let (s, co) = a.sin_cos();
            let u = Vec3::new(co, 0.0, s) * 0.45;
            let v = Vec3::Y * 0.9;
            let nrm = u.cross(v).normalize_or(Vec3::Z);
            let b = verts.len() as u32;
            for p in [c - u, c + u, c + u + v, c - u + v] {
                verts.push(Vertex::new(p, nrm));
            }
            idx.extend([b, b + 1, b + 2, b, b + 2, b + 3]);
        }
    }
    Ok(Geometry::new(verts, idx)?)
}

/// M. Every DAG level is a complete re-mesh of the input, so the set of all clusters of one
/// level must be crack-free on its own; the unlock-all fallback breaks that.
#[test]
fn m_level_uniform_cracks() -> Result<()> {
    for (name, geo) in meshes()? {
        let vg = geo.virtualized(CLUSTER)?;
        let dag = vg.dag().context("dag")?;
        let allowed = original_open_positions(&geo, dag);
        let (_, prof, _) = profile_levels(
            &geo,
            DagBuildConfig {
                max_triangles: CLUSTER,
                ..Default::default()
            },
        );
        let fb: Vec<u8> = prof.iter().map(|p| p.fallback).collect();
        let mut row = Vec::with_capacity(dag.max_lod as usize + 1);
        for l in 0..=dag.max_lod {
            let set: Vec<usize> = (0..dag.clusters.len())
                .filter(|&ci| dag.clusters[ci].lod_level == l)
                .collect();
            let s = cut_stats(dag, &set, &allowed);
            row.push(format!(
                "L{l}:{}cr/{}dup/{:.4}A",
                s.crack_half_edges, s.dup_half_edges, s.area
            ));
        }
        println!("== {name}: fallback per level {fb:?}\n   {}", row.join(" "));
    }
    Ok(())
}

fn med_p(v: &mut [f64]) -> (f64, f64, f64) {
    (pct(v, 0.1), pct(v, 0.5), pct(v, 0.9))
}

/// N. Level-0 phase micro-benchmarks on terrain 1500 (30 samples each, interleaved), allocation
/// counts per call, the 8-worker cap and the static group chunking makespan.
#[test]
fn n_perf_phases() -> Result<()> {
    let geo = terrain(1500)?;
    let cfg = DagBuildConfig {
        max_triangles: CLUSTER,
        ..Default::default()
    };
    let bounds = geo.bounds();
    let lattice = DyadicLattice::from_bounds(bounds);
    let (cur, _r, _f) = dag::build_lod0_meshlets(geo.vertices(), geo.indices(), bounds, cfg);
    let verts = geo.vertices().to_vec();
    let (remap, canon) = dag::weld_positions(&verts, &lattice);
    let cc = dag::ClusterCanon::build(&cur, &remap);
    let degrees = cc.degrees(canon as usize);
    let open = dag::detect_open_border_verts(&cur, &remap, &degrees);
    let groups = dag::group_level_clusters(&cur, &cc, &degrees, bounds, 8);
    let locked = dag::lock_group_boundaries(&groups, &cc, canon as usize);
    let samples = 30;
    let (mut tw, mut to, mut tg, mut tl) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for _ in 0..samples {
        let t = Instant::now();
        let r = dag::weld_positions(&verts, &lattice);
        tw.push(t.elapsed().as_secs_f64() * 1e3);
        std::hint::black_box(r);
        let t = Instant::now();
        let r = dag::detect_open_border_verts(&cur, &remap, &degrees);
        to.push(t.elapsed().as_secs_f64() * 1e3);
        std::hint::black_box(r);
        let t = Instant::now();
        let r = dag::group_level_clusters(&cur, &cc, &degrees, bounds, 8);
        tg.push(t.elapsed().as_secs_f64() * 1e3);
        std::hint::black_box(r);
        let t = Instant::now();
        let r = dag::lock_group_boundaries(&groups, &cc, canon as usize);
        tl.push(t.elapsed().as_secs_f64() * 1e3);
        std::hint::black_box(r);
    }
    let allocs = |f: &dyn Fn()| {
        count_reset();
        COUNT_ON.store(true, std::sync::atomic::Ordering::Relaxed);
        f();
        COUNT_ON.store(false, std::sync::atomic::Ordering::Relaxed);
        count_read()
    };
    let ag = allocs(&|| {
        std::hint::black_box(dag::group_level_clusters(
            &cur,
            &cc,
            &degrees,
            bounds,
            8,
        ));
    });
    let al = allocs(&|| {
        std::hint::black_box(dag::lock_group_boundaries(
            &groups,
            &cc,
            canon as usize,
        ));
    });
    for (name, v, a) in [
        ("weld_positions", &mut tw, None),
        ("detect_open_border_verts", &mut to, None),
        ("group_level_clusters", &mut tg, Some(ag)),
        ("lock_group_boundaries", &mut tl, Some(al)),
    ] {
        let (p10, p50, p90) = med_p(v);
        println!(
            "L0 {name}: {samples} samples median {p50:.1} ms (p10 {p10:.1} p90 {p90:.1}); allocs/reallocs/bytes {a:?}"
        );
    }

    // Worker cap: simplify level 0 with the shipped cap (8) vs all available cores, interleaved.
    let avail = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mk = |w: usize| LevelSimplifyInputs {
        cur_clusters: &cur,
        level_verts: &verts,
        pos_remap: &remap,
        locked_canon: &locked,
        open_canon: &open,
        lattice: &lattice,
        cfg,
        workers: w,
        max_t: 128,
            sheet: dag::SheetTally::of_mesh(geo.vertices(), geo.indices(), 8).axis(),
    };
    let (mut t8, mut tn) = (Vec::new(), Vec::new());
    let mut parity = true;
    for _ in 0..15 {
        let t = Instant::now();
        let a = dag::simplify_level_groups(&groups, &mk(8), false, None);
        t8.push(t.elapsed().as_secs_f64() * 1e3);
        let t = Instant::now();
        let b = dag::simplify_level_groups(&groups, &mk(avail), false, None);
        tn.push(t.elapsed().as_secs_f64() * 1e3);
        parity &= a.len() == b.len()
            && a.iter().zip(&b).all(|(x, y)| {
                x.local_error.to_bits() == y.local_error.to_bits()
                    && x.vertices.len() == y.vertices.len()
                    && x.clusters.len() == y.clusters.len()
            });
    }
    let (a10, a50, a90) = med_p(&mut t8);
    let (b10, b50, b90) = med_p(&mut tn);
    println!(
        "L0 simplify_level_groups: workers 8 median {a50:.1} ms (p10 {a10:.1} p90 {a90:.1}); workers {avail} median {b50:.1} ms (p10 {b10:.1} p90 {b90:.1}); x{:.2}; per-group outputs identical {parity}",
        a50 / b50
    );

    // Static chunking makespan from per-group single-thread costs.
    let mut cost = Vec::with_capacity(groups.len());
    for g in groups.chunks(1) {
        let t = Instant::now();
        std::hint::black_box(dag::simplify_level_groups(g, &mk(1), false, None));
        cost.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let total: f64 = cost.iter().sum();
    for w in [8usize, 16] {
        let chunk = cost.len().div_ceil(w);
        let makespan = cost
            .chunks(chunk)
            .map(|c| c.iter().sum::<f64>())
            .fold(0.0, f64::max);
        println!(
            "L0 static chunks, {w} workers: makespan {makespan:.1} ms vs ideal {:.1} ms ({:.2}x); per-group cost p50 {:.3} p99 {:.3} ms",
            total / w as f64,
            makespan / (total / w as f64),
            pct(&mut cost.clone(), 0.5),
            pct(&mut cost.clone(), 0.99)
        );
    }
    Ok(())
}

/// O. Stuck groups vs mesh scale: grouping/meshlet scores mix vertex counts with world-unit
/// distances (`shared * 4 - d * 0.5`, `- dist_sq * 0.05`).
#[test]
fn o_stuck_vs_scale() -> Result<()> {
    let base = terrain(1000)?;
    let scales: &[f32] = if std::env::var("AUDIT_ONE_SCALE").is_ok() {
        &[1.0]
    } else {
        &[1.0, 0.01, 0.001]
    };
    for &s in scales {
        let g = scaled(&base, s, Vec3::ZERO)?;
        let (_, prof, root) = profile_levels(
            &g,
            DagBuildConfig {
                max_triangles: CLUSTER,
                ..Default::default()
            },
        );
        let row: Vec<String> = prof
            .iter()
            .map(|p| {
                format!(
                    "L{}:x{:.2}/{}%stuck/{:.0}%locked",
                    p.level,
                    p.tris_out as f64 / p.tris_in.max(1) as f64,
                    100 * p.stuck_groups / p.groups.max(1),
                    100.0 * p.locked_frac
                )
            })
            .collect();
        let total: usize = prof.iter().map(|p| p.tris_in).sum();
        println!(
            "terrain 1000 x{s}: levels {} root clusters {root} sum tris over levels {total}\n   {}",
            prof.len() + 1,
            row.join(" ")
        );
    }
    Ok(())
}

/// P. Parallel paths vs serial references: radix sort, sharded weld, sharded open-border scan.
#[test]
fn p_parallel_parity() -> Result<()> {
    let mut x = 0x1234_5678_u32;
    let mut items: Vec<(u32, u32)> = (0..1_000_000u32)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x & 0x3FFF_FFFF, i)
        })
        .collect();
    let mut reference = items.clone();
    reference.sort_by_key(|&(k, _)| k); // stable, like LSB radix
    dag::radix_sort_morton(&mut items);
    println!(
        "radix_sort_morton 1M keys == stable sort: {}",
        items == reference
    );

    let geo = terrain(400)?;
    let lattice = DyadicLattice::from_bounds(geo.bounds());
    let (par, pc) = dag::weld_positions(geo.vertices(), &lattice);
    let (ser, sc) = dag::weld_positions_small(geo.vertices(), &lattice);
    // Same partition <=> a bijection between canonical ids.
    let mut map = vec![u32::MAX; pc as usize];
    let distinct: HashSet<u32> = par.iter().copied().collect();
    let mut same = distinct.len() == sc as usize;
    for (a, b) in par.iter().zip(&ser) {
        let m = &mut map[*a as usize];
        if *m == u32::MAX {
            *m = *b;
        } else if *m != *b {
            same = false;
        }
    }
    println!(
        "weld_positions (sharded, {} verts) partition == serial: {same} ({pc} vs {sc} classes)",
        geo.vertices().len()
    );
    let cfg = DagBuildConfig::default();
    let (cl, _, _) = dag::build_lod0_meshlets(geo.vertices(), geo.indices(), geo.bounds(), cfg);
    let degrees = dag::ClusterCanon::build(&cl, &par).degrees(pc as usize);
    let a = dag::detect_open_border_verts(&cl, &par, &degrees);
    let tris: usize = cl.iter().map(|c| c.tris.len()).sum();
    let b = dag::detect_open_border_small(&cl, &par, pc as usize, tris);
    println!(
        "detect_open_border_verts (sharded) == serial: {} ({} open verts)",
        a == b,
        a.iter().filter(|&&v| v).count()
    );
    Ok(())
}

/// Q. `DagBuildConfig { quantize_vertices: false }`: LOD >= 1 clusters store indices into the
/// per-level vertex array `level_verts` (`dag_hierarchy.rs` `pack_one` -> `pack_dag_cluster_from_meshlet`,
/// `vert_words.push(gi)`), which is dropped after the build; every consumer (CPU
/// `ClusterDag::decode_cluster_vertices(ci, geometry.vertices())`, GPU `cluster_verts[...] * 6`
/// into the pool vertex buffer) resolves them against the LOD-0 vertex array instead.
/// Reference = the same DAG built with quantization (identical topology up to lattice snap).
#[test]
fn q_unquantized_dag_decode() -> Result<()> {
    for (name, geo) in [
        ("garden_ground(0,0) 56x56", garden_ground(0., 0.)?),
        ("terrain 120x120", terrain(120)?),
    ] {
        let cfg_q = DagBuildConfig {
            max_triangles: CLUSTER,
            ..Default::default()
        };
        let cfg_u = DagBuildConfig {
            quantize_vertices: false,
            ..cfg_q
        };
        let vq = geo.virtualized_with(cfg_q)?;
        let vu = geo.virtualized_with(cfg_u)?;
        let dq = vq.dag().context("dag q")?;
        let du = vu.dag().context("dag u")?;
        let extent = f64::from(geo.bounds().half_size.length()) * 2.0;
        let mut per_lod: Vec<(usize, usize, f64)> = vec![(0, 0, 0.0); usize::from(du.max_lod) + 1];
        let same_shape = dq.clusters.len() == du.clusters.len();
        for ci in 0..du.clusters.len() {
            let c = &du.clusters[ci];
            let lod = usize::from(c.lod_level);
            let dec_u = du.decode_cluster_vertices(ci, vu.vertices());
            let dec_q = if same_shape {
                dq.decode_cluster_vertices(ci, vq.vertices())
            } else {
                Vec::new()
            };
            // Exact check without the quantized twin: every unquantized vertex word must name a
            // vertex of the array it is resolved against, and the decoded points must lie in
            // the cluster's own bounding box (padded by 1e-4 of the extent).
            let lo = Vec3::from(c.center) - Vec3::from(c.half) - Vec3::splat(1e-4 * extent as f32);
            let hi = Vec3::from(c.center) + Vec3::from(c.half) + Vec3::splat(1e-4 * extent as f32);
            let outside = dec_u
                .iter()
                .any(|v| {
                    let p = Vec3::from(v.position);
                    p.cmplt(lo).any() || p.cmpgt(hi).any()
                })
                || dec_u.len() != usize::from(c.vert_count);
            let mut max_d = 0.0_f64;
            if dec_q.len() == dec_u.len() {
                for (a, b) in dec_u.iter().zip(&dec_q) {
                    max_d = max_d.max(f64::from(Vec3::from(a.position).distance(Vec3::from(b.position))));
                }
            }
            let e = &mut per_lod[lod];
            e.0 += 1;
            e.1 += usize::from(outside);
            e.2 = e.2.max(max_d / extent);
        }
        println!("== {name}: clusters q {} / u {}", dq.clusters.len(), du.clusters.len());
        for (lod, (n, bad, md)) in per_lod.iter().enumerate() {
            println!(
                "   L{lod}: clusters {n:>5}, decoded vertices outside own box or missing {bad:>5}; max |p_unquantized - p_quantized| / extent {md:.3e}"
            );
        }
    }
    Ok(())
}

/// R. B-4 re-check: the last-resort branch of `build_cluster_dag` (`dag_hierarchy.rs`,
/// "Last-resort termination guard") still calls `simplify_level_groups(.., unlock_all = true, ..)`
/// on a level with several groups. Run that exact call on real levels and count crack
/// half-edges between groups, against the locked call with the same target as control.
#[test]
fn r_last_resort_unlock_all() -> Result<()> {
    for (name, geo) in [
        ("garden_ground(0,0) 56x56", garden_ground(0., 0.)?),
        ("terrain 300x300", terrain(300)?),
        ("sphere r2.5 48x32", Geometry::sphere_geometry(2.5, 48, 32)?),
    ] {
        let cfg = DagBuildConfig {
            max_triangles: CLUSTER,
            ..Default::default()
        };
        let bounds = geo.bounds();
        let lattice = DyadicLattice::from_bounds(bounds);
        let (cur, _r, _f) = dag::build_lod0_meshlets(geo.vertices(), geo.indices(), bounds, cfg);
        let level_verts: Vec<Vertex> = geo.vertices().to_vec();
        let (remap, canon) = dag::weld_positions(&level_verts, &lattice);
        let cc = dag::ClusterCanon::build(&cur, &remap);
        let degrees = cc.degrees(canon as usize);
        let open = dag::detect_open_border_verts(&cur, &remap, &degrees);
        let groups = dag::group_level_clusters(&cur, &cc, &degrees, bounds, 8);
        let groups = dag::repartition_shifted_groups(&groups, 8);
        let locked = dag::lock_group_boundaries(&groups, &cc, canon as usize);
        let inp = LevelSimplifyInputs {
            cur_clusters: &cur,
            level_verts: &level_verts,
            pos_remap: &remap,
            locked_canon: &locked,
            open_canon: &open,
            lattice: &lattice,
            cfg,
            workers: 8,
            max_t: 128,
            sheet: dag::SheetTally::of_mesh(geo.vertices(), geo.indices(), 8).axis(),
        };
        // Same target as the shipped branch: `deep_target = (max_t / 4).max(8)` per group.
        let deep = (128 / 4).max(8);
        // Original open border (allowed unmatched edges), snapped like the DAG.
        let mut allowed = HashSet::with_capacity(4096);
        {
            let mut dir: std::collections::HashMap<(BitPos, BitPos), i32> =
                std::collections::HashMap::with_capacity(geo.indices().len());
            for t in geo.indices().as_chunks::<3>().0 {
                let p = t.map(|i| bits(Vec3::from(lattice.snap(level_verts[i as usize].position))));
                if p[0] == p[1] || p[1] == p[2] || p[2] == p[0] {
                    continue;
                }
                for e in 0..3 {
                    *dir.entry((p[e], p[(e + 1) % 3])).or_insert(0) += 1;
                }
            }
            for (&(a, b), &n) in &dir {
                if n > dir.get(&(b, a)).copied().unwrap_or(0) {
                    allowed.insert(a);
                    allowed.insert(b);
                }
            }
        }
        for unlock in [false, true] {
            let res = dag::simplify_level_groups(&groups, &inp, unlock, Some(deep));
            let mut dir: std::collections::HashMap<(BitPos, BitPos), i32> =
                std::collections::HashMap::with_capacity(65536);
            let mut tris = 0usize;
            let mut area = 0.0_f64;
            for r in &res {
                for c in &r.clusters {
                    for t in &c.tris {
                        let q = t.map(|i| Vec3::from(lattice.snap(r.vertices[i as usize].position)));
                        area += f64::from((q[1] - q[0]).cross(q[2] - q[0]).length()) * 0.5;
                        let p = q.map(bits);
                        tris += 1;
                        if p[0] == p[1] || p[1] == p[2] || p[2] == p[0] {
                            continue;
                        }
                        for e in 0..3 {
                            *dir.entry((p[e], p[(e + 1) % 3])).or_insert(0) += 1;
                        }
                    }
                }
            }
            let mut cracks = 0usize;
            for (&(a, b), &n) in &dir {
                let back = dir.get(&(b, a)).copied().unwrap_or(0);
                if n > back && !(allowed.contains(&a) && allowed.contains(&b)) {
                    cracks += (n - back) as usize;
                }
            }
            let in_area: f64 = cur
                .iter()
                .flat_map(|c| c.tris.iter())
                .map(|t| {
                    let q = t.map(|i| Vec3::from(lattice.snap(level_verts[i as usize].position)));
                    f64::from((q[1] - q[0]).cross(q[2] - q[0]).length()) * 0.5
                })
                .sum();
            println!(
                "{name}: {} groups, unlock_all={unlock}: out tris {tris}, crack half-edges {cracks}, area {in_area:.4} -> {area:.4} ({:+.2}%)",
                groups.len(),
                100.0 * (area / in_area - 1.0)
            );
        }
    }
    Ok(())
}

/// Same triangles twice: the original and a reversed-winding copy (common export of thin
/// double-sided sheets: leaves, cloth, glTF without `doubleSided`).
fn duplicated_faces(g: &Geometry) -> Result<Geometry, vela::geometry::GeometryError> {
    let v = g.vertices();
    let mut verts = Vec::with_capacity(v.len() * 2);
    verts.extend_from_slice(v);
    for x in v {
        verts.push(Vertex::new(Vec3::from(x.position), -Vec3::from(x.normal)));
    }
    let n = v.len() as u32;
    let mut idx = Vec::with_capacity(g.indices().len() * 2);
    idx.extend_from_slice(g.indices());
    for t in g.indices().as_chunks::<3>().0 {
        idx.extend([t[0] + n, t[2] + n, t[1] + n]);
    }
    Geometry::new(verts, idx)
}

/// S. Duplicated reversed faces: every canonical edge has 4 incident triangles, so the link
/// condition (`shared_tris >= 2 -> false`) refuses every collapse and the level loop falls through
/// to the multi-group `unlock_all` last resort (B-4). Level-uniform cuts, front sheet only
/// (triangle normal agrees with the summed vertex normal), cracks vs the original open border.
#[test]
fn s_duplicated_faces() -> Result<()> {
    for (name, base) in [
        ("garden_ground(0,0) 56x56", garden_ground(0., 0.)?),
        ("terrain 120x120", terrain(120)?),
        ("sphere r2.5 48x32", Geometry::sphere_geometry(2.5, 48, 32)?),
    ] {
        let geo = duplicated_faces(&base)?;
        if let Ok(dir) = std::env::var("AUDIT_DUMP_DIR") {
            let mut bytes =
                Vec::with_capacity(8 + geo.vertices().len() * 12 + geo.indices().len() * 4);
            bytes.extend((geo.vertices().len() as u32).to_le_bytes());
            bytes.extend((geo.indices().len() as u32).to_le_bytes());
            for v in geo.vertices() {
                for c in v.position {
                    bytes.extend(c.to_le_bytes());
                }
            }
            for &i in geo.indices() {
                bytes.extend(i.to_le_bytes());
            }
            let file: String = name.chars().filter(char::is_ascii_alphanumeric).collect();
            std::fs::write(format!("{dir}/dup_{file}.bin"), bytes)?;
        }
        let t = Instant::now();
        let vg = geo.virtualized(CLUSTER)?;
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let dag = vg.dag().context("dag")?;
        let allowed = original_open_positions(&base, dag);
        let mut row = Vec::with_capacity(dag.max_lod as usize + 1);
        for l in 0..=dag.max_lod {
            let mut front: Vec<[Vec3; 3]> = Vec::with_capacity(4096);
            let mut back_area = 0.0_f64;
            for c in dag.clusters.iter().filter(|c| c.lod_level == l) {
                let vw = c.vert_word_offset as usize;
                let hdr = [
                    dag.vert_words[vw],
                    dag.vert_words[vw + 1],
                    dag.vert_words[vw + 2],
                    dag.vert_words[vw + 3],
                ];
                let vert = |lv: u32| {
                    let o = vw + 4 + lv as usize * 3;
                    vela::dag::unpack_quantized_vertex(
                        hdr,
                        [dag.vert_words[o], dag.vert_words[o + 1], dag.vert_words[o + 2]],
                    )
                };
                for k in 0..c.tri_count as usize {
                    let p = dag.local_tris[c.tri_offset as usize + k];
                    let vs = [vert(p & 511), vert((p >> 9) & 511), vert((p >> 18) & 511)];
                    let q = vs.map(|v| Vec3::from(v.position));
                    let n = (q[1] - q[0]).cross(q[2] - q[0]);
                    let vn = vs.iter().map(|v| Vec3::from(v.normal)).sum::<Vec3>();
                    if n.dot(vn) >= 0.0 {
                        front.push(q);
                    } else {
                        back_area += f64::from(n.length()) * 0.5;
                    }
                }
            }
            let mut dir: std::collections::HashMap<(BitPos, BitPos), i32> =
                std::collections::HashMap::with_capacity(front.len() * 3);
            let mut front_area = 0.0_f64;
            for q in &front {
                front_area += f64::from((q[1] - q[0]).cross(q[2] - q[0]).length()) * 0.5;
                let p = q.map(bits);
                if p[0] == p[1] || p[1] == p[2] || p[2] == p[0] {
                    continue;
                }
                for e in 0..3 {
                    *dir.entry((p[e], p[(e + 1) % 3])).or_insert(0) += 1;
                }
            }
            let mut cracks = 0usize;
            for (&(a, b), &n) in &dir {
                let back = dir.get(&(b, a)).copied().unwrap_or(0);
                if n > back && !(allowed.contains(&a) && allowed.contains(&b)) {
                    cracks += (n - back) as usize;
                }
            }
            row.push(format!(
                "L{l}: {} tris front A {front_area:.3} back A {back_area:.3} front cracks {cracks}",
                front.len()
            ));
        }
        let r = dag.groups[0].sphere.radius;
        let mut errs = Vec::with_capacity(dag.max_lod as usize + 1);
        for l in 0..dag.max_lod {
            let (mut lo, mut hi) = (f32::MAX, 0.0_f32);
            for g in dag.groups.iter().skip(1).filter(|g| g.lod_level == l) {
                lo = lo.min(g.error);
                hi = hi.max(g.error);
            }
            // Level l+1 clusters appear once a level-l group stops refining:
            // d = error * 935 (1080p, 60 deg vfov, 1 px), as a multiple of the root radius.
            errs.push(format!(
                "groups@L{l} error/R {:.2e}..{:.2e} -> L{} visible from {:.1} R",
                lo / r,
                hi / r,
                l + 1,
                lo * 935.0 / r
            ));
        }
        println!("   {}", errs.join("\n   "));
        // Real shader cut (1080p, 60 deg, 1 px) at distances k*R along +y+z: holes = unmatched
        // directed half-edges off the original open border; area vs the leaf level.
        let c0 = dag.groups[0].sphere.center_vec();
        let leaf: Vec<usize> = (0..dag.clusters.len())
            .filter(|&ci| dag.clusters[ci].lod_level == 0)
            .collect();
        let a0 = cut_stats(dag, &leaf, &allowed).area;
        let mut cuts = Vec::with_capacity(10);
        for k in [0.5_f32, 1., 2., 4., 8., 16., 32., 64., 128.] {
            let eye = c0 + Vec3::new(0.0, 0.8, 0.6) * (k * r);
            let set = cut(dag, eye, 935.0, 1e-3 * r);
            let st = cut_stats(dag, &set, &allowed);
            cuts.push(format!(
                "{k}R: {} tris, holes {} half-edges, area {:+.1}%",
                st.tris,
                st.crack_half_edges,
                100.0 * (st.area / a0 - 1.0)
            ));
        }
        println!("   cuts: {}", cuts.join(" | "));
        println!(
            "== {name} x2 reversed: {} tris, build {ms:.1} ms, {} levels, {} groups\n   {}",
            geo.indices().len() / 3,
            dag.max_lod + 1,
            dag.groups.len(),
            row.join("\n   ")
        );
    }
    Ok(())
}

/// T. GPU bytes of one virtualized mesh and a measured bound for lossless re-packing of the
/// cluster payload (same lattice integers, so cracks stay impossible by construction):
/// - base pool copy: `GeometryPool::write` uploads LOD-0 `vertices` + `indices` for every
///   geometry, DAG ones included (read only by the CPU-cull / `use_clusters = false` fallbacks);
/// - per-cluster lattice header: 4 identical words in every cluster (`pack_dag_cluster_*`);
/// - positions: 63 bits per vertex vs `ceil(log2(span + 1))` bits per axis relative to the
///   cluster's integer min (plus a 3 x 21-bit + 3 x 5-bit per-cluster header);
/// - triangles: 3 x 9 bits in a u32 vs 3 x 8 bits (`vert_count <= 256`);
/// - normals: oct snorm16x2 vs oct 2 x 12 bits, angular error measured on the stored normals.
#[test]
fn t_memory_and_packing_bound() -> Result<()> {
    for (name, geo) in [
        ("garden_ground(0,0) 56x56", garden_ground(0., 0.)?),
        ("terrain 1500x1500", terrain(1500)?),
    ] {
        let vg = geo.virtualized(CLUSTER)?;
        let dag = vg.dag().context("dag")?;
        let base = geo.vertices().len() * std::mem::size_of::<Vertex>() + vg.indices().len() * 4;
        let meta = dag.clusters.len() * 48;
        let vw = dag.vert_words.len() * 4;
        let tri = dag.local_tris.len() * 4;
        let hdr = dag.clusters.len() * 16;
        let mut pos_bits = 0u64;
        let mut verts = 0u64;
        let mut max_ang = 0.0_f64;
        let mut sum_ang = 0.0_f64;
        for c in &dag.clusters {
            let vo = c.vert_word_offset as usize + 4;
            let mut lo = [u32::MAX; 3];
            let mut hi = [0u32; 3];
            for v in 0..c.vert_count as usize {
                let w = &dag.vert_words[vo + v * 3..vo + v * 3 + 3];
                let q = [
                    w[0] & 0x1F_FFFF,
                    (w[0] >> 21) | ((w[1] & 0x3FF) << 11),
                    (w[1] >> 10) & 0x1F_FFFF,
                ];
                for k in 0..3 {
                    lo[k] = lo[k].min(q[k]);
                    hi[k] = hi[k].max(q[k]);
                }
                // Normal re-quantized to oct 2 x 12 bits.
                let n = Vec3::from(vela::simd::oct_decode_snorm16x2(w[2]));
                let l1 = n.x.abs() + n.y.abs() + n.z.abs();
                let (mut ox, mut oy) = (n.x / l1, n.y / l1);
                if n.z < 0.0 {
                    let (sx, sy) = (ox.signum(), oy.signum());
                    let t = ox;
                    ox = (1.0 - oy.abs()) * sx;
                    oy = (1.0 - t.abs()) * sy;
                }
                let qz = |x: f32| (x * 2047.0).round() / 2047.0;
                let (qx, qy) = (qz(ox), qz(oy));
                let mut d = Vec3::new(qx, qy, 1.0 - qx.abs() - qy.abs());
                if d.z < 0.0 {
                    let t = d.x;
                    d.x = (1.0 - d.y.abs()) * d.x.signum();
                    d.y = (1.0 - t.abs()) * d.y.signum();
                }
                let ang = f64::from(d.normalize().dot(n.normalize()).clamp(-1.0, 1.0)).acos();
                max_ang = max_ang.max(ang);
                sum_ang += ang;
            }
            let bits: u64 = (0..3)
                .map(|k| u64::from(32 - (hi[k] - lo[k]).leading_zeros()))
                .sum();
            pos_bits += bits * u64::from(c.vert_count) + 63 + 15;
            verts += u64::from(c.vert_count);
        }
        let pos_now = verts * 8; // 63 of the 64 bits of words 0..1
        let pos_new = pos_bits.div_ceil(8);
        let nrm_now = verts * 4;
        let nrm_new = (verts * 24).div_ceil(8);
        let tri_new = dag.local_tris.len() * 3;
        let payload = meta + vw + tri;
        let saved = hdr as u64 + (pos_now - pos_new) + (nrm_now - nrm_new) + (tri - tri_new) as u64;
        let mb = |b: f64| b / 1048576.0;
        println!(
            "== {name}: base pool copy {:.2} MiB; DAG payload {:.2} MiB (meta {:.2}, vert words {:.2} incl. lattice headers {:.2}, tris {:.2}); base / payload {:.2}",
            mb(base as f64),
            mb(payload as f64),
            mb(meta as f64),
            mb(vw as f64),
            mb(hdr as f64),
            mb(tri as f64),
            base as f64 / payload as f64
        );
        println!(
            "   positions {:.2} -> {:.2} MiB ({:.1} bits/vert), normals 32 -> 24 bits (oct12 max err {:.4} deg, mean {:.4} deg), tris {:.2} -> {:.2} MiB; payload {:.2} -> {:.2} MiB ({:.1}% smaller); clusters {} verts {}",
            mb(pos_now as f64),
            mb(pos_new as f64),
            pos_bits as f64 / verts as f64,
            max_ang.to_degrees(),
            (sum_ang / verts as f64).to_degrees(),
            mb(tri as f64),
            mb(tri_new as f64),
            mb(payload as f64),
            mb(payload as f64 - saved as f64),
            100.0 * saved as f64 / payload as f64,
            dag.clusters.len(),
            verts
        );
    }
    Ok(())
}

/// U. `pack_one` (`dag_hierarchy.rs`): `g_err = max_child * 1.02 + local + err_floor`. The
/// `1.02` compounds per level although `+ err_floor > 0` already makes errors strictly
/// monotone. Recover `local` per group, rebuild errors with factor 1.0 (same spheres, still
/// strictly monotone), and compare shader-cut triangle counts (1080p, 60 deg, 1 px).
#[test]
fn u_error_inflation() -> Result<()> {
    for (name, geo) in [
        ("terrain 300x300", terrain(300)?),
        ("terrain 1500x1500", terrain(1500)?),
        ("garden_ground(0,0) 56x56", garden_ground(0., 0.)?),
    ] {
        let vg = geo.virtualized(CLUSTER)?;
        let dag = vg.dag().context("dag")?;
        let floor = (dag.lattice.quantum * 0.5).max(1e-9);
        let ng = dag.groups.len();
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); ng];
        for c in &dag.clusters {
            if c.generating_group != INVALID_GROUP {
                let ch = &mut children[c.storage_group as usize];
                if !ch.contains(&(c.generating_group as usize)) {
                    ch.push(c.generating_group as usize);
                }
            }
        }
        // Groups are ordered coarse-to-fine; children have larger gids: walk backwards.
        let mut e2: Vec<f32> = dag.groups.iter().map(|g| g.error).collect();
        let mut viol = 0usize;
        for gid in (1..ng).rev() {
            let mc_old = children[gid]
                .iter()
                .map(|&c| dag.groups[c].error)
                .fold(0.0_f32, f32::max);
            let mc_new = children[gid].iter().map(|&c| e2[c]).fold(0.0_f32, f32::max);
            let local = (dag.groups[gid].error - mc_old * 1.02 - floor).max(0.0);
            e2[gid] = mc_new + local + floor;
            if e2[gid] <= mc_new {
                viol += 1;
            }
        }
        let mut d2 = dag.clone();
        for (g, &e) in d2.groups.iter_mut().zip(&e2) {
            g.error = e;
        }
        let r = dag.groups[0].sphere.radius;
        let c0 = dag.groups[0].sphere.center_vec();
        let mut row = Vec::with_capacity(8);
        let (mut sa, mut sb) = (0usize, 0usize);
        for k in [0.25_f32, 0.5, 1., 2., 4., 8., 16.] {
            for dir in [Vec3::new(0.0, 0.3, 1.0), Vec3::new(0.7, 0.2, -0.6)] {
                let eye = c0 + dir.normalize() * (k * r);
                let a: usize = cut(dag, eye, 935.0, 1e-3 * r)
                    .iter()
                    .map(|&ci| usize::from(dag.clusters[ci].tri_count))
                    .sum();
                let b: usize = cut(&d2, eye, 935.0, 1e-3 * r)
                    .iter()
                    .map(|&ci| usize::from(d2.clusters[ci].tri_count))
                    .sum();
                sa += a;
                sb += b;
                if dir.x == 0.0 {
                    row.push(format!("{k}R {a}->{b}"));
                }
            }
        }
        let max_ratio = dag
            .groups
            .iter()
            .zip(&e2)
            .skip(1)
            .map(|(g, &e)| g.error / e)
            .fold(0.0_f32, f32::max);
        println!(
            "== {name}: monotone violations {viol}; max error inflation {max_ratio:.3}x; cut tris (dir 1) {}; 14 views total {sa} -> {sb} ({:+.1}%)",
            row.join(", "),
            100.0 * (sb as f64 / sa as f64 - 1.0)
        );
    }
    Ok(())
}

/// V. Simplification quality per level vs meshoptimizer clusterlod (`clodDefaultConfig(128)`,
/// positions only). Two-phase: run once to dump `$AUDIT_DUMP_DIR/v_*.bin`, then
/// `clod_dump $AUDIT_DUMP_DIR/v_*.bin` (built from `audit/vgeom/clod_dump.cpp`), then run again.
/// Per level: triangles, area vs original, two-sided sampled Hausdorff to the original / R.
#[test]
fn v_quality_vs_meshopt() -> Result<()> {
    let Ok(dir) = std::env::var("AUDIT_DUMP_DIR") else {
        println!("set AUDIT_DUMP_DIR");
        return Ok(());
    };
    let tri_area = |t: &[Vec3; 3]| f64::from((t[1] - t[0]).cross(t[2] - t[0]).length()) * 0.5;
    for (name, geo) in [
        ("garden_ground(0,0) 56x56", garden_ground(0., 0.)?),
        ("garden_outcrop(seed 0) 40x40", outcrop(0.)?),
        ("sphere r2.5 48x32", Geometry::sphere_geometry(2.5, 48, 32)?),
        ("terrain 64x64", terrain(64)?),
    ] {
        let file: String = name.chars().filter(char::is_ascii_alphanumeric).collect();
        let bin = format!("{dir}/v_{file}.bin");
        let v = geo.vertices();
        let mut bytes = Vec::with_capacity(8 + v.len() * 12 + geo.indices().len() * 4);
        bytes.extend((v.len() as u32).to_le_bytes());
        bytes.extend((geo.indices().len() as u32).to_le_bytes());
        for x in v {
            for c in x.position {
                bytes.extend(c.to_le_bytes());
            }
        }
        for &i in geo.indices() {
            bytes.extend(i.to_le_bytes());
        }
        std::fs::write(&bin, bytes)?;
        let orig: Vec<[Vec3; 3]> = geo
            .indices()
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| t.map(|i| Vec3::from(v[i as usize].position)))
            .collect();
        let a0: f64 = orig.iter().map(tri_area).sum();
        let r = geo.bounds().half_size.length();
        let vg = geo.virtualized(CLUSTER)?;
        let dag = vg.dag().context("dag")?;
        let mut vela_levels: Vec<Vec<[Vec3; 3]>> = vec![Vec::new(); usize::from(dag.max_lod) + 1];
        for c in &dag.clusters {
            vela_levels[usize::from(c.lod_level)].extend(decode_cluster(dag, c));
        }
        let mut mo_levels: Vec<Vec<[Vec3; 3]>> = Vec::new();
        if let Ok(raw) = std::fs::read(format!("{bin}.clod")) {
            for rec in raw.chunks_exact(40) {
                let w = |k: usize| {
                    f32::from_le_bytes([rec[k * 4], rec[k * 4 + 1], rec[k * 4 + 2], rec[k * 4 + 3]])
                };
                let d = u32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]) as usize;
                if mo_levels.len() <= d {
                    mo_levels.resize(d + 1, Vec::new());
                }
                mo_levels[d].push([
                    Vec3::new(w(1), w(2), w(3)),
                    Vec3::new(w(4), w(5), w(6)),
                    Vec3::new(w(7), w(8), w(9)),
                ]);
            }
        }
        println!("== {name}: {} tris, R {r:.3}", orig.len());
        for (label, levels) in [("vela", &vela_levels), ("meshopt", &mo_levels)] {
            let mut row = Vec::with_capacity(levels.len());
            for (l, t) in levels.iter().enumerate().skip(1) {
                if t.is_empty() {
                    continue;
                }
                let a: f64 = t.iter().map(tri_area).sum();
                let h1 = one_sided_hausdorff(t, &orig);
                let h2 = one_sided_hausdorff(&orig, t);
                row.push(format!(
                    "L{l}: {} tris A {:+.2}% H {:.2e}R (lvl->orig {:.2e}, orig->lvl {:.2e})",
                    t.len(),
                    100.0 * (a / a0 - 1.0),
                    h1.max(h2) / r,
                    h1 / r,
                    h2 / r
                ));
            }
            println!("   {label:<8} {}", row.join("\n            "));
        }
    }
    Ok(())
}

/// W. LOD-0 meshlet quality, same metrics as `audit/vgeom/meshlet_bench.cpp` (meshoptimizer):
/// meshlets, tris/meshlet, verts/meshlet, verts/tri, share < 64 tris, sphere radius / radius of a
/// disk of the meshlet's area, build time (median of 5).
#[test]
fn w_meshlet_quality() -> Result<()> {
    for (name, geo) in [
        ("garden_ground(0,0) 56x56", garden_ground(0., 0.)?),
        ("terrain 1500x1500", terrain(1500)?),
        ("sphere r2.5 48x32", Geometry::sphere_geometry(2.5, 48, 32)?),
    ] {
        let cfg = DagBuildConfig {
            max_triangles: CLUSTER,
            ..Default::default()
        };
        let mut ms = Vec::with_capacity(5);
        let mut cur = Vec::new();
        for _ in 0..5 {
            let t = Instant::now();
            let (c, _r, _f) =
                dag::build_lod0_meshlets(geo.vertices(), geo.indices(), geo.bounds(), cfg);
            ms.push(t.elapsed().as_secs_f64() * 1e3);
            cur = c;
        }
        let v = geo.vertices();
        let (mut tris, mut verts, mut small, mut compact) = (0usize, 0usize, 0usize, 0.0_f64);
        for m in &cur {
            tris += m.tris.len();
            small += usize::from(m.tris.len() < 64);
            let mut ids: Vec<u32> = m.tris.iter().flatten().copied().collect();
            ids.sort_unstable();
            ids.dedup();
            verts += ids.len();
            let area: f64 = m
                .tris
                .iter()
                .map(|t| {
                    let p = t.map(|i| Vec3::from(v[i as usize].position));
                    f64::from((p[1] - p[0]).cross(p[2] - p[0]).length()) * 0.5
                })
                .sum();
            compact += f64::from(m.sphere.radius) / (area / std::f64::consts::PI).sqrt();
        }
        let n = cur.len() as f64;
        println!(
            "{name}: {} meshlets, {:.1} tris/meshlet, {:.1} verts/meshlet, {:.3} verts/tri, {:.1}% < 64 tris, sphere r / disk r {:.3}, build median {:.1} ms",
            cur.len(),
            tris as f64 / n,
            verts as f64 / n,
            verts as f64 / tris as f64,
            100.0 * small as f64 / n,
            compact / n,
            pct(&mut ms, 0.5)
        );
    }
    Ok(())
}

/// V2. Where does the level-3 Hausdorff of terrain 64x64 come from? Worst sample per direction,
/// its distance to the terrain's xz border, and the claimed errors of the level-2 groups.
#[test]
fn v2_where_is_the_error() -> Result<()> {
    let geo = terrain(64)?;
    let v = geo.vertices();
    let orig: Vec<[Vec3; 3]> = geo
        .indices()
        .as_chunks::<3>()
        .0
        .iter()
        .map(|t| t.map(|i| Vec3::from(v[i as usize].position)))
        .collect();
    let vg = geo.virtualized(CLUSTER)?;
    let dag = vg.dag().context("dag")?;
    let half = TERRAIN_EXTENT * 0.5;
    for lvl in [2u16, 3, 4] {
        let mut t: Vec<[Vec3; 3]> = Vec::with_capacity(1024);
        for c in dag.clusters.iter().filter(|c| c.lod_level == lvl) {
            t.extend(decode_cluster(dag, c));
        }
        // worst original vertex -> level distance
        let mut worst = (0.0_f32, Vec3::ZERO);
        for tri in &orig {
            for &p in tri {
                let d = t
                    .iter()
                    .map(|q| point_tri_dist2(p, q[0], q[1], q[2]))
                    .fold(f32::INFINITY, f32::min)
                    .sqrt();
                if d > worst.0 {
                    worst = (d, p);
                }
            }
        }
        let border = (half - worst.1.x.abs()).min(half - worst.1.z.abs());
        let claimed = dag
            .groups
            .iter()
            .filter(|g| g.lod_level + 1 == lvl)
            .map(|g| g.error)
            .fold(0.0_f32, f32::max);
        // open (unmatched) directed edges of the level: are any interior?
        let mut dir: std::collections::HashMap<(BitPos, BitPos), i32> =
            std::collections::HashMap::with_capacity(t.len() * 3);
        for q in &t {
            let p = q.map(bits);
            for e in 0..3 {
                *dir.entry((p[e], p[(e + 1) % 3])).or_insert(0) += 1;
            }
        }
        let mut open_far = 0usize;
        let mut max_in = 0.0_f32;
        for (&(a, b), &n) in &dir {
            if n > dir.get(&(b, a)).copied().unwrap_or(0) {
                let pa = Vec3::new(f32::from_bits(a[0]), f32::from_bits(a[1]), f32::from_bits(a[2]));
                let pb = Vec3::new(f32::from_bits(b[0]), f32::from_bits(b[1]), f32::from_bits(b[2]));
                let m = (pa + pb) * 0.5;
                let inset = (half - m.x.abs()).min(half - m.z.abs());
                max_in = max_in.max(inset);
                if inset > 1.0 {
                    open_far += 1;
                }
            }
        }
        println!(
            "L{lvl}: {} tris; worst orig->level {:.2} m at ({:.1}, {:.1}, {:.1}), {:.1} m from the xz border; max claimed error of L{} groups {:.2} m; open edges > 1 m inside the border {open_far}, max inset {max_in:.1} m",
            t.len(),
            worst.0,
            worst.1.x,
            worst.1.y,
            worst.1.z,
            border,
            lvl - 1,
            claimed
        );
    }
    Ok(())
}

/// X. `ClusterDag::upper_bound_cut` / `upper_bound_band` size the per-view cluster and index
/// buffers (`gpu.rs` `max_dag_cut_*`); a bound below the real cut drops clusters (holes).
/// Replays the `gpu.rs` min/max error derivation (identity instance) and counts, per eye,
/// the real hard cut and the real crossfade cut (rank interval non-empty, width 0.1).
#[test]
fn x_cut_upper_bound() -> Result<()> {
    let smooth = |e0: f32, e1: f32, x: f32| {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    for (name, geo) in [
        ("terrain 300x300", terrain(300)?),
        ("garden_ground(0,0) 56x56", garden_ground(0., 0.)?),
        ("sphere r2.5 48x32", Geometry::sphere_geometry(2.5, 48, 32)?),
    ] {
        let vg = geo.virtualized(CLUSTER)?;
        let dag = vg.dag().context("dag")?;
        let root = dag.groups[0].sphere;
        let r = root.radius;
        let c0 = root.center_vec();
        let lod = 935.0_f32;
        let z_near = 1e-3 * r;
        let width = 0.1_f32;
        let full = 1.0 + 2.0 * width;
        let (mut n, mut viol_hard, mut viol_fade) = (0usize, 0usize, 0usize);
        let mut slack: Vec<f64> = Vec::with_capacity(512);
        let mut seed = 0x1234_5678_9ABC_DEF0_u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f32 / (1u64 << 53) as f32
        };
        for _ in 0..300 {
            let dir = Vec3::new(rnd() * 2.0 - 1.0, rnd() * 2.0 - 1.0, rnd() * 2.0 - 1.0)
                .normalize_or(Vec3::Y);
            let k = 0.05 * (1000.0_f32).powf(rnd());
            let eye = c0 + dir * (k * r);
            // gpu.rs: perspective min/max distance from the root sphere, x0.98 / x1.02 guards.
            let wr = r * 1.02;
            let d = c0.distance(eye);
            let (mn, mx) = ((d - wr).max(0.0), d + 2.0 * wr);
            let (lo, hi) = (mn * 0.98 / lod, mx * 1.02 / lod);
            let (ub_c, ub_t) = dag.upper_bound_cut(lo, hi, true);
            let (ubf_c, ubf_t) = dag.upper_bound_band(lo, hi * full, true);
            let hard = cut(dag, eye, lod, z_near);
            let hard_t: u32 = hard.iter().map(|&ci| u32::from(dag.clusters[ci].tri_count)).sum();
            // Crossfade ranks (dag_cull.glsl group_rank), identity instance.
            let rank: Vec<u32> = dag
                .groups
                .iter()
                .enumerate()
                .map(|(gid, g)| {
                    if gid == 0 {
                        return 255;
                    }
                    if !vela::dag::dag_group_refines(g.sphere, g.error, eye, lod, z_near, false) {
                        return 0;
                    }
                    if vela::dag::dag_group_refines(g.sphere, g.error / full, eye, lod, z_near, false) {
                        return 255;
                    }
                    let dd = z_near.max(g.sphere.center_vec().distance(eye) - g.sphere.radius);
                    (255.0 * smooth(1.0, full, g.error * lod / dd)).round() as u32
                })
                .collect();
            let (mut fc, mut ft) = (0u32, 0u32);
            for c in &dag.clusters {
                let high = rank[c.storage_group as usize];
                let low = if c.generating_group == INVALID_GROUP {
                    0
                } else {
                    rank[c.generating_group as usize]
                };
                if high > 0 && low < high {
                    fc += 1;
                    ft += u32::from(c.tri_count);
                }
            }
            n += 1;
            if hard.len() as u32 > ub_c || hard_t > ub_t {
                viol_hard += 1;
            }
            if fc > ubf_c || ft > ubf_t {
                viol_fade += 1;
            }
            slack.push(f64::from(ub_t) / f64::from(hard_t.max(1)));
        }
        println!(
            "{name}: {n} eyes; hard cut above bound {viol_hard}; crossfade cut above band bound {viol_fade}; bound/actual tris median {:.2} p90 {:.2} max {:.2}",
            pct(&mut slack, 0.5),
            pct(&mut slack, 0.9),
            pct(&mut slack, 1.0)
        );
    }
    Ok(())
}

/// Y. Packing limits: local indices are 9 bits, `GpuClusterMeta::pack_counts` and the 128-thread
/// compaction workgroup assume `tri_count <= 128`, `vert_count <= 256`.
#[test]
fn y_cluster_limits() -> Result<()> {
    let mut all = meshes()?;
    all.push(("garden x2 reversed".into(), duplicated_faces(&garden_ground(0., 0.)?)?));
    all.push(("terrain 300".into(), terrain(300)?));
    for (name, geo) in all {
        let vg = geo.virtualized(CLUSTER)?;
        let dag = vg.dag().context("dag")?;
        let mt = dag.clusters.iter().map(|c| c.tri_count).max().unwrap_or(0);
        let mv = dag.clusters.iter().map(|c| c.vert_count).max().unwrap_or(0);
        let over = dag
            .clusters
            .iter()
            .filter(|c| c.tri_count > 128 || c.vert_count > 256)
            .count();
        println!("{name}: max tris {mt}, max verts {mv}, clusters over limits {over}");
    }
    Ok(())
}

/// Z. Screen-space triangle sizes of real cuts (1920x1080, 60 deg vfov, 1 px error budget,
/// `lod_scale = 1080 / (2 tan 30) = 935`): how much of the hardware raster load is micro-triangles
/// (bound for a software rasterizer path). First-person and aerial views of terrain 1500.
#[test]
fn z_screen_triangle_sizes() -> Result<()> {
    let geo = terrain(1500)?;
    let vg = geo.virtualized(CLUSTER)?;
    let dag = vg.dag().context("dag")?;
    let (w, h) = (1920.0_f32, 1080.0_f32);
    let f = 1.0 / (30.0_f32.to_radians()).tan();
    let lod = h * 0.5 * f;
    for (label, eye, target) in [
        ("first-person 1.7 m", Vec3::new(0.0, terrain_ground(0.0, 0.0) + 1.7, 0.0), Vec3::new(500.0, terrain_ground(500.0, 0.0), 0.0)),
        ("aerial 300 m", Vec3::new(-400.0, 300.0, -400.0), Vec3::new(200.0, 0.0, 200.0)),
    ] {
        let fwd = (target - eye).normalize();
        let right = fwd.cross(Vec3::Y).normalize();
        let up = right.cross(fwd);
        let aspect = w / h;
        let set = cut(dag, eye, lod, 0.1);
        let mut areas: Vec<f64> = Vec::with_capacity(400_000);
        for &ci in &set {
            for t in decode_cluster(dag, &dag.clusters[ci]) {
                let s = t.map(|p| {
                    let d = p - eye;
                    let z = d.dot(fwd);
                    let (x, y) = (d.dot(right), d.dot(up));
                    (
                        z,
                        Vec2::new(
                            (x / z * f / aspect * 0.5 + 0.5) * w,
                            (y / z * f * 0.5 + 0.5) * h,
                        ),
                    )
                });
                if s.iter().any(|(z, _)| *z <= 0.1) {
                    continue;
                }
                let (mn, mx) = (
                    s[0].1.min(s[1].1).min(s[2].1),
                    s[0].1.max(s[1].1).max(s[2].1),
                );
                if mx.x < 0.0 || mx.y < 0.0 || mn.x > w || mn.y > h {
                    continue;
                }
                let a = ((s[1].1 - s[0].1).perp_dot(s[2].1 - s[0].1) * 0.5).abs();
                areas.push(f64::from(a));
            }
        }
        let n = areas.len() as f64;
        let median = pct(&mut areas, 0.5);
        let share = |lim: f64| 100.0 * areas.iter().filter(|&&a| a < lim).count() as f64 / n;
        println!(
            "{label}: cut {} clusters; {} on-screen tris; area px^2 median {median:.2}; share < 0.5 px^2 {:.1}%, < 1 {:.1}%, < 4 {:.1}%, < 16 {:.1}%",
            set.len(),
            areas.len(),
            share(0.5),
            share(1.0),
            share(4.0),
            share(16.0)
        );
    }
    Ok(())
}
