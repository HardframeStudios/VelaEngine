//! Regression coverage for mirrored sheets, forced stalls and sampled cut errors.
use anyhow::{Context, Result};
use std::collections::HashMap;
use vela::{
    dag::{DAG_GROUP_SIZE, INVALID_GROUP, dag_group_refines},
    prelude::*,
};

fn assert_sheet_cut(dag: &ClusterDag, eye: Vec3, scale: f32, double: bool) {
    let mut area = [0.0_f64; 2];
    let mut edges = HashMap::new();
    let refines = |id: u32| {
        let g = &dag.groups[id as usize];
        dag_group_refines(g.sphere, g.error, eye, scale, 0.01, false)
    };
    for (ci, c) in dag.clusters.iter().enumerate() {
        if !refines(c.storage_group)
            || (c.generating_group != INVALID_GROUP && refines(c.generating_group))
        {
            continue;
        }
        let vertices = dag.decode_cluster_vertices(ci, &[]);
        let first = c.tri_offset as usize;
        for &packed in &dag.local_tris[first..first + c.tri_count as usize] {
            let tri = [0, 9, 18].map(|shift| vertices[((packed >> shift) & 511) as usize]);
            let [a, b, c] = tri.map(|v| Vec3::from(v.position));
            let signed = (b - a).cross(c - a).z;
            assert!(tri.iter().all(|v| v.normal[2] * signed > 0.0));
            let side = usize::from(signed < 0.0);
            area[side] += 0.5 * f64::from(signed.abs());
            // Count each sheet separately: an unmatched edge on one side
            // must not be hidden by its opposite-winding twin.
            for (p, q) in [(a, b), (b, c), (c, a)] {
                if (p.x == q.x && (p.x == 0.0 || p.x == 1.0))
                    || (p.y == q.y && (p.y == 0.0 || p.y == 1.0))
                {
                    continue;
                }
                let a = p.to_array().map(f32::to_bits);
                let b = q.to_array().map(f32::to_bits);
                *edges.entry((side, a.min(b), a.max(b))).or_insert(0_i32) +=
                    if a < b { 1 } else { -1 };
            }
        }
    }
    assert!(edges.values().all(|&balance| balance == 0));
    assert!((area[0] - 1.0).abs() < 1e-5, "{area:?}");
    assert!(
        (area[1] - if double { 1.0 } else { 0.0 }).abs() < 1e-5,
        "{area:?}"
    );
}

#[test]
fn open_heightfield_and_opposite_sheet_reduce_without_cut_cracks() -> Result<()> {
    let base = Geometry::surface(32, 32, |u, v| {
        let z = 0.02 * (u * 9.0).sin() * (v * 8.0).cos();
        Vertex::new(Vec3::new(u, v, z), Vec3::Z)
    })?;
    for double in [false, true] {
        let mut vertices = base.vertices().to_vec();
        let mut indices = base.indices().to_vec();
        if double {
            let offset = vertices.len() as u32;
            vertices.extend(
                base.vertices()
                    .iter()
                    .map(|v| Vertex::new(v.position.into(), -Vec3::Z)),
            );
            for &[a, b, c] in base.indices().as_chunks::<3>().0 {
                indices.extend([b + offset, a + offset, c + offset]);
            }
        }
        let geo = Geometry::new(vertices, indices)?.virtualized(64)?;
        let dag = geo.dag().context("missing sheet DAG")?;
        let first: u32 = dag
            .clusters
            .iter()
            .filter(|c| c.lod_level == 1)
            .map(|c| u32::from(c.tri_count))
            .sum();
        assert!(first > 0 && first * 4 < dag.leaf_triangles * 3);
        for step in -6..=16 {
            assert_sheet_cut(dag, Vec3::new(0.1, 0.2, 1.2), 2.0_f32.powi(step), double);
        }
    }
    Ok(())
}

#[test]
fn irreducible_multiplicity_is_pinned_once_in_bounded_pages() -> Result<()> {
    let vertices = [Vec3::ZERO, Vec3::X, Vec3::Y].map(|p| Vertex::new(p, Vec3::Z));
    let geo = Geometry::new(vertices.to_vec(), [0, 1, 2].repeat(80))?.virtualized(2)?;
    let dag = geo.dag().context("missing terminal DAG")?;
    assert_eq!(dag.max_lod, 0);
    assert_eq!(dag.pinned_group_count(), dag.groups.len());
    assert!(dag.groups.len() > 1);
    assert!(
        dag.groups
            .iter()
            .all(|g| (1..=DAG_GROUP_SIZE).contains(&usize::from(g.cluster_count)))
    );
    assert_eq!(dag.groups.iter().map(|g| g.tri_count).sum::<u32>(), 80);
    assert_eq!(dag.upper_bound_cut(1e8, 1e8, true).1, 80);
    Ok(())
}

#[test]
fn pruning_charges_the_gap_to_surviving_geometry() -> Result<()> {
    let vertices = [
        Vec3::ZERO,
        Vec3::X,
        Vec3::Y,
        Vec3::X * 10.0,
        Vec3::X * 10.25,
        Vec3::new(10.0, 0.25, 0.0),
    ]
    .map(|p| Vertex::new(p, Vec3::Z));
    let geo = Geometry::new(vertices.to_vec(), (0..6).collect())?.virtualized(1)?;
    let dag = geo.dag().context("missing disconnected DAG")?;
    assert_eq!(dag.groups[0].tri_count, 1);
    assert!(dag.max_child_error >= 9.25 - dag.lattice.quantum);
    Ok(())
}
