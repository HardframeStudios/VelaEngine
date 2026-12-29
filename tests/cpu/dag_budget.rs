//! Packing and demand must agree with the cluster and pixel budgets.
#![cfg(feature = "virtual-geometry")]

use anyhow::{Context, Result};
use vela::{
    dag::{self, INVALID_GROUP},
    prelude::*,
    view::lod::dag_demand_scale,
};

#[test]
fn spatial_leaves_are_full_compact_and_lossless() -> Result<()> {
    let grid = Geometry::surface(56, 56, |u, v| Vertex::new(Vec3::new(u, 0., v), Vec3::Y))?;
    for max_vertices in [32, 256] {
        let cfg = DagBuildConfig {
            max_triangles: 128,
            max_vertices,
            ..Default::default()
        };
        let (leaves, indices, flat) =
            dag::build_lod0_meshlets(grid.vertices(), grid.indices(), grid.bounds(), cfg);
        assert_eq!(indices.len(), grid.indices().len());
        assert!(
            flat.gpu_clusters
                .iter()
                .all(|c| c.vert_count <= max_vertices && c.tri_count <= 128)
        );
        let mut seen = vec![false; indices.len() / 3];
        for (tri, &source) in indices
            .as_chunks::<3>()
            .0
            .iter()
            .zip(flat.source_triangles.context("triangle IDs")?.iter())
        {
            let id = source as usize;
            assert_eq!(tri, &grid.indices().as_chunks::<3>().0[id]);
            assert!(!std::mem::replace(&mut seen[id], true));
        }
        assert!(seen.into_iter().all(|v| v));
        if max_vertices == 256 {
            assert_eq!(leaves.len(), 49);
            let disk = (1.0 / (49.0 * std::f32::consts::PI)).sqrt();
            let ratio = leaves.iter().map(|m| m.sphere.radius / disk).sum::<f32>() / 49.;
            assert!(ratio < 1.65, "radius/disk = {ratio}");
        }
    }
    Ok(())
}

#[test]
fn ortho_scratch_counts_both_sides_of_the_fade() -> Result<()> {
    let g = Geometry::sphere_geometry(2., 32, 24)?.virtualized(64)?;
    let dag = g.dag().context("DAG")?;
    for width in [0., 0.1, 0.5] {
        let scale = dag_demand_scale(935., width);
        let full = 1. + 2. * width;
        assert!((scale / full - 935.).abs() < 0.001);
        for group in &dag.groups {
            let lo = group.error / full;
            let hi = group.error;
            for immediate in [false, true] {
                let mut expected = (0, 0);
                for c in &dag.clusters {
                    let storage = dag.groups[c.storage_group as usize].error;
                    if (storage == f32::MAX || storage > lo)
                        && (!immediate
                            || c.generating_group == INVALID_GROUP
                            || dag.groups[c.generating_group as usize].error <= hi)
                    {
                        expected.0 += 1;
                        expected.1 += u32::from(c.tri_count);
                    }
                }
                assert_eq!(dag.orthographic_cut_bound(lo, hi, immediate), expected);
            }
        }
    }
    Ok(())
}

#[test]
fn orthographic_cut_bound_saturates_malformed_cut_events() {
    use vela::dag::{ClusterDag, CutEvent};

    let mut dag = ClusterDag {
        leaf_clusters: 2,
        leaf_triangles: 10,
        cut_events: vec![
            CutEvent {
                error: 1.0,
                stored: [100, 500],
                generated: [1, 5],
            },
            CutEvent {
                error: 2.0,
                stored: [100, 500],
                generated: [u32::MAX, u32::MAX],
            },
        ],
        ..ClusterDag::default()
    };
    assert_eq!(dag.orthographic_cut_bound(1.0, 1.0, true), (0, 0));
    assert_eq!(
        dag.orthographic_cut_bound(0.5, 2.0, true),
        (u32::MAX, u32::MAX)
    );
    dag.leaf_clusters = u32::MAX;
    dag.leaf_triangles = u32::MAX;
    assert_eq!(
        dag.orthographic_cut_bound(1.0, 2.0, true),
        (u32::MAX - 100, u32::MAX - 500)
    );
}

#[test]
fn cut_subtracts_retired_triangles_before_clamping() {
    use vela::dag::{ClusterDag, CutEvent};

    let dag = ClusterDag {
        leaf_clusters: 40_000_000,
        leaf_triangles: 3_000_000_000,
        cut_events: vec![CutEvent {
            error: 1.,
            stored: [30_000_000, 2_500_000_000],
            generated: [18_000_000, 1_500_000_000],
        }],
        ..ClusterDag::default()
    };
    assert_eq!(dag.orthographic_cut_bound(1., 1., true).1, 2_000_000_000);
}

#[test]
fn cut_recovers_a_saturated_storage_prefix() {
    use vela::dag::{ClusterDag, CutEvent, DagGroup};

    let dag = ClusterDag {
        leaf_triangles: 3_000_000_000,
        groups: vec![
            DagGroup {
                error: 1.,
                tri_count: 2_250_000_000,
                ..Default::default()
            };
            2
        ],
        cut_events: vec![CutEvent {
            error: 1.,
            stored: [0, u32::MAX],
            generated: [0, 2_000_000_000],
        }],
        ..ClusterDag::default()
    };
    assert_eq!(dag.orthographic_cut_bound(1., 1., true).1, 500_000_000);
}
