//! Kernels of the DAG simplifier against their plain references.
#![cfg(feature = "virtual-geometry")]

use anyhow::{Result, ensure};
use vela::dag::simplify::{
    BATCH, EdgeHeap, FaceRun, LOCKED_FACE_HEIGHT, NearFaces, SheetTally, SimplifyWorkspace,
    SurfaceGrid, TriangleBatch, can_collapse_topological, closest_distances2,
    closest_point_on_triangle,
};
use vela::prelude::*;

/// Uniform in `0..1`, the same on every run.
pub struct Dice(pub u64);
impl Dice {
    pub fn roll(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn point(&mut self, scale: f32) -> Vec3 {
        Vec3::new(self.roll(), self.roll(), self.roll()) * scale
    }
}

#[test]
fn batched_triangle_distances_have_the_bits_of_the_scalar_reference() -> Result<()> {
    let mut dice = Dice(7);
    let mut faces = NearFaces::default();
    for round in 0..400 {
        // Slivers and points far outside reach every region of a triangle.
        let stretch = if round % 3 == 0 { 0.01 } else { 1.0 };
        let mut batch = TriangleBatch::default();
        let mut run = faces.begin();
        let corners: Vec<[Vec3; 3]> = (0..BATCH)
            .map(|_| {
                let a = dice.point(4.0);
                [a, a + dice.point(2.0) * stretch, a + dice.point(2.0)]
            })
            .collect();
        for (lane, &face) in corners.iter().enumerate() {
            batch.set(lane, face);
            faces.push(&mut run, lane as u32, face);
        }
        let p = dice.point(8.0) - Vec3::splat(2.0);
        let near = closest_distances2(p, &batch);
        let mut best = (f32::INFINITY, 0, [0.0; 3]);
        for (lane, &[a, b, c]) in corners.iter().enumerate() {
            let (q, lam) = closest_point_on_triangle(p, a, b, c);
            let d2 = q.distance_squared(p);
            ensure!(
                near.d2[lane].to_bits() == d2.to_bits(),
                "distance of lane {lane}"
            );
            for k in 0..3 {
                ensure!(
                    near.lam[k][lane].to_bits() == lam[k].to_bits(),
                    "weight {k} of lane {lane}"
                );
            }
            if d2 < best.0 {
                best = (d2, lane as u32, lam);
            }
        }
        let mut found = f32::INFINITY;
        ensure!(faces.nearest(run, p, &mut found) == Some((best.1, best.2)));
        ensure!(found == best.0);
        ensure!(
            faces.nearest(run, p, &mut found).is_none(),
            "nothing is nearer than the nearest"
        );
    }
    ensure!(FaceRun::UNSET != faces.begin());
    Ok(())
}

#[test]
fn edge_heap_pops_by_cost_then_edge_after_moves_and_removals() -> Result<()> {
    let mut dice = Dice(11);
    let edges = 500usize;
    let mut heap = EdgeHeap::default();
    heap.reset(edges);
    let mut cost = vec![None; edges];
    for step in 0..6000 {
        let edge = (dice.roll() * edges as f32) as usize % edges;
        if step % 5 == 4 {
            heap.remove(edge as u32);
            cost[edge] = None;
        } else {
            // Few distinct costs, so that ties fall to the edge index.
            let bits = ((dice.roll() * 40.0) as u32 as f32).to_bits();
            heap.set(edge as u32, bits);
            cost[edge] = Some(bits);
        }
        if step % 7 == 6
            && let Some((edge, bits)) = heap.pop()
        {
            let least = cost
                .iter()
                .zip(0u32..)
                .filter_map(|(c, e)| c.map(|c| (c, e)))
                .min();
            ensure!(least == Some((bits, edge)), "pop at step {step}");
            cost[edge as usize] = None;
        }
    }
    let mut left: Vec<(u32, u32)> = cost
        .iter()
        .zip(0u32..)
        .filter_map(|(c, e)| c.map(|c| (c, e)))
        .collect();
    left.sort_unstable();
    for &(bits, edge) in &left {
        ensure!(heap.pop() == Some((edge, bits)));
    }
    ensure!(heap.pop().is_none());
    Ok(())
}

#[test]
fn grid_search_finds_the_nearest_face_of_a_folded_surface() -> Result<()> {
    let mut dice = Dice(3);
    // Two sheets over the same plane, faces of very different sizes.
    let faces: Vec<[Vec3; 3]> = (0..600)
        .map(|i| {
            let a = Vec3::new(
                dice.roll() * 30.0,
                (i % 2) as f32 * 3.0 + dice.roll(),
                dice.roll() * 30.0,
            );
            let size = if i % 9 == 0 { 6.0 } else { 0.8 };
            [a, a + dice.point(size), a + dice.point(size)]
        })
        .collect();
    let (lo, hi) = faces
        .iter()
        .flatten()
        .fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), &p| {
            (lo.min(p), hi.max(p))
        });
    let mut grid = SurfaceGrid::default();
    ensure!(grid.build(&faces, lo, hi, 1) > 0);
    for _ in 0..2000 {
        // Also from outside the grid.
        let p = dice.point(40.0) - Vec3::splat(5.0);
        let brute = faces
            .iter()
            .map(|&[a, b, c]| closest_point_on_triangle(p, a, b, c).0.distance_squared(p))
            .fold(f32::INFINITY, f32::min);
        let mut witness = u32::MAX;
        let found = grid.nearest2(&faces, p, f32::INFINITY, 0.0, &mut witness);
        ensure!(
            found.to_bits() == brute.to_bits(),
            "nearest of {p}: {found} against {brute}"
        );
        let [a, b, c] = faces[witness as usize];
        ensure!(closest_point_on_triangle(p, a, b, c).0.distance_squared(p) == found);
        // A seed nearer than every face stands.
        ensure!(grid.nearest2(&faces, p, brute * 0.5, 0.0, &mut witness) == brute * 0.5);
    }
    Ok(())
}

#[test]
fn a_sheet_keeps_its_axis_whatever_a_few_slivers_face() -> Result<()> {
    let tally = |faces: &[[Vec3; 3]]| {
        let mut sum = SheetTally::default();
        for &[a, b, c] in faces {
            let cross = (b - a).cross(c - a);
            sum.add(cross, cross.normalize_or_zero());
        }
        sum
    };
    // A tilted floor of two hundred faces.
    let mut floor: Vec<[Vec3; 3]> = (0..100)
        .flat_map(|i| {
            let at = |x: f32, z: f32| Vec3::new(x, 0.3 * x, z);
            let (x, z) = ((i % 10) as f32, (i / 10) as f32);
            let [p, q, r, s] = [
                at(x, z),
                at(x + 1.0, z),
                at(x + 1.0, z + 1.0),
                at(x, z + 1.0),
            ];
            [[p, r, q], [p, s, r]]
        })
        .collect();
    ensure!(tally(&floor).axis() == Some(1));
    // A face without area and an upright ear along a border have no say.
    floor.push([Vec3::ZERO, Vec3::X, Vec3::X * 2.0]);
    floor.push([Vec3::ZERO, Vec3::new(0.0, 0.02, 1.0), Vec3::Z * 2.0]);
    ensure!(tally(&floor).axis() == Some(1));
    let reversed: Vec<[Vec3; 3]> = floor.iter().map(|&[a, b, c]| [a, c, b]).collect();
    ensure!(
        tally(&reversed).axis() == Some(1),
        "a reversed copy is the same sheet"
    );
    // A wall as large as a sixteenth of the floor ends it.
    floor.push([Vec3::ZERO, Vec3::X * 3.6, Vec3::Y * 3.6]);
    ensure!(tally(&floor).axis().is_none());

    // A closed box faces every axis with two sides and stands along it with four.
    let cube = Geometry::box_geometry(1.0, 1.0, 1.0)?;
    ensure!(
        SheetTally::of_mesh(cube.vertices(), cube.indices(), 1)
            .axis()
            .is_none()
    );
    Ok(())
}

/// A fan of six faces around the free vertex 3, over the border `0 1 2` that
/// dips by `dip` at its middle vertex. `locked` are the vertices held.
pub fn fan_over_a_border(dip: f32, locked: &[usize]) -> SimplifyWorkspace {
    let corners = [
        [0.0, 0.0],
        [1.0, -dip],
        [2.0, 0.0],
        [1.0, 1.0],
        [2.0, 1.0],
        [1.0, 2.0],
        [0.0, 1.0],
    ];
    let tris = vec![
        [0, 1, 3],
        [1, 2, 3],
        [3, 2, 4],
        [3, 4, 5],
        [3, 5, 6],
        [0, 3, 6],
    ];
    let vertices = corners.len();
    // One wedge per position.
    let own: Vec<u32> = (0..vertices as u32).collect();
    SimplifyWorkspace {
        local_pos: corners.map(|[x, y]| Vec3::new(x, y, 0.0)).to_vec(),
        local_nrm: vec![Vec3::Z; vertices],
        local_locked: (0..vertices).map(|v| locked.contains(&v)).collect(),
        local_open: vec![false; vertices],
        local_vtris: own
            .iter()
            .map(|v| {
                (0u32..)
                    .zip(&tris)
                    .filter(|(_, t)| t.contains(v))
                    .map(|(ti, _)| ti)
                    .collect()
            })
            .collect(),
        local_canon: own.clone(),
        canon_head: own.clone(),
        wedge_next: own,
        tri_alive: vec![true; tris.len()],
        tri_fn: vec![Vec3::Z; tris.len()],
        tri_orig_fn: vec![Vec3::Z; tris.len()],
        tris,
        ..Default::default()
    }
}

#[test]
fn a_collapse_leaves_no_thin_face_between_three_locked_vertices() -> Result<()> {
    // Moving vertex 3 onto 2 turns the face `0 1 3` into the ear `0 1 2`.
    let onto = |ws: &SimplifyWorkspace| can_collapse_topological(ws, 3, 2, ws.local_pos[2]);
    let border = [0, 1, 2];
    // Its height over the border of length two is the dip of the middle vertex.
    let thin = LOCKED_FACE_HEIGHT * 2.0;
    ensure!(
        !onto(&fan_over_a_border(0.01, &border)),
        "an ear along a straight border"
    );
    ensure!(!onto(&fan_over_a_border(thin * 0.9, &border)));
    ensure!(
        onto(&fan_over_a_border(thin * 1.1, &border)),
        "an ear in a corner of the border"
    );
    ensure!(onto(&fan_over_a_border(0.5, &border)));
    // With a corner still free the face can be mended later.
    ensure!(onto(&fan_over_a_border(0.01, &[1, 2])));
    Ok(())
}

#[test]
fn meshlet_order_is_a_permutation_that_grows_one_connected_front() -> Result<()> {
    // An 8x8 quad patch (128 triangles) in a scrambled order, as the spatial
    // partition leaves it, plus one isolated triangle that must reseed.
    let mut tris: Vec<[u32; 3]> = Vec::with_capacity(128);
    for y in 0..8u32 {
        for x in 0..8u32 {
            let v = y * 9 + x;
            tris.push([v, v + 1, v + 10]);
            tris.push([v, v + 10, v + 9]);
        }
    }
    let mut dice = Dice(11);
    for i in (1..tris.len()).rev() {
        let j = ((dice.roll() * (i + 1) as f32) as usize).min(i);
        tris.swap(i, j);
    }
    tris[127] = [1000, 1001, 1002];

    let mut order = vela::dag::TriOrder::default();
    let perm = order.grow(tris.iter().copied()).to_vec();
    let mut sorted = perm.clone();
    sorted.sort_unstable();
    ensure!(
        sorted.iter().copied().eq(0..tris.len() as u8),
        "not a permutation: {perm:?}"
    );

    let mut seen = std::collections::HashSet::with_capacity(256);
    let mut reseeds = 0;
    for &t in &perm {
        let tri = tris[usize::from(t)];
        if !seen.is_empty() && !tri.iter().any(|v| seen.contains(v)) {
            reseeds += 1;
        }
        seen.extend(tri);
    }
    ensure!(
        reseeds == 1,
        "expected one reseed for the isolated triangle, got {reseeds}"
    );
    Ok(())
}

#[test]
fn morton_sort_is_stable_across_small_and_multiworker_buckets() {
    use vela::dag::{radix_sort_morton, sort_morton};

    // Descending secondary indices (like `morton_coarse_to_fine_order`) with ties.
    for n in [17usize, 64, 65, 128] {
        let mut items: Vec<(u32, u32)> = (0..n as u32)
            .rev()
            .map(|idx| ((idx / 4) * 3, idx))
            .collect();
        let mut expected = items.clone();
        expected.sort_by_key(|&(k, _)| k);
        radix_sort_morton(&mut items);
        assert_eq!(
            items, expected,
            "radix_sort_morton stability mismatch at n={n}"
        );
    }

    // >= 65_536 items with sparse <= 64 top-byte buckets containing equal keys.
    let mut single = Vec::with_capacity(66_000);
    for i in 0..65_536u32 {
        single.push(((i & 0x3FFF) << 2, i));
    }
    // Sparse bucket (top byte 255) has 40 items with heavy key ties.
    for i in 0..40u32 {
        let key = (255u32 << 22) | ((i / 5) * 7);
        single.push((key, 100_000 - i));
    }
    let mut parallel = single.clone();
    sort_morton(&mut single, 1);
    sort_morton(&mut parallel, 4);
    assert_eq!(
        single, parallel,
        "sort_morton differed between 1 and 4 workers"
    );
}
