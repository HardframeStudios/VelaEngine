//! Shared helpers for the virtual-geometry CPU-build audit PoCs: example meshes, a DAG
//! decoder, the GPU cut rule, a positional crack counter and a counting allocator.

use std::{
    alloc::{GlobalAlloc, Layout, System},
    collections::{HashMap, HashSet},
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
};
use vela::{
    dag::{ClusterDag, DagCluster, INVALID_GROUP, dag_group_refines, unpack_quantized_vertex},
    geometry::GeometryError,
    prelude::*,
};

// ---------------------------------------------------------------- allocation counter

pub struct Counting;
pub static COUNT_ON: AtomicBool = AtomicBool::new(false);
pub static ALLOCS: AtomicU64 = AtomicU64::new(0);
pub static REALLOCS: AtomicU64 = AtomicU64::new(0);
pub static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);

// SAFETY: every method forwards the unchanged layout/pointer to `System`; the counters are
// relaxed atomics that never touch the allocation itself.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if COUNT_ON.load(Ordering::Relaxed) {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(l.size() as u64, Ordering::Relaxed);
        }
        // SAFETY: forwarded verbatim.
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        if COUNT_ON.load(Ordering::Relaxed) {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(l.size() as u64, Ordering::Relaxed);
        }
        // SAFETY: forwarded verbatim.
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: forwarded verbatim.
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        if COUNT_ON.load(Ordering::Relaxed) {
            REALLOCS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(n as u64, Ordering::Relaxed);
        }
        // SAFETY: forwarded verbatim.
        unsafe { System.realloc(p, l, n) }
    }
}

pub fn count_reset() {
    ALLOCS.store(0, Ordering::Relaxed);
    REALLOCS.store(0, Ordering::Relaxed);
    ALLOC_BYTES.store(0, Ordering::Relaxed);
}
pub fn count_read() -> (u64, u64, u64) {
    (
        ALLOCS.load(Ordering::Relaxed),
        REALLOCS.load(Ordering::Relaxed),
        ALLOC_BYTES.load(Ordering::Relaxed),
    )
}

// ---------------------------------------------------------------- example meshes (copied verbatim)

pub const GARDEN_SIZE: f32 = 12.;
pub fn garden_height(x: f32, z: f32) -> f32 {
    let a = std::f32::consts::PI / GARDEN_SIZE;
    0.61 * (a * x).sin() * (a * z).cos()
        + 0.24 * (a * (x + z)).sin()
        + 0.054 * (a * 4. * x).sin() * (a * 3. * z).cos()
}
/// `examples/garden_sim/world.rs::ground`.
pub fn garden_ground(x: f32, z: f32) -> Result<Geometry, GeometryError> {
    Geometry::surface(56, 56, |u, v| {
        let dx = u * GARDEN_SIZE;
        let dz = (1. - v) * GARDEN_SIZE;
        let (a, b) = (x + dx, z + dz);
        let y = garden_height(a, b);
        let n = Vec3::new(
            y - garden_height(a + 0.03, b),
            0.03,
            y - garden_height(a, b + 0.03),
        )
        .normalize();
        Vertex::new(Vec3::new(dx, y, dz), n)
    })
}
/// `examples/garden_sim/horizon.rs::noise`.
pub fn noise(x: f32, z: f32) -> f32 {
    let sample = |i: i32, j: i32| {
        let mut h = (i as u32).wrapping_mul(0x9e3779b9) ^ (j as u32).wrapping_mul(0x85ebca6b);
        h = (h ^ (h >> 16)).wrapping_mul(0x7feb352d);
        (h ^ (h >> 15)) as f32 / u32::MAX as f32
    };
    let smooth = |t: f32| t * t * (3. - 2. * t);
    let u = smooth(x - x.floor());
    let v = smooth(z - z.floor());
    let (a, b) = (x.floor() as i32, z.floor() as i32);
    let row = |k| sample(a, k) * (1. - u) + sample(a + 1, k) * u;
    row(b) * (1. - v) + row(b + 1) * v
}
pub fn granite(x: f32, z: f32, seed: f32) -> f32 {
    let t = (1. - x * x - z * z).max(0.);
    let ridge = noise(3. * x + seed, 3. * z);
    let fracture = (noise(8. * x, 8. * z + seed) - 0.5).abs();
    -0.32
        + t.powf(0.42)
            * (1.08 + 0.69 * ridge + 0.28 * fracture + 0.085 * noise(17. * x + seed, 17. * z))
}
/// `examples/garden_sim/bedrock.rs::outcrop`.
pub fn outcrop(seed: f32) -> Result<Geometry, GeometryError> {
    Geometry::surface(40, 40, |u, v| {
        let x = 2. * u - 1.;
        let z = 1. - 2. * v;
        let y = granite(x, z, seed);
        let dx = granite(x + 0.012, z, seed) - granite(x - 0.012, z, seed);
        let dz = granite(x, z + 0.012, seed) - granite(x, z - 0.012, seed);
        Vertex::new(
            Vec3::new(1.7 * x, y, 1.3 * z),
            Vec3::new(-dx / 1.7, 0.024, -dz / 1.3).normalize(),
        )
    })
}
pub const TERRAIN_EXTENT: f32 = 1600.0;
pub fn terrain_ground(x: f32, z: f32) -> f32 {
    70.0 * (x * 0.011).sin() * (z * 0.009).cos()
        + 22.0 * (x * 0.031 + z * 0.027).sin()
        + 5.0 * (x * 0.09).cos() * (z * 0.11).sin()
}
/// `examples/terrain.rs::build_terrain` (default `--size 1500`).
pub fn terrain(size: u32) -> Result<Geometry, GeometryError> {
    Geometry::surface(size, size, |u, v| {
        let (x, z) = ((u - 0.5) * TERRAIN_EXTENT, (v - 0.5) * TERRAIN_EXTENT);
        let e = 0.5;
        let slope = Vec3::new(
            terrain_ground(x - e, z) - terrain_ground(x + e, z),
            2.0 * e,
            terrain_ground(x, z - e) - terrain_ground(x, z + e),
        );
        Vertex::new(Vec3::new(x, terrain_ground(x, z), z), slope.normalize())
    })
}

/// Same triangles, one vertex per corner with the face normal (flat-shaded / hard-edged asset).
pub fn unweld_flat(g: &Geometry) -> Result<Geometry, GeometryError> {
    let v = g.vertices();
    let tris = g.indices().as_chunks::<3>().0;
    let mut verts = Vec::with_capacity(tris.len() * 3);
    let mut idx = Vec::with_capacity(tris.len() * 3);
    for t in tris {
        let p = [
            Vec3::from(v[t[0] as usize].position),
            Vec3::from(v[t[1] as usize].position),
            Vec3::from(v[t[2] as usize].position),
        ];
        let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or(Vec3::Y);
        for q in p {
            idx.push(verts.len() as u32);
            verts.push(Vertex::new(q, n));
        }
    }
    Geometry::new(verts, idx)
}

/// Cube of side 2 with every face cut into `n x n` quads; corners shared inside a face,
/// duplicated (different normal) along the 12 hard edges.
pub fn hard_box(n: u32) -> Result<Geometry, GeometryError> {
    let faces: [(Vec3, Vec3, Vec3); 6] = [
        (Vec3::X, Vec3::Z, Vec3::Y),
        (Vec3::NEG_X, Vec3::Y, Vec3::Z),
        (Vec3::Y, Vec3::X, Vec3::Z),
        (Vec3::NEG_Y, Vec3::Z, Vec3::X),
        (Vec3::Z, Vec3::Y, Vec3::X),
        (Vec3::NEG_Z, Vec3::X, Vec3::Y),
    ];
    let side = n as usize + 1;
    let mut verts = Vec::with_capacity(6 * side * side);
    let mut idx = Vec::with_capacity(6 * (n * n * 6) as usize);
    for (nrm, a, b) in faces {
        // Orient (a, b) so a x b == nrm (outward CCW winding).
        let (a, b) = if a.cross(b).dot(nrm) > 0.0 {
            (a, b)
        } else {
            (b, a)
        };
        let base = verts.len() as u32;
        for j in 0..side {
            for i in 0..side {
                let s = i as f32 / n as f32 * 2.0 - 1.0;
                let t = j as f32 / n as f32 * 2.0 - 1.0;
                verts.push(Vertex::new(nrm + a * s + b * t, nrm));
            }
        }
        for j in 0..n {
            for i in 0..n {
                let p00 = base + j * (n + 1) + i;
                let p10 = p00 + 1;
                let p01 = p00 + n + 1;
                let p11 = p01 + 1;
                idx.extend([p00, p10, p11, p00, p11, p01]);
            }
        }
    }
    Geometry::new(verts, idx)
}

pub fn scaled(g: &Geometry, s: f32, offset: Vec3) -> Result<Geometry, GeometryError> {
    let verts = g
        .vertices()
        .iter()
        .map(|v| Vertex::new(Vec3::from(v.position) * s + offset, Vec3::from(v.normal)))
        .collect();
    Geometry::new(verts, g.indices().to_vec())
}

// ---------------------------------------------------------------- DAG decode / cut

pub fn decode_cluster(dag: &ClusterDag, c: &DagCluster) -> Vec<[Vec3; 3]> {
    let mut out = Vec::with_capacity(c.tri_count as usize);
    let vw = c.vert_word_offset as usize;
    if !c.quantized || vw + 4 > dag.vert_words.len() {
        return out;
    }
    let hdr = [
        dag.vert_words[vw],
        dag.vert_words[vw + 1],
        dag.vert_words[vw + 2],
        dag.vert_words[vw + 3],
    ];
    let vert = |lv: u32| -> Vec3 {
        let o = vw + 4 + lv as usize * 3;
        Vec3::from(
            unpack_quantized_vertex(
                hdr,
                [
                    dag.vert_words[o],
                    dag.vert_words[o + 1],
                    dag.vert_words[o + 2],
                ],
            )
            .position,
        )
    };
    for t in 0..c.tri_count as usize {
        let p = dag.local_tris[c.tri_offset as usize + t];
        out.push([vert(p & 511), vert((p >> 9) & 511), vert((p >> 18) & 511)]);
    }
    out
}

/// The exact `dag_cull.wesl::cut_and_cull_dag_groups` rule (identity transform, every group resident).
pub fn cut(dag: &ClusterDag, eye: Vec3, lod_scale: f32, z_near: f32) -> Vec<usize> {
    let mut out = Vec::with_capacity(256);
    for (gid, g) in dag.groups.iter().enumerate() {
        let refines =
            gid == 0 || dag_group_refines(g.sphere, g.error, eye, lod_scale, z_near, false);
        if !refines {
            continue;
        }
        let cs = g.first_cluster as usize;
        for ci in cs..cs + g.cluster_count as usize {
            let c = &dag.clusters[ci];
            if c.generating_group != INVALID_GROUP {
                let cg = &dag.groups[c.generating_group as usize];
                if dag_group_refines(cg.sphere, cg.error, eye, lod_scale, z_near, false) {
                    continue;
                }
            }
            out.push(ci);
        }
    }
    out
}

pub type BitPos = [u32; 3];
pub fn bits(p: Vec3) -> BitPos {
    let c = |v: f32| if v == 0.0 { 0 } else { v.to_bits() };
    [c(p.x), c(p.y), c(p.z)]
}

/// Positions of the open (unmatched) directed edges of the original mesh after lattice snap.
pub fn original_open_positions(geo: &Geometry, dag: &ClusterDag) -> HashSet<BitPos> {
    let v = geo.vertices();
    let mut dir: HashMap<(BitPos, BitPos), i32> = HashMap::with_capacity(geo.indices().len());
    for t in geo.indices().as_chunks::<3>().0 {
        let p = t.map(|i| bits(Vec3::from(dag.lattice.snap(v[i as usize].position))));
        if p[0] == p[1] || p[1] == p[2] || p[2] == p[0] {
            continue;
        }
        for e in 0..3 {
            *dir.entry((p[e], p[(e + 1) % 3])).or_insert(0) += 1;
        }
    }
    let mut out = HashSet::with_capacity(1024);
    for (&(a, b), &n) in &dir {
        if n > dir.get(&(b, a)).copied().unwrap_or(0) {
            out.insert(a);
            out.insert(b);
        }
    }
    out
}

#[derive(Default, Debug, Clone, Copy)]
pub struct CutStats {
    /// Number of clusters in the cut (printed through `Debug`).
    pub clusters: usize,
    pub tris: usize,
    /// Unmatched directed half-edges with at least one endpoint off the original open border.
    pub crack_half_edges: usize,
    /// Directed half-edges emitted twice or more (overlapping clusters).
    pub dup_half_edges: usize,
    pub area: f64,
}

pub fn cut_stats(dag: &ClusterDag, cut: &[usize], allowed_open: &HashSet<BitPos>) -> CutStats {
    let mut dir: HashMap<(BitPos, BitPos), i32> = HashMap::with_capacity(cut.len() * 400);
    let mut s = CutStats {
        clusters: cut.len(),
        ..Default::default()
    };
    for &ci in cut {
        for t in decode_cluster(dag, &dag.clusters[ci]) {
            s.tris += 1;
            s.area += f64::from((t[1] - t[0]).cross(t[2] - t[0]).length()) * 0.5;
            let p = t.map(bits);
            if p[0] == p[1] || p[1] == p[2] || p[2] == p[0] {
                continue;
            }
            for e in 0..3 {
                *dir.entry((p[e], p[(e + 1) % 3])).or_insert(0) += 1;
            }
        }
    }
    for (&(a, b), &n) in &dir {
        if n > 1 {
            s.dup_half_edges += (n - 1) as usize;
        }
        let back = dir.get(&(b, a)).copied().unwrap_or(0);
        if n > back && !(allowed_open.contains(&a) && allowed_open.contains(&b)) {
            s.crack_half_edges += (n - back) as usize;
        }
    }
    s
}

// ---------------------------------------------------------------- geometry distance

pub fn point_tri_dist2(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f32 {
    // Ericson, Real-Time Collision Detection 5.1.5.
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.length_squared();
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return bp.length_squared();
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (p - (a + ab * v)).length_squared();
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return cp.length_squared();
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (p - (a + ac * w)).length_squared();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (p - (b + (c - b) * w)).length_squared();
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    (p - (a + ab * v + ac * w)).length_squared()
}

/// One-sided sampled Hausdorff distance `max_{p in samples(src)} min_{t in dst} |p - t|`.
pub fn one_sided_hausdorff(src: &[[Vec3; 3]], dst: &[[Vec3; 3]]) -> f32 {
    if dst.is_empty() {
        return f32::INFINITY;
    }
    let boxes: Vec<(Vec3, Vec3)> = dst
        .iter()
        .map(|t| (t[0].min(t[1]).min(t[2]), t[0].max(t[1]).max(t[2])))
        .collect();
    let bary: [[f32; 3]; 7] = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        [0.5, 0.5, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
    ];
    let mut worst = 0.0_f32;
    for t in src {
        for b in &bary {
            let p = t[0] * b[0] + t[1] * b[1] + t[2] * b[2];
            let mut best = f32::INFINITY;
            for (k, d) in dst.iter().enumerate() {
                let (lo, hi) = boxes[k];
                let q = p.clamp(lo, hi);
                if q.distance_squared(p) >= best {
                    continue;
                }
                best = best.min(point_tri_dist2(p, d[0], d[1], d[2]));
            }
            worst = worst.max(best);
        }
    }
    worst.sqrt()
}

pub fn pct(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    let i = ((v.len() - 1) as f64 * q).round() as usize;
    v[i]
}
