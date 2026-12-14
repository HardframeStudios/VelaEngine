//! Audit PoCs for the GPU virtual-geometry runtime (`dag_cull.wesl`, `cluster_cull.wesl`,
//! `depth_pyramid.wesl`, streaming residency words). Each test is a CPU reference model that
//! replays the shader math in `f32` exactly as written and compares it with an exact answer.
//!
//! Run: `cargo test --release -j 6 --test audit_vg_gpu -- --nocapture --test-threads=1`

use anyhow::{Context, Result};
use vela::{
    dag::{ClusterDag, INVALID_GROUP, unpack_quantized_vertex},
    prelude::*,
};

// ---------------------------------------------------------------- helpers

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }
    fn dir(&mut self) -> [f64; 3] {
        loop {
            let v = [
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
            ];
            let l2 = dot64(v, v);
            if l2 > 1e-4 && l2 <= 1.0 {
                let s = 1.0 / l2.sqrt();
                return [v[0] * s, v[1] * s, v[2] * s];
            }
        }
    }
}

fn dot64(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn sub64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dot32(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross32(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Row-major 3x4 instance transform, the `Instance { a, b, c }` rows of the shaders.
#[derive(Clone, Copy)]
struct Inst {
    rows: [[f32; 4]; 3],
}
impl Inst {
    fn scale_translate(s: [f32; 3], t: [f32; 3]) -> Self {
        Self {
            rows: [
                [s[0], 0.0, 0.0, t[0]],
                [0.0, s[1], 0.0, t[1]],
                [0.0, 0.0, s[2], t[2]],
            ],
        }
    }
    /// `transform_point` in the shaders: `dot(inst.a, vec4(p, 1))` per row, evaluated left to right.
    fn point(&self, p: [f32; 3]) -> [f32; 3] {
        let r = |row: [f32; 4]| row[0] * p[0] + row[1] * p[1] + row[2] * p[2] + row[3];
        [r(self.rows[0]), r(self.rows[1]), r(self.rows[2])]
    }
    /// Same expression with every multiply-add contracted to an `fma` (what an optimising
    /// GPU compiler may emit for `dot(a, p4)`).
    fn point_fma(&self, p: [f32; 3]) -> [f32; 3] {
        let r = |row: [f32; 4]| row[2].mul_add(p[2], row[1].mul_add(p[1], row[0] * p[0])) + row[3];
        [r(self.rows[0]), r(self.rows[1]), r(self.rows[2])]
    }
    fn point64(&self, p: [f64; 3]) -> [f64; 3] {
        let r = |row: [f32; 4]| {
            f64::from(row[0]) * p[0]
                + f64::from(row[1]) * p[1]
                + f64::from(row[2]) * p[2]
                + f64::from(row[3])
        };
        [r(self.rows[0]), r(self.rows[1]), r(self.rows[2])]
    }
    /// `instance_stretch` in `dag_cull.wesl`.
    fn stretch(&self) -> f32 {
        let a = self.rows;
        let cx = [a[0][0], a[1][0], a[2][0]];
        let cy = [a[0][1], a[1][1], a[2][1]];
        let cz = [a[0][2], a[1][2], a[2][2]];
        let xx = dot32(cx, cx);
        let yy = dot32(cy, cy);
        let zz = dot32(cz, cz);
        let xy = dot32(cx, cy).abs();
        let xz = dot32(cx, cz).abs();
        let yz = dot32(cy, cz).abs();
        ((xx + xy + xz).max(xy + yy + yz).max(xz + yz + zz))
            .min(xx + yy + zz)
            .sqrt()
    }
}

/// `group_refines` in `dag_cull.wesl` (perspective branch), with a choice of `transform_point`.
/// `eye_lod` + `z_near_lod` of `DagCullParams`.
#[derive(Clone, Copy)]
struct LodView {
    eye: [f32; 3],
    lod: f32,
    z_near: f32,
}

fn group_refines(
    inst: &Inst,
    fma: bool,
    stretch: f32,
    sphere: [f32; 4],
    obj_error: f32,
    v: LodView,
) -> bool {
    let LodView { eye, lod, z_near } = v;
    if obj_error >= 1e29 {
        return true;
    }
    if obj_error <= 0.0 {
        return false;
    }
    let scaled_err = obj_error * stretch * lod;
    if scaled_err <= z_near {
        return false;
    }
    let p = [sphere[0], sphere[1], sphere[2]];
    let wc = if fma {
        inst.point_fma(p)
    } else {
        inst.point(p)
    };
    let wr = sphere[3] * stretch;
    let diff = [wc[0] - eye[0], wc[1] - eye[1], wc[2] - eye[2]];
    let d2 = dot32(diff, diff);
    let limit = scaled_err + wr;
    d2 < limit * limit
}

fn terrain(n: u32, extent: f32) -> Result<Geometry> {
    Ok(Geometry::surface(n, n, |u, v| {
        let (x, z) = ((u - 0.5) * extent, (v - 0.5) * extent);
        let k = 200.0 / extent;
        let y = 12.0 * (x * 0.04 * k).sin() * (z * 0.04 * k).cos()
            + 3.0 * (x * 0.11 * k + z * 0.09 * k).sin();
        let n = Vec3::new(
            -0.48 * k * (x * 0.04 * k).cos() * (z * 0.04 * k).cos()
                - 0.33 * k * (x * 0.11 * k + z * 0.09 * k).cos(),
            1.0,
            0.48 * k * (x * 0.04 * k).sin() * (z * 0.04 * k).sin()
                - 0.27 * k * (x * 0.11 * k + z * 0.09 * k).cos(),
        )
        .normalize();
        Vertex::new(Vec3::new(x, y, z), n)
    })?
    .virtualized(64)?)
}

/// Decoded local-space triangles of one DAG cluster (quantized clusters only).
fn cluster_tris(dag: &ClusterDag, ci: usize, out: &mut Vec<[[f32; 3]; 4]>) -> bool {
    out.clear();
    let c = &dag.clusters[ci];
    if !c.quantized {
        return false;
    }
    let vw = c.vert_word_offset as usize;
    let header = [
        dag.vert_words[vw],
        dag.vert_words[vw + 1],
        dag.vert_words[vw + 2],
        dag.vert_words[vw + 3],
    ];
    let v = |lv: u32| -> Vertex {
        let off = vw + 4 + lv as usize * 3;
        unpack_quantized_vertex(
            header,
            [
                dag.vert_words[off],
                dag.vert_words[off + 1],
                dag.vert_words[off + 2],
            ],
        )
    };
    for t in 0..c.tri_count as usize {
        let p = dag.local_tris[c.tri_offset as usize + t];
        let (a, b, d) = (v(p & 511), v((p >> 9) & 511), v((p >> 18) & 511));
        // 4th entry: summed vertex normal, the orientation `compute_normal_cone` uses.
        let n = [
            a.normal[0] + b.normal[0] + d.normal[0],
            a.normal[1] + b.normal[1] + d.normal[1],
            a.normal[2] + b.normal[2] + d.normal[2],
        ];
        out.push([a.position, b.position, d.position, n]);
    }
    true
}

fn unpack_snorm8(b: u32) -> f32 {
    (f32::from(b as u8 as i8) / 127.0).max(-1.0)
}

/// `is_backface_cone` in `dag_cull.wesl` (perspective branch). `radius_term` adds the
/// meshoptimizer bounding-sphere correction `+ radius` for the control run.
fn shader_cone_culls(
    inst: &Inst,
    world_center: [f32; 3],
    radius: f32,
    cone: u32,
    eye: [f32; 3],
    radius_term: bool,
) -> bool {
    let raw_cut = (cone >> 24) & 0xFF;
    if raw_cut == 127 {
        return false;
    }
    let axis_l = [
        unpack_snorm8(cone & 0xFF),
        unpack_snorm8((cone >> 8) & 0xFF),
        unpack_snorm8((cone >> 16) & 0xFF),
    ];
    let cutoff = unpack_snorm8(raw_cut);
    if cutoff >= 0.99 {
        return false;
    }
    let a = [inst.rows[0][0], inst.rows[0][1], inst.rows[0][2]];
    let b = [inst.rows[1][0], inst.rows[1][1], inst.rows[1][2]];
    let c = [inst.rows[2][0], inst.rows[2][1], inst.rows[2][2]];
    let cx = cross32(b, c);
    let cy = cross32(c, a);
    let cz = cross32(a, b);
    let det_sign = dot32(cx, a).signum();
    let raw = [
        dot32(cx, axis_l) * det_sign,
        dot32(cy, axis_l) * det_sign,
        dot32(cz, axis_l) * det_sign,
    ];
    let al2 = dot32(raw, raw);
    if al2 <= 1e-12 {
        return false;
    }
    let s = 1.0 / al2.sqrt();
    let axis_w = [raw[0] * s, raw[1] * s, raw[2] * s];
    let v = [
        world_center[0] - eye[0],
        world_center[1] - eye[1],
        world_center[2] - eye[2],
    ];
    let proj = dot32(v, axis_w);
    if radius_term {
        // meshopt_computeClusterBounds: dot(c - eye, axis) >= cutoff * |c - eye| + radius
        let wr = radius * inst.stretch();
        return proj >= cutoff * dot32(v, v).sqrt() + wr;
    }
    if proj <= 0.0 {
        return false;
    }
    proj * proj >= cutoff * cutoff * dot32(v, v)
}

// ---------------------------------------------------------------- PoC 1: cone cull

/// Counts clusters that the GPU cone test culls although at least one of their triangles
/// faces the eye (exact `f64` winding test, margin `cos > 1e-3`).
fn cone_violations(
    dag: &ClusterDag,
    inst: &Inst,
    eyes: &[[f64; 3]],
    radius_term: bool,
) -> (u64, u64, u64, u64) {
    cone_violations_in(dag, 0..dag.clusters.len(), inst, eyes, radius_term)
}

fn cone_violations_in(
    dag: &ClusterDag,
    range: std::ops::Range<usize>,
    inst: &Inst,
    eyes: &[[f64; 3]],
    radius_term: bool,
) -> (u64, u64, u64, u64) {
    let mut tris = Vec::with_capacity(128);
    let (mut tested, mut culled, mut wrong, mut lost_tris) = (0u64, 0u64, 0u64, 0u64);
    for ci in range {
        if !cluster_tris(dag, ci, &mut tris) {
            continue;
        }
        let c = &dag.clusters[ci];
        let wc = inst.point(c.center);
        // World triangles with the face normal oriented like `compute_normal_cone` orients it
        // (towards the summed vertex normal, in local space; det > 0 keeps the orientation).
        let mut wtris: Vec<([[f64; 3]; 3], f64)> = Vec::with_capacity(tris.len());
        for t in &tris {
            let l = [
                t[0].map(f64::from),
                t[1].map(f64::from),
                t[2].map(f64::from),
            ];
            let ln = cross64(sub64(l[1], l[0]), sub64(l[2], l[0]));
            let flip = if dot64(ln, t[3].map(f64::from)) < 0.0 {
                -1.0
            } else {
                1.0
            };
            wtris.push((
                [inst.point64(l[0]), inst.point64(l[1]), inst.point64(l[2])],
                flip,
            ));
        }
        for &e in eyes {
            let eye = [
                (f64::from(wc[0]) + e[0] * f64::from(c.radius)) as f32,
                (f64::from(wc[1]) + e[1] * f64::from(c.radius)) as f32,
                (f64::from(wc[2]) + e[2] * f64::from(c.radius)) as f32,
            ];
            tested += 1;
            if !shader_cone_culls(inst, wc, c.radius, c.cone, eye, radius_term) {
                continue;
            }
            culled += 1;
            let eye64 = eye.map(f64::from);
            let mut front = 0u64;
            for (t, flip) in &wtris {
                let n0 = cross64(sub64(t[1], t[0]), sub64(t[2], t[0]));
                let n = [n0[0] * flip, n0[1] * flip, n0[2] * flip];
                let to_eye = sub64(eye64, t[0]);
                let nl = dot64(n, n).sqrt();
                let el = dot64(to_eye, to_eye).sqrt();
                if nl > 0.0 && el > 0.0 && dot64(n, to_eye) > 1e-3 * nl * el {
                    front += 1;
                }
            }
            if front > 0 {
                wrong += 1;
                lost_tris += front;
            }
        }
    }
    (tested, culled, wrong, lost_tris)
}

#[test]
fn poc_cone_cull_center_without_radius() -> Result<()> {
    let geos = [
        ("terrain 96x96 / 200 m", terrain(96, 200.0)?),
        (
            "sphere r=2.5",
            Geometry::sphere_geometry(2.5, 48, 32)?.virtualized(64)?,
        ),
    ];
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    // Eyes at k * cluster radius from the cluster center, random directions.
    let mut eyes = Vec::with_capacity(8 * 48);
    for k in [0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 40.0] {
        for _ in 0..48 {
            let d = rng.dir();
            eyes.push([d[0] * k, d[1] * k, d[2] * k]);
        }
    }
    let insts = [
        ("identity", Inst::scale_translate([1.0, 1.0, 1.0], [0.0; 3])),
        (
            "scale (4,1,1)",
            Inst::scale_translate([4.0, 1.0, 1.0], [0.0; 3]),
        ),
    ];
    for (gname, geo) in &geos {
        let dag = geo.dag().context("virtualized geometry carries a DAG")?;
        for (iname, inst) in &insts {
            for (mode, radius_term) in [
                ("shader (center, no radius)", false),
                ("meshopt center + radius", true),
            ] {
                let (tested, culled, wrong, lost) = cone_violations(dag, inst, &eyes, radius_term);
                println!(
                    "cone | {gname:<22} | {iname:<14} | {mode:<27} | tested {tested:>7} culled {culled:>6} culled-but-front-facing {wrong:>5} ({:.2}% of culls) front tris lost {lost}",
                    100.0 * wrong as f64 / culled.max(1) as f64
                );
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- PoC 2: LOD prune monotonicity

/// For every non-root group G, places the eye on the ray from the tile (or root) sphere center
/// through G's center, at the f64 distance where G's refinement test flips, and sweeps a few
/// ulps around it. A violation is `refines(G) && !refines(tile)` (tile pruned while one of its
/// groups refines: its clusters are never visited and the coarser parent cluster skips itself)
/// or the same against the 1-cluster root shortcut (`root_sphere`, `max_child_error`).
fn lod_prune_violations(
    dag: &ClusterDag,
    inst: &Inst,
    lod: f32,
    fma: bool,
) -> (u64, u64, u64, u64) {
    let z_near = 0.1_f32;
    let stretch = inst.stretch();
    let root = dag.groups[0].sphere;
    let root4 = [root.center[0], root.center[1], root.center[2], root.radius];
    let (mut tile_tests, mut tile_bad, mut root_tests, mut root_bad) = (0u64, 0u64, 0u64, 0u64);
    for tile in &dag.tiles {
        let t4 = [
            tile.sphere.center[0],
            tile.sphere.center[1],
            tile.sphere.center[2],
            tile.sphere.radius,
        ];
        for gid in tile.group_start..tile.group_start + tile.group_count {
            let g = &dag.groups[gid as usize];
            if gid == 0 || g.error >= 1e29 {
                continue;
            }
            let g4 = [
                g.sphere.center[0],
                g.sphere.center[1],
                g.sphere.center[2],
                g.sphere.radius,
            ];
            for (outer, outer_err, is_tile) in [
                (t4, tile.max_group_error, true),
                (root4, dag.max_child_error, false),
            ] {
                if is_tile && outer_err >= 1e29 {
                    continue;
                }
                let oc = inst.point64(outer.map(f64::from)[..3].try_into().unwrap_or([0.0; 3]));
                let gc = inst.point64([f64::from(g4[0]), f64::from(g4[1]), f64::from(g4[2])]);
                let mut u = sub64(gc, oc);
                let ul = dot64(u, u).sqrt();
                if ul < 1e-9 {
                    u = [0.0, 1.0, 0.0];
                } else {
                    u = [u[0] / ul, u[1] / ul, u[2] / ul];
                }
                let s_g = f64::from(g.error) * f64::from(stretch) * f64::from(lod);
                let reach = s_g + f64::from(g4[3]) * f64::from(stretch);
                for k in -40i32..=40 {
                    let d = reach * (1.0 + f64::from(k) * 2e-8);
                    let eye = [
                        (gc[0] + u[0] * d) as f32,
                        (gc[1] + u[1] * d) as f32,
                        (gc[2] + u[2] * d) as f32,
                    ];
                    let rg = group_refines(
                        inst,
                        fma,
                        stretch,
                        g4,
                        g.error,
                        LodView { eye, lod, z_near },
                    );
                    let ro = group_refines(
                        inst,
                        fma,
                        stretch,
                        outer,
                        outer_err,
                        LodView { eye, lod, z_near },
                    );
                    if is_tile {
                        tile_tests += 1;
                        tile_bad += u64::from(rg && !ro);
                    } else {
                        root_tests += 1;
                        root_bad += u64::from(rg && !ro);
                    }
                }
            }
        }
    }
    (tile_tests, tile_bad, root_tests, root_bad)
}

#[test]
fn poc_lod_prune_not_monotone_in_f32() -> Result<()> {
    let geos = [
        ("terrain 96x96 / 200 m", terrain(96, 200.0)?),
        (
            "sphere r=2.5",
            Geometry::sphere_geometry(2.5, 48, 32)?.virtualized(64)?,
        ),
    ];
    // 1080p, 60 deg vertical fov: px per unit at distance 1 = 540 * 1.732; lod_pixels = 1.
    let lod = 540.0 * 3.0_f32.sqrt();
    for (gname, geo) in &geos {
        let dag = geo.dag().context("virtualized geometry carries a DAG")?;
        println!(
            "lod | {gname}: {} groups, {} tiles, max_child_error {:.4}",
            dag.groups.len(),
            dag.tiles.len(),
            dag.max_child_error
        );
        for t in [0.0_f32, 100.0, 1000.0, 10_000.0] {
            for fma in [false, true] {
                let inst = Inst::scale_translate([1.0; 3], [t, 0.0, t]);
                let (tt, tb, rt, rb) = lod_prune_violations(dag, &inst, lod, fma);
                println!(
                    "lod | {gname:<22} | translation ({t:>7},0,{t:>7}) | fma {fma:<5} | tile: {tb:>5}/{tt:>7} refines(G)&&!refines(tile) | root shortcut: {rb:>5}/{rt:>7} refines(G)&&!refines(root)"
                );
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- PoC 3: Hi-Z pyramid coverage

fn halved(n: u32) -> u32 {
    (n / 2).max(1)
}

/// `reduce` in `depth_pyramid.wesl`.
fn reduce(src: &[f32], sw: u32, sh: u32) -> (Vec<f32>, u32, u32) {
    let (dw, dh) = (halved(sw), halved(sh));
    let mut dst = Vec::with_capacity((dw * dh) as usize);
    for y in 0..dh {
        for x in 0..dw {
            let rx = 2 + u32::from(sw & 1 == 1 && x == dw - 1);
            let ry = 2 + u32::from(sh & 1 == 1 && y == dh - 1);
            let mut far = 1.0_f32;
            for oy in 0..ry {
                for ox in 0..rx {
                    let sx = (2 * x + ox).min(sw - 1);
                    let sy = (2 * y + oy).min(sh - 1);
                    far = far.min(src[(sy * sw + sx) as usize]);
                }
            }
            dst.push(far);
        }
    }
    (dst, dw, dh)
}

fn first_leading_bit(v: u32) -> u32 {
    31 - v.leading_zeros()
}

/// Level selection + 4 loads of `hidden_sphere_hiz` / `hidden_aabb_hiz`.
fn shader_farthest(levels: &[(Vec<f32>, u32, u32)], p0: [u32; 2], p1: [u32; 2]) -> f32 {
    let n = levels.len() as u32;
    let span = (p1[0] - p0[0]).max(p1[1] - p0[1]);
    let mut level = if span > 1 {
        first_leading_bit(span).min(n - 1)
    } else {
        0
    };
    let diff = |l: u32, i: usize| (p1[i] >> l) - (p0[i] >> l);
    if level > 0 && diff(level, 0) <= 1 && diff(level, 1) <= 1 {
        level -= 1;
    }
    if level + 1 < n && (diff(level + 1, 0) > 1 || diff(level + 1, 1) > 1) {
        level += 1;
    }
    let (tex, w, h) = &levels[level as usize];
    let t0 = [
        (p0[0] >> (level + 1)).min(w - 1),
        (p0[1] >> (level + 1)).min(h - 1),
    ];
    let t1 = [
        (p1[0] >> (level + 1)).min(w - 1),
        (p1[1] >> (level + 1)).min(h - 1),
    ];
    let at = |x: u32, y: u32| tex[(y * w + x) as usize];
    at(t0[0], t0[1])
        .min(at(t1[0], t0[1]))
        .min(at(t0[0], t1[1]))
        .min(at(t1[0], t1[1]))
}

#[test]
fn poc_hiz_pyramid_footprint_is_conservative() -> Result<()> {
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    for (w, h) in [
        (1920u32, 1080u32),
        (1366, 768),
        (1001, 777),
        (37, 23),
        (7, 5),
    ] {
        let mut depth = Vec::with_capacity((w * h) as usize);
        for _ in 0..w * h {
            depth.push(rng.unit() as f32);
        }
        let mut levels: Vec<(Vec<f32>, u32, u32)> = Vec::with_capacity(16);
        let count = 32 - halved(w).max(halved(h)).leading_zeros();
        let mut cur = reduce(&depth, w, h);
        for _ in 0..count {
            let next = reduce(&cur.0, cur.1, cur.2);
            levels.push(cur);
            cur = next;
        }
        // Summed min is not separable: use a 2D sparse table over the source for exact rect minima.
        let (mut tests, mut bad, mut max_excess) = (0u64, 0u64, 0.0_f32);
        let samples = if w * h > 10_000 { 400_000 } else { 200_000 };
        for i in 0..samples {
            let span = if i % 2 == 0 {
                (rng.unit() * 8.0) as u32
            } else {
                2.0_f64.powf(rng.unit() * f64::from(32 - w.leading_zeros())) as u32
            };
            let x0 = (rng.unit() * f64::from(w)) as u32 % w;
            let y0 = (rng.unit() * f64::from(h)) as u32 % h;
            let x1 = (x0 + (rng.unit() * f64::from(span + 1)) as u32).min(w - 1);
            let y1 = (y0 + (rng.unit() * f64::from(span + 1)) as u32).min(h - 1);
            let shader = shader_farthest(&levels, [x0, y0], [x1, y1]);
            let mut truth = 1.0_f32;
            for y in y0..=y1 {
                for x in x0..=x1 {
                    truth = truth.min(depth[(y * w + x) as usize]);
                }
            }
            tests += 1;
            if shader > truth {
                bad += 1;
                max_excess = max_excess.max(shader - truth);
            }
        }
        println!(
            "hiz | {w}x{h} ({} levels): {bad}/{tests} footprints where sampled farthest > true farthest (max excess {max_excess})",
            levels.len()
        );
    }
    Ok(())
}

// ---------------------------------------------------------------- PoC 4: streaming stamp wrap

/// Replays `request_group_stream` (`atomicMax(word, stamp << 16 | prio)`) and the CPU side of
/// `tick_streaming` (`frame_stamp = frame_stamp % 32767 + 1`, accept iff `age <= 4`).
#[test]
fn poc_stream_request_stamp_wraps_under_atomic_max() -> Result<()> {
    // Group A is requested for the last 300 frames before the stamp wraps but never admitted
    // (budget spent on other groups / camera turns away). It is needed again 100 frames after the wrap.
    let mut frame_stamp = 1u32;
    let mut word = 0u32;
    let prio = 900u32;
    let mut frames = 0u64;
    let mut wrapped_at = None;
    let mut need_from = None;
    let mut accepted_at = None;
    let mut control_word = 0u32;
    let mut control_accepted_at = None;
    let latency = 2u64; // readback recorded at frame f, read at frame f + 2
    let mut pending: Option<(u64, u32, u32, u32)> = None; // (ready_frame, rb_stamp, word, control)
    while frames < 200_000 && accepted_at.is_none() {
        frames += 1;
        // CPU tick at frame start.
        let prev = frame_stamp;
        frame_stamp = (frame_stamp % 32767) + 1;
        if frame_stamp < prev && wrapped_at.is_none() {
            wrapped_at = Some(frames);
            need_from = Some(frames + 100);
        }
        if let Some((ready, rb_stamp, w, cw)) = pending
            && frames >= ready
        {
            pending = None;
            let age = |w: u32| {
                let stamp = (w >> 16) & 0x7FFF;
                (
                    stamp != 0,
                    rb_stamp.wrapping_add(32767).wrapping_sub(stamp) % 32767,
                )
            };
            if need_from.is_some_and(|n| frames > n) {
                let (live, a) = age(w);
                if live && a <= 4 {
                    accepted_at = Some(frames);
                }
                let (clive, ca) = age(cw);
                if clive && ca <= 4 && control_accepted_at.is_none() {
                    control_accepted_at = Some(frames);
                }
            }
        }
        // GPU: requests this frame.
        let stamp = frame_stamp & 0x7FFF;
        let req = (stamp << 16) | prio;
        let before_wrap_window = wrapped_at.is_none() && frame_stamp > 32767 - 300;
        let after_need = need_from.is_some_and(|n| frames >= n);
        if before_wrap_window || after_need {
            word = word.max(req);
        }
        if after_need {
            control_word = control_word.max(req);
        }
        if pending.is_none() {
            pending = Some((frames + latency, frame_stamp, word, control_word));
        }
    }
    let need = need_from.unwrap_or(0);
    println!(
        "stream | stamp wrapped at frame {:?}; group needed again from frame {need}",
        wrapped_at
    );
    println!(
        "stream | group requested before the wrap: first accepted request at frame {:?} -> starved {} frames ({:.1} min at 60 fps)",
        accepted_at,
        accepted_at.map_or(0, |a| a - need),
        accepted_at.map_or(0.0, |a| (a - need) as f64 / 3600.0)
    );
    println!(
        "stream | control group never requested before: accepted at frame {:?} -> {} frames",
        control_accepted_at,
        control_accepted_at.map_or(0, |a| a - need)
    );
    Ok(())
}

// ---------------------------------------------------------------- Checked: stretch bound

#[test]
fn checked_instance_stretch_bounds_max_singular_value() -> Result<()> {
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    let mut worst = f64::INFINITY;
    for _ in 0..200_000 {
        let mut m = [[0.0_f32; 4]; 3];
        for row in &mut m {
            for v in row.iter_mut().take(3) {
                *v = rng.range(-3.0, 3.0) as f32;
            }
        }
        let inst = Inst { rows: m };
        // sigma_max via power iteration on M^T M in f64.
        let mm = |v: [f64; 3]| -> [f64; 3] {
            let mv = [
                f64::from(m[0][0]) * v[0] + f64::from(m[0][1]) * v[1] + f64::from(m[0][2]) * v[2],
                f64::from(m[1][0]) * v[0] + f64::from(m[1][1]) * v[1] + f64::from(m[1][2]) * v[2],
                f64::from(m[2][0]) * v[0] + f64::from(m[2][1]) * v[1] + f64::from(m[2][2]) * v[2],
            ];
            [
                f64::from(m[0][0]) * mv[0]
                    + f64::from(m[1][0]) * mv[1]
                    + f64::from(m[2][0]) * mv[2],
                f64::from(m[0][1]) * mv[0]
                    + f64::from(m[1][1]) * mv[1]
                    + f64::from(m[2][1]) * mv[2],
                f64::from(m[0][2]) * mv[0]
                    + f64::from(m[1][2]) * mv[1]
                    + f64::from(m[2][2]) * mv[2],
            ]
        };
        let mut v = rng.dir();
        let mut lambda = 0.0;
        for _ in 0..200 {
            let w = mm(v);
            lambda = dot64(w, w).sqrt();
            if lambda < 1e-30 {
                break;
            }
            v = [w[0] / lambda, w[1] / lambda, w[2] / lambda];
        }
        let sigma = lambda.sqrt();
        worst = worst.min(f64::from(inst.stretch()) / sigma.max(1e-30));
    }
    println!(
        "stretch | min(instance_stretch / sigma_max) over 200k random 3x3: {worst:.6} (>= 1 means conservative)"
    );
    Ok(())
}

// unused import guard for INVALID_GROUP (kept for readers cross-referencing tests/dag.rs)
#[test]
fn checked_root_group_is_zero() -> Result<()> {
    let geo = Geometry::sphere_geometry(2.5, 24, 16)?.virtualized(64)?;
    let dag = geo.dag().context("dag")?;
    let leaves = dag
        .clusters
        .iter()
        .filter(|c| c.generating_group == INVALID_GROUP)
        .count();
    println!(
        "dag | sphere 24x16: {} groups, {} clusters, {leaves} leaves, root error {:e}",
        dag.groups.len(),
        dag.clusters.len(),
        dag.groups[0].error
    );
    Ok(())
}

/// First-person walk on the 200 m terrain: eye 1.7 m above the surface at 256 random points;
/// every leaf cluster within 60 m is cone-tested. Counts culled clusters with a front-facing triangle.
#[test]
fn poc_cone_cull_first_person_terrain() -> Result<()> {
    let geo = terrain(96, 200.0)?;
    let dag = geo.dag().context("dag")?;
    let inst = Inst::scale_translate([1.0; 3], [0.0; 3]);
    let height = |x: f64, z: f64| {
        12.0 * (x * 0.04).sin() * (z * 0.04).cos() + 3.0 * (x * 0.11 + z * 0.09).sin()
    };
    let mut rng = Rng(0xA076_1D64_78BD_642F);
    let mut eyes_rel: Vec<[f64; 3]> = Vec::with_capacity(1);
    let (mut tested, mut culled, mut wrong, mut lost, mut eyes_with_hole) =
        (0u64, 0u64, 0u64, 0u64, 0u64);
    for _ in 0..256 {
        let (x, z) = (rng.range(-80.0, 80.0), rng.range(-80.0, 80.0));
        let eye = [x, height(x, z) + 1.7, z];
        let mut hole_here = false;
        for ci in 0..dag.clusters.len() {
            let c = &dag.clusters[ci];
            if c.generating_group != INVALID_GROUP {
                continue;
            }
            let d = sub64(c.center.map(f64::from), eye);
            if dot64(d, d) > 60.0 * 60.0 {
                continue;
            }
            // Reuse cone_violations on a one-cluster, one-eye slice via relative offset.
            eyes_rel.clear();
            let r = f64::from(c.radius);
            eyes_rel.push([-d[0] / r, -d[1] / r, -d[2] / r]);
            let (t, cu, w, l) = cone_violations_in(dag, ci..ci + 1, &inst, &eyes_rel, false);
            tested += t;
            culled += cu;
            wrong += w;
            lost += l;
            hole_here |= w > 0;
        }
        eyes_with_hole += u64::from(hole_here);
    }
    println!(
        "cone-fp | terrain leaves within 60 m of 256 eyes at 1.7 m: tested {tested} culled {culled} culled-but-front-facing {wrong} front tris lost {lost}; eyes with >=1 hole: {eyes_with_hole}/256"
    );
    Ok(())
}

/// Orthographic branch of `is_backface_cone`: `dot(params.eye_lod.xyz, axis_w) >= cutoff`.
fn shader_cone_culls_ortho(cone: u32, dir: [f32; 3]) -> bool {
    let raw_cut = (cone >> 24) & 0xFF;
    if raw_cut == 127 {
        return false;
    }
    let axis = [
        unpack_snorm8(cone & 0xFF),
        unpack_snorm8((cone >> 8) & 0xFF),
        unpack_snorm8((cone >> 16) & 0xFF),
    ];
    let cutoff = unpack_snorm8(raw_cut);
    if cutoff >= 0.99 {
        return false;
    }
    let l = dot32(axis, axis).sqrt();
    if l <= 1e-6 {
        return false;
    }
    dot32(dir, [axis[0] / l, axis[1] / l, axis[2] / l]) >= cutoff
}

/// Main orthographic views pass `View::parallel()` ("constant direction to the viewer") as
/// `eye_lod.xyz`; shadow cascades pass `-SunLight::direction` (from the sun into the scene).
/// Ground truth: a triangle is front-facing iff `dot(n, to_viewer) > 0`.
#[test]
fn poc_cone_cull_ortho_direction_convention() -> Result<()> {
    let geo = Geometry::sphere_geometry(2.5, 48, 32)?.virtualized(64)?;
    let dag = geo.dag().context("dag")?;
    let mut rng = Rng(0x5851_F42D_4C95_7F2D);
    let mut tris = Vec::with_capacity(128);
    for (name, pass_to_viewer) in [
        ("main view: eye_lod = parallel (to viewer)", true),
        ("shadow: eye_lod = -sun.direction (into scene)", false),
    ] {
        let (mut tested, mut culled, mut wrong, mut lost) = (0u64, 0u64, 0u64, 0u64);
        for _ in 0..64 {
            let to_viewer = rng.dir();
            let into_scene = [-to_viewer[0], -to_viewer[1], -to_viewer[2]];
            let dir64 = if pass_to_viewer {
                to_viewer
            } else {
                into_scene
            };
            let dir = dir64.map(|v| v as f32);
            for ci in 0..dag.clusters.len() {
                if !cluster_tris(dag, ci, &mut tris) {
                    continue;
                }
                tested += 1;
                if !shader_cone_culls_ortho(dag.clusters[ci].cone, dir) {
                    continue;
                }
                culled += 1;
                let mut front = 0u64;
                for t in &tris {
                    let l = [
                        t[0].map(f64::from),
                        t[1].map(f64::from),
                        t[2].map(f64::from),
                    ];
                    let n0 = cross64(sub64(l[1], l[0]), sub64(l[2], l[0]));
                    let flip = if dot64(n0, t[3].map(f64::from)) < 0.0 {
                        -1.0
                    } else {
                        1.0
                    };
                    let nl = dot64(n0, n0).sqrt();
                    if nl > 0.0 && flip * dot64(n0, to_viewer) > 1e-3 * nl {
                        front += 1;
                    }
                }
                if front > 0 {
                    wrong += 1;
                    lost += front;
                }
            }
        }
        println!(
            "cone-ortho | {name:<46} | tested {tested} culled {culled} culled-but-front-facing {wrong} front tris lost {lost}"
        );
    }
    Ok(())
}

/// `GeometryPool::repack` sizes the cluster-meta pool for flat clusters only (`c.dag.is_none()`),
/// but rewrites DAG groups into the same buffer through `alloc_cluster_range`. A flat upload after
/// a DAG upload then gets `alloc_range == None` and falls back to `unwrap_or(cluster_len)`,
/// writing past the buffer end. Run on lavapipe:
/// `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test --release --test audit_vg_gpu poc_pool -- --nocapture`
#[test]
fn poc_pool_repack_mixed_flat_and_dag_overruns() -> Result<()> {
    use vela::gpu::{self, GeometryPool, wgpu as w};
    let Ok(adapter) =
        pollster::block_on(w::Instance::default().request_adapter(&Default::default()))
    else {
        println!("pool | no adapter");
        return Ok(());
    };
    println!("pool | adapter {}", adapter.get_info().name);
    let (device, queue) = pollster::block_on(gpu::request_device(&adapter))?;
    let mut pool = GeometryPool::new(&device);
    let dag_geo = Geometry::sphere_geometry(2.5, 24, 16)?.virtualized(64)?;
    pool.ensure(&device, &queue, &dag_geo)?;
    let (len, cap) = (pool.cluster_len, pool.cluster_capacity);
    // One flat cluster per triangle: pick a grid whose cluster count overflows `len + n > cap` but fits `n <= cap`.
    let mut chosen = None;
    for n in 2u32..64 {
        let tris = u64::from(2 * n * n);
        if len + tris > cap && tris <= cap {
            chosen = Some(n);
            break;
        }
    }
    let Some(n) = chosen else {
        println!("pool | no grid size fits len {len} cap {cap}");
        return Ok(());
    };
    let flat =
        Geometry::surface(n, n, |u, v| Vertex::new(Vec3::new(u, 0.0, v), Vec3::Y))?.clustered(1)?;
    let flat_clusters = flat.clusters().map_or(0, |c| c.gpu_clusters.len());
    println!(
        "pool | after DAG upload: cluster_len {len}, cluster_capacity {cap}; flat geometry: {flat_clusters} clusters"
    );
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.ensure(&device, &queue, &flat)
    }));
    match outcome {
        Ok(Ok(())) => println!(
            "pool | ensure returned Ok; cluster_len {} cluster_capacity {} (overrun if len > capacity: {})",
            pool.cluster_len,
            pool.cluster_capacity,
            pool.cluster_len > pool.cluster_capacity
        ),
        Ok(Err(e)) => println!("pool | ensure returned Err: {e}"),
        Err(p) => {
            let msg = p
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_string()))
                .unwrap_or_default();
            println!(
                "pool | ensure PANICKED: {}",
                msg.lines()
                    .filter(|l| l.contains("overrun") || l.contains("Copy at"))
                    .collect::<Vec<_>>()
                    .join(" / ")
            );
        }
    }
    Ok(())
}
