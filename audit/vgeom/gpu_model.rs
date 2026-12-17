//! Audit PoCs (virtual geometry, GPU runtime model) @25465df: CPU replicas of the
//! `dag_cull.glsl` math evaluated in `f32` exactly as written, compared with exact answers.
//!
//! Run: `cargo test --release -j 6 --test audit_vgeom_gpu -- --nocapture --test-threads=1`

use anyhow::{Context, Result};
use vela::{
    dag::{ClusterDag, INVALID_GROUP, unpack_quantized_vertex},
    prelude::*,
};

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

/// Row-major 3x4 instance transform (`Instance { a, b, c }` rows in the shaders).
#[derive(Clone, Copy)]
struct Inst {
    rows: [[f32; 4]; 3],
}
impl Inst {
    fn linear(m: [[f32; 3]; 3], t: [f32; 3]) -> Self {
        Self {
            rows: [
                [m[0][0], m[0][1], m[0][2], t[0]],
                [m[1][0], m[1][1], m[1][2], t[1]],
                [m[2][0], m[2][1], m[2][2], t[2]],
            ],
        }
    }
    fn point(&self, p: [f32; 3]) -> [f32; 3] {
        let r = |row: [f32; 4]| row[0] * p[0] + row[1] * p[1] + row[2] * p[2] + row[3];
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
    fn row3(&self, i: usize) -> [f32; 3] {
        [self.rows[i][0], self.rows[i][1], self.rows[i][2]]
    }
    /// `instance_stretch` in `dag_cull.glsl`.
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

fn unpack_snorm8(b: u32) -> f32 {
    (f32::from(b as u8 as i8) / 127.0).max(-1.0)
}

/// Exact port of `is_backface_cone` in `dag_cull.glsl` @25465df (both branches).
fn glsl_is_backface_cone(
    inst: &Inst,
    world_center: [f32; 3],
    local_radius: f32,
    cone: u32,
    eye_lod: [f32; 3],
    ortho: bool,
) -> bool {
    let raw_cut = (cone >> 24) & 0xFF;
    if raw_cut == 127 {
        return false;
    }
    let u = [
        unpack_snorm8(cone & 0xFF),
        unpack_snorm8((cone >> 8) & 0xFF),
        unpack_snorm8((cone >> 16) & 0xFF),
    ];
    let cutoff = unpack_snorm8(raw_cut);
    if cutoff >= 0.99 {
        return false;
    }
    let al2 = dot32(u, u);
    if al2 <= 1e-8 {
        return false;
    }
    let s = 1.0 / al2.sqrt();
    let axis_l = [u[0] * s, u[1] * s, u[2] * s];
    let (a, b, c) = (inst.row3(0), inst.row3(1), inst.row3(2));
    let cx = cross32(b, c);
    let cy = cross32(c, a);
    let cz = cross32(a, b);
    let det = dot32(cx, a);
    if det <= 1e-12 {
        return false;
    }
    let adj = |w: [f32; 3]| {
        [
            cx[0] * w[0] + cy[0] * w[1] + cz[0] * w[2],
            cx[1] * w[0] + cy[1] * w[1] + cz[1] * w[2],
            cx[2] * w[0] + cy[2] * w[1] + cz[2] * w[2],
        ]
    };
    if ortho {
        let adj_d = adj(eye_lod);
        let d2 = dot32(adj_d, adj_d);
        if d2 <= 1e-16 {
            return false;
        }
        let proj = dot32(adj_d, axis_l);
        return proj > 0.0 && proj * proj >= cutoff * cutoff * d2;
    }
    let v_w = [
        world_center[0] - eye_lod[0],
        world_center[1] - eye_lod[1],
        world_center[2] - eye_lod[2],
    ];
    let adj_v = adj(v_w);
    let r_scaled = local_radius * det;
    let proj = dot32(adj_v, axis_l) - r_scaled;
    if proj <= 0.0 {
        return false;
    }
    proj * proj >= cutoff * cutoff * dot32(adj_v, adj_v)
}

/// Decoded local-space triangles of one cluster + summed vertex normal (cone orientation).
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
        let n = [
            a.normal[0] + b.normal[0] + d.normal[0],
            a.normal[1] + b.normal[1] + d.normal[1],
            a.normal[2] + b.normal[2] + d.normal[2],
        ];
        out.push([a.position, b.position, d.position, n]);
    }
    true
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

/// World-space triangles with the face normal oriented like `compute_normal_cone` (local summed
/// vertex normal), as `(triangle, flip)`; `det > 0` keeps orientation.
fn world_tris(inst: &Inst, tris: &[[[f32; 3]; 4]]) -> Vec<([[f64; 3]; 3], f64)> {
    let mut out = Vec::with_capacity(tris.len());
    for t in tris {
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
        out.push((
            [inst.point64(l[0]), inst.point64(l[1]), inst.point64(l[2])],
            flip,
        ));
    }
    out
}

/// Front-facing triangles for a perspective eye (`to_viewer = eye - p0`) or an ortho view
/// direction into the scene (`to_viewer = -dir`), exact `f64`, margin `cos > 1e-3`.
fn front_count(wtris: &[([[f64; 3]; 3], f64)], eye: Option<[f64; 3]>, dir: [f64; 3]) -> u64 {
    let mut front = 0u64;
    for (t, flip) in wtris {
        let n0 = cross64(sub64(t[1], t[0]), sub64(t[2], t[0]));
        let n = [n0[0] * flip, n0[1] * flip, n0[2] * flip];
        let to_eye = match eye {
            Some(e) => sub64(e, t[0]),
            None => [-dir[0], -dir[1], -dir[2]],
        };
        let nl = dot64(n, n).sqrt();
        let el = dot64(to_eye, to_eye).sqrt();
        if nl > 0.0 && el > 0.0 && dot64(n, to_eye) > 1e-3 * nl * el {
            front += 1;
        }
    }
    front
}

fn instances() -> [(&'static str, Inst); 4] {
    [
        (
            "identity",
            Inst::linear([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], [0.; 3]),
        ),
        (
            "scale (4,1,1)",
            Inst::linear([[4., 0., 0.], [0., 1., 0.], [0., 0., 1.]], [3., -2., 7.]),
        ),
        (
            "scale (1,0.1,1)",
            Inst::linear([[1., 0., 0.], [0., 0.1, 0.], [0., 0., 1.]], [0.; 3]),
        ),
        (
            "shear xy 1.5 + rot",
            Inst::linear(
                [[0.8, 1.5, -0.6], [0.0, 1.0, 0.0], [0.6, 0.3, 0.8]],
                [100., 5., -40.],
            ),
        ),
    ]
}

/// G-1 / G-2 re-verification: perspective cone test of `dag_cull.glsl` @25465df.
#[test]
fn g1_g2_cone_perspective() -> Result<()> {
    let geos = [
        ("terrain 96x96 / 200 m", terrain(96, 200.0)?),
        (
            "sphere r=2.5",
            Geometry::sphere_geometry(2.5, 48, 32)?.virtualized(64)?,
        ),
    ];
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut eyes = Vec::with_capacity(8 * 48);
    for k in [0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 40.0] {
        for _ in 0..48 {
            let d = rng.dir();
            eyes.push([d[0] * k, d[1] * k, d[2] * k]);
        }
    }
    let mut tris = Vec::with_capacity(128);
    for (gname, geo) in &geos {
        let dag = geo.dag().context("dag")?;
        for (iname, inst) in &instances() {
            let (mut tested, mut culled, mut wrong, mut lost) = (0u64, 0u64, 0u64, 0u64);
            let stretch = f64::from(inst.stretch());
            for ci in 0..dag.clusters.len() {
                if !cluster_tris(dag, ci, &mut tris) {
                    continue;
                }
                let c = &dag.clusters[ci];
                let wc = inst.point(c.center);
                let wt = world_tris(inst, &tris);
                for &e in &eyes {
                    let r = f64::from(c.radius) * stretch;
                    let eye = [
                        (f64::from(wc[0]) + e[0] * r) as f32,
                        (f64::from(wc[1]) + e[1] * r) as f32,
                        (f64::from(wc[2]) + e[2] * r) as f32,
                    ];
                    tested += 1;
                    if !glsl_is_backface_cone(inst, wc, c.radius, c.cone, eye, false) {
                        continue;
                    }
                    culled += 1;
                    let f = front_count(&wt, Some(eye.map(f64::from)), [0.; 3]);
                    if f > 0 {
                        wrong += 1;
                        lost += f;
                    }
                }
            }
            println!(
                "cone-persp | {gname:<22} | {iname:<20} | tested {tested:>7} culled {culled:>6} culled-but-front-facing {wrong} front tris lost {lost}"
            );
        }
    }
    Ok(())
}

/// G-6 re-verification: orthographic branch with the main-view eye (`-View::parallel()`,
/// `lighting.rs:370`) and the shadow eye (`-sun.direction`, `lighting_shadows.rs:202`);
/// both are directions into the scene. Ground truth: front iff `dot(n, -dir) > 0`.
#[test]
fn g6_cone_ortho() -> Result<()> {
    let geo = Geometry::sphere_geometry(2.5, 48, 32)?.virtualized(64)?;
    let dag = geo.dag().context("dag")?;
    let mut rng = Rng(0x5851_F42D_4C95_7F2D);
    let mut tris = Vec::with_capacity(128);
    for (iname, inst) in &instances() {
        let (mut tested, mut culled, mut wrong, mut lost) = (0u64, 0u64, 0u64, 0u64);
        for _ in 0..64 {
            let into_scene = rng.dir();
            let dir = into_scene.map(|v| v as f32);
            for ci in 0..dag.clusters.len() {
                if !cluster_tris(dag, ci, &mut tris) {
                    continue;
                }
                tested += 1;
                let c = &dag.clusters[ci];
                let wc = inst.point(c.center);
                if !glsl_is_backface_cone(inst, wc, c.radius, c.cone, dir, true) {
                    continue;
                }
                culled += 1;
                let f = front_count(&world_tris(inst, &tris), None, into_scene);
                if f > 0 {
                    wrong += 1;
                    lost += f;
                }
            }
        }
        println!(
            "cone-ortho | sphere | {iname:<20} | tested {tested} culled {culled} culled-but-front-facing {wrong} front tris lost {lost}"
        );
    }
    Ok(())
}

// ------------------------------------------------------------ crossfade rank monotonicity

#[derive(Clone, Copy)]
struct View {
    eye: [f32; 3],
    lod: f32,
    z_near: f32,
    ortho: bool,
    width: f32,
}

/// `group_refines` in `dag_cull.glsl` @25465df.
fn glsl_group_refines(inst: &Inst, stretch: f32, sphere: [f32; 4], err: f32, v: View) -> bool {
    if err >= 1e29 {
        return true;
    }
    if err <= 0.0 {
        return false;
    }
    let scaled = err * stretch * v.lod;
    if v.ortho {
        return scaled > 1.0;
    }
    if scaled <= v.z_near {
        return false;
    }
    let wc = inst.point([sphere[0], sphere[1], sphere[2]]);
    let wr = sphere[3] * stretch;
    let d = [wc[0] - v.eye[0], wc[1] - v.eye[1], wc[2] - v.eye[2]];
    let d2 = dot32(d, d);
    let limit = scaled + wr;
    d2 < limit * limit
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `group_rank` in `dag_cull.glsl` @25465df (admission age term omitted: eager pages).
fn glsl_group_rank(inst: &Inst, stretch: f32, sphere: [f32; 4], err: f32, v: View) -> u32 {
    if !glsl_group_refines(inst, stretch, sphere, err, v) {
        return 0;
    }
    if v.width == 0.0 {
        return 255;
    }
    let full = 1.0 + 2.0 * v.width;
    if glsl_group_refines(inst, stretch, sphere, err / full, v) {
        return 255;
    }
    let mut d = 1.0_f32;
    if !v.ortho {
        let c = inst.point([sphere[0], sphere[1], sphere[2]]);
        let dd = [c[0] - v.eye[0], c[1] - v.eye[1], c[2] - v.eye[2]];
        d = v.z_near.max(dot32(dd, dd).sqrt() - sphere[3] * stretch);
    }
    let scaled = err * stretch * v.lod;
    (255.0 * smoothstep(1.0, full, scaled / d)).round() as u32
}

/// Ranks must not decrease from a generating group to the storage group of any of its output
/// clusters; otherwise the dithered rank-t cut is not a valid DAG cut for t in the inverted band.
/// Also records how far beyond the 1 px budget the coarse level stays visible.
#[test]
fn n1_crossfade_rank_monotone() -> Result<()> {
    let geos = [
        ("terrain 96x96 / 200 m", terrain(96, 200.0)?),
        (
            "sphere r=2.5",
            Geometry::sphere_geometry(2.5, 48, 32)?.virtualized(64)?,
        ),
    ];
    let mut rng = Rng(0xA076_1D64_78BD_642F);
    for (gname, geo) in &geos {
        let dag = geo.dag().context("dag")?;
        let root = dag.groups[0].sphere;
        let rr = f64::from(root.radius);
        for (iname, inst) in &instances() {
            let stretch = inst.stretch();
            for width in [0.1_f32, 0.5] {
                let (mut edges, mut inverted, mut max_inv) = (0u64, 0u64, 0u32);
                let mut max_coarse_ratio = 0.0_f32;
                for _ in 0..400 {
                    let d = rng.dir();
                    let k = rng.range(0.05, 6.0);
                    let c = inst.point(root.center_vec().to_array());
                    let eye = [
                        (f64::from(c[0]) + d[0] * k * rr * f64::from(stretch)) as f32,
                        (f64::from(c[1]) + d[1] * k * rr * f64::from(stretch)) as f32,
                        (f64::from(c[2]) + d[2] * k * rr * f64::from(stretch)) as f32,
                    ];
                    // lod_scale chosen so 1 px ~ mid-level error at this distance.
                    let mid = dag.groups[dag.groups.len() / 2].error.max(1e-6);
                    let lod = (k as f32 * root.radius * stretch) / (mid * stretch) * 0.5;
                    let v = View {
                        eye,
                        lod,
                        z_near: 0.05,
                        ortho: false,
                        width,
                    };
                    let rank: Vec<u32> = dag
                        .groups
                        .iter()
                        .enumerate()
                        .map(|(gid, g)| {
                            if gid == 0 {
                                255
                            } else {
                                glsl_group_rank(
                                    inst,
                                    stretch,
                                    [
                                        g.sphere.center[0],
                                        g.sphere.center[1],
                                        g.sphere.center[2],
                                        g.sphere.radius,
                                    ],
                                    g.error,
                                    v,
                                )
                            }
                        })
                        .collect();
                    for c in &dag.clusters {
                        if c.generating_group == INVALID_GROUP {
                            continue;
                        }
                        let (rg, rs) = (
                            rank[c.generating_group as usize],
                            rank[c.storage_group as usize],
                        );
                        edges += 1;
                        if rg > rs {
                            inverted += 1;
                            max_inv = max_inv.max(rg - rs);
                        }
                        // Coarse output visible on (255 - rs)/255 of pixels; projected error of
                        // the generating group's output = storage group's own error.
                        if c.storage_group != 0 && rs < 255 && rs > 0 {
                            let g = &dag.groups[c.storage_group as usize];
                            let wc = inst.point(g.sphere.center);
                            let dd = [wc[0] - eye[0], wc[1] - eye[1], wc[2] - eye[2]];
                            let dist = 0.05_f32
                                .max(dot32(dd, dd).sqrt() - g.sphere.radius * stretch);
                            max_coarse_ratio =
                                max_coarse_ratio.max(g.error * stretch * lod / dist);
                        }
                    }
                }
                println!(
                    "rank | {gname:<22} | {iname:<20} | width {width}: parent edges {edges} inverted {inverted} (max {max_inv} ranks); max projected error still drawn coarse {max_coarse_ratio:.3} px (budget 1 px)"
                );
            }
        }
    }
    Ok(())
}

/// G-10 re-verification (prior PoC, unchanged): flat-clustered upload after a DAG upload.
/// Run on lavapipe: `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test --release --test audit_vgeom_gpu g10 -- --nocapture`
#[test]
fn g10_pool_repack_mixed_flat_and_dag() -> Result<()> {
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
