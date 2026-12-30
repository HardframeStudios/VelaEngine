//! Re-audit @2aecab7: degenerate and adversarial input, real assets, kernel parity.
//! Run: `cargo test --release -j 6 --test audit_vgeom_rev -- --nocapture --test-threads=1`.

mod common;
use anyhow::{Context, Result};
use common::*;
use std::{collections::HashSet, time::Instant};
use vela::{
    dag::{INVALID_GROUP, SurfaceScratch, closest_point_on_triangle},
    prelude::*,
};

struct Rng(u32);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
    fn f(&mut self) -> f32 {
        (self.next() >> 8) as f32 / (1u32 << 24) as f32
    }
    fn v(&mut self) -> Vec3 {
        Vec3::new(self.f(), self.f(), self.f()) * 2.0 - Vec3::ONE
    }
}

fn up(p: Vec3) -> Vertex {
    Vertex::new(p, Vec3::Y)
}

fn soup(tris: &[[Vec3; 3]]) -> Result<Geometry> {
    let mut v = Vec::with_capacity(tris.len() * 3);
    for t in tris {
        let n = (t[1] - t[0]).cross(t[2] - t[0]).normalize_or(Vec3::Y);
        v.extend(t.map(|p| Vertex::new(p, n)));
    }
    let i = (0..v.len() as u32).collect();
    Ok(Geometry::new(v, i)?)
}

fn merge(parts: &[(&Geometry, Vec3)]) -> Result<Geometry> {
    let mut v = Vec::with_capacity(1024);
    let mut i = Vec::with_capacity(1024);
    for (g, at) in parts {
        let base = v.len() as u32;
        v.extend(
            g.vertices()
                .iter()
                .map(|x| Vertex::new(Vec3::from(x.position) + *at, Vec3::from(x.normal))),
        );
        i.extend(g.indices().iter().map(|k| k + base));
    }
    Ok(Geometry::new(v, i)?)
}

fn shared_copies(g: &Geometry, copies: usize) -> Result<Geometry> {
    let mut i = Vec::with_capacity(g.indices().len() * copies);
    for _ in 0..copies {
        i.extend_from_slice(g.indices());
    }
    Ok(Geometry::new(g.vertices().to_vec(), i)?)
}

fn grid(n: u32, f: impl Fn(f32, f32) -> Vec3) -> Result<Geometry> {
    let mut v = Vec::with_capacity(((n + 1) * (n + 1)) as usize);
    for y in 0..=n {
        for x in 0..=n {
            v.push(up(f(x as f32 / n as f32, y as f32 / n as f32)));
        }
    }
    let mut i = Vec::with_capacity((n * n * 6) as usize);
    for y in 0..n {
        for x in 0..n {
            let a = y * (n + 1) + x;
            i.extend([a, a + n + 1, a + 1, a + 1, a + n + 1, a + n + 2]);
        }
    }
    Ok(Geometry::new(v, i)?)
}

fn disc(n: u32) -> Result<Geometry> {
    let mut v = Vec::with_capacity(n as usize + 1);
    v.push(up(Vec3::ZERO));
    v.extend((0..n).map(|k| {
        let a = k as f32 / n as f32 * std::f32::consts::TAU;
        up(Vec3::new(a.cos(), 0.0, a.sin()))
    }));
    let i = (0..n).flat_map(|k| [0, 1 + (k + 1) % n, 1 + k]).collect();
    Ok(Geometry::new(v, i)?)
}

/// Raw mesh dumped by `glb_dump.py`: u32 nv, ni; nv x (pos, normal, uv) f32x8; ni x u32.
fn dump_raw(name: &str, g: &Geometry) -> Result<()> {
    let Ok(dir) = std::env::var("AUDIT_RAW_OUT") else {
        return Ok(());
    };
    let mut b = Vec::with_capacity(8 + g.vertices().len() * 12 + g.indices().len() * 4);
    b.extend((g.vertices().len() as u32).to_le_bytes());
    b.extend((g.indices().len() as u32).to_le_bytes());
    for c in g.vertices().iter().flat_map(|v| v.position) {
        b.extend(c.to_le_bytes());
    }
    for &i in g.indices() {
        b.extend(i.to_le_bytes());
    }
    let file: String = name.chars().filter(char::is_ascii_alphanumeric).collect();
    std::fs::write(format!("{dir}/{file}.bin"), b)?;
    Ok(())
}

fn raw_mesh(path: &std::path::Path) -> Result<(Geometry, Vec<[f32; 2]>)> {
    let b = std::fs::read(path)?;
    let w: Vec<u32> = b
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let (nv, ni) = (w[0] as usize, w[1] as usize);
    let f = |k: usize| f32::from_bits(w[k]);
    let mut v = Vec::with_capacity(nv);
    let mut uv = Vec::with_capacity(nv);
    for k in 0..nv {
        let o = 2 + k * 8;
        v.push(Vertex::new(
            Vec3::new(f(o), f(o + 1), f(o + 2)),
            Vec3::new(f(o + 3), f(o + 4), f(o + 5)).normalize_or(Vec3::Y),
        ));
        uv.push([f(o + 6), f(o + 7)]);
    }
    let i = w[2 + nv * 8..2 + nv * 8 + ni].to_vec();
    Ok((Geometry::new(v, i)?, uv))
}

/// Undirected edge -> the one opposite corner seen so far, or `None` once a second face uses
/// it: another corner, or the reversed twin of a piece collapsed flat.
type EdgeOpp = std::collections::HashMap<(BitPos, BitPos), Option<BitPos>>;

fn add_edges(m: &mut EdgeOpp, p: [Vec3; 3]) {
    let p = p.map(bits);
    if p[0] == p[1] || p[1] == p[2] || p[2] == p[0] {
        return;
    }
    for e in 0..3 {
        let (a, b, c) = (p[e], p[(e + 1) % 3], p[(e + 2) % 3]);
        m.entry((a.min(b), a.max(b)))
            .and_modify(|o| *o = None)
            .or_insert(Some(c));
    }
}

/// Ends of the source edges that only one face (or copies of it) uses.
fn source_border(geo: &Geometry, dag: &vela::dag::ClusterDag) -> HashSet<BitPos> {
    let mut m = EdgeOpp::with_capacity(geo.indices().len());
    for t in geo.indices().as_chunks::<3>().0 {
        add_edges(
            &mut m,
            t.map(|i| Vec3::from(dag.lattice.snap(geo.vertices()[i as usize].position))),
        );
    }
    m.iter()
        .filter(|(_, o)| o.is_some())
        .flat_map(|(&(a, b), _)| [a, b])
        .collect()
}

/// Edges of a cut that only one face uses, off the source border: real holes.
fn holes(dag: &vela::dag::ClusterDag, cut: &[usize], border: &HashSet<BitPos>) -> usize {
    let mut m = EdgeOpp::with_capacity(cut.len() * 400);
    for &c in cut {
        for t in decode_cluster(dag, &dag.clusters[c]) {
            add_edges(&mut m, t);
        }
    }
    m.iter()
        .filter(|((a, b), o)| o.is_some() && !(border.contains(a) && border.contains(b)))
        .count()
}

/// What in the source can stop edge collapses, by welded position.
fn topology(name: &str, geo: &Geometry) {
    let mut faces = std::collections::HashMap::<[BitPos; 3], u32>::new();
    let mut opp = std::collections::HashMap::<(BitPos, BitPos), HashSet<BitPos>>::new();
    let mut fan = std::collections::HashMap::<BitPos, HashSet<BitPos>>::new();
    let mut zero = 0usize;
    for t in geo.indices().as_chunks::<3>().0 {
        let q = t.map(|i| Vec3::from(geo.vertices()[i as usize].position));
        let mut p = q.map(bits);
        if (q[1] - q[0]).cross(q[2] - q[0]).length() == 0.0 {
            zero += 1;
        }
        for e in 0..3 {
            let (a, b, c) = (p[e], p[(e + 1) % 3], p[(e + 2) % 3]);
            opp.entry((a.min(b), a.max(b))).or_default().insert(c);
            fan.entry(a).or_default().extend([b, c]);
        }
        let k = (0..3).min_by_key(|&k| p[k]).unwrap_or(0);
        p.rotate_left(k);
        *faces.entry(p).or_default() += 1;
    }
    let rep: u32 = faces.values().map(|n| n - 1).sum();
    let nm = opp.values().filter(|o| o.len() > 2).count();
    let open = opp.values().filter(|o| o.len() == 1).count();
    let hub = fan.values().map(HashSet::len).max().unwrap_or(0);
    println!(
        "{name}: topology: repeated same-winding faces {rep}, edges with 3+ opposite corners {nm} of {} ({:.1}%), open edges {open}, largest fan {hub}, zero-area faces {zero}",
        opp.len(),
        100.0 * nm as f64 / opp.len().max(1) as f64
    );
}

/// One line per mesh: levels, terminal cut, worst crack over 60 cuts, invariants.
fn report(name: &str, geo: &Geometry) -> Result<()> {
    dump_raw(name, geo)?;
    let tris = geo.indices().len() / 3;
    let t = Instant::now();
    let vg = match geo.virtualized(128) {
        Ok(v) => v,
        Err(e) => {
            println!("{name}: {tris} tris -> Err({e:?})");
            return Ok(());
        }
    };
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let dag = vg.dag().context("dag")?;
    let mut level = vec![0u32; usize::from(dag.max_lod) + 1];
    let mut bad = 0usize;
    for c in &dag.clusters {
        level[usize::from(c.lod_level)] += u32::from(c.tri_count);
        let s = Vec3::from(c.sphere.center);
        for p in decode_cluster(dag, c).iter().flatten() {
            let out = !p.is_finite() || p.distance(s) > c.sphere.radius * 1.00001 + 1e-9;
            let d = (*p - Vec3::from(c.center)).abs() - Vec3::from(c.half);
            bad += usize::from(out || d.max_element() > 1e-5 * c.radius.max(1e-9));
        }
        if c.generating_group != INVALID_GROUP {
            let (g, p) = (
                &dag.groups[c.generating_group as usize],
                &dag.groups[c.storage_group as usize],
            );
            bad += usize::from(g.error >= p.error || !g.error.is_finite());
        }
    }
    let pinned = dag.pinned_group_count();
    let root: (u32, u32) = dag.groups[..pinned]
        .iter()
        .fold((0, 0), |a, g| (a.0 + u32::from(g.cluster_count), a.1 + g.tri_count));
    let open = original_open_positions(geo, dag);
    let border = source_border(geo, dag);
    let (mut worst_hole, mut hole_at) = (0usize, 0.0f32);
    let b = geo.bounds();
    let r = b.half_size.length().max(1e-9);
    let (mut worst, mut worst_at, mut a0, mut min_a) = (0usize, 0.0f32, 0.0f64, f64::MAX);
    let cuts = if tris > 400_000 { 12 } else { 60 };
    for k in 0..cuts {
        let d = r * 1.2 * 1.17f32.powi(k * 60 / cuts);
        let eye = b.center + Vec3::new(0.48, 0.6, 0.64) * d;
        let visible = cut(dag, eye, 935.0, 0.01 * r);
        let s = cut_stats(dag, &visible, &open);
        let h = holes(dag, &visible, &border);
        if h > worst_hole {
            worst_hole = h;
            hole_at = d / r;
        }
        if k == 0 {
            a0 = s.area;
        }
        min_a = min_a.min(s.area);
        if s.crack_half_edges > worst {
            worst = s.crack_half_edges;
            worst_at = d / r;
        }
    }
    println!(
        "{name}: {tris} tris, build {ms:.1} ms ({:.2} us/tri), tris/level {level:?}; terminal {pinned} pages {} clusters {} tris; unbalanced edges {worst} at {worst_at:.1}R, holes {worst_hole} at {hole_at:.1}R; min area {:.1}%; bad bounds/errors {bad}",
        ms * 1e3 / tris as f64,
        root.0,
        root.1,
        100.0 * min_a / a0.max(1e-30)
    );
    Ok(())
}

#[test]
fn aa_shapes() -> Result<()> {
    let mut r = Rng(7);
    println!("empty: {:?}", Geometry::new(Vec::new(), Vec::new()).err());
    let nan = Geometry::new(vec![up(Vec3::NAN), up(Vec3::X), up(Vec3::Z)], vec![0, 1, 2]);
    println!("NaN vertex: {:?}", nan.err());
    let inf = Geometry::new(vec![up(Vec3::INFINITY), up(Vec3::X), up(Vec3::Z)], vec![0, 1, 2]);
    println!("inf vertex: {:?}", inf.err());
    report("one triangle", &soup(&[[Vec3::ZERO, Vec3::X, Vec3::Z]])?)?;
    report("one point triangle", &soup(&[[Vec3::ONE; 3]])?)?;
    let line: Vec<[Vec3; 3]> = (0..3000)
        .map(|k| [0.0, 1.0, 2.0].map(|o| Vec3::X * (k as f32 + o)))
        .collect();
    report("collinear 3000", &soup(&line)?)?;
    report("all same point 5000", &soup(&vec![[Vec3::ONE; 3]; 5000])?)?;
    report("same triangle x5000", &soup(&vec![[Vec3::ZERO, Vec3::X, Vec3::Z]; 5000])?)?;
    let box1 = hard_box(24)?;
    report("hard box", &box1)?;
    report("hard box x2 exact copy", &shared_copies(&box1, 2)?)?;
    let sphere = Geometry::sphere_geometry(2.5, 96, 64)?;
    report("sphere", &sphere)?;
    report("sphere x2 exact copy", &shared_copies(&sphere, 2)?)?;
    report("sphere x3 exact copy", &shared_copies(&sphere, 3)?)?;
    let t120 = terrain(120)?;
    report("terrain 120", &t120)?;
    report("terrain 120 x2 exact copy", &shared_copies(&t120, 2)?)?;
    // One face in ten is stored twice.
    let mut i = t120.indices().to_vec();
    for t in t120.indices().as_chunks::<3>().0.iter().step_by(10) {
        i.extend_from_slice(t);
    }
    report("terrain 120 + 10% repeated faces", &Geometry::new(t120.vertices().to_vec(), i)?)?;
    // Pages of a book: k sheets share one spine.
    for k in [3u32, 8] {
        let mut v = Vec::with_capacity(k as usize * 2500);
        let mut i = Vec::with_capacity(k as usize * 15_000);
        for s in 0..k {
            let a = s as f32 / k as f32 * 6.0;
            let g = grid(40, |x, y| Vec3::new(a.cos() * x, y, a.sin() * x))?;
            let base = v.len() as u32;
            v.extend_from_slice(g.vertices());
            i.extend(g.indices().iter().map(|q| q + base));
        }
        report(&format!("book of {k} sheets"), &Geometry::new(v, i)?)?;
    }
    let rand: Vec<[Vec3; 3]> = (0..60_000)
        .map(|_| {
            let c = r.v() * 10.0;
            [c + r.v() * 0.1, c + r.v() * 0.1, c + r.v() * 0.1]
        })
        .collect();
    report("random soup 60k", &soup(&rand)?)?;
    let dust: Vec<[Vec3; 3]> = (0..20_000)
        .flat_map(|_| {
            let c = r.v() * 10.0;
            let p = [r.v(), r.v(), r.v(), r.v()].map(|d| c + d * 0.05);
            [[p[0], p[1], p[2]], [p[0], p[3], p[1]], [p[1], p[3], p[2]], [p[2], p[3], p[0]]]
        })
        .collect();
    report("20k tetrahedra", &soup(&dust)?)?;
    let cube = Geometry::box_geometry(1.0, 1.0, 1.0)?;
    let parts: Vec<(&Geometry, Vec3)> = (0..8000)
        .map(|k| (&cube, Vec3::new((k % 20) as f32, (k / 20 % 20) as f32, (k / 400) as f32) * 1.5))
        .collect();
    report("8000 separate cubes", &merge(&parts)?)?;
    let parts: Vec<(&Geometry, Vec3)> = (0..8000)
        .map(|k| (&cube, Vec3::new((k % 20) as f32, (k / 20 % 20) as f32, (k / 400) as f32)))
        .collect();
    report("8000 touching cubes", &merge(&parts)?)?;
    report("disc fan 10k", &disc(10_000)?)?;
    report("disc fan 100k", &disc(100_000)?)?;
    let nest: Vec<[Vec3; 3]> = (0..30_000)
        .map(|_| {
            let (a, b) = (r.v().normalize_or(Vec3::X), r.v().normalize_or(Vec3::Z));
            [a * 5.0, b * 5.0, -(a + b) * 5.0]
        })
        .collect();
    report("30k faces through the origin", &soup(&nest)?)?;
    report("grid 1:1e5 aspect", &grid(150, |x, y| Vec3::new(x * 1e4, 0.0, y * 0.1))?)?;
    report("grid + far offset 1e6", &scaled(&t120, 0.001, Vec3::splat(1e6))?)?;
    report("tiny terrain 1e-6", &scaled(&t120, 1e-6, Vec3::ZERO)?)?;
    report("tiny terrain 1e-8", &scaled(&t120, 1e-8, Vec3::ZERO)?)?;
    report("huge terrain 1e12", &scaled(&t120, 1e12, Vec3::ZERO)?)?;
    report("flat terrain soup (unwelded) 300", &unweld_flat(&terrain(300)?)?)?;
    Ok(())
}

#[test]
fn ab_assets() -> Result<()> {
    let Ok(dir) = std::env::var("AUDIT_RAW_DIR") else {
        println!("set AUDIT_RAW_DIR");
        return Ok(());
    };
    let mut files: Vec<_> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "raw"))
        .collect();
    files.sort();
    for p in files {
        let name = p.file_stem().context("stem")?.to_string_lossy().into_owned();
        let (g, uv) = raw_mesh(&p)?;
        topology(&name, &g);
        report(&name, &g)?;
        // Bound of the obvious fix: drop repeated same-winding faces before the build.
        let mut seen = HashSet::with_capacity(g.indices().len() / 3);
        let mut kept = Vec::with_capacity(g.indices().len());
        for t in g.indices().as_chunks::<3>().0 {
            let mut p = t.map(|i| bits(Vec3::from(g.vertices()[i as usize].position)));
            let k = (0..3).min_by_key(|&k| p[k]).unwrap_or(0);
            p.rotate_left(k);
            if seen.insert(p) {
                kept.extend_from_slice(t);
            }
        }
        if kept.len() < g.indices().len() {
            report(&format!("{name} without repeats"), &Geometry::new(g.vertices().to_vec(), kept)?)?;
        }
        if cfg!(feature = "textured-geometry") {
            report(&format!("{name} +uv"), &g.with_uvs(uv)?)?;
        }
    }
    Ok(())
}

/// `SurfaceScratch::measure` against brute force on every sample, in `f64`.
#[test]
fn ac_measure_parity() -> Result<()> {
    let mut r = Rng(99);
    let (mut cases, mut worst, mut under) = (0u32, 0.0f64, 0u32);
    let mut scratch = SurfaceScratch::default();
    for case in 0..600u32 {
        let n = 4 + (r.next() % 160) as usize;
        let flat = [1.0, 0.1, 0.001][case as usize % 3];
        let size = [0.05, 0.3, 2.0][(case / 3) as usize % 3];
        let scale = [1.0, 1e-3, 1e3][(case / 9) as usize % 3];
        let mk = |r: &mut Rng| {
            let mut pos = Vec::with_capacity(n * 3);
            let mut t = Vec::with_capacity(n);
            for k in 0..n as u32 {
                let c = r.v();
                for _ in 0..3 {
                    let p = c + r.v() * size;
                    pos.push(Vec3::new(p.x, p.y * flat, p.z) * scale);
                }
                t.push([3 * k, 3 * k + 1, 3 * k + 2]);
            }
            (t, pos)
        };
        let (st, sp) = mk(&mut r);
        let (dt, dp) = mk(&mut r);
        let alive = vec![true; n];
        let got = scratch.measure((&st, &sp), (&dt, &dp), (&alive, true), (None, &[]), 0.0);
        let mut want = 0.0f32;
        for t in &st {
            let p = t.map(|i| sp[i as usize]);
            let third = 1.0 / 3.0;
            for s in [
                p[0],
                p[1],
                p[2],
                (p[0] + p[1]) * 0.5,
                (p[1] + p[2]) * 0.5,
                (p[2] + p[0]) * 0.5,
                p[0] * third + p[1] * third + p[2] * third,
            ] {
                let d = dt
                    .iter()
                    .map(|q| {
                        let [a, b, c] = q.map(|i| dp[i as usize]);
                        s.distance_squared(closest_point_on_triangle(s, a, b, c).0)
                    })
                    .fold(f32::INFINITY, f32::min);
                want = want.max(d);
            }
        }
        cases += 1;
        let rel = (f64::from(got) - f64::from(want)) / f64::from(want.max(1e-30));
        worst = worst.max(rel.abs());
        under += u32::from(rel < -1e-5);
    }
    println!("measure vs brute force: {cases} cases, worst relative d2 error {worst:.2e}, under-charged {under}");
    Ok(())
}

/// Cost of a group whose faces are far apart from the surface they are charged against.
#[test]
fn ad_measure_cost() -> Result<()> {
    let mut scratch = SurfaceScratch::default();
    let n = 2048usize;
    let mut r = Rng(5);
    let mut run = |name: &str, f: &mut dyn FnMut(&mut Rng, usize) -> [Vec3; 3]| {
        let (mut pos, mut t) = (Vec::with_capacity(n * 3), Vec::with_capacity(n));
        for k in 0..n {
            pos.extend(f(&mut r, k));
            let b = 3 * k as u32;
            t.push([b, b + 1, b + 2]);
        }
        // Coarse side: one face in four survives, moved so that nothing is skipped.
        let moved: Vec<Vec3> = pos.iter().map(|p| *p + Vec3::splat(1e-4)).collect();
        let alive: Vec<bool> = (0..n).map(|k| k % 4 == 0).collect();
        let mut ms = Vec::with_capacity(40);
        for _ in 0..40 {
            let s = Instant::now();
            std::hint::black_box(scratch.measure((&t, &pos), (&t, &moved), (&alive, true), (None, &[]), 0.0));
            ms.push(s.elapsed().as_secs_f64() * 1e3);
        }
        println!("measure {name}: median {:.3} ms p90 {:.3}", pct(&mut ms, 0.5), pct(&mut ms, 0.9));
    };
    run("sheet", &mut |r, k| {
        let c = Vec3::new((k % 45) as f32, r.f() * 0.1, (k / 45) as f32);
        [c, c + Vec3::X, c + Vec3::Z]
    });
    run("one cell + one far face", &mut |r, k| {
        let c = if k == 0 { Vec3::splat(1e4) } else { r.v() };
        [c, c + r.v() * 0.1, c + r.v() * 0.1]
    });
    run("two far clumps", &mut |r, k| {
        let c = r.v() + Vec3::new(1e4, 0.0, 1e4) * (k % 2) as f32;
        [c, c + r.v() * 0.1, c + r.v() * 0.1]
    });
    run("sparse diagonal", &mut |r, k| {
        let c = Vec3::new(k as f32, 0.0, k as f32);
        [c, c + r.v() * 0.1, c + r.v() * 0.1]
    });
    run("stacked walls", &mut |r, k| {
        let c = Vec3::new(0.0, k as f32 * 0.01, 0.0);
        [c, c + Vec3::X + r.v() * 0.01, c + Vec3::Z]
    });
    run("soup in a ball", &mut |r, _| {
        let c = r.v();
        [c, c + r.v() * 0.1, c + r.v() * 0.1]
    });
    let _ = HashSet::<u32>::new();
    Ok(())
}

/// Why the edges that a stalled level keeps cannot collapse. Walks the shipped level loop.
#[test]
fn ae_stall_reasons() -> Result<()> {
    use vela::dag::{self, DagBuildConfig, GroupSimplifyCtx, MeshletRaw, SimplifyWorkspace};
    let mut todo: Vec<(String, Geometry)> = Vec::with_capacity(8);
    let sphere = Geometry::sphere_geometry(2.5, 96, 64)?;
    todo.push(("sphere x2 exact copy".into(), shared_copies(&sphere, 2)?));
    if let Ok(dir) = std::env::var("AUDIT_RAW_DIR") {
        for n in ["wd_sofa", "shell", "wd_sports_coupe_mid_engine"] {
            let p = std::path::Path::new(&dir).join(format!("{n}.raw"));
            if p.exists() {
                todo.push((n.into(), raw_mesh(&p)?.0));
            }
        }
    }
    for (name, geo) in todo {
        let cfg = DagBuildConfig::default();
        let bounds = geo.bounds();
        let lattice = dag::DyadicLattice::from_bounds(bounds);
        let (mut cur, _, _) = dag::build_lod0_meshlets(geo.vertices(), geo.indices(), bounds, cfg);
        let mut verts = geo.vertices().to_vec();
        let sheet = dag::SheetTally::of_mesh(geo.vertices(), geo.indices(), 8).axis();
        for level in 0..8 {
            let (remap, n) = dag::weld_positions(&verts, &lattice);
            let canon = dag::ClusterCanon::build(&cur, &remap);
            let deg = canon.degrees(n as usize);
            let open = dag::detect_open_border_verts(&cur, &remap, &deg);
            let groups = dag::group_level_clusters(&cur, &canon, &deg, bounds, if level < 2 { 8 } else { 16 });
            let locked = dag::lock_group_boundaries(&groups, &canon, n as usize);
            let mut ws = SimplifyWorkspace::default();
            let (mut why, mut next_v, mut next_c) = ([0usize; 6], Vec::new(), Vec::<MeshletRaw>::new());
            let before: usize = cur.iter().map(|c| c.tris.len()).sum();
            for g in &groups {
                let refs: Vec<&MeshletRaw> = g.iter().map(|&c| &cur[c]).collect();
                let tin: usize = refs.iter().map(|c| c.tris.len()).sum();
                let out = dag::simplify_one_group(&mut ws, &refs, &GroupSimplifyCtx {
                    #[cfg(feature = "textured-geometry")]
                    uvs: None,
                    vertices: &verts,
                    pos_remap: &remap,
                    locked_canon: &locked,
                    open_canon: &open,
                    lattice: &lattice,
                    cfg,
                    unlock_all: false,
                    target_tris: (tin * 38 / 100).max(16),
                    sheet,
                });
                let tout: usize = out.clusters.iter().map(|c| c.tris.len()).sum();
                if tout * 2 > tin {
                    classify(&ws, &mut why);
                }
                let base = next_v.len() as u32;
                next_v.extend_from_slice(&out.vertices);
                next_c.extend(out.clusters.into_iter().map(|mut c| {
                    c.tris.iter_mut().flatten().for_each(|i| *i += base);
                    c
                }));
            }
            let after: usize = next_c.iter().map(|c| c.tris.len()).sum();
            println!("{name} L{level}: {before} -> {after} tris, {} groups; edges left in stuck groups: both ends locked {}, repeated same-winding face {}, 3+ faces {}, open->interior or one locked end {}, other (fold/thin/link) {}", groups.len(), why[0], why[1], why[2], why[3], why[4]);
            if next_c.len() >= cur.len() || after == before || next_c.len() < 2 {
                break;
            }
            (verts, cur) = (next_v, next_c);
        }
    }
    Ok(())
}

fn classify(ws: &vela::dag::SimplifyWorkspace, why: &mut [usize; 6]) {
    let mut seen = std::collections::HashMap::<(u32, u32), Vec<(u32, bool)>>::new();
    for (t, _) in ws.tris.iter().zip(&ws.tri_alive).filter(|(_, a)| **a) {
        let c = t.map(|v| ws.local_canon[v as usize]);
        for e in 0..3 {
            let (a, b, o) = (c[e], c[(e + 1) % 3], c[(e + 2) % 3]);
            seen.entry((a.min(b), a.max(b))).or_default().push((o, a < b));
        }
    }
    for ((a, b), f) in seen {
        let l = [a, b].map(|c| ws.local_locked[ws.canon_head[c as usize] as usize]);
        let o = [a, b].map(|c| ws.local_open[ws.canon_head[c as usize] as usize]);
        let distinct: HashSet<u32> = f.iter().map(|x| x.0).collect();
        let sides: HashSet<(u32, bool)> = f.iter().copied().collect();
        let k = if l[0] && l[1] {
            0
        } else if sides.len() < f.len() {
            1
        } else if distinct.len() > 2 {
            2
        } else if l[0] != l[1] || o[0] != o[1] {
            3
        } else {
            4
        };
        why[k] += 1;
    }
}

/// Texture shift a simplified level shows, against the geometric error it claims. A cluster is
/// drawn once the error of the group that made it projects to one pixel, so a shift of `k` times
/// that error is `k` pixels of texture swim at the switch.
#[cfg(feature = "textured-geometry")]
#[test]
fn af_uv_error() -> Result<()> {
    use vela::dag::DagBuildConfig;
    let warp = |x: f32, k: f32, a: f32| x + a * (std::f32::consts::TAU * k * x).sin();
    let plane = |f: &dyn Fn(f32, f32) -> [f32; 2]| -> Result<Geometry> {
        let g = grid(128, |x, y| Vec3::new(x * 10.0, 0.0, y * 10.0))?;
        let uv = g.vertices().iter().map(|v| f(v.position[0] / 10.0, v.position[2] / 10.0)).collect();
        Ok(g.with_uvs(uv)?)
    };
    let mut todo: Vec<(String, Geometry)> = Vec::with_capacity(8);
    todo.push(("flat plane, linear uv".into(), plane(&|x, y| [x, y])?));
    todo.push(("flat plane, uv bent by 2%".into(), plane(&|x, y| [0.02 + 0.95 * warp(x, 4.0, 0.02), y])?));
    let s = Geometry::sphere_geometry(2.5, 96, 64)?;
    let uv = s.vertices().iter().map(|v| {
        let p = Vec3::from(v.position) / 2.5;
        [p.z.atan2(p.x) / std::f32::consts::TAU + 0.5, p.y.clamp(-1.0, 1.0).acos() / std::f32::consts::PI]
    }).collect();
    todo.push(("sphere, lat-long uv".into(), s.with_uvs(uv)?));
    if let Ok(dir) = std::env::var("AUDIT_RAW_DIR") {
        for n in ["akm_view", "ref_cc0_akm54"] {
            let p = std::path::Path::new(&dir).join(format!("{n}.raw"));
            if p.exists() {
                let (g, uv) = raw_mesh(&p)?;
                todo.push((n.into(), g.with_uvs(uv)?));
            }
        }
    }
    for (name, geo) in todo {
        let src_uv = geo.uvs().context("uv")?;
        let tris: Vec<([Vec3; 3], [[f32; 2]; 3], f32)> = geo
            .indices()
            .as_chunks::<3>()
            .0
            .iter()
            .filter_map(|t| {
                let p = t.map(|i| Vec3::from(geo.vertices()[i as usize].position));
                let u = t.map(|i| src_uv[i as usize]);
                let wa = (p[1] - p[0]).cross(p[2] - p[0]).length();
                let ua = ((u[1][0] - u[0][0]) * (u[2][1] - u[0][1]) - (u[2][0] - u[0][0]) * (u[1][1] - u[0][1])).abs();
                (wa > 0.0 && ua > 0.0).then(|| (p, u, (wa / ua).sqrt()))
            })
            .collect();
        let vg = geo.virtualized_with(DagBuildConfig::default())?;
        let dag = vg.dag().context("dag")?;
        for level in 1..=dag.max_lod {
            let (mut ratio, mut shift, mut err) = (Vec::new(), 0.0f32, 0.0f32);
            for (ci, c) in dag.clusters.iter().enumerate().filter(|(_, c)| c.lod_level == level) {
                let e = dag.groups[c.generating_group as usize].error;
                err = err.max(e);
                let v = dag.decode_cluster_vertices(ci, geo.vertices());
                let uv: Vec<[f32; 2]> = dag.cluster_uvs(ci).context("cluster uv")?.collect();
                for &t in &dag.local_tris[c.tri_offset as usize..][..usize::from(c.tri_count)] {
                    let k = [t & 511, t >> 9 & 511, t >> 18 & 511].map(|i| i as usize);
                    let p = k.map(|i| Vec3::from(v[i].position));
                    for b in [[0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.34, 0.33, 0.33]] {
                        let q = p[0] * b[0] + p[1] * b[1] + p[2] * b[2];
                        let u = [0, 1].map(|a| uv[k[0]][a] * b[0] + uv[k[1]][a] * b[1] + uv[k[2]][a] * b[2]);
                        // The smallest shift to any source face within the claimed error: charts may overlap.
                        let mut best = f32::INFINITY;
                        for (tp, tu, density) in &tris {
                            let (c, l) = closest_point_on_triangle(q, tp[0], tp[1], tp[2]);
                            if c.distance(q) > e * 1.01 + 1e-5 {
                                continue;
                            }
                            let l: [f32; 3] = l.into();
                            let s = [0, 1].map(|a| tu[0][a] * l[0] + tu[1][a] * l[1] + tu[2][a] * l[2] - u[a]);
                            best = best.min(s[0].hypot(s[1]) * density);
                        }
                        if best.is_finite() {
                            shift = shift.max(best);
                            ratio.push(f64::from(best / e));
                        }
                    }
                }
            }
            if !ratio.is_empty() {
                println!(
                    "{name} L{level}: {} samples, max claimed error {err:.2e}, max texture shift {shift:.2e} (world); shift / error median {:.2} p90 {:.2} max {:.1}",
                    ratio.len(),
                    pct(&mut ratio, 0.5),
                    pct(&mut ratio, 0.9),
                    pct(&mut ratio, 1.0)
                );
            }
        }
    }
    Ok(())
}
