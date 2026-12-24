//! Paired: the same edits against the old and the new engine, frames interleaved.
use audit_core::{Res, Rng, quantiles, us};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::atomic::{AtomicU64, Ordering::Relaxed},
    time::Instant,
};
static CALLS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
struct Counting;
// SAFETY: forwards to the system allocator and only counts.
unsafe impl GlobalAlloc for Counting {
    // SAFETY: same contract as the caller's.
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        CALLS.fetch_add(1, Relaxed);
        BYTES.fetch_add(l.size() as u64, Relaxed);
        unsafe { System.alloc(l) }
    }
    // SAFETY: same contract as the caller's.
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    // SAFETY: same contract as the caller's.
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        CALLS.fetch_add(1, Relaxed);
        BYTES.fetch_add(n as u64, Relaxed);
        unsafe { System.realloc(p, l, n) }
    }
}
#[global_allocator]
static ALLOC: Counting = Counting;

#[derive(Default)]
struct Out {
    sync: Vec<f64>,
    extract: Vec<f64>,
    calls: u64,
    bytes: u64,
    rebuilds: u64,
    rows: u64,
    max: f64,
    disp: usize,
}
#[derive(Clone, Copy, PartialEq)]
enum Case {
    Camera,
    Pair,
    PairShared,
    Pairs100,
    DespawnOnly,
    SpawnOnly,
    RandomLives,
    Bullets,
    Purge,
}
macro_rules! engine {
    ($m:ident, $v:ident, $pre:expr, $disp:expr) => {
        mod $m {
            use super::*;
            use $v::prelude::*;
            pub struct World {
                pub s: Scene,
                cam: Object,
                pub ids: Vec<Object>,
                list: RenderList,
                g: Geometry,
                r: Rng,
                base: u64,
                side: f32,
            }
            impl World {
                pub fn new(n: usize) -> Res<Self> {
                    let mut r = Rng(n as u64);
                    let g = [
                        Geometry::box_geometry(1., 1., 1.)?,
                        Geometry::sphere_geometry(0.5, 8, 6)?,
                    ];
                    let mut s = Scene::new();
                    s.reserve(n + 1);
                    let cam = s.add("cam").with(Camera::perspective(60., 0.1, 500.)).id();
                    let side = (n as f32).cbrt() * 3.;
                    let mut ids = Vec::with_capacity(n * 2);
                    for i in 0..n {
                        ids.push(
                            s.add("o")
                                .at(
                                    r.range(-side, side),
                                    r.range(-side, side),
                                    r.range(-side, side),
                                )
                                .with(Mesh::new(g[i & 1].clone(), 0x808080))
                                .id(),
                        );
                    }
                    Ok(Self {
                        s,
                        cam,
                        ids,
                        list: RenderList::new(),
                        g: g[0].clone(),
                        r,
                        base: 0,
                        side,
                    })
                }
                fn spawn(&mut self, g: Geometry) {
                    // Born where the others stand, so the view keeps its load.
                    let side = self.side;
                    let [x, y, z] = [0; 3].map(|_| self.r.range(-side, side));
                    let id = self
                        .s
                        .add("new")
                        .at(x, y, z)
                        .with(Mesh::new(g, 0xffffff))
                        .id();
                    self.ids.push(id);
                }
                fn kill(&mut self) -> Res {
                    if self.ids.is_empty() {
                        return Ok(());
                    }
                    let i = self.r.below(self.ids.len());
                    let id = self.ids.swap_remove(i);
                    self.s.remove(id)?;
                    Ok(())
                }
                pub fn frame(&mut self, f: usize, case: Case, out: Option<&mut Out>) -> Res {
                    self.s.transform_mut(self.cam)?.rotation =
                        Quat::from_rotation_y(f as f32 * 0.01);
                    match case {
                        Case::Camera => {}
                        Case::Pair => {
                            self.kill()?;
                            let g = Geometry::box_geometry(1., 1., 1.)?;
                            self.spawn(g);
                        }
                        Case::PairShared => {
                            self.kill()?;
                            let g = self.g.clone();
                            self.spawn(g);
                        }
                        Case::Pairs100 => {
                            for _ in 0..100 {
                                self.kill()?;
                            }
                            for _ in 0..100 {
                                let g = self.g.clone();
                                self.spawn(g);
                            }
                        }
                        Case::Purge => {
                            for _ in 0..100 {
                                self.kill()?;
                            }
                        }
                        Case::DespawnOnly => self.kill()?,
                        Case::SpawnOnly => {
                            let g = self.g.clone();
                            self.spawn(g);
                        }
                        Case::RandomLives => {
                            for _ in 0..self.r.below(5) {
                                self.kill()?;
                            }
                            for _ in 0..self.r.below(5) {
                                let g = self.g.clone();
                                self.spawn(g);
                            }
                        }
                        // Shots live 60 frames: born at the back, die in order.
                        Case::Bullets => {
                            for _ in 0..4 {
                                let g = self.g.clone();
                                self.spawn(g);
                            }
                            if f % 60 >= 30 {
                                for _ in 0..8 {
                                    let at = self.ids.len() - 100.min(self.ids.len());
                                    let id = self.ids.remove(at);
                                    self.s.remove(id)?;
                                }
                            }
                        }
                    }
                    let pre: fn(&mut Scene) = $pre;
                    pre(&mut self.s);
                    let (c, b) = (CALLS.load(Relaxed), BYTES.load(Relaxed));
                    let t = Instant::now();
                    self.s.update_world();
                    let a = us(t);
                    let t = Instant::now();
                    self.list.extract(&self.s, self.cam, 1920, 1080)?;
                    let e = us(t);
                    let Some(out) = out else {
                        self.base = self.list.table.rebuilds;
                        return Ok(());
                    };
                    out.calls += CALLS.load(Relaxed) - c;
                    out.bytes += BYTES.load(Relaxed) - b;
                    out.sync.push(a);
                    out.extract.push(e);
                    out.max = out.max.max(a + e);
                    out.rebuilds = self.list.table.rebuilds - self.base;
                    out.rows += self.list.stats.refreshed as u64;
                    let disp: fn(&Scene) -> usize = $disp;
                    out.disp = out.disp.max(disp(&self.s));
                    Ok(())
                }
            }
        }
    };
}
engine!(old, vela_old, |_| (), |_| 0);
// Log only: rows are never put back, the column is sorted at the same limit.
engine!(
    log,
    vela,
    |s| if let Some(c) = s.components.get_mut::<Mesh>() {
        if c.displaced.len() <= c.displaced_limit() {
            c.repaired_epoch = c.last_move_epoch
        } else {
            c.disordered = true
        }
    },
    |s| s.components.get::<Mesh>().map_or(0, |c| c.displaced.len())
);
engine!(new, vela, |_| (), |s| s
    .components
    .get::<Mesh>()
    .map_or(0, |c| c.displaced.len()));

fn show(name: &str, n: usize, tag: &str, o: &mut Out) -> f64 {
    let f = o.sync.len() as f64;
    let mut total: Vec<f64> = o.sync.iter().zip(&o.extract).map(|(a, b)| a + b).collect();
    let min = total.iter().copied().fold(f64::MAX, f64::min);
    let (s, e, t) = (
        quantiles(&mut o.sync),
        quantiles(&mut o.extract),
        quantiles(&mut total),
    );
    println!(
        "{name:12} {n:>8} {tag}: total {:>9.1} (min {min:.1}, p90 {:.1}, max {:.0}) = world {:>8.1} + extract {:>8.1} us | rows {:>8.0} rebuilds {:>3}/{f} displaced<= {} | {:.2} allocs {:.0} B",
        t[1],
        t[2],
        o.max,
        s[1],
        e[1],
        o.rows as f64 / f,
        o.rebuilds,
        o.disp,
        o.calls as f64 / f,
        o.bytes as f64 / f
    );
    t[1]
}
fn main() -> Res {
    println!("load {}", audit_core::load());
    let only = std::env::var("CASE").ok();
    let vs_log = std::env::var("LOG").is_ok();
    let sizes: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    for n in sizes {
        let frames = if let Some(f) = std::env::var("FRAMES").ok().and_then(|f| f.parse().ok()) {
            f
        } else if n >= 1_000_000 {
            31
        } else {
            301
        };
        let mut cam = [0.; 2];
        for (name, case) in [
            ("camera", Case::Camera),
            ("pair", Case::Pair),
            ("pair shared", Case::PairShared),
            ("100 pairs", Case::Pairs100),
            ("despawn", Case::DespawnOnly),
            ("spawn", Case::SpawnOnly),
            ("random", Case::RandomLives),
            ("bullets", Case::Bullets),
            ("purge 100", Case::Purge),
        ] {
            if only
                .as_deref()
                .is_some_and(|o| o != name && name != "camera")
            {
                continue;
            }
            if vs_log {
                let (mut w, mut o) = (log::World::new(n)?, Out::default());
                for f in 0..frames + 4 {
                    w.frame(f, case, (f >= 4).then_some(&mut o))?;
                }
                show(name, n, "log", &mut o);
            }
            if std::env::var("LOG").as_deref() == Ok("only") {
                let (mut w, mut o) = (new::World::new(n)?, Out::default());
                for f in 0..frames + 4 {
                    w.frame(f, case, (f >= 4).then_some(&mut o))?;
                }
                show(name, n, "new", &mut o);
                continue;
            }
            let (mut a, mut b) = (old::World::new(n)?, new::World::new(n)?);
            let (mut oa, mut ob) = (Out::default(), Out::default());
            for f in 0..frames + 4 {
                let on = f >= 4;
                if f % 2 == 0 {
                    a.frame(f, case, on.then_some(&mut oa))?;
                    b.frame(f, case, on.then_some(&mut ob))?;
                } else {
                    b.frame(f, case, on.then_some(&mut ob))?;
                    a.frame(f, case, on.then_some(&mut oa))?;
                }
            }
            let (x, y) = (show(name, n, "old", &mut oa), show(name, n, "new", &mut ob));
            if case == Case::Camera {
                cam = [x, y];
            } else {
                println!(
                    "{:22} old {:.2}x camera, new {:.2}x camera, {:.1}x faster",
                    "",
                    x / cam[0],
                    y / cam[1],
                    x / y
                );
            }
        }
    }
    println!("load {}", audit_core::load());
    Ok(())
}
