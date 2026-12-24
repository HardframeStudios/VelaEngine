//! Camera frames and spawn+despawn frames of the old and the new engine, interleaved one by one.
use audit_core::{Res, Rng, load, quantiles, us};
use std::time::Instant;
macro_rules! engine {
    ($m:ident, $v:ident) => {
        mod $m {
            use super::*;
            use $v::prelude::*;
            pub struct World(Scene, Object, Vec<Object>, RenderList, Geometry, Rng, f32);
            impl World {
                pub fn new(n: usize) -> Res<Self> {
                    let mut s = Scene::new();
                    s.reserve(n + 1);
                    let cam = s.add("cam").with(Camera::perspective(60., 0.1, 500.)).id();
                    let g = Geometry::box_geometry(1., 1., 1.)?;
                    let mut w = Self(
                        s,
                        cam,
                        Vec::with_capacity(n + 1),
                        RenderList::new(),
                        g,
                        Rng(9),
                        (n as f32).cbrt() * 3.,
                    );
                    for _ in 0..n {
                        w.spawn();
                    }
                    Ok(w)
                }
                fn spawn(&mut self) {
                    let side = self.6;
                    let [x, y, z] = [0; 3].map(|_| self.5.range(-side, side));
                    let id = self
                        .0
                        .add("o")
                        .at(x, y, z)
                        .with(Mesh::new(self.4.clone(), 0x808080))
                        .id();
                    self.2.push(id);
                }
                pub fn frame(&mut self, f: usize, pair: bool) -> Res<f64> {
                    self.0.transform_mut(self.1)?.rotation = Quat::from_rotation_y(f as f32 * 0.01);
                    if pair {
                        let i = self.5.below(self.2.len());
                        let id = self.2.swap_remove(i);
                        self.0.remove(id)?;
                        self.spawn();
                    }
                    let t = Instant::now();
                    self.0.update_world();
                    self.3.extract(&self.0, self.1, 1920, 1080)?;
                    Ok(us(t))
                }
            }
        }
    };
}
engine!(new, vela);
engine!(old, vela_old);
fn main() -> Res {
    for arg in std::env::args().skip(1) {
        let n: usize = arg.parse()?;
        let frames = if n > 500_000 { 150 } else { 1500 };
        let (mut oc, mut op) = (old::World::new(n)?, old::World::new(n)?);
        let (mut nc, mut np) = (new::World::new(n)?, new::World::new(n)?);
        let mut t: [Vec<f64>; 4] = Default::default();
        for f in 0..frames + 5 {
            // Rotate who goes first: a neighbour's cache debris must not favour one.
            for k in 0..4 {
                let k = (k + f) % 4;
                let v = match k {
                    0 => oc.frame(f, false)?,
                    1 => op.frame(f, true)?,
                    2 => nc.frame(f, false)?,
                    _ => np.frame(f, true)?,
                };
                if f >= 5 {
                    t[k].push(v);
                }
            }
        }
        let ratio = |a: usize, b: usize| {
            let mut r: Vec<f64> = t[a].iter().zip(&t[b]).map(|(a, b)| a / b).collect();
            quantiles(&mut r)[1]
        };
        let r = [
            ("old pair/old camera", ratio(1, 0)),
            ("new pair/new camera", ratio(3, 2)),
            ("new camera/old camera", ratio(2, 0)),
            ("old pair/new pair", ratio(1, 3)),
        ];
        for (name, v) in ["old camera", "old pair", "new camera", "new pair"]
            .iter()
            .zip(&mut t)
        {
            let min = v.iter().copied().fold(f64::MAX, f64::min);
            println!(
                "{n:>8} {name:<11} p10/p50/p90 {:.0?} min {min:.0} us",
                quantiles(v)
            );
        }
        println!("         paired medians {r:.2?}, load {}", load());
    }
    Ok(())
}
