//! Shared botanical meshes. All dimensions in metres, Y up.
use super::world::{Rng, maybe_cluster};
use anyhow::Result;
use std::f32::consts::TAU;
use vela::prelude::*;

pub struct Shape {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}
pub fn radial(angle: f32) -> Vec3 {
    let (s, c) = angle.sin_cos();
    Vec3::new(c, 0., s)
}
impl Shape {
    pub fn new(faces: usize) -> Self {
        Self {
            vertices: Vec::with_capacity(faces * 2),
            indices: Vec::with_capacity(faces * 3),
        }
    }
    pub fn tube(&mut self, a: Vec3, b: Vec3, r: f32, end: f32, n: u32) {
        let axis = (b - a).normalize_or(Vec3::Y);
        let x = axis.any_orthonormal_vector();
        let z = axis.cross(x);
        let base = self.vertices.len() as u32;
        for j in 0..n {
            let (s, c) = (j as f32 * TAU / n as f32).sin_cos();
            let dir = x * c + z * s;
            let normal = (dir * (b - a).length() + axis * (r - end)).normalize_or(dir);
            self.vertices.push(Vertex::new(a + dir * r, normal));
            self.vertices.push(Vertex::new(b + dir * end, normal));
            let i = base + j * 2;
            let k = base + ((j + 1) % n) * 2;
            self.indices.extend([i, k, i + 1, i + 1, k, k + 1]);
        }
    }
    // A folded lance, wound on both sides for back-face culled shadow and colour passes.
    pub fn leaf(&mut self, a: Vec3, dir: Vec3, w: f32) {
        let side = dir.cross(Vec3::Y).normalize_or(Vec3::X) * w;
        let mid = a + dir * 0.46 + Vec3::Y * w * 0.54;
        let i = self.vertices.len() as u32;
        for p in [a, mid - side, mid + side, a + dir] {
            self.vertices.push(Vertex::new(
                p,
                (Vec3::Y * 0.65 + dir.normalize_or(Vec3::Y)).normalize_or(Vec3::Y),
            ));
        }
        self.indices.extend([
            i,
            i + 1,
            i + 2,
            i + 1,
            i + 3,
            i + 2,
            i,
            i + 2,
            i + 1,
            i + 1,
            i + 2,
            i + 3,
        ]);
    }
    pub fn mesh(self, rgb: [f32; 3], cluster: Option<u32>) -> Result<Mesh> {
        let geom = maybe_cluster(Geometry::new(self.vertices, self.indices)?, cluster)?;
        Ok(Mesh::new(
            geom,
            Material {
                color: Vec3::from_array(rgb),
                metalness: 0.,
                roughness: 0.91,
                emissive: Vec3::ZERO,
            },
        ))
    }
}
pub fn tree(kind: usize, rng: &mut Rng, cluster: Option<u32>) -> Result<[Mesh; 3]> {
    let fir = kind.is_multiple_of(3);
    let birch = kind % 3 == 1;
    let mut wood = Shape::new(6000);
    let mut leaves = [Shape::new(11000), Shape::new(11000)];
    let h = if fir { 15. } else { 11. };
    let r = if birch { 0.16 } else { 0.28 };
    let lean = radial(rng.f32() * TAU) * if fir { 0.23 } else { 0.95 };
    let stem = |v: f32| Vec3::Y * (v * h) + lean * v * v + Vec3::X * (v * 9.).sin() * 0.09;
    // Continuous rings share vertices even where the trunk curves.
    let sides = 40;
    for i in 0..=48 {
        let t = i as f32 / 48.;
        let radius = r * ((1. - t).powf(0.74) + 0.6 * (-t * 40.).exp());
        for j in 0..sides {
            let angle = TAU * j as f32 / sides as f32;
            let dir = radial(angle);
            let ridge = (angle * 13. + t * 4.).sin() * 0.06 + (angle * 7. - t * 3.).cos() * 0.055;
            let p = stem(t) + dir * radius * (1. + ridge);
            let normal = (dir + radial(angle + 1.57) * ridge * 4.).normalize();
            wood.vertices.push(Vertex::new(p, normal));
            if i < 48 {
                let a = i * sides + j;
                let b = i * sides + (j + 1) % sides;
                wood.indices
                    .extend([a, a + sides, b, b, a + sides, b + sides]);
            }
        }
    }
    for i in 0..10 {
        let d = radial(i as f32 * 2.4);
        wood.tube(
            Vec3::Y * 0.43,
            d * rng.range(0.6, 1.34) - Vec3::Y * 0.15,
            r * 0.76,
            0.024,
            7,
        );
    }
    let count = if fir { 96 } else { 38 };
    for j in 0..count {
        let t = j as f32 / count as f32;
        let v = if fir {
            0.17 + 0.82 * t
        } else {
            0.31 + 0.66 * t
        };
        let a = stem(v);
        let angle = j as f32 * 2.4 + rng.range(-0.2, 0.2);
        let length = rng.range(1.7, 3.35) * if fir { 1.05 - t } else { (1. - t * t).sqrt() };
        let dir = radial(angle);
        let b = a
            + dir * length
            + Vec3::Y
                * if fir {
                    rng.range(-0.65, 0.15) * length * 0.4
                } else {
                    rng.range(0.9, 2.7)
                };
        wood.tube(a, b, 0.061 * (1. - t) + 0.014, 0.012, 6);
        for k in 0..if fir { 9 } else { 12 } {
            let u = 0.25 + 0.75 * k as f32 / 12.;
            let start = a.lerp(b, u);
            let side = if k % 2 == 0 { 1. } else { -1. };
            let twig = radial(angle + side * rng.range(0.4, 1.55));
            let tip = if fir {
                start + (twig * 0.36 - Vec3::Y * 0.13) * length
            } else {
                start + twig * rng.range(0.45, 1.28) + Vec3::Y * rng.range(0.15, 1.1)
            };
            wood.tube(start, tip, 0.019, 0.004, 4);
            let layer = usize::from(rng.f32() < 0.24 + t * 0.42);
            for _ in 0..if fir { 6 } else { 14 } {
                let p = start.lerp(tip, rng.f32());
                let d = radial(rng.f32() * TAU);
                if fir {
                    leaves[layer].leaf(
                        p,
                        (d * 0.32 + twig * 0.32 - Vec3::Y * rng.range(0.06, 0.48))
                            * (1.15 - t * 0.65),
                        0.108,
                    );
                } else {
                    let q = p + d * rng.range(0.15, 0.5) + Vec3::Y * rng.range(-0.29, 0.34);
                    leaves[layer].leaf(p, q - p, if birch { 0.094 } else { 0.13 });
                }
            }
        }
    }
    let [shade, sun] = leaves;
    let bark = if birch {
        [0.52, 0.47, 0.38]
    } else {
        [0.125, 0.063, 0.032]
    };
    let (dark, light) = match kind % 6 {
        0 | 3 => ([0.024, 0.086, 0.044], [0.067, 0.165, 0.061]),
        4 => ([0.31, 0.12, 0.018], [0.69, 0.34, 0.034]),
        1 => ([0.12, 0.23, 0.021], [0.34, 0.47, 0.055]),
        _ => ([0.045, 0.14, 0.019], [0.17, 0.32, 0.036]),
    };
    Ok([
        wood.mesh(bark, cluster)?,
        shade.mesh(dark, cluster)?,
        sun.mesh(light, cluster)?,
    ])
}

pub fn grass(rng: &mut Rng, fern: bool) -> Shape {
    let mut shape = Shape::new(900);
    for i in 0..if fern { 11 } else { 36 } {
        let angle = i as f32 * 2.4;
        let d = radial(angle);
        if fern {
            let tip = (d + Vec3::Y * rng.range(0.4, 1.5)) * rng.range(0.29, 0.61);
            for j in 0..18 {
                let t = j as f32 / 18.;
                let p = tip * t + Vec3::Y * (t * (1. - t) * 0.62 - 0.045);
                let side = radial(angle + if j % 2 == 0 { 1.17 } else { -1.17 });
                shape.leaf(p, side * (0.17 * (1. - t) + 0.03), 0.035 * (1. - t) + 0.012);
                shape.leaf(p, tip / 16. + Vec3::Y * (1. - 2. * t) * 0.034, 0.009);
            }
        } else {
            let root = d * rng.range(0., 0.67) - Vec3::Y * 0.083;
            let h = rng.range(0.15, 0.46);
            for _ in 0..6 {
                shape.leaf(
                    root,
                    radial(rng.f32() * TAU) * rng.range(0.02, 0.21)
                        + Vec3::Y * h * rng.range(0.6, 1.1),
                    rng.range(0.009, 0.026),
                );
            }
        }
    }
    shape
}

pub fn debris(rng: &mut Rng, cluster: Option<u32>) -> Result<Vec<(&'static str, Mesh)>> {
    let mut log = Shape::new(700);
    let mut stump = Shape::new(700);
    let mut nest = Shape::new(2400);
    let mut stems = Shape::new(420);
    let mut caps = Shape::new(900);
    let mut moss = Shape::new(1400);
    let mut sticks = Shape::new(400);
    let y = Vec3::Y;
    log.tube(
        -Vec3::X * 1.6 + y * 0.12,
        Vec3::X * 1.6 + y * 0.17,
        0.22,
        0.14,
        16,
    );
    stump.tube(-y * 0.14, y * 0.51, 0.39, 0.29, 18);
    stump.tube(y * 0.51, y * 0.52, 0.29, 0.001, 18);
    nest.tube(-y * 0.13, y * 0.51, 0.81, 0.21, 24);
    nest.tube(y * 0.51, y * 0.56, 0.21, 0.001, 24);
    for i in 0..220 {
        let d = radial(2.4 * i as f32);
        let r = rng.range(0., 0.72);
        let p = d * r + y * (0.54 - (r - 0.18).max(0.) * 1.05);
        nest.tube(p, p + radial(rng.f32() * TAU) * 0.134, 0.014, 0.007, 4);
    }
    for i in 0..10 {
        let d = radial(2.4 * i as f32);
        stump.tube(y * 0.34, d * 0.64 - y * 0.09, 0.15, 0.037, 7);
        log.tube(
            Vec3::X * rng.range(-1.5, 1.5) + y * 0.18,
            d * 0.53 + y * rng.range(0.2, 0.64),
            0.053,
            0.015,
            6,
        );
        let a = d * rng.f32();
        let b = a + radial(rng.f32() * TAU) * rng.range(0.24, 0.87);
        sticks.tube(a, b + y * 0.067, 0.029, 0.012, 5);
        sticks.tube(a.lerp(b, 0.5), b + d * 0.23, 0.014, 0.003, 5);
        let base = d * rng.range(0.04, 0.44);
        let h = rng.range(0.084, 0.21);
        let p = base + y * h;
        stems.tube(base - y * 0.064, p, h * 0.17, h * 0.11, 8);
        caps.tube(p - y * h * 0.13, p + y * h * 0.19, h * 0.63, h * 0.46, 12);
        caps.tube(p + y * h * 0.19, p + y * h * 0.32, h * 0.46, 0.001, 12);
    }
    for i in 0..42 {
        let p = radial(i as f32 * 2.4) * rng.range(0., 0.59);
        let h = rng.range(0.06, 0.18);
        moss.tube(p - y * 0.13, p + y * h, h * 1.8, h * 0.74, 7);
        moss.tube(p + y * h, p + y * h * 1.23, h * 0.74, 0.001, 7);
    }
    let mut items = Vec::with_capacity(7);
    for (name, shape, col) in [
        ("snag", log, [0.113, 0.056, 0.023]),
        ("stump", stump, [0.19, 0.105, 0.041]),
        ("anthill", nest, [0.125, 0.055, 0.017]),
        ("stems", stems, [0.78, 0.63, 0.43]),
        ("caps", caps, [0.79, 0.092, 0.012]),
        ("moss", moss, [0.13, 0.224, 0.014]),
        ("sticks", sticks, [0.19, 0.104, 0.039]),
    ] {
        items.push((name, shape.mesh(col, cluster)?.as_static()));
    }
    Ok(items)
}
