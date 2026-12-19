//! Sparse surface nets for equal-volume liquid parcels. No world-space box:
//! distant drops cost only their own kernel footprints, not the space between.
use super::Liquid;
use glam::{IVec3, Vec3};
use std::collections::HashMap;

#[derive(Clone, Copy, Default)]
pub struct Sample {
    pub density: f32,
    pub outward: Vec3,
}
#[derive(Default)]
pub struct Vertex {
    pub position: Vec3,
    pub normal: Vec3,
    pub crossings: u32,
}
pub struct LiquidSurface {
    pub samples: HashMap<IVec3, Sample>,
    pub keys: Vec<IVec3>,
    pub cells: HashMap<IVec3, u32>,
    pub vertices: Vec<Vertex>,
    pub triangles: Vec<[u32; 3]>,
    pub threshold: f32,
}
impl LiquidSurface {
    /// Budgets for field samples, intersected cells and quads respectively.
    pub fn new(samples: usize, cells: usize, quads: usize) -> Self {
        Self {
            samples: HashMap::with_capacity(samples),
            keys: Vec::with_capacity(samples),
            cells: HashMap::with_capacity(cells),
            vertices: Vec::with_capacity(cells),
            triangles: Vec::with_capacity(2 * quads),
            threshold: 0.55,
        }
    }
    /// False on budget exhaustion or invalid input. Never publish a partial mesh.
    pub fn rebuild(&mut self, liquid: &Liquid) -> bool {
        self.samples.clear();
        self.keys.clear();
        self.cells.clear();
        self.vertices.clear();
        self.triangles.clear();
        let dx = liquid.spacing * 0.78;
        if !self.threshold.is_finite() || self.threshold <= 0. {
            return false;
        }
        const R: f32 = 2.4;
        for parcel in &liquid.parcels {
            let center = parcel.position / dx;
            if !center.is_finite() || center.abs().max_element() > 8_000_000. {
                return false;
            }
            let [x0, y0, z0] = (center - R).ceil().as_ivec3().to_array();
            let [x1, y1, z1] = (center + R).floor().as_ivec3().to_array();
            for z in z0..=z1 {
                for y in y0..=y1 {
                    for x in x0..=x1 {
                        let key = IVec3::new(x, y, z);
                        let delta = key.as_vec3() - center;
                        let k = 1. - delta.length_squared() / (R * R);
                        if k <= 0. {
                            continue;
                        }
                        if self.keys.len() == self.keys.capacity()
                            && !self.samples.contains_key(&key)
                        {
                            return false;
                        }
                        let sample = self.samples.entry(key).or_insert_with(|| {
                            self.keys.push(key);
                            Sample::default()
                        });
                        sample.density += k * k * k;
                        sample.outward += delta * (k * k);
                    }
                }
            }
        }
        // Each edge has exactly one inside endpoint. Scatter its intersection
        // to the four adjacent cells, then join their dual vertices once.
        for &key in &self.keys {
            let a = self.samples[&key];
            if a.density < self.threshold {
                continue;
            }
            for axis in 0..3 {
                let u = IVec3::AXES[(axis + 1) % 3];
                let v = IVec3::AXES[(axis + 2) % 3];
                for sign in [-1, 1] {
                    let d = IVec3::AXES[axis] * sign;
                    let b = self.samples.get(&(key + d)).copied().unwrap_or_default();
                    if b.density >= self.threshold {
                        continue;
                    }
                    if self.triangles.len() + 2 > self.triangles.capacity() {
                        self.vertices.clear();
                        self.triangles.clear();
                        return false;
                    }
                    let f = (a.density - self.threshold) / (a.density - b.density);
                    let p = key.as_vec3() + d.as_vec3() * f;
                    let normal = a.outward.lerp(b.outward, f);
                    let base = if sign > 0 { key } else { key + d };
                    let mut quad = [0; 4];
                    for (id, cell) in quad
                        .iter_mut()
                        .zip([base, base - u, base - u - v, base - v])
                    {
                        if self.vertices.len() == self.vertices.capacity()
                            && !self.cells.contains_key(&cell)
                        {
                            self.vertices.clear();
                            self.triangles.clear();
                            return false;
                        }
                        *id = *self.cells.entry(cell).or_insert_with(|| {
                            let i = self.vertices.len();
                            self.vertices.push(Vertex::default());
                            i as u32
                        });
                        let vert = &mut self.vertices[*id as usize];
                        vert.position += p;
                        vert.normal += normal;
                        vert.crossings += 1;
                    }
                    if sign < 0 {
                        quad.reverse();
                    }
                    let [i, j, k, l] = quad;
                    self.triangles.extend([[i, j, k], [k, l, i]]);
                }
            }
        }
        for v in &mut self.vertices {
            v.position *= dx / v.crossings as f32;
            v.normal = v.normal.normalize_or_zero();
        }
        true
    }
}
