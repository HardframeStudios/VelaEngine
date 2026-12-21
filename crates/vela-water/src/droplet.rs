//! Reduced-order free surface for a star-shaped body. A welded cube-sphere
//! carries radial waves; no longitude seam or pole singularities. Unlike a
//! volume solver this model cannot overturn or split the underlying body.
use glam::Vec3;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug)]
pub struct SurfaceContact {
    pub triangle: usize,
    pub index: usize,
    pub position: Vec3,
    pub normal: Vec3,
    pub velocity: Vec3,
    /// Signed radial gap in metres (negative inside).
    pub distance: f32,
}

pub struct Node {
    pub axis: Vec3,
    pub rest: f32,
    pub height: f32,
    pub speed: f32,
    pub neighbors: [usize; 4],
}
pub struct Droplet {
    pub resolution: usize,
    pub nodes: Vec<Node>,
    pub faces: Vec<usize>,
    pub triangles: Vec<[u32; 3]>,
    pub points: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub frequency: f32,
    pub damping: f32,
    pub center: Vec3,
    pub velocity: Vec3,
    pub rest_volume: f32,
    pub volume: f32,
    pub scale: f32,
}
impl Droplet {
    /// `radius` supplies the rest profile (in metres) for each unit direction.
    pub fn new(n: usize, radius: impl Fn(Vec3) -> f32) -> Option<Self> {
        if !(2..=1024).contains(&n) {
            return None;
        }
        let count = 6 * n * n + 2;
        let mut lookup = HashMap::with_capacity(count);
        let mut nodes = Vec::with_capacity(count);
        let mut triangles = Vec::with_capacity(12 * n * n);
        let mut faces = Vec::with_capacity(6 * (n + 1) * (n + 1));
        for side in 0..6 {
            let a = side / 2;
            for y in 0..=n {
                for x in 0..=n {
                    let mut key = [0; 3];
                    key[a] = n * (side % 2);
                    key[(a + 1) % 3] = x;
                    key[(a + 2) % 3] = y;
                    let id = *lookup.entry(key).or_insert_with(|| {
                        let axis = Vec3::from_array(key.map(|v| v as f32 * 2. / n as f32 - 1.))
                            .normalize();
                        let i = nodes.len();
                        nodes.push(Node {
                            axis,
                            rest: radius(axis),
                            speed: 0.,
                            height: 0.,
                            neighbors: [i; 4],
                        });
                        i
                    });
                    if !nodes[id].rest.is_finite() || nodes[id].rest <= 0. {
                        return None;
                    }
                    let i = faces.len();
                    faces.push(id);
                    for step in [if x > 0 { 1 } else { 0 }, if y > 0 { n + 1 } else { 0 }] {
                        let other = faces[i - step];
                        if id == other {
                            continue;
                        }
                        for (p, q) in [(id, other), (other, id)] {
                            let links = &mut nodes[p].neighbors;
                            if !links.contains(&q) {
                                *links.iter_mut().find(|v| **v == p)? = q;
                            }
                        }
                    }
                    if x > 0 && y > 0 {
                        let [a, b, c, d] =
                            [i - n - 2, i - n - 1, i - 1, i].map(|j| faces[j] as u32);
                        if side % 2 == 1 {
                            triangles.extend([[a, b, c], [c, b, d]]);
                        } else {
                            triangles.extend([[a, c, b], [c, d, b]]);
                        }
                    }
                }
            }
        }
        let mut body = Self {
            resolution: n,
            nodes,
            triangles,
            faces,
            points: vec![Vec3::ZERO; count],
            normals: vec![Vec3::ZERO; count],
            frequency: 24.,
            damping: 1.25,
            center: Vec3::ZERO,
            velocity: Vec3::ZERO,
            rest_volume: 1.,
            volume: 1.,
            scale: 1.,
        };
        body.rebuild();
        body.rest_volume = body.mesh_volume();
        if !body.rest_volume.is_finite() || body.rest_volume <= 0. {
            return None;
        }
        body.volume = body.rest_volume;
        Some(body)
    }
    pub fn mesh_volume(&self) -> f32 {
        self.triangles
            .iter()
            .map(|tri| {
                let [a, b, c] = tri.map(|i| self.points[i as usize]);
                f64::from(a.dot(b.cross(c)))
            })
            .sum::<f64>() as f32
            / 6.
    }
    pub fn rebuild(&mut self) {
        for (p, n) in self.points.iter_mut().zip(&self.nodes) {
            *p = n.axis * (n.rest * self.scale + n.height);
        }
        self.normals.fill(Vec3::ZERO);
        for tri in &self.triangles {
            let [a, b, c] = tri.map(|i| i as usize);
            let v = (self.points[b] - self.points[a]).cross(self.points[c] - self.points[a]);
            self.normals[a] += v;
            self.normals[b] += v;
            self.normals[c] += v;
        }
        for n in &mut self.normals {
            *n = n.normalize_or_zero();
        }
    }
    /// O(1) nearest surface node for an arbitrary world point.
    pub fn nearest(&self, point: Vec3) -> usize {
        let p = point - self.center;
        let v = p.abs();
        let a = if v.x >= v.y && v.x >= v.z {
            0
        } else if v.y >= v.z {
            1
        } else {
            2
        };
        let face = a * 2 + usize::from(p[a] >= 0.);
        let n = self.resolution;
        let index =
            |i: usize| (((p[i] / v[a].max(1e-10) + 1.) * 0.5 * n as f32).round() as usize).min(n);
        self.faces[(face * (n + 1) + index((a + 2) % 3)) * (n + 1) + index((a + 1) % 3)]
    }
    /// Intersect a radial ray with the same triangle used for rendering.
    /// Inverse major-axis depth turns cube-face weights into world barycentrics.
    pub fn contact(&self, point: Vec3) -> SurfaceContact {
        let p = point - self.center;
        let axis = p.abs().max_position();
        let depth = p[axis].abs();
        let face = axis * 2 + usize::from(p[axis] >= 0.);
        let n = self.resolution;
        let coord = |i| (p[i] / depth.max(1e-12) + 1.) * (0.5 * n as f32);
        let (x, y) = (coord((axis + 1) % 3), coord((axis + 2) % 3));
        let (i, j) = ((x as usize).min(n - 1), (y as usize).min(n - 1));
        let (u, v) = (x - i as f32, y - j as f32);
        let a = (face * (n + 1) + j) * (n + 1) + i;
        let (corners, weights) = if u + v <= 1. {
            ([a, a + 1, a + n + 1], [1. - u - v, u, v])
        } else {
            ([a + n + 2, a + n + 1, a + 1], [u + v - 1., 1. - u, 1. - v])
        };
        let ids = corners.map(|k| self.faces[k]);
        let mut w =
            Vec3::from_array(weights) / Vec3::from_array(ids.map(|k| self.points[k][axis].abs()));
        w /= w.element_sum();
        let blend =
            |values: &[Vec3]| values[ids[0]] * w.x + values[ids[1]] * w.y + values[ids[2]] * w.z;
        let position = blend(&self.points);
        let speed = Vec3::from_array(ids.map(|k| self.nodes[k].speed)).dot(w);
        SurfaceContact {
            triangle: 2 * ((face * n + j) * n + i) + usize::from(u + v > 1.),
            index: ids[w.max_position()],
            position: self.center + position,
            normal: blend(&self.normals).normalize_or_zero(),
            velocity: self.velocity + position.normalize_or_zero() * speed,
            distance: p.length() - position.length(),
        }
    }
    /// Inverse of coalescence. Use the volume-weighted mean world velocity
    /// of the outgoing parcels. Failed extractions leave the body unchanged.
    pub fn eject(&mut self, volume: f32, velocity: Vec3) -> bool {
        if !(volume > 0. && volume < self.volume && velocity.is_finite()) {
            return false;
        }
        let remaining = self.volume - volume;
        let recoil = self.velocity + (self.velocity - velocity) * (volume / remaining);
        if !recoil.is_finite() {
            return false;
        }
        self.velocity = recoil;
        self.volume = remaining;
        true
    }
    /// Merge equal-density liquid. Momentum changes the centre of mass;
    /// relative normal momentum excites the surrounding surface.
    pub fn absorb(&mut self, index: usize, volume: f32, velocity: Vec3) {
        if index >= self.nodes.len()
            || volume <= 0.
            || !(self.volume + volume).is_finite()
            || !velocity.is_finite()
        {
            return;
        }
        let relative = velocity - self.velocity;
        self.volume += volume;
        self.velocity += relative * (volume / self.volume);
        let weight = volume * self.nodes.len() as f32 / self.volume;
        let impulse = relative.dot(self.nodes[index].axis) * weight;
        self.nodes[index].speed += impulse * 0.5;
        for j in self.nodes[index].neighbors {
            self.nodes[j].speed += impulse * 0.125;
        }
    }
    /// Symplectic nearest-neighbor waves. The discrete Laplacian has spectral
    /// radius <= 8; bound angular frequency times substep below 2/sqrt(8).
    pub fn step(&mut self, dt: f32) -> usize {
        let count = (self.frequency * dt / 0.67).ceil() as usize;
        if !(1..=256).contains(&count) || dt <= 0. || !dt.is_finite() {
            return 0;
        }
        self.center += self.velocity * dt;
        self.scale = (self.volume / self.rest_volume).cbrt();
        let sub = dt / count as f32;
        let k = self.frequency * self.frequency * sub;
        let damping = (-self.damping.max(0.) * sub).exp();
        for _ in 0..count {
            for i in 0..self.nodes.len() {
                let n = &self.nodes[i];
                let [a, b, c, d] = n.neighbors.map(|j| self.nodes[j].height);
                self.nodes[i].speed = (n.speed + k * (a + b + c + d - 4. * n.height)) * damping;
            }
            for n in &mut self.nodes {
                let limit = 0.45 * n.rest * self.scale;
                n.height = (n.height + sub * n.speed).clamp(-limit, limit);
            }
        }
        self.rebuild();
        // Enforce the enclosed volume after radial integration. Uniform
        // rescaling preserves normals and includes all incoming liquid.
        let mv = self.mesh_volume();
        if mv > 1e-12 && mv.is_finite() {
            let correction = (self.volume / mv).cbrt();
            if correction.is_finite() && correction > 0. {
                for (p, node) in self.points.iter_mut().zip(&mut self.nodes) {
                    *p *= correction;
                    node.height += (node.rest * self.scale + node.height) * (correction - 1.);
                }
            }
        }
        count
    }
}
