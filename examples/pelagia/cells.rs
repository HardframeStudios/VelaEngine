//! Impact-aligned volumetric cells. Tessellate the shared faces in a convex
//! reference cage and deform both sides identically to the current free surface.
use super::fracture::{Drive, Fracture, Piece};
use vela::{
    physics::{Aabb, fracture::Voronoi},
    prelude::*,
    water::Droplet,
};

pub const MAX_PIECES: usize = 40;
pub const MAX_VERTICES: usize = 96_000;
pub const MAX_INDICES: usize = MAX_VERTICES * 6;
const INNER: f32 = 2.65;
const POCKET: f32 = 0.31;

/// The 26 supporting planes have normals along cube corners, edges and axes.
pub fn gauge(v: Vec3) -> f32 {
    let a = v.abs();
    let sum = a.element_sum();
    a.max_element()
        .max((sum - a.min_element()) * std::f32::consts::FRAC_1_SQRT_2)
        .max(sum * 0.57735026)
}
/// For a ray with unit-cage exit at l, r(t) = l*t + (R-l)*t^2.
/// Use the rationalized root; it also works for R == l.
pub fn reference(local: Vec3, radius: f32) -> Vec3 {
    let r = local.length();
    if r < 1e-7 {
        return Vec3::ZERO;
    }
    let g = gauge(local);
    let l = INNER * r / g;
    local * ((2. * r / g) / (l + (l * l + 4. * r * (radius - l)).max(0.).sqrt()))
}

#[derive(Clone, Copy)]
pub struct Patch {
    pub plane: Vec4,
    pub corners: [Vec3; 3],
    pub owner: usize,
    pub skin: bool,
}
impl Fracture {
    pub fn mesh(&mut self, mass: &Droplet, drive: Drive) {
        let entry = (drive.entry - mass.center).normalize_or_zero();
        let axis = (entry - drive.velocity.normalize_or_zero()).normalize_or_zero();
        let (x, y) = axis.any_orthonormal_pair();
        // The six inner sites bound a liquid pocket around site zero.
        let mut sites = Vec::with_capacity(MAX_PIECES + 1);
        sites.push(Vec3::ZERO);
        for dir in [axis, x, y] {
            sites.extend([dir * POCKET, -dir * POCKET]);
        }
        let severity = (self.specific.sqrt() * 0.48).min(1.);
        let far = 12 + (10. * severity) as usize;
        let near = 4 + (7. * severity) as usize;
        let phase = drive.position.dot(Vec3::new(4.2, 3.1, 2.7));
        for i in 0..far {
            let z = 1. - (2. * i as f32 + 1.) / far as f32;
            let (s, c) = (2.399963 * i as f32 + phase).sin_cos();
            let v = axis * z + (x * c + y * s) * (1. - z * z).sqrt();
            sites.push(v * (0.78 + 0.103 * (phase + 3.7 * i as f32).sin()));
        }
        // Closely spaced nuclei on and around the penetration track produce
        // small spalls on the near side and larger surviving blocks opposite.
        for i in 0..near {
            let t = (i as f32 + 0.25) / near as f32;
            let (s, c) = (2.399963 * i as f32 - phase).sin_cos();
            sites.push(
                (entry + (x * c + y * s) * (0.52 * t.sqrt())).normalize() * (0.59 + 0.38 * t),
            );
        }
        let mut cuts = Vec::with_capacity(20);
        for i in 0..27 {
            let v = Vec3::new((i % 3) as f32, (i / 3 % 3) as f32, (i / 9) as f32) - Vec3::ONE;
            if v.length_squared() > 1. {
                cuts.push(v.normalize().extend(1.));
            }
        }
        let cells = sites.len() - 1;
        self.pieces.resize_with(cells, Piece::new);
        let mut solver = Voronoi::new(sites.len(), cuts.len());
        let mut patches = Vec::with_capacity(cells * 96);
        let bounds = Aabb {
            center: Vec3::ZERO,
            half: Vec3::ONE,
        };
        let valid = solver.fracture(bounds, &cuts, &sites, |face| {
            let polygon = face.polygon;
            let center = polygon.iter().copied().sum::<Vec3>() / polygon.len() as f32;
            for (id, sign) in [(Some(face.cell), 1.), (face.neighbor, -1.)] {
                let Some(owner) = id.and_then(|i| i.checked_sub(1)) else {
                    continue;
                };
                let plane = face.plane * sign;
                if face.neighbor.is_some() {
                    self.pieces[owner].planes.push(plane);
                }
                for (&a, &b) in polygon.iter().zip(polygon.iter().cycle().skip(1)) {
                    patches.push(Patch {
                        owner,
                        plane,
                        skin: face.neighbor.is_none(),
                        corners: [center, a, b],
                    });
                }
            }
        });
        assert!(valid);
        // Every shared edge uses the same subdivision, including triple lines.
        let n = (1..=7)
            .rev()
            .find(|n| patches.len() * (n + 1) * (n + 2) / 2 <= MAX_VERTICES)
            .unwrap_or(1);
        self.vertices.reserve(patches.len() * (n + 1) * (n + 2) / 2);
        self.indices.reserve(patches.len() * n * n * 3);
        for patch in patches {
            let piece = &mut self.pieces[patch.owner];
            let [a, b, c] = patch.corners;
            let reverse = (b - a).cross(c - a).dot(patch.plane.truncate()) < 0.;
            let first = self.indices.len();
            for j in 0..=n {
                let row = self.vertices.len() as u32;
                for k in 0..=n - j {
                    let q = (a * ((n - j - k) as f32) + b * (j as f32) + c * (k as f32)) / n as f32;
                    let t = gauge(q).min(1.);
                    let h = mass.contact(mass.center + q);
                    let p = q * (INNER * (1. - t)) + (h.position - mass.center) * (t * t);
                    let (normal, material) = if patch.skin {
                        (h.normal, 0.)
                    } else {
                        (patch.plane.truncate(), -1.)
                    };
                    self.vertices.push([
                        p.extend(material).to_array(),
                        normal.extend(patch.owner as f32).to_array(),
                    ]);
                    piece.min = piece.min.min(p);
                    piece.max = piece.max.max(p);
                    if j > 0 {
                        let i = row + k as u32;
                        let prev = i - (n - j + 2) as u32;
                        self.indices.extend([prev, i, prev + 1]);
                        if k > 0 {
                            self.indices.extend([prev, i - 1, i]);
                        }
                    }
                }
            }
            for tri in self.indices[first..].as_chunks_mut::<3>().0 {
                if reverse {
                    tri.swap(1, 2);
                }
                let [a, b, c] =
                    tri.map(|i| Vec4::from_array(self.vertices[i as usize][0]).truncate());
                let volume = a.dot(b.cross(c)) / 6.;
                piece.volume += volume;
                piece.pivot += (a + b + c) * (0.25 * volume);
                if !patch.skin {
                    let center = (a + b + c) / 3.;
                    let r2 = center.distance_squared(drive.position - mass.center);
                    let force = (c - a).cross(b - a) * (0.5 / (1. + r2));
                    piece.pressure += force;
                    piece.torque += center.cross(force);
                }
            }
        }
    }
}
