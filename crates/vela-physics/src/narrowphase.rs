//! Signed separation = -depth. The closest feature supplies a supporting plane
//! for conservative advancement. No sampling along the path or expanded-box corners.
use crate::{Capsule, Contact, Ray, Shape, Sphere};
use glam::Vec3;

pub fn point_triangle(p: Vec3, [a, b, c]: [Vec3; 3]) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0. && d2 <= 0. {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0. && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0. && d1 >= 0. && d3 <= 0. {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0. && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0. && d2 >= 0. && d6 <= 0. {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0. && d4 >= d3 && d5 >= d6 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    a + (ab * vb + ac * vc) / (va + vb + vc)
}
/// Closest vector from an edge to the vertical axis segment. For a fixed edge
/// parameter the axis point is just the clamped height. The remaining convex
/// quadratic has three pieces: lower endpoint, interior, upper endpoint.
pub fn edge_delta(c: Capsule, a: Vec3, b: Vec3) -> Vec3 {
    let d = b - a;
    let o = c.center - a;
    let flat = Vec3::new(1., 0., 1.);
    let horizontal = d * flat;
    let t = if horizontal.length_squared() > 0. {
        o.dot(horizontal) / horizontal.length_squared()
    } else {
        0.
    };
    let y = d.y * t.clamp(0., 1.) - o.y;
    let h = y.clamp(-c.half_segment, c.half_segment);
    let p = o + Vec3::Y * h;
    let t = if h == y {
        t
    } else {
        p.dot(d) / d.length_squared()
    };
    let v = o - d * t.clamp(0., 1.);
    v - Vec3::Y * v.y.clamp(-c.half_segment, c.half_segment)
}
impl Capsule {
    pub fn separation(self, shape: Shape) -> Option<Contact> {
        let radial = |v: Vec3, r: f32, fallback: Vec3| {
            let distance = v.length();
            Contact {
                normal: if distance > 1e-7 {
                    v / distance
                } else {
                    fallback
                },
                depth: r - distance,
            }
        };
        match shape {
            Shape::Box(mut b) => {
                b.half.y += self.half_segment;
                let p = self.center - b.center;
                let v = p - p.clamp(-b.half, b.half);
                if v == Vec3::ZERO {
                    Sphere {
                        center: self.center,
                        radius: self.radius,
                    }
                    .contact_box(b)
                } else {
                    Some(radial(v, self.radius, Vec3::Y))
                }
            }
            Shape::Sphere(s) => self.separation(Shape::Capsule(s.into())),
            Shape::Capsule(c) => {
                let h = self.half_segment + c.half_segment;
                let p = self.center - c.center;
                Some(radial(
                    p - Vec3::Y * p.y.clamp(-h, h),
                    self.radius + c.radius,
                    Vec3::X,
                ))
            }
            Shape::Triangle(tri @ [a, b, c]) => {
                let mut n = (b - a).cross(c - a).try_normalize()?;
                if n.dot(self.center - a) < 0. {
                    n = -n;
                }
                let axis = Vec3::Y * self.half_segment;
                let lo = self.center - axis;
                let hi = self.center + axis;
                let ray = Ray {
                    origin: lo,
                    direction: Vec3::Y,
                };
                if let Some((t, _)) = ray.triangle(tri)
                    && (0. ..=2. * self.half_segment).contains(&t)
                {
                    // The axis-expanded triangle is a prism. From inside it,
                    // the shortest exit is through a cap or one of three sides.
                    let mut best = Contact {
                        normal: n,
                        depth: self.radius + axis.y * n.y.abs() - n.dot(self.center - a),
                    };
                    for (p, q, opposite) in [(a, b, c), (b, c, a), (c, a, b)] {
                        let Some(mut side) = (q - p).cross(Vec3::Y).try_normalize() else {
                            continue;
                        };
                        if side.dot(opposite - p) > 0. {
                            side = -side;
                        }
                        let depth = self.radius - side.dot(self.center - p);
                        if depth >= 0. && depth < best.depth {
                            best = Contact {
                                normal: side,
                                depth,
                            };
                        }
                    }
                    return Some(best);
                }
                let mut v = lo - point_triangle(lo, tri);
                if self.half_segment > 0. {
                    for other in [
                        hi - point_triangle(hi, tri),
                        edge_delta(self, a, b),
                        edge_delta(self, b, c),
                        edge_delta(self, c, a),
                    ] {
                        if other.length_squared() < v.length_squared() {
                            v = other;
                        }
                    }
                }
                Some(radial(v, self.radius, n))
            }
        }
    }
}
