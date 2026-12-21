//! Signed separation = -depth. The closest feature supplies a supporting plane
//! for conservative advancement. No sampling along the path or expanded-box corners.
use crate::{Aabb, Capsule, Contact, OrientedBox, Ray, Shape, Sphere};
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
        return a + ab * (d1 / (d1 - d3).max(1e-20));
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0. && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0. && d2 >= 0. && d6 <= 0. {
        return a + ac * (d2 / (d2 - d6).max(1e-20));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0. && d4 >= d3 && d5 >= d6 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-20));
    }
    a + (ab * vb + ac * vc) / (va + vb + vc).max(1e-20)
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
        p.dot(d) / d.length_squared().max(1e-20)
    };
    let v = o - d * t.clamp(0., 1.);
    v - Vec3::Y * v.y.clamp(-c.half_segment, c.half_segment)
}
/// Exact closest-point parameter on segment `[a, a + v]` to origin-centered
/// AABB `[-half, half]`. Uses the monotonic piecewise-linear derivative of the
/// convex squared-distance function across at most six slab crossings.
pub fn segment_box_delta(a_in: Vec3, v_in: Vec3, half: Vec3) -> Vec3 {
    let mut a = a_in;
    let mut v = v_in;
    let mut flip = [false; 3];
    for i in 0..3 {
        if v[i] < 0. {
            a[i] = -a[i];
            v[i] = -v[i];
            flip[i] = true;
        }
    }
    let mut reg = [0i8; 3];
    for i in 0..3 {
        reg[i] = if a[i] < -half[i] {
            -1
        } else if a[i] > half[i] {
            1
        } else {
            0
        };
    }
    let mut t = 0.0_f32;
    for _ in 0..7 {
        let mut g = 0.0_f32;
        let mut d2 = 0.0_f32;
        for i in 0..3 {
            if reg[i] != 0 {
                let bound = f32::from(reg[i]) * half[i];
                g += v[i] * ((a[i] + t * v[i]) - bound);
                d2 += v[i] * v[i];
            }
        }
        if g >= 0. {
            break;
        }
        let mut t_next = 1.0_f32;
        let mut crossings = [f32::INFINITY; 3];
        for i in 0..3 {
            if v[i] > 0. && reg[i] < 1 {
                let bound = if reg[i] == -1 { -half[i] } else { half[i] };
                let tc = (bound - a[i]) / v[i];
                if tc > t && tc <= 1. {
                    crossings[i] = tc;
                    t_next = t_next.min(tc);
                }
            }
        }
        let g_next = g + d2 * (t_next - t);
        if d2 > 0. && g_next >= 0. {
            t = (t - g / d2).clamp(t, t_next);
            break;
        }
        t = t_next;
        if t >= 1. {
            t = 1.;
            break;
        }
        for i in 0..3 {
            if crossings[i] <= t_next {
                reg[i] = if reg[i] == -1 && half[i] == 0. {
                    1
                } else {
                    reg[i] + 1
                };
            }
        }
    }
    let mut p = a + v * t;
    for i in 0..3 {
        if flip[i] {
            p[i] = -p[i];
        }
    }
    p - p.clamp(-half, half)
}

/// Exact signed separation between a vertical world capsule and an oriented box.
pub fn capsule_oriented_box(c: Capsule, b: OrientedBox) -> Option<Contact> {
    if !b.valid() {
        return None;
    }
    let q = b.rotation.normalize();
    let inv = q.conjugate();
    let local_c = inv * (c.center - b.center);
    if c.half_segment == 0. {
        let local_box = Aabb {
            center: Vec3::ZERO,
            half: b.half,
        };
        let v = local_c - local_c.clamp(-b.half, b.half);
        let mut contact = if v == Vec3::ZERO {
            Sphere {
                center: local_c,
                radius: c.radius,
            }
            .contact_box(local_box)?
        } else {
            let d = v.length();
            Contact {
                normal: v / d,
                depth: c.radius - d,
            }
        };
        contact.normal = (q * contact.normal).normalize();
        return Some(contact);
    }
    let axis = inv * Vec3::Y;
    let half_seg = axis * c.half_segment;
    let a = local_c - half_seg;
    let v = half_seg * 2.;
    let delta = segment_box_delta(a, v, b.half);
    let d2 = delta.length_squared();
    if d2 > 1e-12 {
        let dist = d2.sqrt();
        return Some(Contact {
            normal: (q * (delta / dist)).normalize(),
            depth: c.radius - dist,
        });
    }
    // Centerline intersects or touches the box: exact global MTV over the
    // six supporting facet families of Box ⊕ (-Seg).
    let mut best_depth = f32::INFINITY;
    let mut best_normal = Vec3::Y;
    for i in 0..3 {
        let depth = b.half[i] + half_seg[i].abs() - local_c[i].abs();
        if depth < best_depth {
            best_depth = depth;
            let mut n = Vec3::ZERO;
            n[i] = local_c[i].signum();
            best_normal = n;
        }
    }
    for basis in [Vec3::X, Vec3::Y, Vec3::Z] {
        let cross = axis.cross(basis);
        let len2 = cross.length_squared();
        if len2 <= 1e-10 {
            continue;
        }
        let u = cross * len2.sqrt().recip();
        let proj = local_c.dot(u);
        let depth = b.half.dot(u.abs()) - proj.abs();
        if depth < best_depth {
            best_depth = depth;
            best_normal = if proj >= 0. { u } else { -u };
        }
    }
    Some(Contact {
        normal: (q * best_normal).normalize(),
        depth: best_depth + c.radius,
    })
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
            Shape::OrientedBox(b) => capsule_oriented_box(self, b),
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
                if self.half_segment == 0. {
                    let cross = (b - a).cross(c - a);
                    let c2 = cross.length_squared();
                    if c2 <= 0. || !c2.is_finite() {
                        return None;
                    }
                    let v = self.center - point_triangle(self.center, tri);
                    let d2 = v.length_squared();
                    if d2 > 1e-14 {
                        let distance = d2.sqrt();
                        return Some(Contact {
                            normal: v / distance,
                            depth: self.radius - distance,
                        });
                    }
                    let mut n = cross * c2.sqrt().recip();
                    if n.dot(self.center - a) < 0. {
                        n = -n;
                    }
                    return Some(Contact {
                        normal: n,
                        depth: self.radius - d2.sqrt(),
                    });
                }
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

impl Sphere {
    /// Overlap contact between this sphere and a triangle (`None` if separated or degenerate).
    #[inline]
    pub fn contact_triangle(self, tri @ [a, b, c]: [Vec3; 3]) -> Option<Contact> {
        let cross = (b - a).cross(c - a);
        let c2 = cross.length_squared();
        if c2 <= 0. || !c2.is_finite() {
            return None;
        }
        let v = self.center - point_triangle(self.center, tri);
        let d2 = v.length_squared();
        if d2 > self.radius * self.radius {
            return None;
        }
        if d2 > 1e-14 {
            let distance = d2.sqrt();
            return Some(Contact {
                normal: v / distance,
                depth: self.radius - distance,
            });
        }
        let mut n = cross * c2.sqrt().recip();
        if n.dot(self.center - a) < 0. {
            n = -n;
        }
        Some(Contact {
            normal: n,
            depth: self.radius - d2.sqrt(),
        })
    }
}
