//! Signed separation = -depth. The closest feature supplies a supporting plane
//! for conservative advancement. No sampling along the path or expanded-box corners.
use crate::{Aabb, Capsule, Contact, OrientedBox, OrientedCapsule, Ray, Shape, Sphere};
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

/// Closest point pair `(seg_pt, box_pt)` between segment `a + t * v` (`t in [0, 1]`) and `[-half, half]`.
pub fn segment_box_closest(mut a: Vec3, mut v: Vec3, half: Vec3) -> (Vec3, Vec3) {
    let mut flip = [false; 3];
    for i in 0..3 {
        if v[i] < 0. {
            a[i] = -a[i];
            v[i] = -v[i];
            flip[i] = true;
        }
    }
    let mut reg = [0i32; 3];
    for i in 0..3 {
        reg[i] = if a[i] < -half[i] {
            -1
        } else if a[i] <= half[i] {
            0
        } else {
            1
        };
    }
    let mut t = 0.0_f32;
    loop {
        let mut g = 0.0_f32;
        let mut d2 = 0.0_f32;
        let mut t_next = 1.0_f32;
        let mut crossings = [f32::INFINITY; 3];
        for i in 0..3 {
            if reg[i] != 0 {
                let bound = if reg[i] < 0 { -half[i] } else { half[i] };
                g += (a[i] + v[i] * t - bound) * v[i];
                d2 += v[i] * v[i];
            }
            if v[i] > 0. && reg[i] < 1 {
                let target = if reg[i] == -1 { -half[i] } else { half[i] };
                let tc = (target - a[i]) / v[i];
                if tc <= 1. {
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
    (p, p.clamp(-half, half))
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
            Shape::OrientedCapsule(c) => {
                OrientedCapsule::from(self).separation(Shape::OrientedCapsule(c))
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
                if let Some((t, _)) = ray.triangle_distance(tri)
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

/// Exact closest points `(c1, c2)` on 3D segments `[p1, q1]` and `[p2, q2]`
/// (Christer Ericson, *Real-Time Collision Detection*, §5.1.9).
#[inline]
pub fn segment_segment_closest(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.length_squared();
    let e = d2.length_squared();
    let f = d2.dot(r);
    const EPS: f32 = 1e-12;
    let (s, t) = if a <= EPS && e <= EPS {
        (0., 0.)
    } else if a <= EPS {
        (0., (f / e).clamp(0., 1.))
    } else {
        let c = d1.dot(r);
        if e <= EPS {
            ((-c / a).clamp(0., 1.), 0.)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s = if denom > EPS {
                ((b * f - c * e) / denom).clamp(0., 1.)
            } else {
                0.
            };
            let mut t = (b * s + f) / e;
            if t < 0. {
                t = 0.;
                s = (-c / a).clamp(0., 1.);
            } else if t > 1. {
                t = 1.;
                s = ((b - c) / a).clamp(0., 1.);
            }
            (s, t)
        }
    };
    (p1 + d1 * s, p2 + d2 * t)
}

/// Exact signed separation and world contact point between an [`OrientedCapsule`] and an [`OrientedBox`].
pub fn oriented_capsule_oriented_box(
    c: OrientedCapsule,
    b: OrientedBox,
) -> Option<(Contact, Vec3)> {
    if !c.valid() || !b.valid() {
        return None;
    }
    let q = b.rotation.normalize();
    let inv = q.conjugate();
    let la = inv * (c.a - b.center);
    let lb = inv * (c.b - b.center);
    let lv = lb - la;
    if lv.length_squared() <= 1e-12 {
        let local_box = Aabb {
            center: Vec3::ZERO,
            half: b.half,
        };
        let clamped = la.clamp(-b.half, b.half);
        let v = la - clamped;
        let (mut contact, pt_local) = if v == Vec3::ZERO {
            let ct = Sphere {
                center: la,
                radius: c.radius,
            }
            .contact_box(local_box)?;
            (ct, la - ct.normal * (c.radius - ct.depth * 0.5))
        } else {
            let d = v.length();
            (
                Contact {
                    normal: v / d,
                    depth: c.radius - d,
                },
                clamped,
            )
        };
        contact.normal = (q * contact.normal).normalize();
        let pt = b.center + q * pt_local;
        return Some((contact, pt));
    }
    let (seg_p, box_p) = segment_box_closest(la, lv, b.half);
    let delta = seg_p - box_p;
    let d2 = delta.length_squared();
    if d2 > 1e-12 {
        let dist = d2.sqrt();
        let n_local = delta / dist;
        let pt = b.center + q * box_p;
        return Some((
            Contact {
                normal: (q * n_local).normalize(),
                depth: c.radius - dist,
            },
            pt,
        ));
    }
    let local_c = (la + lb) * 0.5;
    let half_seg = lv * 0.5;
    let axis = half_seg.normalize_or(Vec3::Y);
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
    let wn = (q * best_normal).normalize();
    let da = c.a.dot(wn);
    let db = c.b.dot(wn);
    let deep_end = if (da - db).abs() < 1e-4 {
        c.center()
    } else if da < db {
        c.a
    } else {
        c.b
    };
    let pt = deep_end - wn * c.radius;
    Some((
        Contact {
            normal: wn,
            depth: best_depth + c.radius,
        },
        pt,
    ))
}

/// Fall back to the face normal `n` when the capsule axis practically touches
/// the triangle or one of its edges, where `best_v = cs - ce` is rounding noise
/// (including near-parallel edges where `a * e - b * b` cancels).
#[cold]
#[inline(never)]
pub fn oriented_capsule_near_normal(
    c: OrientedCapsule,
    [v0, v1, v2]: [Vec3; 3],
    best_v: Vec3,
    dist: f32,
    n: Vec3,
) -> Vec3 {
    let scale =
        c.a.abs()
            .max(c.b.abs())
            .max(v0.abs())
            .max(v1.abs())
            .max(v2.abs())
            .max_element();
    let tol = (16. * f32::EPSILON * scale).max(1e-7);
    if dist <= tol {
        return n;
    }
    let d1 = c.b - c.a;
    let a = d1.length_squared();
    let tol2 = tol * tol;
    for (p, q) in [(v0, v1), (v1, v2), (v2, v0)] {
        let d2 = q - p;
        let e = d2.length_squared();
        let ae = a * e;
        if ae <= 1e-12 {
            continue;
        }
        let b = d1.dot(d2);
        if ae - b * b > ae * 1e-4 {
            continue;
        }
        let r = c.a - p;
        let w = d1.cross(d2);
        let w2 = w.length_squared();
        let mut s = if w2 > ae * 1e-8 && w2 > 1e-12 {
            (w.dot(d2.cross(r)) / w2).clamp(0., 1.)
        } else {
            0.
        };
        let f = d2.dot(r);
        let mut t = (b * s + f) / e;
        if t < 0. {
            t = 0.;
            s = (-d1.dot(r) / a).clamp(0., 1.);
        } else if t > 1. {
            t = 1.;
            s = ((b - d1.dot(r)) / a).clamp(0., 1.);
        }
        if (r + d1 * s - d2 * t).length_squared() <= tol2 {
            return n;
        }
    }
    best_v / dist
}

/// Exact signed separation and world contact point between an [`OrientedCapsule`] and a triangle.
pub fn oriented_capsule_triangle(
    c: OrientedCapsule,
    tri @ [v0, v1, v2]: [Vec3; 3],
) -> Option<(Contact, Vec3)> {
    if !c.valid() {
        return None;
    }
    let cross = (v1 - v0).cross(v2 - v0);
    let c2 = cross.length_squared();
    if c2 <= 0. || !c2.is_finite() {
        return None;
    }
    let mut n = cross * c2.sqrt().recip();
    let center = c.center();
    if n.dot(center - v0) < 0. {
        n = -n;
    }
    let ab = c.b - c.a;
    let ab_len2 = ab.length_squared();
    if ab_len2 <= 1e-12 {
        let qt = point_triangle(c.a, tri);
        let v = c.a - qt;
        let d2 = v.length_squared();
        let (normal, dist) = if d2 > 1e-14 {
            let d = d2.sqrt();
            (v / d, d)
        } else {
            (n, 0.)
        };
        return Some((
            Contact {
                normal,
                depth: c.radius - dist,
            },
            qt,
        ));
    }
    let ab_len = ab_len2.sqrt();
    let dir = ab / ab_len;
    let ray = Ray {
        origin: c.a,
        direction: dir,
    };
    if let Some((t, _)) = ray.triangle_distance(tri)
        && (0. ..=ab_len).contains(&t)
    {
        let hit_pt = c.a + dir * t;
        let half_len = 0.5 * ab_len;
        let mut best = Contact {
            normal: n,
            depth: c.radius + half_len * n.dot(dir).abs() - n.dot(center - v0),
        };
        for (p, q, opposite) in [(v0, v1, v2), (v1, v2, v0), (v2, v0, v1)] {
            let Some(mut side) = (q - p).cross(dir).try_normalize() else {
                continue;
            };
            if side.dot(opposite - p) > 0. {
                side = -side;
            }
            let depth = c.radius - side.dot(center - p);
            if depth >= 0. && depth < best.depth {
                best = Contact {
                    normal: side,
                    depth,
                };
            }
        }
        return Some((best, hit_pt));
    }
    let qa = point_triangle(c.a, tri);
    let mut best_v = c.a - qa;
    let mut best_d2 = best_v.length_squared();
    let mut best_pt = qa;

    let qb = point_triangle(c.b, tri);
    let vb = c.b - qb;
    let db2 = vb.length_squared();
    if db2 < best_d2 {
        best_v = vb;
        best_d2 = db2;
        best_pt = qb;
    }
    for (p, q) in [(v0, v1), (v1, v2), (v2, v0)] {
        let (cs, ce) = segment_segment_closest(c.a, c.b, p, q);
        let v = cs - ce;
        let d2 = v.length_squared();
        if d2 < best_d2 {
            best_v = v;
            best_d2 = d2;
            best_pt = ce;
        }
    }
    let dist = best_d2.sqrt();
    let near = c.a.abs().max_element().max(1.) * (256. * f32::EPSILON);
    let normal = if dist > near {
        best_v / dist
    } else {
        oriented_capsule_near_normal(c, tri, best_v, dist, n)
    };
    Some((
        Contact {
            normal,
            depth: c.radius - dist,
        },
        best_pt,
    ))
}

impl OrientedCapsule {
    /// Exact signed separation (`depth = radius - distance`, negative when separated)
    /// and world contact point on `shape`.
    pub fn contact_point(self, shape: Shape) -> Option<(Contact, Vec3)> {
        if !self.valid() {
            return None;
        }
        match shape {
            Shape::Box(b) => {
                oriented_capsule_oriented_box(self, OrientedBox::from_aabb(b, glam::Quat::IDENTITY))
            }
            Shape::OrientedBox(b) => oriented_capsule_oriented_box(self, b),
            Shape::Sphere(s) => {
                if !s.center.is_finite() || !s.radius.is_finite() || s.radius < 0. {
                    return None;
                }
                let p = self.closest_point(s.center);
                let v = p - s.center;
                let dist = v.length();
                let normal = if dist > 1e-7 { v / dist } else { Vec3::Y };
                Some((
                    Contact {
                        normal,
                        depth: self.radius + s.radius - dist,
                    },
                    s.center + normal * s.radius,
                ))
            }
            Shape::Capsule(c) => {
                if !c.valid() {
                    return None;
                }
                self.contact_point(Shape::OrientedCapsule(OrientedCapsule::from(c)))
            }
            Shape::OrientedCapsule(other) => {
                if !other.valid() {
                    return None;
                }
                let (p1, p2) = segment_segment_closest(self.a, self.b, other.a, other.b);
                let v = p1 - p2;
                let dist = v.length();
                let normal = if dist > 1e-7 { v / dist } else { Vec3::X };
                Some((
                    Contact {
                        normal,
                        depth: self.radius + other.radius - dist,
                    },
                    p2 + normal * other.radius,
                ))
            }
            Shape::Triangle(tri) => oriented_capsule_triangle(self, tri),
        }
    }

    /// The ends of a capsule that lies on a flat face, cut to that face. `contact` is the one with
    /// `shape`: its deepest point alone would let the other end fall. That end may be over the
    /// face still, its depth is negative then. Both are `None` if the capsule does not lie flat
    /// over the face.
    pub fn resting_ends(self, shape: Shape, contact: Contact) -> [Option<(Contact, Vec3)>; 2] {
        /// Smallest cosine between the normals of the contact and of the face.
        const FLAT: f32 = 0.999;
        let way = self.b - self.a;
        // The part of the capsule over the face: `inside` and its change along the capsule, for
        // each side of the face, are not negative there.
        let (mut first, mut last) = (0.0f32, 1.0f32);
        let mut cut = |inside: f32, change: f32| {
            if change > 0.0 {
                first = first.max(-inside / change);
            } else if change < 0.0 {
                last = last.min(-inside / change);
            } else if inside < 0.0 {
                last = -1.0;
            }
        };
        let (normal, level) = match shape {
            Shape::Triangle([a, b, c]) => {
                let Some(front) = (b - a).cross(c - a).try_normalize() else {
                    return [None; 2];
                };
                for (from, to) in [(a, b), (b, c), (c, a)] {
                    let inward = front.cross(to - from);
                    cut(inward.dot(self.a - from), inward.dot(way));
                }
                // The closest point of a large triangle is rounded, and the contact with it.
                let normal = front * front.dot(contact.normal).signum();
                (normal, normal.dot(a))
            }
            Shape::Box(b) => {
                return self.resting_ends(
                    Shape::OrientedBox(OrientedBox::from_aabb(b, glam::Quat::IDENTITY)),
                    contact,
                );
            }
            Shape::OrientedBox(b) => {
                let axes = glam::Mat3::from_quat(b.rotation.normalize());
                let up = axes.transpose() * contact.normal;
                let top = up.abs().max_position();
                for side in (0..3).filter(|&side| side != top) {
                    let (start, step) = (
                        axes.col(side).dot(self.a - b.center),
                        axes.col(side).dot(way),
                    );
                    cut(b.half[side] - start, -step);
                    cut(b.half[side] + start, step);
                }
                let normal = axes.col(top) * up[top].signum();
                (normal, normal.dot(b.center) + b.half[top])
            }
            _ => return [None; 2],
        };
        if normal.dot(contact.normal) < FLAT || first > last {
            return [None; 2];
        }
        [first, last].map(|t| {
            let end = self.a.lerp(self.b, t);
            let height = end.dot(normal) - level;
            let depth = self.radius - height;
            Some((Contact { normal, depth }, end - normal * height))
        })
    }

    /// Exact signed separation (`depth >= 0` when overlapping, `< 0` when separated).
    #[inline]
    pub fn separation(self, shape: Shape) -> Option<Contact> {
        self.contact_point(shape).map(|(c, _)| c)
    }
}
