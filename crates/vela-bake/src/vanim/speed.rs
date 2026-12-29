//! Conservative speed of the continuous, decoded TRS trajectory on [0, duration].
//! This describes mathematical shortest-arc SLERP, not a Lipschitz claim about
//! rounded f32 evaluations. Runtime reuse needs an exact phase certificate.
use super::*;

/// For a moving point p in joint space, world speed is at most
/// linear * |p| + origin + scale * |p'|.
#[derive(Clone, Copy)]
pub struct Motion {
    pub linear: f64,
    pub origin: f64,
    pub scale: f64,
}
impl Default for Motion {
    fn default() -> Self {
        Self {
            linear: 0.,
            origin: 0.,
            scale: 1.,
        }
    }
}

/// All operands below are nonnegative. Round upper estimates outwards.
pub fn upper(x: f64) -> f64 {
    if x == 0. { 0. } else { x.next_up() }
}
pub fn sum(a: f64, b: f64) -> f64 {
    upper(a + b)
}
pub fn product(a: f64, b: f64) -> f64 {
    if a == 0. || b == 0. {
        0.
    } else {
        (a * b).next_up()
    }
}
pub fn norm<const N: usize>(v: [f64; N]) -> f64 {
    upper(v.into_iter().fold(0., |s, x| sum(s, product(x, x))).sqrt())
}
pub fn delta<const N: usize>(a: [f64; N], b: [f64; N]) -> [f64; N] {
    std::array::from_fn(|i| upper((a[i] - b[i]).abs()))
}
pub fn max_abs(v: [f64; 3]) -> f64 {
    v.into_iter().map(f64::abs).fold(0., f64::max)
}
impl Motion {
    pub fn child(self, a: &Local, b: &Local, hz: f64) -> Option<Self> {
        let ta = a.translation.to_array().map(f64::from);
        let tb = b.translation.to_array().map(f64::from);
        let sa = a.scale.to_array().map(f64::from);
        let sb = b.scale.to_array().map(f64::from);
        let s = max_abs(sa).max(max_abs(sb));
        let ds = product(max_abs(delta(sa, sb)), hz);
        let x = a.rotation.to_array().map(f64::from);
        let y = b.rotation.to_array().map(f64::from);
        // For unit quaternions the physical arc angle is 4 asin(chord / 2)
        // <= pi / sqrt(2) * chord on the short arc. Normalization expands
        // the chord by at most 1/min(length). Keep room for f64 rounding.
        if norm(x) < 0.995 || norm(y) < 0.995 {
            return None;
        }
        let chord = norm(delta(x, y)).min(norm(delta(x, y.map(|v| -v))));
        let omega = product(2.25 * chord, hz);
        let linear = sum(
            product(self.linear, s),
            product(self.scale, sum(ds, product(s, omega))),
        );
        let origin = sum(
            self.origin,
            sum(
                product(self.linear, norm(ta).max(norm(tb))),
                product(self.scale, product(norm(delta(ta, tb)), hz)),
            ),
        );
        let scale = product(self.scale, s);
        (linear.is_finite() && origin.is_finite() && scale.is_finite()).then_some(Self {
            linear,
            origin,
            scale,
        })
    }
}

/// Radius before morphing and an upper operator norm for the inverse bind.
pub struct Support {
    pub joint: usize,
    pub radius: f64,
    pub stretch: f64,
}
pub struct Mesh {
    pub supports: Vec<Support>,
    pub offset: usize,
    pub deltas: Vec<f64>,
    pub weight_sum: f64,
}
impl Mesh {
    pub fn new(asset: &v::Asset, m: &Primitive) -> Option<Self> {
        let mut weight_sum = 1f64;
        let supports = if let Some(index) = m.skin {
            let skin = asset.skins.get(index as usize)?;
            // A projective bind changes the homogeneous coefficient of world translation.
            if skin.inverse_bind.iter().any(|b| b.row(3) != Vec4::W) {
                return None;
            }
            let mut list: Vec<_> = skin
                .joints
                .iter()
                .zip(&skin.inverse_bind)
                .map(|(&j, b)| {
                    let stretch = norm(
                        [b.x_axis, b.y_axis, b.z_axis]
                            .map(|v| norm(v.truncate().to_array().map(f64::from))),
                    );
                    Support {
                        joint: j as usize,
                        radius: 0.,
                        stretch,
                    }
                })
                .collect();
            for (p, inf) in m.vertices.iter().zip(&m.influences) {
                let mut total = 0.;
                for (&id, &w) in inf.joints.iter().zip(&inf.weights) {
                    if w == 0. {
                        continue;
                    }
                    if w < 0. || !w.is_finite() {
                        return None;
                    }
                    total = sum(total, f64::from(w));
                    let item = list.get_mut(id as usize)?;
                    let b = skin
                        .inverse_bind
                        .get(id as usize)?
                        .to_cols_array_2d()
                        .map(|col| col.map(f64::from));
                    let p = p.position.to_array().map(f64::from);
                    // Products of two f32 values are exact in f64. Cover
                    // cancellation in the three additions of the affine map.
                    let error = product(
                        8. * f64::EPSILON,
                        sum(product(item.stretch, norm(p)), norm(b[3])),
                    );
                    let point: [f64; 3] = std::array::from_fn(|k| {
                        b[0][k] * p[0] + b[1][k] * p[1] + b[2][k] * p[2] + b[3][k]
                    });
                    item.radius = item.radius.max(sum(norm(point), error));
                }
                weight_sum = weight_sum.max(total);
            }
            list
        } else {
            let radius = m
                .vertices
                .iter()
                .map(|p| norm(p.position.to_array().map(f64::from)))
                .fold(0., f64::max);
            vec![Support {
                joint: m.node as usize,
                radius,
                stretch: 1.,
            }]
        };
        let deltas = m
            .morphs
            .deltas
            .chunks_exact(m.vertices.len().max(1))
            .map(|d| {
                d.iter()
                    .map(|p| norm(p.position.to_array().map(f64::from)))
                    .fold(0., f64::max)
            })
            .collect();
        Some(Self {
            supports,
            offset: m.weight_offset as usize,
            deltas,
            weight_sum,
        })
    }
    pub fn speed(&self, world: &[Motion], a: &Pose, b: &Pose, hz: f64) -> Option<f64> {
        let mut radius = 0.;
        let mut speed = 0.;
        for (i, &r) in self.deltas.iter().enumerate() {
            let j = self.offset.checked_add(i)?;
            let x = f64::from(*a.weights.get(j)?);
            let y = f64::from(*b.weights.get(j)?);
            radius = sum(radius, product(r, x.abs().max(y.abs())));
            speed = sum(speed, product(r, product(upper((x - y).abs()), hz)));
        }
        let mut peak = 0f64;
        for s in &self.supports {
            let m = world.get(s.joint)?;
            let r = sum(s.radius, product(s.stretch, radius));
            let d = product(s.stretch, speed);
            let value = sum(m.origin, sum(product(m.linear, r), product(m.scale, d)));
            if !value.is_finite() {
                return None;
            }
            peak = peak.max(value);
        }
        Some(product(self.weight_sum, peak))
    }
}

/// Process the accepted pages only. Do not join the end of a non-looping clip
/// to its start. Edits and arbitrary RAW curves carry only an observation.
pub fn bound(job: &Job<'_>, clip: &v::LoadedClip, observed: f32) -> Option<f32> {
    if !job.input.cuts.is_empty() {
        return None;
    }
    let v::Payload::Grid(pages) = &clip.data else {
        return None;
    };
    let grid = clip.binding.clip.grid().ok()?;
    let hz = upper(f64::from(grid.numerator) / f64::from(grid.denominator));
    let rig = &job.asset.rig;
    if rig.surface != clip.binding.rig.surface || rig.surface == [0; 32] {
        return None;
    }
    let meshes = job
        .asset
        .meshes
        .iter()
        .map(|m| Mesh::new(job.asset, m))
        .collect::<Option<Vec<_>>>()?;
    let mut a = Pose::new(rig.skeleton.clone());
    let mut b = Pose::new(rig.skeleton.clone());
    let mut world = vec![Motion::default(); a.local.len()];
    let mut peak = f64::from(observed);
    let width = grid.tracks.len();
    for page in pages {
        for frame in 0..page.frames {
            let lo = frame.checked_mul(width)?;
            let keys = page.keys.get(lo..lo.checked_add(width)?)?;
            for (track, &value) in grid.tracks.iter().zip(keys) {
                v::assign(&mut b, track.target, value, v::HEAD.at(0)).ok()?;
            }
            if frame != 0 {
                for (i, ((x, y), j)) in a
                    .local
                    .iter()
                    .zip(&b.local)
                    .zip(&rig.skeleton.joints)
                    .enumerate()
                {
                    let parent = match j.parent {
                        Some(index) => *world.get(index as usize)?,
                        None => Motion::default(),
                    };
                    world[i] = parent.child(x, y, hz)?;
                }
                for m in &meshes {
                    peak = peak.max(m.speed(&world, &a, &b, hz)?);
                }
            }
            std::mem::swap(&mut a, &mut b);
        }
    }
    let mut out = peak as f32;
    if f64::from(out) < peak {
        out = out.next_up();
    }
    out.is_finite().then_some(out)
}
