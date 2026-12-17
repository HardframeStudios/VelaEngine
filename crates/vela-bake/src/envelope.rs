//! Offline only. Bound the decoded curves, not a fixed-rate sampling of them.
use super::{AnimationAsset, AnimationTrack, Channel, Result, Vec3, ensure};
use vela::glam::Mat3;
use vela::prelude::Quat;

#[derive(Clone, Copy)]
pub struct Interval {
    pub lo: Vec3,
    pub hi: Vec3,
}
impl Interval {
    pub const EMPTY: Self = Self {
        lo: Vec3::splat(f32::INFINITY),
        hi: Vec3::splat(f32::NEG_INFINITY),
    };
    pub fn point(p: Vec3) -> Self {
        Self { lo: p, hi: p }
    }
    pub fn include(&mut self, p: Vec3) {
        self.lo = self.lo.min(p);
        self.hi = self.hi.max(p);
    }
    pub fn curve(&mut self, track: &AnimationTrack) {
        for i in 0..track.times.len() {
            self.include(track.values.decode(i).truncate());
        }
        // Hermite -> Bezier. The convex hull includes interior extrema, even
        // for equal endpoints and strongly overshooting derivatives.
        if let Some(d) = &track.tangents {
            for (i, t) in track.times.windows(2).enumerate() {
                let span = (t[1] - t[0]) / 3.;
                self.include((track.values.decode(i) + d.decode(2 * i + 1) * span).truncate());
                self.include((track.values.decode(i + 1) - d.decode(2 * i + 2) * span).truncate());
            }
        }
    }
    pub fn center(self) -> Vec3 {
        (self.lo + self.hi) * 0.5
    }
    pub fn half(self) -> Vec3 {
        (self.hi - self.lo) * 0.5
    }
}

pub struct Node {
    pub translation: Interval,
    pub scale: Interval,
    pub fixed_rotation: Option<Quat>,
}

/// Propagate a ball instead of repeatedly wrapping a rotated AABB at every
/// joint. A changing rotation can move the center anywhere on its orbit.
#[derive(Clone, Copy)]
pub struct Ball {
    pub center: Vec3,
    pub radius: f32,
}
impl Ball {
    pub fn rotate(&mut self, rotation: Option<Quat>) {
        if let Some(q) = rotation {
            self.center = q * self.center;
        } else {
            self.radius += self.center.length();
            self.center = Vec3::ZERO;
        }
    }
    pub fn scale(&mut self, s: Interval) {
        self.radius = self.radius * s.lo.abs().max(s.hi.abs()).max_element()
            + (self.center * s.half()).length();
        self.center *= s.center();
    }
    pub fn apply(&mut self, node: &Node) {
        self.scale(node.scale);
        self.rotate(node.fixed_rotation);
        self.center += node.translation.center();
        self.radius += node.translation.half().length();
    }
    pub fn unapply(&mut self, node: &Node) -> bool {
        let s = node.scale;
        if (s.lo.cmple(Vec3::ZERO) & s.hi.cmpge(Vec3::ZERO)).any() {
            return false;
        }
        self.center -= node.translation.center();
        self.radius += node.translation.half().length();
        self.rotate(node.fixed_rotation.map(|q| q.conjugate()));
        self.scale(Interval {
            lo: s.hi.recip(),
            hi: s.lo.recip(),
        });
        true
    }
    pub fn extend(self, bounds: &mut Interval) {
        bounds.include(self.center - self.radius);
        bounds.include(self.center + self.radius);
    }
}

/// Include rest, all clips and convex crossfades. The standard glTF palette
/// is in asset space. Also cover mesh-relative palettes when the inverse mesh
/// transform is bounded; use asset space for scales that can cross zero.
pub fn bake(asset: &mut AnimationAsset) -> Result<()> {
    let skeleton = &asset.skeleton;
    let mut nodes: Vec<_> = skeleton
        .joints
        .iter()
        .map(|j| Node {
            translation: Interval::point(j.rest.translation),
            scale: Interval::point(j.rest.scale),
            fixed_rotation: Some(j.rest.rotation),
        })
        .collect();
    let mut weights: Vec<_> = skeleton
        .weights
        .iter()
        .map(|&w| Interval::point(Vec3::splat(w)))
        .collect();
    for track in asset.clips.iter().flat_map(|c| &c.tracks) {
        let i = track.index as usize;
        match track.channel {
            Channel::Translation => nodes[i].translation.curve(track),
            Channel::Rotation => {
                // A redundant rest track cannot enlarge the joint orbit. Keep
                // the conservative sphere for nonzero cubic tangents, even if
                // all endpoints match (the curve may overshoot between keys).
                if let Some(rest) = nodes[i].fixed_rotation {
                    let fixed = (0..track.times.len()).all(|k| {
                        let q = Quat::from_array(track.values.decode(k).to_array()).normalize();
                        (q == rest || q == -rest)
                            && track.tangents.as_ref().is_none_or(|d| {
                                // Antipodal cubic endpoints can interpolate through zero.
                                track.values.keys[k] == track.values.keys[0]
                                    && d.decode(2 * k) == vela::glam::Vec4::ZERO
                                    && d.decode(2 * k + 1) == vela::glam::Vec4::ZERO
                            })
                    });
                    if !fixed {
                        nodes[i].fixed_rotation = None;
                    }
                }
            }
            Channel::Scale => nodes[i].scale.curve(track),
            Channel::Weight => weights[i].curve(track),
        }
    }
    let ancestors =
        |index| std::iter::successors(Some(index), |&i| skeleton.joints[i as usize].parent);
    let mut path = Vec::with_capacity(nodes.len());
    for mesh in &mut asset.meshes {
        let skin = mesh.skin.map(|i| &asset.skins[i as usize]);
        let mut boxes = vec![Interval::EMPTY; skin.map_or(1, |s| s.joints.len())];
        let mut bounds = Interval::EMPTY;
        let n = mesh.vertices.len();
        let ranges = &weights[mesh.weight_offset as usize..];
        for (i, v) in mesh.vertices.iter().enumerate() {
            let mut p = Interval::point(v.position);
            for (w, target) in ranges.iter().zip(mesh.morphs.deltas.chunks_exact(n)) {
                let a = target[i].position * w.lo.x;
                let b = target[i].position * w.hi.x;
                p.lo += a.min(b);
                p.hi += a.max(b);
            }
            if let Some(s) = skin {
                let influence = mesh.influences[i];
                for (j, weight) in influence.joints.into_iter().zip(influence.weights) {
                    if weight == 0. {
                        continue;
                    }
                    let m = s.inverse_bind[j as usize];
                    let c = m.transform_point3(p.center());
                    let h = Mat3::from_mat4(m).abs() * p.half();
                    boxes[j as usize].include(c - h);
                    boxes[j as usize].include(c + h);
                }
            } else {
                boxes[0].include(p.lo);
                boxes[0].include(p.hi);
                bounds = boxes[0];
            }
        }
        // Nonnegative normalized skin weights keep each blended vertex inside
        // the union's bounding box. Only traverse ancestors once per used bone.
        path.clear();
        path.extend(ancestors(mesh.node));
        for (i, b) in boxes.into_iter().enumerate() {
            if !b.lo.is_finite() {
                continue;
            }
            let mut ball = Ball {
                center: b.center(),
                radius: b.half().length(),
            };
            let joint = skin.map_or(mesh.node, |s| s.joints[i]);
            for j in ancestors(joint) {
                ball.apply(&nodes[j as usize]);
            }
            ball.extend(&mut bounds);
            if skin.is_some() && path.iter().rev().all(|&j| ball.unapply(&nodes[j as usize])) {
                ball.extend(&mut bounds);
            }
        }
        let pad = bounds.lo.abs().max(bounds.hi.abs()).max(Vec3::ONE) * 1e-4;
        ensure!(
            (bounds.hi - bounds.lo + 2. * pad).is_finite(),
            "nonfinite animation envelope"
        );
        mesh.envelope = Some([bounds.lo - pad, bounds.hi + pad]);
    }
    Ok(())
}
