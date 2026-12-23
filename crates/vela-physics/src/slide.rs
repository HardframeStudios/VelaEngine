//! Swept boxes and collide-and-slide.
//!
//! Contact decisions never compare world coordinates with zero or a fixed epsilon: one `f32`
//! step is 15 um at 200 m and 1 mm at 10 km. They use [`contact_rounding`], the error the
//! inputs themselves carry.
use crate::{Aabb, Contact, Movement, SweepHit};
use glam::Vec3;

/// Rounding bound of a contact gap, in units of `f32::EPSILON` times the largest input:
/// both positions, their difference and the sum of extents each round once.
pub const CONTACT_ROUNDING: f32 = 4.;

/// Per-axis error bound for the gap between shapes at `a` and `b` with the given `extent`.
/// Infinite extents (endless floors) carry no rounding of their own.
#[inline]
pub fn contact_rounding(a: Vec3, b: Vec3, extent: Vec3) -> Vec3 {
    let extent = Vec3::select(extent.is_finite_mask(), extent, Vec3::ZERO);
    a.abs().max(b.abs()).max(extent) * (CONTACT_ROUNDING * f32::EPSILON)
}

/// One blocking face found by [`Aabb::sweep_face`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceHit {
    /// Fraction of the requested movement before contact.
    pub fraction: f32,
    /// Initial penetration beyond rounding, otherwise zero.
    pub depth: f32,
    pub axis: usize,
    /// Direction of the outward normal along `axis`.
    pub sign: f32,
    /// Two axes meet at the same time: an edge or corner, not a face.
    pub edge: bool,
}
impl FaceHit {
    pub fn normal(self) -> Vec3 {
        let mut normal = Vec3::ZERO;
        normal[self.axis] = self.sign;
        normal
    }
    /// Earlier first, then deeper. On a tie a face beats an edge: the edge of the next floor
    /// tile is flush with the face the body already rests on.
    #[inline]
    pub fn precedes(self, other: Self) -> bool {
        if self.fraction != other.fraction {
            return self.fraction < other.fraction;
        }
        if self.depth != other.depth {
            return self.depth > other.depth;
        }
        !self.edge && other.edge
    }
}

impl Aabb {
    /// Cast the center through the Minkowski-expanded obstacle. Tangent and
    /// separating motion at an existing contact do not block movement.
    pub fn sweep(self, obstacle: Self, displacement: Vec3) -> Option<SweepHit> {
        if !displacement.is_finite() {
            return None;
        }
        self.sweep_face(obstacle, displacement).map(|hit| SweepHit {
            fraction: hit.fraction,
            contact: Contact {
                normal: hit.normal(),
                depth: hit.depth,
            },
        })
    }

    /// [`Self::sweep`] for a finite `displacement`, reporting the blocking axis.
    ///
    /// Every axis is classified on its own. An overlap that rounding explains is a touch: it
    /// stops motion into the obstacle along that axis and rules out a hit on any other face.
    #[inline]
    pub fn sweep_face(self, obstacle: Self, displacement: Vec3) -> Option<FaceHit> {
        let offset = self.center - obstacle.center;
        let extent = self.half + obstacle.half;
        let distance = offset.abs();
        let gap = distance - extent;
        let sign = offset.signum();
        let closing = -(displacement * sign);
        // The smallest normal number keeps an exact touch at the origin a touch.
        let rounding =
            contact_rounding(self.center, obstacle.center, extent) + Vec3::splat(f32::MIN_POSITIVE);
        let outside = gap.cmpgt(-rounding);
        if (outside & closing.cmple(Vec3::ZERO)).any() {
            return None;
        }
        let first = |v: Vec3, value: f32| {
            if v.x == value {
                0
            } else if v.y == value {
                1
            } else {
                2
            }
        };
        if !outside.any() {
            let nearest = gap.max_element();
            let axis = first(gap, nearest);
            return nearest.is_finite().then(|| FaceHit {
                fraction: 0.,
                depth: -nearest,
                axis,
                sign: sign[axis],
                edge: false,
            });
        }
        let near = Vec3::select(gap.cmple(rounding), Vec3::ZERO, gap) / closing;
        let near = Vec3::select(outside, near, Vec3::NEG_INFINITY);
        let enter = near.max_element();
        if !(0. ..=1.).contains(&enter) {
            return None;
        }
        let axis = first(near, enter);
        // Travel until the box leaves through the far face, or through the near one it moves to.
        let leave = Vec3::select(
            closing.cmpgt(Vec3::ZERO),
            (distance + extent) / closing,
            Vec3::select(closing.cmplt(Vec3::ZERO), gap / closing, Vec3::INFINITY),
        );
        let exit = leave.min_element();
        (enter < exit || (enter == exit && extent[axis] == 0.)).then(|| FaceHit {
            fraction: enter,
            depth: 0.,
            axis,
            sign: sign[axis],
            edge: near.cmpeq(Vec3::splat(enter)).bitmask().count_ones() > 1,
        })
    }

    /// Center coordinate that rests this box on the obstacle's face. Rounded outward, so
    /// [`Self::contact`] sees no overlap there and a zero-thickness face is never crossed.
    #[inline]
    pub fn rest_on(self, obstacle: Self, axis: usize, sign: f32) -> f32 {
        let origin = obstacle.center[axis];
        let extent = self.half[axis] + obstacle.half[axis];
        let mut rest = origin + sign * extent;
        // The sum is off by at most half a step; the measured gap rounds once more.
        for _ in 0..2 {
            if (rest - origin) * sign < extent {
                rest = if sign > 0. {
                    rest.next_up()
                } else {
                    rest.next_down()
                };
            }
        }
        rest
    }

    /// Move to the earliest impact and slide along the remaining free axes.
    /// Bounded iterations also handle shallow spawn overlaps. Not a solver
    /// for contradictory constraints (e.g. spawning inside a solid wall).
    pub fn move_and_slide(&mut self, obstacles: &[Self], mut delta: Vec3) -> Movement {
        if !delta.is_finite() {
            return Movement::default();
        }
        let start = self.center;
        let mut normals = Vec3::ZERO;
        for _ in 0..6 {
            let mut best: Option<(FaceHit, Self)> = None;
            self.visit_swept(obstacles, delta, |obstacle| {
                if let Some(hit) = self.sweep_face(obstacle, delta)
                    && best.is_none_or(|(old, _)| hit.precedes(old))
                {
                    best = Some((hit, obstacle));
                }
            });
            let Some((hit, obstacle)) = best else {
                self.center += delta;
                break;
            };
            self.center += delta * hit.fraction;
            self.center[hit.axis] = self.rest_on(obstacle, hit.axis, hit.sign);
            delta *= 1. - hit.fraction;
            if delta[hit.axis] * hit.sign < 0. {
                delta[hit.axis] = 0.;
            }
            normals[hit.axis] = hit.sign;
        }
        Movement {
            displacement: self.center - start,
            normals,
        }
    }

    /// Visit at least every obstacle that a finite `delta` can reach, in slice order.
    /// The bound is rounded outward; the exact test stays with the visitor.
    #[inline]
    pub fn visit_swept(self, obstacles: &[Self], delta: Vec3, mut visit: impl FnMut(Self)) {
        #[cfg(all(
            feature = "simd",
            any(
                all(target_arch = "aarch64", target_feature = "neon"),
                all(target_arch = "x86_64", target_feature = "sse2")
            )
        ))]
        {
            const MARGIN: f32 = 2. * CONTACT_ROUNDING * f32::EPSILON;
            // Six packed floats: center, then half.
            const {
                assert!(size_of::<Aabb>() == 24);
                assert!(std::mem::offset_of!(Aabb, half) == 12);
            }
            let middle = self.center + delta * 0.5;
            let reach = (self.half + delta.abs() * 0.5) * (1. + MARGIN)
                + middle.abs() * MARGIN
                + Vec3::splat(f32::MIN_POSITIVE);
            let middle = middle.extend(0.).to_array();
            let reach = reach.extend(f32::INFINITY).to_array();
            #[cfg(target_arch = "x86_64")]
            {
                use std::arch::x86_64::*;
                // SAFETY: SSE2 is enabled. Both arrays hold four f32s. Each `Aabb` is
                // `repr(C)` with six f32s (asserted above), so the four-lane loads at floats
                // 0 and 2 stay inside the borrowed element.
                unsafe {
                    let middle = _mm_loadu_ps(middle.as_ptr());
                    let reach = _mm_loadu_ps(reach.as_ptr());
                    let magnitude = _mm_castsi128_ps(_mm_set1_epi32(i32::MAX));
                    let grow = _mm_set1_ps(1. + MARGIN);
                    let margin = _mm_set1_ps(MARGIN);
                    for obstacle in obstacles {
                        let floats = std::ptr::from_ref(obstacle).cast::<f32>();
                        let center = _mm_loadu_ps(floats);
                        let half = _mm_loadu_ps(floats.add(2));
                        let half = _mm_shuffle_ps::<0b00_11_10_01>(half, half);
                        let distance = _mm_and_ps(magnitude, _mm_sub_ps(middle, center));
                        let limit = _mm_add_ps(
                            _mm_add_ps(reach, _mm_mul_ps(half, grow)),
                            _mm_mul_ps(_mm_and_ps(magnitude, center), margin),
                        );
                        // The fourth lane mixes unrelated fields: ignore it.
                        if _mm_movemask_ps(_mm_cmpgt_ps(distance, limit)) & 7 == 0 {
                            visit(*obstacle);
                        }
                    }
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                use std::arch::aarch64::*;
                // SAFETY: NEON is enabled. Both arrays hold four f32s. Each `Aabb` is
                // `repr(C)` with six f32s (asserted above), so the four-lane loads at floats
                // 0 and 2 stay inside the borrowed element.
                unsafe {
                    let middle = vld1q_f32(middle.as_ptr());
                    let reach = vld1q_f32(reach.as_ptr());
                    for obstacle in obstacles {
                        let floats = std::ptr::from_ref(obstacle).cast::<f32>();
                        let center = vld1q_f32(floats);
                        let half = vld1q_f32(floats.add(2));
                        let half = vextq_f32::<1>(half, half);
                        let distance = vabdq_f32(middle, center);
                        let limit = vaddq_f32(
                            vaddq_f32(reach, vmulq_n_f32(half, 1. + MARGIN)),
                            vmulq_n_f32(vabsq_f32(center), MARGIN),
                        );
                        // The fourth lane mixes unrelated fields: ignore it.
                        let beyond = vsetq_lane_u32::<3>(0, vcgtq_f32(distance, limit));
                        if vmaxvq_u32(beyond) == 0 {
                            visit(*obstacle);
                        }
                    }
                }
            }
        }
        #[cfg(not(all(
            feature = "simd",
            any(
                all(target_arch = "aarch64", target_feature = "neon"),
                all(target_arch = "x86_64", target_feature = "sse2")
            )
        )))]
        {
            let _ = delta;
            obstacles.iter().for_each(|&obstacle| visit(obstacle));
        }
    }
}
