use crate::{AnimationClip, Local, Pose, Result, Skeleton};
use glam::{Quat, Vec3};
use std::sync::Arc;

/// Configurable screen-height thresholds (in display pixels) for [`AnimationLod`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnimationLodThresholds {
    /// Minimum screen height in pixels for full-rate evaluation (`stride = 1`).
    pub full_px: f32,
    /// Minimum screen height in pixels for half-rate evaluation (`stride = 2`).
    pub half_px: f32,
    /// Frame stride when visible but smaller than `half_px`.
    pub distant_stride: u32,
}

impl Default for AnimationLodThresholds {
    fn default() -> Self {
        Self {
            full_px: 160.,
            half_px: 48.,
            distant_stride: 4,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AnimationLod {
    pub visible: bool,
    pub stride: u32,
    pub phase: u32,
}
impl Default for AnimationLod {
    fn default() -> Self {
        Self {
            visible: true,
            stride: 1,
            phase: 0,
        }
    }
}
impl AnimationLod {
    pub fn for_screen_height(pixels: f32, phase: u32) -> Self {
        Self::for_screen_height_with(pixels, phase, AnimationLodThresholds::default())
    }

    pub fn for_screen_height_with(
        pixels: f32,
        phase: u32,
        thresholds: AnimationLodThresholds,
    ) -> Self {
        Self {
            visible: pixels > 0.,
            stride: if pixels >= thresholds.full_px {
                1
            } else if pixels >= thresholds.half_px {
                2
            } else {
                thresholds.distant_stride.max(1)
            },
            phase,
        }
    }
}

/// Blending mode for secondary masked/additive [`AnimationLayer`]s.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LayerBlend {
    /// Replace base local TRS weighted by `layer.weight * mask[joint]`.
    #[default]
    Override,
    /// Apply delta relative to `layer.reference` (or skeleton rest pose) on top of base pose.
    Additive,
}

/// An independent animation layer composited on top of [`AnimationMixer`]'s base clip
/// (e.g. upper-body reload override or additive weapon recoil / breathing).
#[derive(Clone, Debug)]
pub struct AnimationLayer {
    pub clip: Arc<AnimationClip>,
    pub time: f64,
    pub speed: f32,
    pub looping: bool,
    pub weight: f32,
    pub blend: LayerBlend,
    /// Per-joint weights in `[0, 1]`. Empty slice applies full `weight` to all joints.
    pub mask: Vec<f32>,
    /// Optional reference local pose for [`LayerBlend::Additive`]; `None` uses skeleton rest pose.
    pub reference: Option<Vec<Local>>,
}

impl AnimationLayer {
    pub fn new(clip: Arc<AnimationClip>, blend: LayerBlend) -> Self {
        Self {
            clip,
            time: 0.,
            speed: 1.,
            looping: true,
            weight: 1.,
            blend,
            mask: Vec::new(),
            reference: None,
        }
    }

    pub fn with_weight(mut self, weight: f32) -> Self {
        self.weight = weight.clamp(0., 1.);
        self
    }

    pub fn with_looping(mut self, looping: bool) -> Self {
        self.looping = looping;
        self
    }

    pub fn with_mask(mut self, mask: Vec<f32>) -> Self {
        self.mask = mask;
        self
    }

    pub fn with_reference(mut self, reference: Vec<Local>) -> Self {
        self.reference = Some(reference);
        self
    }

    pub fn advance(&mut self, dt: f32) {
        let duration = f64::from(self.clip.duration);
        let t = self.time + f64::from(dt) * f64::from(self.speed);
        self.time = if !t.is_finite() || duration <= 0. {
            0.
        } else if self.looping {
            t.rem_euclid(duration)
        } else {
            t.clamp(0., duration)
        };
    }
}

/// Each fade starts from the last displayed base pose, so interrupting a fade
/// preserves continuity without creating another player.
pub struct AnimationMixer {
    #[cfg(feature = "root-motion")]
    pub root: Option<crate::RootMotion>,
    pub pose: Pose,
    pub clip: Arc<AnimationClip>,
    pub time: f64,
    pub starting: bool,
    pub speed: f32,
    pub looping: bool,
    pub from: Vec<Local>,
    #[cfg(feature = "morph-targets")]
    pub from_weights: Vec<f32>,
    pub fade_duration: f32,
    pub fade_elapsed: f32,
    pub frame: u64,
    pub visible: bool,
    /// Optional masked override and additive layers evaluated in order after the base clip.
    pub layers: Vec<AnimationLayer>,
    pub scratch: Option<Pose>,
    /// Snapshot before layers, so interrupted fades never apply recoil twice.
    pub layered_base: Vec<Local>,
    #[cfg(feature = "morph-targets")]
    pub layered_weights: Vec<f32>,
}
impl AnimationMixer {
    pub fn new(skeleton: Arc<Skeleton>, clip: Arc<AnimationClip>) -> Result<Self> {
        let mut pose = Pose::new(skeleton);
        clip.sample(0., &mut pose)?;
        Ok(Self {
            #[cfg(feature = "root-motion")]
            root: None,
            from: pose.local.clone(),
            #[cfg(feature = "morph-targets")]
            from_weights: pose.weights.clone(),
            pose,
            clip,
            time: 0.,
            starting: true,
            speed: 1.,
            looping: true,
            fade_duration: 0.,
            fade_elapsed: 0.,
            frame: 0,
            visible: false,
            layers: Vec::new(),
            scratch: None,
            layered_base: Vec::new(),
            #[cfg(feature = "morph-targets")]
            layered_weights: Vec::new(),
        })
    }

    /// Append a masked or additive animation layer and return its layer index.
    pub fn add_layer(&mut self, layer: AnimationLayer) -> usize {
        if self.scratch.is_none() {
            self.scratch = Some(Pose::new(Arc::clone(&self.pose.skeleton)));
        }
        let idx = self.layers.len();
        self.layers.reserve(1);
        self.layers.push(layer);
        idx
    }

    pub fn layer_mut(&mut self, index: usize) -> Option<&mut AnimationLayer> {
        self.layers.get_mut(index)
    }

    pub fn clear_layers(&mut self) {
        self.layers.clear();
    }

    pub fn play(&mut self, clip: Arc<AnimationClip>, fade_seconds: f32) -> &mut Self {
        self.from.copy_from_slice(if self.layered_base.is_empty() {
            &self.pose.local
        } else {
            &self.layered_base
        });
        #[cfg(feature = "morph-targets")]
        self.from_weights
            .copy_from_slice(if self.layered_weights.is_empty() {
                &self.pose.weights
            } else {
                &self.layered_weights
            });
        self.fade_duration = fade_seconds.max(0.);
        self.fade_elapsed = 0.;
        #[cfg(feature = "root-motion")]
        if let Some(root) = &mut self.root {
            root.bind(&clip);
            root.from_velocity = root.velocity;
        }
        self.clip = clip;
        self.time = 0.;
        self.starting = true;
        self.visible = false;
        self
    }
    pub fn seek(&mut self, time: f32) -> Result<()> {
        self.starting = false;
        self.time = f64::from(self.clip.time(time, self.looping));
        self.fade_elapsed = self.fade_duration;
        self.clip.sample_local(self.time as f32, &mut self.pose)?;
        #[cfg(feature = "root-motion")]
        if let Some(root) = &mut self.root {
            root.delta = Default::default();
            root.velocity = Default::default();
            root.fade_rotation = Default::default();
            root.strip(&mut self.pose)?;
        }
        self.apply_layers()?;
        self.pose.compose();
        Ok(())
    }
    /// Advance even when culled. Returns whether a new pose was evaluated.
    /// For shared poses pass the most detailed LOD of all visible followers.
    pub fn update(&mut self, dt: f32, lod: AnimationLod) -> Result<bool> {
        let dt = if dt.is_finite() { dt.max(0.) } else { 0. };
        let duration = f64::from(self.clip.duration);
        if self.starting && !self.looping && self.time == 0. && self.speed < 0. {
            self.time = duration;
        }
        self.starting = false;
        #[cfg(feature = "root-motion")]
        let start = self.time;
        let time = self.time + f64::from(dt) * f64::from(self.speed);
        self.time = if !time.is_finite() || duration <= 0. {
            0.
        } else if self.looping {
            time.rem_euclid(duration)
        } else {
            time.clamp(0., duration)
        };
        for layer in &mut self.layers {
            layer.advance(dt);
        }
        #[cfg(feature = "root-motion")]
        if let Some(root) = &mut self.root {
            let loops = if self.looping && duration > 0. && time.is_finite() {
                (time / duration).floor() as i64
            } else {
                0
            };
            root.advance_at_rate(
                &self.clip,
                [start, self.time],
                loops,
                dt,
                [self.fade_elapsed, self.fade_duration],
                self.speed,
            )?;
            if !self.looping && dt > 0. && (time <= 0. || time >= duration) {
                let old = if self.fade_elapsed < self.fade_duration {
                    (1. - (self.fade_elapsed + dt) / self.fade_duration).max(0.)
                } else {
                    0.
                };
                // The clamped clip stops at the pivot, not at the actor
                // origin. Coast in fade-start axes, then shift back to origin.
                let pivot = root.rest.translation;
                root.velocity.angular = root.from_velocity.angular * old;
                root.velocity.linear =
                    root.fade_rotation.conjugate() * root.from_velocity.at(pivot) * old
                        - root.velocity.angular.cross(pivot);
            }
        }
        self.fade_elapsed = (self.fade_elapsed + dt).min(self.fade_duration);
        let due = !self.visible
            || self
                .frame
                .wrapping_add(lod.phase as u64)
                .is_multiple_of(lod.stride.max(1) as u64);
        self.frame = self.frame.wrapping_add(1);
        self.visible = lod.visible;
        if !due || !lod.visible {
            return Ok(false);
        }
        self.clip.sample_local(self.time as f32, &mut self.pose)?;
        #[cfg(feature = "root-motion")]
        if let Some(root) = &self.root {
            root.strip(&mut self.pose)?;
        }
        if self.fade_elapsed < self.fade_duration {
            let t = self.fade_elapsed / self.fade_duration;
            blend_local_slice(&mut self.pose.local, &self.from, t);
            #[cfg(feature = "morph-targets")]
            for (w, &a) in self.pose.weights.iter_mut().zip(&self.from_weights) {
                *w = a + (*w - a) * t;
            }
        }
        self.apply_layers()?;
        self.pose.compose();
        Ok(true)
    }

    pub fn apply_layers(&mut self) -> Result<()> {
        if self.layers.is_empty() {
            self.layered_base.clear();
            #[cfg(feature = "morph-targets")]
            self.layered_weights.clear();
            return Ok(());
        }
        self.layered_base.clone_from(&self.pose.local);
        #[cfg(feature = "morph-targets")]
        self.layered_weights.clone_from(&self.pose.weights);
        let scratch = self
            .scratch
            .get_or_insert_with(|| Pose::new(Arc::clone(&self.pose.skeleton)));
        let skeleton = &self.pose.skeleton;
        for layer in &self.layers {
            let lw = layer.weight.clamp(0., 1.);
            if lw <= 1e-6 {
                continue;
            }
            layer.clip.sample_local(layer.time as f32, scratch)?;
            let joint_count = self.pose.local.len();
            for i in 0..joint_count {
                let mw = layer.mask.get(i).copied().unwrap_or(1.).clamp(0., 1.);
                let w = lw * mw;
                if w <= 1e-6 {
                    continue;
                }
                let src = scratch.local[i];
                let dst = &mut self.pose.local[i];
                match layer.blend {
                    LayerBlend::Override => {
                        dst.translation = dst.translation.lerp(src.translation, w);
                        dst.scale = dst.scale.lerp(src.scale, w);
                        dst.rotation = dst.rotation.slerp(src.rotation, w);
                    }
                    LayerBlend::Additive => {
                        let base_ref = layer
                            .reference
                            .as_ref()
                            .and_then(|r| r.get(i))
                            .copied()
                            .unwrap_or(skeleton.joints[i].rest);
                        dst.translation += (src.translation - base_ref.translation) * w;
                        let safe_s = Vec3::new(
                            if base_ref.scale.x.abs() > 1e-6 {
                                base_ref.scale.x
                            } else {
                                1.
                            },
                            if base_ref.scale.y.abs() > 1e-6 {
                                base_ref.scale.y
                            } else {
                                1.
                            },
                            if base_ref.scale.z.abs() > 1e-6 {
                                base_ref.scale.z
                            } else {
                                1.
                            },
                        );
                        dst.scale *= Vec3::ONE + (src.scale / safe_s - Vec3::ONE) * w;
                        let mut q_delta = src.rotation * base_ref.rotation.conjugate();
                        if q_delta.w < 0. {
                            q_delta = -q_delta;
                        }
                        let q_w = Quat::IDENTITY.slerp(q_delta, w);
                        dst.rotation = (q_w * dst.rotation).normalize();
                    }
                }
            }
            #[cfg(feature = "morph-targets")]
            if layer.mask.is_empty() {
                for (i, dst_w) in self.pose.weights.iter_mut().enumerate() {
                    let sw = scratch.weights[i];
                    match layer.blend {
                        LayerBlend::Override => *dst_w += (sw - *dst_w) * lw,
                        LayerBlend::Additive => {
                            let rw = skeleton.weights.get(i).copied().unwrap_or(0.);
                            *dst_w += (sw - rw) * lw;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

#[inline]
pub fn blend_local_slice(dst: &mut [Local], from: &[Local], t: f32) {
    let n = dst.len().min(from.len());
    #[cfg(all(
        feature = "simd",
        any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    ))]
    let start = {
        let chunks = n / 4;
        let u = [t; 4];
        for c in 0..chunks {
            let base = c * 4;
            let a = [
                glam::Vec4::from_array(from[base].rotation.to_array()),
                glam::Vec4::from_array(from[base + 1].rotation.to_array()),
                glam::Vec4::from_array(from[base + 2].rotation.to_array()),
                glam::Vec4::from_array(from[base + 3].rotation.to_array()),
            ];
            let b = [
                glam::Vec4::from_array(dst[base].rotation.to_array()),
                glam::Vec4::from_array(dst[base + 1].rotation.to_array()),
                glam::Vec4::from_array(dst[base + 2].rotation.to_array()),
                glam::Vec4::from_array(dst[base + 3].rotation.to_array()),
            ];
            let q = crate::track::slerp4(a, b, u);
            for k in 0..4 {
                let p = &mut dst[base + k];
                let f = from[base + k];
                p.translation = f.translation.lerp(p.translation, t);
                p.scale = f.scale.lerp(p.scale, t);
                p.rotation = Quat::from_array(q[k].to_array());
            }
        }
        chunks * 4
    };
    #[cfg(not(all(
        feature = "simd",
        any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    )))]
    let start = 0;
    for i in start..n {
        let p = &mut dst[i];
        let a = from[i];
        p.translation = a.translation.lerp(p.translation, t);
        p.scale = a.scale.lerp(p.scale, t);
        p.rotation = a.rotation.slerp(p.rotation, t);
    }
}
