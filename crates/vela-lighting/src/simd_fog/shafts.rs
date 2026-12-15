//! Directional and local shafts over a single clipped interval of participating media.
use super::{SoftwareFogLighting, height_medium};
use crate::{FogSettings, GodRayConfig, volumetric::phi1_neg_scalar};
use glam::Vec3;

/// Exact optical depth over a finite segment. Integrate from its denser end to
/// avoid multiplying an underflowed density by an exponentially growing factor.
#[inline]
pub fn height_tau(fog: &FogSettings, y: f32, dy: f32, start: f32, end: f32) -> f32 {
    let dt = (end - start).max(0.0);
    let low = y + dy * if dy < 0.0 { end } else { start };
    let mut tau = 0.0;
    for layer in &fog.layers {
        if layer.density > 0.0 {
            let b = layer.falloff.max(0.0);
            let sigma = layer.density * (-b * (low - layer.height)).clamp(-85.0, 40.0).exp();
            tau += sigma * dt * phi1_neg_scalar(b * dy.abs() * dt);
        }
    }
    tau
}

/// Radial distances are measured from this pixel's ray origin, not along camera Z.
#[derive(Clone, Copy)]
pub struct ShaftRay {
    pub origin: Vec3,
    pub dir: Vec3,
    pub start: f32,
    pub end: f32,
    pub jitter: f32,
    pub shared_fog: bool,
}

impl ShaftRay {
    /// A shared march supplies only direct in-scatter; the analytic pass owns
    /// total transmission. Standalone shafts supply both radiance and extinction.
    pub fn integrate(
        &self,
        lighting: &SoftwareFogLighting<'_>,
        cfg: &GodRayConfig,
        phase: &crate::PrecomputedPhase,
    ) -> (Vec3, f32) {
        let (_, max_y) = lighting.fog.collapsed_origin_densities(self.origin.y);
        self.integrate_with_observer(lighting, cfg, phase, max_y)
    }

    /// Use the precomputed camera-height limit when marching a full frame.
    pub fn integrate_with_observer(
        &self,
        lighting: &SoftwareFogLighting<'_>,
        cfg: &GodRayConfig,
        phase: &crate::PrecomputedPhase,
        max_y: f32,
    ) -> (Vec3, f32) {
        let max_dist = cfg.max_distance.max(1.0);
        let end = self.end.min(max_dist);
        if end <= self.start || cfg.intensity <= 0.0 {
            return (Vec3::ZERO, 1.0);
        }
        let steps = cfg.steps.clamp(4, 64);
        let dt = (end - self.start) / steps as f32;
        let ext = cfg.extinction.max(0.0);
        let sun = lighting.sun;
        let fog = lighting.fog;
        let eye = self.origin;
        let obs_y = eye.y.min(max_y);
        let ray = self.dir;
        let segment_tau = |a: f32, b: f32| {
            if self.shared_fog {
                height_tau(fog, obs_y, ray.y, a, b)
            } else {
                ext * (b - a)
            }
        };
        let mut trans = 1.0;
        let mut sum = 0.0;
        for i in 0..steps {
            let a = self.start + i as f32 * dt;
            let p = eye + ray * (a + self.jitter * dt);
            let tau = segment_tau(a, a + dt);
            let sun_tau = if self.shared_fog {
                height_medium(fog, obs_y + ray.y * (a + self.jitter * dt), sun.direction.y).1
            } else {
                ext * max_dist
            };
            sum += trans * lighting.visible(p) * (-sun_tau).exp() * (tau * phi1_neg_scalar(tau));
            trans *= (-tau).exp();
        }
        let source = sun.radiance * (sum * phase.evaluate_scalar(ray.dot(sun.direction)));
        #[cfg(feature = "clustered-lights")]
        let source = {
            let mut local = Vec3::ZERO;
            let steps = cfg.local_light_steps.min(16);
            if steps > 0 {
                for &(pos, dir, ref light) in lighting.lights {
                    let oc = eye - pos;
                    let b = oc.dot(ray);
                    let h = light.radius.powi(2) - (oc - b * ray).length_squared();
                    if h <= 0.0 {
                        continue;
                    }
                    let t0 = self.start.max(-b - h.sqrt());
                    let t1 = end.min(-b + h.sqrt());
                    if t1 <= t0 + 1e-3 {
                        continue;
                    }
                    let dt = (t1 - t0) / steps as f32;
                    let mut weight = 0.0;
                    for i in 0..steps {
                        let a = t0 + i as f32 * dt;
                        let p = eye + ray * (a + self.jitter * dt);
                        let (l, att) = super::volume_light_attenuation(light, pos, dir, p, 0.5);
                        let tau = segment_tau(a, a + dt);
                        let prior_t = (-segment_tau(self.start, a)).exp();
                        let ph = crate::volumetric::hg_phase_scalar(
                            ray.dot(l),
                            phase.g1.clamp(-0.85, 0.85),
                        );
                        weight += att * ph * prior_t * (tau * phi1_neg_scalar(tau));
                    }
                    local += light.color * weight;
                }
            }
            source + local
        };
        (source * cfg.intensity.max(0.0), trans)
    }
}
