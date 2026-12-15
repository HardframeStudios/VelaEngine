//! Source terms shared by the software froxel grid, analytic fog and shaft integration.
use crate::{
    CameraSliceInput, FogSettings, FroxelFogConfig, PrecomputedPhase, SunLight,
    simd_fog::fast_exp_x4,
    simd_fog_cull::{ExtractedFogVolume, SoftwareFroxelGrid},
    volumetric::{froxel_depth_from_slice, local_fog_density},
};
use glam::{Vec3, Vec4};

/// The exponential layer integral along the light direction is sigma(y)/(falloff * mu).
/// A nonempty layer without a decaying light path is optically opaque.
#[inline]
pub fn sun_path_tau(sigma: f32, falloff: f32, mu: f32) -> f32 {
    if sigma <= 0.0 {
        0.0
    } else if mu <= 0.0 || falloff <= 0.0 {
        1e30
    } else {
        sigma / (falloff * mu)
    }
}

/// Local extinction and direct-beam optical depth for the two global layers.
#[inline]
pub fn height_medium(fog: &FogSettings, y: f32, sun_y: f32) -> (f32, f32) {
    let mut sigma = 0.0;
    let mut tau = 0.0;
    for layer in &fog.layers {
        if layer.density > 0.0 {
            let b = layer.falloff.max(0.0);
            let d = layer.density * (-b * (y - layer.height)).clamp(-85.0, 40.0).exp();
            sigma += d;
            tau += sun_path_tau(d, b, sun_y);
        }
    }
    (sigma, tau)
}

/// Optional visibility callback returns the fraction of unoccluded sunlight at a world point.
/// No shadow data means fully visible, not an exemption from medium attenuation.
pub struct SoftwareFogLighting<'a> {
    pub sun: SunLight,
    pub fog: &'a FogSettings,
    pub visibility: Option<&'a (dyn Fn(Vec3) -> f32 + Sync)>,
    pub volumes: &'a [ExtractedFogVolume],
    #[cfg(feature = "clustered-lights")]
    pub lights: &'a [(Vec3, Vec3, crate::LocalLight)],
}

impl<'a> SoftwareFogLighting<'a> {
    pub fn new(sun: &SunLight, fog: &'a FogSettings) -> Self {
        Self {
            sun: SunLight {
                direction: sun.direction.normalize_or_zero(),
                ..*sun
            },
            fog,
            visibility: None,
            volumes: &[],
            #[cfg(feature = "clustered-lights")]
            lights: &[],
        }
    }

    #[inline]
    pub fn visible(&self, p: Vec3) -> f32 {
        self.visibility
            .map_or(1.0, |sample| sample(p).clamp(0.0, 1.0))
    }

    #[inline]
    pub fn sun_transmission(&self, p: Vec3) -> f32 {
        let (_, tau) = height_medium(self.fog, p.y, self.sun.direction.y);
        self.visible(p) * (-tau).exp()
    }

    #[cfg(feature = "clustered-lights")]
    pub fn local_source(&self, p: Vec3, ray: Vec3, g: f32, bias_sq: f32) -> Vec3 {
        let mut sum = Vec3::ZERO;
        for &(pos, dir, ref light) in self.lights {
            let (l, att) = volume_light_attenuation(light, pos, dir, p, bias_sq);
            if att > 0.0 {
                let ph = crate::volumetric::hg_phase_scalar(ray.dot(l), g.clamp(-0.85, 0.85));
                sum += light.color * (att * ph);
            }
        }
        sum
    }
}

/// Filter the distance singularity over the cell footprint, without changing
/// the influence radius or spot cone.
#[cfg(feature = "clustered-lights")]
#[inline]
pub fn volume_light_attenuation(
    light: &crate::LocalLight,
    pos: Vec3,
    dir: Vec3,
    p: Vec3,
    bias_sq: f32,
) -> (Vec3, f32) {
    let delta = pos - p;
    let d2 = delta.length_squared();
    let r2 = d2 / (light.radius * light.radius).max(1e-4);
    if r2 >= 1.0 {
        return (Vec3::ZERO, 0.0);
    }
    let l = delta / d2.max(1e-6).sqrt();
    let mut att = crate::cluster::distance_attenuation(
        d2.max(bias_sq),
        r2,
        light.decay,
        light.falloff_exponent,
    );
    if light.is_spot() {
        let axis = light
            .spot_direction
            .unwrap_or(dir)
            .normalize_or(Vec3::NEG_Y);
        let cone =
            ((l.dot(-axis) - light.spot_cos_outer) * light.spot_inv_cos_diff).clamp(0.0, 1.0);
        att *= cone * cone;
    }
    (l, att)
}

/// Construct the world-space origin and direction from the unprojected far point,
/// relative to the camera. Orthographic rays start at distinct image-plane offsets.
#[inline]
pub fn volume_ray(camera: &CameraSliceInput, far: Vec3) -> (Vec3, Vec3) {
    if camera.orthographic {
        let offset = far - camera.forward * camera.forward.dot(far);
        (camera.eye + offset, camera.forward)
    } else {
        (camera.eye, far.normalize_or_zero())
    }
}

/// Clamped attenuation and normalised phase weight for one Wrenninge octave.
#[derive(Clone, Copy)]
pub struct ScatterOctave {
    pub phase: PrecomputedPhase,
    pub contribution: f32,
    pub attenuation: f32,
}

impl ScatterOctave {
    pub fn precompute(fog: &FogSettings, cfg: &FroxelFogConfig) -> [Self; 4] {
        let phase = PrecomputedPhase::from_model(fog.phase);
        let mut eccentricity = 1.0;
        let mut contribution = 1.0;
        let mut attenuation = 1.0;
        std::array::from_fn(|_| {
            let oct = Self {
                phase: phase.scaled_eccentricity(eccentricity),
                contribution,
                attenuation,
            };
            contribution *= cfg.multi_scatter_contribution.clamp(0.0, 0.95);
            eccentricity *= cfg.multi_scatter_eccentricity.clamp(0.1, 0.95);
            attenuation *= cfg.multi_scatter_attenuation.clamp(0.1, 0.95);
            oct
        })
    }
}

impl SoftwareFroxelGrid {
    /// Inject world-space media and illumination. Evaluate four depth samples at once,
    /// reusing the phase functions and hemisphere source across an entire column.
    pub fn scatter_lit(
        &mut self,
        camera: &CameraSliceInput,
        lighting: &SoftwareFogLighting<'_>,
        cfg: &FroxelFogConfig,
        width: u32,
        height: u32,
    ) {
        let [nx, ny, nz, _] = cfg.grid_dims(width, height);
        self.resize(nx as usize, ny as usize, nz as usize, cfg.z_params());
        let fog = lighting.fog;
        let sun = lighting.sun;
        let octaves = ScatterOctave::precompute(fog, cfg);
        let count = cfg.multi_scatter_octaves.clamp(1, 4) as usize;
        let g = octaves[0].phase.g1;
        let inv_proj = camera.projection.inverse();
        let inv_view = camera.view.inverse();
        let cols = self.nx * self.ny;
        let mut depths = [0.0; 128];
        for (z, depth) in depths[..self.nz].iter_mut().enumerate() {
            *depth = froxel_depth_from_slice(self.z_params, z as f32 + 0.5);
        }
        #[cfg(feature = "clustered-lights")]
        let bias_sq: [f32; 128] = std::array::from_fn(|z| {
            if z >= self.nz {
                return 0.0;
            }
            let dz = froxel_depth_from_slice(self.z_params, (z + 1) as f32)
                - froxel_depth_from_slice(self.z_params, z as f32);
            (0.25 * dz).max(0.25).powi(2)
        });
        for c in 0..cols {
            let x = 2.0 * ((c % self.nx) as f32 + 0.5) / self.nx as f32 - 1.0;
            let y = 1.0 - 2.0 * ((c / self.nx) as f32 + 0.5) / self.ny as f32;
            let h = inv_proj * Vec4::new(x, y, 0.0, 1.0);
            let (origin, ray) = volume_ray(
                camera,
                inv_view.transform_vector3(h.truncate() / h.w.max(1e-18)),
            );
            let inv_cos = camera.forward.dot(ray).clamp(1e-5, 1.0).recip();
            self.col_inv_cos[c] = inv_cos;
            let mu = ray.dot(sun.direction);
            let phases = octaves.map(|o| o.phase.evaluate_scalar(mu) * o.contribution);
            let hemi = sun
                .ground
                .lerp(sun.sky, (-ray.y * g * 0.5 + 0.5).clamp(0.0, 1.0))
                + fog.inscatter_color * 0.5;
            for z in (0..self.nz).step_by(4) {
                let lanes = (self.nz - z).min(4);
                let dist: [f32; 4] = std::array::from_fn(|k| depths[z + k] * inv_cos);
                let p = dist.map(|d| origin + ray * d);
                let mut sigma = [0.0f32; 4];
                let mut tau = [0.0f32; 4];
                for layer in &fog.layers {
                    if layer.density > 0.0 {
                        let b = layer.falloff.max(0.0);
                        let exp = fast_exp_x4(
                            p.map(|pos| (-b * (pos.y - layer.height)).clamp(-85.0, 40.0)),
                        );
                        for k in 0..4 {
                            let d = exp[k] * layer.density;
                            sigma[k] += d;
                            tau[k] += sun_path_tau(d, b, sun.direction.y);
                        }
                    }
                }
                for k in 0..lanes {
                    let mut st = sigma[k];
                    let mut ss = Vec3::splat(st);
                    let mut emission = Vec3::ZERO;
                    for ext in lighting.volumes {
                        let vol = &ext.volume;
                        if !vol.voxelize_into_froxels || dist[k] < vol.start_distance {
                            continue;
                        }
                        let d = local_fog_density(vol, ext.inv_world.transform_point3(p[k]));
                        st += d;
                        ss += vol.albedo * d;
                        emission += vol.emissive * d;
                    }
                    if st <= 0.0 {
                        continue;
                    }
                    let beam = lighting.visible(p[k]) * (-tau[k]).exp();
                    let mut sun_sum = phases[0] * beam;
                    for o in 1..count {
                        sun_sum += phases[o] * beam.powf(octaves[o].attenuation);
                    }
                    let incident =
                        hemi + sun.radiance * (fog.sun_inscatter_intensity.max(0.0) * sun_sum);
                    #[cfg(feature = "clustered-lights")]
                    let incident = incident + lighting.local_source(p[k], ray, g, bias_sq[z + k]);
                    let source = (emission + ss * incident)
                        .max(Vec3::ZERO)
                        .min(Vec3::splat(65000.0));
                    let idx = (z + k) * cols + c;
                    self.extinction[idx] = st.min(65000.0);
                    self.scatter_r[idx] = source.x;
                    self.scatter_g[idx] = source.y;
                    self.scatter_b[idx] = source.z;
                }
            }
        }
    }
}
