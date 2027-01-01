//! Scene sampling for the portable froxel graph. No framebuffer, shadow map or
//! depth readback. All distances, including extinction, use world units.
use super::{Medium, NeuralLighting, Sample};
use glam::{Mat4, Vec3};
use std::{num::NonZeroU32, time::Duration};
use vela_lighting::{
    CameraSliceInput, FogSettings, FroxelFogConfig, GpuLocalLight, PrecomputedPhase,
    STAGE_HEIGHT_FOG, SunLight,
    cluster::distance_attenuation,
    simd_fog_cull::ExtractedFogVolume,
    volumetric::{froxel_depth_from_slice, hg_phase_scalar, local_fog_density},
};
use vela_onnx::{
    anyhow::{Result, ensure},
    half::f16,
};

/// FP16 NCHW. Within each field the depth planes go from near to far.
pub const INPUT_FIELDS: usize = 18;
pub const OUTPUT_FIELDS: usize = 4;
pub const MAX_CELLS: usize = 2_097_152;
/// Below this extinction threshold `density.recip()` approaches overflow and
/// subnormal fog contributes zero optical depth in FP16.
pub const MIN_MIX_DENSITY: f32 = 1e-20;
pub const COLOR_ABS_TOLERANCE: f32 = 0.05;
pub const RELATIVE_TOLERANCE: f32 = 0.1;
pub const DENSITY_ABS_TOLERANCE: f32 = 1e-5;
pub const FALLOFF_ABS_TOLERANCE: f32 = 1e-3;
pub const HEIGHT_OPTICAL_TOLERANCE: f32 = 0.15;

pub fn finite_f16(value: f32, max: f32) -> f16 {
    f16::from_f32(if value.is_finite() {
        value.clamp(0., max)
    } else {
        0.
    })
}

pub fn approx_f32(a: f32, b: f32, abs_tol: f32, rel_tol: f32) -> bool {
    if !a.is_finite() || !b.is_finite() {
        return false;
    }
    let scale = a.abs().max(b.abs());
    (a - b).abs() <= abs_tol.max(scale * rel_tol)
}

pub fn approx_vec3(a: Vec3, b: Vec3, abs_tol: f32, rel_tol: f32) -> bool {
    approx_f32(a.x, b.x, abs_tol, rel_tol)
        && approx_f32(a.y, b.y, abs_tol, rel_tol)
        && approx_f32(a.z, b.z, abs_tol, rel_tol)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
}

impl Grid {
    pub fn from_shapes(input: &[i64], output: &[i64]) -> Result<Self> {
        let &[1, channels, h, w] = input else {
            vela_onnx::anyhow::bail!("expected NCHW input [1, 18*D, H, W], got {input:?}");
        };
        let d = channels / INPUT_FIELDS as i64;
        ensure!(
            (16..=128).contains(&d)
                && channels == d * INPUT_FIELDS as i64
                && w > 0
                && h > 0
                && w.saturating_mul(h).saturating_mul(d) <= MAX_CELLS as i64,
            "invalid froxel shape {input:?}"
        );
        ensure!(
            output == [1, OUTPUT_FIELDS as i64 * d, h, w],
            "expected [1, 4*D, H, W] output, got {output:?}"
        );
        Ok(Self {
            width: w as usize,
            height: h as usize,
            depth: d as usize,
        })
    }

    pub fn cells(self) -> usize {
        self.width * self.height * self.depth
    }

    /// Keep the same logarithmic distribution and far handoff at a different resolution.
    pub fn resample(self, mut config: FroxelFogConfig) -> FroxelFogConfig {
        config.log_z_scale *= self.depth as f32 / config.z_slices.clamp(16, 128) as f32;
        config.z_slices = self.depth as u32;
        config
    }
}

#[derive(Clone, Copy)]
pub struct Frame {
    pub scene: Option<NonZeroU32>,
    pub time: Duration,
    pub stages: u32,
    pub camera: CameraSliceInput,
    pub sun: SunLight,
    pub fog: FogSettings,
    pub grid: FroxelFogConfig,
    pub lights: usize,
    pub volumes: usize,
}

impl Frame {
    /// A volume belongs to a view and a depth distribution. The lengths of
    /// the *culled* light and medium lists change at frustum edges, even for
    /// an otherwise stationary view. Refresh those inputs at the next tick
    /// instead of flashing to the differently shaded native volume.
    pub fn accepts(&self, previous: &Self, options: &NeuralLighting) -> bool {
        self.time
            .checked_sub(previous.time)
            .is_some_and(|age| age <= options.max_age)
            && self.scene == previous.scene
            && self.stages == previous.stages
            && self.grid.z_params() == previous.grid.z_params()
            && self.camera.orthographic == previous.camera.orthographic
            && self
                .camera
                .projection
                .abs_diff_eq(previous.camera.projection, 0.01)
            && self.within_motion(&previous.camera, options)
            && self.within_lighting(previous, options)
            && self.within_fog(previous, options)
    }

    pub fn within_motion(&self, old: &CameraSliceInput, options: &NeuralLighting) -> bool {
        let now = &self.camera;
        let min_dot = options.max_rotation_radians.cos();
        now.eye.distance_squared(old.eye) <= options.max_translation.powi(2)
            && now.forward.dot(old.forward) >= min_dot
            && now.up.dot(old.up) >= min_dot
    }

    pub fn within_lighting(&self, previous: &Self, options: &NeuralLighting) -> bool {
        let now_lit = self.sun.radiance != Vec3::ZERO;
        let old_lit = previous.sun.radiance != Vec3::ZERO;
        if now_lit != old_lit {
            return false;
        }
        if now_lit {
            let min_dot = options.max_rotation_radians.cos();
            let now_dir = self.sun.direction.normalize_or_zero();
            let old_dir = previous.sun.direction.normalize_or_zero();
            if now_dir.dot(old_dir) < min_dot
                || !approx_vec3(
                    self.sun.radiance,
                    previous.sun.radiance,
                    COLOR_ABS_TOLERANCE,
                    RELATIVE_TOLERANCE,
                )
            {
                return false;
            }
        }
        approx_vec3(
            self.sun.sky,
            previous.sun.sky,
            COLOR_ABS_TOLERANCE,
            RELATIVE_TOLERANCE,
        ) && approx_vec3(
            self.sun.ground,
            previous.sun.ground,
            COLOR_ABS_TOLERANCE,
            RELATIVE_TOLERANCE,
        )
    }

    pub fn within_fog(&self, previous: &Self, options: &NeuralLighting) -> bool {
        if !approx_vec3(
            self.fog.inscatter_color,
            previous.fog.inscatter_color,
            COLOR_ABS_TOLERANCE,
            RELATIVE_TOLERANCE,
        ) || !approx_f32(
            self.fog.start_distance,
            previous.fog.start_distance,
            options.max_translation,
            0.,
        ) {
            return false;
        }
        if self.sun.radiance != Vec3::ZERO {
            let now_sun_fog = self.fog.sun_inscatter_intensity > 0.;
            let old_sun_fog = previous.fog.sun_inscatter_intensity > 0.;
            if now_sun_fog != old_sun_fog
                || !approx_f32(
                    self.fog.sun_inscatter_intensity,
                    previous.fog.sun_inscatter_intensity,
                    COLOR_ABS_TOLERANCE,
                    RELATIVE_TOLERANCE,
                )
            {
                return false;
            }
        }
        self.fog
            .layers
            .iter()
            .zip(previous.fog.layers.iter())
            .all(|(now, old)| {
                if !now.density.is_finite() || !old.density.is_finite() {
                    return false;
                }
                let now_on = now.density > 0.;
                let old_on = old.density > 0.;
                if now_on != old_on {
                    return false;
                }
                if !now_on {
                    return true;
                }
                if !now.falloff.is_finite() || !old.falloff.is_finite() {
                    return false;
                }
                let height_delta = (now.height - old.height).abs();
                let max_falloff = now.falloff.max(old.falloff).max(0.);
                approx_f32(
                    now.density,
                    old.density,
                    DENSITY_ABS_TOLERANCE,
                    RELATIVE_TOLERANCE,
                ) && approx_f32(
                    now.falloff.max(0.),
                    old.falloff.max(0.),
                    FALLOFF_ABS_TOLERANCE,
                    RELATIVE_TOLERANCE,
                ) && approx_vec3(
                    now.albedo,
                    old.albedo,
                    COLOR_ABS_TOLERANCE,
                    RELATIVE_TOLERANCE,
                ) && height_delta.is_finite()
                    && height_delta <= options.max_translation
                    && height_delta * max_falloff <= HEIGHT_OPTICAL_TOLERANCE
            })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Ray {
    pub origin: Vec3,
    pub direction: Vec3,
    pub distance_scale: f32,
    pub sun_phase: f32,
}

impl Ray {
    pub fn new(frame: &Frame, inverse: Mat4, phase: PrecomputedPhase, ndc: Vec3) -> Self {
        let camera = &frame.camera;
        let p = inverse.project_point3(ndc);
        let offset = camera.right * p.x + camera.up * p.y;
        let (origin, direction) = if camera.orthographic {
            (camera.eye + offset, camera.forward)
        } else {
            (
                camera.eye,
                (offset - camera.forward * p.z).normalize_or(camera.forward),
            )
        };
        let mu = direction.dot(frame.sun.direction).clamp(-1., 1.);
        let mut eccentricity = 1.;
        let mut weight = 1.;
        let mut sun_phase = 0.;
        for _ in 0..frame.grid.multi_scatter_octaves.clamp(1, 4) {
            sun_phase += phase.scaled_eccentricity(eccentricity).evaluate_scalar(mu) * weight;
            weight *= frame.grid.multi_scatter_contribution;
            eccentricity *= frame.grid.multi_scatter_eccentricity;
        }
        Self {
            origin,
            direction,
            distance_scale: direction.dot(camera.forward).max(1e-4).recip(),
            sun_phase,
        }
    }
}

/// Additive extinction and density-weighted optical properties. Normalize only
/// once after overlapping layers, plumes and game-defined samples are combined.
#[derive(Clone, Copy, Debug, Default)]
pub struct Mixture {
    pub density: f32,
    pub scattering: Vec3,
    pub emission: Vec3,
    pub eccentricity: f32,
    pub sun_phase: f32,
    pub sun_depth: f32,
}

impl Mixture {
    pub fn add(&mut self, medium: Medium, mu: f32) {
        let d = medium.density;
        if d > 0. && d.is_finite() {
            let g = medium.phase_g.clamp(-0.95, 0.95);
            self.density += d;
            self.scattering += medium.albedo * d;
            self.emission += medium.emission * d;
            self.eccentricity += g * d;
            self.sun_phase += hg_phase_scalar(mu, g) * d;
        }
    }

    pub fn sample(&mut self, frame: &Frame, ray: Ray, sample: Sample, distance: f32, g: f32) {
        if frame.stages & STAGE_HEIGHT_FOG == 0 || distance < frame.fog.start_distance {
            return;
        }
        for layer in frame.fog.layers {
            if !layer.density.is_finite() || layer.density <= 0. {
                continue;
            }
            let rate = if layer.falloff.is_finite() {
                layer.falloff.max(0.)
            } else {
                0.
            };
            let d = layer.density
                * (-rate * (sample.position.y - layer.height))
                    .clamp(-80., 35.)
                    .exp();
            if !d.is_finite() || d <= 0. {
                continue;
            }
            self.density += d;
            self.scattering += layer.albedo * d;
            self.eccentricity += g * d;
            self.sun_phase += ray.sun_phase * d;
            // A homogeneous layer is bounded by the configured volume, not an
            // infinite, fully opaque column extending into space.
            self.sun_depth +=
                d / (rate * frame.sun.direction.y).max(frame.grid.max_distance.max(1.).recip());
        }
    }
}

/// Incident radiance and intensity-weighted mean path to local luminaires.
/// Area sources use the same projected-area approximation as the GPU froxels.
pub fn incident(lights: &[GpuLocalLight], sample: Sample, width: f32, g: f32) -> (Vec3, f32) {
    let mut energy = Vec3::ZERO;
    let mut weighted_distance = 0.;
    let bias_sq = (0.25 * width).max(0.25).powi(2);
    for light in lights {
        let [x, y, z, radius] = light.world_pos_radius;
        let delta = Vec3::new(x, y, z) - sample.position;
        let d2 = delta.length_squared();
        if d2 >= radius * radius || radius <= 0. {
            continue;
        }
        let distance = d2.max(1e-6).sqrt();
        let dir = delta / distance;
        let [r, green, b, window] = light.color_falloff;
        let [ax, ay, az, outer] = light.spot_dir_cos;
        let [decay, _, half_height, cone_scale] = light.attenuation;
        let cosine = -dir.dot(Vec3::new(ax, ay, az));
        let (power, shape) = if light.is_rect_area() {
            (2., 4. * decay * half_height * cosine.max(0.))
        } else if outer > -1.5 {
            (decay, ((cosine - outer) * cone_scale).clamp(0., 1.).powi(2))
        } else {
            (decay, 1.)
        };
        let attenuation =
            shape * distance_attenuation(d2.max(bias_sq), d2 / (radius * radius), power, window);
        if attenuation > 0. {
            let phase = hg_phase_scalar(sample.ray.dot(dir).clamp(-1., 1.), g.clamp(-0.85, 0.85));
            let rgb = Vec3::new(r, green, b) * (attenuation * phase);
            energy += rgb;
            weighted_distance += distance * rgb.element_sum();
        }
    }
    (energy, weighted_distance / energy.element_sum().max(1e-12))
}

pub struct Sampler {
    pub grid: Grid,
    pub rays: Vec<Ray>,
    pub lights: Vec<GpuLocalLight>,
    pub volumes: Vec<ExtractedFogVolume>,
    pub input: Vec<f16>,
}

impl Sampler {
    pub fn new(grid: Grid) -> Self {
        Self {
            grid,
            rays: Vec::with_capacity(grid.width * grid.height),
            lights: Vec::with_capacity(64),
            volumes: Vec::with_capacity(16),
            input: vec![f16::ZERO; INPUT_FIELDS * grid.cells()],
        }
    }

    pub fn fill(
        &mut self,
        frame: &Frame,
        lights: &[GpuLocalLight],
        volumes: &[ExtractedFogVolume],
        options: &NeuralLighting,
    ) {
        let grid = self.grid;
        let cam = frame.camera;
        let inverse = cam.projection.inverse();
        let phase = PrecomputedPhase::from_model(frame.fog.phase);
        self.rays.clear();
        for y in 0..grid.height {
            let ny = 1. - 2. * (y as f32 + 0.5) / grid.height as f32;
            for x in 0..grid.width {
                let nx = 2. * (x as f32 + 0.5) / grid.width as f32 - 1.;
                self.rays
                    .push(Ray::new(frame, inverse, phase, Vec3::new(nx, ny, 0.5)));
            }
        }
        let params = frame.grid.z_params();
        let cells = grid.cells();
        let mut near = 0.;
        for z in 0..grid.depth {
            let far = froxel_depth_from_slice(params, (z + 1) as f32);
            let depth = 0.5 * (near + far);
            let step = far - near;
            near = far;
            // Cull once per depth plane, not once per light per pixel.
            let reaches =
                |p: Vec3, radius: f32| ((p - cam.eye).dot(cam.forward) - depth).abs() <= radius;
            self.lights.clear();
            self.lights.extend(lights.iter().copied().filter(|light| {
                let [x, y, z, r] = light.world_pos_radius;
                reaches(Vec3::new(x, y, z), r)
            }));
            self.volumes.clear();
            self.volumes.extend(volumes.iter().copied().filter(|v| {
                v.volume.voxelize_into_froxels && reaches(v.center_world, v.bounding_radius)
            }));
            for (xy, &ray) in self.rays.iter().enumerate() {
                let distance = depth * ray.distance_scale;
                let position = ray.origin + distance * ray.direction;
                let sample = Sample {
                    position,
                    ray: ray.direction,
                    time: frame.time,
                };
                let mu = ray.direction.dot(frame.sun.direction).clamp(-1., 1.);
                let mut mix = Mixture::default();
                mix.sample(frame, ray, sample, distance, phase.g1);
                for v in &self.volumes {
                    let vol = &v.volume;
                    if distance < vol.start_distance
                        || position.distance_squared(v.center_world) > v.bounding_radius.powi(2)
                    {
                        continue;
                    }
                    let density = local_fog_density(vol, v.inv_world.transform_point3(position));
                    mix.add(
                        Medium {
                            density,
                            albedo: vol.albedo,
                            emission: vol.emissive,
                            phase_g: vol.phase_g,
                            ..Medium::default()
                        },
                        mu,
                    );
                }
                let custom = options
                    .field
                    .as_ref()
                    .map_or_else(Medium::default, |f| f(sample));
                mix.add(custom, mu);
                let index = z * self.rays.len() + xy;
                if !mix.density.is_finite() || mix.density <= MIN_MIX_DENSITY {
                    self.input[index] = f16::ZERO;
                    // Keep the other channels finite even for third-party graphs.
                    for offset in 1..INPUT_FIELDS {
                        self.input[index + offset * cells] = f16::ZERO;
                    }
                    continue;
                }
                let tau = mix.density * step * ray.distance_scale;
                self.input[index] = finite_f16(tau, 8.);
                let inv = mix.density.recip();
                let g = mix.eccentricity * inv;
                let g = if g.is_finite() {
                    g.clamp(-0.95, 0.95)
                } else {
                    0.
                };
                let sun = frame.sun;
                let ambient = sun
                    .ground
                    .lerp(sun.sky, (0.5 - 0.5 * ray.direction.y * g).clamp(0., 1.))
                    + 0.5 * frame.fog.inscatter_color
                    + custom.illumination;
                let (lamps, path) = incident(&self.lights, sample, step, g);
                let key = if distance >= frame.fog.sun_inscatter_start {
                    let visibility = if custom.sun_visibility.is_finite() {
                        custom.sun_visibility.clamp(0., 1.)
                    } else {
                        0.
                    };
                    sun.radiance
                        * (frame.fog.sun_inscatter_intensity * mix.sun_phase * inv * visibility)
                } else {
                    Vec3::ZERO
                };
                let mut rgb = |field: usize, value: Vec3| {
                    for (channel, v) in value.to_array().into_iter().enumerate() {
                        self.input[index + (field + channel) * cells] = finite_f16(v, 16_000.);
                    }
                };
                rgb(1, (mix.scattering * inv).min(Vec3::ONE));
                rgb(4, mix.emission * inv);
                rgb(7, ambient);
                rgb(10, lamps);
                rgb(14, key);
                self.input[index + 13 * cells] = finite_f16(path * mix.density, 8.);
                self.input[index + 17 * cells] = finite_f16(mix.sun_depth, 8.);
            }
        }
    }
}
