//! Stage 6 — Forward+ 3D logarithmic froxel light grid and local point/spot lights.

use glam::{Affine3A, Vec3};

/// Scene component representing a dynamic point or spot light.
#[derive(Clone, Copy, Debug)]
pub struct LocalLight {
    /// Linear RGB luminous color / intensity.
    pub color: Vec3,
    /// Maximum influence radius in meters (smooth window reaches 0 at `radius`).
    pub radius: f32,
    /// `0.0` = damped non-singular inverse-square `win^2 / (d^2 + 1)`; `> 0.0` = radial exponent falloff.
    pub falloff_exponent: f32,
    /// Optional explicit world-space spot emission axis; if `None`, uses node local `-Z`.
    pub spot_direction: Option<Vec3>,
    /// Cosine of outer spotlight cone half-angle (`-2.0` denotes omnidirectional point light).
    pub spot_cos_outer: f32,
    /// `1.0 / (cos_inner - cos_outer)` for smooth spot cone attenuation.
    pub spot_inv_cos_diff: f32,
}

impl Default for LocalLight {
    fn default() -> Self {
        Self::point(Vec3::new(10.0, 8.0, 6.0), 12.0)
    }
}

impl LocalLight {
    /// Omnidirectional point light with physically-based inverse-square smooth cutoff.
    pub fn point(color: Vec3, radius: f32) -> Self {
        Self {
            color,
            radius: radius.max(0.05),
            falloff_exponent: 0.0,
            spot_direction: None,
            spot_cos_outer: -2.0,
            spot_inv_cos_diff: 1.0,
        }
    }

    /// Directional cone spotlight (`inner_angle` and `outer_angle` are half-angles in radians).
    pub fn spot(color: Vec3, radius: f32, inner_angle: f32, outer_angle: f32) -> Self {
        let outer = outer_angle.clamp(0.02, std::f32::consts::FRAC_PI_2 - 0.01);
        let inner = inner_angle.clamp(0.0, outer - 0.005);
        let cos_outer = outer.cos();
        let cos_inner = inner.cos();
        Self {
            color,
            radius: radius.max(0.05),
            falloff_exponent: 0.0,
            spot_direction: None,
            spot_cos_outer: cos_outer,
            spot_inv_cos_diff: 1.0 / (cos_inner - cos_outer).max(1e-4),
        }
    }

    pub fn with_direction(mut self, direction: Vec3) -> Self {
        self.spot_direction = direction.try_normalize();
        self
    }

    pub fn with_falloff_exponent(mut self, exponent: f32) -> Self {
        self.falloff_exponent = exponent.max(0.0);
        self
    }

    pub fn is_spot(&self) -> bool {
        self.spot_cos_outer > -1.5
    }

    /// Pack into a 64-byte cache-line-aligned GPU light record.
    ///
    /// View position is stored in positive-depth camera space `(vx, vy, -vz)` so
    /// froxel depth bounds and cone culling operate directly on positive depths.
    pub fn pack_gpu(&self, world_pos: Vec3, world_dir: Vec3, view: Affine3A) -> GpuLocalLight {
        let vp = view.transform_point3(world_pos);
        let dir = if self.is_spot() {
            let raw = self.spot_direction.unwrap_or(world_dir);
            let len2 = raw.length_squared();
            if (len2 - 1.0).abs() <= 1e-4 {
                raw
            } else if len2 > 1e-12 {
                raw * len2.sqrt().recip()
            } else {
                Vec3::NEG_Y
            }
        } else {
            Vec3::NEG_Y
        };
        GpuLocalLight {
            world_pos_radius: [world_pos.x, world_pos.y, world_pos.z, self.radius],
            color_falloff: [
                self.color.x,
                self.color.y,
                self.color.z,
                self.falloff_exponent,
            ],
            spot_dir_cos: [dir.x, dir.y, dir.z, self.spot_cos_outer],
            view_pos_inv_cos: [vp.x, vp.y, -vp.z, self.spot_inv_cos_diff],
        }
    }
}

/// 64-byte GPU local light record (1 cache line per storage element) shared by
/// `light_grid.glsl` and `forward_lit.glsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct GpuLocalLight {
    /// `xyz` = world position, `w` = influence radius (meters).
    pub world_pos_radius: [f32; 4],
    /// `xyz` = linear RGB intensity, `w` = falloff exponent (`0` = smooth inverse-square).
    pub color_falloff: [f32; 4],
    /// `xyz` = unit world emission axis, `w` = `cos(outer_half_angle)` (`-2` = point light).
    pub spot_dir_cos: [f32; 4],
    /// `xyz` = positive-Z view position `(vx, vy, -vz)`, `w` = `1 / (cos_inner - cos_outer)`.
    pub view_pos_inv_cos: [f32; 4],
}

/// Configuration for the 3D logarithmic froxel light culling grid.
#[derive(Clone, Copy, Debug)]
pub struct LightGridConfig {
    pub enabled: bool,
    /// Log2 screen tile size in pixels (`5` = 32x32 px tiles, `6` = 64x64 px tiles).
    pub pixel_size_shift: u32,
    pub z_slices: u32,
    /// Logarithmic Z-slice distribution scale (`4.0` = depth doubles every 4 slices).
    pub log_z_scale: f32,
    pub max_distance: f32,
    pub max_lights_per_cell: u32,
    pub max_culled_entries: u32,
}

impl Default for LightGridConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            pixel_size_shift: 5,
            z_slices: 32,
            log_z_scale: 4.0,
            max_distance: 800.0,
            max_lights_per_cell: 128,
            max_culled_entries: 1_048_576,
        }
    }
}

impl LightGridConfig {
    /// Grid dimensions `(tiles_x, tiles_y, z_slices)` for a viewport.
    #[inline]
    pub fn grid_dims(&self, width: u32, height: u32) -> [u32; 3] {
        let shift = self.pixel_size_shift.clamp(4, 6);
        let tile = 1u32 << shift;
        [
            width.max(1).div_ceil(tile),
            height.max(1).div_ceil(tile),
            self.z_slices.clamp(1, 64),
        ]
    }

    #[inline]
    pub fn total_cells(&self, width: u32, height: u32) -> u32 {
        let [x, y, z] = self.grid_dims(width, height);
        x.saturating_mul(y).saturating_mul(z)
    }

    #[inline]
    pub fn z_params(&self, camera_far: f32) -> Vec3 {
        let max_d = self.max_distance.min(camera_far).max(1.0);
        compute_z_params(self.z_slices.clamp(1, 64), self.log_z_scale, max_d)
    }
}

/// Analytical logarithmic Z-slicing parameters `(B, O, S)` matching:
/// `slice = floor(log2(depth * B + O) * S)` and `depth = (2^(slice / S) - O) / B`.
#[inline]
pub fn compute_z_params(z_slices: u32, log_z_scale: f32, max_distance: f32) -> Vec3 {
    let n = z_slices.max(1) as f64;
    let min_s = n / 80.0;
    let s = f64::from(log_z_scale).max(0.25).max(min_s);
    let o = 1.0_f64;
    let b = ((n / s).exp2() - o) / f64::from(max_distance.max(1.0));
    Vec3::new(b as f32, o as f32, s as f32)
}

/// Map a positive view depth into `[0, z_slices - 1]`.
#[inline]
pub fn z_slice_from_depth(z_params: Vec3, depth: f32, z_slices: u32) -> u32 {
    let arg = (depth.max(0.0) * z_params.x + z_params.y).max(1.0);
    let slice = (arg.log2() * z_params.z).max(0.0) as u32;
    slice.min(z_slices.saturating_sub(1))
}

/// Inverse of [`z_slice_from_depth`]: positive view depth of slice boundary `slice`.
#[inline]
pub fn depth_from_z_slice(z_params: Vec3, slice: f32) -> f32 {
    ((slice / z_params.z.max(1e-4)).exp2() - z_params.y) / z_params.x.max(1e-7)
}

/// Smooth inverse-square + spotlight cone attenuation for CPU reference and tests.
#[inline]
pub fn evaluate_local_attenuation(
    light: &LocalLight,
    light_pos: Vec3,
    light_dir: Vec3,
    world_pos: Vec3,
) -> (Vec3, f32) {
    let to_light = light_pos - world_pos;
    let dist_sq = to_light.length_squared();
    let r2 = light.radius * light.radius;
    if dist_sq >= r2 || dist_sq <= 1e-10 {
        return (Vec3::Y, 0.0);
    }
    let inv_dist = dist_sq.sqrt().recip();
    let l = to_light * inv_dist;
    let ratio_sq = dist_sq / r2;
    let mut atten = if light.falloff_exponent <= 0.0 {
        let win = (1.0 - ratio_sq * ratio_sq).clamp(0.0, 1.0);
        (win * win) / (dist_sq + 1.0)
    } else {
        (1.0 - ratio_sq)
            .clamp(0.0, 1.0)
            .powf(light.falloff_exponent)
    };
    if light.is_spot() {
        let dir = light
            .spot_direction
            .unwrap_or(light_dir)
            .try_normalize()
            .unwrap_or(Vec3::NEG_Y);
        let cone = ((l.dot(-dir) - light.spot_cos_outer) * light.spot_inv_cos_diff).clamp(0.0, 1.0);
        atten *= cone * cone;
    }
    (l, atten)
}
