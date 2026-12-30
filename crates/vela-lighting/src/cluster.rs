//! Stage 6 — Forward+ 3D logarithmic froxel light grid and local point/spot lights.

use glam::{Affine3A, Vec3};

/// Scene component representing a dynamic point or spot light.
#[derive(Clone, Copy, Debug)]
pub struct LocalLight {
    /// Linear RGB luminous color / intensity.
    pub color: Vec3,
    /// Maximum influence radius in meters (smooth window reaches 0 at `radius`).
    pub radius: f32,
    /// Distance power: zero for constant intensity, two for inverse square.
    pub decay: f32,
    /// Optional custom cutoff window `(1 - d²/r²)^exponent`; zero uses `(1 - d⁴/r⁴)²`.
    pub falloff_exponent: f32,
    /// Optional explicit world-space spot emission axis; if `None`, uses node local `-Z`.
    pub spot_direction: Option<Vec3>,
    /// Cosine of outer spotlight cone half-angle (`-2.0` denotes omnidirectional point light).
    pub spot_cos_outer: f32,
    /// `1.0 / (cos_inner - cos_outer)` for smooth spot cone attenuation.
    pub spot_inv_cos_diff: f32,
    /// Enable local shadow casting when `local-shadows` is enabled (default `false`).
    pub cast_shadow: bool,
    /// Optional 0-based layer in the spotlight cookie 2D texture array (`spot-cookies` feature).
    /// The top of the picture is the local `+Y` of the node, also with a [`Self::spot_direction`].
    pub cookie_map: Option<u32>,
}

impl Default for LocalLight {
    fn default() -> Self {
        Self::point(Vec3::new(10.0, 8.0, 6.0), 12.0)
    }
}

impl LocalLight {
    /// Omnidirectional point light with physically-based inverse-square smooth cutoff.
    #[inline]
    pub fn point(color: Vec3, radius: f32) -> Self {
        Self {
            color,
            radius: radius.max(0.05),
            decay: 2.0,
            falloff_exponent: 0.0,
            spot_direction: None,
            spot_cos_outer: -2.0,
            spot_inv_cos_diff: 1.0,
            cast_shadow: false,
            cookie_map: None,
        }
    }

    /// Directional cone spotlight (`inner_angle` and `outer_angle` are half-angles in radians).
    #[inline]
    pub fn spot(color: Vec3, radius: f32, inner_angle: f32, outer_angle: f32) -> Self {
        let outer = outer_angle.clamp(0.02, std::f32::consts::FRAC_PI_2 - 0.01);
        let inner = inner_angle.clamp(0.0, outer - 0.005);
        let cos_outer = outer.cos();
        let cos_inner = inner.cos();
        Self {
            color,
            radius: radius.max(0.05),
            decay: 2.0,
            falloff_exponent: 0.0,
            spot_direction: None,
            spot_cos_outer: cos_outer,
            spot_inv_cos_diff: 1.0 / (cos_inner - cos_outer).max(1e-4),
            cast_shadow: false,
            cookie_map: None,
        }
    }

    pub fn with_direction(mut self, direction: Vec3) -> Self {
        self.spot_direction = direction.try_normalize();
        self
    }

    pub fn with_cookie_map(mut self, layer: u32) -> Self {
        self.cookie_map = Some(layer);
        self
    }

    #[inline]
    pub fn with_decay(mut self, decay: f32) -> Self {
        self.decay = decay.max(0.0);
        self
    }

    pub fn with_falloff_exponent(mut self, exponent: f32) -> Self {
        self.falloff_exponent = exponent.max(0.0);
        self
    }

    pub fn with_shadows(mut self, cast_shadow: bool) -> Self {
        self.cast_shadow = cast_shadow;
        self
    }

    pub fn is_spot(&self) -> bool {
        self.spot_cos_outer > -1.5
    }

    /// Pack into a 64-byte cache-line-aligned GPU light record.
    ///
    /// The view is accepted for compatibility. Only the column culler needs it;
    /// camera motion alone must not invalidate an otherwise identical upload.
    #[inline]
    pub fn pack_gpu(&self, world_pos: Vec3, world_dir: Vec3, _view: Affine3A) -> GpuLocalLight {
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
        let mut packed = GpuLocalLight {
            world_pos_radius: [world_pos.x, world_pos.y, world_pos.z, self.radius],
            color_falloff: [
                self.color.x,
                self.color.y,
                self.color.z,
                self.falloff_exponent,
            ],
            spot_dir_cos: [dir.x, dir.y, dir.z, self.spot_cos_outer],
            attenuation: [
                self.decay.max(0.0),
                0.0,
                self.cookie_map.map_or(0.0, |c| (c + 1) as f32),
                self.spot_inv_cos_diff,
            ],
        };
        packed.set_cookie_up(Vec3::Y, Vec3::Z);
        packed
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
    /// `xyz` = linear RGB intensity (or surface radiance for rect area), `w` = custom window exponent.
    pub color_falloff: [f32; 4],
    /// `xyz` = unit world emission axis, `w` = `cos(outer)` (`-2` = point, `-3` = rect area).
    pub spot_dir_cos: [f32; 4],
    /// Point/Spot: `x` = decay, `y` = shadow slot+1 bits, `z` = cookie layer+1 and, as its
    /// fraction, the turn of the cookie ([`Self::set_cookie_up`]), `w` = `1 / (cos_inner - cos_outer)`.
    /// Rect area (`spot_dir_cos.w < -2.5`): `x` = half_w, `y` = shadow slot+1 bits, `z` = half_h,
    /// `w` = octahedral-packed unit right axis bits.
    pub attenuation: [f32; 4],
}

/// Lossless 24-bit octahedral encoding stored as an exact integer in `f32`
/// (`0..=16_777_215`, immune to GPU flush-to-zero denormals and NaN bit patterns).
#[inline]
pub fn pack_oct_normal_f32(n: Vec3) -> f32 {
    let n = n.normalize_or(Vec3::X);
    let inv_l1 = (n.x.abs() + n.y.abs() + n.z.abs()).max(1e-7).recip();
    let mut ox = n.x * inv_l1;
    let mut oy = n.y * inv_l1;
    if n.z < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sy = if oy >= 0.0 { 1.0 } else { -1.0 };
        let nx = (1.0 - oy.abs()) * sx;
        let ny = (1.0 - ox.abs()) * sy;
        ox = nx;
        oy = ny;
    }
    // Round both nonnegative 12-bit coordinates half-up. Doubling the
    // scale is exact; bit zero after truncation is the rounding bit.
    let [qx, qy] = [ox, oy].map(|v| {
        let twice = ((v * 0.5 + 0.5).clamp(0., 1.) * (2. * 4095.)) as u32;
        (twice + 1) >> 1
    });
    ((qx << 12) | qy) as f32
}

impl GpuLocalLight {
    /// Pack a one-sided rectangular area light into the 64-byte local light record.
    #[inline]
    pub fn pack_rect_area(
        world_pos: Vec3,
        emit_dir: Vec3,
        right_axis: Vec3,
        radiance: Vec3,
        half_w: f32,
        half_h: f32,
        radius: f32,
    ) -> Self {
        let dir = emit_dir.normalize_or(Vec3::NEG_Y);
        let right = (right_axis - dir * right_axis.dot(dir))
            .try_normalize()
            .unwrap_or_else(|| {
                let axis = if dir.y.abs() < 0.99 { Vec3::Y } else { Vec3::Z };
                dir.cross(axis).normalize_or(Vec3::X)
            });
        Self {
            world_pos_radius: [world_pos.x, world_pos.y, world_pos.z, radius.max(0.05)],
            color_falloff: [radiance.x, radiance.y, radiance.z, 0.0],
            spot_dir_cos: [dir.x, dir.y, dir.z, -3.0],
            attenuation: [
                half_w.max(5e-4),
                0.0,
                half_h.max(5e-4),
                pack_oct_normal_f32(right),
            ],
        }
    }

    #[inline]
    pub fn is_rect_area(&self) -> bool {
        self.spot_dir_cos[3] < -2.5
    }

    /// Turn the cookie of a spot light about its axis until `up` points to the top of the picture,
    /// or `spare` where the light shines along `up`. [`LocalLight::pack_gpu`] uses the world's
    /// `+Y` and `+Z`. Does nothing without a cookie.
    pub fn set_cookie_up(&mut self, up: Vec3, spare: Vec3) {
        let [x, y, z, cos_outer] = self.spot_dir_cos;
        let layer = self.attenuation[2].trunc();
        if layer < 1.0 || cos_outer < -1.5 {
            return;
        }
        let dir = Vec3::new(x, y, z);
        let side = dir.cross(up.normalize_or(Vec3::Y));
        let side = if side.length_squared() > 1e-6 {
            side
        } else {
            dir.cross(spare)
        };
        // The basis of `spot_cookie_axes` in `local_lights.glsl`.
        let sign = if z > -1e-30 { 1.0 } else { -1.0 };
        let a = -1.0 / (sign + z);
        let b = x * y * a;
        let across = Vec3::new(1.0 + sign * x * x * a, sign * b, -sign * x);
        let along = Vec3::new(b, sign + y * y * a, -y);
        let turn = side.dot(along).atan2(side.dot(across)) / std::f32::consts::TAU;
        let packed = layer + turn.rem_euclid(1.0);
        // A turn just below one may round up to the next layer.
        self.attenuation[2] = if packed < layer + 1.0 { packed } else { layer };
    }

    /// Encode optional 0-based local shadow slot index as an exact `f32` integer
    /// (`0.0` = unshadowed, `1.0..=16.0` = `slot + 1`).
    #[inline]
    pub fn set_shadow_slot(&mut self, slot: Option<u32>) {
        self.attenuation[1] = slot.map_or(0.0, |s| (s + 1) as f32);
    }

    /// Take six slots from `first` on, one per face of a cube, instead of a single map.
    #[inline]
    pub fn set_shadow_cube(&mut self, first: u32) {
        self.attenuation[1] = (first + 1) as f32 + SHADOW_CUBE;
    }

    /// The shadow slot, or the first of six.
    #[inline]
    pub fn shadow_slot(&self) -> Option<u32> {
        let v = self.attenuation[1] % SHADOW_CUBE;
        if v >= 0.5 {
            Some((v + 0.5) as u32 - 1)
        } else {
            None
        }
    }
}

/// Added to the slot of a light whose shadow is six faces. More than [`MAX_LOCAL_SHADOWS`]; the
/// same number is in `local_shadow_slot.glsl`.
pub const SHADOW_CUBE: f32 = 64.0;

/// Maximum simultaneous local shadow slots (`Depth32Float` 2D array with static/movable layers).
pub const MAX_LOCAL_SHADOWS: usize = 32;

/// Optional budgeted local shadow maps for spot, rectangular area, and point lights.
#[cfg(feature = "local-shadows")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalShadowConfig {
    /// Active shadow slot budget (`0` disables local shadow allocation and passes; max `32`).
    pub budget: u32,
    /// Square depth map resolution per slot (`64..=2048`).
    pub resolution: u32,
    /// Step towards the light, in shadow texels at the receiver, larger on a slope. Together with
    /// `normal_bias` it has to reach the filter radius of 2 texels. More detaches shadows from
    /// what casts them, less draws stripes on lit surfaces.
    pub depth_bias_texels: f32,
    /// World-space normal offset multiplier scaled by receiver texel width.
    pub normal_bias: f32,
    /// Score multiplier (`>= 1.0`) favoring lights that already hold a cached shadow slot.
    pub retention_hysteresis: f32,
    /// Virtual back-offset frustum field of view in degrees for `RectAreaLight` shadows (`60..=165`).
    pub rect_fov_degrees: f32,
    /// Near plane as a fraction of light influence radius before clamping to `min_near..=max_near`.
    pub near_fraction: f32,
    /// Minimum local shadow frustum near plane in meters.
    pub min_near: f32,
    /// Maximum local shadow frustum near plane in meters.
    pub max_near: f32,
    /// Render-layer bitmask of meshes allowed to cast local shadows (default `u32::MAX`).
    /// Exclude first-person viewmodel layers here so animated viewmodels do not invalidate world caches.
    pub shadow_layers: u32,
    /// LOD selection error multiplier in shadow texels (`0.0` forces LOD 0; default `1.5`).
    pub lod_texels: f32,
}

#[cfg(feature = "local-shadows")]
impl Default for LocalShadowConfig {
    fn default() -> Self {
        Self {
            budget: 8,
            resolution: 512,
            depth_bias_texels: 0.5,
            normal_bias: 1.5,
            retention_hysteresis: 1.15,
            rect_fov_degrees: 130.0,
            near_fraction: 0.005,
            min_near: 0.05,
            max_near: 0.25,
            shadow_layers: u32::MAX,
            lod_texels: 1.5,
        }
    }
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
        self.z_params_for_camera(0.0, camera_far)
    }

    /// Map camera near to slice zero and the configured range to the last edge.
    /// A steeper curve than log(depth / near) would waste slices before near
    /// and lose precision to cancellation in `depth * B + O`.
    pub fn z_params_for_camera(&self, camera_near: f32, camera_far: f32) -> Vec3 {
        let near = camera_near.max(0.0);
        let far = self.max_distance.min(camera_far).max(near + 1e-4);
        let n = self.z_slices.clamp(1, 64);
        let min_scale = if near > 0.0 {
            n as f32 / (far / near).log2()
        } else {
            0.0
        };
        let mut params = compute_z_params(n, self.log_z_scale.max(min_scale), far - near);
        params.y = 1.0 - near * params.x;
        params
    }
}

/// Analytical logarithmic Z-slicing parameters `(B, O, S)` matching:
/// `slice = floor(log2(depth * B + O) * S)` and `depth = (2^(slice / S) - O) / B`.
#[inline]
pub fn compute_z_params(z_slices: u32, log_z_scale: f32, max_distance: f32) -> Vec3 {
    let n = z_slices.max(1) as f64;
    // Without a camera near plane, limit the dynamic range to 14 stops.
    let min_s = n / 14.0;
    let s = f64::from(log_z_scale).max(0.25).max(min_s);
    let o = 1.0_f64;
    let b = ((n / s).exp2() - o) / f64::from(max_distance.max(1e-4));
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

/// Finite source guard in distance-power space, matching the GLSL lighting paths.
#[inline]
pub fn distance_attenuation(
    distance_sq: f32,
    ratio_sq: f32,
    decay: f32,
    window_exponent: f32,
) -> f32 {
    let win = if window_exponent > 0.0 {
        (1.0 - ratio_sq).clamp(0.0, 1.0).powf(window_exponent)
    } else {
        let w = (1.0 - ratio_sq * ratio_sq).clamp(0.0, 1.0);
        w * w
    };
    let power = if decay == 2.0 {
        distance_sq
    } else {
        distance_sq.max(1e-12).powf(0.5 * decay.max(0.0))
    };
    win / power.max(0.01)
}

/// Distance, range window and spotlight cone attenuation.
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
    let mut atten = distance_attenuation(dist_sq, ratio_sq, light.decay, light.falloff_exponent);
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
