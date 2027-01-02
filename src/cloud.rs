//! Compact 32-byte analytical sphere & quantum-orbital cloud primitives,
//! `Arc`-shared instanced `SphereCloud` templates, stochastic prefix LOD,
//! SIMD frustum culling, and cancellation-free analytical ray intersection.
use crate::{
    geometry::{Bounds, Material, round_up},
    view::Instance,
};
use glam::{Affine3A, DVec3, Mat3A, Quat, Vec2, Vec3, Vec4};
use std::{f32::consts::TAU, sync::Arc};

/// Real Cartesian spherical-harmonic orbital lobe or 3D quantum volume shell.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Orbital {
    #[default]
    None = 0,
    S1 = 1,
    Px2 = 2,
    Py2 = 3,
    Pz2 = 4,
    Dz2 = 5,
    Dxz = 6,
    Dyz = 7,
    Dx2y2 = 8,
    Dxy = 9,
    Volume = 15,
}
impl Orbital {
    pub fn from_u32(v: u32) -> Self {
        match v & 0xF {
            1 => Self::S1,
            2 => Self::Px2,
            3 => Self::Py2,
            4 => Self::Pz2,
            5 => Self::Dz2,
            6 => Self::Dxz,
            7 => Self::Dyz,
            8 => Self::Dx2y2,
            9 => Self::Dxy,
            15 => Self::Volume,
            _ => Self::None,
        }
    }
    /// Trig-free Cartesian real spherical harmonic (Sloan polynomial basis).
    #[inline]
    pub fn harmonic(self, u: Vec3) -> f32 {
        match self {
            Self::None | Self::S1 | Self::Volume => 1.0,
            Self::Px2 => 1.732_050_8 * u.x,
            Self::Py2 => 1.732_050_8 * u.y,
            Self::Pz2 => 1.732_050_8 * u.z,
            Self::Dz2 => 0.968 * (3.0 * u.z * u.z - 1.0),
            Self::Dxz => 2.236 * u.x * u.z,
            Self::Dyz => 2.236 * u.y * u.z,
            Self::Dx2y2 => 1.118 * (u.x * u.x - u.y * u.y),
            Self::Dxy => 2.236 * u.x * u.y,
        }
    }
}

pub use crate::simd::{f16_to_f32, f32_to_f16, pack2x16f, unpack2x16f};

/// Deterministic PCG32 per-particle hash in `[0, 1)` matching `cloud_common.glsl`.
#[inline]
pub fn subpixel_hash(inst_idx: u32, sphere_idx: u32) -> f32 {
    let mut state = inst_idx
        .wrapping_mul(747_796_405)
        .wrapping_add(sphere_idx.wrapping_mul(2_891_336_453))
        .wrapping_add(277_803_737);
    let shift = (state >> 28).wrapping_add(4);
    state = ((state >> shift) ^ state).wrapping_mul(277_803_737);
    state = (state >> 22) ^ state;
    (state & 0x00FF_FFFF) as f32 * (1.0 / 16_777_216.0)
}

#[inline]
pub fn pack4x8unorm(v: [f32; 4]) -> u32 {
    let b = v.map(|c| (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u32);
    b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24)
}

#[inline]
pub fn unpack4x8unorm(v: u32) -> [f32; 4] {
    [
        (v & 0xFF) as f32 * (1.0 / 255.0),
        ((v >> 8) & 0xFF) as f32 * (1.0 / 255.0),
        ((v >> 16) & 0xFF) as f32 * (1.0 / 255.0),
        ((v >> 24) & 0xFF) as f32 * (1.0 / 255.0),
    ]
}

/// 32-byte analytical sphere + optional quantum orbital shell, direct GPU layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct CloudSphere {
    pub center: [f32; 3],
    pub radius: f32,
    /// `unpack4x8unorm`: linear RGB albedo and roughness `[0.08..1.0]`.
    pub albedo_roughness: u32,
    /// `unpack2x16float`: HDR emission R and G.
    pub emission_rg: u32,
    /// `unpack2x16float`: HDR emission B and metallic `[0.0..1.0]`.
    pub emission_b_metallic: u32,
    /// `[0..8]` extent ratio `(1 + u8/16)`, `[8..16]` peak opacity, `[16..20]` `Orbital`, `[20..32]` phase.
    pub orbital: u32,
}
/// Compatibility alias for [`CloudSphere`].
pub type Sphere = CloudSphere;
impl CloudSphere {
    pub fn new(center: Vec3, radius: f32, material: impl Into<Material>) -> Self {
        let m = material.into();
        Self {
            center: center.to_array(),
            radius: radius.max(0.0),
            albedo_roughness: pack4x8unorm([
                m.color.x,
                m.color.y,
                m.color.z,
                m.roughness.clamp(0.08, 1.0),
            ]),
            emission_rg: pack2x16f(m.emissive.x.max(0.0), m.emissive.y.max(0.0)),
            emission_b_metallic: pack2x16f(m.emissive.z.max(0.0), m.metalness.clamp(0.0, 1.0)),
            orbital: 0,
        }
    }
    /// Attach a closed-form Gaussian-Type Orbital (GTO) shell around this sphere.
    /// `extent_ratio` is `outer_radius / radius` in `[1.0..16.9375]`.
    pub fn with_orbital(
        mut self,
        orbital: Orbital,
        extent_ratio: f32,
        opacity: f32,
        phase: f32,
    ) -> Self {
        let ratio_u8 = (((extent_ratio - 1.0).max(0.0) * 16.0) + 0.5).clamp(0.0, 255.0) as u32;
        let op_u8 = (opacity.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
        let kind = (orbital as u32) & 0xF;
        let p_norm = phase.rem_euclid(TAU) / TAU;
        let phase_12 = ((p_norm * 4096.0) as u32) & 0xFFF;
        self.orbital = ratio_u8 | (op_u8 << 8) | (kind << 16) | (phase_12 << 20);
        self
    }
    /// Pure volumetric quantum orbital container (`radius = 0` solid core, `outer_radius = half_extent`).
    pub fn volume(center: Vec3, radius: f32, opacity: f32, phase: f32) -> Self {
        let mut s = Self::new(center, radius, Material::default());
        let op_u8 = (opacity.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
        let phase_12 = ((phase.rem_euclid(TAU) / TAU * 4096.0) as u32) & 0xFFF;
        s.radius = -radius.abs();
        s.orbital = (op_u8 << 8) | ((Orbital::Volume as u32) << 16) | (phase_12 << 20);
        s
    }
    #[inline]
    pub fn center_vec(&self) -> Vec3 {
        Vec3::from_array(self.center)
    }
    #[inline]
    pub fn core_radius(&self) -> f32 {
        self.radius.max(0.0)
    }
    #[inline]
    pub fn outer_radius(&self) -> f32 {
        if self.radius < 0.0 {
            return -self.radius;
        }
        let op = (self.orbital >> 8) & 0xFF;
        if op == 0 {
            return self.radius;
        }
        let ratio = 1.0 + (self.orbital & 0xFF) as f32 * (1.0 / 16.0);
        self.radius * ratio
    }
    #[inline]
    pub fn decode_orbital(&self) -> (Orbital, f32, f32, f32) {
        let kind = Orbital::from_u32(self.orbital >> 16);
        let ratio = 1.0 + (self.orbital & 0xFF) as f32 * (1.0 / 16.0);
        let opacity = ((self.orbital >> 8) & 0xFF) as f32 * (1.0 / 255.0);
        let phase = (self.orbital >> 20) as f32 * (TAU / 4096.0);
        (kind, ratio, opacity, phase)
    }
    #[inline]
    pub fn material(&self) -> Material {
        let [r, g, b, rough] = unpack4x8unorm(self.albedo_roughness);
        let [er, eg] = unpack2x16f(self.emission_rg);
        let [eb, metal] = unpack2x16f(self.emission_b_metallic);
        Material {
            color: Vec3::new(r, g, b),
            roughness: rough.clamp(0.08, 1.0),
            metalness: metal.clamp(0.0, 1.0),
            emissive: Vec3::new(er, eg, eb),
        }
    }
    #[inline]
    pub fn as_instance(&self) -> Instance {
        let m = self.material();
        Instance {
            rows: [[0.0; 4]; 3],
            color_metallic: [m.color.x, m.color.y, m.color.z, m.metalness],
            emission_roughness: [m.emissive.x, m.emissive.y, m.emissive.z, m.roughness],
        }
    }
    #[inline]
    pub fn transformed(&self, world: Affine3A, scale: f32) -> Self {
        let p = world.transform_point3(self.center_vec());
        Self {
            center: p.to_array(),
            radius: self.radius * scale,
            ..*self
        }
    }
}

/// Compact 32-byte rigid similarity transform for an instanced `SphereCloud`.
/// `pos_scale = [tx, ty, tz, signed_scale]` (negative `signed_scale` mirrors local Z),
/// `rotation = unit quaternion [x, y, z, w]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct CloudInstance {
    pub pos_scale: [f32; 4],
    pub rotation: [f32; 4],
}
impl Default for CloudInstance {
    fn default() -> Self {
        Self {
            pos_scale: [0.0, 0.0, 0.0, 1.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
        }
    }
}
impl CloudInstance {
    pub fn from_affine(world: Affine3A) -> Self {
        let m = world.matrix3;
        let sx = m.x_axis.length();
        let sy = m.y_axis.length();
        let sz = m.z_axis.length();
        let abs_scale = ((sx + sy + sz) * (1.0 / 3.0)).max(1e-7);
        let x = if sx > 1e-7 {
            m.x_axis / sx
        } else {
            glam::Vec3A::X
        };
        let y = if sy > 1e-7 {
            m.y_axis / sy
        } else {
            glam::Vec3A::Y
        };
        let mut z = if sz > 1e-7 {
            m.z_axis / sz
        } else {
            glam::Vec3A::Z
        };
        let mirrored = x.cross(y).dot(z) < 0.0;
        if mirrored {
            z = -z;
        }
        let q = Quat::from_mat3a(&Mat3A::from_cols(x, y, z)).normalize();
        let signed_scale = if mirrored { -abs_scale } else { abs_scale };
        Self {
            pos_scale: [
                world.translation.x,
                world.translation.y,
                world.translation.z,
                signed_scale,
            ],
            rotation: q.to_array(),
        }
    }
    #[inline]
    pub fn position(&self) -> Vec3 {
        Vec3::new(self.pos_scale[0], self.pos_scale[1], self.pos_scale[2])
    }
    #[inline]
    pub fn scale(&self) -> f32 {
        self.pos_scale[3]
    }
    #[inline]
    pub fn abs_scale(&self) -> f32 {
        self.pos_scale[3].abs()
    }
    #[inline]
    pub fn quat(&self) -> Quat {
        Quat::from_array(self.rotation)
    }
    #[inline]
    pub fn transform_point(&self, p: Vec3) -> Vec3 {
        let s = self.scale();
        let local = if s < 0.0 {
            Vec3::new(p.x, p.y, -p.z) * (-s)
        } else {
            p * s
        };
        self.quat().mul_vec3(local) + self.position()
    }
    /// Transform a world-space ray `(origin, dir)` into the cloud's local frame,
    /// preserving exact parametric ray hit distance `t`.
    #[inline]
    pub fn inverse_ray(&self, origin: Vec3, dir: Vec3) -> (Vec3, Vec3) {
        let inv_q = self.quat().conjugate();
        let s = self.scale();
        let inv_abs = 1.0 / s.abs().max(1e-7);
        let mut o = inv_q.mul_vec3(origin - self.position()) * inv_abs;
        let mut d = inv_q.mul_vec3(dir) * inv_abs;
        if s < 0.0 {
            o.z = -o.z;
            d.z = -d.z;
        }
        (o, d)
    }
}

/// Maximum shell enlargement at the minimum sample count in `cloud_compute.glsl`.
#[inline]
pub fn shell_boost(shell: usize) -> f32 {
    match shell {
        0..=12 => 1.0,
        13..=74 => (shell as f32 / 12.0).sqrt(),
        _ => 2.5,
    }
}

/// Shared, immutable sphere-cloud template payload held behind `Arc<CloudData>`.
/// Multiple scene `Object`s can reference the same `CloudData` at zero duplication cost.
#[derive(Clone, Debug)]
pub struct CloudData {
    pub spheres: Vec<Sphere>,
    pub bounds: Bounds,
    /// Tight bounding sphere radius around `bounds.center`.
    pub radius: f32,
    /// Number of leading spheres protected from stochastic shell decimation (e.g. nucleus).
    pub pinned_prefix: u32,
    /// Stochastic prefix LOD density (`0.0` disables decimation; `0.4..0.8` recommended for clouds).
    pub lod_density: f32,
}
impl Default for CloudData {
    fn default() -> Self {
        Self {
            spheres: Vec::new(),
            bounds: Bounds {
                center: Vec3::ZERO,
                half_size: Vec3::ZERO,
            },
            radius: 0.0,
            pinned_prefix: 0,
            lod_density: 0.0,
        }
    }
}
impl CloudData {
    pub fn new(spheres: Vec<Sphere>) -> Self {
        let mut data = Self {
            spheres,
            ..Self::default()
        };
        data.recompute_bounds();
        data
    }
    /// Configure stochastic prefix LOD.
    ///
    /// Spheres at indices `pinned_prefix..` should be stored in uniformly randomized
    /// order so any contiguous prefix forms an unbiased subsample of the cloud.
    pub fn with_lod(mut self, pinned_prefix: u32, lod_density: f32) -> Self {
        self.pinned_prefix = pinned_prefix.min(self.spheres.len() as u32);
        self.lod_density = lod_density.max(0.0);
        self.recompute_bounds();
        self
    }
    /// The radius also determines the projected size used for LOD, so do not round up to
    /// the next size class: that can select the entire pinned prefix instead of 16 spheres.
    #[inline]
    pub fn max_shell_boost(&self) -> f32 {
        if self.lod_density <= 0.0 {
            return 1.0;
        }
        shell_boost(
            self.spheres
                .len()
                .saturating_sub(self.pinned_prefix as usize),
        )
    }
    /// Grow the bounds to hold a sphere. They stay as they are if they do already.
    #[inline]
    pub fn hold(&mut self, center: Vec3, reach: f32) {
        // In f64: far from the origin corners in f32 lose a part of the reach.
        let (c, r) = (center.as_dvec3(), DVec3::splat(f64::from(reach)));
        let old = self.bounds.center.as_dvec3();
        let half = self.bounds.half_size.as_dvec3();
        if ((c - old).abs() + r).cmpgt(half).any() {
            let (lo, hi) = ((old - half).min(c - r), (old + half).max(c + r));
            let center = ((lo + hi) * 0.5).as_vec3();
            let middle = center.as_dvec3();
            // `f64::max` takes the number of the two, where a sphere at infinity makes the other NaN.
            let half = |i: usize| round_up((hi[i] - middle[i]).max(middle[i] - lo[i]));
            self.radius += (center - self.bounds.center).length();
            self.bounds = Bounds {
                center,
                half_size: std::array::from_fn(half).into(),
            };
        }
        let away = (center - self.bounds.center).length() + reach;
        self.radius = self.radius.max(away);
    }
    pub fn recompute_bounds(&mut self) -> Bounds {
        if self.spheres.is_empty() {
            self.bounds = Bounds {
                center: Vec3::ZERO,
                half_size: Vec3::ZERO,
            };
            self.radius = 0.0;
            return self.bounds;
        }
        let pin = (self.pinned_prefix as usize).min(self.spheres.len());
        let max_shell_boost = self.max_shell_boost();
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for (i, s) in self.spheres.iter().enumerate() {
            let c = s.center_vec();
            let boost = if i < pin { 1.0 } else { max_shell_boost };
            let r = Vec3::splat(s.outer_radius() * boost);
            lo = lo.min(c - r);
            hi = hi.max(c + r);
        }
        let center = (lo + hi) * 0.5;
        let mut radius = 0.0f32;
        // From the rounded centre: far from the origin half of the extent is too small.
        let mut reach = [0.0f64; 3];
        for (i, s) in self.spheres.iter().enumerate() {
            let boost = if i < pin { 1.0 } else { max_shell_boost };
            let (c, r) = (s.center_vec(), s.outer_radius() * boost);
            radius = radius.max((c - center).length() + r);
            for (axis, reach) in reach.iter_mut().enumerate() {
                let away = (f64::from(c[axis]) - f64::from(center[axis])).abs();
                *reach = reach.max(away + f64::from(r));
            }
        }
        self.bounds = Bounds {
            center,
            half_size: reach.map(round_up).into(),
        };
        self.radius = radius;
        self.bounds
    }
}

/// Composable scene component referencing an `Arc`-shared `CloudData` template.
#[derive(Clone, Debug)]
pub struct SphereCloud {
    pub data: Arc<CloudData>,
    pub layers: u32,
}
impl Default for SphereCloud {
    fn default() -> Self {
        Self::new()
    }
}
impl SphereCloud {
    pub fn new() -> Self {
        Self {
            data: Arc::new(CloudData::default()),
            layers: u32::MAX,
        }
    }
    pub fn from_data(data: Arc<CloudData>) -> Self {
        Self {
            data,
            layers: u32::MAX,
        }
    }
    pub fn from_spheres(spheres: Vec<Sphere>) -> Self {
        Self::from_data(Arc::new(CloudData::new(spheres)))
    }
    /// Configure stochastic prefix LOD (spheres at `pinned_prefix..` should be uniformly randomized).
    pub fn with_lod(mut self, pinned_prefix: u32, lod_density: f32) -> Self {
        let d = Arc::make_mut(&mut self.data);
        d.pinned_prefix = pinned_prefix.min(d.spheres.len() as u32);
        d.lod_density = lod_density.max(0.0);
        d.recompute_bounds();
        self
    }
    pub fn with_layers(mut self, layers: u32) -> Self {
        self.layers = layers;
        self
    }
    pub fn set_data(&mut self, data: Arc<CloudData>) {
        self.data = data;
    }
    /// Identity key for batching and GPU template buffer caching.
    #[inline]
    pub fn key(&self) -> usize {
        Arc::as_ptr(&self.data) as usize
    }
    #[inline]
    pub fn spheres(&self) -> &[Sphere] {
        &self.data.spheres
    }
    #[inline]
    pub fn bounds(&self) -> Bounds {
        self.data.bounds
    }
    #[inline]
    pub fn radius(&self) -> f32 {
        self.data.radius
    }
    #[inline]
    pub fn pinned_prefix(&self) -> u32 {
        self.data.pinned_prefix
    }
    #[inline]
    pub fn lod_density(&self) -> f32 {
        self.data.lod_density
    }
    /// Add one sphere. The bounds grow with it, and may be looser than
    /// [`Self::recompute_bounds`] makes them.
    pub fn push(&mut self, sphere: Sphere) -> &mut Self {
        let d = Arc::make_mut(&mut self.data);
        let last = d.spheres.len();
        let pin = d.pinned_prefix as usize;
        d.spheres.push(sphere);
        let boost = d.max_shell_boost();
        let own = if last < pin { 1.0 } else { boost };
        let reach = sphere.outer_radius() * own;
        if last == 0 {
            d.bounds = Bounds {
                center: sphere.center_vec(),
                half_size: Vec3::splat(reach),
            };
            d.radius = reach;
            return self;
        }
        // Only shells 13..=75 increase the reach of existing spheres. Grow the bounds
        // once by the largest change in rounded reach, without walking the pinned prefix.
        if own > 1.0 && last - pin < 75 {
            let previous = shell_boost(last - pin);
            // LOD goes by the radius, so it must not stay larger than the spheres need. Without pinned
            // spheres this scan sees all of them: every fourth one, and the last, measures it anew.
            let measure = pin != 0 || last % 4 == 3 || last == 74;
            let (groups, rest) = d.spheres[pin..last].as_chunks::<4>();
            let mut growth = Vec4::ZERO;
            let mut shell_radius = Vec4::ZERO;
            let center = d.bounds.center;
            for group in groups {
                let radii =
                    if (group[0].orbital | group[1].orbital | group[2].orbital | group[3].orbital)
                        & 0xff00
                        == 0
                    {
                        Vec4::from_array(group.each_ref().map(|s| s.radius)).abs()
                    } else {
                        Vec4::from_array(group.each_ref().map(Sphere::outer_radius))
                    };
                let reaches = radii * boost;
                growth = growth.max(reaches - radii * previous);
                // The pinned prefix does not grow. Inflating its radius can
                // promote every pin at the 54 px cutoff even for a tiny shell.
                if measure {
                    let distances = group.each_ref().map(|s| s.center_vec().distance(center));
                    shell_radius = shell_radius.max(Vec4::from_array(distances) + reaches);
                }
            }
            let mut extra = growth.max_element();
            let mut shell_radius = shell_radius.max_element();
            for s in rest {
                let r = s.outer_radius();
                extra = extra.max(r * boost - r * previous);
                if measure {
                    shell_radius = shell_radius.max(s.center_vec().distance(center) + r * boost);
                }
            }
            let grow = |x: f32| round_up(f64::from(x) + f64::from(extra));
            d.bounds.half_size = d.bounds.half_size.map(grow);
            d.radius = match (pin, measure) {
                (0, true) => shell_radius,
                (0, false) => grow(d.radius),
                _ => d.radius.max(shell_radius),
            };
        }
        d.hold(sphere.center_vec(), reach);
        self
    }
    pub fn recompute_bounds(&mut self) -> Bounds {
        Arc::make_mut(&mut self.data).recompute_bounds()
    }
}

/// Stochastic prefix LOD selection matching `cloud_compute.glsl`.
/// Returns `(pinned_drawn, shell_drawn, shell_radius_boost)`.
#[inline]
pub fn lod_counts(
    total: u32,
    pinned_prefix: u32,
    lod_density: f32,
    diam_px: f32,
) -> (u32, u32, f32) {
    let pinned_total = pinned_prefix.min(total);
    let shell_total = total.saturating_sub(pinned_total);
    if lod_density <= 0.0 || diam_px >= 240.0 {
        return (pinned_total, shell_total, 1.0);
    }
    let pin_drawn = if pinned_total == 0 {
        0
    } else if diam_px > 54.0 {
        pinned_total
    } else if diam_px > 16.0 {
        pinned_total.min(16)
    } else {
        1
    };
    let shell_drawn = if shell_total == 0 {
        0
    } else {
        let want = (lod_density * diam_px * diam_px) as u32;
        want.clamp(12.min(shell_total), shell_total)
    };
    let boost = if shell_drawn > 0 && shell_drawn < shell_total {
        (shell_total as f32 / shell_drawn as f32)
            .sqrt()
            .clamp(1.0, 2.5)
    } else {
        1.0
    };
    (pin_drawn, shell_drawn, boost)
}

/// Normalize six inward-facing frustum planes so `dot(p.xyz, c) + p.w + r >= 0`
/// tests whether a world-space sphere intersects the frustum.
#[inline]
pub fn normalize_planes(planes: &[Vec4; 6]) -> [Vec4; 6] {
    planes.map(|p| {
        let len = p.truncate().length();
        if len > 0.0 { p / len } else { p }
    })
}

/// Test a single world-space sphere against six normalized inward-facing frustum planes.
#[inline]
pub fn sphere_in_frustum(center: Vec3, radius: f32, norm_planes: &[Vec4; 6]) -> bool {
    norm_planes
        .iter()
        .all(|p| p.truncate().dot(center) + p.w + radius >= 0.0)
}

/// Extract and frustum-cull visible spheres from a `SphereCloud` into `out`.
/// Uses ARM NEON 4-sphere SIMD on `aarch64` when `world == IDENTITY` and `scale == 1`,
/// falling back to the portable scalar loop for transformed clouds and other architectures.
pub fn extract_cloud(
    cloud: &SphereCloud,
    world: Affine3A,
    scale: f32,
    norm_planes: &[Vec4; 6],
    out: &mut Vec<Sphere>,
) {
    let spheres = cloud.spheres();
    let identity = world == Affine3A::IDENTITY && (scale - 1.0).abs() < 1e-6;
    #[cfg(target_arch = "aarch64")]
    {
        if identity {
            extract_cloud_neon_identity(spheres, norm_planes, out);
            return;
        }
    }
    extract_cloud_scalar(spheres, world, scale, identity, norm_planes, out);
}

/// Portable scalar extraction and frustum culling fallback.
pub fn extract_cloud_scalar(
    spheres: &[Sphere],
    world: Affine3A,
    scale: f32,
    identity: bool,
    norm_planes: &[Vec4; 6],
    out: &mut Vec<Sphere>,
) {
    for &s in spheres {
        let ws = if identity {
            s
        } else {
            s.transformed(world, scale)
        };
        let r = ws.outer_radius();
        if r > 0.0 && sphere_in_frustum(ws.center_vec(), r, norm_planes) {
            out.push(ws);
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub fn extract_cloud_neon_identity(
    spheres: &[Sphere],
    norm_planes: &[Vec4; 6],
    out: &mut Vec<Sphere>,
) {
    use core::arch::aarch64::{
        vaddq_f32, vandq_u32, vcgeq_f32, vcgtq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32, vst1q_u32,
    };
    let (chunks, remainder) = spheres.as_chunks::<4>();
    // SAFETY: ARMv8-A aarch64 mandates NEON; all stack arrays have exact length 4 matching
    // `vld1q_f32` / `vst1q_u32` (16 bytes) and are valid for aligned/unaligned vector loads.
    unsafe {
        let zero = vdupq_n_f32(0.0);
        let mut p_x = [vdupq_n_f32(0.0); 6];
        let mut p_y = [vdupq_n_f32(0.0); 6];
        let mut p_z = [vdupq_n_f32(0.0); 6];
        let mut p_w = [vdupq_n_f32(0.0); 6];
        for k in 0..6 {
            p_x[k] = vdupq_n_f32(norm_planes[k].x);
            p_y[k] = vdupq_n_f32(norm_planes[k].y);
            p_z[k] = vdupq_n_f32(norm_planes[k].z);
            p_w[k] = vdupq_n_f32(norm_planes[k].w);
        }
        for chunk in chunks {
            let xs = [
                chunk[0].center[0],
                chunk[1].center[0],
                chunk[2].center[0],
                chunk[3].center[0],
            ];
            let ys = [
                chunk[0].center[1],
                chunk[1].center[1],
                chunk[2].center[1],
                chunk[3].center[1],
            ];
            let zs = [
                chunk[0].center[2],
                chunk[1].center[2],
                chunk[2].center[2],
                chunk[3].center[2],
            ];
            let rs = [
                chunk[0].outer_radius(),
                chunk[1].outer_radius(),
                chunk[2].outer_radius(),
                chunk[3].outer_radius(),
            ];
            let vx = vld1q_f32(xs.as_ptr());
            let vy = vld1q_f32(ys.as_ptr());
            let vz = vld1q_f32(zs.as_ptr());
            let vr = vld1q_f32(rs.as_ptr());
            let mut mask = vcgtq_f32(vr, zero);
            for k in 0..6 {
                let mut d = vaddq_f32(p_w[k], vr);
                d = vfmaq_f32(d, p_x[k], vx);
                d = vfmaq_f32(d, p_y[k], vy);
                d = vfmaq_f32(d, p_z[k], vz);
                mask = vandq_u32(mask, vcgeq_f32(d, zero));
            }
            let mut bits = [0u32; 4];
            vst1q_u32(bits.as_mut_ptr(), mask);
            for i in 0..4 {
                if bits[i] != 0 {
                    out.push(chunk[i]);
                }
            }
        }
    }
    for &s in remainder {
        let r = s.outer_radius();
        if r > 0.0 && sphere_in_frustum(s.center_vec(), r, norm_planes) {
            out.push(s);
        }
    }
}

/// Shift the ray origin and select the numerically stable quadratic root to
/// avoid cancellation. Works for both unit rays and non-unit segments
/// `origin + t * dir`, returning earliest `t` in `[0, max_t)`.
#[inline]
pub fn intersect_sphere(
    origin: Vec3,
    dir: Vec3,
    center: Vec3,
    radius: f32,
    max_t: f32,
) -> Option<f32> {
    if radius <= 0.0 {
        return None;
    }
    let a = dir.length_squared();
    if a <= 0.0 {
        return None;
    }
    let l = origin - center;
    let b = l.dot(dir);
    let c = l.length_squared() - radius * radius;
    if c >= 0.0 && b > 0.0 {
        return None;
    }
    let t_off = -b / a;
    let o_perp = l + dir * t_off;
    let disc = radius * radius - o_perp.length_squared();
    if disc < 0.0 {
        return None;
    }
    let s = (a * disc).sqrt();
    // Citardauq root selection avoids catastrophic cancellation in `t_off - dt`.
    let t0 = if b <= 0.0 {
        let q = -b + s;
        if q > 0.0 { c / q } else { 0.0 }
    } else {
        (-b - s) / a
    };
    if t0 >= 0.0 && t0 < max_t {
        Some(t0)
    } else {
        None
    }
}

/// Exact clipped 2D perspective projection bounds of a sphere on one view axis (Mara & McGuire 2013).
#[inline]
pub fn perspective_axis_bounds(ca: f32, cz: f32, r: f32, near_z: f32) -> Vec2 {
    let d2 = ca * ca + cz * cz;
    let r2 = r * r;
    if d2 <= r2 {
        return Vec2::new(-1e4, 1e4);
    }
    let t = (d2 - r2).sqrt();
    let inv_d2 = 1.0 / d2;
    let near_dz = cz - near_z;
    let h = (r2 - near_dz * near_dz).max(0.0).sqrt();

    let dx_l = (ca * t - cz * r) * inv_d2;
    let dz_l = (cz * t + ca * r) * inv_d2;
    let lo = if t * dz_l > near_z {
        dx_l / dz_l
    } else {
        (ca - h) / near_z
    };

    let dx_r = (ca * t + cz * r) * inv_d2;
    let dz_r = (cz * t - ca * r) * inv_d2;
    let hi = if t * dz_r > near_z {
        dx_r / dz_r
    } else {
        (ca + h) / near_z
    };
    Vec2::new(lo, hi)
}

/// Closed-form Gaussian-Type Orbital (GTO) emission contribution along view ray `d` (unit length).
#[inline]
pub fn eval_orbital_glow(
    sphere: &Sphere,
    c_view: Vec3,
    d: Vec3,
    inv_view_rot: Mat3A,
    time_seconds: f32,
) -> (Vec3, f32) {
    let (kind, _, opacity, phase) = sphere.decode_orbital();
    if opacity <= 0.0 || matches!(kind, Orbital::None) {
        return (Vec3::ZERO, 0.0);
    }
    let r_out = sphere.outer_radius();
    let b = c_view.dot(d);
    if b + r_out <= 0.0 {
        return (Vec3::ZERO, 0.0);
    }
    let p_rel = b * d - c_view;
    let d2 = p_rel.length_squared();
    if d2 >= r_out * r_out {
        return (Vec3::ZERO, 0.0);
    }
    let u_view = p_rel / d2.max(1e-8).sqrt();
    let u_world = inv_view_rot.mul_vec3(u_view);
    let (sa, ca) = (time_seconds * 0.65 + phase).sin_cos();
    let u_rot = Vec3::new(
        u_world.x * ca - u_world.z * sa,
        u_world.y,
        u_world.x * sa + u_world.z * ca,
    );
    let ylm = kind.harmonic(u_rot);
    let sigma = r_out * 0.42;
    let radial = (-0.5 * d2 / (sigma * sigma).max(1e-6)).exp();
    let alpha = (radial * ylm * ylm * opacity).min(0.55);
    if alpha < 0.004 {
        return (Vec3::ZERO, 0.0);
    }
    let lobe_col = if ylm >= 0.0 {
        Vec3::new(0.16, 0.72, 1.0)
    } else {
        Vec3::new(0.55, 1.0, 0.28)
    };
    (lobe_col * (alpha * 1.45), alpha * 0.65)
}
