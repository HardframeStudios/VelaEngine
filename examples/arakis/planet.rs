//! Arakis is a radially displaced desert planet. All large-scale geology is
//! sampled in 3D, once, so the same landform continues across the date line.
//! The solver and the orbit camera both use the displaced surface, not a decal.
use vela::{
    glam::{Vec2, Vec3},
    sand::{Grid, Kind},
};

#[derive(Clone, Copy)]
pub struct Planet {
    /// Metres. Planetary transport runs in accelerated survey time.
    pub radius: f32,
    /// Slant ranges to the terrain as fractions of the planetary radius.
    pub orbital: f32,
    pub range: [f32; 2],
    pub approach_seconds: f32,
    /// Time constant for damping the tracking camera over moving relief.
    pub gimbal_seconds: f32,
    /// Radius of the brush and flux at the reference orbit, in units of
    /// planet radii and planet radii cubed per second respectively.
    pub aperture: f32,
    pub flux: f64,
    /// Nozzle radius in screen pixels at which the full spray is visible.
    pub resolved_aperture: f32,
    pub wind: Vec3,
    pub ripple: f32,
    pub sun: Vec3,
    /// Relief relative to the radius, exaggerated for an orbital view.
    pub mountain: f32,
    pub dune: f32,
    pub dune_frequency: f32,
    /// Longitude and southward latitude of the automatic pour, radians.
    pub station: Vec2,
    /// Excursion in radians and survey speed in radians per orbital second.
    pub traverse: Vec2,
    pub sweep: Vec2,
    /// Nozzle altitude as a fraction of the planet's radius.
    pub drop_height: f32,
}
impl Default for Planet {
    fn default() -> Self {
        Self {
            radius: 3_400_000.,
            orbital: 3.74,
            range: [0.003, 12.],
            approach_seconds: 24.,
            gimbal_seconds: 0.22,
            aperture: 0.0054,
            flux: 0.00035,
            resolved_aperture: 2.25,
            wind: Vec3::new(0.74, 0.39, -0.55),
            ripple: 0.0019,
            sun: Vec3::new(-0.92, 0.46, 0.275),
            mountain: 0.070,
            dune: 0.014,
            dune_frequency: 17.,
            station: Vec2::new(-0.42, -0.684),
            traverse: Vec2::new(0.45, 0.38),
            sweep: Vec2::new(0.31, 0.11),
            drop_height: 0.52,
        }
    }
}

pub fn smooth(lo: f32, hi: f32, x: f32) -> f32 {
    let t = ((x - lo) / (hi - lo)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

/// Smooth lattice noise in [-1,1]. Hash all eight corners of a cell from
/// one integer base; no seed table, lookups or texture assets.
#[inline]
pub fn noise(p: Vec3) -> f32 {
    let cell = p.floor();
    let f = p - cell;
    let s = f * f * (3. - 2. * f);
    let hash = |mut k: u32| {
        k ^= k >> 16;
        k = k.wrapping_mul(0x7feb_352d);
        k ^= k >> 15;
        k = k.wrapping_mul(0x846c_a68b);
        (k as i32) as f32 * (1. / 2147483648.)
    };
    const X: u32 = 0x8da6_b343;
    const Y: u32 = 0xd816_3841;
    const Z: u32 = 0xcb1a_b31f;
    let [x, y, z] = cell.to_array().map(|n| n as i32 as u32);
    let i = x
        .wrapping_mul(X)
        .wrapping_add(y.wrapping_mul(Y))
        .wrapping_add(z.wrapping_mul(Z));
    let edge = |index: u32| {
        let a = hash(index);
        a + s.x * (hash(index.wrapping_add(X)) - a)
    };
    let plane = |index: u32| {
        let a = edge(index);
        a + s.y * (edge(index.wrapping_add(Y)) - a)
    };
    let a = plane(i);
    a + s.z * (plane(i.wrapping_add(Z)) - a)
}

/// Long rounded stoss slope and a steep lee slip face. The varying skew
/// prevents the same sawtooth being stamped across the entire sand sea.
pub fn slip(phase: f32, skew: f32) -> f32 {
    let x = phase - phase.floor();
    let triangle = (x / skew).min((1. - x) / (1. - skew));
    triangle * triangle * (1.55 - 0.55 * triangle)
}

impl Planet {
    /// Budget visual samples by projected area, not by the delivered volume.
    /// A fixed prefix of each packet survives; the spray never gets reseeded.
    pub fn spray_samples(self, range: f32, pixels_per_radian: f32, copies: u32) -> u32 {
        let projected = self.aperture * self.radius * self.brush(range) * pixels_per_radian / range;
        let coverage = (projected / self.resolved_aperture).min(1.);
        (copies as f32 * coverage * coverage).ceil() as u32
    }
    /// A roughly constant angular brush near the ground, with a softer
    /// increase above the atmosphere. Scale volume in all three dimensions.
    pub fn brush(self, range: f32) -> f32 {
        let d = range / self.radius;
        let knee = self.drop_height;
        let projected = d / (d + knee);
        let reference = self.orbital / (self.orbital + knee);
        (projected / reference * 2. + d / self.orbital) / 3.
    }
    pub fn rate(self, scale: f32) -> f64 {
        self.flux * f64::from(self.radius * scale).powi(3)
    }
    pub fn terrain(self, grid: Grid, location: Vec2) -> (f32, u8) {
        let p = grid.world(location, 0.) / self.radius;
        let warp = Vec3::new(noise(p * 3.4), noise(p * 3.1 + 8.2), noise(p * 3.8 - 3.3));
        let q = p + warp * 0.12;
        let land = noise(q * 2.4 + 4.6) + 0.46 * noise(q * 5.9);
        let sediment = noise(q * 9.7 + 6.3);
        let grit = noise(p * 74.2);
        let broken = noise(q * 25.1) + grit * 0.36;
        // A folded belt wraps around the central erg. Shorter, branching
        // ridges follow its strike; incised wadis split the tablelands.
        let fold = q.y + 0.34 * q.x - 0.23 * (q.z * 4.7 + q.x * 3.8).sin();
        let fracture = fold + 0.083 * sediment + 0.02 * broken;
        let belt = 1. - smooth(0.02, 0.25, (fracture - 0.30).abs());
        let spine = (1. - noise(q * 10.4 + broken * 0.43).abs()).powi(3);
        let uplift = (0.90 * belt + smooth(0.17, 0.82, land) * 0.92).min(1.);
        let crags = (0.22 + 0.44 * spine + 0.18 * broken + 0.095 * grit).max(0.);
        let canyon = 1. - smooth(0.006, 0.095, (sediment + 0.16 * broken).abs());
        let mesa = smooth(0.17, 0.30, land + 0.044 * broken) * (1. - 0.90 * canyon);
        let rock = uplift * crags + 0.18 * mesa;
        // Two wind regimes share the same domain distortion. A crosswind
        // sheet breaks up the long crests, like compound linear dunes.
        let wind = q.x * 0.72 + q.y * 0.53 - q.z * 0.48 + 0.025 * sediment + 0.003 * broken;
        let primary = slip(wind * self.dune_frequency, 0.68 + warp.z * 0.12);
        let other = slip(
            (q.z + q.y * 0.40 - q.x * 0.27 + 0.046 * sediment) * self.dune_frequency * 1.27,
            0.71,
        );
        let ridges = (primary + other * 0.21).max(other * 0.59);
        let basin = land + 0.12 * sediment + 0.045 * broken;
        let pan = 1. - smooth(-0.77, -0.57, basin);
        let sand = (1. - smooth(0.01, 0.48, rock)) * (1. - pan);
        let drift = self.dune * ridges * sand * (0.82 + 0.44 * warp.y);
        let h = 0.006 + 0.010 * land + self.mountain * rock + drift;
        let (kind, shade) = if rock > 0.22 + 0.06 * grit {
            let tag = if rock > 0.44 + 0.13 * sediment {
                Kind::Basalt
            } else {
                Kind::Loam
            };
            (tag, 140. + 72. * broken + 112. * rock)
        } else if pan > 0.62 {
            (Kind::Fine, 42. + 140. * pan + 44. * grit)
        } else if basin > 0.17 || rock > 0.15 {
            (Kind::Clay, 58. + 82. * land + 54. * broken)
        } else {
            let kind = if warp.z + 0.48 * land + 0.08 * broken > 0.34 {
                Kind::Coarse
            } else {
                Kind::Sand
            };
            (kind, 48. + 135. * ridges + 55. * sediment + 24. * broken)
        };
        (self.radius * h, kind.grain(shade as u8))
    }
    pub fn pour(self, time: f32) -> Vec2 {
        let phase = self.sweep * time;
        let drift = self.traverse * Vec2::new(phase.x.sin(), phase.y.sin());
        let mut site = self.station + drift;
        let pole = std::f32::consts::FRAC_PI_2;
        site.y = site.y.clamp(-pole, pole);
        site * self.radius
    }
}
