//! Granular material on a single-valued heightfield. The fixed
//! relief never moves; only the thickness above it can slide. No hidden grains,
//! collision pairs, or full-field passes in the simulation loop.

pub mod flow;
pub mod material;
pub mod rain;
pub use flow::{DynamicSand, Patch, Slide, Slopes, Step};
pub use material::{GranularMaterial, Kind, MATERIALS, Mixture, SHADE_BITS};
pub use rain::{Parcel, Pour, Rain};

use glam::{Vec2, Vec3, Vec3Swizzles};
use std::f32::consts::TAU;

/// A polar window puts the geographic poles on its equator. An exact
/// cyclic permutation preserves handedness, distances and the strip layout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Chart {
    #[default]
    Geographic,
    Polar,
}
impl Chart {
    pub fn arc(self, world: Vec3, radius: f32) -> Vec2 {
        let p = match self {
            Self::Geographic => world,
            Self::Polar => world.yzx(),
        };
        Vec2::new(p.x.atan2(p.z), (-p.y).atan2(p.x.hypot(p.z))) * radius
    }
}

/// Plates have closed banks. A globe wraps east/west and samples latitude at
/// cell centres, so the two end rows never collapse onto a singular pole.
/// Flux is measured on the unrolled grid, not corrected for meridian convergence.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Topology {
    #[default]
    Plate,
    Globe,
    /// A closed, higher-resolution window on a sphere. `meridians` is
    /// the number of columns a full revolution would take at this pitch.
    /// The local vertical datum (metres) keeps a mountaintop in range
    /// even when the pitch is much smaller than its elevation.
    Sector {
        meridians: u32,
        datum: f32,
        chart: Chart,
    },
}

/// Fixed point keeps every transfer exactly reversible in volume. A signed
/// 24-bit elevation leaves one byte for the exposed mineral, not buried strata.
pub const UNITS_PER_CELL: i32 = 1024;
pub const MIN_HEIGHT: i32 = i32::MIN >> 8;
pub const MAX_HEIGHT: i32 = i32::MAX >> 8;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grid {
    /// Samples, not quads, in X and Z. All columns have the same area.
    pub size: [u32; 2],
    /// World XZ of the first sample, metres.
    pub origin: Vec2,
    pub spacing: f32,
    pub topology: Topology,
}

impl Default for Grid {
    fn default() -> Self {
        Self {
            size: [257; 2],
            origin: Vec2::ZERO,
            spacing: 0.01,
            topology: Topology::Plate,
        }
    }
}

impl Grid {
    /// `columns` must be even. X is eastward arc length, Z southward arc
    /// length, elevation outward, all in metres. The prime meridian faces +Z.
    pub fn globe(columns: u32, radius: f32) -> Self {
        let spacing = TAU * radius / columns as f32;
        Self {
            size: [columns, columns / 2],
            origin: Vec2::new(-0.5 * columns as f32, 0.5 - 0.25 * columns as f32) * spacing,
            spacing,
            topology: Topology::Globe,
        }
    }
    pub fn radius(self) -> Option<f32> {
        let columns = match self.topology {
            Topology::Plate => return None,
            Topology::Globe => self.size[0],
            Topology::Sector { meridians, .. } => meridians,
        };
        Some(columns as f32 * self.spacing / TAU)
    }
    pub fn datum(self) -> f32 {
        match self.topology {
            Topology::Sector { datum, .. } => datum,
            _ => 0.,
        }
    }
    pub fn chart(self) -> Chart {
        match self.topology {
            Topology::Sector { chart, .. } => chart,
            _ => Chart::Geographic,
        }
    }
    /// Change spherical coordinates only at the boundary between charts.
    /// Within one chart preserve the exact metres, including unwrapped X.
    pub fn reproject(self, p: Vec2, target: Chart) -> Vec2 {
        if self.chart() != target
            && let Some(r) = self.radius()
        {
            target.arc(self.world(p, 0.), r)
        } else {
            p
        }
    }
    pub fn world(self, xz: Vec2, height: f32) -> Vec3 {
        if let Some(radius) = self.radius() {
            let (sx, cx) = (xz.x / radius).sin_cos();
            let (sz, cz) = (xz.y / radius).sin_cos();
            let v = Vec3::new(sx * cz, -sz, cx * cz) * (radius + height);
            match self.chart() {
                Chart::Geographic => v,
                Chart::Polar => v.zxy(),
            }
        } else {
            Vec3::new(xz.x, height, xz.y)
        }
    }
    /// Inverse of `world` at a positive radial distance. X is periodic.
    pub fn local(self, p: Vec3) -> Vec3 {
        if let Some(radius) = self.radius() {
            let q = self.chart().arc(p, radius);
            Vec3::new(self.longitude(q.x), p.length() - radius, q.y)
        } else {
            p
        }
    }
    /// Use the branch of the longitude nearest this sector's centre.
    /// A site can straddle the date line without a cut in the relief.
    pub fn longitude(self, x: f32) -> f32 {
        if let Topology::Sector { meridians, .. } = self.topology {
            let centre = (self.origin.x + self.end().x) * 0.5;
            let turn = meridians as f32 * self.spacing;
            if (x - centre).abs() > turn * 0.5 {
                return x + ((centre - x) / turn).round() * turn;
            }
        }
        x
    }
    pub fn coordinates(self, mut xz: Vec2) -> Vec2 {
        xz.x = self.longitude(xz.x);
        let mut p = (xz - self.origin) / self.spacing;
        if self.topology == Topology::Globe && !(0.0..self.size[0] as f32).contains(&p.x) {
            p.x = p.x.rem_euclid(self.size[0] as f32);
        }
        p
    }
    pub fn len_checked(self) -> Option<usize> {
        let [w, h] = self.size;
        let n = w.checked_mul(h)? as usize;
        (w >= 2
            && h >= 2
            && match self.topology {
                Topology::Plate => true,
                Topology::Globe => {
                    w == 2 * h
                        && self.origin
                            == Vec2::new(-0.5 * w as f32, 0.5 - 0.5 * h as f32) * self.spacing
                }
                Topology::Sector {
                    meridians, datum, ..
                } => {
                    let pole = meridians as f32 * self.spacing * 0.25;
                    meridians > w
                        && datum.is_finite()
                        && pole.is_finite()
                        && self.origin.y >= -pole
                        && self.end().y <= pole
                }
            }
            && n <= isize::MAX as usize / size_of::<i32>()
            && self.origin.is_finite()
            && self.end().is_finite()
            && self.quantum().is_normal()
            && self.spacing > 0.
            && (self.quantum() * MAX_HEIGHT as f32).is_finite())
        .then_some(n)
    }
    pub fn quantum(self) -> f32 {
        self.spacing / UNITS_PER_CELL as f32
    }
    /// Cubic metres in one height unit on one column.
    pub fn unit_volume(self) -> f64 {
        f64::from(self.spacing).powi(2) * f64::from(self.quantum())
    }
    pub fn end(self) -> Vec2 {
        self.origin
            + (Vec2::new(self.size[0] as f32, self.size[1] as f32) - Vec2::ONE) * self.spacing
    }
    /// Pack one sample at this grid's datum and pitch. Rejecting overflow
    /// lets a moving window choose a new datum before replacing any cells.
    pub fn pack(self, height: f32, pigment: u8) -> Option<i32> {
        let units = ((height - self.datum()) / self.quantum()).round();
        (MIN_HEIGHT as f32..=MAX_HEIGHT as f32)
            .contains(&units)
            .then(|| ((units as i32) << 8) | i32::from(pigment))
    }
    pub fn position(self, index: u32) -> Vec2 {
        let w = self.size[0];
        self.origin + Vec2::new((index % w) as f32, (index / w) as f32) * self.spacing
    }
    /// Nearest column, clamped to the closed boundary of the patch.
    pub fn index(self, xz: Vec2) -> u32 {
        let p = self.coordinates(xz).round();
        let [w, h] = self.size;
        let x = if self.topology == Topology::Globe && p.x as u32 >= w {
            0
        } else {
            (p.x as u32).min(w - 1)
        };
        (p.y as u32).min(h - 1) * w + x
    }
}

/// Immutable-in-use surface or collision relief. The same four-byte samples
/// are read by the solver and the GPU. No normals, adjacency or index buffer.
#[derive(Clone, Debug)]
pub struct StaticSand {
    pub grid: Grid,
    /// Row-major `(height_in_units << 8) | pigment`. Use `Kind::grain` for the low byte.
    pub cells: Vec<i32>,
}

impl StaticSand {
    /// Sample an elevation (metres) and pigment at each grid point. Reject
    /// invalid grids, non-finite heights and elevations outside the fixed range.
    pub fn new(grid: Grid, mut sample: impl FnMut(Vec2) -> (f32, u8)) -> Option<Self> {
        let n = grid.len_checked()?;
        let mut cells = Vec::with_capacity(n);
        for i in 0..n as u32 {
            let (height, pigment) = sample(grid.position(i));
            cells.push(grid.pack(height, pigment)?);
        }
        Some(Self { grid, cells })
    }
    pub fn height(&self, i: u32) -> f32 {
        self.grid.datum() + (self.cells[i as usize] >> 8) as f32 * self.grid.quantum()
    }
    /// Surface height on the two triangles drawn per quad, clamped at the rim.
    pub fn sample(&self, xz: Vec2) -> f32 {
        let [w, h] = self.grid.size;
        let wrap = self.grid.topology == Topology::Globe;
        let xmax = if wrap { w } else { w - 1 };
        let p = self
            .grid
            .coordinates(xz)
            .clamp(Vec2::ZERO, Vec2::new(xmax as f32, (h - 1) as f32));
        let x = (p.x as u32).min(xmax - 1);
        let z = (p.y as u32).min(h - 2);
        let i = z * w + x;
        let u = p.x - x as f32;
        let v = p.y - z as f32;
        let east = if x + 1 == w { i - x } else { i + 1 };
        let b = self.height(east);
        let c = self.height(i + w);
        if u + v <= 1. {
            self.height(i) * (1. - u - v) + b * u + c * v
        } else {
            self.height(east + w) * (u + v - 1.) + b * (1. - v) + c * (1. - u)
        }
    }
}
