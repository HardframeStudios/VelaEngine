//! Two-dimensional incompressible flow on a staggered grid. Coordinates in
//! metres from the lower left; velocities in m/s. Closed free-slip walls.
use glam::Vec2;
use std::mem::swap;
#[cfg(feature = "liquid")]
pub mod liquid;
#[cfg(feature = "liquid")]
pub use liquid::Liquid;
#[cfg(feature = "surface")]
pub mod surface;
#[cfg(feature = "surface")]
pub use surface::LiquidSurface;

#[derive(Clone, Copy, Debug)]
pub struct Grid {
    pub width: usize,
    pub height: usize,
    pub spacing: f32,
}
impl Grid {
    pub fn stride(self) -> usize {
        self.width + 1
    }
    /// Bilinear reconstruction at grid coordinates. U lives on vertical faces,
    /// V on horizontal faces, dye at cell centres. Never sample padding.
    pub fn sample(self, values: &[f32], point: Vec2, offset: Vec2) -> f32 {
        let end = Vec2::new(self.width as f32, self.height as f32) - offset * 2.;
        let p = (point - offset).clamp(Vec2::ZERO, end);
        let x = (p.x as usize).min(end.x as usize - 1);
        let y = (p.y as usize).min(end.y as usize - 1);
        let a = x + y * self.stride();
        let b = a + self.stride();
        let dx = p.x - x as f32;
        let lo = values[a] + (values[a + 1] - values[a]) * dx;
        let hi = values[b] + (values[b + 1] - values[b]) * dx;
        lo + (hi - lo) * (p.y - y as f32)
    }
}
pub const U: Vec2 = Vec2::new(0., 0.5);
pub const V: Vec2 = Vec2::new(0.5, 0.);
pub const CENTER: Vec2 = Vec2::splat(0.5);

pub struct Fluid {
    pub grid: Grid,
    pub u: Vec<f32>,
    pub v: Vec<f32>,
    pub dye: Vec<f32>,
    pub next_u: Vec<f32>,
    pub next_v: Vec<f32>,
    pub iterations: usize,
    pub relaxation: f32,
    pub drag: f32,
    pub fading: f32,
}
impl Fluid {
    pub fn new(width: usize, height: usize, spacing: f32) -> Option<Self> {
        if width.min(height) < 2 || !spacing.is_finite() || spacing <= 0. {
            return None;
        }
        let n = width.checked_add(1)?.checked_mul(height.checked_add(1)?)?;
        if n > isize::MAX as usize / size_of::<f32>() {
            return None;
        }
        Some(Self {
            grid: Grid {
                width,
                height,
                spacing,
            },
            u: vec![0.; n],
            v: vec![0.; n],
            dye: vec![0.; n],
            next_u: vec![0.; n],
            next_v: vec![0.; n],
            iterations: 16,
            relaxation: 1.75,
            drag: 0.1,
            fading: 0.4,
        })
    }
    pub fn velocity(&self, point: Vec2) -> Vec2 {
        let p = point / self.grid.spacing;
        Vec2::new(
            self.grid.sample(&self.u, p, U),
            self.grid.sample(&self.v, p, V),
        )
    }
    pub fn density(&self, point: Vec2) -> f32 {
        self.grid
            .sample(&self.dye, point / self.grid.spacing, CENTER)
    }
    /// Compact C1 splat evaluated at each face, not a forced point source.
    pub fn inject(&mut self, point: Vec2, radius: f32, impulse: Vec2, dye: f32) {
        if !point.is_finite()
            || !radius.is_finite()
            || radius <= 0.
            || !impulse.is_finite()
            || !dye.is_finite()
        {
            return;
        }
        let g = self.grid;
        let p = point / g.spacing;
        let r = radius / g.spacing;
        let lo = p - Vec2::splat(r);
        let hi = p + Vec2::splat(r);
        for y in lo.y as usize..=(hi.y as usize).min(g.height - 1) {
            for x in lo.x as usize..=(hi.x as usize).min(g.width - 1) {
                let i = y * g.stride() + x;
                let d = Vec2::new(x as f32, y as f32) - p;
                let weight = |offset: Vec2| {
                    (1. - (d + offset).length_squared() / (r * r))
                        .max(0.)
                        .powi(2)
                };
                if x > 0 {
                    self.u[i] += impulse.x * weight(U);
                }
                if y > 0 {
                    self.v[i] += impulse.y * weight(V);
                }
                self.dye[i] += dye * weight(CENTER);
            }
        }
    }
    pub fn divergence_rms(&self) -> f32 {
        let g = self.grid;
        let mut sum = 0.;
        for y in 0..g.height {
            for x in 0..g.width {
                let i = y * g.stride() + x;
                sum += (self.u[i + 1] - self.u[i] + self.v[i + g.stride()] - self.v[i]).powi(2);
            }
        }
        (sum / (g.width * g.height) as f32).sqrt() / g.spacing
    }
    /// In-place successive over-relaxation of the pressure correction. Each
    /// increment is immediately applied to the shared faces: no pressure buffer.
    pub fn project(&mut self) {
        let g = self.grid;
        let s = g.stride();
        let w = self.relaxation.clamp(0.01, 1.99);
        for row in self.u.chunks_exact_mut(s) {
            row[0] = 0.;
            row[g.width] = 0.;
        }
        self.v[..s].fill(0.);
        self.v[g.height * s..].fill(0.);
        for _ in 0..self.iterations {
            for y in 0..g.height {
                for x in 0..g.width {
                    let i = y * s + x;
                    let faces = 4
                        - usize::from(x == 0 || x + 1 == g.width)
                        - usize::from(y == 0 || y + 1 == g.height);
                    let d = (self.u[i + 1] - self.u[i] + self.v[i + s] - self.v[i])
                        * (w / faces as f32);
                    if x > 0 {
                        self.u[i] += d;
                    }
                    if x + 1 < g.width {
                        self.u[i + 1] -= d;
                    }
                    if y > 0 {
                        self.v[i] += d;
                    }
                    if y + 1 < g.height {
                        self.v[i + s] -= d;
                    }
                }
            }
        }
    }
    /// Semi-Lagrangian velocity advection, projection, then passive dye
    /// transport using the projected velocity. Scratch is reused across stages.
    pub fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0. {
            return;
        }
        let g = self.grid;
        let s = g.stride();
        let scale = dt / g.spacing;
        let decay = (-dt * self.drag.max(0.)).exp();
        for y in 0..g.height {
            for x in 0..g.width {
                let i = y * s + x;
                let p = Vec2::new(x as f32, y as f32);
                if x > 0 {
                    let v = (self.v[i - 1] + self.v[i] + self.v[i + s - 1] + self.v[i + s]) * 0.25;
                    self.next_u[i] =
                        g.sample(&self.u, p + U - Vec2::new(self.u[i], v) * scale, U) * decay;
                }
                if y > 0 {
                    let u = (self.u[i - s] + self.u[i] + self.u[i - s + 1] + self.u[i + 1]) * 0.25;
                    self.next_v[i] =
                        g.sample(&self.v, p + V - Vec2::new(u, self.v[i]) * scale, V) * decay;
                }
            }
        }
        swap(&mut self.u, &mut self.next_u);
        swap(&mut self.v, &mut self.next_v);
        self.project();
        let fade = (-dt * self.fading.max(0.)).exp();
        for y in 0..g.height {
            for x in 0..g.width {
                let i = y * s + x;
                let p = Vec2::new(x as f32, y as f32) + CENTER;
                let vel = Vec2::new(self.u[i] + self.u[i + 1], self.v[i] + self.v[i + s]) * 0.5;
                self.next_u[i] = g.sample(&self.dye, p - vel * scale, CENTER) * fade;
            }
        }
        swap(&mut self.dye, &mut self.next_u);
    }
}
