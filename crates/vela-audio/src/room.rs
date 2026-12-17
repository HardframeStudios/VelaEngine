//! Two-dimensional pressure wave equation on a square grid. Interior uses a
//! five-point Laplacian; at each exposed wall face replace outward flux with
//! -Y/c * dp/dt (locally reacting, normalized admittance Y). Centred time
//! difference gives a passive boundary, including at corners. Rigid = Y 0.
//! This is a horizontal section, not a full 3D reverberation prediction.
//! Use >= 12 cells per wavelength for low dispersion. No ray visibility test:
//! interference, diffraction and multiple reflections follow from the PDE.

pub const COURANT: f32 = 0.7; // below 1/sqrt(2)
pub struct Room {
    pub width: usize,
    pub height: usize,
    pub spacing: f32,
    pub dt: f32,
    pub pressure: Vec<f32>,
    pub previous: Vec<f32>,
    /// Solid cells contain their normal-incidence energy absorption [0,1].
    pub walls: Vec<Option<f32>>,
    pub center: Vec<f32>,
    pub neighbor: Vec<f32>,
    pub memory: Vec<f32>,
}
impl Room {
    pub fn new(width: usize, height: usize, spacing: f32, speed: f32) -> Option<Self> {
        let dt = COURANT * spacing / speed;
        if width < 3
            || height < 3
            || !spacing.is_finite()
            || spacing <= 0.
            || !dt.is_finite()
            || dt <= 0.
        {
            return None;
        }
        let n = width.checked_mul(height)?;
        let mut room = Self {
            width,
            height,
            spacing,
            dt,
            pressure: vec![0.; n],
            previous: vec![0.; n],
            walls: vec![None; n],
            center: vec![0.; n],
            neighbor: vec![0.; n],
            memory: vec![0.; n],
        };
        room.prepare();
        Some(room)
    }
    /// Call after editing walls. Resets both pressure planes; the perimeter
    /// must remain solid (unspecified perimeter cells become rigid).
    pub fn prepare(&mut self) {
        let w = self.width;
        self.pressure.fill(0.);
        self.previous.fill(0.);
        self.center.fill(0.);
        self.neighbor.fill(0.);
        self.memory.fill(0.);
        for (i, wall) in self.walls.iter_mut().enumerate() {
            if i < w || i >= (self.height - 1) * w || i % w == 0 || i % w == w - 1 {
                wall.get_or_insert(0.);
            }
        }
        let lambda = COURANT * COURANT;
        for (i, wall) in self.walls.iter().enumerate() {
            if wall.is_some() {
                continue;
            }
            let mut air = 0.;
            let mut loss = 0.;
            for j in [i - 1, i + 1, i - w, i + w] {
                if let Some(alpha) = self.walls[j] {
                    let r = (1. - alpha.clamp(0., 1.)).sqrt();
                    loss += 0.5 * COURANT * (1. - r) / (1. + r);
                } else {
                    air += 1.;
                }
            }
            self.center[i] = (2. - air * lambda) / (1. + loss);
            self.neighbor[i] = lambda / (1. + loss);
            self.memory[i] = (loss - 1.) / (1. + loss);
        }
    }
    pub fn index(&self, [x, y]: [usize; 2]) -> Option<usize> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let i = y * self.width + x;
        self.walls[i].is_none().then_some(i)
    }
    /// One fixed time step with a soft pressure source. Read any receivers
    /// from `pressure` after the step. Solid cells stay exactly zero.
    pub fn step(&mut self, source: [usize; 2], drive: f32) {
        let w = self.width;
        let p = &self.pressure;
        let end = p.len() - w;
        // Prove all stencil ranges once, outside the vectorized loop.
        let n = end - w;
        let dst = &mut self.previous[w..end];
        let center = &self.center[w..end];
        let neighbor = &self.neighbor[w..end];
        let memory = &self.memory[w..end];
        let (left, right) = (&p[w - 1..end - 1], &p[w + 1..end + 1]);
        let (up, down) = (&p[..n], &p[2 * w..]);
        let now = &p[w..end];
        for (i, value) in dst.iter_mut().enumerate() {
            let neighbors = (left[i] + right[i]) + (up[i] + down[i]);
            *value = center[i] * now[i] + neighbor[i] * neighbors + memory[i] * *value;
        }
        if let Some(i) = self.index(source) {
            self.previous[i] += drive;
        }
        std::mem::swap(&mut self.pressure, &mut self.previous);
    }
}
/// Zero-mean Ricker wavelet, peak at t = 1.5 / frequency.
pub fn pulse(time: f32, frequency: f32) -> f32 {
    let t = std::f32::consts::PI * (time * frequency - 1.5);
    (1. - 2. * t * t) * (-t * t).exp()
}
