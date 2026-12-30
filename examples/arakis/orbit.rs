use super::{
    Setup, Shot,
    experiment::{CUT, Experiment, Specimen},
    planet::{Planet, smooth},
};
use vela::{glam::Vec3Swizzles, prelude::*};

pub const FOV_DEGREES: f32 = 32.;

pub struct Orbit {
    pub at: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    /// Camera-to-focus slant range, not distance from the planet centre.
    pub distance: f32,
    pub planet: Option<Planet>,
    pub motion: Motion,
    pub sweep: f32,
    pub inclination: Option<f32>,
    pub cursor: Option<Vec2>,
    pub drag: bool,
    pub pour: bool,
}
pub enum Motion {
    Free,
    /// Manual orbital navigation pins the open nozzle to the focus.
    Probe,
    Tour,
    Descend {
        from: Vec3,
        elapsed: f32,
    },
    Track,
}
impl Orbit {
    pub fn new(setup: Setup) -> Self {
        let y = match setup.scene {
            Specimen::Cone | Specimen::Compare => 0.021,
            Specimen::Flume => 0.065,
            _ => 0.034,
        };
        let mut orbit = Self {
            at: Vec3::Y * y,
            yaw: if setup.scene == Specimen::Compare {
                0.
            } else {
                0.26
            },
            pitch: 0.46,
            distance: 1.14,
            planet: None,
            motion: if matches!(setup.shot, Shot::Orbit) {
                Motion::Tour
            } else {
                Motion::Free
            },
            sweep: 0.,
            inclination: None,
            cursor: None,
            drag: false,
            pour: false,
        };
        if setup.scene == Specimen::Planet {
            let planet = setup.detail().planet;
            orbit.at = Vec3::ZERO;
            orbit.planet = Some(planet);
            orbit.yaw = -0.095;
            orbit.pitch = 0.13;
            orbit.distance = planet.orbital * planet.radius;
            match setup.shot {
                Shot::Top => orbit.pitch = std::f32::consts::FRAC_PI_2,
                Shot::Macro => {
                    orbit.yaw = planet.station.x;
                    orbit.pitch = -planet.station.y;
                    orbit.distance = 0.052 * planet.radius;
                    orbit.motion = Motion::Track;
                }
                _ => {}
            }
            if let Some(km) = setup.range_km {
                orbit.distance = (km * 1000.).clamp(
                    planet.range[0] * planet.radius,
                    planet.range[1] * planet.radius,
                );
                orbit.yaw = planet.station.x;
                orbit.pitch = -planet.station.y;
                orbit.motion = Motion::Track;
            }
            if matches!(setup.shot, Shot::Descent) {
                orbit.descend();
            }
        } else {
            match setup.shot {
                Shot::Top => {
                    orbit.yaw = 0.;
                    orbit.pitch = 1.52;
                    orbit.distance = 1.12;
                }
                Shot::Macro => {
                    orbit.distance = 0.36;
                    orbit.pitch = 0.29;
                    orbit.yaw = -0.34;
                    orbit.at = match setup.scene {
                        Specimen::Cone | Specimen::Compare => Vec3::Y * 0.048,
                        Specimen::Flume => Vec3::new(0., 0.128, -0.057),
                        _ => Vec3::new(-0.092, 0.102, -0.039),
                    };
                }
                _ => {}
            }
        }
        orbit
    }
    pub fn descend(&mut self) {
        if self.planet.is_some() {
            self.motion = if matches!(self.motion, Motion::Descend { .. }) {
                Motion::Free
            } else {
                Motion::Descend {
                    from: Vec3::new(self.yaw, self.pitch, self.distance),
                    elapsed: 0.,
                }
            };
        }
    }
    pub fn survey(&mut self, seconds: f32, simulation: &Experiment) {
        let Some(planet) = self.planet else {
            if matches!(self.motion, Motion::Tour) {
                self.yaw += seconds * 0.056;
            }
            return;
        };
        let site = || planet.pour(simulation.path_seconds) / planet.radius;
        match &mut self.motion {
            Motion::Free | Motion::Probe => {}
            Motion::Track => {
                let target = site();
                self.yaw = target.x;
                self.pitch = -target.y;
            }
            Motion::Descend { from, elapsed } => {
                *elapsed += seconds;
                let t = (*elapsed / planet.approach_seconds).min(1.);
                let target = site();
                let delta = target.x - from.x;
                let pan = smooth(0., 0.46, t);
                self.yaw = from.x + delta.sin().atan2(delta.cos()) * pan;
                self.pitch = from.y + (-target.y - from.y) * pan;
                let end = planet.range[0] * planet.radius;
                self.distance = from.z * (end / from.z).powf(smooth(0., 1., t));
                if t >= 1. {
                    self.motion = Motion::Track;
                }
            }
            Motion::Tour => {
                // Sweep the day side. Dragging is unrestricted.
                let old = self.sweep;
                self.sweep += seconds * 0.041;
                self.yaw += 0.68
                    * ((self.sweep + 1.).cos() - (old + 1.).cos())
                    * (self.distance / planet.radius).min(1.);
            }
        }
    }
    pub fn pose(&mut self, size: [u32; 2], sim: &Experiment, seconds: f32) -> Transform {
        let radial = Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(-self.pitch);
        let aspect = size[0] as f32 / size[1] as f32;
        if let Some(planet) = self.planet {
            let radius = planet.radius;
            let d = self.distance / radius;
            let high = smooth(0.35, 2.5, d);
            let range = self.distance * (1. + high * (1.56 / aspect - 1.).max(0.));
            let ground = sim.height(Vec2::new(self.yaw, -self.pitch) * radius);
            // Leave room above the impact for the falling material.
            let aim_height = range * 0.061 * (1. - smooth(0.2, 1.5, d));
            let focus = radial * Vec3::Z * (radius + ground * (1. - high) + aim_height);
            // Orbit around a point on the *actual* relief. As the view
            // levels off, avoid clipping through a nearby ridge or fresh pile.
            let mut tilt = (1. - smooth(0.01, 1.24, d.sqrt())) * 1.43;
            let pose = |tilt| {
                let rotation = radial * Quat::from_rotation_x(tilt);
                Transform::from_position_rotation(focus + rotation * Vec3::Z * range, rotation)
            };
            // Clear the line to the actual impact, not just to the
            // composition point above it. A foreground dune can hide it.
            let impact = focus - radial * Vec3::Z * aim_height;
            let clearance = 0.10;
            for _ in 0..4 {
                if tilt <= 0. {
                    break;
                }
                let eye = pose(tilt).position;
                let mut rise = 0.0_f32;
                for i in 1..=8 {
                    let part = i as f32 / 8.;
                    let p = sim.surface().grid.local(impact.lerp(eye, part));
                    rise = rise.max((sim.height(p.xz()) - p.y) / (range * part) + clearance);
                }
                if rise <= 0. {
                    break;
                }
                tilt = (tilt - rise.atan()).max(0.);
            }
            // Filter pitch only, never range or aim. Limit lag to the
            // clearance margin on approach; manual inspection is immediate.
            if let Some(last) = self.inclination
                && planet.gimbal_seconds > 0.
                && matches!(self.motion, Motion::Descend { .. } | Motion::Track)
            {
                let lag = (last - tilt) * (-seconds / planet.gimbal_seconds).exp();
                tilt += lag.min(clearance * 0.75);
            }
            self.inclination = Some(tilt);
            pose(tilt)
        } else {
            let distance = self.distance * (1.55 / aspect).max(1.);
            Transform {
                position: self.at + radial * Vec3::Z * distance,
                rotation: radial,
                scale: Vec3::ONE,
            }
        }
    }
    pub fn turn(&mut self, motion: Vec2, height: u32) {
        let (rate, min_pitch) = if let Some(planet) = self.planet {
            ((self.distance / planet.radius).min(3.5), -1.57)
        } else {
            (3.5, 0.14)
        };
        let delta = motion * (rate / height.max(1) as f32);
        self.yaw -= delta.x;
        self.pitch = (self.pitch + delta.y).clamp(min_pitch, 1.57);
    }
    pub fn zoom(&mut self, lines: f32, sim: &Experiment, size: [u32; 2]) {
        let factor = (-0.115 * lines).exp();
        if let Some(planet) = self.planet {
            let radius = planet.radius;
            let old = self.pick(sim, size);
            self.motion = Motion::Probe;
            self.distance =
                (self.distance * factor).clamp(planet.range[0] * radius, planet.range[1] * radius);
            // Reproject after the change in pitch. Use shortest longitude
            // offsets, even when the pointer moves across the date line.
            if let Some(a) = old {
                for _ in 0..3 {
                    let Some(b) = self.pick(sim, size) else {
                        break;
                    };
                    let delta = (a - b) / radius;
                    self.yaw += delta.x.sin().atan2(delta.x.cos());
                    self.pitch = (self.pitch - delta.y).clamp(-1.57, 1.57);
                    if delta.length_squared() < 1e-12 {
                        break;
                    }
                }
            }
        } else {
            self.distance = (self.distance * factor).clamp(0.26, 2.8);
        }
    }
    /// Trace only the probe ray. Bisect its first crossing of the height
    /// profile instead of projecting through ridges onto the floor.
    pub fn pick(&mut self, sim: &Experiment, size: [u32; 2]) -> Option<Vec2> {
        let camera = self.pose(size, sim, 0.);
        let pixels = Vec2::from_array(size.map(|v| v as f32));
        let ndc = (self.cursor? * 2. - pixels) * Vec2::new(1., -1.) / pixels.y;
        let xy = ndc * (0.5 * FOV_DEGREES.to_radians()).tan();
        let dir = camera.rotation * xy.extend(-1.).normalize();
        let eye = camera.position;
        let grid = sim.surface().grid;
        let end = grid.end();
        let (mut t, limit) = if let Some(planet) = self.planet {
            let r = planet.radius;
            let closest = -eye.dot(dir);
            // Start well outside the nozzle. A miss never traverses the
            // entire atlas or reaches the far hemisphere.
            let extent = 2. * r;
            let det = extent * extent - (eye + dir * closest).length_squared();
            if det < 0. {
                return None;
            }
            ((closest - det.sqrt()).max(0.), closest)
        } else {
            (0., eye.length() + end.length() + 1.)
        };
        let mut stride = grid.spacing * 0.8;
        let local = |t: f32| grid.local(eye + dir * t);
        while t < limit {
            let p = local(t);
            if self.planet.is_none() && p.y < CUT {
                break;
            }
            let inside = self.planet.is_some()
                || (p.xz().cmpge(grid.origin).all() && p.xz().cmple(end).all());
            if inside && p.y <= sim.height(p.xz()) {
                let mut lo = t - stride;
                for _ in 0..7 {
                    let mid = (t + lo) * 0.5;
                    let q = local(mid);
                    if q.y > sim.height(q.xz()) {
                        lo = mid;
                    } else {
                        t = mid;
                    }
                }
                let hit = local(t).xz();
                return Some(if self.planet.is_some() {
                    hit
                } else {
                    hit.clamp(grid.origin, end)
                });
            }
            if self.planet.is_some() {
                stride = (self.distance.max(t) * 0.018).min(grid.spacing * 0.5);
            }
            t += stride;
        }
        None
    }
}
