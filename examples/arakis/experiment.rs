use super::planet::Planet;
use anyhow::{Context, Result};
use std::{collections::VecDeque, time::Duration};
use vela::{
    glam::{Vec2, Vec3},
    gpu::sand::{GrainPacket, Spray},
    prelude::{App, Plugin, Stage, World},
    sand::{DynamicSand, Grid, Kind, Mixture, Pour, Rain, Slide, StaticSand, Step},
    time::Instant,
};

pub const HZ: u32 = 60;
pub const WIDTH: f32 = 0.75;
pub const DEPTH: f32 = 0.50;
pub const CUT: f32 = -0.021;
pub const CONTOUR: f32 = 0.01;

pub const NAMES: [&str; Kind::ALL.len()] = [
    "SAND", "FINE", "COARSE", "GRAVEL", "SILT", "LOAM", "CLAY", "BASALT",
];
#[derive(Clone, Copy, Debug, Default)]
pub struct Samples {
    /// A HUD selection only overrides the first nozzle, not the reference
    /// pours of other specimens when switching between experiments.
    pub primary: Option<Kind>,
    pub feeds: Option<[Kind; 3]>,
    pub diameters_mm: [Option<f32>; Kind::ALL.len()],
}
impl Samples {
    pub fn kinds(self, scene: Specimen) -> [Kind; 3] {
        let mut kinds = self.feeds.unwrap_or(match scene {
            Specimen::Dunes => [Kind::Fine, Kind::Coarse, Kind::Basalt],
            Specimen::Compare => [Kind::Fine, Kind::Sand, Kind::Clay],
            Specimen::Flume => [Kind::Fine; 3],
            Specimen::Planet => [Kind::Coarse; 3],
            _ => [Kind::Sand; 3],
        });
        if let Some(kind) = self.primary {
            kinds[0] = kind;
        }
        kinds
    }
    pub fn mixture(self) -> Mixture {
        let mut mix = Mixture::default();
        for (material, mm) in mix.materials.iter_mut().zip(self.diameters_mm) {
            if let Some(mm) = mm {
                material.diameter = [mm * 0.001; 2];
            }
        }
        mix
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Specimen {
    #[default]
    Planet,
    Dunes,
    Cone,
    Flume,
    Static,
    Compare,
}
impl Specimen {
    pub fn name(self) -> &'static str {
        match self {
            Self::Planet => "ORBITAL SURVEY",
            Self::Dunes => "DUNE FIELD",
            Self::Cone => "ANGLE OF REPOSE",
            Self::Flume => "SPLIT CHANNEL",
            Self::Static => "AEOLIAN RELIEF",
            Self::Compare => "EQUAL VOLUME",
        }
    }
    /// Bedrock and old, cemented sand. Curved asymmetric crests, lee faces
    /// and transverse ripples are only synthesised at specimen construction.
    pub fn relief(self, point: Vec2, fixed: Kind) -> (f32, u8) {
        let Vec2 { x, y: z } = point;
        let wind = 0.013 * (19. * x + 7. * z).sin() + 0.007 * (29. * z - 13. * x).sin();
        let ripple = |u: f32| {
            let wave = (u * 438. + 0.68 * (84. * x + 65. * z).sin()).cos();
            (wave + 0.24 * (2. * wave * wave - 1.)) * 0.00056
        };
        if matches!(self, Self::Cone | Self::Compare) {
            let radius = if self == Self::Cone {
                point.length()
            } else {
                Vec2::new(x - (x / NOZZLE_PITCH).round() * NOZZLE_PITCH, z).length()
            };
            let ring = ((radius / 0.025).fract() - 0.5).abs();
            let shade = if ring > 0.464 { 207 } else { 94 };
            return (0.004, Kind::Basalt.grain(shade));
        }
        if self == Self::Flume {
            let u = x + 0.024 * (21. * z).sin();
            let gate = (1. - (u / 0.365).powi(4)).max(0.).powi(2);
            let ramp = (0.069 - z * 0.94 + u * u * 0.85).clamp(0., 0.196);
            let rib = |x0: f32, z0: f32| {
                let v = Vec2::new((x - x0) * 1.36, (z - z0) * 0.84);
                0.056 * (-v.length_squared() / 0.00165).exp()
            };
            let divide = rib(0., -0.062) + rib(-0.087, 0.033) + rib(0.087, 0.033);
            let h = 0.008 + (ramp + divide) * gate + 0.4 * ripple(x + wind);
            return (
                h,
                Kind::Silt.grain((69. + 2920. * divide + 650. * wind) as u8),
            );
        }
        // A rounded upwind shoulder and a sharp, much steeper slip face.
        let ridge = |cx: f32, cz: f32, rise: f32, bend: f32, skew: f32| {
            let dx = x - cx;
            let dz = z - cz + dx * (skew + bend * dx) + 0.55 * wind;
            let u = dz * (if dz > 0. { 1.16 } else { 0.62 });
            let d = (u * u + 0.000013).sqrt() + dx * dx * 1.23;
            rise * (-d * (0.77 / rise)).exp()
        };
        let a = ridge(-0.105, -0.043, 0.134, -1.45, 0.21);
        let b = ridge(0.205, -0.106, 0.099, 1.82, -0.28);
        let c = ridge(0.122, 0.119, 0.065, -1.8, 0.25);
        let d = ridge(-0.31, 0.111, 0.059, 0.9, -0.66);
        let merge = |a: f32, b: f32| a.max(b) + (0.023 - (a - b).abs()).max(0.).powi(2) / 0.092;
        let h = merge(merge(a, b), merge(c, d));
        let phase = z - x * 0.29 + wind + 0.12 * h;
        let r = ripple(phase) * (0.52 + 0.48 * (64. * z + 27. * x).sin());
        let shade = 64. + 910. * h + 22. * (x * 19. + z * 31. + 10. * wind).sin() + r * 15800.;
        (h + r + 0.003, fixed.grain(shade as u8))
    }
}

#[derive(Clone, Copy)]
pub struct Detail {
    pub columns: u32,
    pub meridians: u32,
    /// Each level refines the active site rather than the whole planet.
    pub levels: u32,
    pub refinement: u32,
    pub window_cells: u32,
    pub planet: Planet,
    pub parcels: u32,
    pub traces: usize,
    pub sweeps: u32,
    pub budget: usize,
    pub spray: Spray,
}
impl Default for Detail {
    fn default() -> Self {
        Self {
            columns: 384,
            meridians: 1024,
            levels: 3,
            refinement: 7,
            window_cells: 240,
            planet: Planet::default(),
            parcels: 56,
            traces: 128,
            sweeps: 4,
            budget: 3000,
            spray: Spray {
                copies: 22,
                ..Spray::default()
            },
        }
    }
}
impl Detail {
    pub fn stress() -> Self {
        Self {
            columns: 1152,
            meridians: 2048,
            window_cells: 480,
            parcels: 192,
            traces: 640,
            sweeps: 5,
            budget: 15000,
            spray: Spray {
                copies: 72,
                ..Spray::default()
            },
            ..Self::default()
        }
    }
    pub fn grid(self, scene: Specimen) -> Grid {
        if scene == Specimen::Planet {
            return Grid::globe(self.meridians, self.planet.radius);
        }
        Grid {
            size: [self.columns + 1, self.columns * 2 / 3 + 1],
            origin: -0.5 * Vec2::new(WIDTH, DEPTH),
            spacing: WIDTH / self.columns as f32,
            ..Grid::default()
        }
    }
    pub fn air_capacity(self) -> usize {
        // Three emitters and half a second of flight, including headroom for dragging.
        (self.parcels * 3 * HZ / 2) as usize
    }
    pub fn trace_capacity(self) -> usize {
        self.traces * ((self.spray.lifetime * HZ as f32).ceil() as usize + 1)
    }
}

#[derive(Clone, Copy)]
pub struct Trace {
    pub event: Slide,
    pub tick: u32,
    pub seed: u32,
}

pub const NOZZLE_PITCH: f32 = 0.235;

/// A fraction of an orbital column can exceed an entire ground-level
/// pour. Leave both nozzle and deposited fractions at their own scale.
#[derive(Clone, Copy, Default)]
pub struct Carry {
    pub pending: f64,
    pub deposited: u64,
}

pub struct Flow {
    pub sand: DynamicSand,
    pub rain: Rain,
    pub feeders: [Pour; 3],
    pub traces: VecDeque<Trace>,
    pub candidates: Vec<Trace>,
    pub rejected: u64,
    pub issued: u64,
    /// Coarser levels sleep while a smaller brush is in use, outermost first.
    pub parents: Vec<DynamicSand>,
    pub carries: Vec<Carry>,
    /// One shared staging buffer for newly uncovered strips at any level.
    pub staging: Vec<i32>,
    pub focus_point: Vec2,
    /// Canonical cubic metres per finest-grid unit, independent of zoom.
    pub unit_volume: f64,
}
impl Flow {
    pub fn new(bed: StaticSand, detail: Detail, scene: Specimen, samples: Samples) -> Result<Self> {
        let rates = match scene {
            Specimen::Planet => [0.; 3], // The planetary brush sets its own scale.
            Specimen::Cone => [138., 0., 0.],
            Specimen::Flume => [160., 0., 0.],
            Specimen::Compare => [72.; 3],
            _ => [96., 60., 32.],
        };
        let kinds = samples.kinds(scene);
        let feeders = std::array::from_fn(|i| Pour {
            nozzle: Vec3::Y * 0.46,
            velocity: -Vec3::Y,
            radius: 0.0058 * (rates[i] as f32 / 96.).sqrt(),
            spread: 0.029,
            rate: rates[i] * 1e-6,
            pigment: kinds[i].grain(210),
            parcels_per_tick: detail.parcels,
            ..Pour::default()
        });
        let levels = if scene == Specimen::Planet {
            detail.levels
        } else {
            0
        };
        let units = u64::from(detail.refinement).pow(3 * levels);
        let unit_volume = bed.grid.unit_volume() / units as f64;
        let mut rain = Rain::with_capacity(detail.air_capacity());
        rain.runout = detail.columns / 3;
        Ok(Self {
            sand: DynamicSand::new(bed, samples.mixture()).context("invalid sand bed")?,
            rain,
            feeders,
            traces: VecDeque::with_capacity(detail.trace_capacity()),
            candidates: Vec::with_capacity(detail.traces),
            issued: 0,
            rejected: 0,
            parents: Vec::with_capacity(levels as usize),
            carries: vec![Carry::default(); levels as usize],
            staging: Vec::with_capacity(if levels == 0 {
                0
            } else {
                (detail.window_cells as usize + 1).pow(2)
            }),
            focus_point: detail.planet.station * detail.planet.radius,
            unit_volume,
        })
    }
    pub fn positions(scene: Specimen, planet: Planet, time: f32) -> [Vec2; 3] {
        match scene {
            Specimen::Planet => [planet.pour(time); 3],
            Specimen::Cone => [Vec2::ZERO; 3],
            Specimen::Compare => [-Vec2::X * NOZZLE_PITCH, Vec2::ZERO, Vec2::X * NOZZLE_PITCH],
            Specimen::Flume => [Vec2::new(0.029 * (1.6 * time).sin(), -0.124); 3],
            _ => [
                Vec2::new(
                    -0.114 + 0.039 * (0.57 * time).sin(),
                    -0.045 + 0.009 * (0.73 * time).cos(),
                ),
                Vec2::new(
                    0.17 + 0.033 * (0.45 * time + 1.8).cos(),
                    -0.089 + 0.017 * (0.68 * time).cos(),
                ),
                Vec2::new(0.056 + 0.061 * (0.51 * time - 0.84).sin(), 0.116),
            ],
        }
    }
    /// Reservoir sampling gives large and small avalanches a fixed render
    /// budget. It never drops physical volume or truncates solver work.
    pub fn integrate(&mut self, detail: Detail, tick: u32) -> Step {
        let dt = 1. / HZ as f32;
        let mut count = 0_u32;
        self.candidates.clear();
        let mut record = |event: Slide| {
            count += 1;
            let seed = (tick.wrapping_mul(0x9e37_79b9) ^ count).wrapping_mul(0x85eb_ca6b);
            let sample = Trace { event, tick, seed };
            if self.candidates.len() < detail.traces {
                self.candidates.push(sample);
            } else {
                let slot = ((u64::from(seed ^ (seed >> 16)) * u64::from(count)) >> 32) as usize;
                if let Some(s) = self.candidates.get_mut(slot) {
                    *s = sample;
                }
            }
        };
        self.rejected += self.rain.advance(&mut self.sand, dt, &mut record);
        let mut result = Step::default();
        for _ in 0..detail.sweeps {
            let step = self.sand.step(detail.budget, &mut record);
            result.visited += step.visited;
            result.transfers += step.transfers;
            result.moved += step.moved;
            if self.sand.frontier.is_empty() {
                break;
            }
        }
        result.visited += count as usize - result.transfers;
        result.transfers = count as usize;
        while self
            .traces
            .front()
            .is_some_and(|t| tick.wrapping_sub(t.tick) as f32 * dt >= detail.spray.lifetime)
        {
            self.traces.pop_front();
        }
        self.traces.extend(self.candidates.iter().copied());
        result
    }
    pub fn stream(&self, tick: u32, output: &mut Vec<GrainPacket>) {
        let grid = self.sand.surface.grid;
        output.extend(self.rain.parcels.iter().map(|p| GrainPacket {
            center: p.position.to_array(),
            pigment: u32::from(p.pigment),
            motion: p.velocity.to_array(),
            seed: p.id,
        }));
        output.extend(self.traces.iter().map(|t| {
            let p = grid.position(t.event.from);
            let mut d = (grid.position(t.event.to) - p) / grid.spacing;
            if d.x.abs() > 1.5 {
                d.x = -d.x.signum();
            }
            let age = (tick.wrapping_sub(t.tick) as f32 + 0.5) / HZ as f32;
            GrainPacket {
                center: [p.x, 0., p.y],
                pigment: u32::from(t.event.pigment),
                motion: [d.x, age, d.y],
                seed: t.seed,
            }
        }));
    }
}

pub enum Layer {
    Fixed(StaticSand),
    Live(Box<Flow>),
}

pub struct Experiment {
    pub scene: Specimen,
    pub detail: Detail,
    pub layer: Layer,
    pub elapsed: Duration,
    pub step: Step,
    pub tick: u32,
    pub feeding: bool,
    pub manual: Option<Vec2>,
    pub rate: f64,
    pub stop: Option<f32>,
    pub samples: Samples,
    /// Camera-to-focus range in metres. Plates never depend on the camera.
    pub range: f32,
    /// Arc coordinates of the camera focus. With the gate closed the fine
    /// windows follow the viewer instead of the nozzle.
    pub viewer: Vec2,
    /// After manual navigation keep the automatic pour under the camera.
    pub probe: bool,
    pub path_seconds: f32,
}
impl Experiment {
    pub fn new(
        scene: Specimen,
        detail: Detail,
        stop: Option<f32>,
        samples: Samples,
        range: f32,
    ) -> Result<Self> {
        let fixed = scene == Specimen::Static;
        let mineral = if fixed {
            samples.kinds(scene)[0]
        } else {
            Kind::Sand
        };
        let grid = detail.grid(scene);
        let bed = StaticSand::new(grid, |p| {
            if scene == Specimen::Planet {
                detail.planet.terrain(grid, p)
            } else {
                scene.relief(p, mineral)
            }
        })
        .context("invalid relief")?;
        let layer = if fixed {
            Layer::Fixed(bed)
        } else {
            Layer::Live(Box::new(Flow::new(bed, detail, scene, samples)?))
        };
        let mut sim = Self {
            scene,
            detail,
            layer,
            elapsed: Duration::ZERO,
            step: Step::default(),
            tick: 0,
            feeding: !fixed,
            manual: None,
            rate: 1.,
            stop,
            samples,
            range,
            viewer: detail.planet.station * detail.planet.radius,
            probe: false,
            path_seconds: 0.,
        };
        // Start mid-flight, not with a blank plate. The optional timed run
        // instead starts dry so the sample volume can be reproduced exactly.
        if !fixed && stop.is_none() {
            for _ in 0..HZ / 2 {
                sim.advance();
            }
        }
        Ok(sim)
    }
    /// Switch the primary feed. Keep in-flight packets, the existing pile and
    /// the other reference feeds in the equal-volume run intact.
    pub fn select(&mut self, kind: Kind) {
        self.samples.primary = Some(kind);
        if let Layer::Live(flow) = &mut self.layer {
            flow.feeders[0].pigment = kind.grain(210);
        }
    }
    pub fn surface(&self) -> &StaticSand {
        match &self.layer {
            Layer::Fixed(s) => s,
            Layer::Live(f) => &f.parents.first().unwrap_or(&f.sand).surface,
        }
    }
    pub fn volume(&self) -> f64 {
        match &self.layer {
            Layer::Fixed(_) => 0.,
            Layer::Live(f) => f.deposited(self.detail) as f64 * f.unit_volume,
        }
    }
    pub fn rate(&self) -> f64 {
        let planet = self.detail.planet;
        match &self.layer {
            Layer::Fixed(_) => 0.,
            Layer::Live(_) if self.scene == Specimen::Planet => {
                planet.rate(planet.brush(self.range)) * self.rate
            }
            Layer::Live(flow) => flow.feeders.iter().map(|p| p.rate).sum::<f64>() * self.rate,
        }
    }
    pub fn advance(&mut self) {
        let Layer::Live(flow) = &mut self.layer else {
            return;
        };
        let seconds = self.tick as f32 / HZ as f32;
        if self.stop.is_some_and(|t| seconds >= t) {
            self.feeding = false;
        }
        if !self.feeding
            && self.manual.is_none()
            && flow.rain.parcels.is_empty()
            && flow.traces.is_empty()
            && flow.sand.frontier.is_empty()
        {
            self.step = Step::default();
            self.elapsed = Duration::ZERO;
            if self.scene == Specimen::Planet {
                let start = Instant::now();
                flow.focus(self.detail, self.samples, self.viewer, self.range);
                self.elapsed = start.elapsed();
            }
            return;
        }
        let start = Instant::now();
        self.tick = self.tick.wrapping_add(1);
        if self.feeding || self.manual.is_some() {
            let planet = self.detail.planet;
            let path = Flow::positions(self.scene, planet, self.path_seconds);
            let mut point = self.manual;
            if self.scene == Specimen::Planet {
                let scale = planet.brush(self.range);
                let aim = point.unwrap_or(if self.probe { self.viewer } else { path[0] });
                let site = flow.focus(self.detail, self.samples, aim, self.range);
                flow.nozzle(planet, scale, site);
                point = Some(site);
                if self.manual.is_none() && !self.probe {
                    self.path_seconds += scale / HZ as f32;
                }
            } else {
                self.path_seconds = self.tick as f32 / HZ as f32;
            }
            let multiplier = flow.multiplier(self.detail);
            for (i, (outlet, target)) in flow.feeders.iter_mut().zip(path).enumerate() {
                if i != 0 && point.is_some() {
                    break;
                }
                let p = point.unwrap_or(target);
                outlet.nozzle.x = p.x;
                outlet.nozzle.z = p.y;
                let nominal = outlet.rate;
                outlet.rate *= self.rate;
                flow.issued += multiplier
                    * flow
                        .rain
                        .emit(flow.sand.surface.grid, outlet, 1. / HZ as f32);
                outlet.rate = nominal;
            }
        }
        self.step = flow.integrate(self.detail, self.tick);
        self.elapsed = start.elapsed();
    }
    pub fn fixed(world: &mut World) {
        if let Some(s) = world.resources.get_mut::<Self>() {
            s.advance();
        }
    }
}
impl Plugin for Experiment {
    fn build(self, app: &mut App) {
        app.schedule.fixed = Duration::from_secs_f64(1. / f64::from(HZ));
        app.world.resources.insert(self);
        app.add_system(Stage::FixedUpdate, Self::fixed);
    }
}
