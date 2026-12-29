//! Offline dense local TRS and morph weights → stand-alone V5 clip.
//! The input module reads tool jobs. The optimizer only takes typed, dense data.
use anyhow::{Context, Result, bail, ensure};
use std::time::Duration;
use vela::{
    glam::{Mat4, Vec3, Vec4},
    time::Instant,
};
use vela_animation::{
    Channel, Local, Pose,
    archive::{Primitive, v5 as v},
};

pub mod cache;
pub mod encode;
pub mod fit;
pub mod input;
pub mod surface;
pub use cache::BakeCache;
pub use surface::{ErrorStats, Measurement};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fallback {
    Reject,
    Raw,
}

#[derive(Clone, Debug)]
pub struct Options {
    pub max_surface_mm: f32,
    /// None selects one quarter of max_surface_mm.
    pub rms_surface_mm: Option<f32>,
    pub validation_hz: u32,
    /// None targets a second and also tries one block for clips up to two seconds.
    pub intervals: Option<u32>,
    /// Opt in to surface-only pruning. Explicit protected joints always win.
    pub allow_omissions: bool,
    pub protected: Vec<u16>,
    /// Distance to each of six axis probes in joint space, before inherited scaling.
    pub arm_m: f32,
    /// Per-joint overrides in metres. An override also protects the joint and its ancestors.
    pub arms: Vec<(u16, f32)>,
    /// None uses the same maximum and RMS as the real surface.
    pub protected_mm: Option<f32>,
    pub protected_rms_mm: Option<f32>,
    pub fallback: Fallback,
    pub max_passes: u8,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            max_surface_mm: 0.1,
            rms_surface_mm: None,
            validation_hz: 240,
            intervals: None,
            allow_omissions: false,
            protected: Vec::default(),
            arm_m: 0.30,
            arms: Vec::default(),
            protected_mm: None,
            protected_rms_mm: None,
            fallback: Fallback::Raw,
            max_passes: 10,
        }
    }
}
impl Options {
    pub fn attachment_max(&self) -> f32 {
        self.protected_mm.unwrap_or(self.max_surface_mm)
    }
    pub fn attachment_rms(&self) -> f32 {
        self.protected_rms_mm.unwrap_or_else(|| self.rms())
    }
    pub fn rms(&self) -> f32 {
        self.rms_surface_mm.unwrap_or(self.max_surface_mm / 4.)
    }
}
#[derive(Clone, Copy)]
pub struct Dense<'a> {
    pub name: &'a str,
    pub rate: [u32; 2],
    /// Frame-major. Each frame covers every joint and every morph weight in rig order.
    pub locals: &'a [Local],
    pub weights: &'a [f32],
    pub seamless: bool,
    /// Indices of first keys after edits. Only the secondary statistic excludes their interiors.
    pub cuts: &'a [u32],
}
pub struct Baked {
    pub bytes: Vec<u8>,
    pub coverage: v::Coverage,
    /// Moving source tracks stored as one value throughout the clip. Still present on disk.
    pub constant_channels: Vec<v::Target>,
    pub measured: Measurement,
    pub raw: bool,
    /// Grid candidates decoded, including those rejected by the attachment pass.
    pub passes: u8,
    /// Preparation, fitting, codec and final output, excluding cache-key hashing.
    pub planning: Duration,
    /// Protected chains and full surface traversals, across all attempts.
    pub validation: Duration,
    pub rms_budget_mm: f32,
    pub key: v::Id,
}
pub struct Job<'a> {
    pub asset: &'a v::Asset,
    pub input: Dense<'a>,
    pub options: &'a Options,
    pub grid: v::Grid,
    pub subdivisions: u32,
}
pub fn static_asset(surface: &v::Prepared) -> Result<v::Asset> {
    let limits = v::Limits::default();
    ensure!(
        surface
            .sections
            .iter()
            .all(|s| matches!(s.key.tag, v::RIG | v::SKIN | v::MESH)),
        "expected static sections only"
    );
    let prefix = surface.prefix(limits)?;
    let len = u64::from_le_bytes(prefix[8..16].try_into()?);
    let h = v::Header::read(&prefix, len, limits)?;
    let ix = v::Index::from_toc(h, &prefix[v::HEADER..], limits)?;
    let asset = v::Asset::collect(&ix, None, v::Access::default(), |i, e| {
        surface
            .sections
            .get(i)
            .map(|s| s.bytes.as_slice())
            .ok_or(e.start().error("missing section"))
    })?;
    ensure!(!asset.meshes.is_empty(), "MissingSurface");
    Ok(asset)
}

impl<'a> Job<'a> {
    pub fn new(asset: &'a v::Asset, input: Dense<'a>, options: &'a Options) -> Result<Self> {
        let s = &asset.rig.skeleton;
        let n = s.joints.len();
        let frames = input.locals.len().checked_div(n).context("empty rig")?;
        ensure!(
            frames >= 2
                && input.locals.len() == frames * n
                && frames.checked_mul(s.weights.len()) == Some(input.weights.len()),
            "dense TRS/weight shape"
        );
        let [p, q] = input.rate;
        ensure!(p > 0 && q > 0, "invalid sample rate");
        let intervals = options
            .intervals
            .unwrap_or_else(|| (f64::from(p) / f64::from(q)).round().max(1.) as u32);
        let grid = v::Grid {
            frames: frames.try_into()?,
            numerator: p,
            denominator: q,
            intervals,
            tracks: Vec::default(),
        };
        grid.check(v::Key::clip(1).at(0))?;
        ensure!(
            input.name.len() <= 4096 && !input.name.contains('\0'),
            "invalid clip name"
        );
        ensure!(
            input.cuts.windows(2).all(|a| a[0] < a[1])
                && input.cuts.iter().all(|&f| f > 0 && f < grid.frames),
            "invalid cut list"
        );
        ensure!(
            input.locals.iter().all(|x| x.translation.is_finite()
                && x.rotation.is_normalized()
                && x.scale.is_finite())
                && input.weights.iter().all(|x| x.is_finite()),
            "invalid dense sample"
        );
        ensure!(
            [
                options.max_surface_mm,
                options.rms(),
                options.attachment_max(),
                options.attachment_rms()
            ]
            .iter()
            .all(|&x| x.is_finite() && x >= 0.)
                && options.max_passes > 0
                && options.validation_hz >= 240,
            "invalid error budget, passes or validation frequency"
        );
        ensure!(
            options.protected.iter().all(|&i| (i as usize) < n),
            "protected joint outside rig"
        );
        let mut seen = vec![false; n];
        ensure!(
            options.arm_m.is_finite() && options.arm_m > 0.,
            "invalid attachment length"
        );
        for &(j, arm) in &options.arms {
            let slot = seen
                .get_mut(j as usize)
                .context("attachment joint outside rig")?;
            ensure!(
                !*slot && arm.is_finite() && arm > 0.,
                "invalid or duplicate attachment length"
            );
            *slot = true;
        }
        if input.seamless {
            for (a, b) in input.locals[..n]
                .iter()
                .zip(&input.locals[(frames - 1) * n..])
            {
                ensure!(
                    a.translation == b.translation
                        && a.scale == b.scale
                        && (a.rotation == b.rotation || a.rotation == -b.rotation),
                    "source loop seam"
                );
            }
            let w = s.weights.len();
            ensure!(
                input.weights[..w] == input.weights[(frames - 1) * w..],
                "source morph seam"
            );
        }
        let subdivisions = (u64::from(options.validation_hz) * u64::from(q))
            .div_ceil(u64::from(p))
            .max(10)
            .try_into()?;
        Ok(Self {
            asset,
            input,
            options,
            grid,
            subdivisions,
        })
    }
    pub fn seconds(&self, frame: u32) -> f64 {
        f64::from(frame) * f64::from(self.grid.denominator) / f64::from(self.grid.numerator)
    }
    pub fn hz(&self) -> f32 {
        (f64::from(self.subdivisions) * f64::from(self.grid.numerator)
            / f64::from(self.grid.denominator)) as f32
    }
    pub fn sample_source(&self, seconds: f64, pose: &mut Pose) -> Result<()> {
        ensure!(
            std::sync::Arc::ptr_eq(&pose.skeleton, &self.asset.rig.skeleton)
                && pose.local.len() == self.asset.rig.skeleton.joints.len()
                && pose.weights.len() == self.asset.rig.skeleton.weights.len(),
            "source pose does not match rig"
        );
        let at = self.grid.position(seconds, false)?;
        let frame = at.block as usize * self.grid.intervals as usize + at.frame;
        let u = at.fraction;
        let n = pose.local.len();
        for (i, p) in pose.local.iter_mut().enumerate() {
            let a = self.input.locals[frame * n + i];
            let b = self.input.locals[(frame + 1) * n + i];
            *p = if u == 0. {
                a
            } else if u == 1. {
                b
            } else {
                Local {
                    translation: a.translation.lerp(b.translation, u),
                    rotation: a.rotation.slerp(b.rotation, u),
                    scale: a.scale.lerp(b.scale, u),
                }
            };
        }
        let n = pose.weights.len();
        for (i, x) in pose.weights.iter_mut().enumerate() {
            let a = self.input.weights[frame * n + i];
            let b = self.input.weights[(frame + 1) * n + i];
            *x = a * (1. - u) + b * u;
        }
        Ok(())
    }
}
/// Validate the static bundle and return one external clip. No cache or I/O is implicit.
pub fn bake(surface: &v::Prepared, input: Dense<'_>, options: &Options) -> Result<Baked> {
    let key = cache::key(surface, input, options);
    run(surface, input, options, key)
}
pub fn run(
    surface: &v::Prepared,
    input: Dense<'_>,
    options: &Options,
    key: v::Id,
) -> Result<Baked> {
    let start = Instant::now();
    let asset = static_asset(surface)?;
    let mut baked = bake_on(&asset, input, options, key)?;
    baked.planning = start.elapsed().saturating_sub(baked.validation);
    Ok(baked)
}

/// Reuse one validated static asset for a batch of dense clips.
pub fn bake_on(asset: &v::Asset, input: Dense<'_>, options: &Options, key: v::Id) -> Result<Baked> {
    let start = Instant::now();
    let job = Job::new(asset, input, options)?;
    let mut plan = fit::Plan::new(&job)?;
    let mut validation = Duration::ZERO;
    let mut raw = options.max_surface_mm == 0.
        || options.rms() == 0.
        || (!plan.coverage.protected.is_empty()
            && (options.attachment_max() == 0. || options.attachment_rms() == 0.));
    let mut passes = 0;
    // Joint and vertex estimates take the larger penalty per channel. Start with
    // a cheaper proposal for the two populations. Both measured limits stay fixed.
    let mut precision = if plan.coverage.protected.is_empty() {
        1.
    } else {
        2.
    };
    let mut checked: Vec<Vec<u8>> = Vec::with_capacity(options.max_passes as usize);
    if !raw && !plan.select(precision) {
        ensure!(
            options.fallback == Fallback::Raw,
            "BudgetUnreachable: channel range or attachment precision"
        );
        raw = true;
    }
    loop {
        // Different estimates can yield the same allocation. Never rescan its vertices.
        if !raw {
            let rates: Vec<_> = plan.tracks.iter().map(|t| t.descriptor.exponent).collect();
            if checked.contains(&rates) {
                if precision > 0. && plan.select(0.) {
                    precision = 0.;
                    continue;
                }
                ensure!(
                    options.fallback == Fallback::Raw,
                    "BudgetUnreachable: exhausted distinct allocations"
                );
                raw = true;
            } else {
                checked.push(rates);
            }
        }
        let mut encoded = encode::prepare(&job, &plan, raw)?;
        let decoded = encoded.decode(&asset.rig)?;
        let check = Instant::now();
        let protection = surface::Protection::check(&job, &decoded)?;
        if !raw {
            passes += 1;
        }
        if protection.stats.max_mm > options.attachment_max()
            || protection.stats.rms_mm > f64::from(options.attachment_rms())
        {
            validation += check.elapsed();
            if !raw && passes < options.max_passes {
                if protection.stats.rms_mm <= f64::from(options.attachment_rms())
                    && surface::improve(
                        &job,
                        &mut plan,
                        &decoded,
                        surface::Worst::Probe(protection),
                    )?
                {
                    continue;
                }
                precision *= 0.49;
                if plan.select(precision) {
                    continue;
                }
            }
            ensure!(
                !raw && options.fallback == Fallback::Raw,
                "BudgetUnreachable: protected joint {}, t={}, max {} mm, RMS {} mm",
                protection.joint,
                protection.seconds,
                protection.stats.max_mm,
                protection.stats.rms_mm
            );
            raw = true;
            continue;
        }
        let mut measured = surface::measure(&job, &decoded)?;
        measured.protection = protection;
        validation += check.elapsed();
        if measured.all.max_mm <= options.max_surface_mm
            && measured.all.rms_mm <= f64::from(options.rms())
        {
            let bytes = encoded.finish(&job, &measured)?;
            return Ok(Baked {
                bytes,
                coverage: encoded.clip.coverage,
                constant_channels: plan.constants(&decoded)?,
                measured,
                raw,
                passes,
                planning: start.elapsed().saturating_sub(validation),
                validation,
                rms_budget_mm: options.rms(),
                key,
            });
        }
        if raw || (passes >= options.max_passes && options.fallback == Fallback::Reject) {
            bail!(
                "BudgetUnreachable: max {} mm, RMS {} mm, mesh {}, vertex {}, t={}",
                measured.all.max_mm,
                measured.all.rms_mm,
                measured.mesh,
                measured.vertex,
                measured.seconds
            );
        }
        if passes < options.max_passes {
            if measured.all.rms_mm <= f64::from(options.rms())
                && surface::improve(&job, &mut plan, &decoded, surface::Worst::Vertex(measured))?
            {
                continue;
            }
            precision *= 0.49;
            if plan.select(precision) {
                continue;
            }
        }
        ensure!(options.fallback == Fallback::Raw, "BudgetUnreachable");
        raw = true;
    }
}
