//! Choose among uniform subgrids. All error tests use the original clock.
use super::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KeyRate {
    #[default]
    Auto,
    Source,
    /// A whole number of Hz on a nested grid with the same final time.
    Hz(u32),
}

/// Provenance supplied by the tool. A clock rate alone cannot distinguish these.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InputKind {
    /// Original keys, including low-rate authored animation. Auto retains each key.
    Keys,
    /// Evaluated poses available for decimation.
    #[default]
    Samples,
    /// The exporter knows that intermediate motion was missed.
    Sparse,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RateReport {
    pub source: [u32; 2],
    pub stored: [u32; 2],
    pub grids: usize,
    pub full_checks: usize,
    pub input_kind: InputKind,
}
impl RateReport {
    pub fn warning(&self) -> Option<&'static str> {
        (self.input_kind == InputKind::Sparse).then_some("Sparse input declared by exporter. Error against supplied samples excludes missing motion.")
    }
}

/// Integer decimation retains original samples, including both endpoints.
/// Do not move an edit onto a different interval.
pub fn grids(job: &Job<'_>) -> Result<Vec<(usize, v::Grid)>> {
    let [p, q] = job.input.rate;
    job.grid.check(v::Key::clip(1).at(0))?;
    ensure!(
        [p, q] == [job.grid.numerator, job.grid.denominator],
        "source rate mismatch"
    );
    let mut out = Vec::with_capacity((p / q).max(1) as usize);
    let choice = job.options.key_rate;
    let preserve = job.options.input_kind != InputKind::Samples;
    if choice != KeyRate::Auto || preserve || !job.input.cuts.is_empty() {
        if matches!(choice, KeyRate::Auto | KeyRate::Source) || choice == KeyRate::Hz(p) && q == 1 {
            out.push((1, job.grid.clone()));
            return Ok(out);
        }
        ensure!(
            job.input.cuts.is_empty(),
            "key_rate: cannot thin across cuts"
        );
    }
    for step in 1..=(p / q).max(1) {
        if !(job.grid.frames - 1).is_multiple_of(step) || !p.is_multiple_of(step) {
            continue;
        }
        let hz = p / step;
        if let KeyRate::Hz(want) = choice
            && (q != 1 || want != hz)
        {
            continue;
        }
        let mut grid = job.grid.clone();
        grid.frames = (grid.frames - 1) / step + 1;
        grid.numerator = hz;
        if step > 1 {
            grid.intervals = if job.options.intervals.is_some() {
                (f64::from(grid.intervals) / f64::from(step))
                    .round()
                    .max(1.) as u32
            } else {
                (f64::from(hz) / f64::from(q)).round().max(1.) as u32
            };
        }
        if grid.check(v::Key::clip(1).at(0)).is_ok() {
            out.push((step as usize, grid));
        }
    }
    ensure!(
        !out.is_empty(),
        "key_rate: expected a positive exact divisor of source rate and an integral clip length"
    );
    Ok(out)
}

pub struct Trial {
    pub stride: usize,
    pub grid: v::Grid,
    pub plan: fit::Plan,
    pub precision: f64,
    pub checked: Vec<Vec<u8>>,
    pub raw: bool,
}
pub struct Draft {
    pub trial: Trial,
    pub encoded: encode::PreparedClip,
    pub bytes: usize,
}
impl Trial {
    pub fn new(
        job: &Job<'_>,
        influence: &fit::Influence,
        stride: usize,
        grid: v::Grid,
    ) -> Result<Self> {
        let o = job.options;
        let mut plan = fit::Plan::sampled(job, stride, influence)?;
        let guarded = !plan.coverage.protected.is_empty();
        // The planner uses the larger penalty per channel across two populations.
        // The decoded limits remain identical for every proposal.
        let precision = if guarded { 2. } else { 1. };
        let exact = o.max_surface_mm == 0.
            || o.rms() == 0.
            || guarded && (o.attachment_max() == 0. || o.attachment_rms() == 0.);
        let raw = exact || !plan.select(precision);
        ensure!(
            !raw || exact || o.fallback == Fallback::Raw,
            "BudgetUnreachable: channel range or attachment precision"
        );
        Ok(Self {
            stride,
            grid,
            plan,
            precision,
            checked: Vec::with_capacity(o.max_passes as usize),
            raw,
        })
    }
    pub fn enqueue(mut self, job: &Job<'_>, queue: &mut Vec<Draft>) -> Result<()> {
        while !self.raw {
            let exponents: Vec<_> = self
                .plan
                .tracks
                .iter()
                .map(|t| t.descriptor.exponent)
                .collect();
            if !self.checked.contains(&exponents) {
                self.checked.push(exponents);
                break;
            }
            if self.precision > 0. && self.plan.select(0.) {
                self.precision = 0.;
                continue;
            }
            if job.options.fallback == Fallback::Reject {
                return Ok(());
            }
            self.raw = true;
        }
        let encoded = encode::prepare_grid(job, &self.plan, self.raw, self.grid.clone())?;
        let bytes = encoded
            .file
            .sections
            .iter()
            .try_fold(v::HEADER, |n, s| {
                n.checked_add(v::ENTRY)?.checked_add(s.bytes.len())
            })
            .context("clip size")?;
        queue.push(Draft {
            trial: self,
            encoded,
            bytes,
        });
        Ok(())
    }
    pub fn retry(
        mut self,
        job: &Job<'_>,
        decoded: &v::Asset,
        worst: Option<surface::Worst>,
        queue: &mut Vec<Draft>,
    ) -> Result<()> {
        if self.raw {
            return Ok(());
        }
        if self.checked.len() < usize::from(job.options.max_passes) {
            if let Some(point) = worst
                && surface::improve(job, &mut self.plan, decoded, point)?
            {
                return self.enqueue(job, queue);
            }
            self.precision *= 0.49;
            if self.plan.select(self.precision) {
                return self.enqueue(job, queue);
            }
        }
        if job.options.fallback == Fallback::Raw {
            self.raw = true;
            self.enqueue(job, queue)?;
        }
        Ok(())
    }
}

/// A point over budget proves rejection. Passing this subset never proves acceptance.
pub fn misses(job: &Job<'_>, decoded: &v::Asset, stride: usize) -> Result<bool> {
    if stride <= 1 {
        return Ok(false);
    }
    let asset = job.asset;
    let clip = decoded.clips.first().context("missing decoded clip")?;
    let groups = surface::Probes::build(job, &clip.binding.clip.coverage.protected);
    let mut src = surface::Sample::new(asset);
    let mut dst = surface::Sample::new(asset);
    let mut scratch = vec![
        Vec4::ZERO;
        match &clip.data {
            v::Payload::Grid(_) => 0,
            v::Payload::Raw(raw) => raw.curves.len(),
        }
    ];
    let intervals = (job.grid.frames as usize - 1) / stride;
    for i in (0..intervals).step_by(intervals.div_ceil(64).max(1)) {
        let t = job.seconds((i * stride + stride / 2) as u32);
        job.sample_source(t, &mut src.pose)?;
        clip.sample_local(t, false, &mut dst.pose, &mut scratch)?;
        src.compose(asset);
        dst.compose(asset);
        for group in &groups {
            let j = group.joint as usize;
            for &offset in &group.offsets {
                if src.pose.world[j]
                    .transform_point3(offset)
                    .distance(dst.pose.world[j].transform_point3(offset))
                    * 1000.
                    > job.options.attachment_max()
                {
                    return Ok(true);
                }
            }
        }
        for m in &asset.meshes {
            for j in (0..m.vertices.len()).step_by(m.vertices.len().div_ceil(32).max(1)) {
                if src.point(m, j).distance(dst.point(m, j)) * 1000. > job.options.max_surface_mm {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

pub fn choose(job: &Job<'_>, key: v::Id) -> Result<Baked> {
    let start = Instant::now();
    let o = job.options;
    let grids = grids(job)?;
    let influence = fit::Influence::gather(job.asset)?;
    let mut queue = Vec::with_capacity(grids.len());
    let mut report = RateReport {
        source: job.input.rate,
        grids: grids.len(),
        input_kind: job.options.input_kind,
        ..RateReport::default()
    };
    for (step, grid) in grids {
        let trial = Trial::new(job, &influence, step, grid)?;
        trial.enqueue(job, &mut queue)?;
    }
    let mut validation = Duration::ZERO;
    // Reinsert refinements by their real encoded length, including directory and padding.
    while let Some((index, _)) = queue
        .iter()
        .enumerate()
        .min_by_key(|(_, d)| (d.bytes, d.trial.stride))
    {
        let Draft {
            mut trial,
            mut encoded,
            ..
        } = queue.swap_remove(index);
        let decoded = encoded.decode(&job.asset.rig)?;
        let check = Instant::now();
        if misses(job, &decoded, trial.stride)? {
            validation += check.elapsed();
            // Verify the tightest quantization before giving up on a thinned grid.
            if !trial.raw
                && trial.precision > 0.
                && trial.checked.len() < usize::from(o.max_passes)
                && trial.plan.select(0.)
            {
                trial.precision = 0.;
                trial.enqueue(job, &mut queue)?;
            } else if !trial.raw && o.fallback == Fallback::Raw {
                trial.raw = true;
                trial.enqueue(job, &mut queue)?;
            }
            continue;
        }
        let protection = surface::Protection::check(job, &decoded)?;
        let rms_ok = protection.stats.rms_mm <= f64::from(o.attachment_rms());
        if protection.stats.max_mm > o.attachment_max() || !rms_ok {
            validation += check.elapsed();
            trial.retry(
                job,
                &decoded,
                rms_ok.then_some(surface::Worst::Probe(protection)),
                &mut queue,
            )?;
            continue;
        }
        report.full_checks += 1;
        let mut measured = surface::measure(job, &decoded)?;
        measured.protection = protection;
        validation += check.elapsed();
        let rms_ok = measured.all.rms_mm <= f64::from(o.rms());
        if measured.all.max_mm > o.max_surface_mm || !rms_ok {
            trial.retry(
                job,
                &decoded,
                rms_ok.then_some(surface::Worst::Vertex(measured)),
                &mut queue,
            )?;
            continue;
        }
        let accepted = decoded.clips.first().context("missing decoded clip")?;
        measured.bound_m_s = speed::bound(job, accepted, measured.observed_m_s);
        let bytes = encoded.finish(job, &measured)?;
        report.stored = [trial.grid.numerator, trial.grid.denominator];
        return Ok(Baked {
            frequency: report,
            bytes,
            coverage: encoded.clip.coverage,
            constant_channels: trial.plan.constants(&decoded)?,
            measured,
            raw: trial.raw,
            passes: trial.checked.len().try_into()?,
            planning: start.elapsed().saturating_sub(validation),
            validation,
            rms_budget_mm: o.rms(),
            key,
        });
    }
    bail!(
        "BudgetUnreachable: key_rate {:?} cannot meet surface and attachment limits",
        o.key_rate
    )
}
