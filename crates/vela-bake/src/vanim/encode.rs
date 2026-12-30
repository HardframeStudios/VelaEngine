use super::{
    fit::{Plan, Track},
    *,
};
use vela_animation::Interpolation;

/// Exact bit count including escapes. All four modes pay the same seven-bit tag.
pub fn coding(q: &[[i32; 4]], lane: usize, literal: usize) -> v::Coding {
    let base = q[0][lane];
    let mut best = (literal * (q.len() - 1), 3, 0);
    let modes = [
        v::Predictor::Base,
        v::Predictor::Previous,
        v::Predictor::Linear,
        v::Predictor::Literal,
    ];
    for (mode, predictor) in modes[..3].iter().enumerate() {
        let mut widths = [0; 32];
        let (mut p, mut pp) = (base, base);
        for x in &q[1..] {
            let d = x[lane] - predictor.estimate(base, p, pp);
            let z = ((d << 1) ^ (d >> 31)) as u32;
            // z == 2^w-1 is the escape code, so count bits of z+1.
            widths[(z + 1).ilog2() as usize + 1] += 1;
            pp = p;
            p = x[lane];
        }
        let mut escapes = q.len() - 1;
        for (w, &n) in widths.iter().enumerate().take(literal + 1).skip(1) {
            escapes -= n;
            best = best.min((w * (q.len() - 1) + literal * escapes, mode, w));
        }
    }
    v::Coding {
        predictor: modes[best.1],
        width: best.2 as u8,
    }
}
pub fn blocks(clip: &v::Clip, tracks: &[&Track], sections: &mut Vec<v::Section>) -> Result<()> {
    let grid = clip.grid()?;
    let capacity = grid.intervals as usize + 1;
    let size = capacity
        .min(grid.frames as usize)
        .checked_mul(tracks.len())
        .context("page overflow")?;
    ensure!(
        size <= v::Limits::default().page / 16,
        "decoded page too large"
    );
    let mut codes = Vec::with_capacity(size);
    for id in 0..grid.count() {
        let first = id * grid.intervals;
        let n = (grid.frames - first).min(grid.intervals + 1) as usize;
        ensure!(
            n * tracks.len() <= v::Limits::default().page / 16,
            "decoded page too large"
        );
        codes.clear();
        for t in tracks {
            for &x in &t.values[first as usize..first as usize + n] {
                codes.push(t.code(x, t.descriptor.exponent).context("out of range")?);
            }
        }
        let mut encoded = Vec::with_capacity(tracks.len());
        for (t, q) in tracks.iter().zip(codes.chunks_exact(n)) {
            let mut modes = [v::Coding::default(); 4];
            for (lane, c) in modes.iter_mut().enumerate().take(t.descriptor.lanes()) {
                *c = coding(q, lane, t.descriptor.exponent as usize + 2);
            }
            encoded.push(v::EncodedTrack {
                codes: q,
                coding: modes,
            });
        }
        sections.push(v::write_block(clip, id, &encoded, v::Limits::default())?);
    }
    Ok(())
}

pub struct PreparedClip {
    pub clip: v::Clip,
    pub file: v::Prepared,
}
impl PreparedClip {
    pub fn access(&self) -> v::Access<'_> {
        v::Access {
            protected: &[],
            permit: &self.clip.coverage.omitted,
        }
    }
    pub fn decode(&self, rig: &v::Rig) -> Result<v::Asset> {
        let limits = v::Limits::default();
        let prefix = self.file.prefix(limits)?;
        let h = v::Header::read(
            &prefix,
            u64::from_le_bytes(prefix[8..16].try_into()?),
            limits,
        )?;
        let index = v::Index::from_toc(h, &prefix[v::HEADER..], limits)?;
        Ok(v::Asset::collect(
            &index,
            Some(rig),
            self.access(),
            |i, e| {
                self.file
                    .sections
                    .get(i)
                    .map(|s| s.bytes.as_slice())
                    .ok_or(e.start().error("missing section"))
            },
        )?)
    }
    /// Only fill measured metadata. Keep the validated descriptors and payload byte-for-byte.
    pub fn finish(&mut self, job: &Job<'_>, m: &Measurement) -> Result<Vec<u8>> {
        let l = v::Limits::default();
        self.clip.metrics = Some(v::Metrics {
            budget_mm: job.options.max_surface_mm,
            measured_mm: m.all.max_mm,
            hz: job.hz(),
            observed: m.observed_m_s,
            bound: m.bound_m_s,
        });
        self.file.sections[0] = self.clip.section(l)?;
        let size = self
            .file
            .sections
            .iter()
            .try_fold(v::HEADER, |n, s| {
                n.checked_add(v::ENTRY)?.checked_add(s.bytes.len())
            })
            .context("file too large")?;
        let mut bytes = Vec::with_capacity(0);
        bytes.try_reserve_exact(size)?;
        self.file
            .write_v5(&mut bytes, Some(&job.asset.rig), l, self.access())?;
        // The metadata pass must not change any payload used by the surface pass.
        let index = v::Index::read(&bytes, l)?;
        for section in &self.file.sections[1..] {
            let data = index.entry(section.key)?.bytes(&bytes)?;
            ensure!(data == section.bytes, "payload changed after validation");
        }
        Ok(bytes)
    }
}
pub fn prepare(job: &Job<'_>, plan: &Plan, raw: bool) -> Result<PreparedClip> {
    prepare_grid(job, plan, raw, job.grid.clone())
}
pub fn prepare_grid(
    job: &Job<'_>,
    plan: &Plan,
    raw: bool,
    mut grid: v::Grid,
) -> Result<PreparedClip> {
    let frames = grid.frames;
    let rate = (grid.numerator, grid.denominator);
    let l = v::Limits::default();
    let mut coverage = plan.coverage.clone();
    let mut active = Vec::with_capacity(plan.tracks.len());
    coverage.omitted.reserve(plan.tracks.len());
    for t in &plan.tracks {
        if raw || t.descriptor.exponent > 0 {
            active.push(t);
        } else {
            coverage.omitted.push(t.descriptor.target);
        }
    }
    coverage.omitted.sort_unstable_by_key(|t| t.word());
    grid.tracks = active.iter().map(|t| t.descriptor).collect();
    let n = if raw { 1 } else { grid.count() };
    ensure!(n < l.sections as u32, "too many sections");
    let mut sections = Vec::with_capacity(n as usize + 1);
    let layout = if raw {
        v::Layout::Raw {
            duration: grid.duration() as f32,
            channels: active.len(),
        }
    } else {
        v::Layout::Grid(grid)
    };
    let mut clip = v::Clip {
        id: 1,
        name: job.input.name.into(),
        seamless: job.input.seamless,
        coverage,
        metrics: None,
        layout,
    };
    sections.push(clip.section(l)?);
    if raw {
        ensure!(
            active.len() <= v::MAX_KEYS / frames as usize,
            "RAW key limit"
        );
        let times = if active.is_empty() {
            Vec::default()
        } else {
            vec![
                (0..frames)
                    .map(|i| (f64::from(i) * f64::from(rate.1) / f64::from(rate.0)) as f32)
                    .collect(),
            ]
        };
        let curves = active
            .iter()
            .map(|t| v::Curve {
                target: t.descriptor.target,
                interpolation: Interpolation::Linear,
                timeline: 0,
                values: t.values.clone(),
            })
            .collect();
        sections.push(v::Raw { times, curves }.section(1, l)?);
    } else {
        blocks(&clip, &active, &mut sections)?;
        // A short tail otherwise pays every constant literal and axis tag twice.
        let grid = clip.grid()?;
        if job.options.intervals.is_none()
            && grid.count() == 2
            && grid.duration() <= 2.
            && grid.frames as usize * active.len() <= l.page / 16
        {
            let mut merged = clip.clone();
            if let v::Layout::Grid(g) = &mut merged.layout {
                g.intervals = g.frames - 1;
            }
            let mut candidate = Vec::with_capacity(2);
            candidate.push(merged.section(l)?);
            blocks(&merged, &active, &mut candidate)?;
            let bytes =
                |v: &[v::Section]| v.iter().map(|s| s.bytes.len() + v::ENTRY).sum::<usize>();
            if bytes(&candidate) < bytes(&sections) {
                clip = merged;
                sections = candidate;
            }
        }
    }
    Ok(PreparedClip {
        clip,
        file: v::Prepared::clips_only(&job.asset.rig, sections),
    })
}
