use super::*;
use crate::vanim::{bake_on, cache, surface::Measurement};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Layout {
    #[default]
    Bundle,
    Clips,
    Rig,
}
pub struct Summary {
    pub frequency: crate::vanim::RateReport,
    pub name: String,
    pub measured: Measurement,
    pub raw: bool,
    pub constant_channels: Vec<v::Target>,
    pub coverage: v::Coverage,
}
pub struct Output {
    pub bytes: Vec<u8>,
    pub clips: Vec<Summary>,
}

impl Scene {
    /// Emit one archive. A rig-only job uses an empty clips array. No implicit omissions.
    pub fn bake(self, layout: Layout) -> Result<Output> {
        self.bake_with_blocks(layout, None)
    }
    /// An explicit duration is rounded to each clip's own sample grid.
    pub fn bake_with_blocks(mut self, layout: Layout, seconds: Option<f64>) -> Result<Output> {
        if let Some(s) = seconds {
            ensure!(
                (0.5..=2.).contains(&s),
                "block length outside 0.5..=2 seconds"
            );
        }
        ensure!(
            (layout == Layout::Rig) == self.clips.is_empty(),
            "job.clips: only rig layout requires an empty list"
        );
        ensure!(self.clips.len() <= 4096, "job.clips: too many clips");
        let limits = v::Limits::default();
        let asset = static_asset(&self.surface)?;
        let base = cache::static_key(&self.surface);
        let mut clips = Vec::with_capacity(self.clips.len());
        let mut file = if layout == Layout::Clips {
            v::Prepared::clips_only(&asset.rig, Vec::with_capacity(self.clips.len() * 2))
        } else {
            self.surface
        };
        let mut size = file
            .sections
            .iter()
            .try_fold(v::HEADER, |n, s| {
                n.checked_add(v::ENTRY)?.checked_add(s.bytes.len())
            })
            .context("archive size overflow")?;
        let default_kind = self.options.input_kind;
        for (i, c) in self.clips.iter().enumerate() {
            self.options.input_kind = c.input_kind.unwrap_or(default_kind);
            if let Some(s) = seconds {
                self.options.intervals =
                    Some((s * f64::from(c.rate[0]) / f64::from(c.rate[1])).round() as u32);
            }
            let input = c.dense();
            let key = cache::motion_key(base.clone(), input, &self.options);
            let baked = bake_on(&asset, input, &self.options, key)
                .with_context(|| format!("job.clips[{i}] ({})", c.name))?;
            ensure!(
                self.options.allow_omissions || baked.coverage.omitted.is_empty(),
                "job.clips[{i}]: unexpected channel omission"
            );
            size = size
                .checked_add(
                    baked
                        .bytes
                        .len()
                        .checked_sub(v::HEADER)
                        .context("truncated clip")?,
                )
                .filter(|&n| n <= limits.memory)
                .with_context(|| format!("job.clips[{i}]: output memory budget"))?;
            clips.push(Summary {
                frequency: baked.frequency,
                name: c.name.clone(),
                measured: baked.measured,
                raw: baked.raw,
                constant_channels: baked.constant_channels,
                coverage: baked.coverage,
            });
            if layout == Layout::Clips && self.clips.len() == 1 {
                return Ok(Output {
                    bytes: baked.bytes,
                    clips,
                });
            }
            // Clip ownership lives in the directory only. Keep the validated payload byte-for-byte.
            let ix = v::Index::read(&baked.bytes, limits)?;
            ensure!(
                file.sections.len() + ix.entries.len() <= limits.sections,
                "job.clips[{i}]: too many sections"
            );
            file.sections.reserve(ix.entries.len());
            let owner = (i + 1) as u32;
            for e in ix.entries {
                let key = if e.key.tag == v::CLIP {
                    v::Key::clip(owner)
                } else {
                    v::Key::new(e.key.tag, owner, e.key.id)
                };
                file.sections.push(v::Section {
                    key,
                    bytes: e.bytes(&baked.bytes)?.to_vec(),
                });
            }
        }
        let mut bytes = Vec::with_capacity(size);
        let external = (layout == Layout::Clips).then_some(&asset.rig);
        // Validate the combined archive under the same policy as the individual clips.
        // Readers still need their own explicit permission for each omitted target.
        let mut permit = Vec::with_capacity(clips.iter().map(|c| c.coverage.omitted.len()).sum());
        for clip in &clips {
            permit.extend_from_slice(&clip.coverage.omitted);
        }
        permit.sort_unstable_by_key(|target| target.word());
        permit.dedup();
        let access = v::Access {
            protected: &self.options.protected,
            permit: &permit,
        };
        file.write_v5(&mut bytes, external, limits, access)?;
        Ok(Output { bytes, clips })
    }
}
