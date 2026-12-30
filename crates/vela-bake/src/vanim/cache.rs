use super::*;

/// Invalidate cached output on any change to the allocator, sampler or file layout.
pub const VERSION: &[u8] = b"VANIM5-SLERP-BAKE-5";

pub fn key(surface: &v::Prepared, input: Dense<'_>, o: &Options) -> v::Id {
    motion_key(static_key(surface), input, o)
}

pub fn static_key(surface: &v::Prepared) -> blake3::Hasher {
    let mut h = blake3::Hasher::new();
    h.update(VERSION)
        .update(&surface.rig)
        .update(&surface.surface);
    h.update(&(surface.sections.len() as u64).to_le_bytes());
    for s in &surface.sections {
        h.update(&s.key.tag)
            .update(&s.key.owner.to_le_bytes())
            .update(&s.key.id.to_le_bytes());
        h.update(&(s.bytes.len() as u64).to_le_bytes())
            .update(&s.bytes);
    }
    h
}

pub fn motion_key(mut h: blake3::Hasher, input: Dense<'_>, o: &Options) -> v::Id {
    for n in [
        input.name.len(),
        input.locals.len(),
        input.weights.len(),
        input.cuts.len(),
        o.protected.len(),
    ] {
        h.update(&(n as u64).to_le_bytes());
    }
    let (mode, rate) = match o.key_rate {
        KeyRate::Auto => (0, 0),
        KeyRate::Source => (1, 0),
        KeyRate::Hz(n) => (2, n),
    };
    h.update(&[mode, o.input_kind as u8])
        .update(&rate.to_le_bytes());
    h.update(input.name.as_bytes());
    for x in input.rate {
        h.update(&x.to_le_bytes());
    }
    for x in input.locals {
        for y in x
            .translation
            .to_array()
            .into_iter()
            .chain(x.rotation.to_array())
            .chain(x.scale.to_array())
        {
            h.update(&y.to_le_bytes());
        }
    }
    for x in input.weights {
        h.update(&x.to_le_bytes());
    }
    for x in input.cuts {
        h.update(&x.to_le_bytes());
    }
    h.update(&[
        input.seamless as u8,
        o.allow_omissions as u8,
        o.fallback as u8,
        o.max_passes,
        o.intervals.is_some() as u8,
        o.rms_surface_mm.is_some() as u8,
    ]);
    h.update(&o.max_surface_mm.to_le_bytes())
        .update(&o.rms().to_le_bytes())
        .update(&o.validation_hz.to_le_bytes());
    h.update(&o.intervals.unwrap_or_default().to_le_bytes())
        .update(&o.arm_m.to_le_bytes())
        .update(&[
            o.protected_mm.is_some() as u8,
            o.protected_rms_mm.is_some() as u8,
        ])
        .update(&o.attachment_max().to_le_bytes())
        .update(&o.attachment_rms().to_le_bytes())
        .update(&(o.arms.len() as u64).to_le_bytes());
    for (joint, arm) in &o.arms {
        h.update(&joint.to_le_bytes()).update(&arm.to_le_bytes());
    }
    for j in &o.protected {
        h.update(&j.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

/// One slot per caller-owned asset. A failed rebuild preserves the last good result.
#[derive(Default)]
pub struct BakeCache {
    pub last: Option<Baked>,
}
impl BakeCache {
    pub fn bake(
        &mut self,
        surface: &v::Prepared,
        input: Dense<'_>,
        options: &Options,
    ) -> Result<&Baked> {
        let id = key(surface, input, options);
        if self.last.as_ref().is_none_or(|b| b.key != id) {
            self.last = Some(run(surface, input, options, id)?);
        }
        self.last.as_ref().context("missing bake")
    }
}
