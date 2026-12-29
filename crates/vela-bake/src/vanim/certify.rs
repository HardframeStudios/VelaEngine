//! Offline phase-pair validation. No scene sampling or vertex traversal on the frame path.
use super::surface::Sample;
use super::*;
use v::lod::{PhaseProof, Step};

pub struct Verifier<'a> {
    pub job: &'a Job<'a>,
    pub clip: &'a v::LoadedClip,
    pub previous: Sample,
    pub next: Sample,
    pub reference: Sample,
}
impl<'a> Verifier<'a> {
    /// Bind an input and the corresponding decoded grid on the same static asset.
    pub fn new(job: &'a Job<'a>, clip: &'a v::LoadedClip) -> Result<Self> {
        let a = job.asset;
        let b = &clip.binding;
        let g = b.clip.grid()?;
        ensure!(
            !a.meshes.is_empty()
                && job.input.cuts.is_empty()
                && matches!(clip.data, v::Payload::Grid(_))
                && b.clip.metrics.and_then(|m| m.bound).is_some()
                && b.rig.surface != [0; 32]
                && a.rig.surface == b.rig.surface
                && std::sync::Arc::ptr_eq(&a.rig.skeleton, &b.rig.skeleton)
                && b.clip.name == job.input.name
                && job.grid.duration() == g.duration(),
            "uncertified clip, surface or playback path"
        );
        Ok(Self {
            job,
            clip,
            previous: Sample::new(a),
            next: Sample::new(a),
            reference: Sample::new(a),
        })
    }

    pub fn certify(&mut self, step: Step) -> Result<PhaseProof> {
        let job = self.job;
        let a = job.asset;
        let b = &self.clip.binding;
        let to = step
            .to(job.grid.duration())
            .context("phase outside period")?;
        self.clip
            .sample_local(step.from, false, &mut self.previous.pose, &mut [])?;
        self.clip
            .sample_local(to, false, &mut self.next.pose, &mut [])?;
        job.sample_source(to, &mut self.reference.pose)?;
        self.previous.compose(a);
        self.next.compose(a);
        self.reference.compose(a);
        let mut radius = 0f64;
        let mut displacement = 0f64;
        let mut codec = 0f64;
        for m in &a.meshes {
            for i in 0..m.vertices.len() {
                let p = self.previous.point(m, i).to_array().map(f64::from);
                let q = self.next.point(m, i).to_array().map(f64::from);
                let r = self.reference.point(m, i).to_array().map(f64::from);
                ensure!(
                    p.iter().chain(&q).chain(&r).all(|x| x.is_finite()),
                    "non-finite phase position"
                );
                radius = radius
                    .max(speed::norm(p))
                    .max(speed::norm(q))
                    .max(speed::norm(r));
                displacement = displacement.max(speed::norm(speed::delta(p, q)));
                codec = codec.max(speed::norm(speed::delta(q, r)));
            }
        }
        Ok(PhaseProof {
            surface: b.rig.surface,
            directory_crc: b.directory_crc,
            clip: b.clip.id,
            from: step.from,
            to,
            radius_m: radius,
            displacement_m: displacement,
            codec_m: codec,
        })
    }
}
