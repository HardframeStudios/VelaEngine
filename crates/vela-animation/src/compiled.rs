//! Pre-compiled clip representation for fast crowd sampling without repeated timeline searches
//! or 160-byte [`AnimationTrack`] strides.
//!
//! Build once with [`AnimationClip::compile`] (or [`CompiledClip::new`]). [`CompiledClip`] owns
//! its deduplicated timelines, packed constant channels, and interleaved 4-track rotation batches
//! with no duplicate [`AnimationTrack`] copy that could drift out of sync.

use crate::{
    AnimationClip, AnimationError, AnimationTrack, Channel, Interpolation, Local, PackedValues,
    Pose, Result, widen,
};
use glam::{Quat, Vec3, Vec4};

/// Exact bit-level FNV-1a hash of a keyframe timestamp slice for timeline deduplication.
pub fn timeline_hash(times: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &t in times {
        h ^= u64::from(t.to_bits());
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Bitwise equality of two timestamp slices.
#[inline]
pub fn timelines_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| x.to_bits() == y.to_bits())
}

/// Resolved interval `(lo, hi, u, boundary)` for one deduplicated timeline at a sample time.
#[derive(Clone, Copy, Debug)]
pub struct TimelineLookup {
    pub lo: usize,
    pub hi: usize,
    pub u: f32,
    pub boundary: bool,
}

impl TimelineLookup {
    /// Locate `seconds` in sorted `times`, updating `cursor` for O(1) hits on matching timelines.
    #[inline]
    pub fn find(times: &[f32], seconds: f32, cursor: &mut usize) -> Self {
        if times.len() <= 1 {
            return Self {
                lo: 0,
                hi: 0,
                u: 0.,
                boundary: true,
            };
        }
        let i = *cursor;
        let hi = if i > times.len()
            || (i > 0 && (times[i - 1] > seconds || seconds.is_nan()))
            || times.get(i).is_some_and(|&k| k <= seconds)
        {
            let h = times.partition_point(|&k| k <= seconds);
            *cursor = h;
            h
        } else {
            i
        };
        let lo = hi.saturating_sub(1);
        let boundary = hi == 0 || hi == times.len();
        let u = if boundary {
            0.
        } else {
            (seconds - times[lo]) / (times[hi] - times[lo])
        };
        Self {
            lo,
            hi,
            u,
            boundary,
        }
    }
}

/// Compact 4-track linear rotation batch sharing one timeline with interleaved keys so `lo` and
/// `hi` across all four lanes fit in one 64-byte cache line.
#[derive(Debug)]
pub struct CompiledRotBatch {
    pub joints: [u32; 4],
    /// Shared timeline index into [`CompiledClip::timelines`].
    pub timeline: u32,
    pub min: [Vec4; 4],
    pub step: [Vec4; 4],
    /// Keyframe `k` holds `[lane0_key, lane1_key, lane2_key, lane3_key]`.
    pub keys: Vec<[[u16; 4]; 4]>,
}

/// Compact 4-track linear rotation batch whose lanes reference distinct timelines.
#[derive(Debug)]
pub struct CompiledMixedRotBatch {
    pub joints: [u32; 4],
    pub timelines: [u32; 4],
    pub min: [Vec4; 4],
    pub step: [Vec4; 4],
    pub keys: [Vec<[u16; 4]>; 4],
}

/// Compact dynamic non-batched track referencing [`CompiledClip::timelines`].
#[derive(Debug)]
pub struct CompiledDynamicTrack {
    pub channel: Channel,
    pub index: u32,
    pub interpolation: Interpolation,
    pub timeline: u32,
    pub values: PackedValues,
    pub tangents: Option<PackedValues>,
}

/// Pre-compiled clip for zero-allocation, high-throughput pose sampling.
///
/// Deduplicates shared keyframe timelines, resolves duplicate `(channel, index)` tracks so the
/// last track in [`AnimationClip::tracks`] wins identically to [`AnimationClip::sample_local`],
/// packs constant channels, and stores compact 4-track linear rotation batches.
#[derive(Debug, Default)]
pub struct CompiledClip {
    pub name: String,
    pub duration: f32,
    /// Deduplicated keyframe timelines shared across tracks.
    pub timelines: Vec<Vec<f32>>,
    /// 4-track linear rotation batches sharing a timeline (interleaved key storage).
    pub rot_batches: Vec<CompiledRotBatch>,
    /// 4-track linear rotation batches spanning multiple timelines.
    pub mixed_rot_batches: Vec<CompiledMixedRotBatch>,
    /// Packed constant `(joint, translation, scale)` pairs when both channels are constant.
    pub const_ts: Vec<(u32, Vec3, Vec3)>,
    /// Packed constant translation tracks without a paired constant scale.
    pub const_translations: Vec<(u32, Vec3)>,
    /// Packed constant scale tracks without a paired constant translation.
    pub const_scales: Vec<(u32, Vec3)>,
    /// Packed constant rotation tracks.
    pub const_rotations: Vec<(u32, Quat)>,
    /// Packed constant morph-weight tracks.
    #[cfg(feature = "morph-targets")]
    pub const_weights: Vec<(u32, f32)>,
    /// Remaining dynamic tracks (translations, scales, cubic/step/tail rotations, morph weights).
    pub dynamic_tracks: Vec<CompiledDynamicTrack>,
    /// Maximum joint index referenced (`None` if no joint tracks).
    pub max_joint: Option<u32>,
    /// Maximum morph-weight index referenced (`None` if no weight tracks).
    #[cfg(feature = "morph-targets")]
    pub max_weight: Option<u32>,
}

/// Deduplicate `times` into `timelines` using exact bitwise equality.
pub fn intern_timeline(timelines: &mut Vec<Vec<f32>>, hashes: &mut Vec<u64>, times: &[f32]) -> u32 {
    let h = timeline_hash(times);
    if let Some(pos) = hashes
        .iter()
        .enumerate()
        .find_map(|(i, &uh)| (uh == h && timelines_equal(&timelines[i], times)).then_some(i))
    {
        return pos as u32;
    }
    let id = timelines.len() as u32;
    hashes.push(h);
    timelines.push(times.to_vec());
    id
}

/// Return true if `track` is eligible for 4-wide linear rotation batching.
#[inline]
pub fn is_linear_rot(track: &AnimationTrack) -> bool {
    track.channel == Channel::Rotation
        && track.interpolation == Interpolation::Linear
        && track.tangents.is_none()
        && track.times.len() > 1
        && track.values.keys.len() == track.times.len()
}

/// Build a [`CompiledDynamicTrack`] cloning packed keys from `track`.
pub fn make_dynamic_track(track: &AnimationTrack, timeline: u32) -> CompiledDynamicTrack {
    CompiledDynamicTrack {
        channel: track.channel,
        index: track.index,
        interpolation: track.interpolation,
        timeline,
        values: PackedValues {
            min: track.values.min,
            step: track.values.step,
            keys: track.values.keys.clone(),
        },
        tangents: track.tangents.as_ref().map(|d| PackedValues {
            min: d.min,
            step: d.step,
            keys: d.keys.clone(),
        }),
    }
}

impl CompiledClip {
    /// Compile `clip` into a self-contained fast sampler.
    ///
    /// When `clip.tracks` contains multiple tracks for the same `(channel, index)`, only the last
    /// track is kept, preserving [`AnimationClip::sample_local`]'s last-writer-wins semantics.
    pub fn new(clip: &AnimationClip) -> Self {
        let total = clip.tracks.len();
        let mut last_for = std::collections::HashMap::with_capacity(total);
        for (pos, track) in clip.tracks.iter().enumerate() {
            last_for.insert((track.channel as u8, track.index), pos);
        }
        let mut winners: Vec<&AnimationTrack> = Vec::with_capacity(last_for.len());
        for (pos, track) in clip.tracks.iter().enumerate() {
            if last_for.get(&(track.channel as u8, track.index)) == Some(&pos) {
                winners.push(track);
            }
        }

        let mut n_const_t = 0usize;
        let mut n_const_s = 0usize;
        let mut n_const_r = 0usize;
        #[cfg(feature = "morph-targets")]
        let mut n_const_w = 0usize;
        let mut n_lin_rot = 0usize;
        let mut n_dyn = 0usize;
        for &track in &winners {
            if track.values.keys.is_empty() {
                continue;
            }
            if track.is_constant() {
                match track.channel {
                    Channel::Translation => n_const_t += 1,
                    Channel::Scale => n_const_s += 1,
                    Channel::Rotation => n_const_r += 1,
                    #[cfg(feature = "morph-targets")]
                    Channel::Weight => n_const_w += 1,
                }
            } else if is_linear_rot(track) {
                n_lin_rot += 1;
            } else {
                n_dyn += 1;
            }
        }

        let mut timelines: Vec<Vec<f32>> = Vec::with_capacity(4);
        let mut hashes: Vec<u64> = Vec::with_capacity(4);
        let mut linear_rots: Vec<(&AnimationTrack, u32)> = Vec::with_capacity(n_lin_rot);
        let mut raw_const_t: Vec<(u32, Vec3)> = Vec::with_capacity(n_const_t);
        let mut raw_const_s: Vec<(u32, Vec3)> = Vec::with_capacity(n_const_s);
        let mut const_rotations: Vec<(u32, Quat)> = Vec::with_capacity(n_const_r);
        #[cfg(feature = "morph-targets")]
        let mut const_weights: Vec<(u32, f32)> = Vec::with_capacity(n_const_w);
        let mut dynamic_tracks: Vec<CompiledDynamicTrack> = Vec::with_capacity(n_dyn + 3);

        let mut max_joint: Option<u32> = None;
        #[cfg(feature = "morph-targets")]
        let mut max_weight: Option<u32> = None;

        for &track in &winners {
            if track.values.keys.is_empty() {
                continue;
            }
            match track.channel {
                #[cfg(feature = "morph-targets")]
                Channel::Weight => {
                    max_weight = Some(max_weight.map_or(track.index, |m| m.max(track.index)));
                }
                _ => {
                    max_joint = Some(max_joint.map_or(track.index, |m| m.max(track.index)));
                }
            }
            if track.is_constant() {
                let v = if track.values.step == Vec4::ZERO {
                    track.values.min
                } else {
                    track.values.decode(0)
                };
                match track.channel {
                    Channel::Translation => raw_const_t.push((track.index, v.truncate())),
                    Channel::Scale => raw_const_s.push((track.index, v.truncate())),
                    Channel::Rotation => const_rotations.push((
                        track.index,
                        Quat::from_array(v.normalize_or(Vec4::W).to_array()),
                    )),
                    #[cfg(feature = "morph-targets")]
                    Channel::Weight => const_weights.push((track.index, v.x)),
                }
            } else if is_linear_rot(track) {
                let tl = intern_timeline(&mut timelines, &mut hashes, &track.times);
                linear_rots.push((track, tl));
            } else {
                let tl = intern_timeline(&mut timelines, &mut hashes, &track.times);
                dynamic_tracks.push(make_dynamic_track(track, tl));
            }
        }

        // Group linear rotations by timeline so shared-timeline 4-wide batches interleave their
        // keys contiguously and share one interval lookup.
        linear_rots.sort_by_key(|&(t, tl)| (tl, t.index));
        let mut rot_batches = Vec::with_capacity(linear_rots.len() / 4);
        let mut leftovers: Vec<(&AnimationTrack, u32)> = Vec::with_capacity(timelines.len() * 3);
        for group in linear_rots.chunk_by(|a, b| a.1 == b.1) {
            let tl = group[0].1;
            let key_count = timelines[tl as usize].len();
            let (chunks, rem) = group.as_chunks::<4>();
            for chunk in chunks {
                let mut keys = Vec::with_capacity(key_count);
                let [k0, k1, k2, k3] = chunk.map(|(t, _)| t.values.keys.as_slice());
                for i in 0..key_count {
                    keys.push([k0[i], k1[i], k2[i], k3[i]]);
                }
                rot_batches.push(CompiledRotBatch {
                    joints: chunk.map(|(t, _)| t.index),
                    timeline: tl,
                    min: chunk.map(|(t, _)| t.values.min),
                    step: chunk.map(|(t, _)| t.values.step),
                    keys,
                });
            }
            leftovers.extend_from_slice(rem);
        }
        let (mixed_chunks, tail) = leftovers.as_chunks::<4>();
        let mut mixed_rot_batches = Vec::with_capacity(mixed_chunks.len());
        for chunk in mixed_chunks {
            mixed_rot_batches.push(CompiledMixedRotBatch {
                joints: chunk.map(|(t, _)| t.index),
                timelines: chunk.map(|(_, tl)| tl),
                min: chunk.map(|(t, _)| t.values.min),
                step: chunk.map(|(t, _)| t.values.step),
                keys: chunk.map(|(t, _)| t.values.keys.clone()),
            });
        }
        for &(track, tl) in tail {
            dynamic_tracks.push(make_dynamic_track(track, tl));
        }

        raw_const_t.sort_by_key(|&(j, _)| j);
        raw_const_s.sort_by_key(|&(j, _)| j);
        let mut const_ts = Vec::with_capacity(raw_const_t.len().min(raw_const_s.len()));
        let mut const_translations = Vec::with_capacity(raw_const_t.len());
        let mut const_scales = Vec::with_capacity(raw_const_s.len());
        let (mut ti, mut si) = (0usize, 0usize);
        while ti < raw_const_t.len() && si < raw_const_s.len() {
            let (jt, tv) = raw_const_t[ti];
            let (js, sv) = raw_const_s[si];
            if jt == js {
                const_ts.push((jt, tv, sv));
                ti += 1;
                si += 1;
            } else if jt < js {
                const_translations.push((jt, tv));
                ti += 1;
            } else {
                const_scales.push((js, sv));
                si += 1;
            }
        }
        const_translations.extend_from_slice(&raw_const_t[ti..]);
        const_scales.extend_from_slice(&raw_const_s[si..]);

        Self {
            name: clip.name.clone(),
            duration: clip.duration,
            timelines,
            rot_batches,
            mixed_rot_batches,
            const_ts,
            const_translations,
            const_scales,
            const_rotations,
            #[cfg(feature = "morph-targets")]
            const_weights,
            dynamic_tracks,
            max_joint,
            #[cfg(feature = "morph-targets")]
            max_weight,
        }
    }

    pub fn time(&self, seconds: f32, looping: bool) -> f32 {
        if !seconds.is_finite() || self.duration <= 0. {
            0.
        } else if looping {
            seconds.rem_euclid(self.duration)
        } else {
            seconds.clamp(0., self.duration)
        }
    }

    /// Evaluate all tracks at `seconds` into `pose.local` with zero allocations.
    pub fn sample_local(&self, seconds: f32, pose: &mut Pose) -> Result<()> {
        if self
            .max_joint
            .is_some_and(|m| m as usize >= pose.local.len())
        {
            return Err(AnimationError::Target);
        }
        #[cfg(feature = "morph-targets")]
        if self
            .max_weight
            .is_some_and(|m| m as usize >= pose.weights.len())
        {
            return Err(AnimationError::Target);
        }
        pose.reset();
        let locals = pose.local.as_mut_slice();
        let mut cursor = 0usize;
        let mut last_tl = u32::MAX;
        let mut last_lu = TimelineLookup {
            lo: 0,
            hi: 0,
            u: 0.,
            boundary: true,
        };

        for batch in &self.rot_batches {
            if batch.timeline != last_tl {
                last_lu = TimelineLookup::find(
                    &self.timelines[batch.timeline as usize],
                    seconds,
                    &mut cursor,
                );
                last_tl = batch.timeline;
            }
            sample_compiled_rot_shared(batch, last_lu, locals);
        }
        for batch in &self.mixed_rot_batches {
            sample_compiled_rot_mixed(batch, &self.timelines, seconds, &mut cursor, locals);
        }
        for &(i, t, s) in &self.const_ts {
            let dst = &mut locals[i as usize];
            dst.translation = t;
            dst.scale = s;
        }
        for &(i, t) in &self.const_translations {
            locals[i as usize].translation = t;
        }
        for &(i, s) in &self.const_scales {
            locals[i as usize].scale = s;
        }
        for &(i, r) in &self.const_rotations {
            locals[i as usize].rotation = r;
        }
        #[cfg(feature = "morph-targets")]
        for &(i, w) in &self.const_weights {
            pose.weights[i as usize] = w;
        }
        for track in &self.dynamic_tracks {
            if track.timeline != last_tl {
                last_lu = TimelineLookup::find(
                    &self.timelines[track.timeline as usize],
                    seconds,
                    &mut cursor,
                );
                last_tl = track.timeline;
            }
            let v = sample_dynamic_track(track, &self.timelines[track.timeline as usize], last_lu);
            let i = track.index as usize;
            match track.channel {
                Channel::Translation => locals[i].translation = v.truncate(),
                Channel::Scale => locals[i].scale = v.truncate(),
                Channel::Rotation => locals[i].rotation = Quat::from_array(v.to_array()),
                #[cfg(feature = "morph-targets")]
                Channel::Weight => pose.weights[i] = v.x,
            }
        }
        Ok(())
    }

    /// Evaluate all tracks at `seconds` into `pose.local` and compose world matrices.
    pub fn sample(&self, seconds: f32, pose: &mut Pose) -> Result<()> {
        self.sample_local(seconds, pose)?;
        pose.compose();
        Ok(())
    }
}

#[inline]
pub fn sample_compiled_rot_shared(
    batch: &CompiledRotBatch,
    lu: TimelineLookup,
    locals: &mut [Local],
) {
    let k0 = &batch.keys[lu.lo];
    if lu.boundary {
        for (((&joint, &min), &step), key) in
            batch.joints.iter().zip(&batch.min).zip(&batch.step).zip(k0)
        {
            let v = min + step * widen(key);
            locals[joint as usize].rotation = Quat::from_array(v.normalize_or(Vec4::W).to_array());
        }
        return;
    }
    let k1 = &batch.keys[lu.hi];
    let a: [Vec4; 4] =
        std::array::from_fn(|lane| batch.min[lane] + batch.step[lane] * widen(&k0[lane]));
    let b: [Vec4; 4] =
        std::array::from_fn(|lane| batch.min[lane] + batch.step[lane] * widen(&k1[lane]));
    #[cfg(all(
        feature = "simd",
        any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    ))]
    let q = crate::track::slerp4_raw(a, b, Vec4::splat(lu.u));
    #[cfg(not(all(
        feature = "simd",
        any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    )))]
    let q: [Vec4; 4] = std::array::from_fn(|lane| {
        let qa = Quat::from_array(a[lane].normalize_or(Vec4::W).to_array());
        let qb = Quat::from_array(b[lane].normalize_or(Vec4::W).to_array());
        Vec4::from_array(qa.slerp(qb, lu.u).to_array())
    });
    for (&joint, rot) in batch.joints.iter().zip(q) {
        locals[joint as usize].rotation = Quat::from_array(rot.to_array());
    }
}

#[inline]
pub fn sample_compiled_rot_mixed(
    batch: &CompiledMixedRotBatch,
    timelines: &[Vec<f32>],
    seconds: f32,
    cursor: &mut usize,
    locals: &mut [Local],
) {
    let mut a = [Vec4::W; 4];
    let mut b = [Vec4::W; 4];
    let mut u = [0.; 4];
    let mut boundary = [None; 4];
    for lane in 0..4 {
        let lu = TimelineLookup::find(&timelines[batch.timelines[lane] as usize], seconds, cursor);
        let start = batch.min[lane] + batch.step[lane] * widen(&batch.keys[lane][lu.lo]);
        if lu.boundary {
            boundary[lane] = Some(start.normalize_or(Vec4::W));
        } else {
            u[lane] = lu.u;
            a[lane] = start;
            b[lane] = batch.min[lane] + batch.step[lane] * widen(&batch.keys[lane][lu.hi]);
        }
    }
    #[cfg(all(
        feature = "simd",
        any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    ))]
    let q = crate::track::slerp4_raw(a, b, Vec4::from_array(u));
    #[cfg(not(all(
        feature = "simd",
        any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    )))]
    let q: [Vec4; 4] = std::array::from_fn(|lane| {
        let qa = Quat::from_array(a[lane].normalize_or(Vec4::W).to_array());
        let qb = Quat::from_array(b[lane].normalize_or(Vec4::W).to_array());
        Vec4::from_array(qa.slerp(qb, u[lane]).to_array())
    });
    for ((&joint, rot), endpoint) in batch.joints.iter().zip(q).zip(boundary) {
        locals[joint as usize].rotation = Quat::from_array(endpoint.unwrap_or(rot).to_array());
    }
}

#[inline]
pub fn sample_dynamic_track(
    track: &CompiledDynamicTrack,
    times: &[f32],
    lu: TimelineLookup,
) -> Vec4 {
    let rotation = track.channel == Channel::Rotation;
    let value = if lu.boundary || track.interpolation == Interpolation::Step {
        track.values.decode(lu.lo)
    } else if let Some(d) = &track.tangents {
        let span = times[lu.hi] - times[lu.lo];
        let u = lu.u;
        let s = 1. - u;
        track.values.decode(lu.lo) * (s * s * (1. + 2. * u))
            + track.values.decode(lu.hi) * (u * u * (3. - 2. * u))
            + (d.decode(2 * lu.lo + 1) * s - d.decode(2 * lu.hi) * u) * (span * u * s)
    } else if rotation {
        let qa = Quat::from_array(track.values.decode(lu.lo).normalize_or(Vec4::W).to_array());
        let qb = Quat::from_array(track.values.decode(lu.hi).normalize_or(Vec4::W).to_array());
        return Vec4::from_array(qa.slerp(qb, lu.u).to_array());
    } else {
        let a = widen(&track.values.keys[lu.lo]);
        let b = widen(&track.values.keys[lu.hi]);
        track.values.min + track.values.step * (a + (b - a) * lu.u)
    };
    if rotation {
        value.normalize_or(Vec4::W)
    } else {
        value
    }
}
