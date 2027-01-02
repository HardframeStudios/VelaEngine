use super::render::CALLS;
use vela_audio::*;

#[test]
fn commands_recycle_only_after_ack_and_ignore_old_handles() -> Result<(), AudioError> {
    let clips = [Clip::mono(8, &[1., 2.]), Clip::mono(8, &[3., 4.])];
    let (mut control, mut renderer) = AudioRenderer::channel(8, clips, 1, 1, 1);
    assert_eq!(
        control.play(2, Playback::default()),
        Err(AudioError::InvalidClip)
    );
    control.send(AudioCommand::BusGain(AudioBus::Dialogue, 0.5))?;
    assert_eq!(
        control.play(0, Playback::default()),
        Err(AudioError::QueueFull)
    );
    renderer.render(&mut []);
    let old = control.play(0, Playback::default())?;
    assert_eq!(
        control.play(0, Playback::default()),
        Err(AudioError::NoSlots)
    );
    let mut out = [[0.; 2]; 2];
    let before = CALLS.get();
    renderer.render(&mut out);
    let current = control.play(
        1,
        Playback {
            route: AudioBus::Dialogue,
            looping: true,
            ..Default::default()
        },
    )?;
    renderer.render(&mut out);
    control.send(AudioCommand::Stop(old))?;
    renderer.render(&mut out);
    assert_eq!(before, CALLS.get());
    assert_eq!(out, [[1.5; 2], [2.; 2]]);
    assert_eq!(current.slot, old.slot);
    assert_ne!(current.generation, old.generation);
    assert!(renderer.voice(old).is_none());
    control.send(AudioCommand::Stop(current))?;
    renderer.render(&mut out);
    control.collect();
    assert!(!control.contains(current));
    drop(renderer);
    assert_eq!(
        control.play(0, Playback::default()),
        Err(AudioError::Disconnected)
    );
    Ok(())
}

#[test]
fn virtual_stop_keeps_time_until_the_exact_boundary_and_recycles_the_slot() -> Result<(), AudioError>
{
    let clip = Clip::mono(128, &[1.; 256]);
    let (mut control, mut renderer) = AudioRenderer::channel(128, [clip], 1, 1, 8);
    let settings = Playback {
        looping: true,
        send: SendGain::new(1., 0.5),
        ..Default::default()
    };
    let h = control.play(0, settings)?;
    control.stop_fade(h, 1.)?;
    renderer.mixer.budget = Some(VoiceBudget::new(0));
    let mut dry = [[0.; 2]; 32];
    let mut wet = dry;
    renderer.render_with_sends(&mut dry, &mut wet);
    assert_eq!(dry, [[0.; 2]; 32]);
    control.stop_fade(h, 0.5)?;
    renderer.render(&mut dry);
    renderer.mixer.budget = Some(VoiceBudget::new(1));
    renderer.render_with_sends(&mut dry[..1], &mut wet[..1]);
    assert_eq!(dry[0], [0.375; 2]);
    assert_eq!(wet[0], [0.1875; 2]);
    control.stop_fade(h, 2. / 128.)?;
    renderer.mixer.budget = Some(VoiceBudget::new(0));
    renderer.render(&mut dry);
    assert_eq!(renderer.mixer.voices[h.slot].cursor, 67.);
    assert!(renderer.voice(h).is_none());
    let next = control.play(0, settings)?;
    assert_eq!(next.slot, h.slot);
    renderer.mixer.budget = Some(VoiceBudget::new(1));
    control.stop_fade(next, 1.)?;
    renderer.render(&mut dry[..1]);
    assert_eq!(dry[0], [1.; 2]);
    Ok(())
}

#[test]
fn budget_picks_priority_then_gain_and_virtual_time_keeps_running() -> Result<(), AudioError> {
    let clips = [
        Clip::mono(8, &[1., 2., 3., 4., 5.]),
        Clip::mono(8, &[10.; 2]),
    ];
    let (mut control, mut renderer) = AudioRenderer::channel(8, clips, 9, 1, 16);
    let settings = Playback {
        looping: true,
        ..Default::default()
    };
    let first = control.play(0, settings)?;
    for _ in 0..5 {
        control.play(
            0,
            Playback {
                gain: 0.1,
                ..settings
            },
        )?;
    }
    let muted = control.play(
        1,
        Playback {
            route: AudioBus::Ambience,
            priority: 255,
            ..Default::default()
        },
    )?;
    control.send(AudioCommand::BusGain(AudioBus::Ambience, 0.))?;
    let important = control.play(
        1,
        Playback {
            priority: 1,
            gain: 0.25,
            ..settings
        },
    )?;
    let mut out = [[0.; 2]; 2];
    let before = CALLS.get();
    renderer.render(&mut out);
    assert_eq!(before, CALLS.get());
    assert_eq!(out, [[2.5; 2]; 2]);
    assert_eq!(
        renderer.mixer.budget.as_ref().map(|b| b.stats),
        Some(VoiceStats {
            audible: 1,
            virtualized: 7
        })
    );
    control.collect();
    assert!(!control.contains(muted));
    control.send(AudioCommand::Priority(important, 0))?;
    renderer.render(&mut out);
    assert_eq!(out, [[3.; 2], [4.; 2]]);
    assert_eq!(renderer.voice(first).map(|v| v.cursor), Some(4.));
    Ok(())
}

#[test]
fn late_winners_outrank_the_initial_batch_and_virtual_voices_keep_time() {
    // Distinct samples identify winners independently of the rank scratch.
    for (tie_breaker, expected) in [
        (TieBreaker::SlotIndex, 0.125 + 0.5),
        (TieBreaker::NewestOnset, 0.25 + 0.5),
    ] {
        let mut mix = Mixer::new(48_000, 8);
        let mut budget = VoiceBudget::new(2);
        budget.tie_breaker = tie_breaker;
        mix.budget = Some(budget);
        for (i, (priority, level)) in [
            (1, 0.125),
            (1, 0.0625),
            (0, 1.),
            (1, 0.25),
            (0, 1.),
            (2, 0.5),
        ]
        .into_iter()
        .enumerate()
        {
            let mut voice = Voice::new(Clip::mono(48_000, &[level; 32])).repeat();
            voice.priority = priority;
            // Onset order need not agree with slot order.
            voice.onset = [4, 1, 3, 6, 2, 5][i];
            mix.voices.push(voice);
        }
        let mut block = [[0.; 2]; 8];
        mix.render(&mut block);
        assert_eq!(block, [[expected; 2]; 8]);
        assert!(mix.voices.iter().all(|v| v.cursor == 8.));
    }
}

#[test]
fn virtual_pitch_ramps_match_rendered_phase_and_zero_budget_skips_samples() {
    let mut mix = Mixer::new(48000, 1);
    let clip = Clip::mono(32000, &[0.125; 41]);
    let mut reference = Voice::new(clip.clone()).repeat();
    mix.voices.push(Voice::new(clip).repeat());
    mix.budget = Some(VoiceBudget::new(0));
    let mut output = [[0.; 2]; 193];
    for pitch in [1., 1.5, 0.75] {
        reference.pitch = pitch;
        reference.mix(&mut output, &mix.bus);
        mix.voices[0].pitch = pitch;
        mix.render(&mut output);
        assert_eq!(output, [[0.; 2]; 193]);
        assert_eq!(reference.cursor, mix.voices[0].cursor);
    }
}

#[test]
fn native_downmix_matches_scalar_for_tail_extremes_and_bad_lanes() {
    let mut src: [Frame; 29] = std::array::from_fn(|i| [i as f32 * -0.125, 0.5]);
    src[10] = [f32::MAX; 2];
    src[17] = [f32::NAN, 1.];
    for n in 0..=src.len() {
        let mut actual = [[1.; 2]; 27];
        let mut expected = actual;
        simd::add_mono_scalar(&mut expected[1..], &src[..n], [2., -0.5]);
        simd::add_mono(&mut actual[1..], &src[..n], [2., -0.5]);
        assert_eq!(actual, expected);
    }
}

#[test]
fn budget_finishes_bus_fade_before_virtualizing() {
    let mut mix = Mixer::new(48000, 1);
    mix.budget = Some(VoiceBudget::new(1));
    mix.voices
        .push(Voice::new(Clip::mono(48000, &[1.; 17])).repeat());
    mix.render(&mut [[0.; 2]]);
    mix.bus.gains[AudioBus::Effects as usize] = 0.;
    let mut out = [[0.; 2]; 129];
    for chunk in out[..128].chunks_mut(37) {
        mix.render(chunk);
    }
    mix.render(&mut out[128..]);
    assert_eq!(mix.budget.as_ref().map(|b| b.stats.virtualized), Some(1));
    for (i, frame) in out.iter().enumerate() {
        assert_eq!(*frame, [127_usize.saturating_sub(i) as f32 / 128.; 2]);
    }
}

#[test]
fn virtual_looping_voice_stops_and_sends_respect_budget_and_dsp_edge_cases() {
    // 1. Virtualized looping voice must complete stop fade-out cleanly instead of leaking slot.
    let mut mix = Mixer::new(48000, 1);
    mix.budget = Some(VoiceBudget::new(1));
    let mut voice = Voice::new(Clip::mono(48000, &[1.; 64])).repeat();
    voice.begin_fade_out(64);
    mix.voices.push(voice);
    mix.bus.gains[AudioBus::Effects as usize] = 0.;
    let mut scratch = [[0.; 2]; 256];
    for _ in 0..4 {
        mix.render(&mut scratch);
    }
    assert!(
        !mix.voices[0].playing,
        "stopped virtualized looping voice must finish playing instead of leaking slot"
    );

    // 2. Mixer::render_with_sends enforces VoiceBudget & sanitizes NaN send gains.
    let mut send_mix = Mixer::new(48000, 1);
    send_mix.budget = Some(VoiceBudget::new(1));
    for i in 0..4 {
        let mut v = Voice::new(Clip::mono(48000, &[0.5; 64])).repeat();
        v.priority = i as u8;
        v.send = SendGain::new(1.0, f32::NAN);
        send_mix.voices.push(v);
    }
    let mut main_out = [[0.; 2]; 32];
    let mut send_out = [[0.; 2]; 32];
    send_mix.render_with_sends(&mut main_out, &mut send_out);
    assert!(
        send_mix
            .budget
            .as_ref()
            .is_some_and(|b| b.stats.virtualized >= 3)
    );
    assert!(
        main_out
            .iter()
            .all(|f| f[0].is_finite() && f[1].is_finite())
    );
    assert!(
        send_out
            .iter()
            .all(|f| f[0].is_finite() && f[1].is_finite())
    );

    // 3. BiquadFilter low sample rate and NaN input/gain safety.
    #[cfg(feature = "efx")]
    {
        use vela_audio::efx::{BiquadFilter, BiquadKind, SoftLimiter};
        let mut eq = BiquadFilter::new(BiquadKind::LowPass, 4, 1000.0, 0.707);
        eq.set_params(BiquadKind::Peaking { gain_db: f32::NAN }, 4, 1000.0, 0.707);
        let mut buf = [
            [f32::NAN, 0.5],
            [0.25, f32::INFINITY],
            [0.1, -0.1],
            [0.0, 0.0],
        ];
        eq.process(&mut buf);
        assert!(buf.iter().all(|f| f[0].is_finite() && f[1].is_finite()));

        // 4. SoftLimiter NaN ceiling / threshold sanitization.
        let lim = SoftLimiter {
            threshold: f32::NAN,
            ceiling: f32::NAN,
            stereo_linked: true,
        };
        let mut lbuf = [[2.0, -2.0]; 8];
        lim.process(&mut lbuf);
        assert!(lbuf.iter().all(|f| f[0].is_finite() && f[1].is_finite()));
    }

    // 5. Resampler Sinc::sample_mono OOB / NaN safety.
    let sinc = vela_audio::resample::Sinc::default();
    let samples = [0.25f32, 0.5, 0.75, 1.0];
    assert_eq!(sinc.sample_mono(&samples, f64::NAN, 1.0, false), 0.0);
    assert_eq!(sinc.sample_mono(&samples, -100.0, 1.0, false), 0.0);
    assert_eq!(sinc.sample_mono(&samples, 1e12, 1.0, false), 0.0);

    // 6. Archive compact mono roundtrip & short-slice decoder bounds safety.
    #[cfg(feature = "archive")]
    {
        let mono_clip = Clip::mono_compact(48000, vec![0.0, 0.25, -0.5, 0.75]);
        let mut bytes = Vec::new();
        mono_clip
            .write(&mut bytes)
            .unwrap_or_else(|e| panic!("write failed: {e}"));
        let decoded =
            Clip::from_archive(&bytes).unwrap_or_else(|e| panic!("from_archive failed: {e}"));
        assert_eq!(decoded.frame_count(), mono_clip.frame_count());
        assert!((decoded.frames[2][0] - decoded.frames[2][1]).abs() < 1e-4);

        let mut frames = [[0.0f32; 2]; 8];
        vela_audio::archive::decode_i16_to_frames(&[1000i16, 2000], 2, &mut frames);
        vela_audio::archive::decode_i16_le_bytes_to_frames(&[1u8, 2, 3], 2, &mut frames);
        assert!(frames.iter().all(|f| f[0].is_finite() && f[1].is_finite()));
    }
}

#[test]
fn send_gain_command_ramps_smoothly_and_finishes_mute_fade_before_virtualizing()
-> Result<(), AudioError> {
    let clip = Clip::mono(48_000, &[1.; 512]);
    let (mut control, mut renderer) = AudioRenderer::channel(48_000, [clip], 1, 1, 8);
    let h = control.play(
        0,
        Playback {
            looping: true,
            send: SendGain::new(1., 0.),
            ..Default::default()
        },
    )?;
    let mut warm_d = [[0.; 2]; 32];
    let mut warm_w = [[0.; 2]; 32];
    renderer.render_with_sends(&mut warm_d, &mut warm_w);
    assert_eq!(warm_d[31], [1.; 2]);
    assert_eq!(warm_w[31], [0.; 2]);

    // Full-scale dry->reverb send swap must ramp smoothly without a 1.0 click.
    control.set_send(h, SendGain::new(0., 1.))?;
    let mut dry = [[0.; 2]; 192];
    let mut wet = [[0.; 2]; 192];
    let before = CALLS.get();
    for (d, w) in dry.chunks_mut(48).zip(wet.chunks_mut(48)) {
        renderer.render_with_sends(d, w);
    }
    assert_eq!(before, CALLS.get());
    let max_step = 1. / Ramps::FRAMES as f32 + 1e-5;
    let mut prev_d = [1.; 2];
    let mut prev_w = [0.; 2];
    for (&d, &w) in dry.iter().zip(&wet) {
        assert!((d[0] - prev_d[0]).abs() <= max_step);
        assert!((w[0] - prev_w[0]).abs() <= max_step);
        prev_d = d;
        prev_w = w;
    }
    assert_eq!(dry[127], [0.; 2]);
    assert_eq!(wet[127], [1.; 2]);
    assert_eq!(wet[191], [1.; 2]);

    // Muting both sends must finish the 128-frame fade before VoiceBudget virtualizes it.
    control.set_send(h, SendGain::new(0., 0.))?;
    let mut fade_d = [[0.; 2]; 129];
    let mut fade_w = [[0.; 2]; 129];
    for (d, w) in fade_d[..128]
        .chunks_mut(37)
        .zip(fade_w[..128].chunks_mut(37))
    {
        renderer.render_with_sends(d, w);
    }
    renderer.render_with_sends(&mut fade_d[128..], &mut fade_w[128..]);
    assert_eq!(
        renderer.mixer.budget.as_ref().map(|b| b.stats.virtualized),
        Some(1)
    );
    for (i, frame) in fade_w.iter().enumerate() {
        assert_eq!(*frame, [127_usize.saturating_sub(i) as f32 / 128.; 2]);
    }
    Ok(())
}

/// A ramp is mixed in groups, and each frame gets the gain of its own.
#[test]
fn grouped_ramps_match_the_gain_of_every_frame() {
    let value = |i: usize| (i as f32 * 0.37).sin();
    let src: Vec<Frame> = (0..300).map(|i| [value(i), value(i + 7)]).collect();
    for (from, target) in [
        ([0.9, -0.31], [0.123, 1.7]),
        ([0.; 2], [0.123, -1.7]),
        ([0.9, -0.31], [0.; 2]),
        ([f32::MAX, f32::MIN_POSITIVE], [0.; 2]),
        ([0.; 2], [f32::MIN_POSITIVE, f32::MIN]),
    ] {
        for split in [1, 7, 8, 64, 131, 300] {
            let mut ramps = Ramps {
                gain_from: from,
                gain_left: Ramps::FRAMES,
                ..Default::default()
            };
            let mut out = vec![[0.25; 2]; src.len()];
            for (out, src) in out.chunks_mut(split).zip(src.chunks(split)) {
                ramps.mix_gain(out, src, target, false);
            }
            let mut steps = Ramps {
                gain_from: from,
                gain_left: Ramps::FRAMES,
                ..Default::default()
            };
            for (out, src) in out.iter().zip(&src) {
                steps.gain_left = steps.gain_left.saturating_sub(1);
                let gain = steps.gain(target);
                assert_eq!(
                    *out,
                    [0.25 + src[0] * gain[0], 0.25 + src[1] * gain[1]],
                    "split {split}"
                );
            }
        }
    }
}

/// A third winner can arrive while the first is still fading. Identical synchronized
/// tones have no intrinsic sample step larger than 2*pi*amplitude/period.
#[test]
fn overlapping_releases_keep_both_buses_continuous_and_in_time() {
    let wave: Vec<_> = (0..1024)
        .map(|i| 0.5 * (std::f32::consts::TAU * i as f32 / 128.).cos())
        .collect();
    let clip = Clip::mono(48_000, &wave);
    for frames in [1, 8, 16, 32, 63, 64, 65, 96, 127, 128] {
        for count in [3, 8] {
            for sends in [false, true] {
                let mut mix = Mixer::new(48_000, count);
                mix.budget = Some(VoiceBudget::new(1));
                for _ in 0..count {
                    let mut v = Voice::new(clip.clone()).repeat();
                    v.send = SendGain::new(0.75, 0.25);
                    mix.voices.push(v);
                }
                let mut dry = [[0.; 2]; 128];
                let mut wet = dry;
                let mut prev = [0.; 2];
                let gains = if sends { [0.75, 0.25] } else { [1., 0.] };
                let before = CALLS.get();
                for block in 0_usize..96 {
                    let winner = block.saturating_sub(31) % count;
                    for (slot, v) in mix.voices.iter_mut().enumerate() {
                        v.priority = u8::from(slot == winner);
                    }
                    if sends {
                        mix.render_with_sends(&mut dry[..frames], &mut wet[..frames]);
                    } else {
                        mix.render(&mut dry[..frames]);
                    }
                    for (offset, (d, w)) in dry[..frames].iter().zip(&wet).enumerate() {
                        let sample = [d[0], w[0]];
                        if block >= 32 {
                            for (i, gain) in gains.into_iter().enumerate() {
                                // Neither silence nor a decaying copy of the boundary
                                // sample is a crossfade between identical signals.
                                let reference = wave[(block * frames + offset) % wave.len()];
                                assert!((sample[i] - gain * reference).abs() < 1e-6);
                                let step = (sample[i] - prev[i]).abs();
                                assert!(
                                    step <= 0.04 * gain,
                                    "{count} voices, {frames} frames, block {block}: {step}"
                                );
                            }
                        }
                        prev = sample;
                    }
                    let cursor = ((block + 1) * frames % wave.len()) as f64;
                    assert!(mix.voices.iter().all(|v| v.cursor == cursor));
                }
                assert_eq!(before, CALLS.get());
            }
        }
    }
}

/// Even a one-frame handoff should mix both sides, not switch polarity in a single step.
#[test]
fn overlapping_releases_interpolate_opposite_phases() {
    let mut mix = Mixer::new(48_000, 3);
    mix.budget = Some(VoiceBudget::new(1));
    for level in [0.5, 0.5, -0.5] {
        mix.voices
            .push(Voice::new(Clip::mono(48_000, &[level; 256])).repeat());
    }
    let mut sample = [[0.; 2]];
    mix.render(&mut sample);
    mix.voices[1].priority = 1;
    mix.render(&mut sample);
    assert_eq!(sample[0], [0.5; 2]);
    mix.voices[2].priority = 2;
    mix.render(&mut sample);
    assert_eq!(sample[0], [0.; 2]);
    mix.render(&mut sample);
    assert_eq!(sample[0], [-0.5; 2]);
}

/// Voices that take turns in short blocks leave no more ramps behind than the budget has places.
#[test]
fn ramps_of_lost_voices_stay_within_the_budget() {
    let clip = Clip::mono(48_000, &[0.5; 4_096]);
    let mut voices: Vec<_> = (0..64)
        .map(|_| {
            let mut voice = Voice::new(clip.clone());
            voice.looping = true;
            voice
        })
        .collect();
    let bus = Mixer::new(48_000, 1).bus;
    let mut budget = VoiceBudget::new(4);
    for block in 0..40 {
        for (i, voice) in voices.iter_mut().enumerate() {
            voice.priority = u8::from(i / 4 == block % 16);
        }
        let ramping = |voices: &[Voice]| {
            (voices.iter())
                .filter(|v| (1..128).contains(&v.release_left))
                .count()
        };
        budget.mix(&mut voices, &mut [[0.; 2]; 8], &bus);
        assert_eq!(budget.stats.audible, 4);
        assert_eq!(budget.stats.virtualized, 60);
        assert!(ramping(&voices) <= 4, "block {block}: {}", ramping(&voices));
    }
}
