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

/// Every render path must hear the voices the budget allows and no others. The oracle
/// ranks by brute force and renders each winner alone.
#[test]
fn every_render_path_obeys_the_budget() {
    let mut state = 0x9e37_79b9_u32;
    let mut random = move |n: u32| {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state % n
    };
    let pcm: Vec<f32> = (0..911).map(|i| (i as f32 * 0.37).sin() * 0.83).collect();
    let clips = [
        Clip::mono(48_000, &pcm),
        Clip::mono_compact(48_000, pcm.clone()),
        Clip::mono(44_100, &pcm),
    ];
    let mut dropped = 0;
    for round in 0..300 {
        let n = 1 + random(29) as usize;
        let limit = random(9) as usize;
        let budgeted = round % 7 != 0;
        let plain = round % 3 == 0;
        let newest = round % 2 == 0;
        let bank: Vec<_> = (0..n)
            .map(|_| {
                let send = match random(if plain { 1 } else { 7 }) {
                    0 => SendGain::default(),
                    1 => SendGain::new(0., 1.),
                    2 => SendGain::new(0., 0.),
                    3 => SendGain::new(f32::NAN, f32::INFINITY),
                    4 => SendGain::new(f32::NEG_INFINITY, random(991) as f32 / 1409.),
                    _ => SendGain::new(
                        random(1009) as f32 / 673. - 0.7,
                        random(1013) as f32 / 877. - 0.3,
                    ),
                };
                let gain = random(997) as f32 / 1777.;
                (send, gain, random(3), random(3) as u8, random(5))
            })
            .collect();
        let voice = |slot: usize| {
            let (send, gain, clip, priority, kind) = bank[slot];
            let mut v = Voice::new(clips[clip as usize].clone());
            (v.send, v.gain, v.priority) = (send, gain, priority);
            v.onset = (slot * 7 % 31) as u64;
            v.looping = kind != 0;
            if kind == 1 {
                // Partly faded: it ranks by what is left of its gain.
                v.begin_fade_out(211);
                v.fade_out_left = 97;
            }
            v
        };
        let mixer = || {
            let mut m = Mixer::new(48_000, n);
            m.voices.extend((0..n).map(voice));
            m.budget = budgeted.then(|| VoiceBudget::new(limit));
            if newest && let Some(b) = &mut m.budget {
                b.tie_breaker = TieBreaker::NewestOnset;
            }
            m
        };
        let frames = [61, 256, 257, 1021][random(4) as usize];
        let mut m = mixer();
        let mut dry = vec![[f32::NAN; 2]; frames];
        let mut wet = dry.clone();
        let before = CALLS.get();
        m.render_with_sends(&mut dry, &mut wet);
        assert_eq!(before, CALLS.get(), "round {round} allocated");

        let mut order: Vec<_> = (0..n)
            .map(|slot| {
                let SendGain { dry, reverb } = bank[slot].0;
                let heard = [dry, reverb].map(|g| if g.is_finite() { g.abs() } else { 0. });
                let fade = if bank[slot].4 == 1 { 97. / 211. } else { 1. };
                let level = bank[slot].1 * fade * heard[0].max(heard[1]);
                let tie = if newest { slot * 7 % 31 } else { n - slot };
                (bank[slot].3, level, tie, slot)
            })
            .filter(|&(_, level, ..)| !budgeted || level > 0.0001)
            .collect();
        order.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.total_cmp(&a.1)).then(b.2.cmp(&a.2)));
        if budgeted {
            dropped += order.len().saturating_sub(limit);
            order.truncate(limit);
            let stats = m.budget.as_ref().map(|b| b.stats);
            let expected = VoiceStats {
                audible: order.len(),
                virtualized: n - order.len(),
            };
            assert_eq!(stats, Some(expected), "round {round}");
        }
        let mut expected = [vec![[0.; 2]; frames], vec![[0.; 2]; frames]];
        for &(.., slot) in &order {
            let mut alone = vec![[0.; 2]; frames];
            voice(slot).mix(&mut alone, &m.bus);
            let send = bank[slot].0;
            simd::add_scalar(&mut expected[0], &alone, [send.dry; 2]);
            simd::add_scalar(&mut expected[1], &alone, [send.reverb; 2]);
        }
        for (actual, expected) in [&dry, &wet].into_iter().zip(&expected) {
            for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
                assert!(
                    (a[0] - b[0]).abs() < 1e-5 && (a[1] - b[1]).abs() < 1e-5,
                    "round {round}, frame {i} of {frames}: {a:?}, expected {b:?}"
                );
            }
        }
        let mut single = mixer();
        let mut out = vec![[0.; 2]; frames];
        single.render(&mut out);
        // One output has no routes: sends must not change it.
        let mut unsent = mixer();
        unsent
            .voices
            .iter_mut()
            .for_each(|v| v.send = SendGain::default());
        let mut same = vec![[0.; 2]; frames];
        unsent.render(&mut same);
        assert_eq!(out, same, "round {round}");
        if plain {
            assert_eq!(out, dry, "round {round}");
            for (a, b) in single.voices.iter().zip(&m.voices) {
                assert_eq!((a.cursor, a.playing), (b.cursor, b.playing));
            }
        }
    }
    assert!(dropped > 100, "the budget never had to choose: {dropped}");
}

#[test]
fn sends_clear_both_buffers_past_the_shorter_one() {
    for rate in [48_000, 0] {
        let mut mix = Mixer::new(rate, 1);
        mix.voices
            .push(Voice::new(Clip::mono(48_000, &[0.37; 19])).repeat());
        for (n, k) in [(301, 197), (197, 301), (301, 0)] {
            let (mut dry, mut wet) = (vec![[7.; 2]; n], vec![[7.; 2]; k]);
            mix.render_with_sends(&mut dry, &mut wet);
            let sounding = if rate == 0 { 0 } else { n.min(k) };
            assert!(dry[..sounding].iter().all(|f| *f == [0.37; 2]));
            assert!(dry[sounding..].iter().chain(&wet).all(|f| *f == [0.; 2]));
        }
    }
}

/// A stopped voice must give its slot back by the end of its fade, whatever keeps it
/// from sounding, in every render path.
#[test]
fn a_stopped_voice_frees_its_slot_even_when_silent() -> Result<(), AudioError> {
    type Silence = fn(&mut AudioRenderer, AudioHandle);
    #[cfg(feature = "spatial")]
    fn at(x: f32) -> spatial::Emitter {
        spatial::Emitter {
            position: glam::Vec3::new(x, 0.3, -1.7),
            ..Default::default()
        }
    }
    let cases: &[(&str, Silence)] = &[
        ("audible", |_, _| {}),
        ("gain 0", |r, h| r.apply(AudioCommand::Gain(h, 0.))),
        ("gain NaN", |r, h| r.apply(AudioCommand::Gain(h, f32::NAN))),
        ("pitch 0", |r, h| r.apply(AudioCommand::Pitch(h, 0.))),
        ("pitch -1", |r, h| r.apply(AudioCommand::Pitch(h, -1.))),
        ("pitch NaN", |r, h| {
            r.apply(AudioCommand::Pitch(h, f32::NAN))
        }),
        ("bus muted", |r, _| {
            r.apply(AudioCommand::BusGain(AudioBus::Effects, 0.))
        }),
        ("bus infinite", |r, _| {
            r.apply(AudioCommand::BusGain(AudioBus::Effects, f32::INFINITY))
        }),
        ("no budget at all", |r, _| r.mixer.budget = None),
        ("budget 0", |r, _| {
            r.mixer.budget = Some(VoiceBudget::new(0))
        }),
        ("outranked", |r, h| {
            r.mixer.voices.iter_mut().for_each(|v| v.priority = 200);
            r.apply(AudioCommand::Priority(h, 0));
            r.mixer.budget = Some(VoiceBudget::new(2));
        }),
        ("cursor NaN", |r, h| {
            if let Some(v) = r.voice(h) {
                v.cursor = f64::NAN;
            }
        }),
        #[cfg(feature = "spatial")]
        ("20 km away", |r, h| {
            r.apply(AudioCommand::Spatial(h, at(20_000.), 1.))
        }),
        #[cfg(feature = "spatial")]
        ("behind a wall", |r, h| {
            r.apply(AudioCommand::Spatial(h, at(1.), 0.))
        }),
        #[cfg(feature = "spatial")]
        ("nowhere", |r, h| {
            r.apply(AudioCommand::Spatial(h, at(f32::NAN), 1.))
        }),
    ];
    let clip = Clip::mono(44_100, &[0.37; 7919]);
    for &(name, silence) in cases {
        for (looping, sends) in [(true, false), (true, true), (false, false), (false, true)] {
            for (fade, block) in [(192_usize, 61), (192, 1021), (3509, 480)] {
                let cell = format!("{name}, looping {looping}, sends {sends}, {fade}/{block}");
                let (mut control, mut renderer) =
                    AudioRenderer::channel(48_000, [clip.clone()], 5, 5, 64);
                let other = Playback {
                    looping: true,
                    gain: 0.9,
                    ..Default::default()
                };
                control.play(0, other)?;
                control.play(0, other)?;
                let send = if sends {
                    SendGain::new(0.6, 0.3)
                } else {
                    SendGain::default()
                };
                let voice = Playback {
                    looping,
                    gain: 0.7,
                    send,
                    ..Default::default()
                };
                let h = control.play(0, voice)?;
                let mut dry = vec![[0.; 2]; block];
                let mut wet = dry.clone();
                let mut render = |r: &mut AudioRenderer| {
                    if sends {
                        r.render_with_sends(&mut dry, &mut wet);
                    } else {
                        r.render(&mut dry);
                    }
                };
                render(&mut renderer);
                silence(&mut renderer, h);
                // Gain ramps settle, so that a muted voice is really silent.
                (0..256_usize.div_ceil(block)).for_each(|_| render(&mut renderer));
                // Silence alone, or an invalid control, never ends a voice.
                control.collect();
                assert!(control.contains(h), "{cell}: ended before the stop");
                control.stop_fade(h, fade as f32 / 48_000.)?;
                (0..fade.div_ceil(block)).for_each(|_| render(&mut renderer));
                control.collect();
                assert!(!control.contains(h), "{cell}: slot still held");
            }
        }
    }
    Ok(())
}

/// However stops overlap, the gain only falls and the earliest end wins.
#[test]
fn overlapping_stops_never_raise_the_gain() {
    let bus = Mixer::new(48_000, 1).bus;
    let mut state = 0x9e37_79b9_u32;
    let mut random = move |n: u32| {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        1 + state % n
    };
    let mut out = vec![[0.; 2]; 5000];
    for round in 0..2000 {
        let mut voice = Voice::new(Clip::mono(48_000, &[1.; 61])).repeat();
        let (mut last, mut end) = (1_f32, u32::MAX);
        for _ in 0..4 {
            let stop = random(4999);
            voice.begin_fade_out(stop);
            end = end.min(stop);
            let frames = random(end) as usize;
            out[..frames].fill([0.; 2]);
            voice.mix(&mut out[..frames], &bus);
            for [gain, _] in &out[..frames] {
                assert!(*gain <= last + 1e-6, "round {round}: {last} -> {gain}");
                last = *gain;
            }
            end -= frames as u32;
            assert_eq!(voice.playing, end > 0, "round {round}");
            if end == 0 {
                break;
            }
        }
    }
    let mut voice = Voice::new(Clip::mono(48_000, &[1.; 61])).repeat();
    voice.begin_fade_out(u32::MAX);
    voice.begin_fade_out(u32::MAX - 1);
    // Still at full gain, and the product of the two does not overflow.
    assert_eq!(voice.fade_out_left, u32::MAX - 1);
    assert_eq!(voice.fade_out_total, u32::MAX - 1);
    voice.begin_fade_out(0);
    assert!(!voice.playing);
    assert_eq!((voice.fade_out_left, voice.fade_out_total), (0, 0));
}
