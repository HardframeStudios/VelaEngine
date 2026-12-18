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
