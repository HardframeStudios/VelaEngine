use super::render::CALLS;
use glam::Vec3;
use vela_audio::{Clip, Mixer, Voice};

#[test]
fn wall_passes_bass_and_smoothly_returns_to_bypass() {
    let mut mixer = Mixer::new(48000, 1);
    let mut voice = Voice::new(Clip::mono(48000, &[1., -1.]))
        .repeat()
        .at(Vec3::X);
    voice.transmission = 0.25;
    mixer.voices.push(voice);
    let mut block = [[0.; 2]; 256];
    let before = CALLS.get();
    mixer.render(&mut block);
    assert!(block[255][1].abs() < 0.03);
    mixer.voices[0].transmission = 1.;
    mixer.render(&mut block);
    assert!(block[0][1].abs() < 0.05);
    assert_eq!(block[127], [0., -1.]);
    assert!(!mixer.voices[0].obstruction.active());
    assert_eq!(before, CALLS.get());
    let voice = &mut mixer.voices[0];
    voice.clip = Clip::mono(48000, &[1.]);
    voice.transmission = 0.25;
    voice.seek(0.);
    mixer.render(&mut block);
    assert!((block[255][1] - 0.25).abs() < 1e-6);
}

#[test]
fn transmitted_impulse_drains_across_callbacks_before_releasing_the_voice() {
    let mut mixer = Mixer::new(48000, 1);
    let mut voice = Voice::new(Clip::mono(48000, &[1.])).at(Vec3::X);
    voice.transmission = 0.25;
    #[cfg(feature = "hrtf")]
    {
        use vela_audio::hrtf::{Bank, Binaural};
        voice.binaural = Some(Binaural::new(Bank::measured(48000, mixer.bus.sinc)));
    }
    mixer.voices.push(voice);
    let mut whole = [[0.; 2]; 1024];
    mixer.render(&mut whole);
    assert!(!mixer.voices[0].playing);
    assert!(whole[1..].iter().flatten().any(|s| s.abs() > 1e-5));
    let voice = &mut mixer.voices[0];
    voice.restart();
    let mut split = [[0.; 2]; 1024];
    for frame in &mut split {
        mixer.render(std::slice::from_mut(frame));
    }
    assert_eq!(split, whole);
    assert!(!mixer.voices[0].playing);
}
