use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};
use vela_audio::{Clip, Mixer, Voice, simd};

struct Counting;
thread_local! {static CALLS: Cell<usize> = const { Cell::new(0) };}
#[global_allocator]
static ALLOCATOR: Counting = Counting;
// SAFETY: TLS counter has no destructor or allocation; pointer ownership,
// size and alignment are passed through unchanged to the system allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.set(CALLS.get() + 1);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        CALLS.set(CALLS.get() + 1);
        unsafe { System.dealloc(ptr, layout) }
    }
}
#[test]
fn render_neither_allocates_nor_frees() {
    let mut mix = Mixer::new(48000, 4);
    let clip = Clip::mono(48000, &[0.1; 133]);
    mix.voices.push(Voice::new(clip.clone()));
    let mut pitched = Voice::new(clip.clone()).repeat();
    pitched.pitch = 1.5;
    mix.voices.push(pitched);
    #[cfg(feature = "hrtf")]
    {
        use vela_audio::hrtf::{Bank, Binaural};
        let mut voice = Voice::new(clip).at(glam::Vec3::X);
        voice.binaural = Some(Binaural::new(Bank::measured(48000, mix.bus.sinc)));
        mix.voices.push(voice);
    }
    #[cfg(feature = "stream")]
    {
        let (mut tx, track) = vela_audio::stream::Music::channel(2);
        assert!(tx.push([0.1; 2]).is_ok());
        mix.music.push(track);
    }
    let mut output = [[0.; 2]; 131];
    let before = CALLS.get();
    for _ in 0..5 {
        mix.render(&mut output);
        std::hint::black_box(&output);
    }
    assert_eq!(before, CALLS.get());
    assert!(!mix.voices[0].playing);
    assert!(output.iter().flatten().all(|s| (s - 0.1).abs() < 1e-5));
}
#[test]
fn native_matches_scalar_on_unaligned_and_partial_blocks() {
    let src: [_; 71] = std::array::from_fn(|i| [(i as f32).cos(), (i as f32).sin()]);
    let coeff: [_; 69] = std::array::from_fn(|i| 1. / (i + 1) as f32);
    for n in 0..=70 {
        let input = &src[1..=n];
        let mut a = [[0.4; 2]; 69];
        let mut b = a;
        simd::add(&mut a, input, [0.4, -0.1]);
        simd::add_scalar(&mut b, input, [0.4, -0.1]);
        assert!(
            a.iter()
                .flatten()
                .zip(b.iter().flatten())
                .all(|(l, r)| (l - r).abs() < 1e-6)
        );
        let x = simd::dot(input, &coeff);
        let y = simd::dot_scalar(input, &coeff);
        assert!(x.into_iter().zip(y).all(|(l, r)| (l - r).abs() < 1e-5));
    }
}
#[test]
fn prepared_filter_matches_dynamic_and_suppresses_aliases() {
    use vela_audio::resample::{PHASES, SHARED, Sinc, TAPS};
    let mut scratch = [[0.; TAPS]; PHASES + 1];
    let wave: [_; 128] = std::array::from_fn(|i| [(i as f32 * 2.4).sin(), 1.]);
    for step in [0.81, 1.025, 1.27, 2., 3.42] {
        let phases = SHARED.prepare(step, &mut scratch);
        for i in 0..128 {
            let pos = i as f64 + 0.37;
            let [l, r] = Sinc::sample_prepared(phases, &wave, pos, true);
            let reference = SHARED.sample(&wave, pos, step, true);
            assert!((l - reference[0]).abs() < 1e-5 && (r - 1.).abs() < 1e-5);
            if step >= 2. && (12..116).contains(&i) {
                assert!(l.abs() < 0.002);
            }
        }
    }
}
#[test]
fn loop_finish_and_restart() {
    let mut mix = Mixer::new(48000, 2);
    mix.voices
        .push(Voice::new(Clip::new(48000, [[0., 1.], [1., 0.]])).repeat());
    mix.voices.push(Voice::new(Clip::mono(48000, &[0.25])));
    let mut out = [[0.; 2]; 3];
    mix.render(&mut out);
    assert_eq!(out, [[0.25, 1.25], [1., 0.], [0., 1.]]);
    mix.voices[1].restart();
    mix.render(&mut out);
    assert_eq!(out, [[1.25, 0.25], [0., 1.], [1., 0.]]);
}
#[cfg(feature = "spatial")]
#[test]
fn listener_orientation_falloff_and_relative_speed() {
    use glam::{Quat, Vec3};
    use vela_audio::spatial::{Emitter, Listener};
    let mut listener = Listener::default();
    let mut e = Emitter {
        position: 4. * Vec3::X,
        velocity: -34.3 * Vec3::X,
        ..Default::default()
    };
    let f = listener.field(e);
    assert_eq!(f.pan, [0., 1.]);
    assert_eq!(f.attenuation, 0.25);
    assert!((f.doppler - 1. / 0.9).abs() < 1e-5);
    listener.velocity = e.velocity;
    listener.rotation = Quat::from_rotation_y(std::f32::consts::PI);
    assert_eq!(listener.field(e).doppler, 1.);
    assert_eq!(listener.field(e).pan, [1., 0.]);
    e.velocity = Vec3::X * 400.;
    assert!(listener.field(e).doppler < 1.);
    e.position = Vec3::ZERO;
    let f = listener.field(e);
    assert_eq!(f.doppler, 1.);
    assert_eq!(f.attenuation, 1.);
    let mut mix = Mixer::new(48000, 1);
    e.position = 4. * Vec3::X;
    e.velocity = -34.3 * Vec3::X;
    let mut voice = Voice::new(Clip::mono(48000, &[1.; 200])).repeat();
    voice.emitter = Some(e);
    mix.voices.push(voice);
    let mut out = [[0.; 2]; 90];
    mix.render(&mut out);
    assert!((mix.voices[0].cursor - 100.).abs() < 0.001);
    assert!((out[42][1] - 0.25).abs() < 1e-5);
    assert_eq!(out[42][0], 0.);
}
#[cfg(feature = "hrtf")]
#[test]
fn measured_ear_delay_mirrors_and_tail_survives_blocks() {
    use glam::Vec3;
    use vela_audio::hrtf::{Bank, Binaural};
    let mut mix = Mixer::new(44100, 1);
    let bank = Bank::measured(44100, mix.bus.sinc);
    let mut impulse = |dir| {
        let mut voice = Voice::new(Clip::mono(44100, &[1.])).at(dir);
        voice.binaural = Some(Binaural::new(bank.clone()));
        mix.voices.clear();
        mix.voices.push(voice);
        let mut output = [[0.; 2]; 161];
        for block in output.chunks_mut(13) {
            mix.render(block);
        }
        assert!(!mix.voices[0].playing);
        output
    };
    let right = impulse(Vec3::X);
    let left = impulse(Vec3::NEG_X);
    for (r, l) in right.iter().zip(left) {
        assert_eq!(r[0], l[1]);
        assert_eq!(r[1], l[0]);
    }
    let arrival = |ear: usize| right.iter().position(|x| x[ear].abs() > 0.01);
    assert!(arrival(0).is_some() && arrival(1).is_some() && arrival(1) < arrival(0));
}
