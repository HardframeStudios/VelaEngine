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
#[cfg(feature = "output")]
#[test]
fn additive_device_render_starts_silent_on_every_chunk() {
    use vela_audio::output::Output;
    let mut scratch = [[0.75; 2]; 3];
    let mut out = [0.; 14];
    let mut add = |frames: &mut [[f32; 2]]| {
        for frame in frames {
            frame[0] += 0.25;
            frame[1] -= 0.5;
        }
    };
    let before = CALLS.get();
    for _ in 0..2 {
        Output::render_into(&mut out, 2, &mut scratch, &mut add);
        assert_eq!(out.as_chunks::<2>().0, &[[0.25, -0.5]; 7]);
    }
    Output::render_into(&mut out[..3], 2, &mut scratch, &mut add);
    assert_eq!(out[..3], [0.25, -0.5, 0.]);
    Output::render_into(&mut out, 2, &mut [], &mut add);
    assert_eq!(out, [0.; 14]);
    assert_eq!(before, CALLS.get());
}

#[cfg(feature = "output")]
#[test]
fn device_conversion_respects_full_scale_and_silences_invalid_pcm() {
    use vela_audio::output::{
        Output,
        cpal::{I24, U24},
    };
    let mut scratch = [[0.; 2]; 3];
    let mut render = |frames: &mut [[f32; 2]]| {
        frames.copy_from_slice(&[[1., -1.], [f32::MAX; 2], [f32::NAN, f32::INFINITY]]);
    };
    let mut signed = [I24::default(); 6];
    let mut unsigned = [U24::default(); 6];
    let mut mono = [I24::default(); 3];
    let mut float = [0.; 6];
    let mut int = [0i32; 6];
    let before = CALLS.get();
    Output::render_into(&mut signed, 2, &mut scratch, &mut render);
    Output::render_into(&mut unsigned, 2, &mut scratch, &mut render);
    Output::render_into(&mut mono, 1, &mut scratch, &mut render);
    Output::render_into(&mut float, 2, &mut scratch, &mut render);
    Output::render_into(&mut int, 2, &mut scratch, &mut render);
    assert_eq!(CALLS.get(), before);
    assert_eq!(
        signed.map(I24::inner),
        [8388607, -8388608, 8388607, 8388607, 0, 0]
    );
    assert_eq!(
        unsigned.map(U24::inner),
        [16777215, 0, 16777215, 16777215, 8388608, 8388608]
    );
    assert_eq!(mono.map(I24::inner), [0, 8388607, 0]);
    assert_eq!(float, [1., -1., 1., 1., 0., 0.]);
    assert_eq!(int, [i32::MAX, i32::MIN, i32::MAX, i32::MAX, 0, 0]);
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
    // Use a periodic tone: the wide filters also see across the loop seam.
    let wave: [_; 128] = std::array::from_fn(|i| {
        [
            (i as f64 * std::f64::consts::TAU * 49. / 128.).sin() as f32,
            1.,
        ]
    });
    assert_eq!(SHARED.lookahead(1.), TAPS / 2);
    for wrap in [false, true] {
        assert_eq!(SHARED.wide.sample(&[], 0., 2., wrap), [0.; 2]);
        assert_eq!(SHARED.wide.sample(&wave, f64::NAN, 2., wrap), [0.; 2]);
        let wide = SHARED.prepare(2., &mut scratch);
        assert_eq!(Sinc::sample_prepared(wide, &[], 0., wrap), [0.; 2]);
    }
    for step in [0.81, 1., 1.025, 1.27, 1.625, 2., 3.42] {
        let phases = SHARED.prepare(step, &mut scratch);
        for i in 0..128 {
            let pos = i as f64 + 0.37;
            let [l, r] = Sinc::sample_prepared(phases, &wave, pos, true);
            let reference = SHARED.sample(&wave, pos, step, true);
            assert_eq!([l, r], reference);
            assert!((r - 1.).abs() < 1e-5);
            if step >= 2. {
                assert!(l.abs() < 0.002);
            }
        }
    }
}
#[test]
fn decimation_rejects_aliases_and_preserves_passband() -> std::io::Result<()> {
    for (source, rate, tone) in [
        (192000, 8000, 8000),
        (96000, 16000, 10000),
        (48000, 16000, 10000),
        (48000, 44100, 23000),
        (48000, 32000, 17000),
        (48000, 24000, 13000),
    ] {
        let input = (0..source / 10)
            .map(|i| {
                [tone, 1000].map(|hz| {
                    (std::f64::consts::TAU * f64::from(i) * f64::from(hz) / f64::from(source)).cos()
                        as f32
                })
            })
            .collect::<Vec<_>>();
        let clip = Clip::new(source, input);
        let mut mix = Mixer::new(rate, 1);
        mix.voices.push(Voice::new(clip.clone()).repeat());
        let mut out = vec![[0.; 2]; (rate / 10) as usize];
        let before = CALLS.get();
        for block in out.chunks_mut(131) {
            mix.render(block);
        }
        assert_eq!(before, CALLS.get());
        let check = |frames: &[[f32; 2]]| {
            let peak = frames.iter().map(|p| p[0].abs()).fold(0f32, f32::max);
            println!("{source} -> {rate} Hz, {tone} Hz residual {peak:.8}");
            assert!(peak < 0.0001);
            let rms =
                (frames.iter().map(|p| p[1] * p[1]).sum::<f32>() / frames.len() as f32).sqrt();
            assert!((rms - std::f32::consts::FRAC_1_SQRT_2).abs() < 0.001);
        };
        check(&out);
        #[cfg(feature = "archive")]
        {
            let baked = clip.resampled(rate)?;
            assert_eq!(baked.frames.len(), out.len());
            // Non-looping assets are zero-padded. Exclude the start/end
            // transients of the abrupt cosine cut from the spectral check.
            check(&baked.frames[160..out.len() - 160]);
            assert!(clip.resampled(0).is_err());
        }
    }
    Ok(())
}

#[test]
fn rate_changes_rescale_phase_not_pitch() {
    let mut mix = Mixer::new(48000, 1);
    mix.voices.push(Voice::new(Clip::mono(48000, &[1.; 96])));
    mix.render(&mut [[0.; 2]]);
    mix.bus.rate = 96000;
    mix.render(&mut [[0.; 2]; 128]);
    assert_eq!(mix.voices[0].cursor, 65.);
    assert!(mix.voices[0].playing);
    mix.voices[0].seek(0.25);
    mix.render(&mut [[0.; 2]]);
    mix.voices[0].pitch = 1.5;
    mix.render(&mut [[0.; 2]; 32]);
    mix.bus.rate = 48000;
    mix.render(&mut [[0.; 2]]);
    assert_eq!(
        mix.voices[0].cursor,
        0.75 + 16. + 528. / 512. + 1. + 33. / 256.
    );
    assert_eq!(mix.voices[0].ramps.step_left, 95);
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
    mix.voices[1].pitch = 2.;
    mix.voices[1].restart();
    mix.render(&mut out);
    assert!(!mix.voices[1].playing);
    assert_eq!(mix.voices[1].cursor, 1.);
    assert_eq!(mix.voices[1].phase_ticks, 48000.);
}

#[test]
fn invalid_gain_is_local_and_never_enters_automation() {
    let mut mix = Mixer::new(48000, 2);
    mix.voices.push(Voice::new(Clip::mono(48000, &[0.25; 512])));
    mix.voices.push(Voice::new(Clip::mono(48000, &[0.5; 512])));
    let mut block = [[0.; 2]; 128];
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let cursor = mix.voices[0].cursor;
        mix.voices[0].gain = invalid;
        mix.render(&mut block[..1]);
        assert_eq!(block[0], [0.5; 2]);
        assert_eq!(mix.voices[0].cursor, cursor);
        mix.voices[0].gain = 1.;
        mix.render(&mut block);
        assert_eq!(block, [[0.75; 2]; 128]);
    }
}

#[test]
fn opposing_extreme_gains_cross_zero_without_overflow() {
    let mut mix = Mixer::new(48000, 1);
    mix.voices.push(Voice::new(Clip::mono(48000, &[1.; 130])));
    mix.voices[0].gain = f32::MAX;
    mix.render(&mut [[0.; 2]]);
    mix.voices[0].gain = -f32::MAX;
    let mut output = [[0.; 2]; 129];
    mix.render(&mut output);
    assert!(output.as_flattened().iter().all(|s| s.is_finite()));
    assert!(output[0][0] > 0.);
    assert_eq!(output[63], [0.; 2]);
    assert_eq!(output[127], [-f32::MAX; 2]);
    assert_eq!(output[128], output[127]);
}

#[test]
fn automation_follows_frames_not_callbacks() {
    let signal: [_; 1024] = std::array::from_fn(|i| [1., (i as f32 * 0.2).sin()]);
    let clip = Clip::new(48000, signal);
    let render = |size: usize, retarget: bool| {
        let mut mix = Mixer::new(48000, 1);
        mix.voices.push(Voice::new(clip.clone()));
        mix.render(&mut [[0.; 2]]);
        mix.voices[0].gain = 0.;
        mix.voices[0].pitch = 1.375;
        let mut out = [[0.; 2]; 256];
        let split = if retarget { 53 } else { out.len() };
        for block in out[..split].chunks_mut(size) {
            mix.render(block);
        }
        if retarget {
            mix.voices[0].gain = 1.;
            for block in out[split..].chunks_mut(size) {
                mix.render(block);
            }
        }
        (out, mix.voices[0].cursor)
    };
    for retarget in [false, true] {
        let expected = render(256, retarget);
        for size in [128, 64, 17, 1] {
            assert_eq!(render(size, retarget), expected);
        }
        let (out, cursor) = expected;
        assert_eq!(cursor, 1. + 256. + 0.375 * (64.5 + 128.));
        if retarget {
            let last = 1. - 53. / 128.;
            assert!((out[53][0] - (last + (1. - last) / 128.)).abs() < 1e-6);
        } else {
            assert!((out[63][0] - 0.5).abs() < 1e-6);
            assert_eq!(out[127], [0.; 2]);
        }
    }
}

#[test]
fn rational_phase_ends_and_wraps_on_the_exact_frame() {
    for n in [147, 441, 4410, 44100] {
        let clip = Clip::mono(44100, &vec![1.; n]);
        let mut mix = Mixer::new(48000, 1);
        mix.voices.push(Voice::new(clip));
        let mut body = vec![[0.; 2]; n / 147 * 160 - 1];
        for block in body.chunks_mut(113) {
            mix.render(block);
        }
        assert!(mix.voices[0].playing);
        let mut last = [[0.; 2]];
        mix.render(&mut last);
        assert!(!mix.voices[0].playing);
        assert_eq!(mix.voices[0].cursor, n as f64);
        assert!(last[0][0] > 0.);
    }
    let mut mix = Mixer::new(48000, 1);
    let wave: [_; 441] = std::array::from_fn(|i| (i as f32 * 0.13).sin());
    mix.voices
        .push(Voice::new(Clip::mono(44100, &wave)).repeat());
    let mut loops = [[0.; 2]; 1440];
    for block in loops.chunks_mut(37) {
        mix.render(block);
    }
    assert_eq!(mix.voices[0].cursor, 0.);
    assert_eq!(loops[..480], loops[480..960]);
    assert_eq!(loops[..480], loops[960..]);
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
#[cfg(feature = "spatial")]
#[test]
fn spatial_average_and_doppler_stay_finite_at_extremes() {
    use glam::Vec3;
    use vela_audio::spatial::Emitter;
    let mut mix = Mixer::new(48000, 1);
    let clip = Clip::new(48000, [[f32::MAX; 2], [f32::MIN; 2], [f32::MIN, f32::MAX]]);
    mix.voices.push(Voice::new(clip).at(Vec3::X));
    let mut out = [[0.; 2]; 3];
    mix.render(&mut out);
    assert_eq!(out, [[0., f32::MAX], [0., f32::MIN], [0., 0.]]);

    let mut emitter = Emitter {
        position: Vec3::ONE,
        velocity: Vec3::splat(f32::MAX),
        doppler_factor: 0.,
        ..Default::default()
    };
    mix.bus.listener.velocity = -emitter.velocity;
    assert_eq!(mix.bus.listener.field(emitter).doppler, 1.);
    let mut voice = Voice::new(Clip::mono(48000, &[1.; 3]));
    voice.emitter = Some(emitter);
    mix.voices[0] = voice;
    mix.render(&mut out);
    assert!(out.iter().flatten().all(|&s| s > 0. && s.is_finite()));
    assert_eq!(mix.voices[0].cursor, 3.);
    emitter.doppler_factor = f32::MAX;
    assert_eq!(mix.bus.listener.field(emitter).doppler, 0.25);
    mix.bus.listener.sound_speed = f32::MAX;
    mix.bus.listener.velocity = emitter.velocity;
    assert_eq!(mix.bus.listener.field(emitter).doppler, 1.);
}

#[cfg(feature = "spatial")]
#[test]
fn finite_extreme_positions_preserve_direction_and_mix() {
    use glam::Vec3;
    use vela_audio::spatial::Emitter;
    let mut mix = Mixer::new(48000, 1);
    let mut emitter = Emitter {
        position: Vec3::X * 1e20,
        rolloff: 0.,
        ..Default::default()
    };
    let field = mix.bus.listener.field(emitter);
    assert_eq!(field.direction, Vec3::X);
    assert_eq!(field.attenuation, 1.);
    assert_eq!(field.doppler, 1.);
    let mut voice = Voice::new(Clip::mono(48000, &[1.; 4]));
    voice.emitter = Some(emitter);
    mix.voices.push(voice);
    let mut out = [[0.; 2]; 4];
    mix.render(&mut out);
    assert_eq!(out, [[0., 1.]; 4]);
    emitter.position = Vec3::splat(f32::MAX);
    emitter.rolloff = 1.;
    mix.bus.listener.position = -emitter.position;
    let field = mix.bus.listener.field(emitter);
    assert!(field.direction.is_normalized());
    assert!(field.attenuation.is_finite());
}

#[cfg(feature = "hrtf")]
#[test]
fn full_sphere_keeps_independent_left_and_right_measurements() {
    use glam::Vec3;
    use vela_audio::hrtf::{Bank, Coverage};
    let mut bank = Bank {
        rate: 48000,
        taps: 1,
        coverage: Coverage::FullSphere,
        directions: vec![Vec3::X, Vec3::NEG_X],
        impulses: vec![[1., 2.], [3., 4.]],
    };
    assert_eq!(bank.convolve(bank.nearest(Vec3::X), &[1.]), [1., 2.]);
    assert_eq!(bank.convolve(bank.nearest(Vec3::NEG_X), &[1.]), [3., 4.]);
    bank.coverage = Coverage::MirroredRight;
    assert_eq!(bank.convolve(bank.nearest(Vec3::NEG_X), &[1.]), [2., 1.]);
}

#[cfg(feature = "hrtf")]
#[test]
fn bank_changes_rebuild_history_off_thread_or_bypass() -> std::io::Result<()> {
    use glam::Vec3;
    use vela_audio::hrtf::{Bank, Binaural};
    let mut mix = Mixer::new(48000, 1);
    let next = Bank::measured(48000, mix.bus.sinc);
    let mut filter = Binaural::new(Bank::measured(44100, mix.bus.sinc));
    filter.aim(Vec3::X);
    filter.process(1.);
    filter.aim(Vec3::NEG_X);
    filter.aim(Vec3::Y);
    filter.replace_bank(next.clone())?;
    assert!(filter.ready());
    assert_eq!(filter.history.len(), 280);
    let malformed = std::sync::Arc::new(Bank {
        rate: 48000,
        taps: usize::MAX,
        coverage: vela_audio::hrtf::Coverage::FullSphere,
        directions: vec![Vec3::X],
        impulses: vec![[0.; 2]],
    });
    assert!(filter.replace_bank(malformed).is_err());
    assert!(filter.ready());
    assert!(std::sync::Arc::ptr_eq(&filter.bank, &next));
    assert_eq!(
        (filter.direction, filter.pending, filter.fade, filter.tail),
        (None, None, 0, 0)
    );
    filter.aim(Vec3::X);
    assert!((0..140).all(|_| filter.process(0.) == [0.; 2]));

    // Public field assignment must not reinterpret old history or offsets.
    filter.replace_bank(Bank::measured(44100, mix.bus.sinc))?;
    filter.aim(Vec3::X);
    filter.process(1.);
    filter.bank = next.clone();
    assert!(!filter.ready());
    assert_eq!(filter.process(0.), [0.; 2]);
    let mut voice = Voice::new(Clip::mono(48000, &[1.; 256])).at(Vec3::X);
    voice.binaural = Some(filter);
    mix.voices.push(voice);
    let mut out = [[0.; 2]; 128];
    let before = CALLS.get();
    mix.render(&mut out);
    assert_eq!(before, CALLS.get());
    assert_eq!(out, [[0., 1.]; 128]);
    let filter = mix.voices[0]
        .binaural
        .as_mut()
        .ok_or(std::io::ErrorKind::NotFound)?;
    filter.replace_bank(next)?;
    mix.render(&mut out);
    assert!(out.iter().flatten().any(|x| x.abs() > 0.01));
    Ok(())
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
        let mut output = [[0.; 2]; 128];
        for block in output[..127].chunks_mut(13) {
            mix.render(block);
        }
        assert!(mix.voices[0].playing);
        mix.render(&mut output[127..]);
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

#[cfg(feature = "hrtf")]
#[test]
fn explicit_and_external_seeks_discard_binaural_history() {
    use glam::Vec3;
    use vela_audio::hrtf::{Bank, Binaural};
    let mut mix = Mixer::new(44100, 1);
    let mut input = [0.; 512];
    input[0] = 1.;
    let mut voice = Voice::new(Clip::mono(44100, &input)).at(Vec3::X);
    voice.binaural = Some(Binaural::new(Bank::measured(44100, mix.bus.sinc)));
    mix.voices.push(voice);
    for seek in [Some(256.), None, Some(1.)] {
        mix.voices[0].restart();
        mix.render(&mut [[0.; 2]]);
        if let Some(frame) = seek {
            mix.voices[0].seek(frame);
        } else {
            mix.voices[0].cursor = 256.;
        }
        let mut output = [[0.; 2]; 128];
        mix.render(&mut output);
        assert_eq!(output, [[0.; 2]; 128]);
    }
}

#[cfg(feature = "hrtf")]
#[test]
fn pending_direction_starts_at_fade_boundary() -> Result<(), &'static str> {
    use glam::Vec3;
    use vela_audio::hrtf::{Bank, Binaural};
    let mut mix = Mixer::new(44100, 1);
    let mut voice = Voice::new(Clip::mono(44100, &[1.; 1024])).at(Vec3::X);
    voice.binaural = Some(Binaural::new(Bank::measured(44100, mix.bus.sinc)));
    mix.voices.push(voice);
    let mut render = |size| -> Result<_, &'static str> {
        mix.voices[0].restart();
        for dir in [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Z] {
            mix.voices[0].emitter.as_mut().ok_or("source")?.position = dir;
            mix.render(&mut [[0.; 2]; 16]);
        }
        let mut out = [[0.; 2]; 512];
        for block in out.chunks_mut(size) {
            mix.render(block);
        }
        let filter = mix.voices[0].binaural.as_ref().ok_or("filter")?;
        assert_eq!(filter.direction, Some(Vec3::NEG_Z));
        assert_eq!(filter.pending, None);
        assert_eq!(filter.fade, 0);
        Ok(out)
    };
    assert_eq!(render(512)?, render(32)?);
    Ok(())
}

#[cfg(feature = "hrtf")]
#[test]
fn binaural_bypass_discards_frozen_impulse() {
    use glam::Vec3;
    use vela_audio::hrtf::{Bank, Binaural};
    let mut mix = Mixer::new(44100, 1);
    let mut input = [0.; 512];
    input[0] = 1.;
    let mut voice = Voice::new(Clip::mono(44100, &input)).at(Vec3::X);
    voice.binaural = Some(Binaural::new(Bank::measured(44100, mix.bus.sinc)));
    mix.voices.push(voice);
    for remove_emitter in [true, false] {
        mix.voices[0].restart();
        mix.render(&mut [[0.; 2]]);
        let emitter = mix.voices[0].emitter;
        if remove_emitter {
            mix.voices[0].emitter = None;
        } else {
            mix.bus.rate = 48000;
        }
        mix.render(&mut [[0.; 2]; 256]);
        mix.bus.rate = 44100;
        mix.voices[0].emitter = emitter;
        let mut output = [[0.; 2]; 128];
        mix.render(&mut output);
        assert!(mix.voices[0].playing);
        assert_eq!(output, [[0.; 2]; 128]);
    }
}
