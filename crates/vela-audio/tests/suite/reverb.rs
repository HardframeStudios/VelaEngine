use super::render::CALLS;
use vela_audio::reverb::{Reverb, ReverbSettings};

#[test]
fn stereo_room_is_continuous_decaying_and_allocation_free() -> Result<(), &'static str> {
    let mut room = Reverb::new(48000, ReverbSettings::default()).ok_or("room")?;
    let mut impulse = vec![[0.; 2]; 48000];
    impulse[0] = [1., -1.];
    let mut split = impulse.clone();
    let calls = CALLS.get();
    room.process(&mut impulse);
    room.reset();
    for chunk in split.chunks_mut(37) {
        room.process(chunk);
    }
    assert_eq!(calls, CALLS.get());
    assert_eq!(split, impulse);
    assert_eq!(impulse[0], [1., -1.]);
    assert!(impulse[1..room.paths[0]].iter().all(|&x| x == [0.; 2]));
    assert!(impulse[room.paths[0]][0] > 0.1);
    assert_eq!(impulse[room.paths[0]][1], 0.);
    assert!(impulse[room.paths[0] + room.ear_delay][1] > 0.05);
    let energy = |samples: &[[f32; 2]]| samples.as_flattened().iter().map(|x| x * x).sum::<f32>();
    let diffuse = &impulse[2400..12000];
    let initial = energy(diffuse);
    let tail = energy(&impulse[38400..]);
    assert!(initial > 0.001 && tail > 0. && tail < initial * 0.01);
    let cross = diffuse.iter().map(|[l, r]| l * r).sum::<f32>();
    assert!(2. * cross.abs() < 0.2 * initial);
    room.reset();
    assert_eq!(room.wet([f32::MAX, f32::NAN]), [0.; 2]);
    let mut bad = [[f32::NAN, f32::INFINITY]];
    room.process(&mut bad);
    assert_eq!(bad, [[0.; 2]]);
    assert!((0..4800).all(|_| room.wet([0.; 2]) == [0.; 2]));
    Ok(())
}

#[test]
fn feedback_is_orthogonal_and_damped_per_path() -> Result<(), &'static str> {
    let x = [-1., 3., 4., 0.5, -0.25, 1., 2., -2.];
    for (a, b) in Reverb::scatter(Reverb::scatter(x)).into_iter().zip(x) {
        assert!((a - b).abs() < 1e-6);
    }
    let settings = ReverbSettings::default();
    let mut room = Reverb::new(44100, settings).ok_or("room")?;
    for (i, line) in room.lines.iter().enumerate() {
        let seconds = line.samples.len() as f32 / 44100.;
        for (pole, decay) in [
            (room.pole[i], settings.decay),
            (-room.pole[i], settings.high_decay),
        ] {
            let gain = room.feed[i] / (1. - pole);
            assert!((gain.powf(decay / seconds) - 0.001).abs() < 1e-7);
        }
    }
    room.process(&mut [[1.; 2]; 2048]);
    room.gain = 0.;
    let mut dry = [[1.; 2]; 256];
    room.process(&mut dry);
    assert!(dry[128..].iter().all(|&s| s == [1.; 2]));
    assert!(Reverb::new(0, settings).is_none());
    assert!(
        Reverb::new(
            48000,
            ReverbSettings {
                size: f32::NAN,
                ..settings
            }
        )
        .is_none()
    );
    assert!(
        Reverb::new(
            48000,
            ReverbSettings {
                high_decay: 3.,
                ..settings
            }
        )
        .is_none()
    );
    Ok(())
}
