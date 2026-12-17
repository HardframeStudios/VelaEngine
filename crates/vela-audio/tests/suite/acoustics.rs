#![cfg(feature = "room")]
use vela_audio::room::{Room, panel_energy, pulse};

#[test]
fn invalid_absorption_is_rigid_and_invalid_drives_are_silent() -> Result<(), &'static str> {
    let mut room = Room::new(9, 9, 0.04, 343.).ok_or("room")?;
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        room.walls[20] = Some(invalid);
        room.prepare();
        assert_eq!(room.walls[20], Some(0.));
        room.step([4, 4], invalid);
        for _ in 0..12 {
            room.step([4, 4], 0.);
        }
        assert!(room.pressure.iter().all(|&p| p == 0.));
        room.step([4, 4], 1.);
        assert!(room.pressure[40] > 0.);
    }
    Ok(())
}

#[test]
fn extreme_finite_drives_do_not_overflow_the_next_stencil() -> Result<(), &'static str> {
    let mut room = Room::new(5, 5, 0.04, 343.).ok_or("room")?;
    for drive in [1e38, -1e38, f32::MAX] {
        room.step([2, 2], drive);
        room.step([2, 2], 0.);
        assert!(room.pressure.iter().all(|&p| p == 0.));
    }
    room.step([2, 2], vela_audio::room::MAX_DRIVE);
    assert!(room.pressure[12] > 0.);
    room.step([2, 2], 0.);
    assert!(room.pressure.iter().all(|p| p.is_finite()));
    Ok(())
}

#[test]
fn uniform_pressure_is_stationary_with_wall_loss() -> Result<(), &'static str> {
    for alpha in [0., 0.00000012, 0.001, 0.01, 0.1, 0.2, 1.] {
        let mut room = Room::new(3, 3, 0.04, 343.).ok_or("room")?;
        for wall in room.walls.iter_mut().flatten() {
            *wall = alpha;
        }
        room.prepare();
        room.pressure[4] = 0.75;
        room.previous[4] = 0.75;
        for _ in 0..48000 {
            room.step([1, 1], 0.);
        }
        assert_eq!(room.pressure[4], 0.75, "absorption {alpha}");
        assert_eq!(room.previous, room.pressure);
    }
    // Include corners, three-neighbour edges and fully surrounded cells.
    let mut room = Room::new(7, 6, 0.04, 343.).ok_or("room")?;
    room.walls[3] = Some(0.001);
    room.prepare();
    for (p, wall) in room.pressure.iter_mut().zip(&room.walls) {
        if wall.is_none() {
            *p = 0.7;
        }
    }
    room.previous.copy_from_slice(&room.pressure);
    let initial = room.pressure.clone();
    for _ in 0..1024 {
        room.step([3, 2], 0.);
    }
    assert_eq!(room.pressure, initial);
    Ok(())
}

#[test]
fn pulse_has_finite_support() {
    assert_eq!(pulse(1.5, 1.), 1.);
    for time in [1e20, -1e20, f32::MAX] {
        assert_eq!(pulse(time, 1.), 0.);
        assert_eq!(pulse(time, f32::MAX), 0.);
    }
}

#[test]
fn near_rigid_admittance_preserves_small_loss() -> Result<(), &'static str> {
    use vela_audio::room::admittance;
    assert_eq!(admittance(1e-12), 2.5e-13);
    assert_eq!(admittance(0.), 0.);
    assert_eq!(admittance(1.), 1.);
    let mut room = Room::new(3, 3, 1., 343.).ok_or("room")?;
    for wall in room.walls.iter_mut().flatten() {
        *wall = 8e-8;
    }
    room.prepare();
    assert_eq!(room.memory[4], 1_f32.next_down());
    Ok(())
}

#[test]
fn impossible_grid_layout_is_rejected() {
    assert!(Room::new(usize::MAX / 3, 3, 0.04, 343.).is_none());
    assert!(Room::new(usize::MAX, 3, 0.04, 343.).is_none());
}

#[test]
fn large_air_and_panel_masses_have_bounded_coupling() -> Result<(), &'static str> {
    let mut room = Room::new(5, 3, f32::MAX, 343.).ok_or("room")?;
    room.walls[7] = Some(0.);
    room.prepare_panels(1, |_| Some(f32::MAX));
    let [link] = room.panels.as_slice() else {
        return Err("expected one panel");
    };
    let expected = 0.49 * 1.2 / 2.2;
    assert!((link.gain_a - expected).abs() < 1e-6);
    assert_eq!(link.gain_a, link.gain_b);
    room.step([1, 1], 1.);
    room.step([1, 1], 0.);
    assert!(room.pressure.iter().all(|s| s.is_finite()));
    let energy = panel_energy(0.1, Some(f32::MAX), 1., f32::MAX);
    assert!((energy.iter().sum::<f32>() - 1.).abs() < 1e-6);
    assert!(energy[2] > 0.);
    Ok(())
}

#[test]
fn panel_transmission_matches_normal_incidence_and_is_reciprocal() -> Result<(), &'static str> {
    // A single-cell-wide rigid duct gives a plane wave. Window the response
    // before either end reflection returns, and compare to an empty duct.
    let hz = 390.;
    for vertical in [false, true] {
        let coord = |n| if vertical { [1, n] } else { [n, 1] };
        let [w, h] = if vertical { [3, 404] } else { [404, 3] };
        let mut room = Room::new(w, h, 0.04, 343.).ok_or("room")?;
        let mut power = |mass: Option<f32>, absorption: f32, reverse: bool| {
            for n in 200..204 {
                let [x, y] = coord(n);
                room.walls[y * w + x] = mass.map(|_| absorption);
            }
            room.prepare_panels(4, |_| mass);
            assert_eq!(room.panels.len(), usize::from(mass.is_some()));
            let [source, mic] = if reverse { [263, 140] } else { [140, 263] };
            let [x, y] = coord(mic);
            let (mut re, mut im) = (0., 0.);
            for n in 0..460 {
                let t = n as f32 * room.dt;
                room.step(coord(source), pulse(t, hz));
                let (s, c) = (std::f32::consts::TAU * hz * t).sin_cos();
                let p = room.pressure[y * w + x];
                re += c * p;
                im += s * p;
            }
            re * re + im * im
        };
        let reference = power(None, 0., false);
        for (mass, alpha) in [(0.45, 0.38), (3., 0.12), (90., 0.)] {
            let [r, a, t] = panel_energy(alpha, Some(mass), hz, 343.);
            assert!((r + a + t - 1.).abs() < 1e-6);
            let forward = power(Some(mass), alpha, false) / reference;
            let reverse = power(Some(mass), alpha, true) / reference;
            assert!((forward / reverse - 1.).abs() < 0.001);
            assert!((forward / t - 1.).abs() < 0.06, "{forward} vs {t}");
        }
        room.prepare();
        assert!(room.panels.is_empty());
    }
    Ok(())
}

#[test]
fn source_and_mic_are_reciprocal_at_an_absorbing_face() -> Result<(), &'static str> {
    let mut room = Room::new(7, 5, 0.04, 343.).ok_or("room")?;
    room.walls[2 * room.width] = Some(1.);
    let mut response = |source, mic| {
        room.prepare();
        let receiver = room.index(mic).ok_or("receiver")?;
        let mut trace = [0.; 64];
        for (i, pressure) in trace.iter_mut().enumerate() {
            room.step(source, if i == 0 { 1. } else { 0. });
            *pressure = room.pressure[receiver];
        }
        Ok::<_, &'static str>(trace)
    };
    let a = [1, 2];
    let b = [2, 2];
    let forward = response(a, b)?;
    let reverse = response(b, a)?;
    assert!((forward[1] - 0.49 / 1.35).abs() < 1e-6);
    for (f, r) in forward.into_iter().zip(reverse) {
        assert!((f - r).abs() < 1e-5, "{f} vs {r}");
    }
    Ok(())
}

#[test]
fn sound_speed_symmetry_absorption_and_closed_partition() -> Result<(), &'static str> {
    let mut room = Room::new(105, 85, 0.04, 343.).ok_or("room")?;
    let source = [52, 42];
    let left = room.index([30, 42]).ok_or("left")?;
    let right = room.index([74, 42]).ok_or("right")?;
    let mut peak = (0., 0.);
    let mut late = [0.; 2];
    for (i, alpha) in [0., 0.9].into_iter().enumerate() {
        for wall in room.walls.iter_mut().flatten() {
            *wall = alpha;
        }
        room.prepare();
        for n in 0..380 {
            let t = room.dt * n as f32;
            room.step(source, pulse(t, 550.));
            let p = room.pressure[left];
            assert!((p - room.pressure[right]).abs() < 1e-4);
            if n < 90 && p > peak.0 {
                peak = (p, t);
            }
            if n > 250 {
                late[i] += p * p;
            }
        }
    }
    let predicted = 22. * 0.04 / 343. + 1.5 / 550.;
    assert!((predicted - peak.1).abs() < 0.0005);
    assert!(late[1] < late[0] * 0.2);
    for row in room.walls.chunks_exact_mut(room.width) {
        row[60] = Some(0.);
    }
    room.prepare();
    for n in 0..140 {
        room.step(source, pulse(n as f32 * room.dt, 550.));
        assert_eq!(room.pressure[right], 0.);
    }
    Ok(())
}
