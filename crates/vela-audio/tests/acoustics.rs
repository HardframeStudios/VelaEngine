#![cfg(feature = "room")]
use vela_audio::room::{Room, pulse};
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
