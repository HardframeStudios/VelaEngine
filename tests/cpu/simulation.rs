use std::time::Duration;
use vela::prelude::*;

#[test]
fn fixed_plan_handles_hitches_disabled_ticks_and_fractional_rendering() {
    let mut rest = Duration::ZERO;
    let schedule = FixedStep::new(Duration::from_millis(10), Duration::from_millis(55), 2);
    let plan = schedule.advance(&mut rest, Duration::MAX);
    assert_eq!((plan.steps, plan.skipped), (2, 3));
    assert_eq!(plan.interpolation.lerp(2., 4.), 3.);
    assert_eq!(rest, Duration::from_millis(5));
    let off = FixedStep::new(Duration::ZERO, Duration::MAX, 10);
    let plan = off.advance(&mut rest, Duration::MAX);
    assert_eq!((rest, plan.steps, plan.skipped), (Duration::ZERO, 0, 0));
}

#[cfg(feature = "time")]
#[test]
fn scaling_keeps_subnanosecond_carry_and_deadlines_skip_missed_periods() {
    let mut app = App::with_schedule(Schedule::new(Duration::from_nanos(1), Duration::MAX, 8));
    app.time_scale.speed = TimeScale::NORMAL / 2;
    assert_eq!(app.step(Duration::from_nanos(1)).fixed_steps, 0);
    app.time_scale.speed = TimeScale::PAUSED;
    assert_eq!(app.step(Duration::MAX).fixed_steps, 0);
    app.time_scale.speed = TimeScale::NORMAL / 2;
    assert_eq!(app.step(Duration::from_nanos(1)).fixed_steps, 1);
    let start = std::time::Instant::now();
    let period = Duration::from_millis(10);
    assert_eq!(
        FramePacing::deadline(start, start + Duration::from_millis(32), period),
        Some(start + period * 4)
    );
    assert_eq!(FramePacing::deadline(start, start, Duration::ZERO), None);
}

#[cfg(feature = "replay")]
#[test]
fn input_replay_depends_on_ticks_not_frame_partition() {
    let mut log = Replay::with_capacity(3);
    for (tick, input) in [(1, 2), (1, 3), (3, 7)] {
        assert!(log.record(SimulationTick(tick), input).is_ok());
    }
    assert_eq!(log.record(SimulationTick(2), 4), Err(4));
    for frames in [&[10, 10, 10][..], &[6, 24], &[30]] {
        let mut app =
            App::with_schedule(Schedule::new(Duration::from_millis(10), Duration::MAX, 4));
        let replay = log.clone();
        app.add_system(Stage::FixedUpdate, move |world| {
            let state = world.resources.init::<i32>();
            for value in replay.at(world.time.simulation_tick()) {
                *state = *state * 10 + value;
            }
        });
        for &ms in frames {
            app.step(Duration::from_millis(ms));
        }
        assert_eq!(app.world.resources.get::<i32>(), Some(&237));
    }
}
