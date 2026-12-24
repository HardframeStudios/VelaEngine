//! CPU paths a browser takes, on wasm32 in Node: no GPU and no browser needed.
#![cfg(target_arch = "wasm32")]
use std::time::Duration;
use vela::{devtools, prelude::*};
use wasm_bindgen_test::wasm_bindgen_test;

const DT: Duration = Duration::from_millis(16);

fn scene_with_camera() -> (App, Object) {
    let mut app = App::new();
    let camera = app
        .world
        .scene
        .add("camera")
        .with(Camera::perspective(60., 0.1, 100.))
        .id();
    app.world.scene.update_world();
    (app, camera)
}

#[wasm_bindgen_test]
fn clock_moves_forward() {
    let mut clock = vela_time::Clock::new();
    clock.start();
    let mut last = 0.;
    while last < 0.002 {
        let now = clock.get_elapsed_time();
        assert!(now >= last);
        last = now;
    }
}

#[wasm_bindgen_test]
fn view_extracts() {
    let (app, camera) = scene_with_camera();
    let mut list = RenderList::default();
    assert!(list.extract(&app.world.scene, camera, 64, 64).is_ok());
}

/// A hidden tab gets no frames: the first one after it carries the whole absence.
#[wasm_bindgen_test]
fn step_after_a_hidden_tab_is_clamped() {
    let mut app = App::new();
    assert!(app.step(DT).clamped.is_zero());
    assert!(app.step(Duration::from_secs(600)).clamped > Duration::ZERO);
    assert!(app.world.time.elapsed() < Duration::from_secs(1));
    assert!(app.step(DT).clamped.is_zero());
}

#[wasm_bindgen_test]
fn devtools_profile_and_capture() {
    let (mut app, camera) = scene_with_camera();
    app.add_system(Stage::Update, |_| {});
    let mut list = RenderList::default();
    assert!(list.extract(&app.world.scene, camera, 64, 64).is_ok());
    let mut inspector = devtools::Inspector::new(4);
    for _ in 0..2 {
        let published = inspector.update(&mut app, DT, |app, probe| {
            probe.capture(&app.world, camera, &list)
        });
        assert!(published.is_ok());
    }
    let frame = inspector.hub().frame(None);
    assert!(frame.is_ok_and(|f| f.systems.len() == 1));
}

#[wasm_bindgen_test]
fn devtools_stream_opens_without_waiting() {
    let hub = devtools::Inspector::new(4).hub();
    let stream = hub.media.subscribe(1, 0);
    assert!(stream.is_ok_and(|s| s.receiver.try_recv().is_err()));
}

#[wasm_bindgen_test]
fn devtools_commands_do_not_wait() {
    let (mut app, camera) = scene_with_camera();
    let mut inspector = devtools::Inspector::new(4);
    let hub = inspector.hub();
    let pause = || devtools::Command::Control(devtools::Action::Pause);
    assert!(hub.send(pause()).is_err());
    let reply = hub.submit(pause());
    let list = RenderList::default();
    let published = inspector.update(&mut app, DT, |app, probe| {
        probe.capture(&app.world, camera, &list)
    });
    assert!(published.is_ok());
    assert!(reply.is_ok_and(|r| r.try_recv().is_ok_and(|r| r.is_ok())));
}

/// No thread can start here, so the caller must do all the work itself.
#[wasm_bindgen_test]
fn worker_pool_runs_on_the_caller() {
    let out = vela::workers::parallel_map(10_007, 8, |i| i * 3);
    assert_eq!(out.len(), 10_007);
    assert!(out.iter().enumerate().all(|(i, v)| *v == i * 3));
}
