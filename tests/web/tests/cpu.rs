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

#[wasm_bindgen_test]
fn canvas_sizes() {
    use vela_web::size::Layout;
    let css = |width, height| Layout {
        css: [width, height],
        device: None,
    };
    // The page tells the exact size, or it follows from the ratio.
    let exact = Layout {
        css: [401., 267.],
        device: Some([602., 401.]),
    };
    assert_eq!(exact.pixels(1.5, 2., 8192).0, [602, 401]);
    // Another screen, played by DevTools: the exact size is still the old one.
    assert_eq!(exact.pixels(3., 4., 8192), ([1203, 801], 3.));
    assert_eq!(css(400., 300.).pixels(1.5, 2., 8192), ([600, 450], 1.5));
    // A phone offers three pixels per CSS pixel; the option allows two.
    assert_eq!(css(390., 844.).pixels(3., 2., 8192), ([780, 1688], 2.));
    // The device's largest texture keeps the shape.
    assert_eq!(css(4000., 1000.).pixels(2., 2., 2048), ([2048, 512], 0.512));
    // Nothing to draw on, and a side that rounds to nothing.
    for nothing in [css(0., 300.), css(400., 0.), css(f64::NAN, 1.)] {
        assert_eq!(nothing.pixels(1., 2., 8192).0, [0, 0]);
    }
    assert_eq!(css(400., 0.2).pixels(1., 2., 8192).0, [400, 1]);
}

#[wasm_bindgen_test]
fn two_thumbs() {
    use vela::glam::Vec2;
    use vela_web::{
        Event,
        touch::{Role, TouchOptions, Touches},
    };
    let options = TouchOptions {
        stick_zone: 0.5,
        stick_radius: 50.,
        ..Default::default()
    };
    let mut touches = Touches::new(options);
    let at = Vec2::new;
    touches.down(7, at(50., 200.), 400., 0.);
    touches.down(9, at(300., 200.), 400., 5.);
    // Half way forward, then farther than the stick goes.
    assert_eq!(
        touches.moved(7, at(50., 175.)),
        Some(Event::Stick(at(0., 0.5)))
    );
    assert_eq!(
        touches.moved(7, at(250., 200.)),
        Some(Event::Stick(at(1., 0.)))
    );
    assert_eq!(
        touches.moved(9, at(310., 195.)),
        Some(Event::Motion(at(10., -5.)))
    );
    // A third finger does not look around too, but can tap.
    touches.down(4, at(350., 100.), 400., 1000.);
    assert_eq!(touches.moved(4, at(352., 101.)), None);
    assert_eq!(touches.up(4, 1100.), (None, Some(at(352., 101.))));
    // Too long, or too far, is no tap. The stick springs back.
    assert_eq!(touches.up(9, 1000.), (None, None));
    assert_eq!(touches.up(7, 100.), (Some(Event::Stick(Vec2::ZERO)), None));
    // Taken away by the system: released, and no tap however short it was.
    touches.down(1, at(10., 10.), 400., 2000.);
    assert_eq!(touches.active(Role::Stick).map(|finger| finger.id), Some(1));
    assert_eq!(touches.cancel(1), Some(Event::Stick(Vec2::ZERO)));
    assert_eq!(touches.up(1, 2001.), (None, None));
    assert!(touches.fingers.is_empty());
}

#[wasm_bindgen_test]
fn events_reach_actions() {
    use vela::{glam::Vec2, input::Actions};
    use vela_web::{
        Event, Key,
        input::{STICK_X, STICK_Y},
    };
    assert_eq!(Key::from_code("KeyW"), Some(Key::KeyW));
    assert_eq!(Key::from_code("LaunchMail"), None);
    let mut actions = Actions::default();
    actions
        .axis('x', STICK_X, 1., 0.1)
        .axis('y', STICK_Y, 1., 0.1)
        .bind('y', Key::KeyW)
        .bind('f', vela::input::Control::Mouse(0));
    Event::Stick(Vec2::new(0., 1.)).feed(&mut actions);
    assert_eq!(actions.direction('x', 'y'), Vec2::Y);
    // A tap goes down and up between two frames, and still counts.
    for down in [true, false] {
        Event::Button { button: 0, down }.feed(&mut actions);
    }
    let tap = actions.state('f');
    assert!(tap.pressed && tap.released && !tap.down());
    Event::Cancel.feed(&mut actions);
    assert_eq!(actions.direction('x', 'y'), Vec2::ZERO);
}

#[wasm_bindgen_test]
fn losses_in_a_row_are_limited() {
    let mut restores = vela_web::restore::Restores::default();
    let mut lose = |now| restores.allow(now, 1000., 2);
    assert_eq!([500., 600., 700.].map(&mut lose), [true, true, false]);
    // Quiet for a while: a new row.
    assert!(lose(5000.));
}

#[wasm_bindgen_test]
fn parallel_box_faces_match_scalar() {
    use vela::{
        simd::Boxes,
        view::pick::{intersects, ray_boxes_x4},
    };

    let boxes = Boxes {
        cx: &[0.; 4],
        cy: &[0.; 4],
        cz: &[0.; 4],
        hx: &[1.; 4],
        hy: &[1.; 4],
        hz: &[1.; 4],
    };
    for face in 0..3 {
        for axis in (0..3).filter(|&axis| axis != face) {
            for side in [-1., 1.] {
                for sign in [-1., 1.] {
                    let mut d = Vec3::ZERO;
                    d[axis] = sign;
                    for start in [-2., 0., 2.] {
                        let mut p = d * start;
                        p[face] = side;
                        let mask = ray_boxes_x4(p, d.recip().to_array(), 4., boxes, 0);
                        assert_eq!(
                            mask,
                            15 * u8::from(intersects(p, d, Vec3::ONE, 4.)),
                            "{p} {d}"
                        );
                    }
                }
            }
        }
    }
}
