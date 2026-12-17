#![cfg(all(feature = "desktop", not(target_arch = "wasm32")))]

#[path = "../../examples/afterlight/orbit.rs"]
pub mod orbit;

use vela::{prelude::*, winit::event::MouseButton};

#[test]
fn three_axis_drag_holds_the_collision_in_frame() {
    let pivot = Vec3::new(-0.32, 0.13, 0.);
    let mut camera = Transform::from_xyz(2., 1., 7.);
    camera.look_at(Vec3::ZERO, Vec3::Y);
    let before = camera.affine().inverse().transform_point3(pivot);
    // Cross a pole, then yaw and roll in the new local frame.
    for (button, delta, axis) in [
        (MouseButton::Left, Vec2::Y, -Vec3::X),
        (MouseButton::Left, Vec2::X, -Vec3::Y),
        (MouseButton::Right, Vec2::X, Vec3::Z),
    ] {
        let expected = camera.rotation * Quat::from_axis_angle(axis, std::f32::consts::FRAC_PI_2);
        orbit::apply(
            &mut camera,
            pivot,
            orbit::drag(delta * 450., 900, button),
            0.,
        );
        assert!(camera.rotation.abs_diff_eq(expected, 1e-5));
        assert!(
            camera
                .affine()
                .inverse()
                .transform_point3(pivot)
                .abs_diff_eq(before, 1e-5)
        );
    }
    for (zoom, distance) in [(-10., 2.4), (10., 9.8)] {
        orbit::apply(&mut camera, pivot, Vec3::ZERO, zoom);
        assert!((camera.position.distance(pivot) - distance).abs() < 1e-5);
    }
}
