use vela::{prelude::*, winit::event::MouseButton};

/// Screen-space drag measured in physical pixels. One viewport height is a half-turn.
pub fn drag(delta: Vec2, height: u32, button: MouseButton) -> Vec3 {
    let d = delta * (std::f32::consts::PI / height.max(1) as f32);
    match button {
        MouseButton::Left => Vec3::new(-d.y, -d.x, 0.),
        MouseButton::Right => Vec3::Z * d.x,
        _ => Vec3::ZERO,
    }
}

/// Rotate the camera basis and its offset together about the vertex. It stays
/// at the same pixel, even mid-flyby. Local rotations have no world-up pole.
pub fn apply(camera: &mut Transform, pivot: Vec3, angles: Vec3, zoom: f32) {
    let offset = camera.position - pivot;
    let distance = (offset.length() * zoom.exp()).clamp(2.4, 9.8);
    let rotation = Quat::from_scaled_axis(camera.rotation * angles);
    camera.position = pivot + (rotation * offset).normalize_or_zero() * distance;
    camera.rotation = (rotation * camera.rotation).normalize();
}
