# Custom renderer

`App` and `Scene` are optional. Raw wgpu passes have no automatic lights, shadows, picking or culling. [Scene rendering](render.md) · [Desktop](desktop.md)

- Device: `w::Instance::new(gpu::instance_descriptor())` → `request_adapter` → `gpu::request_device(&adapter).await?`. Custom limits: `gpu::device_descriptor(&adapter)` (`use vela::gpu::{self, wgpu as w};`).
- Camera: `vela::glam::camera::rh::view::look_at_mat4(eye, target, Vec3::Y)` and `Camera::perspective(50., 0.1, 64.).projection_matrix(aspect)?`. RH, +Y up, −Z forward, vertical degrees. World to clip: `projection * view`, column-major `to_cols_array_2d()`.
- Frame: shadows → scene (linear HDR, reverse-Z) → [post](post.md) → [HUD](hud.md) → optional [readback](capture.md) → submit. `queue.present(frame)` applies only to a surface.
- [Shader contracts](shaders.md) define bindings and outputs. A submitted draw also checks offsets and resource conflicts.
