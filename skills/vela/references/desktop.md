# Native desktop: surface, pacing, mouse capture

`devtools` includes `desktop` (winit 0.30, wgpu 30). Use `vela::winit`, `vela::gpu::{self, wgpu as w}`, `vela::pacing::FramePacer`. No Vela `App` required. Start at `examples/embedded/window.rs`; `examples/afterlight/window.rs` shows a complete `ApplicationHandler` with vsync and uncapped modes. Headless? [Skip the window](embedding.md).

## Create once, in `resumed`

`EventLoop::new()?.run_app(&mut host)?` on the main thread. Guard against repeated `resumed`; hold window, surface, config, renderer and pacer together. This fragment uses `events: &ActiveEventLoop`, `anyhow::Context`, `pollster`, `std::sync::Arc` and `vela::winit::window::Window`.

```rust
let window = Arc::new(events.create_window(Window::default_attributes())?);
let mut desc = w::InstanceDescriptor::new_with_display_handle(Box::new(events.owned_display_handle()));
desc.flags = gpu::instance_flags();
let instance = w::Instance::new(desc);
let surface = instance.create_surface(window.clone())?;
let adapter = pollster::block_on(instance.request_adapter(&w::RequestAdapterOptions {
    compatible_surface: Some(&surface), ..Default::default()
}))?;
let (device, queue) = pollster::block_on(gpu::request_device(&adapter))?;
let size = window.inner_size();
let caps = surface.get_capabilities(&adapter);
let mut config = surface.get_default_config(&adapter, size.width.max(1), size.height.max(1))
    .context("no surface config")?;
config.format = caps.formats.into_iter().find(w::TextureFormat::is_srgb)
    .context("need sRGB output or explicit display encoding")?;
config.present_mode = gpu::pick_present_mode(&caps.present_modes, vsync);
surface.configure(&device, &config);
window.request_redraw();
```

Pass `config.format` to **every final-output pipeline**, post and HUD. Don't hardcode RGBA: surfaces can be BGRA. Moving an `Arc` clone into `create_surface` allows `w::Surface<'static>` without borrowing a field. Adapter selection comes **after** surface creation. `..Default::default()` fills version-specific options like `apply_limit_buckets`.

## Drive one frame

1. Forward **every** `WindowEvent` to `pacer.window_event(&event)` first. Feed [input](input.md). Exit on `CloseRequested`. On `Resized` with nonzero physical size update config, reconfigure, recreate matching scene attachments and request redraw. Skip acquisition at zero size; never configure with a live old surface texture.
2. Draw on `RedrawRequested`. Also draw from `about_to_wait` **only if** `pacer.about_to_wait(events, vsync)` returns true: this selects Poll for a visible uncapped window, Wait otherwise. Changing present mode alone may still leave redraws display-paced.
3. Match `surface.get_current_texture()` (`w::CurrentSurfaceTexture`, not an older `Result`):
   - `Success(frame) | Suboptimal(frame)` → create view, advance once, render and submit, `window.pre_present_notify(); queue.present(frame); pacer.presented(&window, vsync);`.
   - `Lost | Outdated` → reconfigure with current nonzero dimensions, request another redraw. `Timeout | Occluded` → `pacer.starved(&window)`; don't spin. `Validation` → report and stop, not a retry loop.
4. Propagate callback errors by storing the error on the host, calling `events.exit()` and returning it after `run_app`. If a paused or hidden host accepts [DevTools](devtools.md) commands, keep pumping commands even when not advancing; wake the event loop if needed.

## Window exists, but no frames arrive

Track nonzero extent, `Occluded` changes, redraw requests, actual `RedrawRequested` events, acquisition results, submissions and presents separately. A responsive [DevTools](devtools.md) server is not a present counter.

- No redraw event: a minimized or occluded window (including one on an inactive macOS Space) may not get a display callback. `FramePacer.hidden` makes `about_to_wait` select `Wait` **even without vsync**. `Occluded(false)` or `RedrawRequested` clears `hidden`; request a redraw on becoming visible.
- Redraw without acquisition: check physical size, last surface result and `starved`. It marks the window hidden and requests another redraw rather than busy-polling.
- Acquisition without a present: trace errors between encoding, submission and `queue.present`. Check early returns, especially during loading or pause.
- Frame-count limits cannot expire if draws never start. Use a wall-clock deadline independent of redraws for automated runs. To check rendering without compositor callbacks use [offscreen GPU capture](capture.md); test resize, presentation and pointer input with a visible surface.

## FPS mouse look

On user gesture, with `use vela::winit::window::CursorGrabMode;`:

```rust
let grabbed = window.set_cursor_grab(CursorGrabMode::Locked)
    .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined)).is_ok();
window.set_cursor_visible(!grabbed);
```

Store `grabbed`. While focused and grabbed, use `ApplicationHandler::device_event` → `DeviceEvent::MouseMotion { delta: (dx, dy) }` for relative look, not absolute `CursorMoved` as well. Clamp pitch. Confined is a fallback, not a guarantee of raw input. On Escape or `Focused(false)` release with `CursorGrabMode::None`, restore visibility, clear capture/held state and accumulated deltas. On failure leave a visible cursor and offer drag-to-look.
