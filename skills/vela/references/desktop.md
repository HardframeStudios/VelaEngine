# Desktop Window, `WindowHost`, `FramePacer` & macOS Occlusion

Features: `desktop` (`vela::winit`, `vela::pacing::FramePacer`; native desktop only); `preview` (`desktop + anyhow`; `Preview`/`preview::run` also require `devtools`).

## Preferred Window Host (`vela::preview::{WindowHost, WindowConfig, FrameTick, run_window_with}`)

For windowed GPU apps without writing `winit`/surface/`FramePacer`/occlusion boilerplate, implement `WindowHost` (`anyhow` must be in your own `Cargo.toml` — `vela` does not re-export it). `WindowConfig::default()`: `title: "Vela"`, `size: [1600, 900]`, `vsync: false`, `frames: None`, `power: HighPerformance`, `maximized: false`.

```rust
use anyhow::Result;
use vela::{
    gpu::{self, wgpu as w},
    lighting::LightingPipeline,
    prelude::*,
    preview::{FrameTick, WindowConfig, WindowHost, run_window_with},
    winit::{event::{DeviceEvent, WindowEvent}, event_loop::ActiveEventLoop},
};

struct Host { device: w::Device, queue: w::Queue, pipe: LightingPipeline, scene: Scene, cam: Object }
impl WindowHost for Host {
    fn device(&self) -> &w::Device { &self.device }
    fn queue(&self) -> &w::Queue { &self.queue }
    fn draw(&mut self, tick: FrameTick<'_>) -> Result<()> {
        self.pipe.render(&self.queue, &mut self.scene, self.cam, tick.target)?; Ok(())
    }
    fn event(&mut self, events: &ActiveEventLoop, ev: WindowEvent, _: [u32; 2]) -> Result<()> {
        if matches!(ev, WindowEvent::CloseRequested) { events.exit(); } Ok(())
    }
    fn device_event(&mut self, _ev: DeviceEvent) {} // optional: FPS raw mouse motion
}
// Optional WindowHost hooks: inspector, resize, should_exit, take_vsync_request, on_present_mode,
// on_scale_factor (fires once at startup before draw + on ScaleFactorChanged), on_window_ready, cursor_icon.
// WindowConfig::with_maximized(true) / with_window_attributes(|attrs| ...) customize attributes before show.
// run_window_with(WindowConfig::default(), |adapter, format, [w, h]| { ... })?;
```

- **Headless helpers (`preview`):**
  - `preview::headless_adapter(w::PowerPreference::HighPerformance) -> Result<w::Adapter>`
  - `preview::create_headless_target(&device, [w, h], format, "label") -> (w::Texture, w::TextureView)` (and `create_headless_target_with_usage(&device, [w, h], format, usage, "label") -> (w::Texture, w::TextureView)`)
  - `preview::offscreen_with_usage(&device, [w, h], format, usage, "label") -> w::TextureView` (view only)
- **CLI `Preview` runner (`preview`+`devtools`):** `preview::run::<T>(title, size, setup, opts)` parses `--frames`, `--vsync`, `--headless`, `--benchmark`, `--output`, `--no-hud` (plus custom flags via `Options::parse`), supports `Preview::window_attributes(_setup: &Self::Setup, attrs) -> WindowAttributes`, falls back to an offscreen target for windowed `--frames N` when occluded, and sleeps while covered unless DevTools requests capture. Headless `--benchmark` JSON reports cold frame-0 `first_draw_ms` alongside warm steady-state `wall_ms` / `wall_p95_ms` with zero extra draws or readbacks.

## Raw `winit` + `Surface` + `FramePacer` Invariants

- **macOS occlusion spin & MCP deadlock:** when occluded, `get_current_texture()` returns `Occluded`/`Timeout`; looping `pacer.starved(&window)` (`request_redraw()`) can pin 100% CPU and starve audio. `inspector.occluded_target()` returns `Some` while `hub.media.active || hub.watch.watched()` (60 Hz cap), plus a one-shot frame-0 seed (`sequence == 0`); set `ControlFlow::WaitUntil(now + 16ms)` when `pacer.hidden` and pump `inspector` on `StartCause::ResumeTimeReached`.
- **Surface order:** create `Surface` **before** `gpu::request_adapter`, pass `config.format` (may be BGRA8 sRGB) to all output pipelines, OR `COPY_SRC` into `config.usage` for DevTools capture, skip acquire at `0×0`, and never `configure` while holding a live surface frame.
- **No double-counted mouse look:** while grabbed and feeding `DeviceEvent::MouseMotion`, skip forwarding `WindowEvent::CursorMoved` to `actions.window_event`. `Preview` exposes a default `fn device_event(&mut self, _event: DeviceEvent) {}` forwarded by `Host` for unlocked/grabbed fly-camera look without a custom `WindowHost`.
- **Demand-driven occluded/minimized wake:** `WindowRunner` and `Preview` install an `EventLoopProxy<()>` wake hook on `devtools::Hub` (`Hub::set_wake_hook`); minimized (`0×0`) and occluded frames reuse the last nonzero surface extent in `occluded_target` and stay active via `pacer.starved(&window)` while `hub.has_active_demand()` (including pending commands or media capture) is true.

```rust
use vela::{gpu::{self, wgpu as w}, pacing::FramePacer, winit::{event::{DeviceEvent, StartCause, WindowEvent}, event_loop::ControlFlow, window::{CursorGrabMode, Window}}};
let window = std::sync::Arc::new(events.create_window(Window::default_attributes())?);
let mut desc = w::InstanceDescriptor::new_with_display_handle(Box::new(events.owned_display_handle()));
desc.flags = gpu::instance_flags();
let instance = w::Instance::new(desc);
let surface = instance.create_surface(window.clone())?;
let adapter = gpu::block_on(gpu::request_adapter(&instance, &w::RequestAdapterOptions { compatible_surface: Some(&surface), ..Default::default() }))?;
let (device, queue) = gpu::block_on(gpu::request_device(&adapter))?;
let size = window.inner_size();
let caps = surface.get_capabilities(&adapter);
let mut config = surface.get_default_config(&adapter, size.width.max(1), size.height.max(1)).ok_or("surface")?;
config.format = caps.formats.into_iter().find(w::TextureFormat::is_srgb).ok_or("srgb")?;
config.usage |= caps.usages & w::TextureUsages::COPY_SRC;
config.present_mode = gpu::pick_present_mode(&caps.present_modes, vsync);
surface.configure(&device, &config);
window.request_redraw();
```

1. **`window_event`:** `pacer.window_event(&event)` first; feed `Actions`; on nonzero `Resized` reconfigure + resize targets + redraw; on `CloseRequested` call `events.exit()`.
2. **`about_to_wait`:** draw iff `pacer.about_to_wait_mut(events, vsync)` returns `true`. **`pacer.park()`** takes **0 args** and sets `hidden = true`, parking on `ControlFlow::Wait` (0% CPU); 16 ms `WaitUntil` retry backoff comes from `pacer.starved(&window)`. `RedrawRequested` does not clear `pacer.occluded` until `WindowEvent::Occluded(false)`.
3. **`new_events`:** on `StartCause::ResumeTimeReached { .. }` while `pacer.hidden`, pump `inspector`; if `let Some(v) = inspector.occluded_target(&device, &config)`, render to `v` and call `inspector.capture_surface(&device, &queue, v.texture())`.
4. **`RedrawRequested`:** match `surface.get_current_texture()` (`w::CurrentSurfaceTexture`):
   - `Success(f) | Suboptimal(f)` → advance once, render, `inspector.capture_surface(&device, &queue, &f.texture)`, `window.pre_present_notify(); queue.present(f); pacer.presented(&window, vsync);`
   - `Lost | Outdated` → reconfigure + redraw · `Timeout | Occluded` → `pacer.hidden = true` · `Validation` → record error + `events.exit()`.
5. **FPS grab:** `let g = window.set_cursor_grab(CursorGrabMode::Locked).or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined)).is_ok(); window.set_cursor_visible(!g);` — read `DeviceEvent::MouseMotion { delta }` while focused; release + `actions.cancel()` on Esc/`Focused(false)`.
