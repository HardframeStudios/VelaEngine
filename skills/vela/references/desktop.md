# Desktop Window, `FramePacer`, macOS Occlusion & Mouse Grab

Feature: `desktop` (`vela::winit`, `vela::pacing::FramePacer`; native desktop only).
`use vela::{gpu::{self, wgpu as w}, pacing::FramePacer, winit::{event::{DeviceEvent, StartCause, WindowEvent}, event_loop::ControlFlow, window::{CursorGrabMode, Window}}};`

## Invariants

- **macOS occlusion spin & MCP deadlock:** When occluded, `get_current_texture()` returns `Occluded`/`Timeout`; looping `pacer.starved(&window)` (`request_redraw()`) can pin 100% CPU and starve audio. `inspector.occluded_target()` returns `Some` while `hub.media.active || hub.watch.watched()` (60 Hz cap), plus a one-shot frame-0 seed (`sequence == 0`) so occluded launches publish frame 0 without spinning; still set `ControlFlow::WaitUntil(now + 16ms)` when `pacer.hidden` and pump `inspector` on `StartCause::ResumeTimeReached`.
- **Create `Surface` BEFORE `request_adapter`**, pass `config.format` (may be BGRA8 sRGB) to all output pipelines, and OR `COPY_SRC` into `config.usage` for live DevTools capture. Skip acquire at `0×0`; never `configure` with a live frame.
- **No double-counted mouse look:** while grabbed & feeding `DeviceEvent::MouseMotion`, do NOT forward `WindowEvent::CursorMoved` to `actions.window_event` ([input.md](input.md)).

## Surface Init & Event Loop

```rust
let window = std::sync::Arc::new(events.create_window(Window::default_attributes())?);
let mut desc = w::InstanceDescriptor::new_with_display_handle(Box::new(events.owned_display_handle()));
desc.flags = gpu::instance_flags();
let instance = w::Instance::new(desc);
let surface = instance.create_surface(window.clone())?;
let adapter = gpu::block_on(instance.request_adapter(&w::RequestAdapterOptions { compatible_surface: Some(&surface), ..Default::default() }))?;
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

1. **`window_event`:** `pacer.window_event(&event)` first; feed `Actions`; on `Resized` (nonzero) reconfigure + recreate scene targets + redraw; on `CloseRequested` call `events.exit()`.
2. **`about_to_wait`:** draw iff `pacer.about_to_wait_mut(events, vsync)` returns `true` (`pacer.park(events)` automatically parks macOS `Occluded` / `Lost|Outdated` windows at 16 ms `WaitUntil` instead of 100% CPU `Poll` spin, and `RedrawRequested` never clears `pacer.occluded` until `WindowEvent::Occluded(false)`).
3. **`new_events`:** on `StartCause::ResumeTimeReached { .. }` while `pacer.hidden`, pump `inspector`; if `let Some(v) = inspector.occluded_target(&device, &config)`, render to `v` and call `inspector.capture_surface(&device, &queue, v.texture())`.
4. **`RedrawRequested`:** match `surface.get_current_texture()` (`w::CurrentSurfaceTexture`):
   - `Success(f) | Suboptimal(f)` → advance once, render, `inspector.capture_surface(&device, &queue, &f.texture)`, `window.pre_present_notify(); queue.present(f); pacer.presented(&window, vsync);`
   - `Lost | Outdated` → reconfigure + redraw · `Timeout | Occluded` → `pacer.hidden = true` · `Validation` → record error + `events.exit()`.
5. **FPS grab:** `let g = window.set_cursor_grab(CursorGrabMode::Locked).or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined)).is_ok(); window.set_cursor_visible(!g);` — read `DeviceEvent::MouseMotion { delta }` while focused; release + `actions.cancel()` on Esc/`Focused(false)`.

## Reusable Preview Host (`vela::preview`, feature `preview` = `desktop + anyhow`, no `devtools`/`pollster` required for `WindowHost`/`run_window`; `Preview`/`preview::run` require `devtools`)

`preview::run::<CrawlerView>(title, size, habitat, opts)` owns both loops instead of copying `window.rs` and the headless benchmark loop into each example.
For a crawler scene use `habitat.run(title, [1600, 900], std::env::args().skip(1))` to parse these options plus `--worms 1..=2000` and `--burst <frame>`.
Implement `preview::Preview` for the scene: supply `device`/`queue`/`inspector`, draw into the target, route `WindowEvent` through `input(events, event, height)`, optionally customize startup window attributes before show (`window_attributes`, e.g. `.with_maximized(true)`), receive initial and live DPI via `on_scale_factor(scale)` / `on_window_ready`, and report `fixed()` plus `sample()` and `metrics()`.
`Options` holds only the shared CLI fields (`--frames`, `--vsync`, `--headless`, `--benchmark`, `--save`, `--output`, `--no-hud`); pass `custom` to `Options::parse` for scene flags.
Headless PPM capture uses its own RGBA8 readback and works with or without `devtools-capture`; the desktop surface adds `COPY_SRC` only under `devtools-capture`.
`run` prints the host timings merged with `Preview::metrics()` and returns `Some(Report)` only for `--save`; the caller saves it.
Windowed `--frames N` falls back to a reusable offscreen target when the compositor withholds images. An unlimited interactive preview sleeps while covered unless DevTools requests a capture.

## Generic Window Host (`vela::preview::{WindowHost, WindowConfig, FrameTick, run_window}`, feature `preview`)

For custom render loops that do not fit `Preview` / `App`, implement the dyn-compatible `WindowHost` trait (`device`, `queue`, `inspector`, `draw`, `event`, `resize`, `should_exit`, `take_vsync_request`, `on_present_mode`, `on_scale_factor`, `on_window_ready`, `cursor_icon`) and call `preview::run_window(config, host)` (or `run_window_with` when the host needs the initial surface format). Configure startup window maximization or custom attributes before showing the window via `WindowConfig::with_maximized(true)` or `WindowConfig::with_window_attributes(|attrs| ...)` (shared with `Preview::window_attributes` via `preview::default_window_attributes`). `on_scale_factor(scale)` fires immediately after window creation (before the first draw) and on every `WindowEvent::ScaleFactorChanged`. For offscreen/headless setups use `preview::headless_adapter()`, `preview::create_headless_target(&device, width, height, format)`, or `preview::offscreen_with_usage` / `create_headless_target_with_usage` (e.g. `RENDER_ATTACHMENT | TEXTURE_BINDING | COPY_SRC` for cached procedural material targets).
