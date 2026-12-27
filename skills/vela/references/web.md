# Browser Host (`vela-web`)

Crate `vela-web` (`0.1.0`, workspace crate; empty outside `wasm32`) runs Vela on an `<canvas>` with WebGPU: device & lost-device recovery, frame loop, resize, keyboard/mouse/touch input, async `fetch`, and DevTools panel.

```toml
[lib]
crate-type = ["cdylib"]
[target.'cfg(target_arch = "wasm32")'.dependencies]
vela = { package = "vela-engine", version = "0.1.14", default-features = false, features = ["advanced-lighting", "lighting", "ibl", "input", "profile-bc", "profile-astc"] }
vela-web = { version = "0.1", default-features = false, features = ["asset"] } # default enables devtools + asset
wasm-bindgen = "0.2"
wasm-bindgen-futures = "0.4"
```

```sh
# Standalone wasm32 build (wasm-bindgen-cli version must match Cargo.lock):
rustup target add wasm32-unknown-unknown
cargo build --target wasm32-unknown-unknown --lib --release
wasm-bindgen --target web --no-typescript --out-name page --out-dir site target/wasm32-unknown-unknown/release/<crate>.wasm
# Minimal HTML/JS: <canvas id="c" style="display:block;width:100%;height:100%"></canvas>
# import start, { open } from './page.js'; await start(); const page = await open(document.getElementById('c'));
```

```rust
#![cfg(target_arch = "wasm32")]
use vela::asset::cache::CachedAsset;
use vela_web::{Context, Frame, Host, HtmlCanvasElement, Loading, Options, Result, WebApp, WebError, dom, fetch};
use wasm_bindgen::prelude::*;

#[wasm_bindgen(start)]
pub fn start() { dom::log_panics(); }

struct Room { asset: CachedAsset, more: Option<Loading<CachedAsset>> }
impl WebApp for Room {
    fn upload(&mut self, cx: &mut Context) -> Result<()> { // material tables, environment, settings (re-runs on lost device)
        let table = self.asset.upload_materials(&cx.gpu.device, &cx.gpu.queue).map_err(WebError::app)?;
        cx.lighting.set_materials(table).map_err(WebError::app)?;
        Ok(())
    }
    fn update(&mut self, cx: &mut Context, _frame: &Frame) -> Result<()> { // runs before App::step and draw
        match self.more.as_mut().and_then(Loading::take) { // None while still fetching
            Some(Ok(asset)) => { asset.instantiate(&mut cx.app.world.scene)?; }
            Some(Err(error)) => error.log(),               // loop continues
            None => {}
        }
        Ok(())
    }
}

#[wasm_bindgen]
pub struct Page { host: Host<Room> }
#[wasm_bindgen]
pub async fn open(canvas: HtmlCanvasElement) -> Result<Page, JsValue> {
    let host = Host::start(canvas, Options::default(), async |cx| {
        let asset = fetch::asset("room.vela").await?;
        asset.instantiate(&mut cx.app.world.scene)?;
        Ok(Room { asset, more: None })
    });
    Ok(Page { host: host.await? }) // resolves after the first frame is drawn
}
```

- **Compile while files load (`cx.compile_ahead(FrameNeeds { lamps: false, ..Default::default() })`):** in `open`, after `cx.lighting` settings / `enable_post` and before the first `await`. Pipelines build during the download; the host waits for them before the first frame and compiles what the loaded scene needs beyond them. Wrong words cost time, never the picture. State what the scene has: `sun, lamps, clusters, cluster_trees, whole, cutouts, masked_casters` default to `true`, `blend, baked, glass, rough_glass, clouds` to `false`; `settings` come from `cx.lighting`. To learn the words, load the scene once and print `cx.lighting.frame_needs(&cx.app.world.scene)` (`.vela` meshes are clustered: `whole: false`).
- **Startup order:** `check_webgpu` → adapter → device → `open` (+ `compile_ahead`) → `upload` → `frame_pipelines` + `WebApp::pipelines` compiled async → first frame → `start` resolves → remaining pipelines warm via `compile_each()`. `Stats::{device_ms, loaded_ms, compiled_ms, drawn_ms, stalls}` (`stalls > 0` = mid-frame compile wait).
- **Color, size & camera:** canvas offers linear `Rgba8Unorm`/`Bgra8Unorm`; host renders through an sRGB view — build custom pipelines for **`cx.gpu.format`**, not `cx.gpu.config.format` (missing `view_formats` + sRGB view renders too dark). CSS controls size (capped at `Options::max_pixel_ratio = 2.`; zero size / `display: none` pauses frames). `cx.camera` is pre-created (`Options::camera = [60., 0.05, 1000.]`).
- **No `texture-buckets*` in browsers:** WebGPU guarantees 16 sampled textures per stage and other features already bind 16 — bake without `texture-buckets*` so all maps of a slot stay in one array.
- **Runtime multi-`.vela` material merging:** when instantiating a second `.vela` asset at runtime, shift the new meshes' `material_id` by the existing `table.entries.len()`, extend `table.entries`, and re-call `cx.lighting.set_materials(table)` — and repeat the merged upload inside `WebApp::upload` for lost-device recovery.
- **Memory of replaced resources:** dropping a `wgpu` buffer or texture frees nothing in a browser until the garbage collector runs. `LightingPipeline` and `gpu::Renderer` therefore `destroy()` what they replace themselves (pool and instance buffers, screen and shadow targets, environment, light maps, post targets) after the last frame that uses it: `frees_replaced`, on by default in a browser only; set it before the first frame.
  - Clones you keep of `pool.vertices`, `depth_view()` or `screen_views()` die with the original. Bind anew when `pool.generation`, `screen.generation` or `hdr_generation` changes, before you encode.
  - Your own encoder that uses them: submit it before the next `prepare`, or take holds after `prepare`: `if let Some(done) = vela::vela_shader::when_done(pipe.holds(&gpu.pool)) { encoder.on_submitted_work_done(done) }`.
  - What you made stays yours: textures of a `MaterialTable`, cookies, `Environment::over`. Hand them over once replaced: `pipe.renderer.retired.retire_after_next(&texture)`.
  - To load the next scene without both in memory: drop the old one, `gpu.pool.release_dead()`, `pipe.baked.release_dead()` (or `unload_maps()` for maps of another size), then `gpu.pool.reserve_exact(..)`. With room for both: `prepare_ahead` ([lighting.md](lighting.md)).
- **Black frame without panic:** browser WGSL validation is stricter than Naga — `dFdx`, `dFdy`, `fwidth`, and `texture()` without explicit LOD must not run inside non-uniform branches. Listen via `device.on_uncaptured_error`.
- **Files & profiles:** `fetch::{bytes, bytes_sized(url, length), asset, asset_with(url, cache: Rc<ResourceCache>)}` start immediately on call (create two before first `await` to parallelize). `Loading` polls via `take()`/`progress()` and cancels on drop. Compressed transfers omit `Content-Length` and wasm memory never shrinks — pass unpacked length via `bytes_sized`/`Loading::sized` for large files. Pick compressed assets via `cx.gpu.texture_profile() -> Option<vela::asset::Profile>` (`asset` feature; `None` → fall back to `profile-plain`).
- **Errors & host control:** `WebError::code()` returns one of `no-webgpu` (`secure: false` when not https/localhost), `no-adapter`, `no-device`, `canvas`, `network`, `http`, `asset`, `gpu`, `refused` (`Refused(gpu::Refused)`: one mesh or cloud is missing, the picture goes on), `lost`, `gone`, `render`, `js`, `app`, `busy` (as `JsValue`: `Error` with `.code`, `.url`, `.status`). `Err` from `update`/`draw` stops the loop after `WebApp::error`; GPU validation errors notify once per message. Call into the app from JS via `host.with(|app, cx| ..)` (`Busy` during a frame); `Host::stop`/drop releases GPU/memory.
- **DevTools (`vela-web`'s `devtools` feature):** overlay panel (`Options::panel = true`), `host.tool("scene", "{}").await` runs MCP tools from the page console. When paused, `Frame::delta` is zero while `update` continues.
- **Input (`WebApp::input`):** runs before `update`; call `event.feed(&mut actions)` and `actions.end_frame()` at end of `update`. Bind `vela_web::Key` (same names as `winit::KeyCode`, different numeric IDs), `Control::Mouse(0..=4)`, `Control::MotionX/Y`, and `input::{STICK_X, STICK_Y}`.
  - `Event::Motion` (CSS px, Y down) fires only while looking (locked mouse, held button, or look finger); hover emits `Event::Cursor` (picture px).
  - Pointer lock: `InputOptions::lock_on_click` or `cx.input.lock()` right after a click (`Event::Locked(bool)`; Escape unlocks and Chrome blocks re-lock for ~1 s).
  - Touch: left `TouchOptions::stick_zone` (`0.45`; `0.` = look only) is a floating stick; short tap emits `Mouse(0)` + `Cursor`. Listeners set `touch-action: none` and `tabindex`.
- **Tab & focus:** focus/tab loss emits `Event::Cancel` and `WebApp::visible(cx, bool)` (hidden time is excluded from `Frame::delta`).
- **Rest while nothing changes (`WebApp::rests(&mut self, &Context) -> bool`, default `false`):** asked before each frame; `true` = no frame, no animation frame, the canvas keeps its picture. Saves the battery of a phone.
  - One frame is drawn without asking after: any `Event`, a new canvas size or pixel ratio, the tab coming back, `host.with(..)`, `host.request()`, `cx.waker.wake()` (`Waker` is `Clone`: give it to timers and sockets), a finished `Loading`, a restored device. Its `delta` is an ordinary one.
  - The application answers for what goes on after a stop: temporal AA, fog, exposure, LOD fades, streaming. Return `true` only after nothing changed for some frames **and** milliseconds, and restart that count in `input` (not for `Event::Cursor`), in `upload`, and when `Frame::size` changes. See `Still` in `examples/web/src/court.rs`.
  - Poll from JS with `host.read(|app, cx| ..)` or `host.stats()` (`Stats::resting`): `host.with` wakes the host each time.
- **Lost device:** `error(Lost)` → fresh device on same canvas → `upload` re-runs → resumes. Scene, `cx.lighting.settings`, and app state persist; recreate everything else in `cx.lighting` plus custom GPU resources inside `upload` (retain `CachedAsset`). After `Options::restore_tries` (`3`) losses within `restore_window` (`20 s`), emits `error(Gone)` and halts.
