# Browser Host (`vela-web`)

Crate `vela-web` runs an application on a `<canvas>` with WebGPU: device and its loss, frame loop, size, keys, mouse, fingers, files over the network, DevTools panel. Empty crate outside `wasm32`. Complete application: `examples/web` → `cargo run -p vela-web-tests -- serve`.

```toml
[lib]
crate-type = ["cdylib"]
[target.'cfg(target_arch = "wasm32")'.dependencies]
vela = { package = "vela-engine", version = "*", default-features = false, features = ["advanced-lighting", "lighting", "profile-bc", "profile-astc"] }
vela-web = "0.1"          # features: devtools, asset (both default)
wasm-bindgen = "0.2"
wasm-bindgen-futures = "0.4"
```

```rust
struct Room { asset: CachedAsset, more: Option<Loading<CachedAsset>> }
impl WebApp for Room {
    fn upload(&mut self, cx: &mut Context) -> Result<()> {          // material tables, environment, settings
        let table = self.asset.upload_materials(&cx.gpu.device, &cx.gpu.queue).map_err(WebError::app)?;
        cx.lighting.set_materials(table).map_err(WebError::app)?;
        Ok(())
    }
    fn update(&mut self, cx: &mut Context, frame: &Frame) -> Result<()> { // then App::step and draw
        match self.more.as_mut().and_then(Loading::take) {          // None while it is on the way
            Some(Ok(asset)) => { asset.instantiate(&mut cx.app.world.scene)?; }
            Some(Err(error)) => error.log(),                        // the loop goes on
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
    Ok(Page { host: host.await? })                                  // the first frame is drawn
}
```

- **Order:** `check_webgpu` → adapter (retries: Chrome says `null` while its GPU process starts) → device → your `open` → `upload` → `frame_pipelines` + `WebApp::pipelines` compiled asynchronously → first frame → `start` resolves → the other pipelines one at a time behind it. `Stats::{device_ms, loaded_ms, compiled_ms, drawn_ms, stalls}`; `stalls > 0` = a frame waited for a pipeline.
- **Colour:** a canvas offers only `Rgba8Unorm`/`Bgra8Unorm`, the engine writes linear colour. The host draws through an sRGB view of the canvas texture: build own pipelines for `cx.gpu.format`, not `cx.gpu.config.format`. An own host without `view_formats` + sRGB view is too dark (mid grey 188 comes out as 128).
- **Size:** CSS decides; the picture follows in exact device pixels, at most `Options::max_pixel_ratio` (2) per CSS pixel. Size zero or `display: none` = no frames.
- **Camera:** `cx.camera` is in the scene already (`Options::camera` = vertical degrees, near, far).
- **No `texture-buckets*` in a browser:** WebGPU guarantees 16 sampled textures per stage and all other features together already bind 16, so many devices refuse. Bake with a `vela-bake` built without the feature: it puts all maps of a slot into one array.
- **Black frame, no panic?** Chrome refused the WGSL: naga takes what a browser does not. `dFdx`, `dFdy`, `fwidth` and `texture()` without a level must not stand behind a branch that depends on the pixel. `cargo run -p vela-web-tests -- shaders` gives every engine shader to Chrome; for your own listen with `device.on_uncaptured_error`.
- **Files:** `fetch::{bytes, bytes_sized(url, length), asset, asset_with(url, cache)}` start at the call → two run in parallel if both are created before the first `await`. `Loading` = future + `take()` per frame + `progress()`; dropping cancels. A brotli/gzip transfer names no length → its buffer doubles as it grows, and wasm memory never shrinks: name the unpacked length (`bytes_sized`, `Loading::sized`) for large files. Bake one file per texture family and pick by `cx.gpu.texture_profile()` (BC on desktop, ASTC on phones).
- **Errors:** `WebError::code()`: `no-webgpu` (`secure: false` = page not on https/localhost), `no-adapter`, `no-device`, `canvas`, `network`, `http`, `asset`, `gpu`, `lost`, `gone`, `render`, `js`, `app`, `busy`. As a `JsValue` it is an `Error` with `code`, `url`, `status`. `Err` from `update`/`draw` stops the loop, after `WebApp::error`; GPU validation errors only call it, once per text.
- **Page → application:** `host.with(|app, cx| ..)` (`Busy` from inside a frame). `Host::stop`/drop frees memory and GPU; the canvas can start another one.
- **DevTools:** panel over the canvas (`Options::panel`), `host.tool("scene", "{}").await` = the MCP tools for the page's console. Paused → `Frame::delta` is zero; `update` still runs.
- **Input:** `WebApp::input(cx, event)` gets `Event`s in order right before `update`; `event.feed(&mut actions)` passes them to `Actions<A>`, `actions.end_frame()` goes at the end of `update`. Bind `vela_web::Key` (names of `winit::KeyCode`, but other numbers), `Control::Mouse(0..=4)`, `Control::MotionX/Y`, and the on-screen stick `input::{STICK_X, STICK_Y}` with `actions.axis(.., scale, dead_zone)`.
  - `Event::Motion` (CSS px, `y` down) comes only when something looks around: locked mouse, a button held, a finger. A passing mouse has `Event::Cursor` alone (picture px, for picking).
  - Mouse lock: `InputOptions::lock_on_click`, or `cx.input.lock()` within a moment after a click; `Event::Locked(bool)`. Escape always lets go, and Chrome refuses a new lock for about a second after it.
  - Touch: a finger that goes down in the left `TouchOptions::stick_zone` (0.45) is a floating stick, another one looks around at the same time, a short one is a tap = `Mouse(0)` with `Cursor`. `stick_zone: 0.` = every finger looks.
  - Focus lost, tab hidden → `Event::Cancel`: everything held is up, no releases follow. Keys typed into a text field never arrive. The listeners set `touch-action: none` and `tabindex` on the canvas.
- **Tab:** `WebApp::visible(cx, bool)` to stop sound; no frames in between, and that time is in no `Frame::delta`.
- **Lost device:** driver reset, GPU process gone. `error(Lost)` → new device on the same canvas → `upload` again → picture. The scene, `cx.lighting.settings` and the application stay; everything else of `cx.lighting` and every own buffer, texture and pipeline must be made in `upload`. Keep assets as `CachedAsset`. `host.with` is `Busy` meanwhile. After `Options::restore_tries` (3) losses within `restore_window` (20 s): `error(Gone)`, no more frames. Try it: `Browser.crashGpuProcess` or `chrome://gpucrash`.
- **Check:** `cargo run -p vela-web-tests -- host`: the example in headless Chrome.
