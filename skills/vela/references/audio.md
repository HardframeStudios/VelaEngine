# Audio & acoustics

`audio-voices`: game thread → bounded commands → audio thread. Minimal offline path (`clip: Clip`, `rate` Hz):
```rust
use vela::audio::{AudioRenderer, Playback};
let (mut control, mut renderer) = AudioRenderer::channel(rate, [clip], 4, 4, 8);
let handle = control.play(0, Playback::default())?;
renderer.render(&mut [[0.; 2]; 2048]); // stereo, Δt = 2048/rate
```

- Live → `audio-output`: `let out = vela::audio::output::Output::system()?;` → channel rate = `out.config.sample_rate()` → retain `out.play(move |block| renderer.render(block), on_error)?`. `QueueFull` → defer/drop; `NoSlots` → wait for acknowledged completions on producer side, not callback.
- `audio-scene`: `AudioScene::new(control)` + `AudioSource::new(handle)` on emitter + one `AudioListener::default()` on camera. Sync after `scene.update_world()` via `audio.sync(&scene)?` in Extract. `audio-occlusion` → `sync_occluded` (exclude self). `audio-hrtf` binaural ≠ `audio-room` reflections ≠ `audio-reverb` tail.
- SFX → `audio-asset`: `Clip::from_archive(&bytes)?`. Long music → stream via `audio-vorbis`/`audio-opus`/`audio-flac`/`audio-wav`.

```sh
cargo run --manifest-path vendor/vela/crates/vela-bake/Cargo.toml --features audio -- clip.wav clip.vaud --audio-rate 48000
```
