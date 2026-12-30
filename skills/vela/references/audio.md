# Audio: `Playback`, `AudioControl`, `Decoder`, `Output` & `AudioScene`

Features: `audio` (`Clip`, `Mixer`, `Voice`), `audio-voices` (`Playback`, `AudioControl`, `AudioRenderer`, `AudioCommand`, `VoiceBudget`, `SendGain`), `audio-efx` (`efx::{BiquadFilter, BiquadKind, SoftLimiter}`), `audio-output` (`Output` + `play_limited`/`render_into_limited` under `audio-efx`), `audio-spatial`, `audio-scene`, `audio-occlusion`, `audio-hrtf`, `audio-reverb`, `audio-room`, `audio-asset` (`.vaud` v1/v2 `VaudEncoding::{F32, I16, Qoa}`, `VaudChannels::{Auto, Mono, Stereo}`, `Clip::from_archive_compact`), `audio-qoa` (`qoa::QoaStream`), `audio-stream`, `audio-{wav,flac,opus,vorbis}`.

## Invariants

- **`AudioControl` helpers:** `play`, `send`, `contains`, `collect`, `stop(h)` (4 ms default de-click fade via `Mixer::default_stop_fade_seconds`), `stop_fade(h, seconds)`, **`set_send(h, SendGain { dry, reverb })`** (ramps over 128 frames), and **`set_hrtf(enabled: bool) -> Result<(), AudioError>`** (global toggle on `mixer.bus.hrtf_enabled`, not per-bus; crossfades over 128 frames). **HRTF setup trap:** attach a bank via `AudioRenderer::with_hrtf(bank: Arc<hrtf::Bank>)` at init, otherwise `set_hrtf(true)` is a silent no-op. Use `Mixer::render_with_sends` / `AudioRenderer::render_with_sends(dry, wet)` for dry/wet reverb routing without double mixing.
- **File vs in-memory decode:** `Decoder::open(path)` decodes WAV/FLAC/Opus/Vorbis from disk (`Decoder::new` takes `Box<dyn symphonia::core::io::MediaSource>`; `symphonia` is not re-exported).
  - For embedded bytes (and zero `symphonia` deps), bake **VAUD v2** (`i16` ≈ 4× smaller, `qoa` ≈ 20× smaller vs v1 f32 stereo) via `vela-bake --features audio` (WAV/QOA; add `vorbis,opus,flac` as needed; `--audio-codec v1|f32|i16|qoa --audio-channels auto|mono|stereo`, supports directory batch mode) and load with `Clip::from_archive(&bytes)?` (`audio-asset`, plus `audio-qoa` for QOA; write via `Clip::write_v2(&mut out, VaudOptions { encoding, channels })`).
- **Keep `cpal::Stream` alive on owner thread** (dropping stops playback); `Output::play` callback is `FnMut(&mut [Frame]) + Send + 'static` (no locks/alloc/I/O).
- **Slots & queues:** `AudioError::{InvalidClip, InvalidPlayback, NoSlots, QueueFull, Disconnected}` (`play` rejects non-finite gain or non-finite/`<= 0` pitch before reserving a slot; `gain == 0` is valid for faded-in voices). Renderer must keep running to reclaim finished slots (`collect()`). On `QueueFull`, retry next frame. `renderer.voice(handle)` is `None` until `render` processes `Play`.

## Structs & Live Spatial Recipe

```rust
// Playback { route: AudioBus::Effects, priority: 0, gain: 1., pitch: 1., looping: false, send: SendGain::default(), #[cfg(spatial)] emitter: None }
// SendGain { pub dry: f32, pub reverb: f32 }
// Occlusion { filter: physics::Filter::default(), transmission: 0.25, radius: 0. } // radius>0 adds 4 disk rays (5 total)
use vela::{audio::{decode::Decoder, output::Output}, prelude::*};

let out = Output::system()?;
let rate = out.config.sample_rate();
let clip = Decoder::open("shot.wav")?.clip()?.resampled(rate)?; // `.resampled(rate)` & `Clip::from_archive(&vaud_bytes)` require `audio-asset`
let (control, mut renderer) = AudioRenderer::channel(rate, vec![clip], 32, 16, 128);
let _stream = out.play(move |blk| renderer.render(blk), |e| eprintln!("audio: {e}"))?;

let mut audio = AudioScene::new(control);
let h = audio.control.play(0, Playback { gain: 0.8, pitch: 1.05, ..Default::default() })?;
scene.add("cam").with(AudioListener::default());
scene.add("src").at(3., 1., -4.).with(AudioSource::new(h));
// In Extract after scene.update_world():
audio.sync(&scene)?; // or audio.sync_occluded(&scene, &space)?
```

- **Streaming:** `let (track, worker) = Decoder::open(path)?.stream(rate, cap)?; mixer.music.push(track);` (retain `worker`). `qoa::QoaStream::open(reader)` + `spawn_music(output_rate, capacity, looping)` (`audio-stream`) requires `R: Read + Seek + Send + 'static`. `mixer.music[i].paused = true` fades out over 128 frames and keeps the queue; `false` fades back in.
- **DSP & EFX (note `Option` constructors):**
  - `efx::BiquadFilter::new(kind: efx::BiquadKind, sample_rate, freq_hz, q)` and `efx::SoftLimiter` (`Output::play_limited(limiter: SoftLimiter, render, on_err)`).
  - `Reverb::new(rate, ReverbSettings::default()) -> Option<Self>` → `rv.process(&mut blk)` (`rv.reset()` on teleport).
  - `Bank::try_measured(rate, &sinc) -> Option<Arc<Self>>` → `Binaural::new(bank)` or `AudioRenderer::with_hrtf(bank)`.
  - `Room::new(w, h, dx, c) -> Option<Self>` (`dt = 0.7 * dx / c`, call `prepare()` after `walls` edits).
- **Shift of the origin (`audio-scene`):** after `scene.rebase_origin` the next `AudioScene::sync` moves the listener and anchored sources with one `AudioCommand::Shift`; move voices without an `AudioSource` yourself (`AudioShift::insert(handle.slot)`).
- **Voice stealing (`audio-voices`):** `VoiceBudget::tie_breaker` (`prelude::TieBreaker`) selects `SlotIndex` (default) or `NewestOnset` (evicts the oldest equal-priority voice via `Voice::onset`).
- **Cached occlusion (`audio-scene, audio-occlusion`):** `occlusion_cache.enabled` defaults to **`false`** — enable `audio.occlusion_cache.enabled = true` for caching and attenuation culling (`OcclusionCacheConfig::{cull_gain_threshold, max_source_gain}`, clamps `reference_distance >= 0.001`). Call `audio.bump_obstruction_epoch()` when doors/moving colliders move. `ray_budget` caps rays per call (`0` = none); a source with `Occlusion::radius > 0` needs 5 rays and spreads them over calls when fewer are left. Waiting sources (`occlusion_stats.deferred`) keep their last gain; before the first full check it is that of the rays cast so far, `1.0` without any.
- **Sync & Doppler:** `AudioScene::sync`/`sync_occluded` prioritizes uncached one-shots over stale loops, preserves `occlusion_stats` on `QueueFull`, and computes smoothed Doppler velocities when `AudioScene::doppler_dt > 0.0` (`doppler_smoothing` defaults `0.25`).
