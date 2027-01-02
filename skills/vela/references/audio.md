# Audio: `Playback`, `AudioControl`, `Decoder`, `Output` & `AudioScene`

Features:
- `audio`: `Clip`, `Mixer`, `Voice`, `vela::audio::SendGain` (`{ dry: 1., reverb: 0. }`, not in `prelude`).
- `audio-voices`: `Playback`, `AudioControl`, `AudioRenderer`, `AudioCommand`, `VoiceBudget`, `TieBreaker`, `AudioBus`, `AudioError`, `AudioHandle`, `VoiceStats`.
- `audio-efx`: `efx::{BiquadFilter, BiquadKind, SoftLimiter}` (plus `Output::{play_limited, render_into_limited}` with `audio-output`).
- `audio-output` (`Output`), `audio-spatial` (`Emitter`, `Listener`), `audio-scene` (`AudioScene`, `AudioSource`, `AudioListener`), `audio-occlusion` (implies `audio-scene`, `Occlusion`, `OcclusionCacheConfig`, `OcclusionStats`), `audio-hrtf` (implies `audio-spatial`, `hrtf::{Bank, Binaural}`), `audio-reverb` (`Reverb`, `ReverbSettings`), `audio-room` (`room::Room`).
- `audio-asset` (`vela::audio::archive::{VaudOptions, VaudEncoding::{F32, I16}, VaudChannels::{Auto, Mono, Stereo}}`, `Clip::{from_archive, from_archive_compact, write_v2, resampled}`), `audio-qoa` (implies `audio-asset`, adds `VaudEncoding::Qoa` and `qoa::QoaStream`), `audio-stream` (`stream::Music`), `audio-{wav,flac,opus,vorbis}` (enables `decode::Decoder`).

## Invariants

- **`AudioControl`:** `play`, `send`, `contains`, `collect`, `stop(h)` (4 ms default fade via `Mixer::default_stop_fade_seconds`), `stop_fade(h, seconds)`, and `set_send(h, SendGain { dry, reverb })`.
- **HRTF (`audio-hrtf`):** `AudioControl::set_hrtf(enabled) -> Result<(), AudioError>` toggles `mixer.bus.hrtf_enabled` globally (defaults `true`). Attach a bank at init via `AudioRenderer::with_hrtf(bank: Arc<hrtf::Bank>)`, otherwise `set_hrtf(true)` is a silent no-op.
- **Dry/wet sends:** use `Mixer::render_with_sends` / `AudioRenderer::render_with_sends(dry, wet)` for reverb sends without double mixing (`mixer.music` routes to `dry` only).
- **Decode vs baked `.vaud`:** `Decoder::open(path)` decodes WAV/FLAC/Opus/Vorbis from disk (`Decoder::new` takes `Box<dyn symphonia::core::io::MediaSource>`; `symphonia` is not re-exported). For embedded zero-symphonia audio, build `vela-bake` with `cargo install vela-bake --features audio` (adds WAV input + `.vaud` output;
  add `vorbis,opus,flac` for those inputs) and bake with `--audio-codec v1|f32|i16|qoa --audio-channels auto|mono|stereo --audio-rate HZ` (defaults: `i16`, `auto`). Compared to v1 f32 stereo (8 B/frame), `i16` is 2× smaller stereo / 4× mono; `qoa` is ~10× stereo / ~20× mono. Load via `Clip::from_archive(&bytes)?` (requires `audio-qoa` for QOA).
- **Realtime output:** keep `cpal::Stream` alive on the owner thread (dropping stops playback); `Output::play` callback is `FnMut(&mut [Frame]) + Send + 'static` (no locks, allocs, or I/O).
- **Slots & queues:** `AudioError::{InvalidClip, InvalidPlayback, NoSlots, QueueFull, Disconnected}` (`play` rejects non-finite gain or non-finite/`<= 0` pitch before reserving a slot; `gain == 0` is valid for faded-in voices). Keep rendering to reclaim finished slots (`collect()`), retry next frame on `QueueFull`, and note `renderer.voice(h)` is `None` until `render` processes `Play`.

## Structs & Live Spatial Recipe

```rust
// Playback { route: AudioBus::Effects, priority: 0, gain: 1., pitch: 1., looping: false, send: SendGain::default(), /* audio-spatial: */ emitter: None }
// Occlusion { filter: physics::Filter::default(), transmission: 0.25, radius: 0. } // radius > 0 adds 4 disk rays (5 total)
use vela::{audio::{decode::Decoder, output::Output}, prelude::*};

let out = Output::system()?;
let rate = out.config.sample_rate();
let clip = Decoder::open("shot.wav")?.clip()?.resampled(rate)?; // resampled / from_archive require `audio-asset`
let (control, mut renderer) = AudioRenderer::channel(rate, vec![clip], 32, 16, 128);
let _stream = out.play(move |blk| renderer.render(blk), |e| eprintln!("audio: {e}"))?;

let mut audio = AudioScene::new(control);
let h = audio.control.play(0, Playback { gain: 0.8, pitch: 1.05, ..Default::default() })?;
scene.add("cam").with(AudioListener::default());
scene.add("src").at(3., 1., -4.).with(AudioSource::new(h));
// In Extract after scene.update_world():
audio.sync(&scene)?; // or audio.sync_occluded(&scene, &space)?
```

- **Streaming:** `let (track, worker) = Decoder::open(path)?.stream(rate, cap)?; renderer.mixer.music.push(track);` (retain `worker`, push before moving `renderer` into `out.play`).
  For QOA streaming (`audio-qoa`), `qoa::QoaStream::open(reader)` takes `Read`, `rewind_stream` needs `Read + Seek`, and `spawn_music(output_rate, capacity, looping)` (`audio-qoa`+`audio-stream`) needs `Read + Seek + Send + 'static`.
- **DSP & EFX:**
  - Direct constructors (`Self`): `efx::BiquadFilter::new(kind, rate, freq_hz, q)` (falls back to `bypass()` on invalid args); `efx::SoftLimiter` (defaults: `threshold: 0.85, ceiling: 1.0, stereo_linked: false`; use `Output::play_limited(limiter, render, on_err)`).
  - Fallible constructors (`Option`): `Reverb::new(rate, ReverbSettings::default())` (`rv.process(&mut blk)`, `rv.reset()` on teleport); `vela::audio::hrtf::Bank::try_measured(rate, &vela::audio::resample::SHARED)` (`hrtf::Binaural::new(bank)` or `AudioRenderer::with_hrtf(bank)`); `vela::audio::room::Room::new(w, h, dx, c)` (`dt = 0.7 * dx / c`, call `prepare()` after `walls` edits).
- **Voice stealing (`audio-voices`):** `VoiceBudget::tie_breaker` selects `SlotIndex` (default) or `NewestOnset` (evicts oldest voice when both `priority` and peak gain tie). A voice that loses or regains its place ramps over 128 frames; while it ramps down it already counts as `VoiceStats::virtualized`. At most as many voices as the budget was made for (`VoiceBudget::new`) ramp down in one block, more stop at once. `prune_with` takes what to do with each loser, `prune` does nothing with them.
- **Cached occlusion (`audio-occlusion`):** `audio.occlusion_cache.enabled` defaults **`false`** — enable for caching and attenuation culling (`OcclusionCacheConfig::{cull_gain_threshold, max_source_gain}`, clamps `reference_distance >= 0.001`). Call `audio.bump_obstruction_epoch()` when moving colliders change.
- **Occlusion ray budget:** `ray_budget` defaults to `usize::MAX` (unlimited); `0` casts **zero** rays. A source with `Occlusion::radius > 0` needs 5 rays and spreads them across calls when fewer remain. Deferred sources (`occlusion_stats.deferred`) keep their prior gain (or partial rays / `1.0` before the first ray).
- **Sync & Doppler:** `sync_occluded` (not `sync`) prioritizes uncached sources over stale loops. Both preserve `occlusion_stats` on `QueueFull` and derive smoothed Doppler velocity when `AudioScene::doppler_dt > 0.0` and explicit `velocity == Vec3::ZERO` (`doppler_smoothing` defaults `0.25`, clamped `0.01..=1.0`).
