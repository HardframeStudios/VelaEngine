# Audio: `Playback`, `AudioControl`, `Decoder`, `Output` & `AudioScene`

Features: `audio` (`Clip`,`Mixer`,`Voice`), `audio-voices` (`Playback`,`AudioControl`,`AudioRenderer`,`AudioCommand`,`VoiceBudget`), `audio-efx` (`efx::{BiquadFilter, SoftLimiter}` SIMD RBJ biquad + Padé `[3/2]` `tanh` limiter), `audio-output` (`Output` + `play_limited`/`render_into_limited` under `audio-efx`), `audio-spatial`, `audio-scene`, `audio-occlusion`, `audio-hrtf`, `audio-reverb`, `audio-room`, `audio-asset` (`.vaud` v1/v2 `F32`/`I16` SIMD decode + compact mono `Clip::from_archive_compact`), `audio-qoa` (zero-dep 3.2-bit QOA codec + incremental `qoa::QoaStream`), `audio-stream`, `audio-{wav,flac,opus,vorbis}`.

## Invariants

- **`AudioControl` helpers:** `play`, `send`, `contains`, `collect`, plus `stop(h)` (4 ms de-click fade by default via `Mixer::default_stop_fade_seconds`), `stop_fade(h, seconds)` (a stopping voice that cannot be heard, muted, distant, out of budget or paused by an invalid control, ends in the next block and frees its slot; a second, shorter stop continues from the current gain), `set_send(h, SendGain { dry, reverb })`, `set_hrtf(enabled)` (one HRTF switch for the whole mixer, `Bus::hrtf_enabled`). Use `Mixer::render_with_sends` / `AudioRenderer::render_with_sends(dry, reverb)` for dry/reverb routing without per-voice double mixing. Plain `render` ignores `SendGain`.
- **File vs in-memory decode:** `Decoder::open(path)` decodes WAV/FLAC/Opus/Vorbis from disk. `Decoder::new` expects `Box<dyn symphonia::core::io::MediaSource>` (`symphonia` is NOT re-exported) → for embedded/in-memory bytes (and to drop all 5 `symphonia` crates!), bake **VAUD v2** (`i16` = 4× smaller, `qoa` = ~20× smaller vs v1 f32 stereo) with `vela-bake --features audio` (`--audio-codec v1|f32|i16|qoa --audio-channels auto|mono|stereo`, supports directory batch mode) and load transparently with **`Clip::from_archive(&bytes)?`** (`audio-asset`, plus `audio-qoa` for QOA; NEON/SSE2 SIMD expansion; write with `Clip::write_v2(&mut out, VaudOptions { encoding, channels })`).
- **Keep `cpal::Stream` alive on owner thread** (dropping stops playback); `Output::play` callback is `FnMut(&mut [Frame]) + Send + 'static` (no locks/alloc/I/O).
- **Slots & queues:** `AudioError::{InvalidClip, InvalidPlayback, NoSlots, QueueFull, Disconnected}` (`play` rejects non-finite gain or non-finite/`<= 0` pitch before reserving a slot; `gain == 0` is valid for silent/faded-in voices). Renderer must keep running to reclaim finished slots (`collect()`). On `QueueFull`, retry next frame. `renderer.voice(handle)` is `None` until `render` processes `Play`.

## Structs & Live Spatial Recipe

```rust
// Playback { route: AudioBus::Effects, priority: 0, gain: 1., pitch: 1., looping: false, #[cfg(spatial)] emitter: None }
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
- **Streaming:** `let (track, worker) = Decoder::open(path)?.stream(rate, cap)?; mixer.music.push(track);` (retain `worker`).
- **DSP & EFX:** `efx::BiquadFilter` (stereo SIMD RBJ lowpass/highpass/bandpass/shelf/peaking) and `efx::SoftLimiter` (NEON/AVX2/SSE2 branchless Padé `[3/2]` `tanh`, `Output::play_limited`); `Reverb::new(rate, ReverbSettings::default())` → `rv.process(&mut blk)` (`rv.reset()` on teleport; NEON & SSE2 Hadamard); `Bank::try_measured(rate, sinc)?` (non-panicking) → `Binaural::new(bank)`; `Room::new(w, h, dx, c)` (NEON & AVX2 8-wide FDTD stencil; `dt = 0.7 * dx / c`, `prepare()` after `walls` edits); `qoa::QoaStream::open(reader)` (80-byte slice decode buffer + `spawn_music` under `audio-stream`).
- **Voice budget (`audio-voices`):** both `render` and `render_with_sends` obey `VoiceBudget` (`limit`, `threshold`, priority, `stats`). Rank = priority, then loudness: `render` uses the voice gain, `render_with_sends` the gain times the louder of `|dry|` and `|reverb|` (`SendGain::level`), so a voice sent nowhere never evicts an audible one. Custom render path: `Mixer::each_voice(frames, Routing::{Output, Sends}, |voice, bus, params| voice.mix_prepared(..))`, never a loop over `voices`.
- **Voice stealing (`audio-voices`):** `VoiceBudget::tie_breaker` (in `prelude::TieBreaker`) selects `TieBreaker::SlotIndex` (default) or `TieBreaker::NewestOnset` (evicts the **oldest** equal-priority voice so newer onsets survive, via `Voice::onset`).
- **Cached occlusion & Doppler (`audio-scene,audio-occlusion`):** `AudioScene::sync`/`sync_occluded` runs a single fused O(1) pass over `AudioSource`s, prioritizes uncached newly-spawned one-shots ahead of stale loops, preserves `occlusion_cursor`/`occlusion_stats` on `QueueFull`, supports `OcclusionCacheConfig::{cull_gain_threshold, max_source_gain}` attenuation culling (clamping `reference_distance >= 0.001`), and derives optional smoothed emitter/listener Doppler velocities when `AudioScene::doppler_dt > 0.0`.
