# Corridor 42 — Vela 0.1.7 material integration

## Four-bucket discovery

Repro: build vela-bake 0.1.4 and the app with `texture-buckets-4`. Bake a GLB with four distinct square base-map sizes. Compare `Asset::slot_layouts(Slot::Base)` to the occupied `asset.images` returned via `slot_bindings(Slot::Base as usize)`. `slot_layouts` always returns a two-element array (`src/asset/upload.rs`); the extra-layer planner sees all four. Please expose a feature-aware layout iterator including the binding, so procedural layers can pick a matching resolution without inspecting image headers.

## Height import for native parallax

Repro: use a glTF metallic-roughness PNG with a varying alpha height ramp, bake it, and set `with_parallax_scale` on its material. `crates/vela-bake/src/gltf_materials.rs::orm` writes alpha 255 unconditionally. The native POM shader samples 1 - alpha, so no relief survives that path. Retain standard glTF defaults but consider opt-in ORMH import via a sidecar height map or an explicit flag, preserving height through constant folding and filtered mips. A world-projected variant would also help with surfaces without UVs using separate damp and heat heights.

## DevTools integration notes

With 0.1.7 and `devtools-capture`, start Corridor 42 and use the listener printed at startup. The bundled skill reference `references/devtools.md` suggests polling `/api/frame`, but `curl -i http://127.0.0.1:53353/api/frame` returns 404. A bodyless `POST /api/screenshot` gives 411, and curl `-d ''` gives 415. Please show the supported readiness probe and a complete capture example: `curl -H 'Content-Type: application/json' -d '{}' http://127.0.0.1:53353/api/screenshot -o frame.png`. Also cover handling `Command::Custom` in the custom-host example.

## Timing visibility during resolution changes

On Apple M3, run `target/release/corridor_42 --bench --size 3840x2160 --frames 30 --warmup 12`, then repeat with `--warmup 60`. With dynamic resolution 0.72–1.0 the final scale alone (0.72 in both runs) hides the cost of settling. Observed means 74.83 ms vs 44.74 ms; this is not an isolated engine regression. A native rolling scale range, time at minimum scale and indication of render-target reallocations alongside GPU timings would help distinguish warmup from persistent bottlenecks.
