# Bake & Load Assets (`.vela`, `.vanim`, `.vaud`, `.ktx2`, `.obj`)

Features: `asset`, `asset-scene` (V4), `texture-buckets`, `profile-{bc,astc,etc2}`, `obj`, `ktx2`, `zstd`, `asset-cache`, `async-asset`.

## Invariants & glTF Fidelity Checklist

- **Pure-Rust `vela-bake`** (glTF/GLB, OBJ, PNG, HDR, WAV/FLAC/Opus/Vorbis — no external DCC CLI or Python).
- **Automatic conversions (never apply twice):**
  - Normals: `vela-bake` auto-flips glTF green (`flip_green`) from `-dP/dv` → Vela **`+dP/dv`** before mip filtering.
  - Lights (`scene` feature): glTF `KHR_lights_punctual` point/spot candela × **`4π`** → V4 `Component.value`; `Component::attach` divides by `4π` back to `PointLight`/`SpotLight`.
  - `WORLD` component spawns `HemisphereLight` (visible hemispheres sum — check `asset.components` before adding fill).
- **glTF limits:** `KHR_texture_transform` is **not** applied (bake UVs into `TEXCOORD_0`); `COLOR_0` is stored in `.vela` but **ignored by standard GPU shaders**; `.vanim` ignores external image URIs ([animation.md](animation.md)).
- **Inspect without Python binary parsers:** use `vela-bake ... --report out.json` (`devtools`) + `jq`, or `Asset::read(&bytes)?` in Rust. Match bake profile to app (`bc`→`profile-bc`, `astc`→`profile-astc`, `etc2`→`profile-etc2`).

## Bake & Load

```sh
cargo install vela-bake --features scene,texture-buckets,animation,audio
vela-bake scene.glb scene.vela --environment sky.hdr --report scene.json # + --profile astc|etc2 --base-color PNG --size 128 --samples 128
vela-bake actor.glb actor.vanim
vela-bake clip.wav clip.vaud --audio-rate 48000
```

```rust
// AssetData { materials: Vec<Surface>, geometries: Vec<Geometry>, nodes: Vec<(Node, N)>, #[cfg(asset-scene)] components: Vec<Component>, images, diffuse }
// vela::asset::components: SUN=1, POINT=2, SPOT=3, AREA=4 (RectAreaLight), CAMERA=5, WORLD=6, VIEW_COLOR=7
// ColorManagement { view_transform: ViewTransform, look: ViewLook, exposure: f32, gamma: f32 }
use vela::{asset::Asset, prelude::*};

let bytes = std::fs::read("scene.vela")?;
let asset = Asset::read(&bytes)?;
let ids = asset.instantiate(&mut scene)?; // shares Geometry Arcs + V4 components
scene.update_world();
if !asset.materials.is_empty() {
    pipe.set_materials(asset.upload_materials(&device, &queue)?)?; // or upload_materials_with_extra
}
asset.upload_environment(&mut pipe.renderer, &queue)?; // ibl
if let Some(cm) = asset.color_management() { cm.apply(&mut post.settings); } // asset-scene + post
```
- Runtime containers: `.ktx2` → `Ktx2::parse(&bytes)?.upload(&device, &queue, budget)?`; `.obj` → `vela::obj::decode_groups(&bytes)?`; caching/async → [streaming.md](streaming.md).
