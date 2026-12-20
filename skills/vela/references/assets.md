# Bake, load & stream assets

Formats (match `.vela` bake profile to app + GPU):
- `.vela` → `Asset` container: `Surface`s, shared `Geometry`s, nodes, images in `Slot::{Base,Normal,Orm,Emissive,Environment}`; `Asset::read(&bytes)?` (`asset`). Meshes restore flat GPU meshlets (descriptors + local vertex/triangle tables), **not** a baked DAG; the CPU fallback is expanded from meshlets on read. V1/V2 imply BC; V3 tags the codec (`PROFILE_VERSION`); bucket arrays need `texture-buckets` (`BUCKET_VERSION`, `IMAGE_SLOTS = 9`). See `src/asset/mod.rs`, `src/asset/read.rs`.
- `.vanim` → animation bundle: `--features animation`; read `vela::animation::archive::AnimationAsset::read(&bytes)?` (`animation-asset`); see [animation](animation.md).
- `.vaud` → audio archive: `--features audio`; runtime `Clip::from_archive(&bytes)?` (`audio-asset`); see [audio](audio.md).
- `.ktx2` → native GPU container (`ktx2`, `zstd` optional): `Ktx2::parse(&bytes)?.upload(&device, &queue, budget)?`; target-native blocks, top-left `rd`, identity `rgba`, no transcoding/color conversion (`crates/vela-texture/src/container.rs`).
- `.png/.hdr/.gltf/.glb` are bake inputs, not runtime reads; glTF textures bake into profiles. `.obj` is both a bake input and runtime-decodable: `obj` feature exposes `vela::obj::decode_groups(&bytes)?` / `decode(&bytes)?` (`src/obj.rs`).

Static glTF scenes with cameras and lights (`scene` feature on `vela-bake`, `asset-scene` on `vela-engine`):
```sh
cargo run --release -p vela-bake --features scene,texture-buckets -- scene.glb /tmp/scene.vela
cargo run --release --example baked --features asset-scene,texture-buckets,showcase,profile-bc -- /tmp/scene.vela /tmp/preview.png
```
`scene` imports perspective cameras and `KHR_lights_punctual` directional/point/spot lights straight from `.gltf`/`.glb` in pure Rust (zero external tools). V4 (`asset-scene`) stores ordered `Component` records after node names: perspective cameras, sun, points, spots, area lights (`AREA` → `RectAreaLight`), hemisphere world, and scene color management (`VIEW_COLOR` → `asset.color_management()`, apply via `cm.apply(&mut post.settings)`). Enable `clustered-lights` (and `area-lights` for native `RectAreaLight`) to draw local lights.

Bake (`cargo install vela-bake`; `--features profile-astc --force` to switch):
```sh
cargo install vela-bake
vela-bake model.glb model.vela --environment sky.hdr
vela-bake model.glb model.mobile.vela --profile astc
```
- Flags: `--environment HDR` (sky cube + SH; omit when none), `--base-color PNG` (replaces the Base slot array with a single layer, clears the secondary Base bucket, and assigns every material's base map layer to 0), `--size 128 --samples 128` (environment bake), `--profile bc|astc|etc2` (baker features `profile-bc|profile-astc|profile-etc2`), `--report FILE.json` (`devtools`), `-o FILE`. Sources `crates/vela-bake/src/main.rs`; Rust API `Bake::open_profile` → `.base_map`/`.environment` → `.write(&mut bytes)?` (`crates/vela-bake/src/lib.rs`).
- Match bake + app + adapter: default BC → app `profile-bc` (`texture-bc5/bc6h/bc7`); `--profile astc` → app `profile-astc`; `--profile etc2` → app `profile-etc2`. Mobile environments store HDR cubes as `Rgba16Float`; BC uses BC6H. Base/emissive sRGB; normals/ORM linear. Missing UV → (0,0). Keep external glTF files under the model directory.

Load once:
```rust
use vela::prelude::*;
let bytes = std::fs::read("model.vela")?;
let asset = vela::asset::Asset::read(&bytes)?;               // asset
let ids = asset.instantiate(&mut scene)?;                    // shares Geometry Arcs
scene.update_world();
if !asset.materials.is_empty() {                             // pbr + advanced-lighting
    pipe.set_materials(asset.upload_materials(&device, &queue)?)?; // or upload_materials_with_extra(&device, &queue, &extra)
}
asset.upload_environment(&mut pipe.renderer, &queue)?;        // ibl; false when absent
```
- `instantiate` applies `Surface` scalars/base map and (with `pbr`) sets `Mesh::material_id`; every call shares immutable geometry, including baked culling streams. Call `set_materials`/`upload_environment` before the first render; reinstall after table edits. Without `pbr`, mesh `base_map` needs `textures` + `gpu::Renderer::with_textures`; scalar path uses `Material` only. See [materials](materials.md), [render](render.md).
- Raw bytes/paths: `Asset::read` borrows the buffer; `ResourceCache::decode(Vec<u8>)` (`asset-cache`) returns owned `CachedAsset` and interns identical `Arc<SharedImage>` / `Arc<Data>` by content (`src/asset/cache.rs`). `AssetLoader` (`async-asset`) is single-flight/non-blocking: `let h = loader.request(path)?;` → poll `h.get()` (or `h.wait()` for one-shot); keep `AssetHandle` alive while using it; drop all to cancel/release; `loader.invalidate(path)?`; raise `max_file_bytes` (512 MiB default). Custom packs, atlas/UV transforms and row order → [coordinates](coordinates.md); disk-paged/GPU residency lifecycle → [streaming](streaming.md).
- `ResourceCache` keeps only weak entries; `prune()` removes dead ones. `Arc<SharedImage>` owns **CPU** file bytes/level ranges (and optional `disk` source), not GPU textures; residency may evict uploaded GPU textures independently.

Checks / symptoms:
- `AssetError::UnsupportedVersion` → rebake with current baker (or enable `texture-buckets` for v2 buckets); `AssetError::Texture/Geometry` → corrupt or wrong version.
- `TextureError::UnsupportedFormat` at upload → enable matching `texture-*` feature and device feature; bake profile must match adapter (`bc|astc|etc2`).
- `AssetLoader::request` `Unsupported` → no worker threads (use blocking `read` or [workers](core.md)); `WouldBlock` → queue full, retry.
- Missing UVs sample (0,0); profiles baked for another GPU fail `device.features()` checks.
