# Bake, upload & stream assets

```sh
cargo run --manifest-path vendor/vela/crates/vela-bake/Cargo.toml -- model.glb model.vela --environment sky.hdr
```

- Keep external glTF files under model directory. No sky → omit `--environment`. Geometry only → `vela::obj::decode_groups(&bytes)?`. Skinned → [animation](animation.md).
- Match **bake + app + adapter**: default BC → app `profile-bc`. ASTC/ETC2 → e.g. `--features profile-astc` before `--`, `--profile astc` after, app `profile-astc`. `ktx2` = native blocks, no transcoding. Base color sRGB; normals/ORM linear. Missing UV → (0,0).

```rust
let asset = vela::asset::Asset::read(&bytes)?;
let ids = asset.instantiate(&mut scene)?;
scene.update_world();
if !asset.materials.is_empty() {
    pipe.set_materials(asset.upload_materials(&device, &queue)?)?;
}
asset.upload_environment(&mut pipe.renderer, &queue)?;
```

`resource-streaming` → poll `AssetLoader` handles via `get`. `pipe.capture_view` → lock `scene_gpu` → residency `begin_frame` → `prepare_view` → `update` → unlock **before** drawing. Rebind on generation Δ. Not ready → submit uploads, retry; ready → `render_captured`. Pending ≠ missing: keep coarse fallback.
