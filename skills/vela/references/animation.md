# Animation, skinning & particles

```sh
cargo run --manifest-path vendor/vela/crates/vela-bake/Cargo.toml --features animation -- actor.glb actor.vanim
```

1. `animation-asset` → `vela::animation::archive::AnimationAsset::read(&bytes)?`. Per primitive in `asset.meshes` → `Geometry::try_from(&mesh)?`. Pick a clip from `asset.clips` → `AnimationMixer::new(asset.skeleton, first)?`.
2. Transition once: `mixer.play(next, 0.35);` (s). Every frame incl. culled:
```rust
let due = mixer.update(dt, lod)?;
if lod.visible {
    palette.update(&skin, due.then_some(&mixer.pose), Mat4::IDENTITY)?;
}
```
3. `gpu-skinning`: share only identical poses; use most detailed visible follower LOD. On new pose `gpu_skin.prepare(&mut scene, &followers, &palette, weights)?` publishes bounds **before** `capture_view`. `render_captured_with` → `dispatch` after pool allocation, before shadow + color. Hold → reuse. Cut → `history=false` to avoid TAA trails.
4. `animation-state` + `root-motion`: apply stripped root Δ once to actor, not skeleton too.
5. `gpu-particles`: `render_captured_with_effects` → simulate → additive draw loading HDR + reverse-Z depth before post. Match jittered column-major view-projection.
