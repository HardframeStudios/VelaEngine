# Vela

## Rendering

Vela is host-driven: `App` steps simulation and visibility, then your host renders the `Scene` in one submission with a forward `wgpu` renderer (`gpu::Renderer`) or `lighting::LightingPipeline` (clustered lights, CSM shadows, PBR/IBL, HDR, GTAO, SSR, fog, TAA/post); `software::Canvas` is the CPU fallback. Geometry is instanced with frustum, cluster, LOD and GPU-occlusion culling; GLSL/TSL shaders compile to WGSL through `vela-shader`.

## Install

```sh
cargo add vela-engine        # crates.io package vela-engine; library `vela`
cargo install vela-bake      # offline asset baker
```

`crates.io` `vela` is an unrelated crate. Keep `devtools` enabled. For a trimmed build:
`cargo add vela-engine --no-default-features --features devtools,lighting,advanced-lighting,texture-rgba8,ibl,post`.

## Skill

```sh
npx skills add HardframeStudios/VelaEngine --skill vela -y       # project
npx skills add HardframeStudios/VelaEngine --skill vela -g -y    # global
```

## Bake

```sh
cargo install vela-bake --features animation,audio,profile-astc   # omit features for default glTF/OBJ/PNG/HDR
vela-bake model.glb model.vela --environment sky.hdr
vela-bake model.glb model.mobile.vela --profile astc
vela-bake actor.glb actor.vanim
vela-bake clip.wav clip.vaud --audio-rate 48000
```

Default inputs: `.glb/.gltf`, `.obj`, `.png`, `.hdr`; outputs: `.vela`, `.vanim`, `.vaud`. Use `--force` when changing `cargo install` features.

### Static Blender scenes

Install Blender 5 and put `blender` on `PATH` or set `VELA_BLENDER` to its executable. From the repository root, bake a trusted `.blend` file and render the active camera:

```sh
cargo run --release -p vela-bake --features blend-shaders,texture-buckets -- \
  world_heat.blend /tmp/world_heat.vela --report /tmp/world_heat.json
cargo run --release --example baked --features asset-scene,texture-buckets,showcase,profile-bc -- \
  /tmp/world_heat.vela /tmp/world_heat.png
```

- `blend` exports evaluated meshes and curves, packed textures, and Principled PBR maps. `blend-shaders` adds a Cycles color bake for UV-less mesh props driven by color ramps. Blender runs only during baking and does not save changes to the source.
- Enable `asset-scene` to read V4 cameras and lighting. `Asset::instantiate` restores perspective cameras, sun, point and spot lights, and constant world lighting. Enable `clustered-lights` for local lights and match the baker’s texture buckets and GPU profile.
- This is not a pixel-exact Cycles render. Area lights use wide spotlights, and unsupported shader graphs fall back to maps or scalar values. Check the reported approximations and compare the preview with Blender before shipping.

## License

Vela Public License v1.0 (`LICENSE`): commercial use allowed; source disclosure required (engine authors exempt).
