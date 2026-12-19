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
cargo run --release -p vela-bake --features blend-shaders,texture-buckets -- world_heat.blend world_heat.vela
```

Inputs: `.glb/.gltf`, `.obj`, `.png`, `.hdr`, [`.blend` (Blender 5)](skills/vela/references/assets.md); outputs: `.vela`, `.vanim`, `.vaud`. Use `--force` when changing `cargo install` features.

## License

Vela Public License v1.0 (`LICENSE`): commercial use allowed; source disclosure required (engine authors exempt).
