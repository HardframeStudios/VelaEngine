# Cargo features and imports

```toml
[dependencies]
vela-engine = { version = "0.1.16", default-features = false, features = ["devtools", "lighting"] }
```

Omit both options for defaults. Cargo unions dependency features: inspect `cargo tree -e features -i vela-engine` or `vela::ENABLED_FEATURES` (sorted CSV). An application's `#[cfg(feature = "…")]` tests its own manifest; forward a flag with e.g. `music = ["vela-engine/audio"]`.

## Building only what you use

With defaults off, the base includes `Scene`, geometry, cameras, extraction, picking, scheduling and workers. Add features by task:

| Task | Features |
| --- | --- |
| CPU drawing / software window | `software` / `softbuffer` |
| Desktop GPU / managed preview | `desktop` / `preview` |
| Forward RGBA8 PBR | `pbr,texture-rgba8` |
| Lit GPU frame / add materials and environment | `gpu,lighting` / add `advanced-lighting,texture-rgba8,ibl` |
| Baked BC scene with vertex light | `asset-scene,profile-bc,baked-light,lighting` (match compression and buckets to the file) |
| Post with temporal AA / dynamic resolution | `taa` / `dynamic-resolution` |
| Custom shader | `shader` for TSL, `glsl` for GLSL, `shader-contracts` for lighting and post contracts without a GPU |
| Game logic | `gameplay` = `character,input,events,prefab,navigation,ui` |
| Inspection / screenshots / video | `devtools` / `devtools-capture` / `devtools-video` |

- `lighting` = `csm,shadow-cache,hdr,gtao,contact-shadows,clustered-lights,volumetric-fog`. No GPU dependency by itself. `devtools` adds `diagnostics,desktop,hud,debug-draw`, hence `gpu`.
- `gpu` alone enables neither runtime GLSL nor software drawing. `pbr` enables textures but not a format. `advanced-lighting` adds lit materials, not the full `lighting` bundle.
- Defaults include `devtools-capture`, `lighting`, both optional render methods, `taa`, `optics`, `glsl`, `software`, `texture-rgba8`, `ui-charts` and `spatial`. Opt in to `pbr`, `advanced-lighting`, `ibl`, `asset`, `animation`, `audio`, `npu`, `time` and `ui-editor` separately.

## Imports

Use `vela::{glam, time}` for matching types. `vela::prelude::*` includes vectors, matrices, transforms, lights and core scene types. Import `vela::gpu::Renderer`, `vela::lighting::LightingPipeline`, `vela::asset`, `vela::devtools` and subsystem modules explicitly. With `clouds`, prelude `Sphere` is a cloud sphere; use `vela::physics::Sphere` for collision.

Re-exports: `vela::wgpu` (`gpu`), `vela::winit` (`desktop` outside wasm32, iOS and Android), `vela::bytemuck` (`asset` or `gpu`), `vela::font8x8` (`hud`).
