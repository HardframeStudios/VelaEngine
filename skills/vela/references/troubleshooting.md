# Troubleshooting: Symptom → Fix

| Symptom | Fix |
| --- | --- |
| Missing symbol / "two different types" | `cargo tree -e features -i vela-engine` & `cargo tree -d`; use `vela::{wgpu,winit,glam,bytemuck}` ([features](features.md)). |
| `Mat4::perspective_rh` or `f32::lerp` missing | `Camera::perspective(fov,n,f).projection_matrix(aspect)?`; `use vela::glam::FloatExt;` ([embedding](embedding.md)). |
| `Sphere` or `button`/`row` collision | Physics: `vela::physics::Sphere as PhysSphere`; UI kit: `use vela::ui::kit::*;`. |
| `vela::input::Input` not found | Use `Actions<A>` + `Control` ([input](input.md)). |
| `git =` fails (`client sha1; server sha256`) | Use crates.io `vela-engine = "0.1"` or local `path`. |
| `clippy::chunks_exact_to_as_chunks` | Dynamic stride → `chunks_exact(stride)`; const `N` → `as_chunks::<N>()` ([capture](capture.md)). |
| `FnOnce` not general enough on overlay | Annotate `\|encoder: &mut w::CommandEncoder\|` ([capture](capture.md)). |
| `is_visible` `false` / `world_matrix` `None` | Call `scene.update_world()` first (or `local_visibility(id)`) ([scene](scene.md)). |
| `with_colors` / `with_tangents` invisible | Ignored by built-in GPU shaders; use `MaterialTable` or custom pass ([geometry](geometry.md)). |
| `GeometryError::Deformable` | Call `.with_uvs(uvs)?` **before** `GpuSkin::new` ([animation](animation.md)). |
| `.vanim` untextured or scrambled UVs | `.vanim` V3 preserves quantized `TEXCOORD_0` UVs (V2 strips UVs) & uses glTF DFS order; match `skeleton.joints[mesh.node].name` ([animation](animation.md)). |
| `GpuSkin` frozen in 2nd view | Call idempotent `gpu_skin.dispatch(...)` in every view's compute hook ([animation](animation.md)). |
| `Limit 'max_sampled_textures_per_shader_stage' value N is better than allowed 16` | The passes of your Cargo features bind `N` textures (`gpu::required_resources()`), the device has fewer. WebGPU guarantees 16: `ibl` + `texture-buckets` fits, `texture-buckets-4` (24) and `ssr` + `hdr-transparency` + `local-shadows` + `spot-cookies` (17) do not ([embedding](embedding.md)). |
| `UnsupportedFormat` adding RGBA8 to BC7 `.vela` | Enable `texture-buckets` + `Asset::upload_materials_with_extra` ([material-arrays](material-arrays.md)). |
| Normal map inverted vertically | Vela uses `+dP/dv` (DirectX G); `vela-bake` auto-flips glTF, runtime uploads must match ([materials](materials.md)). |
| Clear color only | Cam faces `−Z`, `update_world()`, `cam.layers & mesh.layers != 0`, reverse-Z clear `0` + `Greater` ([scene](scene.md)). |
| Sun works, lamps don't | Use `LightingPipeline` (`clustered-lights`, `area-lights`), `STAGE_CLUSTERED_LIGHTS`, `light_grid.enabled` ([lighting](lighting.md)). |
| Spot 2× too wide / giant-feeling camera | `SpotLight` angle = half-angle rad (`deg.to_radians()*0.5`); `Camera::perspective` = vertical deg. |
| Fill vanishes with IBL / no fog or SSR | `Probe` replaces hemisphere fill; `STAGE_ALL` excludes fog/SSR; `STAGE_HEIGHT_FOG` skips local lights ([atmosphere](atmosphere.md)). |
| GLSL Naga error only at runtime | Cast `uint i = uint(gl_VertexIndex);` + `1u`/`2u`, lowercase `inversesqrt`, no `saturate`, avoid `near`/`far`/`packed`; unit-test `compile_glsl_str` ([shaders](shaders.md)). |
| Dynamic offsets / depth-write hazard | Pass all dynamic offsets in ascending binding order (incl. `0`); never sample a depth target in its writing pass ([shaders](shaders.md)). |
| Post absent / exposure stuck / TAA smear | Custom post needs `Rgba16Float` + `R32Float` reverse-Z (not `Depth32Float`); check `min/max_gain` & `bodycam()` lift/contrast; `reset_history()` on cuts ([post](post.md)). |
| `Capsule::separation` hits in air | Returns `Some` with `depth < 0` when separated; filter `depth >= 0.` ([physics](physics.md)). |
| Slow swarm collision / `Liquid` drops pairs | Use `SpatialHash3D` / `PlanePatchCache` (`voxel-cache`) or batch `space.query(union_aabb, ...)` ([physics](physics.md)); `pairs.try_reserve(dropped_pairs)` ([fluids-water](fluids-water.md)). |
| Mouse look 2× speed | Don't feed `MouseMotion` while forwarding `CursorMoved` to `actions.window_event` ([input](input.md)). |
| macOS occlusion 100% CPU / MCP timeout | Don't loop `starved()`; use `WaitUntil` + `ResumeTimeReached` to pump `pending()` (`occluded_target` seeds frame 0 once and runs while `media.active \|\| watch.watched()`) ([desktop](desktop.md), [devtools](devtools.md)). |
| MCP `ECONNREFUSED` / escape-wrapped PNG | Poll `/api/frame` on startup; `POST /api/screenshot` returns raw `image/png` bytes ([devtools](devtools.md)). |
| HUD gone / UI clicks off / offscreen ≠ live | HUD loads target after post; match `config.format` (BGRA) & logical/physical coords ([hud](hud.md), [editors](editors.md), [coordinates](coordinates.md)). |
| Browser: `time not implemented on this platform` | `std` `Instant::now`, `thread::sleep`/`spawn`, `recv_timeout`, `wait_timeout` compile for wasm32 and panic there. Use `vela::time::Instant`, `try_recv`, `Hub::submit`; find the rest with `cargo run -p vela-web-tests -- lint` ([devtools](devtools.md)). |
| Browser: seconds until the first frame, or a freeze when a setting changes | Pipelines compile on first use. `pipe.frame_pipelines(&scene).compile().await` before the first frame, `spawn_local(pipe.pipelines().compile_each())` after it ([render](render.md)). |
| Browser check draws in software | Headless Chrome on Linux needs `--use-vulkan=native --use-angle=vulkan`, else it silently picks SwiftShader; its first `request_adapter` may be `None`: retry. |
