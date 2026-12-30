# Troubleshooting: Symptom → Fix

| Symptom | Fix |
| --- | --- |
| Missing symbol / "two different types" | Run `cargo tree -e features -i vela-engine` & `cargo tree -d`; import `vela::{wgpu, winit, glam, bytemuck}` (`features.md`). |
| `Mat4::perspective_rh` / `look_at_rh` / `f32::lerp` missing | Use `Camera::perspective(fov, n, f).projection_matrix(aspect)?`, `vela::glam::camera::rh::view::look_at_mat4`, and `use vela::glam::FloatExt;` (`features.md`). |
| `Sphere` or `button`/`row` collision | Physics: `vela::physics::Sphere as PhysSphere`; UI kit: `use vela::ui::kit::*;`. |
| `vela::input::Input` not found | Use `Actions<A>` + `Control` (`input.md`). |
| `git =` fails (`client sha1; server sha256`) | Use crates.io `vela-engine = "0.1.15"` or local `path`. |
| `clippy::chunks_exact_to_as_chunks` | Dynamic stride → `chunks_exact(stride)`; const `N` → `as_chunks::<N>()` (`capture.md`). |
| `FnOnce` not general enough on overlay | Annotate `\|encoder: &mut w::CommandEncoder\|` (`capture.md`). |
| `is_visible` `false` / `world_matrix` `None` | Call `scene.update_world()` first, or inspect `local_visibility(id)` (`scene.md`). |
| `with_colors` / `with_tangents` invisible | Ignored by built-in GPU shaders; use `MaterialTable` or a custom pass (`geometry.md`). |
| `GeometryError::Deformable` | Call `.with_uvs`/`.with_colors`/`.with_tangents`/`.with_light_uvs`/`.virtualized*` **before** making a mesh deformable / `GpuSkin::new` (`geometry.md`, `animation.md`). |
| `.vanim` untextured or scrambled UVs | `.vanim` V3/V4 preserve quantized `TEXCOORD_0` UVs (V4 also preserves `PrimitiveMaterial`; V2 strips UVs) in glTF DFS order; match `skeleton.joints[mesh.node].name` (`animation.md`). |
| `GpuSkin` frozen in 2nd view | Call idempotent `gpu_skin.dispatch(...)` in every view's compute hook (`animation.md`). |
| Own encoder dropped after `prepare`/`encode` | Safe, nothing to call: the engine sees that it was never submitted and the next frame does the work again (`vela_shader::{Submission, Journal}` do the same for your own state). A submission refused by validation counts as drawn. |
| A mesh, `InstancedMesh` or cloud is missing, no error | `pipe.take_refused()`: over the device's buffer limit (`render.md`). |
| One object takes live instead of baked light, no error | `pipe.take_refused()` names the mistake, the map that is not loaded, or light without room (`lighting.md`). |
| `Blend`/`Glass` turns into hard cutout | Enable feature `hdr-transparency` (OFF in `default`); without it `set_materials` downgrades `Blend`/`Glass` to `AlphaMode::Mask(0.5)` (`materials.md`). |
| `UntexturedClusters`: a clustered mesh is drawn whole, slow | Its hierarchy has no UVs: enable feature `textured-geometry` (OFF in `default`) and call `.virtualized*` **after** `.with_uvs` (`features.md`). As `RenderError` from `prepare`: call `pipe.materials.fit_clusters(&mut list)` before capturing your own list. |
| `Limit 'max_sampled_textures_per_shader_stage' value N > 16` | Enabled features bind `N` textures (`gpu::required_resources()`). Base Group 0 (7) + Group 1 (4) = 11: `ibl` (+1) + `texture-buckets` (+4) fits at 16 **only without `local-shadows` (17) or `spot-cookies` (17–18)**; all features without `texture-buckets*` fit in 16; `texture-buckets-4` (≥23) exceeds WebGPU's 16 (`embedding.md`, `web.md`). |
| Panic `… (needs CUBE_ARRAY_TEXTURES, which this graphics card lacks …)` | The adapter lacks a downlevel capability required by an enabled Cargo feature. Call `gpu::check_adapter(&adapter)` to see which Cargo features to disable or avoid, or pick another adapter (`shaders.md`). |
| Panic `The selected version doesn't support Features(BUFFER_STORAGE …)`, or error `Vela can draw with none of the graphics cards found: … lacks OpenGL 4.3 (it has 3.3)` | No Vulkan driver, so `wgpu` took an old OpenGL. Install the Vulkan driver. Get the adapter from `gpu::request_adapter(&instance, &options)`, not `instance.request_adapter`: it takes the next card that fits, or returns `gpu::NoAdapter` with what each one lacks. OpenGL 4.3 works (4.2 without `csm`/`hdr`). |
| `UnsupportedFormat` adding RGBA8 to BC7 `.vela` | Enable `texture-buckets` + `Asset::upload_materials_with_extra` (`material-arrays.md`). |
| Normal map inverted vertically | Vela uses `+dP/dv` (DirectX G); `vela-bake` auto-flips glTF, runtime uploads must match (`materials.md`). |
| Clear color only | Camera faces `−Z`, call `update_world()`, check `cam.layers & mesh.layers != 0`, reverse-Z clear `0` + `GreaterEqual` (`scene.md`). |
| Sun works, lamps don't | Use `LightingPipeline` (`clustered-lights`, `area-lights`), `STAGE_CLUSTERED_LIGHTS`, `light_grid.enabled` (`lighting.md`). |
| Spot 2× too wide / giant-feeling camera | `SpotLight` angle = half-angle rad (`deg.to_radians() * 0.5`); `Camera::perspective` = vertical deg. |
| Fill vanishes with IBL / no fog or SSR | `Probe` replaces hemisphere fill; `STAGE_ALL` excludes fog/SSR; `STAGE_HEIGHT_FOG` skips local lights (`atmosphere.md`). |
| GLSL Naga error only at runtime | Cast `uint i = uint(gl_VertexIndex);` + `1u`/`2u`, lowercase `inversesqrt`, no `saturate`, avoid `near`/`far`/`packed`; unit-test `compile_glsl_str` (`shaders.md`). |
| `frame.user_params` fails in post hook | Post GLSL uniform block is `f` — use `f.user_params[0..4]` (`post.md`). |
| Dynamic offsets / depth-write hazard | Pass all dynamic offsets in ascending binding order (including `0`); do not sample a depth target in its writing pass (`shaders.md`). |
| Post absent / exposure stuck / TAA smear | Custom post needs `Rgba16Float` + `R32Float` reverse-Z (not `Depth32Float`); check `min/max_gain` & `bodycam()` lift/contrast; call `reset_history()` on cuts (`post.md`). |
| `Capsule::separation` hits in air | Returns `Some` with `depth < 0` when separated; filter `depth >= 0.` (`physics.md`). |
| Slow swarm collision / `Liquid` drops pairs | Use `SpatialHash3D` / `PlanePatchCache` (`voxel-cache`, only for flat walls of small triangles) or `space.query_batch` (`physics.md`); `pairs.try_reserve(dropped_pairs)` (`fluids-water.md`). |
| Mouse look 2× speed | Skip forwarding `CursorMoved` to `actions.window_event` while feeding `DeviceEvent::MouseMotion` (`input.md`). |
| macOS occlusion 100% CPU / MCP timeout | Do not loop `starved()`; park with `pacer.park()`, use `WaitUntil` + `ResumeTimeReached` to pump `pending()` (`occluded_target` seeds frame 0 once and runs while `media.active \|\| watch.watched()`) (`desktop.md`, `devtools.md`). |
| MCP `ECONNREFUSED` / escape-wrapped PNG | Poll `/api/health` or `/api/frame` on startup; `POST /api/screenshot` returns raw `image/png` bytes (`devtools.md`). |
| HUD gone / UI clicks off / offscreen ≠ live | HUD loads target after post; match `config.format` (BGRA) & logical/physical coords (`hud.md`, `editors.md`, `coordinates.md`). |
| Browser: `time not implemented on this platform` | `std` `Instant::now`, `thread::sleep`/`spawn`, `recv_timeout`, `wait_timeout` compile for wasm32 and panic at runtime; use `vela::time::Instant`, `try_recv`, `Hub::submit` (`devtools.md`). |
| Browser: slow first frame or hitch on toggle | Precompile with `pipe.frame_pipelines(&scene).compile().await` before frame 1, then `spawn_local(pipe.pipelines().compile_each())` (`render.md`). |
| Browser draws in software | Headless Chrome on Linux needs `--use-vulkan=native --use-angle=vulkan` (else SwiftShader); retry if first `request_adapter` returns `None`. |
