# Port a Three.js/WebGL scene or custom pack

**Collect references before tuning.** Save a source frame and the exact camera pose, vertical FOV, aspect, near/far, time/seed, resolution, selected scene and exposure. Include an asymmetric sign, shadow edge, dark interior and bright exterior. Capture a moving sequence if the task involves transitions. Don't substitute screenshots from a different camera or program with a similar name.

## Choose what to reuse

- Map ordinary Object3D hierarchies, cameras and meshes to [Scene](scene.md), [geometry](geometry.md), [lights](lighting.md) and [materials](materials.md). A library of GLB assets is not the same thing as an app-specific binary format. Check the [baker's inputs](assets.md).
- For bespoke geometry packets, probe volumes or shader-specific atlases, keep the decoder in the app. Use [embedding](embedding.md) for arbitrary passes; post, HUD, scheduling and inspection are independent choices. Don't conclude an API is unsupported just because one port bypassed it.
- Verify header, version, decompression bounds, endian, stream offsets and **per-stream** count, component width, normalization, delta bases, interleaving and index range. A constant attribute, scalar and per-vertex vector are different cases. Compare a decoded triangle, UV and bounds to the source loader before mass upload. Do not clamp an invalid index or duplicate lanes without confirming that is the format's rule.

## Isolate orientation before lighting

A WebGL → wgpu port has at least three independent transforms: decoded image rows, UV/atlas transforms, and render-target screen coordinates. Never apply a global V flip.

1. Trace the actual loader: ordinary [Three.js Texture](https://threejs.org/docs/pages/Texture.html#flipY) defaults to `flipY=true`; ImageBitmap orientation is set at decode. Asset loaders can override it. [Data3DTexture](https://threejs.org/docs/pages/Data3DTexture.html#flipY) defaults to false. Raw wgpu uploads preserve the row order supplied; normalized `v` near 0 addresses the first row.
2. Replace lighting with unlit albedo. Sample a labeled 2×2 test image and a real non-repeating poster. If the source flipped rows and decoded buffers match, reverse rows at upload **or** sample `vec2(uv.x, 1.0-uv.y)`, never both. Confirm sampler wrap/clamp and mip level. Tiling concrete can hide a mirror.
3. For a full flipped atlas compute `atlas_uv = tile_origin + local_uv * tile_size` **before** flipping `atlas_uv.y`. Flipping local Y only mirrors within the same tile. Check both tile identity and orientation, including lightmaps and angular tables. A wrong tile can make a ceiling look like a missing light.
4. Check volume axis order, slice stride and world→volume transform independently. Sample known XYZ corners, then visualize one slice. Do not apply the 2D image fix to 3D probe data. Decode sRGB color once; normals, roughness, masks and numerical lighting data use the source's data encoding, usually linear.

## Compare one change at a time

- Lock pose and time. Render flat material IDs/silhouettes → UV grid and texture IDs → normals/tangent handedness → direct only → indirect/probes only → shadows → water/transparent layers → [post](post.md) → HUD. For the built-in pipeline use [debug views](lighting.md); for custom GLSL output the individual term. Verify a diagnostic flag actually reaches the shader (e.g. force magenta) before interpreting a no-change result.
- Check reverse-Z and culling independently of UVs. Test shadows from a separate pass; hiding a mesh or sky must not accidentally skip a required bind group. Fix scene radiance and color transfer before auto exposure. Reset history on cuts, then warm both captures equally. Compare aligned patches, not just whole-frame means.
- Run the build with its real exit status (`set -o pipefail` when piping logs). Remove stale captures, label each with pose/settings/build. Compare full-resolution pairs before relying on contact sheets.
- Verify distinct claims separately: decoder/scene load; a submitted GPU frame; pixels at every arrival; **drawn** transition start/mid/end and wrap-around; window resize/input; HUD; live control commands. A loop polling `is_playing()` without drawing tests state, not transition rendering. CPU submission time ≠ GPU time ≠ presented FPS. Report known differences, untested paths and hypotheses explicitly.
