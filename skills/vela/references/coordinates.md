# Custom geometry, texture coordinates & visual comparisons

[Capture](capture.md) a reference frame before tuning. Record the camera transform, vertical FOV, aspect, near/far, time/seed, resolution and exposure. Include an asymmetric texture, shadow edge, dark interior and bright exterior. For animation, compare the same sequence of simulation ticks.

## Choose a data path

- Use [Scene](scene.md) for hierarchies and cameras, [geometry](geometry.md) for vertex streams, [lights](lighting.md) and [materials](materials.md) for shading. Check the [baker's inputs](assets.md) for supported asset formats.
- For custom vertex layouts, probe volumes or shader-specific atlases, use [shader contracts](shaders.md) and [standalone passes](embedding.md). Post, HUD, scheduling and inspection can be used independently.
- Verify header, version, decompression bounds, endian, stream offsets and **per-stream** count, component width, normalization, delta bases, interleaving and index range. A constant attribute, scalar and per-vertex vector are different cases. Compare a decoded triangle, UV and bounds to the source loader before mass upload. Do not clamp an invalid index or duplicate lanes without confirming that is the format's rule.

## Isolate orientation before lighting

Decoded image rows, UV/atlas transforms and render-target coordinates are independent. Never apply a global V flip.

1. `vela::texture::Texture::upload` preserves row order; normalized `v` near 0 addresses the first row. Check for a flip during decoding or UV generation. Trace each loader separately, especially for 2D versus volume data.
2. Replace lighting with unlit albedo. Sample a labeled 2×2 test image and a real non-repeating poster. If the source flipped rows and decoded buffers match, reverse rows at upload **or** sample `vec2(uv.x, 1.0-uv.y)`, never both. Confirm sampler wrap/clamp and mip level. Tiling concrete can hide a mirror.
3. For a full flipped atlas compute `atlas_uv = tile_origin + local_uv * tile_size` **before** flipping `atlas_uv.y`. Flipping local Y only mirrors within the same tile. Check both tile identity and orientation, including lightmaps and angular tables. A wrong tile can make a ceiling look like a missing light.
4. Check volume axis order, slice stride and world→volume transform independently. Sample known XYZ corners, then visualize one slice. Do not apply the 2D image fix to 3D probe data. Decode sRGB color once; normals, roughness, masks and numerical lighting data use the source's data encoding, usually linear.

## Compare one change at a time

- Lock pose and time. Render flat material IDs/silhouettes → UV grid and texture IDs → normals/tangent handedness → direct only → indirect/probes only → shadows → water/transparent layers → [post](post.md) → HUD. For the built-in pipeline use [debug views](lighting.md); for custom GLSL output the individual term. Verify a diagnostic flag actually reaches the shader (e.g. force magenta) before interpreting a no-change result.
- Check reverse-Z and culling independently of UVs. Test shadows from a separate pass; hiding a mesh or sky must not accidentally skip a required bind group. Fix scene radiance and color transfer before auto exposure. Reset history on cuts, then warm both captures equally. Compare aligned patches, not just whole-frame means.
- Check **drawn** transition start, midpoint, end and wrap-around. A loop polling `is_playing()` without drawing tests state, not pixels. Check [window resize and presentation](desktop.md) and [control events](editors.md) separately.
