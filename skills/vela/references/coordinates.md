# Custom Geometry, Texture Coordinates & Visual Comparisons

Capture a reference frame before tuning. Record the camera transform, vertical FOV, aspect, near/far, time/seed, resolution, and exposure. Include an asymmetric texture, shadow edge, dark interior, and bright exterior. For animation, compare the same sequence of simulation ticks.

## Choose a Data Path

- Use `Scene` for hierarchies and cameras, `Geometry` for vertex streams, and `LightingPipeline` + `MaterialTable` for built-in shading.
- For custom vertex layouts, probe volumes, or shader-specific atlases, compile custom GLSL with `ShaderContract` and run standalone passes inside `render_captured_with_effects`. Post, HUD, scheduling, and inspection work independently.
- When writing custom binary loaders, verify header, version, decompression bounds, endianness, stream offsets, and **per-stream** count, component width, normalization, delta bases, interleaving, and index range. A constant attribute, scalar, and per-vertex vector are distinct cases. Compare a decoded triangle, UV, and bounds to the source before mass upload; do not clamp invalid indices or duplicate lanes unless the format defines that rule.

## Isolate Orientation Before Lighting

Decoded image rows, UV/atlas transforms, and render-target coordinates are independent — avoid applying a global V flip.

1. `vela::texture::Texture::upload` preserves row order; normalized `v` near `0` addresses the first row. Check for flips during decoding or UV generation, tracing each loader separately (especially 2D images vs 3D volumes).
2. Replace lighting with unlit albedo and sample a labeled 2×2 test image plus a non-repeating poster. If the source flipped rows and decoded buffers match, reverse rows at upload **or** sample `vec2(uv.x, 1.0 - uv.y)` — not both. Confirm sampler wrap/clamp and mip level (tiling concrete hides mirrors).
3. For a full flipped atlas, compute `atlas_uv = tile_origin + local_uv * tile_size` **before** flipping `atlas_uv.y`. Flipping local Y mirrors only within one tile. Check both tile identity and orientation, including lightmaps and angular tables (a wrong tile can make a ceiling look like a missing light).
4. Check volume axis order, slice stride, and world→volume transform independently: sample known XYZ corners, then visualize one slice (do not apply a 2D image fix to 3D probe data). Decode sRGB color once; keep normals, roughness, masks, and numerical lighting data linear.

## Compare One Change at a Time

- Lock pose and time. Verify in order: flat material IDs/silhouettes → UV grid and texture IDs → normals/tangent handedness → direct only → indirect/probes only → shadows → water/transparent layers → post → HUD. Use `DebugView` in `LightingPipeline`, or output individual terms in custom GLSL. Confirm a diagnostic flag actually reaches the shader (e.g. force magenta) before interpreting an unchanged image.
- Check reverse-Z and culling independently of UVs. Test shadows from a separate pass; hiding a mesh or sky must not drop a required bind group. Fix scene radiance and color transfer before enabling auto exposure; reset temporal history on cuts and warm both captures equally. Compare aligned patches, not only whole-frame means.
- Inspect **drawn** transition start, midpoint, end, and wrap-around (polling `is_playing()` without drawing tests state, not pixels). Verify window resize/presentation and input/control events separately.
