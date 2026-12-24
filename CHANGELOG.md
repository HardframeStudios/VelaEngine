# Changelog

## Unreleased

### Rebake

Bake assets again to get these changes, except to mips built while loading. Files
baked before still load and look as they did. Without a size limit, colour maps
without transparency, normal maps and ORM maps without a normal map bake to the
same bytes as before.

### Changed

- `--max-texture-size` averages colour in linear light. Capped textures are no
  longer darker than the original: a black and white checker becomes 188, not 128.
- Base maps of `BLEND` materials weight colour by alpha, and so do those of `MASK`
  materials when capped. The dark fringe around soft edges in the distance is
  gone. The colour of `OPAQUE` materials ignores alpha, as glTF asks.
- Cut-out textures keep their coverage in the distance as closely as each mip
  allows, also when a texture is stretched to share an array with a larger one.
  Dense foliage no longer closes into solid cards; sparse foliage still does not
  vanish. Low cutoffs change the most. Texels of equal alpha stay or go together,
  so a mip where all of them are equal, such as that of a fine checker, stays solid.
- Roughness picks up normal map detail when the ORM map is smaller than the normal
  map, and detail that `--max-texture-size` removed. Such surfaces get rougher and
  sparkle less.
- Mips built while loading (`OwnedExtraLayer::from_rgba8`,
  `generate_mips_rgba8`) change without a rebake: normals stay unit length, so
  bumps no longer flatten with distance, and `generate_mips_rgba8(.., srgb: true)`
  weights colour by alpha.
- Roughness takes over twice as much of the variance of the normals it averages.
  Bumpy surfaces look rougher in the distance, and their highlights are no longer
  about twice too bright. This is an approximation for small bumps, which leaves
  highlights about 20 % too bright. `--toksvig 0.5` gives the old strength.

### Added

- `OwnedExtraLayer::from_rgba8_with_alpha` for blended and cut-out layers.
  `from_rgba8` treats the layer as opaque.
- `vela_texture::mips`: the filtering rules shared by the baker and the loader,
  behind the new `mips` feature (`encode-bc` turns it on).
- `vela_bake::maps::{compress_sources, bucket_sources, filter_layer, cap_layer}`
  take the alpha mode of each layer.
