#version 450
#define VELA_TEXTURES 1
#define VELA_PBR 1
#define VELA_FORWARD_TRANSMITTANCE 1

#include "material_maps.glsl"

#ifdef ENTRY_coverage
void main() {
    SurfaceMaps mat = materials[v_map];
    vec2 dx = dFdx(v_uv);
    vec2 dy = dFdy(v_uv);
    uint mode = mat.layers.x >> 30u;
    if (mode >= 2u) { discard; }
    if (mode == 1u) {
        float alpha = coverage_alpha(mat, base_sample(mat.layers.x, mat_wrap(mat), dx, dy).a);
    }
}
#endif

#include "scene.glsl"
