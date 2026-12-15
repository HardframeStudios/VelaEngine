#version 450
// Stage 3 — HDR Rgba16Float ACES tonemap resolve & full-screen diagnostic visualizers.

#include "common.glsl"

const uint DEBUG_GTAO = 5u;
const uint DEBUG_BENT_NORMALS = 6u;
const uint DEBUG_CONTACT_SHADOWS = 7u;

layout(std140, set = 0, binding = 0) uniform ResolveUniform {
    float exposure;
    uint debug_view;
    uint stage_mask;
    uint pad;
} r;

layout(set = 0, binding = 1) uniform texture2D hdr_tex;
layout(set = 0, binding = 2) uniform texture2D gtao_tex;
layout(set = 0, binding = 3) uniform texture2D contact_tex;
layout(set = 0, binding = 4) uniform sampler linear_sampler;

#ifdef ENTRY_resolve_vs
layout(location = 0) out vec2 v_uv;

void main() {
    uint vid = uint(gl_VertexIndex);
    float x = float(int(vid & 1u) * 4 - 1);
    float y = float(int((vid >> 1u) & 1u) * 4 - 1);
    v_uv = vec2(x * 0.5 + 0.5, 0.5 - y * 0.5);
    gl_Position = vec4(x, y, 0.0, 1.0);
}
#endif

#ifdef ENTRY_resolve_fs
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_color;

void main() {
    if (r.debug_view == DEBUG_GTAO) {
        float ao = textureLod(sampler2D(gtao_tex, linear_sampler), v_uv, 0.0).a;
        o_color = vec4(vec3(ao), 1.0);
        return;
    }
    if (r.debug_view == DEBUG_BENT_NORMALS) {
        vec3 bn = textureLod(sampler2D(gtao_tex, linear_sampler), v_uv, 0.0).rgb;
        o_color = vec4(bn, 1.0);
        return;
    }
    if (r.debug_view == DEBUG_CONTACT_SHADOWS) {
        float cs = textureLod(sampler2D(contact_tex, linear_sampler), v_uv, 0.0).r;
        o_color = vec4(vec3(cs), 1.0);
        return;
    }
    vec3 hdr = textureLod(sampler2D(hdr_tex, linear_sampler), v_uv, 0.0).rgb;
    o_color = vec4(tonemap(hdr * r.exposure), 1.0);
}
#endif
