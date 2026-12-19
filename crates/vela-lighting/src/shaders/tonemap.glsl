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
    uint edge_aa;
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

vec3 sample_color(vec2 uv) {
    vec3 c = textureLod(sampler2D(hdr_tex, linear_sampler), uv, 0.0).rgb;
#ifdef VELA_LATE_HDR
    // A late transparent composite leaves raw HDR instead of display color.
    if (r.edge_aa == 2u) { return tonemap(c * r.exposure); }
#endif
    return c;
}

float brightness(vec3 c) {
    return sqrt(max(dot(c, vec3(0.2126, 0.7152, 0.0722)), 0.0));
}

// One cross to estimate edge direction and subpixel coverage. Smooth along
// silhouettes and limit isolated glints without blurring flat surfaces or
// relying on jitter/history (important for moving foliage and camera cuts).
vec3 edge_filter(vec2 uv) {
    vec2 px = 1.0 / vec2(textureSize(hdr_tex, 0));
    vec3 c = sample_color(uv);
    vec3 n = sample_color(uv - vec2(0.0, px.y));
    vec3 s = sample_color(uv + vec2(0.0, px.y));
    vec3 e = sample_color(uv + vec2(px.x, 0.0));
    vec3 w = sample_color(uv - vec2(px.x, 0.0));
    float l = brightness(c);
    vec4 ring = vec4(brightness(n), brightness(s), brightness(e), brightness(w));
    float lo = min(l, min(min(ring.x, ring.y), min(ring.z, ring.w)));
    float hi = max(l, max(max(ring.x, ring.y), max(ring.z, ring.w)));
    float span = hi - lo;
    if (span < max(0.023, hi * 0.085)) { return c; }

    vec2 dir = vec2(ring.x - ring.y, ring.z - ring.w);
    vec2 step_uv = dir * inversesqrt(dot(dir, dir) + 0.0001) * px * 0.73;
    vec3 edge = 0.5 * (sample_color(uv + step_uv) + sample_color(uv - step_uv));
    float deviation = abs(dot(ring, vec4(0.25)) - l) / span;
    float blend = smoothstep(0.12, 0.82, deviation);
    vec3 filtered = mix(edge, 0.25 * (n + s + e + w), blend);
    return mix(c, filtered, 0.51 * smoothstep(0.023, 0.13, span));
}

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
#ifdef VELA_MIP_BLUR
    // Alpha in level zero carries continuous LOD. Coarser levels store
    // weighted color and coverage, excluding sharp foliage and the sky.
    if ((r.edge_aa & 4u) != 0u) {
        vec4 source = texelFetch(hdr_tex, ivec2(gl_FragCoord.xy), 0);
        float lod = source.a;
        vec3 c = source.rgb;
        if (lod < 1.0 && (r.edge_aa & 1u) != 0u) { c = edge_filter(v_uv); }
        if (lod > 0.0) {
            float level = 1.0 + smoothstep(1.0, 2.0, lod);
            vec4 mip = textureLod(sampler2D(hdr_tex, linear_sampler), v_uv, level);
            float blend = smoothstep(0.0, 1.0, lod) * smoothstep(0.0, 0.1, mip.a);
            c = mix(c, mip.rgb / max(mip.a, 1e-5), blend);
        }
        o_color = vec4(c, 1.0);
        return;
    }
#endif
    if (r.edge_aa != 0u) {
        // Filter in display space, applying exposure and ACES exactly once.
        o_color = vec4(edge_filter(v_uv), 1.0);
        return;
    }
    vec3 hdr = sample_color(v_uv);
    o_color = vec4(tonemap(hdr * r.exposure), 1.0);
}
#endif
