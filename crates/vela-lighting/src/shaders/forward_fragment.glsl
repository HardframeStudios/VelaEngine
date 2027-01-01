// Surfaces drawn from their mesh and lit in the same pass: all of them without a prepass, or
// what is transparent.
#if defined(ENTRY_fragment) || defined(ENTRY_blend_fs)
#if defined(ENTRY_blend_fs) && defined(VELA_SSR)
layout(set = 2, binding = 10) uniform utexture2D vis_tex;
layout(set = 2, binding = 11) uniform texture2D vis_depth_tex;
layout(set = 2, binding = 13) uniform texture2D hdr_snapshot;
#include "reflections.glsl"
#endif
layout(location = 0) in vec3 v_p;
layout(location = 1) in vec3 v_n;
layout(location = 2) flat in vec4 v_base;
layout(location = 3) flat in vec4 v_glow;
layout(location = 4) in vec3 v_object_p;
layout(location = 5) flat in uint v_lod;

layout(location = 0) out vec4 o_color;

void main() {
    vec3 ng = cross(dFdx(v_p), dFdy(v_p));
    Surface surface = Surface(v_object_p, v_p, v_n, ng, false, v_base, v_glow, gl_FragCoord.xy, 1.0, false, instance_environment(v_glow.w)
#ifdef BLENDED
        , 1.0
#endif
#ifdef VELA_BAKED
        , baked_light(max(dot(frame.view_z_row, vec4(v_p, 1.0)), 0.001))
#endif
    );
    surface.glow.w = instance_roughness(v_glow.w);
    float alpha = 1.0;
#ifdef VELA_MATERIALS
    surface.n = normalize(surface.n);
    vec3 map_v = normalize((frame.parallel.w > 0.0) ? frame.parallel.xyz : (frame.eye.xyz - v_p));
    Factors m = read_maps(surface.n, v_p, map_v);
#ifndef VELA_BLEND
    if (m.blend) { discard; }
#else
#ifdef ENTRY_fragment
    // With the HDR stage it comes later, in the transparent pass.
    if (m.blend && ((frame.flags.x & STAGE_HDR) != 0u || m.color.a < 0.5)) { discard; }
#else
    if (m.blend && (frame.flags.x & STAGE_HDR) == 0u && m.color.a < 0.5) { discard; }
#endif
#endif
    surface.base.rgb *= m.color.rgb;
    if (surface.base.w >= 0.0) { surface.base.w *= m.orm.b; }
    surface.glow *= vec4(m.emission, m.orm.g);
    surface.ao = m.orm.r;
    surface.blend = m.blend;
    alpha = m.color.a;
#ifdef BLENDED
    // Without the HDR stage nothing blends.
    if ((frame.flags.x & STAGE_HDR) != 0u) { surface.opacity = m.opacity; }
#endif
#endif
    if (!lod_visible(gl_FragCoord.xy, v_lod)) {
        discard;
    }
    if (frame.flags.z == DEBUG_GEOMETRY_CLUSTERS) {
        o_color = cluster_debug(uint(v_base.x), normalize(v_n));
        return;
    }
    vec4 reflection = vec4(0.0);
#if defined(ENTRY_blend_fs) && defined(VELA_SSR)
    if (frame.ssr.w > 0.0) {
        surface.n = normalize(surface.n);
        vec4 hit = trace_reflection(surface);
        if (hit.w > 0.0) {
            reflection = vec4(texelFetch(hdr_snapshot, ivec2(hit.xy), 0).rgb, hit.w);
        }
    }
#endif
    Lighting lit = shade(surface, reflection);
    vec3 glow = surface.glow.rgb;
#ifdef BLENDED
    glow *= surface.opacity / lit.alpha;
    alpha = m.cover * lit.alpha;
#endif
    vec4 color = finish_surface(surface.p, glow, surface.pixel, lit, false);
    o_color = vec4(min(color.rgb, vec3(65504.0)), alpha);
}
#endif
