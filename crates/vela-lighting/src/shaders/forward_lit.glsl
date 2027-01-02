#version 450
// Above the function of the application, which can read them too.
#ifdef ENTRY_vis_resolve_fs
layout(set = 2, binding = 10) uniform utexture2D vis_tex;
layout(set = 2, binding = 11) uniform texture2D vis_depth_tex;
#endif
#include "lit_shade_core.glsl"
#include "forward_fragment.glsl"

#ifdef ENTRY_vis_resolve_fs
#ifdef VELA_MATERIALS
layout(set = 2, binding = 12) uniform utexture2D surface_tex;
#endif

layout(location = 0) out vec4 o_color;

#include "visibility_surface.glsl"
#ifdef VELA_SSR
#include "reflections.glsl"
#endif

// Bit 16 in flags.w requests raw radiance before exposure and display mapping.
vec3 resolve_color(vec3 radiance) {
    // An unattenuated solar disk can exceed FP16. Do not poison neighboring
    // temporal or bloom samples with an infinite render-target value.
    if ((frame.flags.w & 65536u) != 0u) { return min(radiance,vec3(65504.0)); }
    return tonemap(radiance * frame.eye.w);
}
void main() {
    uint debug_mode = frame.flags.z;
    vec2 screen_uv = gl_FragCoord.xy * frame.viewport.zw;
    if (debug_mode == DEBUG_GTAO) {
        float ao = textureLod(sampler2D(gtao_tex, linear_sampler), screen_uv, 0.0).a;
        o_color = vec4(vec3(ao), 1.0);
        return;
    }
    if (debug_mode == DEBUG_BENT_NORMALS) {
        vec3 bn = textureLod(sampler2D(gtao_tex, linear_sampler), screen_uv, 0.0).rgb;
        o_color = vec4(bn, 1.0);
        return;
    }
    if (debug_mode == DEBUG_CONTACT_SHADOWS) {
        float cs = textureLod(sampler2D(contact_tex, linear_sampler), screen_uv, 0.0).r;
        o_color = vec4(vec3(cs), 1.0);
        return;
    }

    ivec2 px = ivec2(gl_FragCoord.xy);
    uvec4 vis = texelFetch(vis_tex, px, 0);
    bool sky = vis.x == 0u;
    vec3 p;
    vec3 glow = vec3(0.0);
    Lighting lit = Lighting(vec3(0.0), vec3(0.0), vec2(0.0), 0u);
    if (sky) {
        if (fog_u.vol_flags.x == 0u) {
            discard;
        }
        vec2 sky_ndc = vec2(screen_uv.x * 2.0 - 1.0, 1.0 - screen_uv.y * 2.0);
        vec4 sh = frame.inv_clip_rel * vec4(sky_ndc.x, sky_ndc.y, 0.0, 1.0);
        float sw = (abs(sh.w) < 1e-18) ? ((sh.w < 0.0) ? -1e-18 : 1e-18) : sh.w;
        p = frame.parallel.w > 0.0 ? -frame.parallel.xyz : normalize(sh.xyz / sw);
    } else {
        if (debug_mode == DEBUG_GEOMETRY_CLUSTERS) {
            o_color = cluster_debug(vis.x & 0x7FFFFFFFu, unpack_oct_normal(vis.y));
            return;
        }
        Surface receiver = visible_surface(px,gl_FragCoord.xy,vis);
        p = receiver.p;
        glow = receiver.glow.rgb;
#ifdef VELA_SSR
        lit = shade_reflection(receiver);
#else
        lit = shade(receiver,vec4(0.0));
#endif
    }
    vec4 color = finish_surface(p, glow, gl_FragCoord.xy, lit, sky);
    o_color = vec4(resolve_color(color.rgb), 1.0);
#ifdef VELA_MIP_BLUR
    float z = sky ? 0.0 : dot(frame.view_z_row, vec4(p, 1.0));
    float t = smoothstep(0.0, 1.0, (z - frame.mip_blur.x) * frame.mip_blur.y);
    o_color.a = frame.mip_blur.w + t * frame.mip_blur.z;
#endif
}
#endif
