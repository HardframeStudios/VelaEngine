#version 450
#include "fullscreen.glsl"
#include "frame.glsl"
#ifdef ENTRY_meter_cs
#include "meter.glsl"
#endif
#if defined(ENTRY_taa_fs) || defined(ENTRY_shutter_fs)
#include "temporal.glsl"
#ifdef ENTRY_taa_fs
void main() { o_color = temporal_resolve(v_uv); }
#else
void main() { o_color = shutter_blur(v_uv); }
#endif
#endif

#ifdef STAGE_FRAGMENT
// Bilinear diagonal taps form overlapping tent lobes. Compute texel sizes
// from the actual level so odd extents and 1px axes stay centered.
vec3 tent(vec2 uv, float radius) {
    vec2 d = radius/vec2(textureSize(source_tex,0));
    vec2 e = vec2(d.x,-d.y);
    return 0.25*(source(uv+d)+source(uv-d)+source(uv+e)+source(uv-e));
}
#ifdef ENTRY_prefilter_fs
void main() {
    float gain = metered().x * f.meter.w;
    vec3 c = max(tent(v_uv,0.66)*gain,vec3(0.0));
    float peak = max(max(c.r,c.g),c.b);
    float delta = peak-f.bloom.x;
    float knee = clamp(delta+f.bloom.y,0.0,2.0*f.bloom.y);
    float pass_value = max(delta,knee*knee/(4.0*f.bloom.y+1e-6));
    // Limit fireflies before the additive pyramid, preserving hue.
    o_color = vec4(c*(pass_value/max(peak,1e-5))/(1.0+peak/256.0),1.0);
}
#endif
#ifdef ENTRY_reduce_fs
void main() { o_color = vec4(tent(v_uv,0.85),1.0); }
#endif
#ifdef ENTRY_expand_fs
void main() { o_color = vec4(tent(v_uv,0.5)*f.bloom.w,0.0); }
#endif
#ifdef ENTRY_composite_fs
#include "composite.glsl"
#endif
#endif
