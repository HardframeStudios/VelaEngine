#version 450
// The same passes for a frame with something transparent in it.
#ifdef ENTRY_taa_cover_fs
#define COVER
#define ENTRY_taa_fs
#endif
#ifdef ENTRY_taa_cover_velocity_fs
#define COVER
#define ENTRY_taa_velocity_fs
#endif
#include "fullscreen.glsl"
#include "frame.glsl"
#ifdef ENTRY_meter_cs
#include "meter.glsl"
#endif
#if defined(ENTRY_shutter_fs) || defined(ENTRY_shutter_edges_fs)
#define SHUTTER
#endif
#if defined(ENTRY_taa_fs) || defined(ENTRY_taa_velocity_fs) || defined(SHUTTER) || defined(ENTRY_velocity_fs)
#include "temporal.glsl"
#ifdef ENTRY_taa_velocity_fs
layout(location=1) out vec4 o_velocity;
#endif
#ifdef SHUTTER
void main() { o_color = shutter_blur(v_uv); }
#else
void main() {
    Raster r = raster_at(v_uv);
    float z = texelFetch(depth_tex,r.pixel,0).r;
#ifdef ENTRY_taa_fs
    o_color = temporal_resolve(v_uv,z,vec4(0.0),r);
#else
    vec4 prev = project_surface(v_uv,z,r);
    vec4 velocity = vec4(0.0);
    if (f.clock.w > 0.0 && prev.w > 0.0 && prev.z >= 0.0 && prev.z <= 1.001) {
        velocity = vec4(clamp(v_uv-prev.xy,vec2(-65504.0),vec2(65504.0)),prev.z,1.0);
    }
#ifdef ENTRY_taa_velocity_fs
    o_velocity = velocity;
    o_color = temporal_resolve(v_uv,z,prev,r);
#else
    o_color = velocity;
#endif
#endif
}
#endif
#endif

#ifdef STAGE_FRAGMENT
#ifdef ENTRY_prefilter_fs
void main() {
    float gain = metered().x * f.meter.w;
    // Half a texel: every source texel then weighs the same, also where an odd size is halved.
    vec3 c = max(tent(v_uv,0.5)*gain,vec3(0.0));
    float peak = max(max(c.r,c.g),c.b);
    float delta = peak-f.bloom.x;
    float knee = clamp(delta+f.bloom.y,0.0,2.0*f.bloom.y);
    float pass_value = max(delta,knee*knee/(4.0*f.bloom.y+1e-6));
    // Limit fireflies before the additive pyramid, preserving hue.
    o_color = vec4(c*(pass_value/max(peak,1e-5))/(1.0+peak/256.0),1.0);
}
#endif
#ifdef ENTRY_reduce_fs
// Overlapping 2x2 boxes (Jimenez, Next Generation Post Processing).
// A thin moving highlight should feed neighboring lobes before decimation.
void main() {
    vec2 d = 2.0/vec2(textureSize(source_tex,0));
    vec2 x = vec2(d.x,0.0);
    vec2 y = vec2(0.0,d.y);
    vec3 axes = source(v_uv+x)+source(v_uv-x)+source(v_uv+y)+source(v_uv-y);
    vec3 outer = tent(v_uv,2.0);
    vec3 inner = tent(v_uv,1.0);
    o_color = vec4(0.5*inner+0.125*(outer+source(v_uv))+0.0625*axes,1.0);
}
#endif
#ifdef ENTRY_expand_fs
void main() {
    vec3 c = tent(v_uv,0.5);
    if (f.response.z > 0.0) {
        // Scatter horizontally at *each* scale, not just on the final image.
        vec2 x = vec2(1.0/float(textureSize(source_tex,0).x),0.0);
        c = c*f.response.y + (source(v_uv+1.5*x)+source(v_uv-1.5*x))*f.response.z
                           + (source(v_uv+3.5*x)+source(v_uv-3.5*x))*f.response.w;
    }
    o_color = vec4(c*f.bloom.w,0.0);
}
#endif
#ifdef ENTRY_composite_fs
#include "composite.glsl"
#endif
#endif
