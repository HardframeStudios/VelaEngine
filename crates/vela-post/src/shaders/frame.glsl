// std140 mirror of FrameUniform. All UVs are top-left origin.
layout(std140, set = 0, binding = 0) uniform Frame {
    mat4 previous_from_current; // unjittered current clip -> unjittered previous clip
    vec4 size;                 // width, height, reciprocal dimensions
    vec4 clock;                // time, dt, frame index, valid history (0/1)
    vec4 temporal;             // current projection displacement in UV, feedback, clip sigma
    vec4 shutter;              // fraction of frame, max radius px, max taps, motion override
    vec4 meter;                // target grey (0 = manual), min gain, max gain, manual gain
    vec4 rates;                // brighten, darken, flare response, meter (0 off, 1 new, 2 valid)
    vec4 bloom;                // threshold, knee, strength, scatter
    vec4 response;             // filmic chroma, bloom center / inner / outer weights
    vec4 lens;                 // distortion, aberration px, sharpening, vignette
    vec4 film;                 // grain, inverse gamma, tone (0 off, 1 filmic, 2 PBR Neutral), peak white
    vec4 grade[3];             // precomposed 3x4 linear color transform
    mat4 world_from_clip;      // unjittered, for underwater surfaces
    vec4 eye;                  // camera world position and caustic intensity
    vec4 sun;                  // UV, intensity (zero when behind), ghost strength
    vec4 solar;                // RGB tint, occlusion radius in pixels
    vec4 glass;                // condensation, rain, refraction px, speed
    vec4 water;                // underwater tint, amount
    vec4 optics;               // underwater distortion px, depth reconstruction (proj zz, wz, zw)
    uvec2 motion_ids;          // inclusive visibility ID bounds, 0 disables sparse motion
    vec2 percentiles;          // low and high CDF fractions retained for exposure
    vec4 prior;                // previous jitter UV and projection zz, wz
    vec4 agx;                  // enabled (0 off, 1 on), contrast, saturation, power
    vec4 water_absorption;     // Beer-Lambert extinction rgb, offset of the caustics along x
    vec4 glass_tint;           // condensation fog-film rgb, ambient glint intensity
    vec4 grain_params;         // shadow_grain, chroma_grain, grain_model (0 filmic, 1 CMOS), offset of the caustics along z
    vec4 user_params[4];       // caller scratch parameters for custom pre-tonemap / display-transform hooks
} f;
layout(set = 0, binding = 1) uniform sampler bilinear;
layout(set = 0, binding = 2) uniform texture2D source_tex;
layout(set = 0, binding = 3) uniform texture2D depth_tex;
layout(set = 0, binding = 4) uniform texture2D aux_tex;
layout(set = 0, binding = 5) uniform texture2D meter_tex;
layout(set = 0, binding = 6) uniform texture2D velocity_tex;
layout(set = 0, binding = 7) uniform utexture2D visibility_tex;
layout(std430, set = 0, binding = 8) readonly buffer MotionBuffer { uvec4 motion_words[]; };

vec3 source(vec2 uv) {
    return textureLod(sampler2D(source_tex, bilinear), uv, 0.0).rgb;
}
// By the bits: compilers may assume that a comparison never meets NaN.
bool finite(float x) { return (floatBitsToUint(x) & 0x7FFFFFFFu) < 0x7F800000u; }
// What a half float target can hold: NaN becomes black, an overflow the largest value.
// One such pixel would otherwise reach the whole frame through the bloom pyramid.
vec3 storable(vec3 c) {
    uvec3 bits = floatBitsToUint(c) & uvec3(0x7FFFFFFFu);
    vec3 known = vec3(bits.x > 0x7F800000u ? 0.0 : c.x,
                      bits.y > 0x7F800000u ? 0.0 : c.y,
                      bits.z > 0x7F800000u ? 0.0 : c.z);
    return clamp(known,vec3(0.0),vec3(65504.0));
}
// Bilinear diagonal taps form overlapping tent lobes. Compute texel sizes
// from the actual level so odd extents and 1px axes stay centered.
vec3 tent(vec2 uv, float radius) {
    vec2 d = radius/vec2(textureSize(source_tex,0));
    vec2 e = vec2(d.x,-d.y);
    return 0.25*(source(uv+d)+source(uv-d)+source(uv+e)+source(uv-e));
}
float depth_at(vec2 uv) {
    ivec2 size = textureSize(depth_tex,0);
    ivec2 pixel = clamp(ivec2(uv * vec2(size)), ivec2(0), size - 1);
    return texelFetch(depth_tex, pixel, 0).x;
}
float luma(vec3 rgb) {
    return dot(rgb, vec3(0.2126, 0.7152, 0.0722));
}

vec2 metered() {
    if (f.rates.w == 0.0) { return vec2(1.0,0.0); }
    return texelFetch(meter_tex,ivec2(0),0).rg;
}
