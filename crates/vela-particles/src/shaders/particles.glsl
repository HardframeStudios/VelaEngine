#version 450
#ifdef ENTRY_billboard_lit
// `billboard` for `alpha_lit`: the colour stays whole and the fade goes to the opacity.
#define ENTRY_billboard
#define LIT
#endif
#ifndef STAGE_FRAGMENT
layout(std140,set=0,binding=0) uniform Frame {
    mat4 clip;
    vec4 origin_dt;
    vec4 spread_life;
    vec4 wind_speed;
    vec4 color_radius;
    vec4 settings; // gravity, width/height, capacity, emitting
} frame;
#endif
#ifdef ENTRY_simulate
#include "dispatch.glsl"
layout(local_size_x=64,local_size_y=1,local_size_z=1) in;
struct Particle { vec4 pos_age; vec4 velocity_seed; };
layout(std430,set=0,binding=1) buffer Particles {Particle states[];};
float random01(uint x) {
    x ^= x >> 16u; x *= 0x7feb352du; x ^= x >> 15u; x *= 0x846ca68bu; x ^= x >> 16u;
    return float(x >> 8u) / 16777216.0;
}
void main(){
    uint i = row_thread(gl_GlobalInvocationID);
    if(i >= uint(frame.settings.z)) return;
    Particle p = states[i];
    float dt = frame.origin_dt.w;
    float life = frame.spread_life.w;
    bool fresh = p.velocity_seed.w == 0.0;
    if(!fresh && dt == 0.0) return;
    float age = (fresh ? random01(i*13u+7u)*life : p.pos_age.w) + dt;
    if(fresh || age >= life){
        if(frame.settings.w == 0.0){
            states[i].pos_age.w = life;
            states[i].velocity_seed.w = 0.0;
            return;
        }
        // Skip whole generations in constant time and integrate only the
        // surviving particle. The initial phase staggers even equal-life ticks.
        float cycles = floor(age/life);
        dt = max(age-cycles*life,0.0);
        float generation = mod((fresh ? 0.0 : p.velocity_seed.w-1.0)+cycles,65535.0);
        uint seed = i * 13u + uint(generation) * 7919u;
        vec3 r = 2.0 * vec3(random01(seed+1u),random01(seed+2u),random01(seed+3u))-1.0;
        p.pos_age = vec4(frame.origin_dt.xyz + frame.spread_life.xyz*r, 0.0);
        vec3 v = vec3(random01(seed+4u),random01(seed+5u),random01(seed+6u))*2.0-1.0;
        p.velocity_seed = vec4(frame.wind_speed.xyz + v*frame.wind_speed.w, 1.0+generation);
    }
    p.pos_age.xyz += p.velocity_seed.xyz*dt;
    p.pos_age.y += 0.5*frame.settings.x*dt*dt;
    p.velocity_seed.y += frame.settings.x*dt;
    p.pos_age.w += dt;
    states[i] = p;
}
#endif
#ifdef ENTRY_billboard
layout(location=0) in vec4 pos_age;
layout(location=0) out vec2 uv;
#ifdef LIT
layout(location=1) flat out vec4 tint;
#else
layout(location=1) out vec3 tint;
#endif
void main(){
    vec2 corner = vec2(float(gl_VertexIndex & 1),float((gl_VertexIndex >> 1) & 1))*2.0-1.0;
    float age = clamp(pos_age.w/frame.spread_life.w,0.0,1.0);
    float fade = (1.0-age)*smoothstep(0.0,0.06,age);
    gl_Position = frame.clip*vec4(pos_age.xyz,1.0);
    // Nothing to see at the birth and after the death: no area, no fragments.
    float size = fade > 0.0 ? 0.5+fade : 0.0;
    gl_Position.xy += corner*vec2(1.0/frame.settings.y,1.0)*frame.color_radius.w*size;
#ifdef LIT
    tint = vec4(frame.color_radius.rgb, fade);
#else
    tint = frame.color_radius.rgb*fade;
#endif
    uv = corner;
}
#endif
#ifdef ENTRY_spark
layout(location=0) in vec2 uv;
layout(location=1) in vec3 tint;
layout(location=0) out vec4 color;
void main(){
    float r2 = dot(uv,uv);
    color = vec4(tint*(exp(-32.0*r2)+0.09*exp(-4.0*r2)),0.0);
}
#endif

#ifdef ENTRY_alpha_lit
layout(location=0) in vec2 uv;
layout(location=1) flat in vec4 tint;
layout(location=0) out vec4 color;
void main(){
    float r2 = dot(uv, uv);
    if (r2 >= 1.0) discard;
    float z = sqrt(max(1.0 - r2, 0.0));
    vec3 n = normalize(vec3(uv.x, -uv.y, z));
    vec3 l = normalize(vec3(0.35, 0.78, 0.52));
    vec3 h = normalize(l + vec3(0.0, 0.0, 1.0));
    float diff = max(dot(n, l), 0.0);
    float spec = pow(max(dot(n, h), 0.0), 48.0) * 0.65;
    float edge = 1.0 - smoothstep(0.68, 1.0, r2);
    vec3 lit = tint.rgb * (0.28 + 0.72 * diff) + vec3(spec);
    color = vec4(lit, edge * tint.a);
}
#endif
