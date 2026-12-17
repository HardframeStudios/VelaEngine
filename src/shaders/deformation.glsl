#version 450
#include "lod.glsl"
#ifdef ENTRY_deformation_vs
layout(std140,set=0,binding=0) uniform PrepassUniform {
    mat4 clip;
    vec4 eye;
    vec4 parallel;
} prepass;
struct Instance { vec4 a; vec4 b; vec4 c; vec4 base; vec4 glow; };
layout(std430,set=0,binding=1) readonly buffer InstancesBuf { Instance instances[]; };
layout(location=0) in vec3 in_p;
layout(location=1) in vec4 previous;
layout(location=2) in uint in_row;
layout(location=0) out vec4 delta;
layout(location=1) flat out uint id;
layout(location=2) flat out uint fade;
void main() {
    uint row = instance_row(in_row);
    fade = lod_code(in_row, 0u);
    Instance inst = instances[row];
    vec4 p4 = vec4(in_p, 1.0);
    vec3 world = vec3(dot(inst.a, p4), dot(inst.b, p4), dot(inst.c, p4));
    gl_Position = prepass.clip * vec4(world, 1.0);
    vec3 d = previous.xyz - in_p;
    delta = prepass.clip * vec4(dot(inst.a.xyz,d),dot(inst.b.xyz,d),dot(inst.c.xyz,d),0.0);
    id = row + 1u;
}
#endif
#ifdef ENTRY_deformation_fs
layout(set=0,binding=2) uniform utexture2D visibility_tex;
layout(location=0) in vec4 delta;
layout(location=1) flat in uint id;
layout(location=2) flat in uint fade;
layout(location=0) out vec4 motion;
void main() {
    uint visible = texelFetch(visibility_tex,ivec2(gl_FragCoord.xy),0).x;
    if ((visible & 0x7fffffffu) != id || !lod_visible(gl_FragCoord.xy, fade)) { discard; }
    // Perspective interpolation followed by 1/W matches the homogeneous
    // scale used by post's reconstruction from raster depth.
    motion = delta * gl_FragCoord.w;
}
#endif
