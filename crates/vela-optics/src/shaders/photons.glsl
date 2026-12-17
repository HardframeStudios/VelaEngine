#version 450
#include "frame.glsl"
struct Photon { vec4 center; vec4 flux; };
layout(std430,set=0,binding=1) readonly buffer Photons { Photon photons[]; };
layout(set=0,binding=2) uniform texture2D depth_tex;
#ifdef ENTRY_photon_vs
layout(location=0) out vec2 xy;
layout(location=1) flat out vec3 flux;
void main(){
    Photon p=photons[gl_InstanceIndex];
    xy=vec2(gl_VertexIndex&1,gl_VertexIndex>>1)*2.0-1.0;
    flux=p.flux.w*exp(-p.center.z*p.flux.xyz)*frame.energy.xyz;
    vec2 xz=p.center.xy+xy*p.center.w;
    gl_Position=frame.clip*vec4(xz.x,frame.config.w,xz.y,1.0);
}
#endif
#ifdef ENTRY_photon_fs
layout(location=0) in vec2 xy;
layout(location=1) flat in vec3 flux;
layout(location=0) out vec4 color;
void main(){
    float z=texelFetch(depth_tex,ivec2(gl_FragCoord.xy),0).r;
    if(z<=0.0){discard;}
    vec3 p=position_at(gl_FragCoord.xy*frame.config.xy,z);
    if(abs(p.y-frame.config.w)>0.002){discard;}
    color=vec4(flux*exp(-4.0*dot(xy,xy)),0.0);
}
#endif
