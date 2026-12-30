#version 450
layout(std140,set=0,binding=0) uniform Frame {vec4 projection; vec4 light_spacing; vec4 absorption_ior;} frame;
#ifdef ENTRY_vertex
struct Kernel {vec4 center; vec4 a; vec4 b; vec4 c;};
layout(std430,set=0,binding=1) readonly buffer Kernels {Kernel drops[];};
layout(location=0) out vec2 ray;
layout(location=1) flat out vec3 origin;
layout(location=2) flat out vec4 inv_x;
layout(location=3) flat out vec3 inv_y;
layout(location=4) flat out vec3 inv_z;
void main(){
    Kernel k=drops[gl_InstanceIndex];
    int i=int(gl_VertexIndex);
    int j=i<3?i:5-i;
    vec2 uv=vec2(float(j&1),float(j>>1))*2.0-1.0;
    if(i>=3) uv=-uv;
    origin=k.center.xyz;
    inv_x=k.a; inv_y=k.b.xyz; inv_z=k.c.xyz;
    float z=max(-origin.z,0.0001);
    vec2 axis=origin.xy/z;
    // Conservative projection of an axis-aligned bounding box.
    ray=axis+uv*(1.0+abs(axis))*k.center.w/max(z-k.center.w,0.0001);
    gl_Position=vec4(ray*frame.projection.xy,0.5,1.0);
    // Behind the eye or beside the frustum. A quad next to the eye plane covers the screen,
    // so test the box. A sphere of its half size cuts the ends off a kernel that lies askew.
    vec2 edge=1.0/abs(frame.projection.xy);
    bvec2 beside=greaterThan(abs(origin.xy)+origin.z*edge,k.center.w*(1.0+edge));
    if(origin.z>k.center.w||any(beside)) gl_Position=vec4(2.0,2.0,0.5,1.0);
}
#endif
#ifdef ENTRY_fragment
layout(location=0) in vec2 ray;
layout(location=1) flat in vec3 origin;
layout(location=2) flat in vec4 inv_x;
layout(location=3) flat in vec3 inv_y;
layout(location=4) flat in vec3 inv_z;
layout(location=0) out float nearest;
layout(location=1) out float thickness;
void main(){
    mat3 metric=mat3(inv_x.xyz,inv_y,inv_z);
    vec3 d=vec3(ray,-1.0);
    // Shift to the centre plane before solving to avoid cancellation.
    vec3 q=d*(-origin.z)-origin;
    vec3 md=metric*d;
    float scale=1.0/dot(md,d);
    float t=-dot(md,q)*scale;
    vec3 v=q+t*d;
    float h2=(1.0-dot(v,metric*v))*scale;
    if(h2<=0.0) discard;
    float h=sqrt(h2);
    nearest=t-origin.z-h;
    if(nearest<=0.0) discard;
    gl_FragDepth=frame.projection.w/nearest-frame.projection.z;
    thickness=length(d)*(2.0*h)*inv_x.w;
}
#endif
#ifdef ENTRY_screen
void main(){
    vec2 p=vec2(float((gl_VertexIndex<<1)&2),float(gl_VertexIndex&2));
    gl_Position=vec4(p*2.0-1.0,0.0,1.0);
}
#endif
#ifdef ENTRY_resolve
layout(set=0,binding=2) uniform texture2D scene;
layout(set=0,binding=3) uniform texture2D front;
layout(set=0,binding=4) uniform texture2D column;
layout(location=0) out vec4 color;
void main(){
    ivec2 pixel=ivec2(gl_FragCoord.xy);
    vec4 background=texelFetch(scene,pixel,0);
    float z=texelFetch(front,pixel,0).r;
    if(z>=65504.0){color=background;return;}
    ivec2 size=textureSize(front,0);
    vec2 focal=0.5*vec2(size)*frame.projection.xy;
    float spacing=frame.light_spacing.w;
    float stride=clamp(0.39*spacing*focal.y/z,1.0,6.0);
    float path=texelFetch(column,pixel,0).r;
    // Range-limited weighted plane fit. Do not blur across disjoint layers.
    vec2 slope=vec2(0.0), weight=vec2(0.0);
    float sum=0.0, norm=0.0;
    for(int y=-2;y<=2;y++) for(int x=-2;x<=2;x++){
        vec2 offset=round(vec2(float(x),float(y))*stride);
        ivec2 at=clamp(pixel+ivec2(offset),ivec2(0),size-1);
        float dz=texelFetch(front,at,0).r-z;
        float w=max(0.0,1.0-abs(dz)/(1.75*spacing))/(1.0+0.16*float(x*x+y*y));
        float depth=texelFetch(column,at,0).r;
        slope+=w*offset*(dz+0.16*(path-depth));
        weight+=w*offset*offset;
        sum+=w*depth; norm+=w;
    }
    path=mix(path,sum/max(norm,0.001),0.68);
    vec2 uv=(gl_FragCoord.xy-0.5*vec2(size))/focal;
    vec3 v=normalize(vec3(-uv.x,uv.y,1.0));
    vec2 g=slope/max(weight,vec2(0.001))*focal/z;
    vec3 n=normalize(vec3(g.x,-g.y,1.0+dot(g,uv)));
    vec3 r=reflect(-v,n);
    float eta=1.0/frame.absorption_ior.w;
    vec3 transmitted=refract(-v,n,eta);
    vec2 bend=(transmitted.xy+v.xy)*vec2(1.0,-1.0)*focal*min(2.2,path*3.7)/z;
    ivec2 sampleAt=clamp(pixel+ivec2(round(bend)),ivec2(0),size-1);
    vec3 behind=texelFetch(scene,sampleAt,0).rgb;
    vec3 trans=exp(-frame.absorption_ior.rgb*path);
    float facing=clamp(dot(n,v),0.0,1.0);
    float f0=(1.0-eta)/(1.0+eta);
    float fresnel=mix(f0*f0,1.0,pow(1.0-facing,5.0));
    vec3 sun=frame.light_spacing.xyz;
    float key=max(0.0,dot(n,sun));
    float gleam=max(0.0,dot(r,sun));
    float band=exp(-abs(r.y-0.46)*13.0);
    vec3 sky=vec3(0.17,0.45,0.85)*(0.5+0.5*r.y)+vec3(1.5,2.2,2.8)*band;
    vec3 light=vec3(0.72,0.91,1.0)*(1.4*pow(gleam,22.0)+6.0*pow(gleam,123.0));
    vec3 water=behind*trans+vec3(0.03,0.52,0.79)*(0.09+0.65*key)*(1.0-exp(-path*3.6));
    water=mix(water,sky,fresnel)+light+vec3(0.08,0.28,0.41)*(band+0.45*pow(1.0-facing,2.0));
    color=vec4(mix(background.rgb,water,smoothstep(0.0,0.24*spacing,path)),1.0);
}
#endif
