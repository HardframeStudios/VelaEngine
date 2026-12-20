#version 450
#include "frame.glsl"
struct Lens {
    mat4 local;
    vec4 rect;
    vec4 surface;
    vec4 extinction;
#ifdef VELA_SCATTER
    vec4 scatter;
#endif
#ifdef VELA_FILM
    vec4 film;
#endif
};
layout(std430,set=0,binding=1) readonly buffer Lenses { Lens lenses[]; };
layout(set=0,binding=2) uniform texture2D panorama;
layout(set=0,binding=3) uniform sampler linear_sampler;
layout(set=0,binding=4) uniform texture2D scene_tex;

vec3 environment(vec3 d) {
    if (frame.sun.w > 0.0) {
        vec2 uv = vec2(atan(d.x,-d.z)*0.159154943+0.5,acos(clamp(d.y,-1.0,1.0))*0.318309886);
        return textureLod(sampler2D(panorama,linear_sampler),uv,0.0).rgb*frame.sun.w;
    }
    return mix(frame.ground.xyz,frame.sky.xyz,d.y*0.5+0.5);
}
#ifdef ENTRY_sky_vs
void main(){
    gl_Position = vec4(vec2((gl_VertexIndex<<1)&2,gl_VertexIndex&2)*2.0-1.0,0.0,1.0);
}
#endif
#ifdef ENTRY_sky_fs
layout(location=0) out vec4 color;
void main(){
    vec2 uv=gl_FragCoord.xy*frame.config.xy;
    color=vec4(environment(normalize(position_at(uv,0.5)-position_at(uv,1.0))),1.0);
}
#endif
#ifdef ENTRY_lens_vs
layout(location=0) flat out uint index;
void main(){
    index=uint(gl_InstanceIndex);
    vec4 r=lenses[index].rect;
    gl_Position=vec4(mix(r.xy,r.zw,vec2(gl_VertexIndex&1,gl_VertexIndex>>1)),0.0,1.0);
}
#endif
#if defined(ENTRY_lens_fs) || defined(ENTRY_lens_motion_fs)
#ifdef ENTRY_lens_motion_fs
layout(location=1) out uvec2 visibility;
#endif
layout(location=0) flat in uint index;
layout(location=0) out vec4 color;

// Unpolarized dielectric reflectance. Pass the cosines on either side.
float fresnel(float a,float b,float n) {
    float s=(a-n*b)/max(a+n*b,1e-6);
    float p=(n*a-b)/max(n*a+b,1e-6);
    return 0.5*(s*s+p*p);
}
#ifdef VELA_FILM
vec3 airy(float a,float b,vec3 phase){
    vec3 cross_term=2.0*a*b*phase;
    return (a*a+b*b+cross_term)/(1.0+a*a*b*b+cross_term);
}
vec3 coating(float a,float b,float n,vec2 film){
    float m=film.x;
    float c=sqrt(max(1.0-(1.0-a*a)/(m*m),1e-8));
    vec3 phase=cos(12.5663706*m*c*film.y/vec3(650.0,530.0,460.0));
    return 0.5*(airy((a-m*c)/(a+m*c),(m*c-n*b)/(m*c+n*b),phase)
              + airy((m*a-c)/(m*a+c),(n*c-m*b)/(n*c+m*b),phase));
}
#endif
vec3 behind(vec3 p,vec3 d,float rough){
    vec4 q=frame.clip*vec4(p+frame.config.z*d,1.0);
    if (q.w<=0.0) {return environment(d);}
    vec2 uv=q.xy/q.w*vec2(0.5,-0.5)+0.5;
    vec2 edge=min(uv,1.0-uv);
    float blend=smoothstep(0.0,0.055,min(edge.x,edge.y));
    if(blend==0.0){return environment(d);}
    vec3 c=textureLod(sampler2D(scene_tex,linear_sampler),uv,0.0).rgb;
#ifdef VELA_ROUGH_TRANSMISSION
    if(rough>0.0){
        float radius=rough*rough*0.037;
        if(frame.energy.w>0.5){
            // Shared HDR blur-mip pyramid: 5-tap prefiltered cone instead of 13 full-res taps.
            float cone_px=radius/max(frame.config.y,1e-6);
            float lod=clamp(log2(max(cone_px,1.0)),0.0,frame.energy.w);
            float sample_lod=max(lod-1.0,0.0);
            vec2 aspect=vec2(frame.config.x/frame.config.y,1.0);
            vec2 off=vec2(radius*0.65,0.0);
            c=textureLod(sampler2D(scene_tex,linear_sampler),uv,lod).rgb;
            for(int i=1;i<=4;++i){
                off=mat2(-0.73737,0.67549,-0.67549,-0.73737)*off;
                vec2 tap=clamp(uv+off*aspect,0.0,1.0);
                c+=textureLod(sampler2D(scene_tex,linear_sampler),tap,sample_lod).rgb;
            }
            c*=0.2;
        } else {
            // Single-mip fallback: equal-area golden-angle samples on the transmission cone.
            vec2 offset=vec2(radius,0.0);
            for(int i=1;i<=12;++i){
                offset=mat2(-0.73737,0.67549,-0.67549,-0.73737)*offset;
                vec2 tap=clamp(uv+offset*sqrt(float(i))*vec2(frame.config.x/frame.config.y,1.0),0.0,1.0);
                c+=textureLod(sampler2D(scene_tex,linear_sampler),tap,0.0).rgb;
            }
            c/=13.0;
        }
    }
#endif
    if(blend==1.0){return c;}
    return mix(environment(d),c,blend);
}
vec3 transport(Lens l,vec3 p,vec3 x,vec3 ray,float n,bool inside,float initial){
    mat3 local=mat3(l.local);
    vec3 normal=normalize(transpose(local)*x);
    float rough=l.surface.z;
    vec3 d=ray;
    vec3 entry=vec3(0.0);
    vec3 reflected=vec3(0.0);
    float length_in=initial;
    if(!inside){
        d=refract(ray,normal,1.0/n);
        float a=clamp(-dot(ray,normal),0.0,1.0);
        float b=clamp(-dot(d,normal),0.0,1.0);
        entry=vec3(fresnel(a,b,n));
#ifdef VELA_FILM
        if(l.film.y>0.0){entry=coating(a,b,n,l.film.xy);}
#endif
        vec3 r=reflect(ray,normal);
        float width=0.0015+rough*rough*0.16;
        reflected=environment(r)+frame.energy.rgb*exp((dot(r,frame.sun.xyz)-1.0)/width)*0.05/width;
    }
    vec3 incoming=vec3(0.0);
    // Trace the exit analytically, preserving world-space distance through scale.
    // An internal ray above the critical angle continues to the next boundary.
    for(int bounce=0;bounce<4;++bounce){
        if(!inside || bounce>0){
            vec3 v=local*d;
            float t=max(-2.0*dot(x,v)/dot(v,v),0.0);
            length_in+=t;
            p+=d*t;
            x+=v*t;
            normal=normalize(transpose(local)*x);
        }
        vec3 out_ray=refract(d,-normal,n);
        if(dot(out_ray,out_ray)>0.0){
            float f=fresnel(max(dot(out_ray,normal),0.0),max(dot(d,normal),0.0),n);
            // A rough interface between index-matched media does not blur.
            float cone=rough*sqrt(clamp(2.0*(n-1.0),0.0,1.0));
            incoming=behind(p,out_ray,cone)*(1.0-f);
            break;
        }
        d=reflect(d,normal);
    }
    vec3 tr=exp(-length_in*l.extinction.rgb);
    vec3 volume=tr*incoming;
#ifdef VELA_SCATTER
    float g=l.scatter.w;
    float k=max(1.0+g*g-2.0*g*dot(d,frame.sun.xyz),0.0001);
    float phase=(1.0-g*g)/(12.5663706*k*sqrt(k));
    volume+=(1.0-tr)*l.scatter.rgb/max(l.extinction.rgb,vec3(1e-6))*(frame.sky.rgb+frame.energy.rgb*phase);
#endif
    return entry*reflected+(1.0-entry)*l.surface.y*volume;
}
void main(){
    Lens l=lenses[index];
    vec2 uv=gl_FragCoord.xy*frame.config.xy;
    vec3 origin=position_at(uv,1.0);
    vec3 ray=normalize(position_at(uv,0.5)-origin);
    vec3 x=(l.local*vec4(origin,1.0)).xyz;
    vec3 v=mat3(l.local)*ray;
    float a=dot(v,v);
    float b=dot(x,v);
    // Measure perpendicular distance instead of subtracting two squared
    // ranges. Reconstruct the local surface point from the closest approach
    // so the normal and exit chord also retain the unit radius at distance.
    vec3 axis=cross(x,v);
    float disc=a-dot(axis,axis);
    if(disc<=0.0){discard;}
    bool inside=dot(x,x)<1.0;
    float chord=inside?sqrt(disc):-sqrt(disc);
    float t=(-b+chord)/a;
    if(t<=0.0){discard;}
    vec3 p=origin+t*ray;
    vec3 surface=(cross(v,axis)+chord*v)/a;
    vec4 hit=frame.clip*vec4(p,1.0);
    if(hit.z<=0.0){discard;}
    gl_FragDepth=hit.z/hit.w;
#ifdef ENTRY_lens_motion_fs
    // Same reverse-Z test as color and depth. Reserve a range between mesh
    // and cloud IDs; do not inherit the opaque surface's motion or contact bit.
    visibility=uvec2(0x20000001u+index,0u);
#endif
    float n=l.surface.x;
    float path=inside?t:0.0;
    vec3 rgb=transport(l,p,surface,ray,n,inside,path);
#ifdef VELA_DISPERSION
    float delta=(n-1.0)*0.025*l.surface.w;
    if(delta>0.0){
        rgb.r=transport(l,p,surface,ray,n-delta,inside,path).r;
        rgb.b=transport(l,p,surface,ray,n+delta,inside,path).b;
    }
#endif
    color=vec4(rgb,1.0);
}
#endif
