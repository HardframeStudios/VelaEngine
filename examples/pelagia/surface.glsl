#version 450
layout(std140,set=0,binding=0) uniform Frame {mat4 clip;vec4 eye_time;vec4 base;vec4 center;vec4 front;vec4 flashes[4];} frame;
#ifdef ENTRY_vertex
layout(std430,set=0,binding=1) readonly buffer Vertices {vec4 points[];};
layout(location=0) out vec3 world;
layout(location=1) out vec4 normal;
layout(location=2) out vec4 local;
void main(){
    int i=int(gl_VertexIndex), count=int(frame.base.x);
    if(i<count){
        world=points[2*i].xyz;
        local=vec4(world-frame.center.xyz,0.0);
        normal=points[2*i+1];
    }else{
        vec4 shape=points[count+i];
        int j=int(frame.base.y)+2*int(gl_InstanceIndex);
        vec4 body=points[j], state=points[j+1];
        vec3 d=shape.xyz;
        local=vec4(d,state.w);
        if(state.w>2.5){
            vec3 z=state.xyz;
            vec3 x=normalize(cross(abs(z.y)>0.9 ? vec3(1,0,0) : vec3(0,1,0),z));
            d=mat3(x,cross(z,x),z)*d;
            normal=vec4(z,shape.w);
        }else{
            float stretch=1.0+0.19*sin(state.x+3.0*state.y);
            vec3 axes=vec3(stretch,inversesqrt(stretch),inversesqrt(stretch));
            normal=vec4(normalize(d/axes),body.w);
            d*=axes;
        }
        world=body.xyz+body.w*d;
    }
    gl_Position=frame.clip*vec4(world,1.0);
}
#endif
#ifdef ENTRY_fragment
layout(location=0) in vec3 world;
layout(location=1) in vec4 normal;
layout(location=2) in vec4 local;
layout(location=0) out vec4 color;
float hash(vec2 p){
    vec3 q=fract(p.xyx*vec3(0.1031,0.1030,0.0973));
    q+=dot(q,q.yzx+33.33);
    return fract((q.x+q.y)*q.z);
}
// A luminous streak in the star field serves as a reflection reference.
vec3 sky(vec3 d){
    float y=d.y-0.16*d.x+0.09*sin(d.z*4.7+d.x*1.8);
    float halo=exp(-3.7*abs(y-0.25));
    vec2 p=d.xy*54.0+7.0*d.z;
    vec2 id=floor(p);
    vec2 star=fract(p)-0.2-vec2(hash(id+2.0),hash(id+5.0))*0.6;
    float spark=exp(-dot(star,star)*72.0)*pow(hash(id),19.0);
    float strip=exp(-abs(y-0.41)*53.0)+0.16*exp(-abs(y-0.48)*110.0);
    float filament=abs(d.x+0.6*d.y+0.17*sin(d.z*5.0)+0.39);
    strip+=exp(-filament*24.0)*(0.09+0.68*pow(abs(d.y),3.0));
    float back=max(0.0,dot(d,normalize(vec3(0.67,-0.22,-0.73))));
    return vec3(0.002,0.007,0.022)+vec3(0.11,0.36,0.62)*halo+vec3(0.82,0.96,1.0)*(1.85*strip+spark+4.0*pow(back,91.0));
}
vec3 swell(vec3 p,float t){
    vec3 w=sin(p.zxy*1.72+sin(p.yzx*1.49-t*0.72)+t);
    vec3 q=sin(4.6*p.yzx+1.7*w+t*1.28);
    vec3 fine=sin(11.7*p+q*1.9-t*1.41);
    return 0.119*w+0.061*q+0.022*fine+0.007*sin(22.3*p.zxy+fine+t);
}
void main(){
    vec3 v=normalize(frame.eye_time.xyz-world);
    float t=frame.eye_time.w;
    vec3 p=local.xyz;
    vec3 n=normalize(normal.xyz);
    vec3 sun=normalize(vec3(-0.42,0.83,0.34));
    vec3 facet=normalize(cross(dFdx(world),dFdy(world)));
    if(local.w>2.5){
        vec3 paint=mix(vec3(0.32,0.39,0.47),vec3(0.066,0.079,0.094),step(0.5,normal.w));
        if(abs(p.z+0.39)<0.055 || p.z<-0.93) paint=vec3(0.93,0.15,0.02);
        if(p.z<-1.07) paint=vec3(2.4,0.67,0.14);
        color=vec4(paint*(0.25+1.31*abs(dot(facet,sun))),1.0);
        return;
    }
    bool bead=local.w>0.5;
    if(!bead) n=normalize(n+swell(p,t));
    float facing=clamp(dot(n,v),0.0,1.0);
    float fresnel=0.02037+0.97963*pow(1.0-facing,5.0);
    vec3 r=reflect(-v,n);
    vec3 ray=refract(-v,n,1.0/1.333);
    // Fit an exit ellipsoid through the current wave vertex. A second Snell
    // interface gives the inverted star field, including internal reflections.
    vec3 axes=bead?vec3(1.0):vec3(6.15,3.58,4.26)*frame.base.z;
    // The long axis is tilted by 0.26 rad in the surface generator.
    float c=cos(0.26), s=sin(0.26);
    mat3 basis=mat3(c,-s,0.0,s,c,0.0,0.0,0.0,1.0);
    vec3 u=(basis*p)/axes, d=(basis*ray)/axes;
    float path=max(0.01,-2.0*dot(u,d)/dot(d,d));
    vec3 exitPoint=p+path*ray;
    vec3 gradient=transpose(basis)*((u+path*d)/axes);
    vec3 exitNormal=normalize(gradient+(bead?vec3(0):0.26*swell(exitPoint,t)));
    vec3 outRay=refract(ray,-exitNormal,1.333);
    float cosine=dot(ray,exitNormal);
    float internal=1.0-smoothstep(0.66,0.69,cosine);
    vec3 exitLight=mix(sky(outRay),sky(reflect(ray,exitNormal))*0.85,internal);
    if(bead) path*=normal.w;
    vec3 transmission=exp(-path*vec3(0.46,0.135,0.056));
    float key=0.5+0.5*dot(n,sun);
    vec3 deep=vec3(0.001,0.037,0.119)*(0.18+key*key);
    vec3 body=mix(deep,exitLight,transmission);
    float focus=exp(-abs(cosine-0.674)*48.0);
    body+=vec3(0.025,0.48,0.57)*focus*(0.28+key);
    vec3 reflected=sky(r);
    float arc=r.y-0.66+0.17*sin(r.x*4.5+r.z);
    reflected+=vec3(0.54,0.86,1.0)*(6.1*exp(-abs(arc)*34.0)+2.3*exp(-abs(arc+0.07)*120.0));
    float shine=max(dot(r,sun),0.0);
    float side=max(dot(r,normalize(vec3(0.84,0.34,-0.45))),0.0);
    reflected+=vec3(0.81,0.95,1.0)*(18.0*pow(shine,42.0)+280.0*pow(shine,530.0)+32.0*pow(side,142.0));
    body=mix(body,reflected,fresnel)+vec3(0.11,0.55,0.76)*pow(1.0-facing,3.0);
    if(!bead){
        body+=vec3(0.43,0.86,1.0)*smoothstep(1.3,6.0,abs(normal.w));
        if(frame.front.w>0.0){
            vec3 front=frame.front.xyz-world;
            vec3 beam=front-v*dot(front,v);
            body+=vec3(0.19,0.58,1.0)*exp(-dot(beam,beam)*1.4)*2.5;
        }
    }
    for(int i=0;i<4;i++){
        vec4 f=frame.flashes[i];
        vec3 delta=f.xyz-world;
        body+=vec3(1.0,0.42,0.13)*f.w*3.0/(dot(delta,delta)+0.12);
    }
    color=vec4(body,1.0);
}
#endif
