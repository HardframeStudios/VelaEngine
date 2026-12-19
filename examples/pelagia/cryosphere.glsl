#version 450
layout(std140,set=0,binding=0) uniform Frame { mat4 clip; vec4 eye_time; vec4 base; } frame;
#ifdef ENTRY_vertex
layout(std430,set=0,binding=1) readonly buffer Vertices { vec4 points[]; };
layout(location=0) out vec3 world;
layout(location=1) out vec4 normal;
layout(location=2) out vec4 local;
void main(){
    int i=int(gl_VertexIndex), count=int(frame.base.x);
    if(i<count){
        local=points[2*i];
        world=local.xyz;
        normal=points[2*i+1];
    }else if(i>=int(frame.base.y)-count){
        int j=int(frame.base.z)+2*(i+count-int(frame.base.y));
        local=points[j];
        world=local.xyz;
        normal=points[j+1];
    }else{
        local=points[count+i];
        vec4 body=points[int(frame.base.y)+gl_InstanceIndex];
        float seed=float(gl_InstanceIndex)*2.399963;
        float a=seed+frame.eye_time.w*0.39;
        float c=cos(a),s=sin(a);
        vec3 d=local.xyz;
        if(local.w<1.5){
            d.y*=0.73+0.21*cos(seed);
            d.x+=d.y*0.35;
            d*=1.0+0.18*sin(dot(d,vec3(3,7,4))+seed);
            d.xz=mat2(c,s,-s,c)*d.xz;
        }
        normal=vec4(normalize(d),0.0);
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
float hash(vec3 p){
    p=fract(p*vec3(0.1031,0.103,0.0973));
    p+=dot(p,p.yzx+33.33);
    return fract((p.x+p.y)*p.z);
}
float noise3(vec3 p){
    vec3 i=floor(p), f=fract(p);
    f=f*f*(3.0-2.0*f);
    vec3 x=vec3(1,0,0),y=x.zxy,z=x.yzx;
    vec4 a=vec4(hash(i),hash(i+y),hash(i+z),hash(i+y+z));
    vec4 b=vec4(hash(i+x),hash(i+x+y),hash(i+x+z),hash(i+x+y+z));
    vec4 v=mix(a,b,f.x);
    return mix(mix(v.x,v.y,f.y),mix(v.z,v.w,f.y),f.z);
}
void main(){
    vec3 v=normalize(frame.eye_time.xyz-world);
    float t=frame.eye_time.w;
    vec3 p=local.xyz;
    vec3 n=normalize(normal.xyz);
    float fold=noise3(p*1.95+0.12*t);
    float grain=noise3(p*7.8+fold*1.9);
    float speck=noise3(p*36.0+grain*2.6);
    float micro=noise3(p*91.0);
    float ridges=abs(0.49-grain*0.69-fold*0.31);
    float crack=exp(-ridges*72.0);
    vec3 ripple=sin(p*22.0+4.0*grain+sin(p.yzx*13.0+t)+t*1.42);
    vec3 fine=vec3(speck-0.5,micro-0.5,grain-0.5);
    n=normalize(n+(ripple*0.092+fine*0.57)*(local.w>1.5 ? 0.065 : 1.0));
    vec3 sun=normalize(vec3(-0.23,0.94,-0.11));
    float facing=clamp(dot(n,v),0.0,1.0);
    float rim=pow(1.0-facing,3.4);
    vec3 r=reflect(-v,n);
    float path=0.6+5.8*facing;
    vec3 trans=exp(-path*vec3(0.71,0.32,0.173));
    float scatter=smoothstep(-2.1,3.8,world.y+fold*1.3-0.4);
    float key=max(dot(n,sun)*0.71+0.29,0.0);
    vec3 deep=vec3(0.006,0.027,0.086);
    vec3 body=deep+trans*vec3(0.23,0.62,0.87)*(key+0.11);
    vec3 frost=mix(vec3(0.14,0.29,0.48),vec3(0.87,0.96,1.0),scatter);
    float density=clamp(scatter*0.66+0.67*fold-0.24+0.34*(grain-0.5),0.0,1.0);
    body=mix(body,frost*(0.09+key*1.37),density);
    body*=0.63+0.36*speck+0.27*micro;
    body+=vec3(0.13,0.4,0.53)*(crack*0.47+0.18*speck)*scatter;
    float mainLight=max(dot(r,sun),0.0);
    float sideLight=max(dot(r,normalize(vec3(0.86,0.32,-0.49))),0.0);
    float strip=exp(-abs(r.y-0.53)*15.0);
    vec3 glints=vec3(0.73,0.91,1.0)*(pow(mainLight,24.0)+5.0*pow(mainLight,217.0)+0.75*pow(sideLight,63.0));
    glints+=vec3(0.18,0.45,0.72)*strip*(0.4+rim);
    body+=glints+rim*vec3(0.33,0.68,0.94)*(0.26+0.68*key);
    body+=vec3(0.53,0.9,1.0)*smoothstep(0.69,3.8,abs(normal.w));
    if(local.w>0.5) body=body*0.91+vec3(0.13,0.22,0.33)*key;
    if(local.w>1.5){
        vec3 through=refract(-v,n,0.752);
        float lens=smoothstep(0.01,0.48,through.y+0.13*grain);
        body=mix(vec3(0.006,0.038,0.086),vec3(0.15,0.78,1.0),lens);
        body+=glints*1.9+vec3(0.28,0.79,1.0)*(rim+key*0.18);
        body+=vec3(0.53,0.93,1.0)*pow(max(0.0,-r.y),8.0)*0.47;
    }
    color=vec4(body,1.0);
}
#endif
