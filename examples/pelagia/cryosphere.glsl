#version 450
layout(std140,set=0,binding=0) uniform Frame { mat4 clip; vec4 eye_time; vec4 base; vec4 track; vec4 front; vec4 flashes[4]; } frame;
#ifdef ENTRY_vertex
layout(std430,set=0,binding=1) readonly buffer Vertices { vec4 points[]; };
layout(location=0) out vec3 world;
layout(location=1) out vec4 normal;
layout(location=2) out vec4 local;
vec3 turn(vec4 q,vec3 v){return v+2.0*cross(q.xyz,cross(q.xyz,v)+q.w*v);}
void main(){
    int i=int(gl_VertexIndex), count=int(frame.base.x);
    if(i<count){
        local=points[2*i];
        world=local.xyz;
        normal=points[2*i+1];
        if(frame.track.w>0.0){
            int pose=int(frame.track.w)+2*int(normal.w);
            vec4 spin=points[pose+1];
            world=turn(spin,world)+points[pose].xyz;
            normal=vec4(turn(spin,normal.xyz),0.0);
        }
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
            float seed=state.x;
            d.x+=d.z*(0.36+0.26*cos(seed));
            d.y*=0.28+0.54*sin(seed)*sin(seed);
            d.z*=0.83+0.91*state.z;
            d*=1.0+0.21*sin(dot(d,vec3(5,4,7))+seed);
            float a=seed+state.y;
            d.xz=mat2(cos(a),sin(a),-sin(a),cos(a))*d.xz;
            a=seed*0.61+0.44*state.y;
            d.xy=mat2(cos(a),sin(a),-sin(a),cos(a))*d.xy;
            normal=vec4(normalize(d),0.0);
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
    vec3 facet=normalize(cross(dFdx(world),dFdy(world)));
    if(dot(facet,v)<0.0) facet=-facet;
    if(local.w>0.5 || local.w< -0.75) n=facet;
    float fold=noise3(p*1.95+0.12*t);
    float grain=noise3(p*7.8+fold*1.9);
    float speck=noise3(p*36.0+grain*2.6);
    float micro=noise3(p*91.0);
    float ridges=abs(0.49-grain*0.69-fold*0.31);
    float crack=exp(-ridges*72.0);
    vec3 ripple=sin(p*22.0+4.0*grain+sin(p.yzx*13.0+t)+t*1.42);
    vec3 fine=vec3(speck-0.5,micro-0.5,grain-0.5);
    n=normalize(n+(ripple*0.092+fine*0.57)*(local.w>0.5 ? 0.075 : 1.0));
    vec3 sun=normalize(vec3(-0.23,0.94,-0.11));
    float facing=clamp(dot(n,v),0.0,1.0);
    float rim=pow(1.0-facing,3.4);
    vec3 r=reflect(-v,n);
    float path=0.6+5.8*facing;
    vec3 trans=exp(-path*vec3(0.71,0.32,0.173));
    float scatter=smoothstep(-2.1,3.8,world.y+fold*1.3-0.4);
    float key=max(dot(n,sun)*0.71+0.29,0.0);
    vec3 deep=vec3(0.003,0.016,0.084);
    vec3 body=deep+trans*vec3(0.23,0.62,0.87)*(key+0.11);
    vec3 frost=mix(vec3(0.09,0.18,0.45),vec3(0.61,0.81,0.99),scatter);
    float density=clamp(scatter*0.51+0.64*fold-0.29+0.34*(grain-0.5),0.0,1.0);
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
    float stress=frame.base.z+frame.base.w;
    if(local.w< -0.75){
        body=vec3(0.017,0.055,0.21)*(0.4+1.6*key+grain)+glints;
        body+=vec3(0.08,0.31,0.63)*(0.25*speck+rim*0.49+crack*0.81);
        body+=vec3(0.22,0.53,1.0)*stress*(0.2+crack+grain);
    }else if(local.w<0.5){
        if(frame.front.w>0.0){
            vec3 entry=frame.track.xyz;
            vec3 front=frame.front.xyz;
            float penetration=distance(front,entry);
            float path=distance(world,entry);
            float wave=smoothstep(path-0.7,path+0.6,0.74+penetration*1.95);
            vec3 beam=(front-world)-v*dot(front-world,v);
            float core=exp(-dot(beam,beam)*1.4);
            float ridge=abs(noise3(p*0.64+grain*0.17)-0.51);
            float veins=exp(-ridge*59.0)+0.35*exp(-ridge*11.0)+0.57*crack;
            body+=vec3(0.12,0.21,1.0)*(0.25+stress*2.4)*veins*wave;
            body+=vec3(0.35,0.66,1.0)*(2.7*core+3.4*exp(-path*2.5));
        }
        body+=vec3(0.22,0.47,1.0)*frame.base.z*(0.27+3.0*crack);
        body+=glints*(0.32+0.6*grain);
    }
    if(local.w>2.5){
        vec3 paint=mix(vec3(0.32,0.39,0.47),vec3(0.066,0.079,0.094),step(0.5,normal.w));
        if(abs(p.z+0.39)<0.055 || p.z<-0.93) paint=vec3(0.93,0.15,0.02);
        if(p.z<-1.07) paint=vec3(2.4,0.67,0.14);
        body=paint*(0.25+key*1.31)+glints;
    }else if(local.w>1.5){
        body=mix(vec3(0.022,0.016,0.021),vec3(0.34,0.25,0.18),grain*speck)*(0.31+1.4*key);
        body+=0.09*glints+rim*vec3(0.086,0.13,0.23);
    }else if(local.w>0.5){
        body=vec3(0.05,0.16,0.29)*(0.55+key)+vec3(0.69,0.87,0.99)*(key*key+0.43*rim+0.28*crack)+glints;
    }
    for(int i=0;i<4;i++){
        vec4 f=frame.flashes[i];
        vec3 delta=f.xyz-world;
        float d2=dot(delta,delta)+0.12;
        float diffuse=0.21+max(dot(n,delta*inversesqrt(d2)),0.0);
        body+=vec3(1.0,0.37,0.095)*f.w*diffuse*4.5/d2;
    }
    color=vec4(body,1.0);
}
#endif
