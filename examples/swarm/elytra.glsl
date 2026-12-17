#version 450
layout(std140,set=0,binding=0) uniform Camera {
    vec4 east;   // radius in pixels
    vec4 north;  // simulation time
    vec4 front;  // beetle half length in pixels
    vec4 screen; // size, center
} frame;

#ifdef ENTRY_planet_vs
void main(){
    gl_Position=vec4(vec2(gl_VertexIndex&1,gl_VertexIndex>>1)*2.0-1.0,0.0,1.0);
}
#endif
#ifdef ENTRY_planet_fs
layout(location=0) out vec4 color;
float hash(vec3 p){
    vec3 q=fract(p*vec3(0.1031,0.1030,0.0973));
    q+=dot(q,q.yzx+33.33);
    return fract((q.x+q.y)*q.z);
}
float noise3(vec3 p){
    vec3 i=floor(p),f=fract(p);
    f=f*f*(3.0-2.0*f);
    vec3 o=vec3(0.0,1.0,0.0);
    return mix(mix(mix(hash(i),hash(i+o.yxx),f.x),mix(hash(i+o.xyx),hash(i+o.yyx),f.x),f.y),
               mix(mix(hash(i+o.xxy),hash(i+o.yxy),f.x),mix(hash(i+o.xyy),hash(i+o.yyy),f.x),f.y),f.z);
}
float dust(vec3 p){
    float f=0.0;
    float a=0.53;
    for(int i=0;i<5;i++){
        f+=noise3(p)*a;
        p=p.zxy*2.09+vec3(3.2,7.1,12.9);
        a*=0.49;
    }
    return f;
}
vec3 stars(vec2 px,float size){
    vec2 q=px/size;
    vec3 cell=vec3(floor(q),size);
    float power=hash(cell);
    vec2 d=(fract(q)-0.1-0.8*vec2(hash(cell+7.0),hash(cell+31.0)))*size;
    float r=dot(d,d);
    float glow=exp(-r*1.6)+0.09*exp(-r*0.12);
    return mix(vec3(0.4,0.72,1.0),vec3(1.0,0.61,0.25),hash(cell+12.0))*glow*pow(power,18.0)*1.9;
}
void main(){
    vec2 px=gl_FragCoord.xy;
    vec2 uv=(px-frame.screen.zw)*vec2(1.0,-1.0)/frame.east.w;
    float r=length(uv);
    vec3 sun=normalize(vec3(-0.84,0.62,0.31));
    float sunrise=clamp(0.48+0.52*dot(uv,sun.xy)/max(r,0.01),0.0,1.0);
    vec3 air=mix(vec3(0.08,0.22,0.85),vec3(0.16,0.92,1.0),sunrise);
    if(r>=1.0){
        float gap=r-1.0;
        float nebula=dust(vec3(uv*2.4,4.0));
        float belt=exp(-abs(uv.y-uv.x*0.46+nebula*0.74-0.21)*3.2)*nebula*nebula;
        vec3 sky=vec3(0.0014,0.002,0.008)+belt*mix(vec3(0.023,0.07,0.17),vec3(0.21,0.036,0.16),nebula);
        sky+=stars(px,13.0)*0.48+stars(px,39.0);
        sky+=air*(0.18+sunrise*1.4)*(0.68*exp(-gap*120.0)+0.14*exp(-gap*25.0)+0.032*exp(-gap*6.0));
        color=vec4(sky,1.0);
        return;
    }
    float z=sqrt(max(0.0,1.0-r*r));
    vec3 n=vec3(uv,z);
    vec3 p=frame.east.xyz*uv.x+frame.north.xyz*uv.y+frame.front.xyz*z;
    // Mineral folds, eroded basin boundaries and thin phosphorescent veins.
    float folds=cos(9.0*p.y+sin(8.0*p.z)*2.0+sin(12.0*p.x));
    float base=dust(3.6*p+vec3(0.0,folds*0.27,0.0));
    float grain=dust(p*43.0+base*3.4);
    float fine=dust(p*450.0);
    float height=base+0.20*(grain-0.5)+0.12*folds;
    float land=smoothstep(0.425,0.465,height);
    float reef=exp(-abs(height-0.445)*82.0);
    float ridge=pow(max(0.0,folds),4.0);
    float vein=pow(0.5+0.5*cos(height*109.0+fine*1.8),12.0);
    float light=max(0.0,dot(n,sun));
    vec3 ocean=mix(vec3(0.002,0.007,0.029),vec3(0.012,0.12,0.15),smoothstep(0.26,0.46,height));
    vec3 rock=mix(vec3(0.025,0.048,0.081),vec3(0.18,0.24,0.24),grain*grain+0.32*ridge);
    rock=mix(rock,vec3(0.27,0.15,0.083),ridge*0.74);
    vec3 surface=mix(ocean,rock,land)*(0.24+0.86*light)*(0.44+fine)*(0.7+0.42*grain);
    surface+=vec3(0.025,0.24,0.28)*reef*(0.35+light);
    surface+=vec3(0.14,0.067,0.018)*vein*ridge*grain;
    surface+=vec3(0.6,0.88,1.0)*pow(max(0.0,dot(n,normalize(sun+vec3(0,0,1)))),30.0)*(1.0-land)*grain;
    surface+=air*(0.15+sunrise*0.86)*(0.14*pow(1.0-z,2.5)+0.78*pow(1.0-z,11.0));
    color=vec4(surface,1.0);
}
#endif

#ifdef ENTRY_beetle_vs
struct Sprite { vec4 pose; vec4 info; };
layout(std430,set=0,binding=1) readonly buffer Swarm { Sprite sprites[]; };
layout(location=0) out vec2 local;
layout(location=1) flat out vec4 data;
void main(){
    Sprite s=sprites[gl_InstanceIndex];
    data=s.info;
    vec2 corner=vec2(gl_VertexIndex&1,gl_VertexIndex>>1)*2.0-1.0;
    float len=frame.front.w;
    local=corner*1.52;
    float scale=len*(data.x>1.5?1.27:1.0);
    if(data.x>3.5){scale=clamp(frame.east.w*0.038,10.0,74.0);}
    vec2 dir=s.pose.zw;
    vec2 xy=s.pose.xy+(vec2(dir.y,-dir.x)*local.x+dir*local.y)*scale;
    vec2 pixel=frame.screen.zw+xy*vec2(1,-1);
    gl_Position=vec4(pixel/frame.screen.xy*vec2(2,-2)+vec2(-1,1),0.0,1.0);
}
#endif
#ifdef ENTRY_beetle_fs
layout(location=0) in vec2 local;
layout(location=1) flat in vec4 data;
layout(location=0) out vec4 color;
float line(vec2 p,vec2 a,vec2 b){
    vec2 v=b-a;
    return length(p-a-v*clamp(dot(p-a,v)/dot(v,v),0.0,1.0));
}
void main(){
    vec2 p=local;
    float k=data.x;
    vec3 tint=k<0.5?vec3(1.0,0.44,0.028):(k<1.5?vec3(0.025,0.92,0.79):(k<2.5?vec3(1.0,0.034,0.085):vec3(0.53,0.21,1.0)));
    if(k>3.5){
        vec3 lamp=k<4.5?vec3(0.89,0.9,1.0):(k<5.5?vec3(1.0,0.54,0.08):(k<6.5?vec3(0.02,1.0,0.85):vec3(1.0,0.08,0.55)));
        float radial=length(p);
        float wave=fract(frame.north.w*0.62+data.y*0.17);
        float ring=exp(-abs(radial-0.51)*32.0)+exp(-abs(radial-wave*1.5)*25.0)*(1.0-wave);
        vec2 a=abs(p);
        float core=k<4.5?max(a.y,0.866*a.x+0.5*a.y):a.x+a.y;
        float mask=exp(-core*6.0)+smoothstep(0.25,0.29,core)*(1.0-smoothstep(0.31,0.36,core));
        color=vec4(lamp*1.42,min(1.0,mask+ring+0.16*exp(-radial*radial*2.0)));
        return;
    }
    float len=frame.front.w;
    if(len<5.0){
        // At orbital scale keep the heading and a faint bioluminescent wake.
        float d=dot(p*p,vec2(2.7,1.15));
        float core=exp(-d*1.7);
        float tail=exp(-7.0*p.x*p.x-2.5*(p.y+0.72)*(p.y+0.72));
        color=vec4(tint*(0.74+0.46*core+0.32*data.z),min(1.0,core+0.24*tail)*smoothstep(0.0,0.42,data.w));
        return;
    }
    // Magnified: alternating tripod gait, feelers, mandibles and split elytra.
    float aa=0.85/len;
    vec2 q=vec2(abs(p.x),p.y);
    float foot=2.0;
    for(int j=0;j<3;j++){
        float side=float(j)-1.0;
        float stepY=sign(p.x)*sin(data.y+float(j)*3.141593)*0.105;
        vec2 hip=vec2(0.30,side*0.31);
        vec2 knee=vec2(0.69,side*0.48+stepY);
        vec2 toe=vec2(0.86,side*0.78+stepY*1.8-0.12);
        foot=min(foot,min(line(q,hip,knee)-0.047,line(q,knee,toe)-0.03));
    }
    foot=min(foot,line(q,vec2(0.15,0.72),vec2(0.51,1.12+sin(data.y)*0.058))-0.025);
    if(k>2.5){foot=min(foot,line(q,vec2(0.29,0.73),vec2(0.19,1.21))-0.068);}
    float body=length((p+vec2(0,0.31))*vec2(1.75,1.47));
    float collar=length((p-vec2(0,0.38))*vec2(2.09,3.0));
    float head=length((p-vec2(0,0.73))*vec2(3.2,4.25));
    float shell=min(body,min(collar,head));
    float rim=1.0-smoothstep(1.0-aa,1.0+aa,shell);
    float outline=1.0-smoothstep(0.0,aa,min(foot,(shell-1.13)*0.52));
    float shadow=exp(-2.0*dot((p+vec2(-0.12,0.14))*vec2(1.24,0.88),(p+vec2(-0.12,0.14))*vec2(1.24,0.88)));
    vec3 chitin=vec3(0.003,0.006,0.014)+0.21*tint*(1.0-smoothstep(0.0,aa,foot+0.029));
    vec3 lacquer=tint*(0.14+0.66*(1.0-shell*shell)+0.22*pow(shell,5.0));
    if(head<1.0){lacquer*=0.23;}
    if(body<1.0){
        lacquer*=smoothstep(0.012,0.05+aa,q.x)*(0.86+0.14*cos(53.0*q.x));
        float spot=length(q-vec2(0.32,-0.43));
        lacquer+=vec3(0.9,0.82,0.38)*data.z*(1.0-smoothstep(0.07,0.105+aa,spot));
    }
    if(abs(collar-1.0)<0.10){lacquer*=0.18;}
    lacquer+=vec3(0.74,0.89,1.0)*exp(-75.0*dot(p+vec2(0.23,0.11),p+vec2(0.23,0.11)));
    lacquer+=vec3(1.0,0.91,0.47)*(1.0-smoothstep(0.036,0.068+aa,length(q-vec2(0.196,0.76))));
    color=vec4(mix(chitin,lacquer,rim),max(0.76*shadow,outline));
}
#endif
