#version 450
// A single far-depth triangle. Only uncovered pixels see the table or sky.
layout(std140,set=0,binding=0) uniform Stage {
    mat4 inverseClip;
    vec4 eye;   // camera, globe radius or zero
    vec4 plate; // half-extent, floor height, minor division OR sun direction
} stage;
#ifdef ENTRY_table_vs
layout(location=0) out vec3 ray;
layout(location=1) out vec2 uv;
void main() {
    int id=int(gl_VertexIndex);
    uv=vec2(float((id<<1)&2),float(id&2))*2.0-1.0;
    // Reconstruct at the far plane. Subtracting the eye at the near
    // plane would quantize the star field on a planetary-scale approach.
    vec4 q=stage.inverseClip*vec4(uv,0.0,1.0);
    ray=q.xyz/q.w-stage.eye.xyz;
    gl_Position=vec4(uv,0.0,1.0);
}
#endif
#ifdef ENTRY_table_fs
layout(location=0) in vec3 ray;
layout(location=1) in vec2 uv;
layout(location=0) out vec4 color;
vec3 hash(vec3 p) {
    vec3 q=fract(p*vec3(0.1031,0.11369,0.13787));
    q+=dot(q,q.yxz+19.19);
    return fract((q.xxy+q.yzz)*q.zyx);
}
float hazeNoise(vec2 p) {
    vec2 i=floor(p);
    vec2 t=fract(p);
    t=t*t*(3.0-2.0*t);
    vec2 u=vec2(1.0,0.0);
    float north=mix(hash(vec3(i,7.0)).x,hash(vec3(i+u,7.0)).x,t.x);
    float south=mix(hash(vec3(i+u.yx,7.0)).x,hash(vec3(i+1.0,7.0)).x,t.x);
    return mix(north,south,t.y);
}
float dust(vec2 p) {
    float a=0.55;
    float sum=0.0;
    for(int k=0;k<4;++k) {
        sum+=hazeNoise(p)*a;
        p=mat2(1.74,-1.25,1.25,1.74)*p+7.5;
        a*=0.49;
    }
    return sum;
}
// Stars live in ray space. A narrow Gaussian through the centre of each
// random cell avoids polar pinching and a sliding screen-space star layer.
vec3 stars(vec3 ray,float grid,float size) {
    vec3 p=ray*grid;
    vec3 seed=hash(floor(p));
    vec3 offset=(fract(p)-0.13-0.74*seed)*(size/grid);
    float d=dot(offset,offset);
    float magnitude=fract(dot(seed,vec3(47.3,29.8,97.5)));
    float point=exp(-d)+0.031*exp(-d*0.096);
    return mix(vec3(0.44,0.68,1.0),vec3(1.0,0.75,0.42),seed.x)*point*magnitude*magnitude;
}
vec3 night(vec3 ray,vec2 screen) {
    vec3 sun=stage.plate.xyz;
    vec2 p=ray.xy+ray.z*vec2(0.42,-0.37);
    float drift=dust(p*6.2);
    float band=ray.y-0.47*ray.x-0.085*ray.z+0.11*(drift-0.5);
    float veil=dust(p*19.0+drift*2.0);
    float scatter=exp(-abs(band)*13.0)*veil*veil;
    vec3 c=vec3(0.00063,0.0014,0.0038)+vec3(0.001,0.0045,0.009)*drift*drift;
    c+=mix(vec3(0.006,0.040,0.075),vec3(0.055,0.023,0.021),drift)*scatter;
    c+=stars(ray,45.0,1140.0)*1.56+stars(ray,113.0,1940.0)*0.31;
    c+=stars(ray,229.0,2380.0)*(0.05+0.34*scatter);
    // Small airless satellite, lit by the same distant sun as the globe.
    vec3 moon=normalize(vec3(0.435,0.002,-1.0));
    vec3 v=(ray*dot(ray,moon)-moon)/0.024;
    float r2=dot(v,v);
    if(r2<1.0 && dot(ray,moon)>0.0) {
        vec3 n=v-ray*sqrt(1.0-r2);
        float rock=dust(n.xy*4.9+n.z*2.2);
        float crater=hazeNoise(n.xy*36.0+rock*5.3);
        vec3 ore=mix(vec3(0.076,0.070,0.085),vec3(0.59,0.45,0.32),rock*rock);
        vec3 lunar=ore*(0.60+0.90*crater)*pow(max(0.0,dot(n,sun)),1.4)+vec3(0.003,0.005,0.010);
        c=mix(c,lunar,1.0-smoothstep(0.95,1.0,r2));
    }
    // As the camera enters the dust layer, the orbital rim gives way to
    // a low apricot horizon, with long streaks on the tangent sky dome.
    float air=1.0-smoothstep(0.075,0.26,length(stage.eye.xyz)/stage.eye.w-1.0);
    if(air>0.0) {
        vec3 up=normalize(stage.eye.xyz);
        float altitude=max(dot(ray,up),0.0);
        float day=smoothstep(-0.14,0.19,dot(up,sun));
        float forward=max(0.0,dot(ray,sun));
        vec2 wind=vec2(ray.x+0.63*ray.z,altitude);
        float mist=dust(wind*vec2(6.0,31.0)+drift*0.47);
        vec3 high=mix(vec3(0.006,0.015,0.04),vec3(0.048,0.164,0.32),day);
        vec3 low=mix(vec3(0.016,0.037,0.086),vec3(1.0,0.53,0.285),day);
        vec3 sky=mix(high,low,exp(-altitude*(9.2+3.4*mist)));
        sky+=day*vec3(1.0,0.78,0.5)*(0.23*mist*mist+0.68*pow(forward,12.0));
        sky+=vec3(1.0,0.95,0.8)*(1.9*pow(forward,256.0)+3.0*smoothstep(0.99987,0.9999,forward));
        c=mix(c,sky,air*(0.26+0.74*day));
    }
    vec3 nearest=stage.eye.xyz-ray*dot(stage.eye.xyz,ray);
    float gap=max(length(nearest)/stage.eye.w-1.009,0.0);
    float solar=dot(nearest,sun)/max(0.00001,length(nearest));
    float day=smoothstep(-0.18,0.52,solar);
    vec3 gas=mix(vec3(0.017,0.068,0.138),vec3(1.0,0.37,0.093),day);
    c+=gas*(0.89*exp(-gap*67.0)+0.16*exp(-gap*18.0)+0.031*exp(-gap*4.0))*(1.0-air);
    c+=day*vec3(1.0,0.92,0.71)*exp(-gap*170.0)*(1.0-air);
    return c*(1.0-dot(screen,screen)*0.20);
}
float gridLine(vec2 p, vec2 aa, float scale) {
    vec2 delta=abs(fract(p/scale+0.5)-0.5)*scale;
    vec2 line=(1.0-smoothstep(vec2(0.0),aa,delta))*(1.0-smoothstep(vec2(0.08),vec2(0.45),aa/scale));
    return max(line.x,line.y);
}
void main() {
    vec3 dir=normalize(ray);
    if(stage.eye.w>0.0) {
        color=vec4(night(dir,uv),1.0);
        return;
    }
    float d=(stage.plate.z-stage.eye.y)/min(-0.001,dir.y);
    vec2 p=stage.eye.xz+dir.xz*d;
    vec2 aa=max(fwidth(p),vec2(0.00001));
    vec2 box=abs(p)-stage.plate.xy;
    float edge=max(box.x,box.y);
    float fuzz=max(aa.x,aa.y);
    float shadow=exp(-max(edge,0.0)*29.0);
    float lobe=exp(-3.8*length((uv-vec2(-0.55,0.84))*vec2(0.73,1.0)));
    vec3 haze=vec3(0.008,0.015,0.027)+vec3(0.049,0.112,0.145)*lobe;
    float spec=exp(-4.8*length((p-vec2(-0.33,-0.40))*vec2(1.0,0.69)));
    vec3 table=vec3(0.012,0.021,0.030)+vec3(0.035,0.06,0.074)*spec;
    vec3 cyan=vec3(0.25,0.59,0.67);
    float mm=0.1*stage.plate.w;
    float lines=gridLine(p,aa,stage.plate.w*5.0);
    float major=gridLine(p,aa,stage.plate.w*10.0);
    table+=cyan*(0.029*lines+0.041*major);
    table*=1.0-0.92*shadow;
    // A lit bevel, then a black anodized rule engraved every centimetre.
    vec3 rim=vec3(0.021,0.040,0.054)*(0.75+0.6*spec);
    rim+=cyan*(0.18+0.4*spec)*(1.0-smoothstep(0.0,fuzz,abs(edge-1.8*mm)));
    rim+=vec3(0.17,0.23,0.26)*(1.0-smoothstep(0.0,fuzz,abs(edge-15.0*mm)));
    vec2 along=box.x>box.y?vec2(p.y,aa.y):vec2(p.x,aa.x);
    float tick=abs(fract(along.x/stage.plate.w+0.5)-0.5)*stage.plate.w;
    float big=abs(fract(along.x/(5.0*stage.plate.w)+0.5)-0.5)*5.0*stage.plate.w;
    float ink=1.0-smoothstep(0.0,along.y,tick);
    float len=big<2.0*mm?11.0:7.0;
    rim+=cyan*0.89*ink*smoothstep(3.0,4.0,edge/mm)*(1.0-smoothstep(len,len+1.0,edge/mm));
    table=mix(rim,table,smoothstep(16.0*mm,16.0*mm+fuzz,edge));
    vec3 rgb=mix(table,haze,smoothstep(0.86,2.9,d));
    color=vec4(rgb*(1.0-0.26*dot(uv,uv)),1.0);
}
#endif
