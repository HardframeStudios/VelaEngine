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
// Tiny rosettes, dew and their shadows. Blend projections in world space
// instead of using longitude UVs, which would stretch over the polar caps.
vec3 understory(vec2 uv,vec3 soil,float damp,float detail){
    vec2 id=floor(uv);
    float seed=hash(vec3(id,15.3));
    vec2 pt=fract(uv)-0.5;
    pt+=(0.54-0.42*seed)*(vec2(hash(vec3(id,29.1)),hash(vec3(id,12.4)))-0.5);
    float r=length(pt);
    float a=atan(pt.y,pt.x+0.00001)*floor(5.0+seed*5.0)+seed*16.0+2.3*r;
    float leaf=0.5+0.5*cos(a);
    float blade=(0.083+0.278*leaf)*(0.50+0.65*seed)-r;
    float patchiness=smoothstep(0.56,0.81,seed*0.63+damp);
    float cover=smoothstep(0.0,0.026,blade)*patchiness;
    float cast=1.0-smoothstep(0.05,0.4,length(pt+vec2(-0.06,0.07)));
    soil*=1.0-0.85*patchiness*cast;
    float spine=pow(leaf,36.0);
    float shade=0.3+0.35*leaf+0.24*sin(a)-0.42*pt.x;
    vec3 herb=mix(vec3(0.01,0.18,0.12),vec3(0.31,0.42,0.035),seed*seed);
    herb=mix(herb,vec3(0.09,0.36,0.44),smoothstep(0.55,0.76,damp));
    vec3 plant=herb*shade*(0.4+1.7*r+0.26*spine);
    plant+=vec3(0.16,0.22,0.08)*exp(-abs(blade)*180.0);
    // Small whorl of copper petals inside the larger seed lamps.
    float petal=0.5+0.5*cos(a+2.7);
    float blossom=step(0.84,seed)*(1.0-smoothstep(0.035,0.05,r-0.11*petal));
    plant=mix(plant,vec3(0.91,0.13,0.046)*petal*shade+vec3(0.17,0.021,0.014),blossom);
    vec3 rgb=mix(soil,plant,max(cover,blossom*patchiness)*detail);
    float dew=length(pt+vec2(0.11,-0.05));
    rgb+=vec3(0.48,0.86,0.88)*cover*exp(-dew*dew*2200.0)*detail;
    float firefly=0.67+0.33*sin(2.8*frame.north.w+seed*62.0);
    return rgb+vec3(1.0,0.43,0.045)*(exp(-r*65.0)*5.0+0.34*exp(-r*13.0))*firefly*step(0.84,seed)*patchiness;
}
vec3 forest(vec3 p,vec3 stone,float terrain){
    float px=frame.east.w;
    float bark=dust(p*335.0);
    float fabric=dust(p*2370.0+bark*2.2);
    float pores=noise3(p*19420.0);
    float damp=0.67*bark+0.33*terrain;
    float moss=smoothstep(0.38,0.61,damp+0.22*(fabric-0.5));
    float seam=abs(bark-0.49+0.09*(fabric-0.5));
    float h=0.62*bark+0.31*fabric-0.15*exp(-seam*91.0)
        +smoothstep(29000.0,107000.0,px)*pores*0.026;
    // Screen differences reconstruct a bevel normal from the micro-height.
    vec3 n=normalize(vec3(-dFdx(h),dFdy(h),480.0/px));
    vec3 light=normalize(vec3(-0.64,0.71,0.55));
    float lit=max(0.0,dot(n,light));
    vec3 earth=mix(vec3(0.013,0.007,0.017),vec3(0.23,0.116,0.061),fabric);
    vec3 jade=mix(vec3(0.004,0.023,0.026),vec3(0.093,0.29,0.155),fabric*fabric);
    vec3 c=mix(earth,jade,moss);
    c=mix(c,stone,0.20)*(0.20+1.24*lit)*(0.36+0.99*pores);
    c*=0.54+0.46*smoothstep(0.004,0.032,seam);
    float spec=pow(max(0.0,dot(n,normalize(light+vec3(0,0,1)))),26.0);
    c+=vec3(0.17,0.33,0.39)*spec*pow(moss,3.0);
    float d=smoothstep(15000.0,55000.0,px);
    vec3 w=pow(abs(p),vec3(7.0));
    w/=dot(w,vec3(1.0));
    vec3 u=p*490.0;
    vec3 plants=w.x*understory(u.yz,c,bark,d)+w.y*understory(u.zx,c,bark,d)+w.z*understory(u.xy,c,bark,d);
    return mix(c,plants,smoothstep(6700.0,21000.0,px));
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
    float biome=smoothstep(0.42,0.56,base+0.21*grain);
    surface=mix(surface,surface*vec3(0.54,1.29,0.71),biome*land);
    surface+=vec3(0.013,0.12,0.18)*ridge*reef;
    if(frame.east.w<5400.0){
        vec3 vapor=p+0.018*sin(p.zxy*8.0)+vec3(frame.north.w*0.006,0,0);
        float vaporLayer=dust(vapor*vec3(5.0,13.0,6.0));
        float cloud=smoothstep(0.55,0.76,vaporLayer+grain*0.06);
        surface=mix(surface,vec3(0.54,0.73,0.91)*(0.12+light),cloud*0.63*(1.0-smoothstep(780.0,5400.0,frame.east.w)));
    }
    if(frame.east.w>2400.0){
        surface=mix(surface,forest(p,surface,grain),smoothstep(2400.0,13900.0,frame.east.w));
    }
    surface+=air*(0.15+sunrise*0.86)*(0.14*pow(1.0-z,2.5)+0.78*pow(1.0-z,11.0));
    color=vec4(surface,1.0);
}
#endif

#ifdef ENTRY_beetle_vs
struct Sprite { vec4 pose; vec4 info; };
layout(std430,set=0,binding=1) readonly buffer Swarm { Sprite sprites[]; };
layout(location=0) out vec2 local;
layout(location=1) flat out vec4 data;
layout(location=2) flat out vec2 keyLight;
void main(){
    Sprite s=sprites[gl_InstanceIndex];
    data=s.info;
    vec2 corner=vec2(gl_VertexIndex&1,gl_VertexIndex>>1)*2.0-1.0;
    float len=frame.front.w;
    local=corner*1.52;
    // Magnitude is body scale; the sign marks a full crop or charged siege sac.
    float scale=max(1.0,len*abs(data.z));
    if(data.x>5.5){scale=clamp(frame.east.w*0.038,10.0,74.0);}
    vec2 dir=s.pose.zw;
    vec2 sun=vec2(-0.65,0.76);
    keyLight=vec2(dot(vec2(dir.y,-dir.x),sun),dot(dir,sun));
    vec2 xy=s.pose.xy+(vec2(dir.y,-dir.x)*local.x+dir*local.y)*scale;
    vec2 pixel=frame.screen.zw+xy*vec2(1,-1);
    gl_Position=vec4(pixel/frame.screen.xy*vec2(2,-2)+vec2(-1,1),0.0,1.0);
}
#endif
#ifdef ENTRY_beetle_fs
layout(location=0) in vec2 local;
layout(location=1) flat in vec4 data;
layout(location=2) flat in vec2 keyLight;
layout(location=0) out vec4 color;
float line(vec2 p,vec2 a,vec2 b){
    vec2 v=b-a;
    return length(p-a-v*clamp(dot(p-a,v)/dot(v,v),0.0,1.0));
}
// Tapered black chitin with a ridge along the axis and an ivory cutting edge.
float blade(vec2 p,vec2 root,vec2 tip,float start,float end){
    vec2 arm=tip-root;
    float t=clamp(dot(p-root,arm)/dot(arm,arm),0.0,1.0);
    return length(p-root-arm*t)-mix(start,end,t);
}
vec4 spark(vec2 p,float aa){
    vec2 q=vec2(abs(p.x),p.y);
    float beat=sin(data.y*1.5);
    float body=blade(q,vec2(0,0.43),vec2(0,-0.95),0.22,0.062);
    float skull=length(q-vec2(0,0.64))-0.228;
    float eye=length((q-vec2(0.184,0.68))*vec2(1.0,0.8))-0.105;
    float feeler=line(q,vec2(0.09,0.78),vec2(0.31,1.11))-0.023;
    float mask=min(min(skull,body),min(feeler,eye));
    vec3 lime=vec3(0.46,1.0,0.026);
    float stripe=0.5+0.5*cos(41.0*p.y);
    vec3 c=lime*(0.11+0.86*stripe)*exp(-q.x*9.0);
    if(p.y>0.45){c=vec3(0.021,0.061,0.051)+lime*0.12;}
    if(eye<0.0){c=vec3(0.16,0.58,0.56)+exp(-length(q-vec2(0.17,0.72))*37.0);}
    c+=lime*2.3*exp(-length(q-vec2(0,-0.86))*8.0);
    float alpha=1.0-smoothstep(-aa,aa,mask);
    vec4 bug=vec4(c*alpha,max(alpha,0.5*exp(-dot(p+keyLight*0.24,p+keyLight*0.24)*2.4)));
    // Paired membranes with veins running from the shoulder to the wing rim.
    for(int i=0;i<2;i++){
        float row=float(i);
        vec2 root=vec2(0.12,0.31-row*0.21);
        vec2 span=vec2(1.24-0.17*row-0.18*beat*beat,0.31-0.87*row+beat*0.21);
        vec2 d=q-root;
        vec2 uv=vec2(dot(d,span),dot(d,vec2(-span.y,span.x)))/dot(span,span);
        float w=length((uv-vec2(0.5,0))*vec2(2,6.4));
        float rib=pow(0.5+0.5*cos(27.0*atan(uv.y,uv.x+0.001)+1.3*sin(uv.x*11.0)),9.0);
        vec3 glass=mix(vec3(0.07,0.53,0.57),vec3(0.71,1.0,0.14),0.5+0.5*beat);
        glass+=vec3(0.53,0.74,0.71)*(rib+smoothstep(0.80,0.96,w));
        float cover=(1.0-smoothstep(1.0-aa,1.0+aa,w))*(0.43+0.36*rib+0.19*w);
        bug=mix(bug,vec4(glass,1.0),cover);
        bug.a=max(bug.a,cover);
    }
    return bug;
}
// Massive shield-backed siege caste and the more gracile, sickle-jawed hunter.
vec4 reaver(vec2 p,float aa,bool heavy){
    vec2 q=vec2(abs(p.x),p.y);
    float side=sign(p.x);
    float gene=fract(data.x)*2.5;
    float pulse=0.76+0.24*sin(frame.north.w*8.0+6.28*gene);
    vec3 ember=heavy?vec3(1.0,0.22,0.013):vec3(1.0,0.014,0.054);
    vec3 alloy=heavy?vec3(0.056,0.133,0.178):vec3(0.24,0.024,0.044);
    float leg=4.0;
    float knee=4.0;
    float spine=4.0;
    float weight=heavy?1.0:0.65;
    for(int i=0;i<3;i++){
        float row=float(i)-1.0;
        float stepAngle=data.y+3.141593*row;
        float reach=side*sin(stepAngle);
        vec2 base=vec2(0.21,row*0.33);
        vec2 joint=vec2(0.89-0.15*row*row+0.08*side*cos(stepAngle),row*0.78+reach*0.12);
        vec2 foot=vec2(1.18-0.39*row*row,row*1.05-0.04+reach*0.18);
        leg=min(leg,blade(q,base,joint,0.15*weight,0.086*weight));
        leg=min(leg,blade(q,joint,foot,0.099*weight,0.034));
        leg=min(leg,blade(q,foot,foot+vec2(-0.14,-0.18),0.048,0.004));
        knee=min(knee,length(q-joint)-0.105*weight);
        spine=min(spine,blade(q,joint,joint+vec2(0.22,row*0.11-0.17),0.077*weight,0.004));
    }
    float open=0.045*sin(0.5*data.y);
    vec2 hinge=vec2(0.22,0.59);
    vec2 mandible=vec2(0.46+open,0.99);
    float claw=blade(q,hinge,mandible,0.14*weight,0.089);
    claw=min(claw,blade(q,mandible,vec2(0.092+open,1.35),0.097,0.002));
    claw=min(claw,blade(q,mandible,vec2(0.25,1.02),0.065,0.001));
    claw=min(claw,blade(q,hinge,vec2(0.066,1.045+open),0.09,0.002));
    for(int i=0;i<4;i++){
        float j=float(i);
        float x=weight*(0.48-0.013*j*j);
        vec2 socket=vec2(x,-0.14-j*0.199);
        spine=min(spine,blade(q,socket,socket+vec2(0.31,-0.125-j*0.05),0.104,0.002));
    }
    float distal=min(min(spine,knee),min(leg,claw));
    float edge=1.0-smoothstep(-aa,aa,distal);
    vec3 chitin=alloy*(0.11+0.43*exp(-abs(leg+0.044)*63.0));
    chitin+=vec3(0.73,0.44,0.183)*exp(-abs(min(spine,claw)+0.018)*71.0);
    chitin+=ember*0.74*exp(-abs(knee+0.024)*112.0);
    chitin+=vec3(0.27,0.42,0.46)*exp(-abs(leg+0.072)*88.0);
    float shadow=length((p+keyLight*0.21)*vec2(1.25,0.91));
    vec4 result=vec4(chitin*edge,max(edge,0.92*(1.0-smoothstep(0.45,1.30,shadow))));
    // Overlapping shield scales, a split crown and twin vent stacks. A narrower
    // waist and exposed articulated tail distinguish hunting adults at distance.
    float width=heavy?0.665:0.378;
    vec2 belly=(p+vec2(0,0.31))/vec2(width,0.73);
    vec2 collar=(p-vec2(0,0.304))/vec2(heavy?0.57:0.47,0.395);
    vec2 face=(p-vec2(0,0.657))/vec2(0.298,0.267);
    float shell=min(length(belly),min(length(collar),length(face)));
    if(shell>1.025+aa){return result;}
    bool head=length(face)<1.0 && p.y>0.54+0.33*q.x;
    bool neck=!head && length(collar)<1.0 && p.y>0.093-0.92*q.x*q.x;
    vec2 uv=head?face:(neck?collar:belly);
    float x=q.x/width;
    float y=p.y+0.29*x*x-0.08*x;
    float slab=fract(y*(heavy?5.6:7.8));
    float notch=sin(x*29.0+sin(y*37.0)+gene*5.0);
    float fluting=cos(117.0*x+9.0*notch+5.0*sin(19.0*y+gene));
    float detail=smoothstep(55.0,190.0,frame.front.w*abs(data.z));
    float ribs=smoothstep(0.09,0.31,slab)*(1.0-smoothstep(0.52,0.96,slab));
    float relief=slab*0.42-0.1+0.042*notch;
    if(head||neck){
        relief=0.061*cos(q.x*35.0+7.0*p.y);
        ribs=0.62;
    }
    vec3 normal=normalize(vec3(uv+vec2(side*(0.16*notch+0.057*fluting*detail),relief),sqrt(max(0.001,1.0-dot(uv,uv)))));
    vec3 light=normalize(vec3(keyLight,0.93));
    float diffuse=max(0.0,dot(normal,light));
    float spec=max(0.0,dot(normal,normalize(light+vec3(0,0,1))));
    float rim=pow(1.0-normal.z,2.1);
    float stripe=abs(x+0.22*uv.y*uv.y-0.67);
    vec3 plate=mix(alloy,vec3(0.55,0.228,0.04),(1.0-smoothstep(0.012,0.11,stripe))*0.82);
    plate*=(0.36+ribs*0.73)*(1.0+0.26*fluting*detail);
    plate=plate*(0.21+1.24*diffuse)+vec3(0.47,0.74,0.92)*(rim*0.55+0.85*pow(spec,32.0));
    float vents=0.0;
    if(head){
        float eye=length((q-vec2(0.179,0.742))*vec2(1.13,1.83));
        vec2 gaze=(q-vec2(0.179,0.742))*vec2(0.86,1.13);
        gaze.y+=gaze.x*0.49;
        plate*=smoothstep(0.053,0.095,length(gaze));
        vents=1.87*(1.0-smoothstep(0.032,0.049,length(gaze)))+0.45*exp(-eye*19.0);
        vents+=1.9*exp(-length(q-vec2(0.236,0.66))*65.0);
    }else if(neck){
        float crest=abs(p.y+0.61*q.x-0.46);
        plate+=vec3(0.52,0.34,0.19)*exp(-crest*86.0);
        vents=exp(-abs(crest-0.065)*112.0);
        float pits=length(vec2(fract(14.0*q.x)-0.5,9.0*(crest-0.132)));
        plate*=0.37+0.63*smoothstep(0.12,0.24,pits);
    }else{
        float slit=abs(slab-0.10);
        float grille=exp(-slit*18.0)*smoothstep(0.18,0.37,x)*(1.0-smoothstep(0.69,0.86,x));
        vents=grille*2.25+exp(-abs(q.x-0.066)*66.0)*0.84;
        if(heavy){
            vec2 sac=vec2((q.x-0.244)/0.174,(p.y+0.375)/0.412);
            float r=length(sac);
            float slots=0.14+0.86*smoothstep(0.18,0.35,slab);
            vents+=slots*(1.0-smoothstep(0.54,0.95,r))*(data.z>0.0?3.0:1.35);
            plate+=vec3(0.56,0.33,0.12)*exp(-abs(r-1.0)*36.0);
        }
    }
    plate*=smoothstep(0.0,0.062,1.0-length(uv));
    plate+=ember*(vents*pulse)+vec3(1.0,0.72,0.14)*pow(vents*0.44,3.0);
    return mix(result,vec4(plate,1.0),1.0-smoothstep(1.0-aa,1.0+aa,shell));
}
void main(){
    vec2 p=local;
    float k=data.x;
    vec3 tint=k<0.5?vec3(1.0,0.44,0.028):(k<1.5?vec3(0.025,0.92,0.79):(k<2.5?vec3(1.0,0.034,0.085):vec3(0.53,0.21,1.0)));
    if(k>5.5){
        vec3 lamp=k<6.5?vec3(0.89,0.9,1.0):(k<7.5?vec3(1.0,0.54,0.08):(k<8.5?vec3(0.02,1.0,0.85):vec3(1.0,0.08,0.55)));
        float radial=length(p);
        float wave=fract(frame.north.w*0.62+data.y*0.17);
        float ring=exp(-abs(radial-0.51)*32.0)+exp(-abs(radial-wave*1.5)*25.0)*(1.0-wave);
        vec2 a=abs(p);
        float core=k<4.5?max(a.y,0.866*a.x+0.5*a.y):a.x+a.y;
        float mask=exp(-core*6.0)+smoothstep(0.25,0.29,core)*(1.0-smoothstep(0.31,0.36,core));
        color=vec4(lamp*1.42,min(1.0,mask+ring+0.16*exp(-radial*radial*2.0)));
        return;
    }
    if(k>3.5){tint=k<4.5?vec3(0.46,1.0,0.026):vec3(1.0,0.22,0.013);}
    float len=max(1.0,frame.front.w*abs(data.z));
    if(len<5.0 || frame.front.w<2.2){
        // At orbital scale keep the heading and a faint bioluminescent wake.
        float d=dot(p*p,vec2(2.7,1.15));
        float core=exp(-d*1.7);
        float tail=exp(-7.0*p.x*p.x-2.5*(p.y+0.72)*(p.y+0.72));
        color=vec4(tint*(0.74+0.46*core+0.32*step(0.0,data.z)),min(1.0,core+0.24*tail)*smoothstep(0.0,0.42,data.w));
        return;
    }
    // Articulated femur, tibia and tarsus. The two alternating tripods
    // advance in antiphase, relative to this individual's distance travelled.
    float aa=0.78/len;
    if(k>4.5 || (k>1.5 && k<2.5)){color=reaver(p,aa,k>4.5);return;}
    if(k>3.5){color=spark(p,aa);return;}
    float gene=fract(k)*2.5;
    float side=sign(p.x);
    vec2 q=vec2(abs(p.x),p.y);
    float anatomy=2.0;
    float joints=2.0;
    for(int j=0;j<3;j++){
        float row=float(j)-1.0;
        float swing=side*sin(data.y+float(j)*3.141593);
        float lift=side*cos(data.y+float(j)*3.141593);
        vec2 hip=vec2(0.25,0.26*row+0.06);
        vec2 knee=vec2(0.69+lift*0.036,row*0.48+0.16+swing*0.10);
        vec2 ankle=vec2(0.86-0.14*abs(row)+lift*0.054,row*0.80-0.05+swing*0.154);
        vec2 claw=ankle+vec2(0.138,0.12*row-0.072);
        anatomy=min(anatomy,line(q,hip,knee)-0.052);
        anatomy=min(anatomy,line(q,knee,ankle)-0.028);
        anatomy=min(anatomy,line(q,ankle,claw)-0.014);
        anatomy=min(anatomy,line(q,claw,claw+vec2(-0.012,-0.057))-0.010);
        joints=min(joints,min(length(q-knee)-0.056,length(q-ankle)-0.036));
    }
    vec2 elbow=vec2(0.48,0.91+0.035*sin(data.y));
    vec2 tip=vec2(0.63+0.095*sin(0.5*data.y+gene),1.15+0.055*cos(data.y));
    anatomy=min(anatomy,line(q,vec2(0.15,0.72),elbow)-0.018);
    anatomy=min(anatomy,line(q,elbow,tip)-0.011);
    joints=min(joints,length(q-tip)-0.036);
    float horn=2.0;
    if(k>2.5){
        vec2 bend=vec2(0.35,1.20);
        horn=min(line(q,vec2(0.18,0.72),bend)-0.076,
                 line(q,bend,vec2(0.082,1.34))-0.046);
        horn=min(horn,line(q,vec2(0.26,1.02),vec2(0.105,1.08))-0.043);
        horn=min(horn,line(q,bend,bend+vec2(0.045,0.17))-0.029);
    }
    float limb=min(horn,min(anatomy,joints));
    float edge=1.0-smoothstep(-aa,aa,limb);
    float glint=exp(-abs(limb+0.016)*146.0);
    vec3 chitin=vec3(0.003,0.008,0.010)+tint*(0.024+0.18*glint);
    chitin+=vec3(0.16,0.24,0.23)*smoothstep(0.0,0.042,-joints);
    vec2 shadeP=(p+keyLight*0.18+vec2(0,0.16))*vec2(1.46,0.91);
    float shadow=0.88*(1.0-smoothstep(0.48,1.25,length(shadeP)));
    color=vec4(chitin*edge,max(shadow,edge));
    // Analytic convex plates, each with its own normal. Ribbing follows the
    // wing contours; interference, reflected sky and sun move with the shell.
    float width=k<0.5?0.565:(k<1.5?0.39:0.508);
    vec2 abdomen=(p+vec2(0,0.315))/vec2(width,0.69);
    vec2 thorax=(p-vec2(0,0.35))/vec2(width*0.89,0.327);
    vec2 skull=(p-vec2(0,0.722))/vec2(0.304,0.229);
    vec2 eye=(q-vec2(0.245,0.755))/vec2(0.081,0.11);
    float shell=min(length(abdomen),min(length(thorax),length(skull)));
    if(shell>1.045+aa && length(eye)>1.0+aa){return;}
    bool head=length(skull)<1.0 && p.y>0.57;
    bool collar=length(thorax)<1.0 && p.y>0.14-0.62*q.x*q.x && !head;
    vec2 plate=head?skull:(collar?thorax:abdomen);
    vec3 metal=tint;
    float seam=1.0;
    float rim=length(plate);
    float vein=0.0;
    if(!head && !collar){
        float u=q.x/width;
        float uv=u*(1.0+0.36*abdomen.y*abdomen.y);
        float ribs=cos(uv*59.0+gene*2.0);
        plate.x+=side*(0.047*ribs-0.17*exp(-43.0*q.x));
        seam=smoothstep(0.006,0.021+aa,q.x);
        float inlay=0.5+0.5*cos(27.0*uv+sin(12.0*p.y));
        float marks=0.0;
        if(k<0.5){
            float spots=min(length(vec2(u-0.50,p.y+0.64)),length(vec2(u-0.76,p.y+0.245)));
            marks=1.0-smoothstep(0.087,0.11+aa,spots);
            metal=mix(vec3(1.0,0.18,0.013),vec3(1.0,0.78,0.08),inlay*0.45+gene*0.51);
        }else if(k<1.5){
            float filigree=cos(21.0*p.y+sin(8.0*uv)+gene*4.0);
            metal=mix(vec3(0.012,0.14,0.7),vec3(0.013,0.97,0.61),clamp(0.78+0.43*filigree,0.0,1.0));
            vein=0.38*pow(inlay,4.0);
        }else{
            metal=mix(vec3(0.23,0.012,0.61),vec3(0.76,0.08,0.83),inlay*0.48+gene*0.48);
            marks=0.6*smoothstep(0.77,0.85,uv);
        }
        metal*=1.0-0.95*marks;
        metal*=(0.84+0.16*ribs);
    }else{
        metal*=head?0.10:0.57;
        seam=smoothstep(0.0,0.071,1.0-rim);
    }
    vec3 n=normalize(vec3(plate,sqrt(max(0.001,1.0-dot(plate,plate)))));
    vec3 light=normalize(vec3(keyLight,0.92));
    float diffuse=clamp(dot(n,light),0.0,1.0);
    float fresnel=pow(1.0-n.z,2.5);
    float rainbow=0.5+0.5*cos(13.0*n.z+gene*6.28);
    vec3 film=mix(metal,metal.gbr,0.25*rainbow+0.42*fresnel);
    vec3 shellColor=film*(0.14+0.89*diffuse+vein);
    vec3 reflection=reflect(vec3(0,0,-1),n);
    float spec=max(0.0,dot(reflection,light));
    shellColor+=mix(film,vec3(1.0),0.6)*(0.42*pow(spec,5.0)+1.18*pow(spec,54.0));
    float horizon=smoothstep(0.42,0.84,dot(reflection.xy,-keyLight));
    shellColor+=vec3(0.20,0.48,0.74)*(0.11+fresnel)*horizon;
    vec2 pore=fract(q*vec2(49.0,37.0)+sin(q.yx*29.0)*0.17)-0.5;
    float textureFade=smoothstep(95.0,310.0,len);
    shellColor*=1.0-textureFade*0.26*exp(-dot(pore,pore)*24.0);
    shellColor+=vec3(0.56,0.85,1.0)*fresnel*0.58;
    shellColor*=seam*smoothstep(0.0,0.052,1.0-shell);
    if(data.z>0.5 && !head && !collar){
        float cargo=length(q-vec2(width*0.48,-0.43));
        shellColor+=vec3(1.0,0.76,0.153)*(exp(-cargo*16.0)+1.32*(1.0-smoothstep(0.041,0.065+aa,cargo)));
    }
    if(length(eye)<1.0){
        vec2 hex=fract(eye*6.0)-0.5;
        float facet=exp(-dot(hex,hex)*7.0);
        shellColor=vec3(0.016,0.025,0.034)+tint*0.21*facet;
        shellColor+=vec3(0.8,0.96,1.0)*exp(-22.0*dot(eye+vec2(0.28,-0.38),eye+vec2(0.28,-0.38)));
    }
    float silhouette=1.0-smoothstep(1.0-aa,1.025+aa,min(shell,length(eye)));
    color=mix(color,vec4(shellColor,1.0),silhouette);
}
#endif
