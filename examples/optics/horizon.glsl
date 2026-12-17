#version 450
// Distant Schwarzschild lens in units of the primary's horizon radius.
layout(std140,set=0,binding=0) uniform Observer {
    // View basis. W: framing offset, companion polar angle, sine of angle.
    vec4 right; vec4 up; vec4 back;
    vec4 disk;      // normal in the observer frame, simulation time
    vec4 secondary; // projected orbit, Hawking temperature (K)
    vec4 jet;       // jet axis, half vertical field in Schwarzschild radii
    vec4 screen;    // resolution, tan(fov/2), critical impact parameter
} frame;
layout(set=0,binding=1) uniform texture2D cosmos;
layout(set=0,binding=2) uniform texture2D rays;
layout(set=0,binding=3) uniform texture2D plasma;
layout(set=0,binding=4) uniform sampler linear_sampler;

#ifdef ENTRY_sky_vs
void main(){
    gl_Position=vec4(vec2(gl_VertexIndex&1,gl_VertexIndex>>1)*2.0-1.0,0.0,1.0);
}
#endif
#ifdef ENTRY_sky_fs
layout(location=0) out vec4 color;
const float pi=3.14159265;
const float tau=6.28318531;
const vec2 unpack16=vec2(256.0,1.0)/257.0;
float grain(vec2 uv){return textureLod(sampler2D(plasma,linear_sampler),uv,0.0).r;}
vec3 world(vec3 d){return frame.right.xyz*d.x+frame.up.xyz*d.y+frame.back.xyz*d.z;}

vec3 background(float escape,vec2 radial,vec2 uv){
    if(escape<=0.0){return vec3(0.0);}
    float angle=escape-atan(length(uv)*frame.screen.z);
    vec3 d=world(vec3(radial*sin(angle),cos(angle)));
    vec2 st=vec2(atan(d.x,-d.z)/tau+0.5,acos(clamp(d.y,-1.0,1.0))/pi);
    return 3.6*textureLod(sampler2D(cosmos,linear_sampler),st,0.0).rgb;
}

float inverse_radius(float column,float phi){
    float row=(phi*(511.0/(3.0*pi))+0.5)/512.0;
    return dot(textureLod(sampler2D(rays,linear_sampler),vec2(column,row),0.0).rg,unpack16);
}

// Disk-plane crossings along the ray are exactly pi apart. Resolve the
// optically thin outer edge, ISCO, Doppler boosting and gravitational redshift.
vec4 crossing(float column,float b,vec2 radial,float phi){
    float u=inverse_radius(column,phi);
    if(u<=0.0625||u>=0.333333){return vec4(0.0);}
    float r=1.0/u;
    float opacity=smoothstep(3.0,3.38,r)*(1.0-smoothstep(8.0,16.0,r));
    vec3 pos=vec3(radial*sin(phi),cos(phi));
    vec3 p=world(pos);
    float omega=sqrt(0.5*u*u*u);
    float shift=sqrt(1.0-1.5*u)/(1.0-omega*b*dot(frame.disk.xy,vec2(radial.y,-radial.x)));
    float t=frame.disk.w;
    float a=atan(p.z,p.x)/tau;
    // Two staggered advection phases prevent unbounded shearing over time.
    float flow=t*0.125;
    float l=log(r);
    vec2 coord=vec2(a,l*0.18);
    float shear=omega*3.6;
    float wave=sin(4.0*tau*a+17.0*l-t*1.9);
    coord.y+=0.0009*wave+0.0013*sin(3.0*tau*a-8.0*l+t*0.91);
    float density=0.0;
    for(int j=0;j<2;++j){
        float phase=fract(flow+float(j)*0.5);
        vec2 q=coord-vec2(shear*phase,0.0);
        float fine=grain(vec2(q.x,q.y*3.0));
        // Circular domain keeps the flow continuous at the azimuth seam.
        vec2 curve=vec2(cos(tau*q.x),sin(tau*q.x))/tau;
        float filaments=grain(vec2(0.0,q.y)+curve*vec2(0.125,0.014));
        float clouds=grain(vec2(0.0,q.y*0.24)+curve*vec2(0.03125,0.012));
        density+=(1.0-abs(phase*2.0-1.0))*(fine*0.32+filaments*0.88+clouds*0.85);
    }
    float heat=pow(3.2*u,0.75)*shift;
    vec3 gas=mix(vec3(1.0,0.115,0.018),vec3(1.0,0.60,0.27),smoothstep(0.21,0.86,heat));
    gas=mix(gas,vec3(1.0,0.94,0.78),smoothstep(0.7,1.23,heat));
    float power=pow(3.6*u,2.5)*pow(shift,2.45);
    float intensity=power*(0.28+4.8*density*density)*(1.0+0.18*wave);
    return vec4(gas*intensity*opacity,opacity*0.97);
}

// False-colour detector: macroscopic Hawking temperatures are far below
// visible light. Visualize escaping packets rather than a luminous horizon.
vec3 hawking(float b,vec2 radial){
    float temp=frame.secondary.w;
    if(temp<=0.0||b<frame.screen.w||b>5.6){return vec3(0.0);}
    float a=atan(radial.y,radial.x)/tau+0.5;
    float x=a*320.0;
    float seed=grain(vec2((floor(x)+0.5)/1024.0,0.5/1024.0));
    float age=fract(frame.disk.w*(0.21+0.22*seed)+seed*47.0);
    float dy=(b-frame.screen.w-2.95*age*age)*31.0;
    float dx=(fract(x)-0.5)*5.0;
    float packet=exp(-dx*dx-dy*dy)*sin(pi*age);
    return vec3(0.18,0.65,1.0)*packet*(temp*1.6e15);
}

// The companion quasar has a compact blue accretion flow and a pair of
// collimated plasma jets. Bright knots travel outwards along both arms.
vec3 quasar(vec2 delta){
    float d=length(delta);
    if(d>3.7){return vec3(0.0);}
    float t=frame.disk.w;
    vec2 axis=frame.jet.xy/max(length(frame.jet.xy),0.0001);
    float y=dot(delta,axis);
    float x=dot(delta,vec2(axis.y,-axis.x));
    float h=abs(y);
    float side=sign(y);
    float pulse=0.86+0.14*sin(8.3*t);
    vec3 light=vec3(0.10,0.44,1.0)*0.032/(0.008+d*d);
    light+=vec3(0.78,0.96,1.0)*pulse*38.0*exp(-d*d*210.0);
    float band=length(vec2(x,4.4*y));
    light+=vec3(0.26,0.73,1.0)*exp(-band*band*7.5)*(3.0+sin(69.0*band+t*5.0));
    float width=0.014+0.048*h;
    float knot=h*7.3-t*5.8;
    float transverse=x/width+side*0.36*sin(knot*0.77);
    float core=exp(-transverse*transverse*2.0);
    float plume=exp(-transverse*transverse*0.28);
    float shock=0.6+0.35*sin(knot)+0.38*grain(vec2(h*0.037-t*0.026,transverse*0.004));
    light+=vec3(0.08,0.53,1.0)*(3.2*core+0.62*plume)*shock*exp(-1.12*h)*(1.0+0.48*side);
    return light*(1.0-smoothstep(2.5,3.7,d));
}

void main(){
    vec2 uv=(gl_FragCoord.xy*2.0-frame.screen.xy)/frame.screen.y*vec2(1.0,-1.0);
    vec2 impact=uv*frame.jet.w-vec2(0.0,frame.right.w);
    float b=max(length(impact),0.00001);
    vec2 radial=impact/b;
    float gap=b-frame.screen.w;
    float x=(sign(gap)*sqrt(abs(gap))+sqrt(frame.screen.w))/6.0;
    float column=(0.5+2047.0*clamp(x,0.0,1.0))/2048.0;
    float escape=3.0*pi*dot(textureLod(sampler2D(rays,linear_sampler),vec2(column,0.5/512.0),0.0).ba,unpack16);
    vec3 c=background(escape,radial,uv);
    float phi=mod(atan(frame.disk.z,-dot(frame.disk.xy,radial.xy)),pi);
    // Trace the apparent displacement of the companion at its orbital
    // polar angle. Only crossings between it and the observer attenuate it.
    float orbit=frame.up.w;
    float u=inverse_radius(column,orbit);
    vec2 projected=radial*frame.back.w/max(u,1e-6);
    if(orbit<0.01){projected=impact;}
    vec3 companion=quasar(projected-frame.secondary.xy);
    // Near superior conjunction the polar cone collapses. Intersect the
    // outgoing asymptote with the companion's depth plane instead. Signed
    // offsets give the inverted secondary image and the Einstein ring.
    if(orbit>2.4){
        float bend=escape-pi;
        vec3 image=vec3(0.0);
        if(bend>=0.0&&bend<pi*0.5){
            float offset=(b+frame.secondary.z*sin(bend))/max(cos(bend),0.001);
            image=quasar(radial*offset-frame.secondary.xy);
        }
        companion=mix(companion,image,smoothstep(2.4,2.8,orbit));
    }
    for(int j=2;j>=0;--j){
        float angle=phi+float(j)*pi;
        vec4 gas=crossing(column,b,radial,angle);
        c=gas.rgb+c*(1.0-gas.a);
        if(angle<orbit){companion*=1.0-gas.a;}
    }
    // Unresolved higher-order images at the critical impact parameter.
    float pixel=2.0*frame.jet.w/frame.screen.y;
    float line=abs(gap)/max(pixel,0.006);
    c+=vec3(1.0,0.68,0.39)*(2.1*exp(-line*line)+0.24*exp(-line*0.18));
    c+=hawking(b,radial);
    c+=companion;
    color=vec4(c,1.0);
}
#endif
