#version 450
// xz are horizontal; the packed elevation is signed, the low byte is albedo.
layout(std140,set=0,binding=0) uniform Frame {
    mat4 clip;
    vec4 domain;     // origin, cell pitch, height quantum
    vec4 grid;       // dimensions, cut elevation or survey datum, contour interval
    vec4 eye;        // eye, exposure
    vec4 sun;        // direction, irradiance
    vec4 quality;    // mip footprint scale, min pixel radius, glint, signed radius (+ globe, - sector)
    vec4 lens;       // projection scale, NDC pixel size
    vec4 counts;     // min east pitch ratio, airborne count, bake tile origin
    vec4 sky;        // irradiance, horizon radius in cells
    vec4 spray;      // rolling distance, lifetime, bounce, spread
    vec4 wind;       // ripple direction and amplitude, airborne half-exposure in seconds
    vec4 lod;        // stride/morph (sector: depth/sink), inclusion pitch, inverse ripple pitch
    vec4 skirt;      // centre in arc metres, inner and outer radii
    vec4 mineral[8]; // linear reflectance, crystal glint
    vec4 grade[8];   // min and max diameter, cohesion, mean diameter
} frame;
layout(set=0,binding=1) uniform utexture2D cells;
struct Packet { vec3 center; uint pigment; vec3 motion; uint seed; };
layout(std430,set=0,binding=2) readonly buffer Stream { Packet packets[]; };
layout(std430,set=0,binding=3) readonly buffer Facets { uint facets[]; };
layout(std430,set=0,binding=4) buffer Cache { uint baked[]; };

bool globe() { return frame.quality.w!=0.0; }
float lowerSector(vec2 xz) {
    if(frame.quality.w>=0.0) return 0.0;
    float fall=frame.lod.y;
    if(frame.lod.x>0.0) fall+=frame.lod.x*smoothstep(frame.skirt.z,frame.skirt.w,distance(frame.skirt.xy,xz));
    return fall;
}
float radiusOfWorld() { return abs(frame.quality.w); }
ivec2 sampleAt(ivec2 p) {
    ivec2 q=clamp(p,ivec2(0),ivec2(frame.grid.xy)-ivec2(1));
    if(frame.quality.w>0.0) q.x=int(mod(float(p.x),frame.grid.x));
    return q;
}
int address(ivec2 p) {
    return p.y*int(frame.grid.x)+p.x;
}
// Columns: east, radial, south. Same projection as Grid::world.
mat3 tangentFrame(vec2 xz) {
    vec2 a=xz/radiusOfWorld();
    vec2 s=sin(a), c=cos(a);
    vec3 e=vec3(c.x,0.0,-s.x);
    vec3 u=vec3(s.x*c.y,-s.y,c.x*c.y);
    return mat3(e,u,cross(e,u));
}
float elevation(ivec2 p) {
    return float(int(texelFetch(cells,sampleAt(p),0).x)>>8)*frame.domain.w;
}
float sat(float x) { return clamp(x,0.0,1.0); }
vec4 mineral(uint tag) {
    vec4 m=frame.mineral[tag>>5u];
    m.rgb*=0.49+float(tag&31u)*0.022;
    return m;
}
vec4 facet(int i) {
    uint bits=facets[i];
    return vec4(uvec4(bits,bits>>8u,bits>>16u,bits>>24u)&uvec4(255u))/255.0;
}
vec3 normalOf(vec4 data) {
    vec2 d=data.xy*2.0-1.0;
    return vec3(d.x,sqrt(max(0.0,1.0-dot(d,d))),d.y);
}
vec3 expose(vec3 c) {
    // Shoulder leaves room for the little facets reflecting the light source.
    vec3 x=max(c*frame.eye.w,vec3(0.0));
    return x*(1.0+x*0.17)/(1.0+x);
}

#ifdef ENTRY_bake
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
void main() {
    ivec2 p=ivec2(gl_GlobalInvocationID.xy)+ivec2(frame.counts.zw);
    if(any(greaterThanEqual(p,ivec2(frame.grid.xy)))) return;
    float dy=frame.domain.z;
    float h=elevation(p);
    ivec2 x=ivec2(1,0), z=ivec2(0,1);
    vec3 key=frame.sun.xyz;
    float east=1.0;
    float curvature=0.0;
    if(globe()) {
        mat3 basis=tangentFrame(frame.domain.xy+vec2(p)*dy);
        key=transpose(basis)*key;
        east=max(frame.counts.x,length(basis[1].xz));
        curvature=0.5*dy/radiusOfWorld();
    }
    vec3 n=normalize(vec3((elevation(p-x)-elevation(p+x))/east,2.0*dy,elevation(p-z)-elevation(p+z)));
    float bowl=(elevation(p-x*4)+elevation(p+x*4)+elevation(p-z*4)+elevation(p+z*4)-4.0*h)/dy;
    float ao=1.0-clamp(0.115*bowl,0.0,0.64);
    // Geometrically spaced horizon probes. Only recomputed on edits or sun motion.
    vec3 light=key/max(length(key.xz),0.001);
    vec2 direction=light.xz/vec2(east,1.0);
    float slope=-2.0;
    float reach=frame.sky.w;
    for(int i=0; i<12; ++i) {
        float t=float(i+1)/12.0;
        float stepSize=1.0+(reach-1.0)*t*t;
        ivec2 offset=ivec2(round(stepSize*direction));
        float run=max(dot(vec2(offset)*vec2(east,1.0),light.xz),1.0);
        float delta=(elevation(p+offset)-h)/dy-curvature*run*run;
        slope=max(slope,(delta-0.46)/run);
    }
    float vis=smoothstep(light.y-0.095,light.y+0.055,2.0*light.y-slope);
    vec4 v=clamp(vec4(n.xz*0.5+0.5,ao,vis),0.0,1.0);
    uvec4 b=uvec4(v*255.0+0.5);
    baked[address(p)]=b.x|(b.y<<8u)|(b.z<<16u)|(b.w<<24u);
}
#endif

#ifdef ENTRY_surface_vs
layout(location=0) out vec3 pos;
layout(location=1) out vec4 normalSize;
layout(location=2) out vec3 ambientSunWall;
layout(location=3) out vec4 stone;
void main() {
    int row=int(gl_InstanceIndex);
    int along=int(gl_VertexIndex)>>1;
    int side=int(gl_VertexIndex)&1;
    ivec2 endCell=ivec2(frame.grid.xy)-ivec2(1);
    int wall=row-endCell.y;
    ivec2 p=ivec2(along,row+side);
    bool cap=false;
    if(globe()) {
        wall=-1;
        if(frame.quality.w>0.0) {
            p.y-=1;
            p*=int(frame.lod.x);
            cap=p.y<0 || p.y>endCell.y;
            if(cap || p.x>endCell.x) p.x=0;
        }
    } else if(wall>=0) {
        p=wall<2?ivec2(min(along,endCell.x),wall*endCell.y):ivec2((wall-2)*endCell.x,min(along,endCell.y));
    }
    p.y=clamp(p.y,0,endCell.y);
    int i=address(p);
    int cell=int(texelFetch(cells,p,0).x);
    float y=float(cell>>8)*frame.domain.w;
    vec2 samplePos=vec2(p);
    vec4 data=facet(i);
    uint tag=uint(cell&255);
    stone=mineral(tag);
    float diameter=frame.grade[tag>>5u].w;
    // Clear the lowest surviving bit to join each odd row and column to
    // its even neighbour. The duplicate longitude and both caps stay fixed.
    if(frame.quality.w>0.0 && frame.lod.y>0.0 && !cap) {
        ivec2 q=p&ivec2(~int(frame.lod.x));
        int other=int(texelFetch(cells,q,0).x);
        uint target=uint(other&255);
        float t=frame.lod.y;
        samplePos=mix(samplePos,vec2(q),t);
        y=mix(y,float(other>>8)*frame.domain.w,t);
        data=mix(data,facet(address(q)),t);
        stone=mix(stone,mineral(target),t);
        diameter=mix(diameter,frame.grade[target>>5u].w,t);
    }
    vec2 xz=frame.domain.xy+samplePos*frame.domain.z;
    y-=lowerSector(xz);
    pos=vec3(xz.x,y,xz.y);
    vec3 n=normalOf(data);
    if(globe()) {
        mat3 basis=tangentFrame(pos.xz);
        vec3 radial=cap?vec3(0.0,row==0?1.0:-1.0,0.0):basis[1];
        pos=radial*(radiusOfWorld()+frame.grid.z+y);
        n=cap?radial:basis*n;
    } else if(wall>=0) {
        if(side==1) pos.y=frame.grid.z;
        n=wall<2?vec3(0.0,0.0,float(wall)*2.0-1.0):vec3(float(wall-2)*2.0-1.0,0.0,0.0);
    }
    normalSize=vec4(n,diameter);
    ambientSunWall=vec3(data.zw,wall>=0?1.0:0.0);
    gl_Position=frame.clip*vec4(pos,1.0);
}
#endif

// World-locked hash. No sampled textures or per-frame noise flicker.
vec3 hash3(vec3 p) {
    p=fract(p*vec3(0.1031,0.1030,0.0973));
    p+=dot(p,p.yxz+33.33);
    return fract((p.xxy+p.yxx)*p.zyx);
}
#ifdef ENTRY_surface_fs
layout(location=0) in vec3 pos;
layout(location=1) in vec4 normalSize;
layout(location=2) in vec3 ambientSunWall;
layout(location=3) in vec4 stone;
layout(location=0) out vec4 color;
// Resolve coarse particles only when the footprint is small enough to see
// them. Under minification the whole aggregate layer becomes a single lobe.
// An eight-site 3D cell neighbourhood, rather than a UV texture. The
// aggregate cross-sections stay round on steep slopes and at the poles.
vec4 clods(vec3 p) {
    // Reflect the lattice off the grid axes. Vary the site radii too, so
    // the top of a level bed doesn't reveal rows of equal-sized stones.
    p-=dot(p,vec3(2.0/3.0));
    vec3 uv=fract(p);
    vec3 base=floor(p);
    float best=2.0;
    vec3 tangent=vec3(0.0);
    float tint=1.0;
    for(int i=0;i<8;++i) {
        vec3 offset=vec3(i&1,(i>>1)&1,i>>2);
        vec3 r=hash3(base+offset);
        vec3 d=uv-offset-(r-0.5)*0.83;
        float h=dot(d,d)*(0.68+0.74*r.y);
        if(h<best) {
            best=h;
            tangent=d;
            tint=0.77+0.50*r.z;
        }
    }
    tangent-=dot(tangent,vec3(2.0/3.0));
    return vec4(tangent,tint*(1.12-smoothstep(0.19,0.67,best)*0.57));
}
// Analytic mip filtering: each band tends to its mean as its projected
// wavelength approaches the Nyquist limit. Do not evaluate smaller bands.
float ridge(float phase) {
    return sin(phase)*(1.0+0.46*cos(phase));
}
vec3 ripples(vec3 n,vec3 p,float footprint) {
    vec3 axis=frame.wind.xyz;
    vec3 crosswind=axis.yzx;
    float u=dot(p,axis);
    float v=dot(p,crosswind);
    float warp=sin(v*0.91+sin(u*0.78))+0.45*sin(v*2.4-u*0.43);
    vec3 fade=1.0-smoothstep(vec3(0.08),vec3(0.43),footprint*vec3(1.0,5.3,37.63));
    float bump=0.21*fade.x*ridge(6.283185*u+warp*2.1);
    if(fade.y>0.0) {
        bump+=0.136*fade.y*ridge(31.0*u+warp*6.8+2.4*sin(v*5.7+warp*2.2));
        if(fade.z>0.0)
            bump+=0.079*fade.z*ridge(240.0*u+warp*43.0+2.7*sin(v*33.0+warp*12.0));
    }
    vec3 slope=axis+crosswind*(0.18*cos(v*2.4-u*0.43)+0.27*cos(v*0.91));
    return normalize(n+bump*(slope-n*dot(n,slope)));
}
void main() {
    vec3 n=normalize(normalSize.xyz);
    vec3 view=normalize(frame.eye.xyz-pos);
    vec3 l=frame.sun.xyz;
    float grain=max(normalSize.w,0.000001);
    float contour=max(frame.grid.w,0.000001);
    vec3 dx=dFdx(pos), dy=dFdy(pos);
    float span=sqrt(max(dot(dx,dx),dot(dy,dy)))*frame.quality.x;
    float filterSize=span/grain;
    float detail=1.0-smoothstep(0.7,4.2,filterSize);
    float ao=ambientSunWall.x;
    float visibility=ambientSunWall.y;
    vec3 albedo=stone.rgb;
    if(ambientSunWall.z>0.5) {
        // A cutaway, not a simulation of buried stratigraphy.
        float strata=pos.y*540.0+1.2*sin(pos.x*37.0+pos.z*50.0)+0.87*sin(pos.z*85.0+pos.x*62.0);
        vec2 layers=1.0-smoothstep(vec2(0.6),vec2(3.14),span*540.0*vec2(1.0,6.2));
        albedo*=0.66+0.075*layers.x*sin(strata)+0.07*layers.y*sin(strata*6.2);
        ao*=0.24+0.66*smoothstep(0.0,0.015,pos.y-frame.grid.z);
    } else if(filterSize<1.16) {
        float resolved=1.0-smoothstep(0.22,1.16,filterSize);
        // Interpolate two fixed pitches instead of stretching a texture
        // across a border where unlike minerals meet.
        float octave=log2(grain);
        vec3 cell=pos*exp2(-floor(octave));
        vec4 aggregate=mix(clods(cell),clods(cell*0.5),fract(octave));
        vec3 tangent=aggregate.xyz-n*dot(n,aggregate.xyz);
        n=normalize(n+tangent*(resolved*1.21));
        albedo*=mix(1.0,aggregate.w,resolved);
    }
    if(frame.lod.w>0.0) {
        // Foreshortening along a crest matters less than across it.
        // Retain a transverse term for the phase warp.
        vec2 across=vec2(dot(dx,frame.wind.xyz),dot(dy,frame.wind.xyz));
        float width=(length(across)*frame.quality.x+0.34*span)*frame.lod.w;
        if(width<0.43) {
            vec3 sculpted=ripples(n,pos*frame.lod.w,width);
            n=normalize(mix(n,sculpted,smoothstep(0.03,0.43,stone.r)));
        }
    }
    // Crystal inclusions have their own world-locked pitches. Filter both
    // the reflectance and the rare highlights, never the final screen image.
    float pitch=frame.lod.z;
    vec2 bands=1.0-smoothstep(vec2(0.36),vec2(1.65),span/pitch*vec2(1.0,0.42));
    float spark=0.0;
    if(bands.y>0.0) {
        vec3 inclusions=pos/pitch;
        vec3 grit=hash3(floor(inclusions*0.42));
        float flecks=(grit.y-0.5)*0.45*bands.y;
        if(bands.x>0.0) {
            vec3 salt=hash3(floor(inclusions));
            flecks+=(salt.x-0.5)*0.69*bands.x;
            spark=bands.x*smoothstep(globe()?0.995:0.984,1.0,salt.z)*smoothstep(0.3,1.0,grit.x);
        }
        if(globe()) detail=max(detail,bands.y);
        albedo*=1.0+flecks*(0.26+(globe()?0.33:0.74)*detail);
    }
    float ndl=dot(n,l);
    float nv=sat(dot(n,view));
    float light=max(0.0,(ndl+0.08)*0.93)*visibility;
    float rim=pow(1.0-nv,3.0);
    float height=pos.y;
    float pixelHeight=abs(dx.y)+abs(dy.y);
    vec3 rgb;
    if(globe()) {
        height=length(pos)-radiusOfWorld();
        pixelHeight=fwidth(height);
        vec3 up=normalize(pos);
        float solar=dot(up,l);
        float day=smoothstep(-0.14,0.20,solar);
        float low=1.0-smoothstep(0.08,0.39,length(frame.eye.xyz)/radiusOfWorld()-1.0);
        float limb=(1.0-sat(dot(view,up)))*(1.0-low);
        vec3 diffuse=mix(vec3(1.0,0.46,0.16),vec3(1.0,0.79,0.59),smoothstep(0.01,0.86,solar));
        vec3 bounce=frame.sky.rgb*(0.052+0.95*day)*(0.52+0.48*sat(dot(n,up)));
        bounce+=vec3(0.08,0.08,0.24)*day*low*(1.0-visibility);
        rgb=albedo*(diffuse*frame.sun.w*light*day+ao*bounce);
        rgb+=vec3(0.016,0.024,0.059)*day*low*(1.0-light)*ao;
        rgb+=vec3(0.003,0.006,0.017)*ao*(1.0+day);
        // Dust is thickest on the slant path near the limb. Cool extinction
        // on the night side, apricot forward scattering on the sunward edge.
        vec3 tint=mix(vec3(0.011,0.036,0.085),vec3(1.3,0.44,0.098),day);
        float horizon=pow(limb,8.0);
        rgb+=tint*(0.089*limb*limb+0.27*horizon);
        rgb+=vec3(0.68,0.46,0.30)*day*horizon*horizon;
        // Increasing optical depth along a low, nearly horizontal ray
        // separates distant mountain silhouettes from the near dune field.
        float path=distance(frame.eye.xyz,pos)/radiusOfWorld();
        float altitude=max(0.0,length(frame.eye.xyz)/radiusOfWorld()-1.0);
        float haze=(1.0-exp(-path/(0.12+altitude*2.7)))*low;
        vec3 dust=mix(tint,vec3(0.70,0.50,0.46),day*0.62);
        rgb=mix(rgb,dust,haze*0.83);
        light*=day;
    } else {
        float fill=sat(dot(n,vec3(0.62,0.26,-0.74)));
        vec3 irradiance=frame.sky.rgb*(0.13+0.56*n.y+fill*0.62)*ao;
        irradiance+=vec3(1.0,0.812,0.637)*(frame.sun.w*light+0.52*rim*visibility);
        rgb=albedo*irradiance;
        rgb+=vec3(0.038,0.075,0.135)*(0.21+rim)*ao;
    }
    float alignment=dot(n,normalize(l+view));
    rgb+=vec3(1.0,0.91,0.70)*frame.quality.z*stone.w*light*spark*(0.18+5.0*detail)*(0.25+sat(alignment));
    if(frame.grid.w>0.0 && ambientSunWall.z<0.5) {
        float u=abs(fract(height/contour+0.5)-0.5)*contour;
        float line=1.0-smoothstep(0.0,max(pixelHeight*1.3,0.00001),u);
        rgb=mix(rgb,vec3(0.055,0.93,1.2),line*0.83);
    }
    color=vec4(expose(rgb),1.0);
}
#endif

#ifdef ENTRY_grain_vs
layout(location=0) out vec2 disc;
layout(location=1) flat out vec4 radiance;
layout(location=2) flat out vec2 facetAxis;
void main() {
    uint i=uint(gl_InstanceIndex);
    uint vertex=uint(gl_VertexIndex);
    Packet p=packets[i];
    p.pigment&=255u;
    vec3 seed=vec3(float(p.seed&65535u),float(p.seed>>16u),float(vertex/3u));
    vec3 r=hash3(seed+vec3(4.2,7.8,1.5));
    vec3 q=hash3(seed.yzx+vec3(3.1,1.3,11.7));
    vec4 grade=frame.grade[p.pigment>>5u];
    float radius=0.5*mix(grade.x,grade.y,q.x);
    vec3 xyz=p.center;
    vec3 velocity=p.motion;
    float sun=1.0;
    vec3 normal=vec3(0.0,1.0,0.0);
    float sizeFloor=frame.quality.y;
    if(i<uint(frame.counts.y)) {
        xyz+=(r-0.5)*frame.spray.w+(q.z-0.5)*0.005*p.motion;
    } else {
        float t=sat(p.motion.y/frame.spray.y);
        vec2 travel=p.motion.xz+(r.xz-0.5)*1.5;
        xyz.xz+=travel*frame.spray.x*(1.0-grade.z)*t*(1.0-0.48*t);
        vec2 coord=(xyz.xz-frame.domain.xy)/frame.domain.z;
        ivec2 g=ivec2(round(coord));
        vec4 data=facet(address(sampleAt(g)));
        normal=normalOf(data);
        sun=data.w;
        float kick=4.0*t*(1.0-t)*q.y*q.y*q.y*frame.spray.z*(1.0-grade.z);
        float ground=elevation(g);
        if(globe()) {
            // Follow the rendered triangles between samples.
            ivec2 cell=ivec2(floor(coord));
            vec2 uv=fract(coord);
            float b=elevation(cell+ivec2(1,0)), c=elevation(cell+ivec2(0,1));
            float a=1.0-uv.x-uv.y;
            ground=a>=0.0?elevation(cell)*a+b*uv.x+c*uv.y:
                -elevation(cell+ivec2(1))*a+b*(1.0-uv.y)+c*(1.0-uv.x);
            ground+=frame.grid.z;
        }
        xyz.y=ground+radius+kick;
        radius*=1.0-t*t;
        sizeFloor*=0.86*(1.0-t*t);
    }
    if(globe()) {
        mat3 basis=tangentFrame(xyz.xz);
        xyz=basis[1]*(radiusOfWorld()+xyz.y-lowerSector(xyz.xz));
        normal=basis*normal;
        velocity=basis*velocity;
        sun*=smoothstep(-0.15,0.15,dot(basis[1],frame.sun.xyz));
    }
    if(i>=uint(frame.counts.y)) sun*=sat(0.54+dot(normal,frame.sun.xyz));
    vec4 center=frame.clip*vec4(xyz,1.0);
    // One circumscribed triangle per grain. The three vertices share
    // motion and colour; an entire packet occupies just one instance.
    uint corner=vertex%3u;
    disc=corner==0u?vec2(0.0,2.0):vec2(corner==1u?-1.732051:1.732051,-1.0);
    vec2 extent=max(frame.lens.xy*radius,frame.lens.zw*center.w*sizeFloor);
    vec2 offset=disc;
    if(frame.wind.w>0.0 && i<uint(frame.counts.y) && center.w>0.0) {
        // Project the velocity, including perspective shortening. Stretch
        // the same triangle along the path, not across the grain diameter.
        vec4 travel=frame.clip*vec4(velocity*frame.wind.w,0.0);
        vec2 v=(travel.xy-center.xy*(travel.w/center.w))/max(extent,vec2(0.000001));
        offset+=v*(dot(v,disc)/(1.0+sqrt(1.0+dot(v,v))));
    }
    center.xy+=offset*extent;
    gl_Position=center;
    float pixels=frame.lens.x*radius/max(frame.lens.z*center.w,0.000001);
    vec3 value=mineral(p.pigment).rgb*(0.64+r.y*0.83)*(0.12+0.88*sun);
    // Backlit grains read as a stream even against the bright desert sky.
    // Keep the rare direct glints; most of the jet is in its own shadow.
    if(globe() && i<uint(frame.counts.y)) value*=mix(0.27,1.8,smoothstep(0.49,0.90,q.y));
    radiance=vec4(value,smoothstep(0.28,2.1,pixels));
    facetAxis=normalize(q.yz*2.0-1.0+vec2(0.0001));
}
#endif
#ifdef ENTRY_grain_fs
layout(location=0) in vec2 disc;
layout(location=1) flat in vec4 radiance;
layout(location=2) flat in vec2 facetAxis;
layout(location=0) out vec4 color;
void main() {
    float r2=dot(disc,disc);
    if(r2>1.0) discard;
    float diffuse=0.57;
    if(radiance.w>0.0) {
        // Above a few pixels the disc resolves into an irregular shard.
        vec2 q=vec2(dot(disc,facetAxis),dot(disc,vec2(-facetAxis.y,facetAxis.x)));
        vec2 edge=abs(q+vec2(0.065,-0.04));
        float chamfer=max(edge.x*1.26,max(edge.y,(edge.x+edge.y)*0.89));
        if(chamfer*radiance.w>0.94) discard;
        float k=sat(0.43+dot(disc,vec2(-0.46,0.39))+0.25*sqrt(1.0-r2));
        float facet=step(edge.y,edge.x*1.2)*0.13+step(0.4,q.y)*0.13;
        diffuse=mix(diffuse,k*k+facet,radiance.w);
    }
    vec3 rgb=radiance.rgb*(frame.sky.rgb*0.94+frame.sun.w*vec3(1.0,0.84,0.64)*diffuse);
    color=vec4(expose(rgb),1.0);
}
#endif
