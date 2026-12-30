#version 450
layout(std140,set=0,binding=0) uniform Frame {
    mat4 clip;
    vec4 eye_time;
    vec4 origin; // xz, spacing, level
    vec4 grid;   // resolution, depth, wave count
    vec4 scatter;
    vec4 absorption;
    vec4 sun;
    vec4 waves[16];
    vec4 pattern; // what the coordinates of the fine pattern are ahead of world
} frame;
#ifdef ENTRY_vertex
layout(std430,set=0,binding=1) readonly buffer Field {vec4 cells[];};
layout(location=0) out vec3 world;
layout(location=1) out vec3 normal;
layout(location=2) out vec4 surface;
layout(location=3) out vec3 section;
void main() {
    int width = int(frame.grid.x);
    int count = width*int(frame.grid.y);
    int id = int(uint(gl_VertexIndex)%uint(count));
    int layer = int(uint(gl_VertexIndex)/uint(count));
    vec2 anchor = frame.origin.xy+vec2(float(id%width),float(id/width))*frame.origin.z;
    world = vec3(anchor.x,frame.origin.w,anchor.y);
    vec3 dx = vec3(1,0,0);
    vec3 dz = vec3(0,0,1);
    for(int i=0; i<int(frame.grid.w); ++i) {
        vec4 w = frame.waves[2*i];
        vec2 m = frame.waves[2*i+1].xy;
        float angle = w.z*dot(anchor,w.xy)+m.y;
        float s = sin(angle), c = cos(angle);
        world += vec3(w.x*m.x*c, w.w*s, w.y*m.x*c);
        vec3 slope = vec3(-w.x*m.x*s,w.w*c,-w.y*m.x*s)*w.z;
        dx += slope*w.x;
        dz += slope*w.y;
    }
    vec3 area = cross(dz,dx);
    // Ripples are Eulerian: sample at displaced world XZ, not at the anchor.
    vec2 p = clamp((world.xz-frame.origin.xy)/frame.origin.z,vec2(0),frame.grid.xy-1.0);
    ivec2 ij = ivec2(min(p,frame.grid.xy-2.0));
    vec2 f = p-vec2(ij);
    int j = ij.y*width+ij.x;
    vec4 a = cells[j], b = cells[j+1], c = cells[j+width], d = cells[j+width+1];
    vec4 field = mix(mix(a,b,f.x),mix(c,d,f.x),f.y);
    world.y += field.x;
    vec2 gradient = vec2(mix(b.x-a.x,d.x-c.x,f.y),mix(c.x-a.x,d.x-b.x,f.x))/frame.origin.z;
    normal = normalize(area-vec3(gradient.x,0,gradient.y)*area.y);
    surface = vec4(field.yzw, area.y);
    section = vec3(layer==0 ? 0.0 : 1.0, layer==2 ? 1.0 : 0.0,world.y);
    if(layer==2) world.y = frame.origin.w-frame.grid.z;
    gl_Position = frame.clip*vec4(world,1.0);
}
#endif
#ifdef ENTRY_fragment
layout(location=0) in vec3 world;
layout(location=1) in vec3 normal;
layout(location=2) in vec4 surface;
layout(location=3) in vec3 section;
layout(location=0) out vec4 color;

float lattice(vec2 point) {
    vec2 d = abs(fract(point-0.5)-0.5)/max(fwidth(point),vec2(0.0001));
    return 1.0-smoothstep(0.0,1.05,min(d.x,d.y));
}
// Intersecting folds of a refracted light field on a planar bed.
float caustic(vec2 p, float t) {
    vec2 q = p + 0.27*sin(p.yx*2.3+t)+0.12*cos(p*4.9-t);
    float a = sin(q.x*4.4+q.y*1.4+t)+sin(q.y*5.3-t)+cos(q.x*3.1-q.y*3.7);
    return 1.0/(1.0+32.0*a*a);
}
void main() {
    float t = frame.eye_time.w;
    vec3 v = normalize(frame.eye_time.xyz-world*(1.0-frame.sun.w));
    vec3 place = world+frame.pattern.xyz;
    vec2 p = place.xz;
    vec2 fine = cos(p*vec2(25,39)+sin(p.yx*16.0+t)*1.7+t*3.1);
    fine += 0.55*sin(p.yx*74.0+fine*1.3-t*4.2);
    vec3 n = normalize(normal+vec3(fine.x,0,fine.y)*frame.scatter.w*0.24);
    float nv = clamp(dot(n,v),0.0,1.0);
    float fresnel = 0.02037+0.97963*pow(1.0-nv,5.0);
    vec3 reflected = reflect(-v,n);
    vec3 transmitted = refract(-v,n,0.75019);
    float depth = max(0.0,frame.grid.z+world.y-frame.origin.w);
    float path = depth/max(0.18,-transmitted.y);
    vec2 bed = p + transmitted.xz*path;
    vec3 attenuation = exp(-frame.absorption.rgb*path);
    vec3 deep = frame.scatter.rgb;
    float dye = max(surface.y,0.0);
    vec3 glow = vec3(0.018,0.64,0.55)*(1.0-exp(-dye));
    float folds = caustic(bed,t*0.49);
    float ruler = lattice(bed)*frame.absorption.w;
    vec3 sand = vec3(0.036,0.24,0.31)*(0.44+0.87*folds)+vec3(0.11,0.72,0.83)*ruler;
    vec3 through = mix(deep,sand,attenuation)+glow;
    float crest = smoothstep(0.0,0.45,world.y-frame.origin.w);
    through *= 0.54+0.55*max(0.0,dot(n,frame.sun.xyz));
    through += vec3(0.0,0.31,0.29)*crest*(0.5+0.5*n.x);
    float horizon = exp(-abs(reflected.y)*3.7);
    vec3 sky = mix(vec3(0.045,0.12,0.39),vec3(0.55,1.24,1.7),horizon);
    float spec = max(0.0,dot(reflected,frame.sun.xyz));
    sky += vec3(1.0,0.64,0.31)*(1.8*pow(spec,18.0)+40.0*pow(spec,460.0));
    sky += vec3(0.34,0.85,1.0)*pow(max(0.0,dot(reflected,normalize(vec3(0.48,0.28,-0.85)))),55.0)*8.0;
    vec3 rgb = mix(through,sky,fresnel);
    float foam = surface.z+smoothstep(0.46,0.77,1.0-surface.w)+smoothstep(0.65,2.1,abs(surface.x));
    rgb = mix(rgb,vec3(0.79,0.97,1.0),smoothstep(0.04,0.78,foam+fine.x*0.08));
    // Optional cutaway: depth extinction, meniscus and survey graduations.
    vec2 wall = vec2(place.x+place.z,place.y);
    float marks = lattice(wall)*frame.absorption.w;
    float below = max(0.0,section.z-world.y);
    vec3 side = (deep+glow*0.34+vec3(0.008,0.19,0.27)) * exp(-below*1.35);
    side += vec3(0.018,0.31,0.38)*exp(-below*0.8)*(marks*0.38+caustic(wall,t*0.4)*0.3);
    side += vec3(0.16,0.81,0.94)*(exp(-below*54.0)+0.48*exp(-depth*80.0));
    color = vec4(mix(rgb,side,section.x),1.0);
}
#endif
