#version 450
layout(std140,set=0,binding=0) uniform Frame {
    mat4 clip;
    mat4 light;
    vec4 eye;        // time
    vec4 sun;        // shadow texel size
    vec4 bait;       // cursor active
    vec4 blast;      // seconds since impact
    vec4 screen;     // inverse size, link length, bead radius
    vec4 boxes[66];  // two floor slots, then two per obstacle (MAX_BLOCKS = 32)
} frame;
struct Bead {
    vec4 center;   // xyz, tint
    vec4 tangent;  // xyz, solved local length
    vec4 right;    // xyz, frequency * 0.1
};
layout(std430,set=0,binding=1) readonly buffer Spine { Bead data[]; } spine;

#ifdef STAGE_VERTEX
vec3 safe_unit(vec3 v, vec3 fallback) {
    float length_squared = dot(v, v);
    return length_squared > 1.0e-12 ? v * inversesqrt(length_squared) : fallback;
}
#if defined(ENTRY_skin_vs) || defined(ENTRY_room_vs)
layout(location=0) out vec3 position;
layout(location=1) out vec3 normal;
layout(location=2) out vec3 coord;
layout(location=3) out vec3 axis;
#endif
#if defined(ENTRY_skin_vs) || defined(ENTRY_skin_depth)
void main(){
    int ring = int(gl_VertexIndex) / 8;
    int step = clamp(ring - 2, 0, 26);
    // 14 beads per instance (POINTS); keep in sync with physics::crawlers::POINTS.
    int i = int(gl_InstanceIndex) * 14 + step / 2;
    Bead a = spine.data[i];
    Bead b = spine.data[i + (step & 1)];
    vec3 tangent = safe_unit(a.tangent.xyz + b.tangent.xyz, a.tangent.xyz);
    vec3 up = safe_unit(cross(tangent, a.right.xyz + b.right.xyz), cross(tangent, a.right.xyz));
    vec3 right = cross(up, tangent);
    float angle = float(int(gl_VertexIndex) & 7) * 0.78539816;
    vec3 radial = right * cos(angle) + up * sin(angle);
    // Hermite midpoint between adjacent beads; the linear parts cancel at bead rings.
    vec3 center = (a.center.xyz + b.center.xyz) * 0.5
        + (a.tangent.xyz * a.tangent.w - b.tangent.xyz * b.tangent.w) * 0.125;
    float u = float(step) * 0.5;
    // Solved local bead lengths drive a mild volume-preserving thickness change.
    float local = (a.tangent.w + b.tangent.w) * 0.5;
    float stretch = clamp(local / max(frame.screen.z, 1.0e-4), 0.25, 4.0);
    float volume = mix(1.0, inversesqrt(stretch), 0.55);
    float radius = frame.screen.w * (0.86 + 0.15 * a.right.w) * (1.0 - 0.42 * smoothstep(8.0, 13.0, u));
    radius *= 1.0 + 0.105 * exp(-4.0 * (u - 3.4) * (u - 3.4));
    radius *= clamp(volume, 0.8, 1.2);
    float cap = float(ring - step - 2) * 0.78539816;
    vec3 n = radial * cos(cap) + tangent * sin(cap);
    vec3 p = center + n * radius;
#ifdef ENTRY_skin_vs
    position = p;
    normal = n;
    axis = tangent;
    coord = vec3(u + cap * 0.36, a.center.w, a.right.w);
    gl_Position = frame.clip * vec4(p, 1.0);
#else
    gl_Position = frame.light * vec4(p, 1.0);
#endif
}
#endif
#if defined(ENTRY_room_vs) || defined(ENTRY_room_depth)
void main(){
    int face = int(gl_VertexIndex) / 6;
    int k = int(gl_VertexIndex) % 6;
    int c = k < 3 ? k : 6 - k;
    vec2 xy = vec2(c == 1 || c == 3 ? 1.0 : -1.0, c >= 2 ? 1.0 : -1.0);
    int j = face / 2;
    vec3 n = vec3(0.0);
    n[j] = (face & 1) == 1 ? 1.0 : -1.0;
    vec3 corner = n;
    corner[(j + 1) % 3] = xy.x;
    corner[(j + 2) % 3] = xy.y;
    vec3 halfSize = frame.boxes[2 * int(gl_InstanceIndex) + 1].xyz;
    vec3 p = frame.boxes[2 * int(gl_InstanceIndex)].xyz + corner * halfSize;
#ifdef ENTRY_room_vs
    position = p;
    normal = n;
    coord = corner;
    axis = halfSize;
    gl_Position = frame.clip * vec4(p, 1.0);
#else
    gl_Position = frame.light * vec4(p, 1.0);
#endif
}
#endif
#endif

#ifdef STAGE_FRAGMENT
layout(set=1,binding=0) uniform texture2D shadow_map;
layout(set=1,binding=1) uniform samplerShadow shadow_sampler;
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in vec3 coord;
layout(location=3) in vec3 axis;
layout(location=0) out vec4 color;

float visibility(vec3 p,vec3 n){
    vec3 q = (frame.light*vec4(p+n*0.008,1.)).xyz;
    vec2 uv = q.xy*vec2(0.5,-0.5)+0.5;
    vec2 d = vec2(1.25,0.5)*frame.sun.w;
    vec2 e = vec2(-d.y,d.x);
    float z = q.z+0.00036;
    return 0.25*(texture(sampler2DShadow(shadow_map,shadow_sampler),vec3(uv+d,z))
               +texture(sampler2DShadow(shadow_map,shadow_sampler),vec3(uv-d,z))
               +texture(sampler2DShadow(shadow_map,shadow_sampler),vec3(uv+e,z))
               +texture(sampler2DShadow(shadow_map,shadow_sampler),vec3(uv-e,z)));
}
float hash(vec2 p){
    vec3 q = fract(p.xyx*vec3(0.1031,0.1030,0.0973));
    q += dot(q,q.yzx+33.33);
    return fract((q.x+q.y)*q.z);
}
float noise(vec2 p){
    vec2 f = fract(p), i = floor(p);
    f = f*f*(3.-2.*f);
    return mix(mix(hash(i),hash(i+vec2(1.,0.)),f.x),mix(hash(i+vec2(0.,1.)),hash(i+1.),f.x),f.y);
}
float shine(vec3 n,vec3 h,float power){return pow(max(dot(n,h),0.),power);}
vec4 finish(vec3 rgb){
    vec2 uv = gl_FragCoord.xy*frame.screen.xy-0.5;
    rgb *= 1.18 - 1.02*dot(uv,uv);
    float haze = smoothstep(6.,18.,distance(frame.eye.xyz,position)-frame.boxes[0].w);
    rgb = mix(rgb,vec3(0.025,0.042,0.055),haze);
    rgb = rgb*(2.51*rgb+0.03)/(rgb*(2.43*rgb+0.59)+0.14);
    return vec4(rgb+(hash(gl_FragCoord.xy)-0.5)*0.003,1.);
}
#ifdef ENTRY_skin_fs
void main(){
    vec3 v = normalize(frame.eye.xyz-position);
    vec3 n = normalize(normal);
    float u = coord.x;
    // Fine annuli, rolled off at distance instead of shimmering at grazing angles.
    float width = fwidth(u);
    float wave = 23.*u+coord.y*15.;
    float visible = 1.-smoothstep(0.04,0.24,width);
    float band = smoothstep(2.6,2.85,u)*(1.-smoothstep(3.8,4.05,u));
    n = normalize(n+axis*(0.085*visible*sin(wave)*(1.-band)));
    float lit = visibility(position,n);
    vec3 key = frame.sun.xyz;
    float wrap = max(0.,(dot(n,key)+0.36)*0.735);
    float fresnel = pow(1.-clamp(dot(n,v),0.,1.),3.);
    vec3 rim = normalize(vec3(0.74,0.43,-0.72));
    float edge = max(dot(n,rim),0.);
    vec3 base = mix(vec3(0.155,0.008,0.028),vec3(0.66,0.106,0.155),coord.y*coord.y);
    base *= 0.9+0.14*sin(1.7*u+coord.y*30.)+0.06*visible*cos(wave);
    base = mix(base,vec3(0.61,0.14,0.155),0.37*band);
    base *= 0.58+0.42*smoothstep(-0.3,1.65,u);
    vec3 diffuse = base*(vec3(0.18,0.09,0.14)*(0.5+0.5*n.y) + vec3(1.32,1.09,0.91)*wrap*lit + vec3(0.25,0.13,0.21)*edge);
    vec3 h = normalize(v+key);
    float film = shine(n,h,118.) + shine(n,h,23.)*0.17;
    vec3 spec = vec3(1.45,1.17,1.07)*film*lit;
    spec += vec3(0.50,0.78,1.0)*(shine(n,normalize(v+rim),84.)*0.8 + fresnel*edge*0.26);
    spec += vec3(0.36,0.39,0.45)*shine(n,normalize(v+vec3(-0.14,0.99,0.08)),155.);
    color = finish(diffuse+spec*(0.45+0.55*lit)*(0.6+0.4*coord.z));
}
#endif
#ifdef ENTRY_room_fs
void main(){
    vec3 v = normalize(frame.eye.xyz-position);
    vec3 n = normal;
    vec2 uv = abs(n.y)>0.5 ? position.xz : vec2(position.x+position.z,position.y);
    vec2 du = max(fwidth(uv),vec2(0.0001));
    float silt = noise(uv*3.2)*0.52+noise(uv*14.)*0.28+noise(uv*87.)*0.2;
    float wet = smoothstep(0.42,0.65,silt*0.33+noise(uv*0.98)*0.67);
    vec2 tile = (uv+0.5)/1.4;
    vec2 seam = abs(fract(tile+0.5)-0.5)*1.4;
    vec2 cracks = smoothstep(vec2(0.001),du+0.004,seam);
    float grout = cracks.x*cracks.y;
    vec3 base = vec3(0.104,0.132,0.152)*(0.46+0.83*silt+0.12*hash(floor(tile)));
    vec3 emission = vec3(0.);
    if(axis.x>10.){
        // Painted perimeter and recessed runway markers on the containment floor.
        float lane = abs(max(abs(uv.x)-5.,abs(uv.y)-3.55));
        float stripe = 1.-smoothstep(0.018,0.03,lane);
        float dash = step(0.56,fract((uv.x+uv.y)*3.));
        base = mix(base,vec3(0.62,0.29,0.07),stripe*(0.52+0.35*dash));
        float lamp = abs(abs(uv.y)-3.25);
        emission += vec3(0.18,0.65,0.74)*(1.-smoothstep(0.008,0.024,lamp))*step(0.65,fract(uv.x*0.5));
        base *= (0.34+0.66*grout)*(1.-wet*0.32);
    } else {
        vec3 border = (1.-abs(coord))*axis+abs(n);
        float d = min(min(border.x,border.y),border.z);
        n = normalize(n + sign(coord)*(1.-smoothstep(vec3(0.),vec3(0.018),border))*0.55);
        float strip = abs(position.y-2.*axis.y+0.14);
        base *= 1.35+0.5*n.y;
        base *= 0.45+0.55*smoothstep(0.004,0.011,abs(d-0.07));
        if(normal.y==0.){
            base *= 0.5+0.5*smoothstep(0.027,0.039,strip);
            emission += vec3(0.22,0.78,0.84)*(1.-smoothstep(0.006,0.015,strip))*smoothstep(0.05,0.09,d);
            emission += vec3(0.06,0.15,0.18)*exp(-strip*22.);
        }
    }
    float lit = visibility(position,n);
    vec3 h = normalize(v+frame.sun.xyz);
    vec3 sheen = vec3(0.44,0.61,0.71)*shine(n,h,19.+wet*70.)*(0.42+0.42*wet);
    vec3 rgb = base*(vec3(0.19,0.26,0.34)+max(0.,dot(n,frame.sun.xyz))*lit*vec3(0.75,0.7,0.62)) + lit*sheen + emission;
    if(n.y>0.95){
        float r = distance(position,frame.bait.xyz);
        float ring = abs(r-0.23-0.04*sin(frame.eye.w*6.));
        rgb += vec3(0.07,0.81,0.69)*frame.bait.w*(exp(-5.*r)+1.-smoothstep(0.005,0.022,ring));
        float wave = abs(distance(position,frame.blast.xyz)-frame.blast.w*10.);
        rgb += vec3(1.,0.29,0.1)*exp(-wave*17.)*max(0.,1.-1.6*frame.blast.w);
    }
    color = finish(rgb);
}
#endif
#endif
