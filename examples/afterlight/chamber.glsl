#version 450
// A bubble chamber in a solenoidal field. Coordinates in metres, +Z toward
// the observation window, B along -Z. Color is scene-linear.
layout(std140,set=0,binding=0) uniform Camera {
    mat4 clip;
    mat4 world;
    vec4 eye_time;
    vec4 sensor; // extent, tesla, seconds since collision (slow motion)
    vec4 event;  // vertex, pulse energy
} f;

const float TAU = 6.283185307;
const vec3 ice = vec3(0.025,0.58,1.0);
const vec3 fire = vec3(1.0,0.24,0.028);
float hash(float x) {
    float a = fract(x*0.1031);
    a *= a+33.33;
    return fract(a*(a+a));
}
vec2 polar(float a) { return vec2(cos(a),sin(a)); }

#ifdef ENTRY_plate_vs
void main() {
    vec2 p = vec2(float((gl_VertexIndex<<1)&2),float(gl_VertexIndex&2));
    gl_Position = vec4(p*2.0-1.0,0.0,1.0);
}
#endif
#ifdef ENTRY_raw_fs
layout(set=1,binding=0) uniform texture2D raw_tex;
layout(location=0) out vec4 raw_color;
void main() { raw_color = vec4(texelFetch(raw_tex,ivec2(gl_FragCoord.xy),0).rgb,1.0); }
#endif

#ifdef ENTRY_plate_fs
layout(location=0) out vec4 plate;
layout(location=1) out float plate_z;

float stripe(float x,float width,float aa) {
    return 1.0-smoothstep(width,width+aa,abs(x));
}

// Machined annuli, copper windings, sector gaps and two banks of readout diodes.
vec3 detector(vec2 p, float r, float origin, float px) {
    float u = atan(p.y,p.x)/TAU+0.5;
    float az = u*TAU;
    float radial = r-origin;
    float sector = floor(u*48.0);
    float part = fract(u*48.0);
    float grain = hash(sector+origin);
    float gap = smoothstep(0.016,0.038,min(part,1.0-part));
    float light = 0.28+0.3*sin(3.0*az)+0.21*cos(7.0*az+radial);
    float rib = stripe(fract(radial*6.0)-0.5,0.28,px*5.0);
    vec3 steel = vec3(0.045,0.105,0.16)*(0.85+0.75*grain);
    vec3 c = steel*max(0.07,light)*(0.32+0.68*rib)*gap;
    c += vec3(0.19,0.32,0.4)*stripe(radial,0.012,px)*gap;
    float tick = stripe(fract(u*240.0)-0.5,0.038,0.07);
    float major = step(0.85,part);
    c += ice*0.35*tick*step(radial,0.13+0.13*major)*gap;
    float cover = stripe(radial-0.43,0.082,px);
    c = mix(c,vec3(0.006,0.012,0.025),cover);
    float slot = stripe(part-0.5,0.29,0.025);
    float power = 0.1+0.9*smoothstep(0.2,0.85,grain);
    vec3 diode = mix(ice,fire,step(0.87,grain));
    c += diode*slot*power*(stripe(radial-0.44,0.016,px)*2.0+0.08*cover);
    float winding = stripe(fract(radial*17.0)-0.5,0.1,px*10.0);
    c += fire*gap*winding*stripe(radial-0.85,0.16,px)*max(0.0,light)*0.36;
    c += ice*gap*stripe(radial-1.19,0.007,px)*power;
    float bolt = length(vec2((part-0.16)*0.85,radial-0.64));
    c += vec3(0.14,0.21,0.26)*stripe(bolt-0.034,0.005,px);
    return c;
}

void main() {
    vec2 ndc = gl_FragCoord.xy/f.sensor.xy*vec2(2.0,-2.0)+vec2(-1.0,1.0);
    vec4 h = f.world*vec4(ndc,0.5,1.0);
    vec3 eye = f.eye_time.xyz;
    vec3 ray = normalize(h.xyz/h.w-eye);
    float t = f.eye_time.w;
    // Intersect the far side of the cylindrical barrel and either endcap.
    // Look through the near wall so the vertex stays visible at any orbit.
    float radial2 = max(dot(ray.xy,ray.xy),1e-7);
    float projection = dot(ray.xy,eye.xy);
    float wall = (sqrt(max(0.0,projection*projection+radial2*(10.6*10.6-dot(eye.xy,eye.xy))))-projection)/radial2;
    float axial = max(1e-6,abs(ray.z));
    float z = eye.z*sign(ray.z);
    float cap = (5.8-z)/axial;
    bool barrel = cap <= 0.0 || cap > wall;
    vec3 hit = eye+ray*(barrel ? wall : cap);
    float r = length(hit.xy);
    float px = max(0.001,14.0/f.sensor.y);
    // Backlit calibration graticule on the rear window.
    vec2 grid = abs(fract(hit.xy+0.5)-0.5);
    float crosshair = stripe(min(grid.x,grid.y),0.003,px)*stripe(max(grid.x,grid.y),0.085,px);
    float rings = stripe(fract(r+0.5)-0.5,0.002,px);
    vec3 c = vec3(0.0017,0.004,0.011)+vec3(0.006,0.027,0.048)*(crosshair+0.18*rings);
    c += ice*0.023*exp2(-abs(r-4.8)*3.0);
    if (barrel) {
        float winding = abs(hit.z);
        c = detector(hit.xy,winding,1.5*floor(winding/1.5),px)*0.46;
        c += ice*0.25*exp2(-25.0*winding);
    }
    // Only shade the closest visible layer of silicon readout.
    for (int i=2;i>=0;i--) {
        float k = float(i);
        float depth = (5.1-1.55*k-z)/axial;
        if (depth <= 0.0 || depth > wall) { continue; }
        vec3 q = eye+ray*depth;
        float radius = length(q.xy);
        float bore = 4.65+k*1.64;
        if (radius >= bore) {
            hit = q;
            c = detector(q.xy,radius,bore,px)*(0.45+0.22*k);
            break;
        }
    }
    // Light through the coolant and a pulsed, narrow incoming beam.
    float vapor = sin(hit.x*1.7+t*0.23)+sin(hit.y*2.2+sin(hit.x*0.75)-t*0.16);
    c += vec3(0.002,0.013,0.021)*(1.2+0.35*vapor)*exp2(-0.035*r*r);
    // Closest approach of this ray to the finite beam and the flash.
    vec3 v = eye-f.event.xyz;
    vec3 transverse = v-dot(v,ray)*ray;
    float dist = length(transverse);
    vec3 beam = normalize(vec3(0.974,0.226,0.0));
    vec3 projected = beam-dot(beam,ray)*ray;
    float a = clamp(dot(transverse,projected)/max(1e-6,dot(projected,projected)),-9.9,9.9);
    float b = length(transverse-a*projected);
    float pulse = f.event.w;
    float incoming = abs(a)-8.0*(8.0-f.sensor.w);
    float power = 0.12+0.75*pulse+6.0*exp2(-abs(incoming)*5.0);
    c += ice*exp2(-abs(incoming)*3.0-b*11.0);
    c += vec3(0.09,0.48,1.0)*power*(4.0*exp2(-b*280.0)+0.21*exp2(-b*22.0));
    c += vec3(1.0,0.5,0.16)*pulse*(58.0*exp2(-dist*29.0)+0.45*exp2(-dist*3.6));
    c += vec3(0.12,0.41,0.8)*exp2(-abs(dist-f.sensor.w*2.3)*33.0-2.0*f.sensor.w);
    vec4 clip = f.clip*vec4(hit,1.0);
    // The flash is a light source, not an occluder for the optical flare.
    plate_z = dist < 0.16 ? 0.0 : max(0.0,clip.z/clip.w);
    plate = vec4(c,1.0);
}
#endif

#ifdef ENTRY_track_vs
layout(location=0) out vec4 trail;
layout(location=1) out vec4 profile;
void main() {
    float id = float(gl_InstanceIndex);
    bool shower = id >= 112.0;
    float s = float(gl_VertexIndex>>1)/(shower ? 64.0 : 256.0);
    float side = float(gl_VertexIndex&1)*2.0-1.0;
    float cycle = floor(f.eye_time.w/8.0);
    float seed = id+mod(cycle*193.0,1024.0);
    float a = hash(seed+11.73);
    float b = hash(seed+63.1);
    float j = hash(seed+135.2);
    float age = f.sensor.w;
    bool hero = id < 14.0;
    bool jet = id >= 50.0 && !shower;
    float sign_q = (gl_InstanceIndex&1)==0 ? -1.0 : 1.0;
    float phi = hero ? id*2.399963+0.22+cycle*0.78 : TAU*a;
    if (jet) { phi = 0.49+cycle*0.78+(a-0.5)*0.52+step(0.5,j)*3.141593; }
    // pT [GeV/c] = 0.2998 |q/e| B [T] R [m]. A toy energy loss law
    // pT(theta) = pT0 exp(-k theta) gives a logarithmic spiral. Integrate
    // d(x,y)/dtheta = R(theta) (cos phi, sin phi) in closed form.
    float pt = hero ? 0.55+1.3*b : (jet ? 1.6+6.0*b : 0.12+1.65*b);
    if (shower) { pt = 0.22+4.4*b*b; }
    float radius = pt/(0.2998*f.sensor.z);
    float loss = jet ? 0.033 : 0.085+0.12*j;
    float end_angle = min(17.0, (jet ? 7.2 : 14.0)/radius);
    float progress = min(1.0,age*(0.28+0.21*a)*(jet ? 1.9 : 1.0));
    // A spray of short secondaries, with a much wider distribution of pZ.
    if (shower) {
        end_angle = min(7.0,(1.3+5.2*j)/radius);
        progress = min(1.0,age*(0.25+0.58*b));
    }
    float theta = s*end_angle*progress;
    float decay = exp(-loss*theta);
    vec2 tangent = polar(phi+sign_q*theta);
    vec2 delta = decay*tangent-polar(phi);
    vec2 xy = radius*(-loss*delta+sign_q*vec2(delta.y,-delta.x))/(1.0+loss*loss);
    float arc = radius*(1.0-decay)/loss;
    float pitch = (hash(seed+0.85)-0.5)*(shower ? 1.65 : (jet ? 0.18 : 0.52));
    vec3 point = f.event.xyz+vec3(xy,pitch*arc);
    vec4 clip = f.clip*vec4(point,1.0);
    vec4 axis = f.clip*vec4(tangent,pitch,0.0);
    vec2 screen = (axis.xy*clip.w-axis.w*clip.xy)*f.sensor.xy;
    vec2 normal = vec2(-screen.y,screen.x)/max(length(screen),1e-5);
    float width = (hero ? 3.4 : (shower ? 1.28 : (jet ? 1.35 : 2.15)))*max(0.8,f.sensor.y/900.0);
    clip.xy += side*normal*width*2.0*clip.w/f.sensor.xy;
    gl_Position = clip;
    vec3 tint = sign_q < 0.0 ? mix(ice,vec3(0.29,0.09,1.0),j*j) : mix(fire,vec3(1.0,0.72,0.2),j*j);
    float intensity = hero ? 2.3+2.4*j : (jet ? 0.38 : 0.76)*(.3+b);
    float fade = (1.0-smoothstep(4.6+1.5*j,7.94,age))*smoothstep(0.0,0.7,arc);
    if (shower) {
        // Sparse ionization rather than a solid fan of lines. Keep a bright
        // head and a few glowing beads right back to the collision.
        intensity = 0.34+0.57*b;
        fade *= smoothstep(0.1,1.2,arc);
    }
    trail = vec4(tint*intensity*fade,side);
    profile = vec4(arc,s,id+0.5,progress);
}
#endif
#ifdef ENTRY_track_fs
layout(location=0) in vec4 trail;
layout(location=1) in vec4 profile;
layout(location=0) out vec4 ions;
layout(location=1) out float ion_z;
void main() {
    float x = trail.w*trail.w;
    float arc = profile.x;
    float segment = arc*21.0+profile.z;
    float grain = hash(floor(segment));
    float bead = exp2(-26.0*pow(abs(fract(segment)-0.5),2.0));
    float core = exp2(-17.0*x);
    float end = exp2(-abs(1.0-profile.y)*110.0);
    float w = (0.31+grain*grain*bead*2.6)*core+0.065*exp2(-3.5*x);
    bool shower = profile.z >= 112.0;
    if (shower) { w = step(0.76,grain)*bead*core*1.4; }
    w += (4.5-3.8*smoothstep(0.92,1.0,profile.w))*end*exp2(-4.0*x);
    vec3 c = trail.rgb*w;
    ions = vec4(c,0.0);
    ion_z = max(c.r,max(c.g,c.b)) > 0.012 && arc > 0.16 ? gl_FragCoord.z : 0.0;
}
#endif

#ifdef ENTRY_dust_vs
layout(location=0) out vec2 local;
layout(location=1) out vec4 dust;
void main() {
    float id = float(gl_InstanceIndex);
    float t = f.eye_time.w;
    vec3 center = vec3(14.0*hash(id+101.5)-7.0,10.0*hash(id+90.1)-5.0,8.0*hash(id+77.1)-4.0);
    center.y = mod(center.y+0.09*t,10.0)-5.0;
    center.x += 0.09*sin(t*0.45+id);
    vec4 clip = f.clip*vec4(center,1.0);
    local = vec2(float(gl_VertexIndex&1),float(gl_VertexIndex>>1))*2.0-1.0;
    float defocus = 1.0-smoothstep(2.0,5.5,clip.w);
    float size = (0.9+1.8*hash(id+10.7)+9.0*defocus)*max(0.8,f.sensor.y/900.0);
    clip.xy += local*size*2.0*clip.w/f.sensor.xy;
    gl_Position = clip;
    float sparkle = hash(id+5.1);
    dust = vec4(mix(ice,fire,step(0.76,sparkle))*(0.055+1.6*pow(sparkle,9.0))/(size*size),defocus);
}
#endif
#ifdef ENTRY_dust_fs
layout(location=0) in vec2 local;
layout(location=1) in vec4 dust;
layout(location=0) out vec4 motes;
layout(location=1) out float mote_z;
void main() {
    float r = dot(local,local);
    float lens = (0.4+r)*(1.0-smoothstep(0.64,1.0,r));
    motes = vec4(dust.rgb*mix(exp2(-6.0*r),lens,dust.w),0.0);
    mote_z = 0.0;
}
#endif
