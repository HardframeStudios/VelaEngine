#version 450
layout(std140,set=0,binding=0) uniform Camera {
    mat4 basis;
    vec4 optics;
    vec4 sunTime;
    vec4 survey; // GM, velocity mode, start of fine population, viewport height
} cam;
#if defined(ENTRY_vertex) || defined(ENTRY_classify)
const float TAU = 6.28318530718;
uint scramble(uint n) {
    n = (n ^ (n >> 16u)) * 0x7feb352du;
    n = (n ^ (n >> 15u)) * 0x846ca68bu;
    return n ^ (n >> 16u);
}
float unit(uint n) { return float(n >> 8u) * (1.0 / 16777216.0); }
float phase(float r) { return cam.sunTime.w * sqrt(cam.survey.x / (r*r*r)); }
// Both stages reconstruct the same body from its ID. The ID is local for
// fine fragments, but the seed is global and remains fixed across window shifts.
struct Body { vec3 local; float size; uint seed; float phi; float radius; float stripes; uint sector; };
Body orbitBody(uint id) {
    vec3 eye = cam.basis[3].xyz;
    uint seed = scramble(id);
    float r, phi, size, height;
    uint sector;
    if (id < uint(cam.survey.z)) {
        float u = unit(seed);
        // Dense B ring, split A ring, tenuous C ring and a narrow F strand.
        if (id < 311296u) { r = mix(92.0,117.58,u); size = 0.196; }
        else if (id < 475136u) { r = mix(122.17,136.44,u); r += step(133.42,r)*0.34; size = 0.159; }
        else if (id < 516096u) { r = mix(74.7,92.0,u); size = 0.115; }
        else { r = mix(140.05,140.42,u); size = 0.105; }
        float longitude = unit(scramble(seed+1u));
        uint band = id<311296u ? 0u : (id<475136u ? 1u : (id<516096u ? 2u : 3u));
        sector = 128u*band+uint(longitude*128.0);
        phi = TAU * longitude + phase(r);
        height = size * 2.58;
    } else {
        // A moving window into a global co-orbiting polar lattice. Hash the
        // wrapped cell, never its screen position. Rows shear at their own
        // Kepler rate; cells enter at zero scale beyond the visible patch.
        uint i = id - uint(cam.survey.z);
        int row = int(length(eye.xz)*25.0) + int(i >> 9u) - 256;
        float orbit = phase((float(row)+0.5)*0.04);
        int column = int(floor((atan(eye.x,eye.z)-orbit)*(16384.0/TAU))) + int(i & 511u)-256;
        sector = 512u+uint(column & 16383)/128u;
        seed = scramble(0x80000000u | (uint(row)*16384u + uint(column & 16383)));
        r = (float(row)+unit(seed))*0.04;
        phi = TAU*(float(column & 16383)+unit(scramble(seed+1u)))/16384.0 + orbit;
        float d = length(vec2(float(int(i >> 9u)-256),float(int(i & 511u)-256)));
        size = 0.017 * (1.0-smoothstep(168.0,254.0,d)) * (1.0-smoothstep(6.0,12.0,eye.y));
        if (r<74.7 || (r>117.58 && r<122.17) || (r>133.42 && r<133.76) || (r>136.78 && (r<140.05 || r>140.42))) size = 0.0;
        height = 0.96;
    }
    uint a = scramble(seed+2u), b = scramble(seed+3u);
    vec3 center = vec3(sin(phi)*r, (unit(a)-0.5)*height, cos(phi)*r);
    float stripes = 0.82 + 0.12*sin(2.4*r+sin(7.0*r)) + 0.08*cos(18.0*r);
    if ((r>98.0 && r<99.5) || (r>124.6 && r<128.2)) stripes *= 0.60;
    size *= stripes * (0.57 + 0.93*unit(b));
    vec3 local = transpose(mat3(cam.basis)) * (center-eye);
    return Body(local,size,seed,phi,r,stripes,sector);
}
#endif
#ifdef ENTRY_classify
layout(local_size_x=128,local_size_y=1,local_size_z=1) in;
layout(std430,set=0,binding=1) buffer Draws { uint commands[]; };
layout(std430,set=0,binding=2) buffer Ids { uvec2 visible[]; };
layout(std430,set=0,binding=3) readonly buffer Materials { uvec4 records[]; };
void main() {
    uint id = gl_GlobalInvocationID.x;
    Body body = orbitBody(id);
    float z = -body.local.z;
    float radius = 2.8*body.size;
    if (radius<=0.0 || z+radius<cam.optics.z || z-radius>cam.optics.w ||
        any(greaterThan(abs(body.local.xy),z*cam.optics.xy+radius*(1.0+cam.optics.xy)))) return;
    float pixels = body.size*cam.survey.w/(max(cam.optics.z,z)*cam.optics.y);
    // Submit demand even on a miss. No geometry appears until a complete
    // disk-backed preview for this orbital sector has reached the atlas.
    atomicMax(commands[32u+body.sector],uint(ceil(pixels)));
    uint tile = records[2u*(1u+body.sector)].x & 0x3fffffffu;
    if (tile==0u) return;
    uint lod = pixels>74.0 ? 3u : (pixels>22.0 ? 2u : (pixels>7.0 ? 1u : 0u));
    // The coarsest bin fits the entire population. Higher bins have bounded
    // storage, and overflow walks down without losing an asteroid.
    while (lod > 0u) {
        uint word = lod*8u;
        uint slot = atomicAdd(commands[word+7u],1u);
        if (slot < commands[word+6u]) {
            visible[commands[word+5u]+slot] = uvec2(id,tile);
            atomicAdd(commands[word+1u],1u);
            return;
        }
        lod--;
    }
    uint index = atomicAdd(commands[1],1u);
    visible[index] = uvec2(id,tile);
}
#endif
#ifdef ENTRY_vertex
layout(location=0) in vec4 direction;
layout(location=1) in uvec2 asteroid;
layout(location=0) out vec3 surface;
layout(location=5) flat out float footprint;
layout(location=1) out vec3 albedo;
layout(location=2) out vec3 stone;
layout(location=3) out vec4 pit;
layout(location=4) flat out uint map;
void main() {
    Body body = orbitBody(asteroid.x);
    map = asteroid.y;
    uint seed = body.seed;
    uint a = scramble(seed+2u), b = scramble(seed+3u), c = scramble(seed+4u);
    vec3 variation = vec3(unit(a<<8u),unit(b<<8u),unit(c));
    vec3 warp = variation*TAU;
    vec3 n = direction.xyz;
    // Seeded axes, shear, contact-binary neck, fracture lobes and an excavated
    // bowl with a raised rim. All levels sample the same continuous surface.
    vec3 axis = normalize(vec3(unit(a<<16u),unit(b<<16u),unit(c<<8u))-0.5);
    float width = 0.21+0.33*unit(c<<16u);

    float x = 3.2*n.x+warp.y, zWave = 3.8*n.z+warp.x;
    vec3 ridge = vec3(4.0,-2.1,3.0);
    float fold = dot(n,ridge)+warp.z;
    float neck = 0.32*smoothstep(0.58,1.0,variation.x)*exp(-9.0*n.x*n.x);
    float relief = 0.98 + 0.14*sin(x)*cos(zWave) + 0.095*cos(fold) - neck;
    // Differentiate the continuous radial surface, not the rasterized
    // triangles. Subpixel faces can have unstable helper-lane derivatives
    // when GPU compaction changes triangle order between identical frames.
    vec3 gradient = vec3(0.0);
    if (direction.w>0.5) {
        float d = length(n-axis)/width;
        float rim = 0.065*exp(-36.0*(d-1.0)*(d-1.0));
        relief += rim-0.22*max(1.0-d*d,0.0);
        relief += 0.059*dot(sin(n.zxy*8.0+warp),cos(n.yzx*5.0-warp));
        relief += 0.029*dot(sin(n*18.0-warp),cos(n.yzx*13.0+warp));
        gradient = vec3(0.448*cos(x)*cos(zWave)+18.0*n.x*neck,0.0,-0.532*sin(x)*sin(zWave))
                 - 0.095*sin(fold)*ridge;
        gradient += (n-axis)*((d<1.0 ? 0.44 : 0.0)-72.0*(d-1.0)*rim/max(d,0.0001))/(width*width);
    }
    vec3 axes = vec3(0.88+0.54*variation.x,0.62+0.42*variation.y,0.72+0.37*variation.z);
    vec3 p = n * relief * axes;
    vec3 normal = (n*(relief+dot(gradient,n))-gradient)/axes;
    float shear = (unit(c<<12u)-0.5)*0.56;
    p.x += p.y*shear;
    normal.y -= normal.x*shear;
    float spin = warp.z + cam.sunTime.w*(unit(b<<11u)-0.5)*0.002;
    float angle = warp.y + body.phi;
    mat2 roll = mat2(cos(spin),sin(spin),-sin(spin),cos(spin));
    mat2 yaw = mat2(cos(angle),sin(angle),-sin(angle),cos(angle));
    p.yz = roll*p.yz;
    p.xz = yaw*p.xz;
    normal.yz = roll*normal.yz;
    normal.xz = yaw*normal.xz;
    surface = normalize(normal);
    footprint = 2.0*max(cam.optics.z,-body.local.z)*cam.optics.y/(body.size*cam.survey.w);
    stone = n;
    pit = vec4(axis,width);
    vec3 local = body.local + transpose(mat3(cam.basis))*(p*body.size);
    float z = cam.optics.z*(cam.optics.w+local.z)/(cam.optics.w-cam.optics.z);
    gl_Position = vec4(local.xy/cam.optics.xy,z,-local.z);
    float frost = clamp(smoothstep(88.0,133.0,body.radius)+0.76*(unit(c<<20u)-0.5),0.0,1.0);
    vec3 tint = mix(vec3(0.72,0.55,0.41),vec3(0.65,0.81,0.98),frost);
    albedo = tint * body.stripes * (0.50 + 0.74*unit(b<<16u));
}
#endif
#ifdef ENTRY_fragment
layout(location=0) in vec3 surface;
layout(location=5) flat in float footprint;
layout(location=1) in vec3 albedo;
layout(location=2) in vec3 stone;
layout(location=3) in vec4 pit;
layout(location=4) flat in uint map;
layout(set=0,binding=1) uniform texture2D preview;
layout(set=0,binding=2) uniform texture2D detail;
layout(location=0) out vec4 color;
vec3 grit(vec3 p) {
    p = fract(p*vec3(0.1031,0.1030,0.0973));
    p += dot(p,p.yxz+33.33);
    return fract((p.xxy+p.yzz)*p.zyx)-0.5;
}
void main() {
    vec3 n = normalize(surface);
    float close = 1.0-smoothstep(0.03,0.25,footprint);
    float grain = 1.0;

    if (close > 0.0) {
        vec3 q = normalize(stone);
        vec3 p = q + 7.0*pit.xyz;
        float d = length(q-pit.xyz)/pit.w;
        vec3 faults = sin(p.yzx*14.0 + 3.0*sin(p.zxy*8.0));
        vec3 chips = sin(p*47.0 + 3.0*faults);
        // Sub-craters: fit each bowl inside its cell so neighboring cells
        // meet at zero height. Roll off below the pixel footprint.
        vec3 cell = 6.0*p;
        vec3 impact = grit(floor(cell));
        float crater = length(fract(cell)-0.5-impact*0.24)/(0.235+impact.z*0.20);
        float ejecta = exp(-42.0*(crater-1.0)*(crater-1.0));
        float basin = max(0.0,1.0-crater*crater);
        float micro = (0.38*ejecta-basin)*(1.0-smoothstep(0.01,0.05,footprint));
        vec3 dust = grit(floor(p*134.0))*(1.0-smoothstep(0.004,0.018,footprint));
        float seam = abs(faults.z + 0.17*chips.y);
        float rim = exp(-52.0*(d-1.0)*(d-1.0));
        // Analytic slope for footprint-filtered sub-craters.
        float slope = -84.0*(crater-1.0)*0.38*ejecta + (crater < 1.0 ? 2.0*crater : 0.0);
        vec3 radial = fract(cell)-0.5-impact*0.24;
        vec3 gradient = radial*(0.102*slope/max(length(radial)*(0.235+impact.z*0.20),0.0001));
        n -= close*(1.0-smoothstep(0.01,0.05,footprint))*(gradient-n*dot(n,gradient));
        n = normalize(n + close*(0.21*faults+0.11*chips+0.36*dust));
        grain += close*(0.44*micro+0.16*faults.x+0.10*chips.y+0.36*dust.z - 0.39*exp(-15.0*seam)
                      + 0.26*rim - 0.39*(1.0-smoothstep(0.6,1.0,d)));
    }
    float sunlight = max(0.0, dot(n,cam.sunTime.xyz));
    vec3 bounce = vec3(0.078,0.138,0.24) * (0.74+0.4*n.y);
    uint index = (map & 0x00ffffffu)-1u;
    bool fine = (map & 0x20000000u)!=0u;
    uint side = 1u << ((map>>24u)&31u);
    uint width = uint(fine ? textureSize(detail,0).x : textureSize(preview,0).x);
    uint cols = max(1u,width/side);
    ivec2 origin = ivec2(uvec2(index%cols,index/cols)*side);
    ivec2 texel = origin+ivec2(clamp(stone.xy*0.5+0.5,0.0,0.99999)*float(side));
    vec3 ice = fine ? texelFetch(detail,texel,0).rgb : texelFetch(preview,texel,0).rgb;
    color = vec4(mix(vec3(1.0),ice*1.55,0.38)*grain*albedo * (bounce + vec3(1.32,1.17,1.02)*sunlight),1.0);
}
#endif
