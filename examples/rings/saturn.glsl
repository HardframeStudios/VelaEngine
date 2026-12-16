#version 450
// One analytic background and thin-sheet dust pass, composited against the
// same reversed-Z depth as the individually streamed ice fragments.
#ifdef ENTRY_vertex
layout(location=0) out vec2 uv;
void main() {
    uint i = uint(gl_VertexIndex);
    vec2 p = vec2(float((i & 1u) << 1u), float(i & 2u));
    uv = vec2(p.x, 1.0 - p.y);
    gl_Position = vec4(2.0 * p - 1.0, 0.0, 1.0);
}
#endif
#ifdef ENTRY_fragment
layout(location=0) in vec2 uv;
layout(location=0) out vec4 color;
layout(std140,set=0,binding=0) uniform Camera {
    mat4 basis;
    vec4 optics;
    vec4 sunTime;
    vec4 survey; // GM (Mm³/s²), velocity map, instruments, reserved
} cam;
layout(set=0,binding=1) uniform texture2D scene_depth;
layout(set=0,binding=2) uniform texture2D ice;
const float R = 60.268;
const vec3 stretch = vec3(1.0, 60.268 / 54.364, 1.0);

float hash(vec2 p) {
    vec3 q = fract(p.xyx * vec3(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}
float noise(vec2 p) {
    vec2 a = floor(p), f = fract(p);
    f = f*f*(3.0-2.0*f);
    return mix(mix(hash(a),hash(a+vec2(1,0)),f.x),mix(hash(a+vec2(0,1)),hash(a+1.0),f.x),f.y);
}
float clouds(vec2 p) {
    mat2 rot = mat2(1.6,1.2,-1.2,1.6);
    float n = 0.53 * noise(p);
    p = rot*p + 11.3; n += 0.26 * noise(p);
    p = rot*p + 12.5; n += 0.14 * noise(p);
    return n + 0.07*noise(rot*p);
}
float line(float x, float width) { return exp(-abs(x)/width); }
float band(float r, float start, float end, float blur) {
    return smoothstep(start-blur,start+blur,r)*(1.0-smoothstep(end-blur,end+blur,r));
}
// Radial optical depth. Smooth out fine ringlets when the footprint grows.
float rings(float r, float blur) {
    float b = band(r,92.0,117.58,blur);
    float a = band(r,122.17,136.78,blur)*(1.0-band(r,133.42,133.76,blur)*0.96);
    float veil = 0.17*band(r,74.7,92.0,blur) + 0.07*band(r,117.7,122.0,blur);
    float depth = 1.38*b + a*0.60 + veil + band(r,140.05,140.42,blur)*0.75;
    depth *= 1.0 - 0.43*band(r,124.6,128.2,blur) - 0.27*band(r,105.0,108.2,blur);
    float fine = mix(noise(vec2(9.0*r,21.0)),0.5,smoothstep(0.03,0.2,blur));
    float fibers = 0.23 + 0.38*noise(vec2(0.55*r,2.0)) + 0.46*noise(vec2(2.5*r,0.0)) + 0.6*fine;
    return depth * fibers * (1.0-0.65*band(r,98.0,99.5,blur));
}
float eclipse(vec3 p, vec3 sun) {
    vec3 v = normalize(sun*stretch), o = p*stretch;
    return smoothstep(R-0.6,R+0.6,length(o-min(0.0,dot(o,v))*v));
}
// Show the speed of circular test particles and the evolving shape of
// initially radial lines of particles (differential rotation, not rigid spokes).
vec3 velocityMap(vec3 p, float r) {
    float v = sqrt(cam.survey.x/r);
    float u = clamp((v*1000.0 - 16.5)/4.0,0.0,1.0);
    vec3 tint = mix(vec3(0.035,0.15,0.95),vec3(0.015,0.95,0.84),min(2.0*u,1.0));
    tint = mix(tint,vec3(1.0,0.26,0.04),max(2.0*u-1.0,0.0));
    float phase = atan(p.x,p.z) - cam.sunTime.w*v/r;
    float streak = fract(phase*12.0/6.2831853);
    return tint + vec3(0.85)*exp(120.0*(streak-1.0));
}
vec3 starfield(vec3 dir) {
    vec2 sky = vec2(atan(dir.x, -dir.z), asin(dir.y));
    float haze = clouds(sky*4.8);
    float w = sky.y + 0.48*sky.x - 0.41 + 0.35*(haze-0.5);
    float dust = clouds(sky*12.0+3.0*haze);
    vec3 c = vec3(0.0007,0.0018,0.0055) + vec3(0.002,0.005,0.012)*haze;
    c += line(w,0.19)*dust*dust*mix(vec3(0.025,0.108,0.19),vec3(0.12,0.061,0.084),haze);
    for(int i=0;i<3;++i) {
        float grid = 49.0*exp2(float(i));
        vec2 p = sky*grid;
        vec2 k = floor(p);
        float v = hash(k);
        vec2 offset = 0.22 + 0.56*vec2(hash(k+1.7),hash(k-4.9));
        vec2 d = (fract(p)-offset)*1000.0/grid;
        float r2 = dot(d,d);
        float light = smoothstep(0.91,1.0,v) * (0.95/(1.0+float(i)));
        float point = exp(-r2*1.65);
        if(i==0) point += 0.105*exp(-r2*0.13) + 0.2*exp(-abs(d.x*d.y)*10.0-0.15*r2);
        c += point*light*mix(vec3(0.57,0.77,1.0),vec3(1.0,0.72,0.5),hash(k+2.0));
    }
    return c;
}
vec3 atmosphere(vec3 p, vec3 n, vec3 ray, vec3 sun) {
    float lat = p.y/54.364;
    float angle = atan(p.x,p.z) - cam.sunTime.w*0.000164;
    // Zonal advection with turbulent shear between the cloud belts.
    vec2 flow = vec2(sin(angle)*9.0+cos(angle)*5.0,lat*54.0);
    float swirl = clouds(flow+vec2(2.0*sin(lat*42.0),0.0));
    float y = lat + 0.011*(swirl-0.5) + 0.003*(noise(flow*5.0)-0.5);
    float zones = noise(vec2(14.0*y,7.0))*0.52 + noise(vec2(59.0*y,3.0))*0.28
        + noise(vec2(174.0*y,0.0))*0.12 + noise(vec2(392.0*y,5.0))*0.08;
    vec3 albedo = mix(vec3(0.36,0.16,0.085),vec3(1.1,0.91,0.63),smoothstep(0.18,0.75,zones));
    albedo = mix(albedo,vec3(0.98,0.78,0.52),0.55*line(y,0.14));
    albedo = mix(albedo,vec3(0.25,0.39,0.48),smoothstep(0.5,0.99,abs(y))*0.86);
    albedo *= 0.90+0.20*swirl;
    float lit = dot(n,sun);
    float limb = clamp(1.0+dot(n,ray),0.0,1.0);
    float shadow = 1.0;
    if(p.y<0.0) {
        float r = length(p.xz - p.y * sun.xz/sun.y);
        shadow = 0.06+0.94*exp(-rings(r,0.18)/sun.y);
    }
    vec3 surface = albedo * pow(max(lit,0.0),0.63) * shadow * 1.22;
    surface += vec3(0.009,0.025,0.058)*(0.4+0.6*abs(n.y))*albedo;
    vec3 rim = mix(vec3(0.055,0.24,0.49),vec3(0.58,0.90,1.0),smoothstep(-0.18,0.48,lit));
    return surface + rim*(0.13*pow(limb,3.0)+0.91*pow(limb,13.0))*(0.48+0.52*shadow);
}
void main() {
    vec2 ndc = vec2(2.0*uv.x-1.0,1.0-2.0*uv.y);
    vec3 local = vec3(ndc*cam.optics.xy,-1.0);
    vec3 ray = normalize((cam.basis*vec4(local,0.0)).xyz);
    vec3 eye = cam.basis[3].xyz;
    vec3 sun = cam.sunTime.xyz;
    ivec2 size = textureSize(ice,0);
    ivec2 pixel = clamp(ivec2(uv*vec2(size)),ivec2(0),size-1);
    float z = texelFetch(scene_depth,pixel,0).r;
    float nearZ = cam.optics.z, farZ = cam.optics.w;
    float dist = z > 0.0 ? nearZ*farZ*length(local)/(nearZ+z*(farZ-nearZ)) : 1e5;
    vec3 ro = eye*stretch, rd = ray*stretch;
    float t = -dot(ro,rd)/dot(rd,rd);
    vec3 closest = ro+t*rd;
    float altitude = length(closest)-R;
    float hit = t-sqrt(max(0.0,R*R-dot(closest,closest))/dot(rd,rd));
    float plane = -eye.y/min(-0.00001,ray.y);
    vec3 sheet = eye+ray*plane;
    float r = length(sheet.xz);
    float blur = clamp(0.46*fwidth(r),0.013,0.65);
    vec3 c;
    if(t>0.0 && altitude<=0.0 && hit<dist) {
        dist = hit;
        vec3 p = eye+ray*hit;
        c = atmosphere(p,normalize(p*stretch*stretch),ray,sun);
    } else if(z>0.0) {
        vec3 p = eye+ray*dist;
        vec3 rock = texelFetch(ice,pixel,0).rgb;
        if(cam.survey.y>0.5) rock = velocityMap(p,length(p))*(0.38+length(rock));
        c = rock * mix(vec3(0.025,0.07,0.16),vec3(1.0),eclipse(p,sun));
    } else {
        c = starfield(ray);
        if(t>0.0) {
            float day = smoothstep(-0.6,0.35,dot(normalize(closest),sun));
            c += vec3(0.14,0.55,1.0)*(0.12+day)*
                (0.82*line(altitude,0.45) + 0.23*line(altitude,2.4) + 0.038*line(altitude,9.5));
        }
    }
    if(plane<dist && r<142.0 && r>73.0) {
        float tau = rings(r,blur);
        float transmission = exp(-tau/max(abs(ray.y),0.09));
        float light = eclipse(sheet,sun);
        float grain = hash(floor(sheet.xz*35.0));
        vec3 tint = mix(vec3(0.64,0.39,0.22),vec3(0.78,0.86,0.99),smoothstep(90.0,134.0,r));
        float detail = 0.49 + 0.47*noise(vec2(r*1.9,14.0)) + 0.11*grain;
        if(cam.survey.y>0.5) tint = velocityMap(sheet,r);
        vec3 scatter = tint*detail*(0.36+0.50*tau)*mix(vec3(0.013,0.041,0.081),vec3(1.0),light);
        c = mix(scatter,c,transmission);
    }
    float vignette = 1.0-0.25*dot(ndc,ndc);
    c *= vignette;
    c = c/(0.78+c*0.49);
    if(cam.survey.z>0.5) {
        // Feather the instrument backdrop over the sky, even at grazing angles.
        c *= 1.0-0.89*(1.0-smoothstep(0.04,0.19,uv.y))*smoothstep(0.36,0.66,abs(ndc.x));
    }
    color = vec4(c,1.0);
}
#endif
