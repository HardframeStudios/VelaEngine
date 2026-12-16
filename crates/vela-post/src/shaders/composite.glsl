// The only display transform. Refraction, lens warp and transverse color
// aberration share one sampling footprint rather than resampling the frame.
vec3 hash_cell(vec2 cell) {
    vec3 p = fract(cell.xyx * vec3(0.1031,0.1030,0.0973));
    p += dot(p,p.yxz+33.33);
    return fract((p.xxy+p.yzz)*p.zyx);
}

// Tangent-plane gradient of a rounded cap and its coverage. Each cap stays
// inside its cell, so there are no discontinuous normals at cell boundaries.
vec3 bead(vec2 p, float density, float slide, bool running) {
    float column = floor(p.x);
    p.y -= slide*(0.6 + 0.8*fract(column*0.61803));
    vec3 seed = hash_cell(floor(p));
    vec2 local = fract(p)-0.5;
    vec2 offset = (seed.xy-0.5)*0.42;
    float radius = 0.055 + 0.18*seed.z*seed.z;
    vec2 n = (local-offset)/radius;
    float rr = dot(n,n);
    float mask = 1.0-smoothstep(0.66,1.0,rr);
    vec3 cap = vec3(n*mask,mask);
    if (running) {
        // Thin drying trail above the moving meniscus. Fade before the cell
        // boundary; the same normal refracts the image and clears the film.
        float tail = smoothstep(-0.5,offset.y,local.y)*smoothstep(0.0,0.7,-n.y);
        float side = n.x / (0.08 + 0.23*tail);
        float film = tail*(1.0-smoothstep(0.4,1.0,side*side));
        cap += vec3(side*0.36,0.0,0.85)*film*(1.0-mask);
    }
    return cap*smoothstep(1.0-density,1.1-density,seed.y);
}

// Screen-locked dew, running drops and thin rivulets. xy is the film
// normal, z clears the condensation locally under a droplet.
vec3 wet_glass(vec2 p, float t) {
    vec3 dew = bead(p*42.0, f.glass.y, 0.0, false);
    vec2 lane = p*vec2(14.0,6.0);
    lane.x += 0.085*sin(11.0*p.y+1.3*t);
    vec3 drop = bead(lane, f.glass.y*0.77, t*0.66, true);
    vec3 mist = bead(p*97.0, f.glass.x, 0.0, false);
    return drop + 0.53*dew + 0.17*mist;
}

float ghost(vec2 p, float radius) {
    float r = dot(p,p)/(radius*radius);
    float edge = 1.0-smoothstep(0.76,1.04,r);
    return edge*(0.26+0.74*r*r);
}

vec3 flare(vec2 uv, float visibility) {
    vec2 aspect = vec2(f.size.x/f.size.y,1.0);
    vec2 p = (uv-0.5)*aspect;
    vec2 axis = (f.sun.xy-0.5)*aspect;
    vec2 d = p-axis;
    float distance_sq = dot(d,d);
    float halo = 0.28/(1.0+distance_sq*90.0) + 1.1/(1.0+distance_sq*3800.0);
    float streak = 0.18*exp2(-abs(d.x)*8.0-abs(d.y)*400.0);
    vec3 ghosts = vec3(0.27,0.53,0.95)*ghost(p+axis*0.58,0.071)
                + vec3(0.52,0.95,0.66)*ghost(p+axis*0.91,0.029)
                + vec3(0.97,0.41,0.28)*ghost(p+axis*1.42,0.143)
                + vec3(0.25,0.45,0.37)*ghost(p-axis*0.39,0.043);
    return (f.solar.rgb*(halo+streak) + ghosts*f.sun.w*0.19)*f.sun.z*visibility;
}

vec3 filmic(vec3 c) {
    vec3 x = clamp(c,vec3(0.0),vec3(65504.0));
    vec3 sdr = min(vec3(1.0),x*(2.51*x+0.03)/(x*(2.43*x+0.59)+0.14));
    // A smooth extra shoulder above reference white, without lifting blacks
    // or scaling middle gray when the display headroom changes.
    float room = f.film.w-1.0;
    vec3 excess = max(x-1.0,vec3(0.0));
    return sdr + room*excess*excess/(excess*excess+4.0*room+1e-5);
}

void main() {
    vec2 p = v_uv - 0.5;
    vec2 plane = p*vec2(f.size.x/f.size.y,1.0);
    vec2 corner = 0.5*vec2(f.size.x/f.size.y,1.0);
    float r2 = dot(plane,plane)/dot(corner,corner);
    vec2 uv = 0.5 + p*((1.0+f.lens.x*r2)/(1.0+f.lens.x));
    float t = f.clock.x;
    if (f.water.w > 0.0) {
        vec2 waves = sin(plane.yx*vec2(26.0,17.0)+t*vec2(1.8,-1.4))
                   + 0.44*sin(plane*42.0+plane.yx*13.0-t*2.1);
        uv += f.water.w*f.optics.x*waves*f.size.zw;
    }
    vec3 wet = vec3(0.0);
    float fog = 0.0;
    if (f.glass.x+f.glass.y > 0.0) {
        wet = wet_glass(plane,t*f.glass.w);
        uv -= wet.xy*f.glass.z*f.size.zw;
        fog = f.glass.x*(0.12+0.8*r2)*(1.0-clamp(wet.z,0.0,1.0));
    }
    vec3 color = source(uv);
    if (f.lens.y > 0.0) {
        vec2 shift = 2.0*p*r2*f.lens.y*f.size.zw;
        color.r = source(uv+shift).r;
        color.b = source(uv-shift).b;
    }
    if (f.lens.z > 0.0 || fog > 0.0) {
        vec3 low = tent(uv,0.85+fog*11.0);
        vec3 limit = 0.2*color+0.008;
        color += clamp((color-low)*f.lens.z,-limit,limit)*(1.0-fog);
        color = mix(color,low,fog);
    }
    vec2 meter = metered();
    color *= meter.x*f.meter.w;
    if (f.bloom.z > 0.0) {
        color += textureLod(sampler2D(aux_tex,bilinear),uv,0.0).rgb*f.bloom.z;
    }
    if (f.sun.z > 0.0 && meter.y > 0.001) { color += flare(uv,meter.y); }
    if (f.water.w > 0.0) {
        float z = depth_at(uv+f.temporal.xy);
        float ortho = f.optics.w == 0.0 ? 1.0 : 0.0;
        float dist = abs((f.optics.z-z*ortho)/max(abs(f.optics.y-z*f.optics.w),1e-8));
        vec3 trans = exp(-vec3(0.083,0.032,0.019)*min(dist+2.0,100.0));
        color = mix(color,mix(f.water.rgb,color,trans),f.water.w);
    }
    color = mix(color,vec3(0.41,0.49,0.57),fog*0.27);
    float glint = max(0.0,dot(wet.xy,vec2(-0.6,-0.8)));
    color += 0.32*glint*glint*glint*glint;
    color *= f.balance.rgb;
    color = mix(vec3(luma(color)),color,f.balance.w);
    color = max((color-0.18)*f.grade.w+0.18+f.grade.rgb,vec3(0.0));
    color *= 1.0-f.lens.w*smoothstep(0.13,1.0,r2);
    if (f.film.z > 0.0) { color = filmic(color); }
    if (f.film.x > 0.0) {
        vec3 randoms = hash_cell(gl_FragCoord.xy+f.clock.z*vec2(13.0,7.0));
        float noise = randoms.x-randoms.y;
        float tone = clamp(luma(color),0.0,1.0);
        color += noise*f.film.x*sqrt(tone*(1.0-tone));
    }
    color = max(color,vec3(0.0));
    if (f.film.y != 1.0) { color = pow(color,vec3(f.film.y)); }
    o_color = vec4(color,1.0);
}
