// Depth is stored alongside the *unblurred*, unexposed color. Compare in
// view space: a fixed device-Z tolerance leaks across distant silhouettes.
float view_distance(float z, vec2 terms) {
    float ortho = f.optics.w == 0.0 ? 1.0 : 0.0;
    return abs((terms.y - z * ortho) / max(abs(terms.x - z * f.optics.w), 1e-8));
}

bool depth_match(float a, float b, vec2 terms) {
    if (a <= 0.0 || b <= 0.0) { return a == b; }
    float x = view_distance(a,terms);
    float y = view_distance(b,terms);
    return abs(x-y) <= 0.055 * min(x,y) + 0.002;
}

// Select the nearest jittered raster sample. Velocity, visibility, and
// reverse depth must refer to this same sample, not a display texel.
struct Raster {
    ivec2 pixel;
    vec2 uv;
    vec2 size;
    bool scaled;
};
Raster raster_at(vec2 uv) {
#ifdef VELA_UPSCALE
    ivec2 size = textureSize(depth_tex,0);
    if (any(notEqual(size,ivec2(f.size.xy)))) {
        ivec2 p = clamp(ivec2((uv+f.temporal.xy)*vec2(size)),ivec2(0),size-1);
        return Raster(p,(vec2(p)+0.5)/vec2(size),vec2(size),true);
    }
#endif
    return Raster(ivec2(gl_FragCoord.xy),uv,f.size.xy,false);
}

// xy = previous unjittered UV, z = expected reverse depth, w <= 0 behind eye.
vec4 project_surface(vec2 uv, float z, Raster r) {
    // Depth and visibility belong to the jittered raster sample. Measure
    // displacement there, but apply it to the unjittered history grid.
    vec2 ndc = (r.uv-f.temporal.xy) * vec2(2.0,-2.0) + vec2(-1.0,1.0);
    // Sky is a direction, not a point on the finite far plane.
    float clip_z = z == 0.0 && f.optics.w != 0.0 ? -f.optics.y : z;
    vec4 clip = vec4(ndc,clip_z,1.0);
#ifdef VELA_DEFORMATION
    if ((f.motion_ids.y & 0x80000000u) != 0u && z > 0.0) {
        // Deform in current model space *before* sparse rigid/camera
        // reprojection, so previous depth and perspective motion agree.
        vec4 delta = texelFetch(velocity_tex,r.pixel,0);
        delta.xy -= f.temporal.xy * vec2(2.0,-2.0) * delta.w;
        clip += delta;
    }
#endif
    vec4 prev = f.previous_from_current * clip;
    if (f.motion_ids.x != 0u && z > 0.0) {
        uint id = texelFetch(visibility_tex,r.pixel,0).x & 0x7fffffffu;
        bool sparse = (f.motion_ids.x & 0x80000000u) != 0u;
        if (id != 0u && (sparse || id >= f.motion_ids.x) && id <= (f.motion_ids.y & 0x7fffffffu)) {
            uint k = 0u;
            if (sparse) {
                uint mask = f.motion_ids.x & 0x7fffffffu;
                uint hash = id * 0x9e3779b9u;
                uint slot = (hash ^ (hash >> 16u)) & mask;
                for (uint probe = 0u; probe <= mask; ++probe) {
                    uvec2 pair = motion_words[slot].xy;
                    if (pair.x == 0u) { break; }
                    if (pair.x == id) { k = pair.y; break; }
                    slot = (slot+1u) & mask;
                }
            } else {
                uint row = id - f.motion_ids.x;
                k = motion_words[row >> 2u][row & 3u];
            }
            if (k != 0u) {
                mat4 transform = mat4(uintBitsToFloat(motion_words[k]),uintBitsToFloat(motion_words[k+1u]),
                                      uintBitsToFloat(motion_words[k+2u]),uintBitsToFloat(motion_words[k+3u]));
                prev = transform * clip;
            }
        }
    }
    vec3 projected = prev.xyz / max(prev.w,1e-6);
    vec2 old_uv = uv + (projected.xy-ndc)*vec2(0.5,-0.5);
    return vec4(old_uv, z == 0.0 ? 0.0 : projected.z, prev.w);
}

vec4 reproject(vec2 uv, float z, Raster r) {
    if (f.shutter.w > 0.5) {
        vec4 velocity = texelFetch(velocity_tex,f.shutter.w > 1.5 ? ivec2(gl_FragCoord.xy) : r.pixel,0);
        if (f.shutter.w > 1.5) { return vec4(uv-velocity.xy,velocity.zw); }
        // External RG motion can omit expected previous depth.
        vec4 prev = project_surface(uv,z,r);
        return vec4(uv-velocity.xy, z > 0.0 && velocity.z > 0.0 ? velocity.z : prev.z,prev.w);
    }
    return project_surface(uv,z,r);
}

// The surfaces around a texel. A resolved edge moves with the nearest one.
struct Outline {
    Raster front; // texel of the nearest surface
    float closest;
    float farthest;
};
// Adds the four texels at `arm` from this one, turned by quarters. (1,1) alone finds every
// edge but that of a feature one texel in size.
void widen(inout Outline o, ivec2 pixel, ivec2 arm) {
    for (int i=0; i<4; ++i) {
        int side = (i&2)-1;
        ivec2 q = i == 0 || i == 3 ? arm : ivec2(-arm.y,arm.x);
        q = clamp(pixel+side*q,ivec2(0),ivec2(o.front.size)-1);
        float d = texelFetch(depth_tex,q,0).r;
        o.farthest = min(o.farthest,d);
        if (d > o.closest) { o.closest = d; o.front.pixel = q; }
    }
}

#if defined(ENTRY_taa_fs) || defined(ENTRY_taa_velocity_fs)
vec3 to_ycocg(vec3 c) {
    float rb = 0.5 * (c.r + c.b);
    return vec3(0.5*(rb+c.g), 0.5*(c.r-c.b), 0.5*(c.g-rb));
}
vec3 from_ycocg(vec3 c) {
    return vec3(c.x+c.y-c.z, c.x+c.z, c.x-c.y-c.z);
}

// All Halton offsets lie inside one pixel. Orient the 3x3 neighborhood
// toward the jitter, so its first four taps reconstruct the bilinear sample
// as well as contributing to the variance bounds. Replicate border texels.
// Lowers `darkest` to those four taps.
vec3 neighborhood(vec2 uv, Raster r, vec3 center, inout vec3 darkest, out vec3 mean, out vec3 sigma) {
    ivec2 pixel = r.pixel;
    vec2 jitter = (uv-r.uv+f.temporal.xy)*r.size;
    ivec2 step_px = ivec2(jitter.x < 0.0 ? -1 : 1, jitter.y < 0.0 ? -1 : 1);
    ivec2 end_px = ivec2(r.size)-1;
    ivec2 a = clamp(pixel+step_px,ivec2(0),end_px);
    ivec2 b = clamp(pixel-step_px,ivec2(0),end_px);
    vec3 right = texelFetch(source_tex,ivec2(a.x,pixel.y),0).rgb;
    vec3 down = texelFetch(source_tex,ivec2(pixel.x,a.y),0).rgb;
    vec3 diagonal = texelFetch(source_tex,a,0).rgb;
    vec2 t = abs(jitter);
    vec3 aligned = mix(mix(center,right,t.x),mix(down,diagonal,t.x),t.y);
    // Standalone renderers may supply wider projection offsets.
    if (max(t.x,t.y)>1.0) { aligned = source(uv+f.temporal.xy); }

    darkest = min(darkest,min(min(center,right),min(down,diagonal)));
    vec3 c0 = to_ycocg(center);
    vec3 c1 = to_ycocg(right);
    vec3 c2 = to_ycocg(down);
    vec3 c3 = to_ycocg(diagonal);
    vec3 c4 = to_ycocg(texelFetch(source_tex,ivec2(b.x,pixel.y),0).rgb);
    vec3 c5 = to_ycocg(texelFetch(source_tex,ivec2(pixel.x,b.y),0).rgb);
    vec3 c6 = to_ycocg(texelFetch(source_tex,ivec2(a.x,b.y),0).rgb);
    vec3 c7 = to_ycocg(texelFetch(source_tex,ivec2(b.x,a.y),0).rgb);
    vec3 c8 = to_ycocg(texelFetch(source_tex,b,0).rgb);
    mean = ((c0+c1+c2)+(c3+c4+c5)+(c6+c7+c8)) / 9.0;
    vec3 square = (c0*c0+c1*c1+c2*c2)+(c3*c3+c4*c4+c5*c5)+(c6*c6+c7*c7+c8*c8);
    sigma = sqrt(max(square / 9.0 - mean*mean,vec3(0.0)));
#ifdef VELA_UPSCALE
    if (r.scaled) {
        // Separable quadratic reconstruction reuses the variance taps. Bound
        // negative lobes by the enclosing four texels (especially HDR glints).
        t = min(t,vec2(1.0));
        vec2 neg = 0.5*t*(t-1.0);
        vec2 pos = 0.5*t*(t+1.0);
        vec2 mid = 1.0-t*t;
        vec3 value = (c8*neg.x + c5*mid.x + c6*pos.x)*neg.y
                   + (c4*neg.x + c0*mid.x + c1*pos.x)*mid.y
                   + (c7*neg.x + c2*mid.x + c3*pos.x)*pos.y;
        return clamp(from_ycocg(value),min(min(center,right),min(down,diagonal)),
                                       max(max(center,right),max(down,diagonal)));
    }
#endif
    return mix(center,aligned,0.45);
}

// Separable Catmull-Rom with four tiny corner weights dropped. Keep the
// original bilinear alpha for depth validation, never sharpen depth.
// `darkest` is the least of the taps. Beside a surface much brighter than its
// surroundings the negative lobes reach below that, down to black.
vec3 moving_history(vec2 uv, out vec3 darkest) {
    vec2 pixel = uv*f.size.xy-0.5;
    vec2 t = fract(pixel);
    vec2 base = floor(pixel)+0.5;
    vec2 lo = -0.5*t*(1.0-t)*(1.0-t);
    vec2 hi = -0.5*t*t*(1.0-t);
    vec2 mid = 1.0-lo-hi;
    vec2 center = base+(0.5*t+2.0*t*t-1.5*t*t*t)/mid;
    vec2 inv = 1.0/f.size.xy;
    vec3 c = textureLod(sampler2D(aux_tex,bilinear),center*inv,0.0).rgb;
    vec3 left = textureLod(sampler2D(aux_tex,bilinear),vec2(base.x-1.0,center.y)*inv,0.0).rgb;
    vec3 right = textureLod(sampler2D(aux_tex,bilinear),vec2(base.x+2.0,center.y)*inv,0.0).rgb;
    vec3 up = textureLod(sampler2D(aux_tex,bilinear),vec2(center.x,base.y-1.0)*inv,0.0).rgb;
    vec3 down = textureLod(sampler2D(aux_tex,bilinear),vec2(center.x,base.y+2.0)*inv,0.0).rgb;
    darkest = min(c,min(min(left,right),min(up,down)));
    c = c*(mid.x*mid.y) + (left*lo.x+right*hi.x)*mid.y + (up*lo.y+down*hi.y)*mid.x;
    return c/(mid.x+mid.y-mid.x*mid.y);
}

bool on_screen(vec4 prev) {
    return prev.w > 0.0 && all(greaterThanEqual(prev.xyz,vec3(0.0))) &&
           all(lessThan(prev.xy,vec2(1.0))) && prev.z <= 1.001;
}
// Where the raster sample that lies at `uv` of the history was taken.
ivec2 history_texel(vec2 uv, Raster r) {
    vec2 jittered = uv + f.prior.xy - (r.scaled ? vec2(0.0) : f.temporal.xy);
    return clamp(ivec2(jittered*f.size.xy),ivec2(0),ivec2(f.size.xy)-1);
}
// Follows the nearest surface of an edge, if the history has it. Which side of the edge
// a texel holds changes with the jitter, so any texel around may be the one that saw it.
// Sets `lost` if it is not there and the other side moves apart from it: what the history
// has at that other place is then the surface which just left.
bool follow_front(inout vec4 prev, inout Outline o, vec2 uv, out bool lost) {
    lost = false;
    if (depth_match(o.closest,o.farthest,f.optics.yz)) { return false; }
    o.front.uv = (vec2(o.front.pixel)+0.5)/o.front.size;
    vec4 front = reproject(uv,o.closest,o.front);
    vec2 apart = (front.xy-prev.xy)*f.size.xy;
    lost = dot(apart,apart) > 0.01;
    if (!on_screen(front)) { return false; }
    ivec2 origin = history_texel(front.xy,o.front);
    for (int i=0; i<9; ++i) {
        int k = (i+4)%9; // the middle first
        ivec2 q = clamp(origin+ivec2(k%3-1,k/3-1),ivec2(0),ivec2(f.size.xy)-1);
        float d = texelFetch(aux_tex,q,0).a;
        if (depth_match(d*d,front.z,f.prior.zw)) { prev = front; lost = false; return true; }
    }
    return false;
}

vec4 temporal_resolve(vec2 uv, float z, vec4 prev, Raster r) {
    ivec2 pixel = r.pixel;
    vec3 center = texelFetch(source_tex,pixel,0).rgb;
    float encoded_z = sqrt(z);
    bool edge = false;
    bool consistent = false;
    bool lost;
    vec4 nearest = vec4(0.0);
    if (f.clock.w != 0.0) {
        Outline o = Outline(r,z,z);
        widen(o,pixel,ivec2(1));
        edge = follow_front(prev,o,uv,lost);
        if (!edge && !lost) {
            // Alpha stores sqrt(reverse Z), extending half-float range at distance.
            // Never accept a bilinear depth synthesized between unrelated surfaces.
            if (on_screen(prev)) {
                nearest = texelFetch(aux_tex,history_texel(prev.xy,r),0);
                consistent = depth_match(nearest.a*nearest.a,prev.z,f.prior.zw);
            }
            if (!consistent) {
                widen(o,pixel,ivec2(1,0));
                edge = follow_front(prev,o,uv,lost);
            }
        }
    }
    if (!edge && !consistent) {
        return vec4(mix(center,source(uv+f.temporal.xy),r.scaled ? 1.0 : 0.45),encoded_z);
    }
    vec4 hist = textureLod(sampler2D(aux_tex,bilinear),prev.xy,0.0);
    float motion = length((prev.xy-uv)*f.size.xy);
    // The history of an edge is already the blend of its two sides, so it is filtered whole.
    bool filtered = edge || depth_match(hist.a*hist.a,prev.z,f.prior.zw);
    vec3 darkest = vec3(0.0);
    if (filtered && motion > 0.01) {
        hist.rgb = moving_history(prev.xy,darkest);
    } else if (!filtered && motion >= 0.5) {
        hist = nearest;
    }

    vec3 mean;
    vec3 sigma;
    vec3 current = neighborhood(uv,r,center,darkest,mean,sigma);
    // Darker than the history and the frame around is ringing. A trough of fine detail
    // that the taps blurred is still in the frame, so it stays.
    hist.rgb = max(hist.rgb,darkest);
    // Clip to the box along the color vector, preserving hue.
    vec3 delta = to_ycocg(hist.rgb) - mean;
    vec3 deviation = abs(delta) / (sigma*f.temporal.w + 0.0001);
    float scale = max(1.0,max(deviation.x,max(deviation.y,deviation.z)));
    vec3 clipped = max(from_ycocg(mean + delta/scale),vec3(0.0));
    float feedback = f.temporal.z / (1.0 + min(0.35,motion*0.025) + min(3.0,(scale-1.0)*0.3));
#ifdef VELA_UPSCALE
    if (r.size.x < 0.7*f.size.x) {
        vec2 offset = (uv-r.uv+f.temporal.xy)*r.size;
        float confidence = exp2(-5.0*dot(offset,offset));
        current = mix(current,center,confidence);
        feedback = 1.0-(1.0-feedback)*confidence;
    }
#endif
    // Blend in compressed luminance. A single hot sample (e.g. a subpixel
    // reflection) cannot dominate the linear HDR history for several frames.
    float gain = f.meter.w;
    if (f.rates.w > 1.5) { gain *= metered().x; }
    float old_weight = feedback*(1.0+gain*max(0.0,luma(current)));
    float new_weight = (1.0-feedback)*(1.0+gain*luma(clipped));
    return vec4(min(vec3(65504.0),mix(current,clipped,old_weight/(old_weight+new_weight))),encoded_z);
}

#endif
#ifdef ENTRY_shutter_fs
// How far, in pixels, the surface at raster texel `q` goes to each side of `uv` while the
// shutter is open.
vec2 sweep(vec2 uv, ivec2 q, float z, Raster r) {
    vec4 prev;
    if (f.shutter.w > 1.5) {
        ivec2 end_px = ivec2(f.size.xy)-1;
        vec4 velocity = texelFetch(velocity_tex,clamp(ivec2(uv*f.size.xy),ivec2(0),end_px),0);
        prev = vec4(uv-velocity.xy,velocity.zw);
    } else {
        prev = reproject(uv,z,Raster(q,(vec2(q)+0.5)/r.size,r.size,r.scaled));
    }
    if (prev.w <= 0.0) { return vec2(0.0); }
    vec2 way = (uv-prev.xy)*f.size.xy*(0.5*f.shutter.x);
    return way*min(1.0,f.shutter.y/max(length(way),1e-6));
}

// Averages what passes this pixel while the shutter is open. A tap counts if its surface gets
// here, or if the surface here moves off and shows it. For the rest of the time the pixel
// holds what it has, so an edge fades over its way instead of ending at one texel, which
// would jump with the jitter.
vec4 shutter_blur(vec2 uv) {
    vec3 center = texelFetch(source_tex,ivec2(gl_FragCoord.xy),0).rgb;
    if (f.clock.w == 0.0) { return vec4(center,1.0); }
    Raster r = raster_at(uv);
    float z = texelFetch(depth_tex,r.pixel,0).r;
    vec2 way = sweep(uv,r.pixel,z,r);
    float own = length(way);
    // A nearer surface may pass here from some way off.
    Outline o = Outline(r,z,z);
    widen(o,r.pixel,ivec2(1));
    widen(o,r.pixel,ivec2(4,1));
    widen(o,r.pixel,ivec2(8,6));
    if (!depth_match(o.closest,z,f.optics.yz)) {
        vec2 at = (vec2(o.front.pixel)+0.5)/r.size-f.temporal.xy;
        vec2 front = sweep(at,o.front.pixel,o.closest,r);
        if (dot(front,front) > own*own) { way = front; }
    }
    float pixels = length(way);
    if (pixels < 0.4) { return vec4(center,1.0); }
    int pairs = min(int(ceil(pixels)),(int(f.shutter.z)-1)/2);
    // Stratify undersampled long exposures to avoid comb-like copies of
    // highlights. Mirror the offsets so a stationary centroid never drifts.
    float phase = 0.0;
    if (pixels > float(pairs)) {
        phase = fract(52.982*fract(dot(gl_FragCoord.xy,vec2(0.06711,0.005837))))-0.5;
    }
    vec3 sum = center;
    float count = 1.0;
    for (int i=1; i<=pairs; ++i) {
        float part = (float(i)+phase)/(float(pairs)+abs(phase));
        vec2 offset = part*way*f.size.zw;
        for (int side=-1; side<=1; side+=2) {
            vec2 p = uv+float(side)*offset;
            // Nothing is known of what is off the screen, so it does not count at all.
            if (all(greaterThanEqual(p,vec2(0.0))) && all(lessThan(p,vec2(1.0)))) {
                ivec2 q = clamp(ivec2((p+f.temporal.xy)*r.size),ivec2(0),ivec2(r.size)-1);
                float d = texelFetch(depth_tex,q,0).r;
                float reach = own;
                if (d > z) {
                    if (!depth_match(d,z,f.optics.yz)) { reach = length(sweep(p,q,d,r)); }
                }
                sum += mix(center,source(p),clamp(1.0+reach-part*pixels,0.0,1.0));
                count += 1.0;
            }
        }
    }
    return vec4(sum/count,1.0);
}
#endif
