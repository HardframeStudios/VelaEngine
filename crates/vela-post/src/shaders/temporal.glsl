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
        // External RG motion can omit expected previous depth. Linear reverse-Z
        // in RGBA16F loses precision deep in subnormals (< 2^-18), so fall back
        // to f32 camera reprojection there instead of rejecting distant history.
        vec4 prev = project_surface(uv,z,r);
        return vec4(uv-velocity.xy, z > 0.0 && velocity.z >= 3.8146973e-6 ? velocity.z : prev.z,prev.w);
    }
#endif
    vec4 prev = project_surface(uv,z,r);
    if (f.shutter.w == 1.0) {
        // External RG motion can omit expected previous depth.
        vec4 velocity = texelFetch(velocity_tex,r.pixel,0);
        prev = vec4(uv-velocity.xy, z > 0.0 && velocity.z > 0.0 ? velocity.z : prev.z,prev.w);
    }
    return prev;
}

#if defined(ENTRY_taa_fs) || defined(ENTRY_taa_velocity_fs)
vec3 to_ycocg(vec3 c) {
    float rb = 0.5 * (c.r + c.b);
    return vec3(0.5*(rb+c.g), 0.5*(c.r-c.b), 0.5*(c.g-rb));
}
vec3 from_ycocg(vec3 c) {
    return vec3(c.x+c.y-c.z, c.x+c.z, c.x-c.y-c.z);
}

#ifdef COVER
// What is transparent has neither depth nor motion, so its texels follow what is behind. The
// alpha of the scene color says how much light it lets through. The history remembers in its
// alpha, beside the depth, on which side of a transparent edge each texel was.
const uint BEHIND = 1u; // nothing transparent in front
const uint FRONT = 2u;  // something transparent in front
const uint BOTH = 3u;   // next to an edge: a blend of the two
const float CLEAR = 0.98;
const float BOTH_SCALE = 16384.0;
const float FARTHEST = 1e-4; // a depth of zero has no sign and does not scale
// Of the texels around: the least and the most light that gets through.
float g_low = 1.0;
float g_high = 0.0;
vec3 near_texel(ivec2 p) {
    vec4 c = texelFetch(source_tex,p,0);
    g_low = min(g_low,c.a);
    g_high = max(g_high,c.a);
    return c.rgb;
}
float marked(float depth, uint side) {
    return side == BEHIND ? depth : max(depth,FARTHEST)*(side == FRONT ? -1.0 : BOTH_SCALE);
}
uint side_of(float a) { return a < 0.0 ? FRONT : (a > 1.001 ? BOTH : BEHIND); }
float unmarked(float a) {
    if (a >= 0.0 && a <= 1.001) { return a; }
    float depth = a < 0.0 ? -a : a/BOTH_SCALE;
    return depth < 1.1*FARTHEST ? 0.0 : depth;
}
#else
#define near_texel(p) texelFetch(source_tex,p,0).rgb
#define marked(depth,side) depth
#endif

// All Halton offsets lie inside one pixel. Orient the 3x3 neighborhood
// toward the jitter, so its first four taps reconstruct the bilinear sample
// as well as contributing to the variance bounds. Replicate border texels.
// At the full resolution the bounds take those four and the rest of the cross.
vec3 neighborhood(vec2 uv, Raster r, vec3 center, out vec3 mean, out vec3 sigma) {
    ivec2 pixel = r.pixel;
    vec2 jitter = (uv-r.uv+f.temporal.xy)*r.size;
    ivec2 step_px = ivec2(jitter.x < 0.0 ? -1 : 1, jitter.y < 0.0 ? -1 : 1);
    ivec2 end_px = ivec2(r.size)-1;
    ivec2 a = clamp(pixel+step_px,ivec2(0),end_px);
    ivec2 b = clamp(pixel-step_px,ivec2(0),end_px);
    vec3 right = near_texel(ivec2(a.x,pixel.y));
    vec3 down = near_texel(ivec2(pixel.x,a.y));
    vec3 diagonal = near_texel(a);
    vec2 t = abs(jitter);
    vec3 aligned = mix(mix(center,right,t.x),mix(down,diagonal,t.x),t.y);
    // Standalone renderers may supply wider projection offsets.
    if (max(t.x,t.y)>1.0) { aligned = storable(source(uv+f.temporal.xy)); }

    vec3 c0 = to_ycocg(center);
    vec3 c1 = to_ycocg(right);
    vec3 c2 = to_ycocg(down);
    vec3 c3 = to_ycocg(diagonal);
    vec3 c4 = to_ycocg(near_texel(ivec2(b.x,pixel.y)));
    vec3 c5 = to_ycocg(near_texel(ivec2(pixel.x,b.y)));
#ifdef VELA_UPSCALE
    if (r.scaled) {
        vec3 c6 = to_ycocg(texelFetch(source_tex,ivec2(a.x,b.y),0).rgb);
        vec3 c7 = to_ycocg(texelFetch(source_tex,ivec2(b.x,a.y),0).rgb);
        vec3 c8 = to_ycocg(texelFetch(source_tex,b,0).rgb);
        mean = ((c0+c1+c2)+(c3+c4+c5)+(c6+c7+c8)) / 9.0;
        vec3 square = (c0*c0+c1*c1+c2*c2)+(c3*c3+c4*c4+c5*c5)+(c6*c6+c7*c7+c8*c8);
        sigma = sqrt(max(square / 9.0 - mean*mean,vec3(0.0)));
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
    mean = ((c0+c1+c2)+(c3+c4+c5)) / 6.0;
    vec3 square = (c0*c0+c1*c1+c2*c2)+(c3*c3+c4*c4+c5*c5);
    sigma = sqrt(max(square / 6.0 - mean*mean,vec3(0.0)));
    return mix(center,aligned,0.45);
}

// How many times further from the mean than the bounds a color is, at least one.
float beyond(vec3 delta, vec3 sigma) {
    vec3 deviation = abs(delta) / (sigma*f.temporal.w + 0.0001);
    return max(1.0,max(deviation.x,max(deviation.y,deviation.z)));
}

// Separable Catmull-Rom with four tiny corner weights dropped. Keep the
// original bilinear alpha for depth validation, never sharpen depth.
// Beside a surface much brighter than its surroundings the negative lobes
// reach down to black.
vec3 moving_history(vec2 uv) {
    vec2 pixel = uv*f.size.xy-0.5;
    vec2 t = fract(pixel);
    vec2 base = floor(pixel)+0.5;
    vec2 lo = -0.5*t*(1.0-t)*(1.0-t);
    vec2 hi = -0.5*t*t*(1.0-t);
    vec2 mid = 1.0-lo-hi;
    vec2 center = base+(0.5*t+2.0*t*t-1.5*t*t*t)/mid;
    vec2 inv = 1.0/f.size.xy;
    vec3 c = textureLod(sampler2D(aux_tex,bilinear),center*inv,0.0).rgb;
    c *= mid.x*mid.y;
    // One tap at a time, so that few of them are held at once.
    vec3 tap = textureLod(sampler2D(aux_tex,bilinear),vec2(base.x-1.0,center.y)*inv,0.0).rgb;
    c += tap*(lo.x*mid.y);
    tap = textureLod(sampler2D(aux_tex,bilinear),vec2(base.x+2.0,center.y)*inv,0.0).rgb;
    c += tap*(hi.x*mid.y);
    tap = textureLod(sampler2D(aux_tex,bilinear),vec2(center.x,base.y-1.0)*inv,0.0).rgb;
    c += tap*(mid.x*lo.y);
    tap = textureLod(sampler2D(aux_tex,bilinear),vec2(center.x,base.y+2.0)*inv,0.0).rgb;
    c += tap*(mid.x*hi.y);
    return c/(mid.x+mid.y-mid.x*mid.y);
}

vec4 temporal_resolve(vec2 uv, float z, vec4 prev, Raster r) {
    ivec2 pixel = r.pixel;
    float encoded_z = sqrt(z);
    if (f.clock.w == 0.0 || prev.w <= 0.0 || any(lessThan(prev.xyz,vec3(0.0))) ||
        any(greaterThanEqual(prev.xy,vec2(1.0))) || prev.z > 1.001) {
        vec3 center = texelFetch(source_tex,pixel,0).rgb;
        return vec4(storable(mix(center,source(uv+f.temporal.xy),r.scaled ? 1.0 : 0.45)),encoded_z);
    }
    return true;
}
// Without a history: the frame alone.
vec4 first_frame(vec2 uv, vec3 center, float encoded_z, Raster r) {
#ifdef COVER
    encoded_z = marked(encoded_z,texelFetch(source_tex,r.pixel,0).a < CLEAR ? FRONT : BEHIND);
#endif
    return vec4(storable(mix(center,source(uv+f.temporal.xy),r.scaled ? 1.0 : 0.45)),encoded_z);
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
bool same_column(vec4 a, vec4 b) {
    return all(lessThan(abs(a-b),vec4(1e-5)));
}
// Neither the view nor anything in it moves.
bool all_still() {
    mat4 m = f.previous_from_current;
    return f.motion_ids.x == 0u && (f.motion_ids.y & 0x80000000u) == 0u && f.shutter.w != 1.0 &&
           same_column(m[0],vec4(1.0,0.0,0.0,0.0)) && same_column(m[1],vec4(0.0,1.0,0.0,0.0)) &&
           same_column(m[2],vec4(0.0,0.0,1.0,0.0)) && same_column(m[3],vec4(0.0,0.0,0.0,1.0));
}

// `own` is where the texel itself was. Only the pass that exports the motion has it already.
vec4 temporal_resolve(vec2 uv, float z, vec4 own, Raster r) {
    if (f.clock.w == 0.0) { return first_frame(uv,texelFetch(source_tex,r.pixel,0).rgb,sqrt(z),r); }
    // The nearest surface around moves the texel. Which side of an edge a texel holds changes
    // with the jitter, so the history of an edge is the blend of both sides, whatever its depth.
    bool still = all_still();
    float surface_z = z;
    Raster surface = r;
    bool edge = false;
    if (!still) { edge = nearest_around(surface_z,surface); }
#ifdef ENTRY_taa_velocity_fs
    vec4 prev = own;
    if (surface.pixel.x != r.pixel.x || surface.pixel.y != r.pixel.y) {
        prev = project_surface(uv,surface_z,surface);
    }
#else
    vec4 prev = reproject(uv,surface_z,surface);
#endif
    if (!on_screen(prev)) { return first_frame(uv,texelFetch(source_tex,r.pixel,0).rgb,sqrt(z),r); }
    vec4 hist = textureLod(sampler2D(aux_tex,bilinear),prev.xy,0.0);
    float motion = length((prev.xy-uv)*f.size.xy);
    vec3 darkest = vec3(0.0);
#ifdef COVER
    uint was = side_of(hist.a);
    hist.a = unmarked(hist.a);
    bool wide = motion > 0.01;
#endif
    // Alpha stores sqrt(reverse Z), extending half-float range at distance.
    if (edge || depth_match(hist.a*hist.a,prev.z,f.prior.zw)) {
#ifndef COVER
        if (motion > 0.01) {
            darkest = hist.rgb;
            hist.rgb = moving_history(prev.xy);
        }
#endif
    } else {
        // A depth between those of two surfaces. The nearest texel tells whether this one was
        // there. Where nothing moves, any texel around may be the one that saw it.
        ivec2 origin = history_texel(prev.xy,r);
        vec4 nearest = texelFetch(aux_tex,origin,0);
#ifdef COVER
        bool behind = was == BEHIND;
        was = side_of(nearest.a);
        nearest.a = unmarked(nearest.a);
#endif
        bool found = depth_match(nearest.a*nearest.a,prev.z,f.prior.zw);
        if (still) {
            for (int i=0; i<9 && !found; ++i) {
                ivec2 q = clamp(origin+ivec2(i%3-1,i/3-1),ivec2(0),ivec2(f.size.xy)-1);
                float d = texelFetch(aux_tex,q,0).a;
#ifdef COVER
                d = unmarked(d);
#endif
                found = depth_match(d*d,prev.z,f.prior.zw);
            }
        }
        bool coverage = false;
        if (!depth_match(closest,farthest,f.optics.yz)) {
            edge.uv = (vec2(edge.pixel)+0.5)/r.size;
            vec4 front = project_surface(uv,closest,edge);
            if (front.w > 0.0 && front.z > 0.0 && front.z <= 1.001 &&
                all(greaterThanEqual(front.xy,vec2(0.0))) && all(lessThan(front.xy,vec2(1.0)))) {
                ivec2 origin = ivec2(front.xy*f.size.xy);
                for (int i=0; i<9; ++i) {
                    ivec2 q = clamp(origin + ivec2(i%3-1,i/3-1),ivec2(0),ivec2(f.size.xy)-1);
                    float d = texelFetch(aux_tex,q,0).a;
                    if (depth_match(d*d,front.z,f.prior.zw)) { coverage = true; break; }
                }
                hist = textureLod(sampler2D(aux_tex,bilinear),front.xy,0.0);
                motion = length((front.xy-uv)*f.size.xy);
            }
        }
        if (!coverage) {
            vec3 center = texelFetch(source_tex,pixel,0).rgb;
            return vec4(storable(mix(center,source(uv+f.temporal.xy),r.scaled ? 1.0 : 0.45)),encoded_z);
        }
    } else if (motion > 0.01) {
        bool hist_ok = depth_match(hist.a*hist.a,prev.z,f.prior.zw);
        if (hist_ok) {
            hist.rgb = moving_history(prev.xy);
        } else if (motion >= 0.5) {
            hist = nearest;
        }
    }

    // Clip to the box along the color vector, preserving hue.
    vec3 center = texelFetch(source_tex,pixel,0).rgb;
    vec3 mean;
    vec3 sigma;
    vec3 current = neighborhood(uv,r,center,mean,sigma);
    float scale = 1.0;
    vec3 clipped;
    // One texel of NaN or infinity leaves no mean to clip against. One test for all nine.
    if (finite(mean.x+mean.y+mean.z)) {
        vec3 delta = to_ycocg(hist.rgb) - mean;
        vec3 deviation = abs(delta) / (sigma*f.temporal.w + 0.0001);
        scale = max(1.0,max(deviation.x,max(deviation.y,deviation.z)));
        clipped = max(from_ycocg(mean + delta/scale),vec3(0.0));
    } else {
        vec3 clean = storable(texelFetch(source_tex,pixel,0).rgb);
#ifdef VELA_UPSCALE
        center = clean;
#endif
        current = clean;
        clipped = hist.rgb;
    }
    float feedback = f.temporal.z / (1.0 + min(0.35,motion*0.025) + min(3.0,(scale-1.0)*0.3));
#ifdef COVER
    if (left) { feedback *= 0.5; }
#endif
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
    return vec4(clamp(mix(current,clipped,old_weight/(old_weight+new_weight)),vec3(0.0),vec3(65504.0)),encoded_z);
}

#endif
#ifdef ENTRY_shutter_edges_fs
// The nearest surface around a texel.
struct Outline {
    Raster front; // its texel
    float closest;
};
// Adds the four texels at `arm` from this one, turned by quarters.
void widen(inout Outline o, ivec2 pixel, ivec2 arm) {
    for (int i=0; i<4; ++i) {
        int side = (i&2)-1;
        ivec2 q = i == 0 || i == 3 ? arm : ivec2(-arm.y,arm.x);
        q = clamp(pixel+side*q,ivec2(0),ivec2(o.front.size)-1);
        float d = texelFetch(depth_tex,q,0).r;
        if (d > o.closest) { o.closest = d; o.front.pixel = q; }
    }
}
#endif
#ifdef SHUTTER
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
#ifdef ENTRY_shutter_edges_fs
    float own = length(way);
    // A nearer surface may pass here from some way off.
    Outline o = Outline(r,z);
    widen(o,r.pixel,ivec2(1));
    widen(o,r.pixel,ivec2(4,1));
    widen(o,r.pixel,ivec2(8,6));
    if (!depth_match(o.closest,z,f.optics.yz)) {
        vec2 at = (vec2(o.front.pixel)+0.5)/r.size-f.temporal.xy;
        vec2 front = sweep(at,o.front.pixel,o.closest,r);
        if (dot(front,front) > own*own) { way = front; }
    }
#endif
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
        // The middles of equal parts of the way: taps at its ends would count for twice their part.
        float part = (float(i)+phase)/(float(pairs)+0.5);
        vec2 offset = part*way*f.size.zw;
        for (int side=-1; side<=1; side+=2) {
            vec2 p = uv+float(side)*offset;
            // Nothing is known of what is off the screen, so it does not count at all.
            if (all(greaterThanEqual(p,vec2(0.0))) && all(lessThan(p,vec2(1.0)))) {
                ivec2 q = clamp(ivec2((p+f.temporal.xy)*r.size),ivec2(0),ivec2(r.size)-1);
                float d = texelFetch(depth_tex,q,0).r;
#ifdef ENTRY_shutter_edges_fs
                float reach = own;
                if (d > z) {
                    if (!depth_match(d,z,f.optics.yz)) { reach = length(sweep(p,q,d,r)); }
                }
                sum += mix(center,source(p),clamp(1.0+reach-part*pixels,0.0,1.0));
#else
                // Whether a surface in front gets here is not known: it may move with the view,
                // and would leave its color on all that goes by behind it.
                sum += d <= z || depth_match(d,z,f.optics.yz) ? source(p) : center;
#endif
                count += 1.0;
            }
        }
    }
    return vec4(sum/count,1.0);
}
#endif
