// Depth is stored alongside the *unblurred*, unexposed color. Compare in
// view space: a fixed device-Z tolerance leaks across distant silhouettes.
float view_distance(float z) {
    float ortho = f.optics.w == 0.0 ? 1.0 : 0.0;
    return abs((f.optics.z - z * ortho) / max(abs(f.optics.y - z * f.optics.w), 1e-8));
}

bool depth_match(float a, float b) {
    if (a <= 0.0 || b <= 0.0) { return a == b; }
    float x = view_distance(a);
    float y = view_distance(b);
    return abs(x-y) <= 0.055 * min(x,y) + 0.002;
}

// xy = previous unjittered UV, z = expected reverse depth, w <= 0 behind eye.
vec4 reproject(vec2 uv, float z) {
    vec2 ndc = uv * vec2(2.0,-2.0) + vec2(-1.0,1.0);
    // Sky is a direction, not a point on the finite far plane.
    float clip_z = z == 0.0 && f.optics.w != 0.0 ? -f.optics.y : z;
    vec4 clip = vec4(ndc,clip_z,1.0);
    vec4 prev = f.previous_from_current * clip;
    if (f.motion_ids.x != 0u && z > 0.0) {
        uint id = texelFetch(visibility_tex,ivec2(gl_FragCoord.xy),0).x & 0x7fffffffu;
        if (id >= f.motion_ids.x && id <= f.motion_ids.y) {
            uint row = id - f.motion_ids.x;
            uint k = motion_words[row >> 2u][row & 3u];
            if (k != 0u) {
                mat4 transform = mat4(uintBitsToFloat(motion_words[k]),uintBitsToFloat(motion_words[k+1u]),
                                      uintBitsToFloat(motion_words[k+2u]),uintBitsToFloat(motion_words[k+3u]));
                prev = transform * clip;
            }
        }
    }
    vec3 projected = prev.xyz / max(prev.w,1e-6);
    vec2 old_uv = projected.xy * vec2(0.5,-0.5) + 0.5;
    float old_z = projected.z;
    if (f.shutter.w > 0.5) {
        vec3 velocity = texelFetch(velocity_tex, ivec2(gl_FragCoord.xy), 0).xyz;
        old_uv = uv - velocity.xy;
        if (velocity.z > 0.0) { old_z = velocity.z; }
    }
    return vec4(old_uv, z == 0.0 ? 0.0 : old_z, prev.w);
}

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
vec3 neighborhood(ivec2 pixel, vec3 center, out vec3 mean, out vec3 sigma) {
    vec2 jitter = f.temporal.xy*f.size.xy;
    ivec2 step_px = ivec2(jitter.x < 0.0 ? -1 : 1, jitter.y < 0.0 ? -1 : 1);
    ivec2 end_px = ivec2(f.size.xy)-1;
    ivec2 a = clamp(pixel+step_px,ivec2(0),end_px);
    ivec2 b = clamp(pixel-step_px,ivec2(0),end_px);
    vec3 right = texelFetch(source_tex,ivec2(a.x,pixel.y),0).rgb;
    vec3 down = texelFetch(source_tex,ivec2(pixel.x,a.y),0).rgb;
    vec3 diagonal = texelFetch(source_tex,a,0).rgb;
    vec2 t = abs(jitter);
    vec3 aligned = mix(mix(center,right,t.x),mix(down,diagonal,t.x),t.y);
    // Standalone renderers may supply wider projection offsets.
    if (max(t.x,t.y)>1.0) { aligned = source((vec2(pixel)+0.5)*f.size.zw+f.temporal.xy); }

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
    return mix(center,aligned,0.45);
}

vec4 temporal_resolve(vec2 uv) {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    float z = texelFetch(depth_tex,pixel,0).r;
    vec3 center = texelFetch(source_tex,pixel,0).rgb;
    vec4 prev = reproject(uv,z);
    if (f.clock.w == 0.0 || prev.w <= 0.0 || any(lessThan(prev.xyz,vec3(0.0))) ||
        any(greaterThanEqual(prev.xy,vec2(1.0))) || prev.z > 1.001) {
        return vec4(mix(center,source(uv+f.temporal.xy),0.45),z);
    }
    vec4 hist = textureLod(sampler2D(aux_tex,bilinear),prev.xy,0.0);
    float motion = length((prev.xy-uv)*f.size.xy);
    // A static edge can alternate sky and surface as jitter changes. Keep
    // variance-clipped history there, but not on a moving disocclusion.
    bool consistent = depth_match(hist.a,prev.z);
    if (!consistent) {
        // A bilinear depth between a bright foreground and the sky belongs
        // to neither. Rescue only a *matching* nearest color/depth pair.
        vec4 nearest = texelFetch(aux_tex,ivec2(prev.xy*f.size.xy),0);
        consistent = depth_match(nearest.a,prev.z);
        if (consistent) {
            hist = nearest;
        } else if (motion >= 1.0) {
            return vec4(mix(center,source(uv+f.temporal.xy),0.45),z);
        }
    }

    // Clip to the box along the color vector, preserving hue.
    vec3 mean;
    vec3 sigma;
    vec3 current = neighborhood(pixel,center,mean,sigma);
    vec3 delta = to_ycocg(hist.rgb) - mean;
    vec3 deviation = abs(delta) / (sigma*f.temporal.w + 0.0001);
    float scale = max(1.0,max(deviation.x,max(deviation.y,deviation.z)));
    vec3 clipped = max(from_ycocg(mean + delta/scale),vec3(0.0));
    float feedback = f.temporal.z / (1.0 + min(0.35,motion*0.025) + min(3.0,(scale-1.0)*0.3));
    if (!consistent) { feedback *= 0.8*(1.0-motion); }
    // Blend in compressed luminance. A single hot sample (e.g. a subpixel
    // reflection) cannot dominate the linear HDR history for several frames.
    float old_weight = feedback*(1.0+max(0.0,luma(current)));
    float new_weight = (1.0-feedback)*(1.0+luma(clipped));
    return vec4(min(vec3(65504.0),mix(current,clipped,old_weight/(old_weight+new_weight))),z);
}

vec4 shutter_blur(vec2 uv) {
    float z = depth_at(uv+f.temporal.xy);
    vec4 prev = reproject(uv,z);
    vec3 center = texelFetch(source_tex,ivec2(gl_FragCoord.xy),0).rgb;
    vec2 radius = (uv-prev.xy)*(0.5*f.shutter.x);
    vec2 r = radius*f.size.xy;
    float squared = dot(r,r);
    if (f.clock.w == 0.0 || prev.w <= 0.0 || squared < 0.16) { return vec4(center,1.0); }
    float pixels = sqrt(squared);
    radius *= min(1.0,f.shutter.y/pixels);
    int pairs = min(int(ceil(min(pixels,f.shutter.y))),(int(f.shutter.z)-1)/2);
    // Stratify undersampled long exposures to avoid comb-like copies of
    // highlights. Mirror the offsets so a stationary centroid never drifts.
    float phase = 0.0;
    if (min(pixels,f.shutter.y) > float(pairs)) {
        phase = fract(52.982*fract(dot(gl_FragCoord.xy,vec2(0.06711,0.005837))))-0.5;
    }
    vec3 sum = center;
    float weight = 1.0;
    for (int i=1; i<=pairs; ++i) {
        vec2 offset = radius*((float(i)+phase)/(float(pairs)+abs(phase)));
        for (int side=-1; side<=1; side+=2) {
            vec2 p = uv+float(side)*offset;
            if (all(greaterThanEqual(p,vec2(0.0))) && all(lessThan(p,vec2(1.0))) &&
                depth_match(depth_at(p+f.temporal.xy),z)) {
                sum += source(p);
                weight += 1.0;
            }
        }
    }
    return vec4(sum/weight,1.0);
}
