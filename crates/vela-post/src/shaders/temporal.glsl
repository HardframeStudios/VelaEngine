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

vec4 temporal_resolve(vec2 uv) {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    float z = texelFetch(depth_tex,pixel,0).r;
    // A narrow reconstruction footprint keeps detail between jitter samples.
    vec3 center = texelFetch(source_tex,pixel,0).rgb;
    vec3 current = mix(center, source(uv + f.temporal.xy), 0.45);
    vec4 prev = reproject(uv,z);
    if (f.clock.w == 0.0 || prev.w <= 0.0 || any(lessThan(prev.xyz,vec3(0.0))) ||
        any(greaterThanEqual(prev.xy,vec2(1.0))) || prev.z > 1.001) {
        return vec4(current,z);
    }
    vec4 hist = textureLod(sampler2D(aux_tex,bilinear),prev.xy,0.0);
    float motion = length((prev.xy-uv)*f.size.xy);
    // A static edge can alternate sky and surface as jitter changes. Keep
    // variance-clipped history there, but not on a moving disocclusion.
    bool consistent = depth_match(hist.a,prev.z);
    if (!consistent && motion >= 1.0) { return vec4(current,z); }

    // Include both sides of edges in the variance envelope. Clip to the box
    // along the color vector, rather than rotating the hue per channel.
    vec3 sum = vec3(0.0);
    vec3 square = vec3(0.0);
    for (int y=-1; y<=1; ++y) {
        for (int x=-1; x<=1; ++x) {
            ivec2 p = clamp(pixel+ivec2(x,y),ivec2(0),ivec2(f.size.xy)-1);
            vec3 c = to_ycocg(texelFetch(source_tex,p,0).rgb);
            sum += c;
            square += c*c;
        }
    }
    vec3 mean = sum / 9.0;
    vec3 sigma = sqrt(max(square / 9.0 - mean*mean,vec3(0.0)));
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
    vec3 center = source(uv);
    vec2 radius = (uv-prev.xy)*(0.5*f.shutter.x);
    float pixels = length(radius*f.size.xy);
    if (f.clock.w == 0.0 || prev.w <= 0.0 || pixels < 0.4) { return vec4(center,1.0); }
    radius *= min(1.0,f.shutter.y/pixels);
    int pairs = min(int(ceil(min(pixels,f.shutter.y))),(int(f.shutter.z)-1)/2);
    vec3 sum = center;
    float weight = 1.0;
    for (int i=1; i<=pairs; ++i) {
        vec2 offset = radius*(float(i)/float(pairs));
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
