// SurfaceShader source, evaluated in scene coordinates. Contact shadows,
// moving casters, specular light and the sky remain the renderer's own.
#define VELA_APP_MATERIAL 1
#define VELA_APP_SUN 1
#define VELA_APP_INDIRECT 1
#define VELA_APP_AIR 1
layout(std140, set = 2, binding = 20) uniform WeatherParams {
    vec4 banks;
#ifdef WX_TRANSPORT
    vec4 origin_a;
    vec4 origin_b;
#ifdef WX_SPLIT
    vec4 lighting;
    vec4 fog;
#endif
#endif
} weather;
layout(set = 2, binding = 21) uniform texture2DArray forecast;
layout(set = 2, binding = 22) uniform sampler weather_filter;

#ifdef ALPINE
const float WX_RANGE = 1600.0;
const float WX_BASE = -80.0;
const float WX_HEIGHT = 135.0;
const float WX_DISTANCE = 710.0;
const float WX_EXTINCTION = 0.0092;
#else
const float WX_RANGE = 128.0;
const float WX_BASE = -0.5;
const float WX_HEIGHT = 5.4;
const float WX_DISTANCE = 68.0;
const float WX_EXTINCTION = 0.105;
#endif
const uint WX_LIGHT = 1u;
const uint WX_WATER = 2u;
const uint WX_COVER = 4u;
const uint WX_FOG = 8u;
const uint WX_SHADE = 16u;

bool active_weather(uint mask) { return (uint(weather.banks.w) & mask) != 0u; }
float wx_fade(vec2 xz) {
    vec2 edge = abs(xz) / WX_RANGE;
    return 1.0 - smoothstep(0.405, 0.5, max(edge.x, edge.y));
}
vec4 wx_sample(vec2 xz, float layer) {
    vec2 uv = xz / WX_RANGE + 0.5;
#ifdef LIVE_WEATHER
    vec3 banks = weather.banks.xyz;
#ifdef WX_SPLIT
    // Lighting and ambient visibility can change between weather predictions.
    if (layer >= 2.0) banks = weather.lighting.xyz;
#endif
    vec4 b = textureLod(sampler2DArray(forecast, weather_filter), vec3(uv, banks.y + layer), 0.0);
    // Uniform across the entire frame. Do not read a second volume when
    // rendering takes longer than the requested prediction interval.
    if (banks.z >= 1.0) return b;
    vec4 a = textureLod(sampler2DArray(forecast, weather_filter), vec3(uv, banks.x + layer), 0.0);
    return mix(a, b, banks.z);
#else
    return textureLod(sampler2DArray(forecast, weather_filter), vec3(uv, layer), 0.0);
#endif
}
Surface app_surface(Surface s, uint id) { return s; }

// Water film: preserve a rough substrate around the margins, flatten only
// standing water. Reflect a proxy for the bright sky through the gaps in
// the crowns. No recursive tracing or dependence on screen-space history.
Surface app_material(Surface s) {
#ifdef WX_AMBIENT
    // The optional sixth layer is world-fixed. Interpolate between the
    // understory, shrub and canopy predictions relative to the local floor.
    // Restoring GTAO (4) bypasses this term, never multiply both.
    if ((frame.flags.x & STAGE_GTAO) == 0u) {
        float footprint = wx_fade(s.p.xz);
        if (footprint > 0.0) {
            vec4 v = wx_sample(s.p.xz, 5.0);
            float h = s.p.y - (v.a - 0.5) * 5.2;
            float visibility = mix(v.r, v.g, smoothstep(0.0, 0.55, h));
            visibility = mix(visibility, v.b, smoothstep(0.55, 2.0, h));
            // A hit on a blade usually has another blade alongside it.
            // Account for this sub-texel overlap only in the undergrowth.
            float overlap = (1.0 - smoothstep(0.75, 2.90, h)) * (s.base.w == FOLIAGE ? 1.0 : 0.22);
            visibility *= mix(1.0, visibility, overlap);
            s.ao *= mix(1.0, visibility, footprint);
        }
    }
#endif
    if (!active_weather(WX_WATER | WX_COVER)) return s;
    float fade = wx_fade(s.p.xz);
#ifndef ALPINE
    if (s.base.w != SOIL && s.base.w != WEATHERED_STONE && s.base.w != BARK) return s;
    fade *= 1.0 - smoothstep(2.1, 5.0, s.p.y);
#endif
    if (fade <= 0.0) return s;
    vec4 ground = wx_sample(s.p.xz, 1.0);
#ifdef ALPINE
    vec3 p = s.p * vec3(0.60, 0.83, 0.60);
    float grain = grain_noise(p) * 0.68 + grain_noise(p * 3.9) * 0.32;
#else
    vec3 p = s.p * vec3(4.2, 1.4, 4.2);
    float grain = grain_noise(p) * 0.66 + grain_noise(p * 5.7) * 0.34;
#endif
    float up = max(s.n.y, 0.0);
    float snow = 0.0;
    if (active_weather(WX_COVER)) {
        snow = smoothstep(0.22, 0.76, ground.b + (grain - 0.5) * 0.38) * smoothstep(0.24, 0.78, up);
        float moss = smoothstep(0.24, 0.73, ground.a + (grain - 0.5) * 0.63);
        vec3 coat = s.base.rgb;
#ifdef ALPINE
        // Take the pale static cap back to shale before accumulating the
        // predicted snow. Otherwise a warm forecast could never thaw it.
        float old_ice = smoothstep(0.43, 0.74, min(coat.r, coat.b));
        float strata = grain_noise(p * vec3(0.31, 1.37, 0.31));
        coat = mix(coat, vec3(0.14, 0.13, 0.15), old_ice);
        coat *= mix(vec3(0.28, 0.36, 0.47), vec3(1.04, 1.0, 0.91), strata * 0.65 + grain * 0.35);
        moss *= 1.0 - smoothstep(16.0, 55.0, s.p.y);
#else
        if (s.base.w == SOIL) moss *= 0.38;
#endif
        vec3 lichen = mix(vec3(0.012, 0.044, 0.018), vec3(0.16, 0.235, 0.045), grain);
        coat = mix(coat, lichen, moss * 0.88);
        vec3 ice = mix(vec3(0.30, 0.48, 0.77), vec3(0.87, 0.95, 1.0), grain);
        s.base.rgb = mix(s.base.rgb, mix(coat, ice, snow), fade);
        s.glow.w = mix(s.glow.w, 0.68, snow * fade);
    }
    if (active_weather(WX_WATER)) {
        float wet = fade * (1.0 - snow) * clamp(ground.r * (0.86 + grain * 0.29), 0.0, 1.0);
        float pool = smoothstep(0.33, 0.66, ground.g + (grain - 0.5) * 0.54);
        pool *= fade * (1.0 - snow) * smoothstep(0.89, 0.997, up);
#ifndef ALPINE
        if (s.base.w != SOIL) pool = 0.0;
#endif
        s.base.rgb *= 1.0 - 0.42 * wet;
        s.glow.w = mix(s.glow.w, 0.32, wet);
        if (pool > 0.001) {
            s.base.rgb *= 1.0 - 0.58 * pool;
            s.glow.w = mix(s.glow.w, 0.145, pool);
            vec3 water_n = normalize(vec3(0.021 * (grain - 0.5), 1.0, 0.015 * (grain_noise(p * 2.3) - 0.5)));
            s.n = normalize(mix(s.n, water_n, pool));
            vec3 eye = normalize(frame.eye.xyz - s.p);
            vec3 r = reflect(-eye, water_n);
            float fresnel = 0.045 + 0.955 * pow(clamp(1.0 - dot(eye, water_n), 0.0, 1.0), 5.0);
            vec4 canopy = wx_sample(s.p.xz + r.xz * (4.8 / max(0.16, r.y)), 0.0);
            float beam = pow(max(dot(r, frame.sun.xyz), 0.0), 45.0);
            vec3 sky = frame.sky.rgb * vec3(1.1, 1.25, 1.64) + frame.radiance.rgb * (0.30 * beam);
            s.glow.rgb += sky * pool * fresnel * (0.18 + 0.82 * canopy.a);
        }
    }
    return s;
}

#ifdef WX_TRANSPORT
// The two prelit hemispheres include the crown term. Evaluate single-effect
// debug views from the original channels so J and Y stay independent.
bool wx_prelit() {
#ifdef ALPINE
    return active_weather(WX_LIGHT);
#else
    return active_weather(WX_LIGHT) && active_weather(WX_SHADE);
#endif
}
#endif

float app_sun(Surface s) {
    float fade = wx_fade(s.p.xz);
    if (fade <= 0.0 || !active_weather(WX_LIGHT | WX_SHADE)) return 1.0;
#ifdef WX_TRANSPORT
    if (wx_prelit()) {
        float direct = wx_sample(s.p.xz, 3.0).a;
#ifndef ALPINE
        float filtered = wx_sample(s.p.xz, 2.0).a;
        direct = mix(filtered, direct, smoothstep(2.0, 6.0, s.p.y));
#endif
        return mix(1.0, direct, fade);
    }
#endif
    vec4 light = wx_sample(s.p.xz, 0.0);
    float sun = active_weather(WX_LIGHT) ? mix(0.54, 1.0, light.r) : 1.0;
#ifndef ALPINE
    if (active_weather(WX_SHADE)) {
        float floor_mask = 1.0 - smoothstep(2.0, 6.0, s.p.y);
        sun *= mix(1.0, light.g, 0.82 * floor_mask);
    }
#endif
    return mix(1.0, sun, fade);
}

vec3 app_indirect(Surface s, vec3 bent, vec3 hemi) {
    float fade = wx_fade(s.p.xz);
#ifndef ALPINE
    fade *= 1.0 - smoothstep(3.0, 9.0, s.p.y);
#endif
    if (fade <= 0.0 || !active_weather(WX_LIGHT | WX_SHADE)) return hemi;
#ifdef WX_TRANSPORT
    if (wx_prelit()) {
        float up = 0.5 + 0.5 * bent.y;
        vec3 lit = mix(wx_sample(s.p.xz, 2.0).rgb, wx_sample(s.p.xz, 3.0).rgb, up);
        // Keep any high-frequency environment detail above the base hemisphere.
        vec3 detail = hemi - mix(frame.ground.rgb, frame.sky.rgb, up);
        return mix(hemi, max(lit + detail, vec3(0.0)), fade);
    }
#endif
    vec4 light = wx_sample(s.p.xz, 0.0);
    vec3 lit = hemi;
    if (active_weather(WX_LIGHT)) {
        lit *= mix(vec3(0.62, 0.81, 1.17), vec3(1.02, 1.13, 1.16), light.a);
        lit += frame.radiance.rgb * vec3(0.053, 0.086, 0.096) * (0.69 + 0.31 * bent.y) * light.b;
        lit += frame.sky.rgb * vec3(0.17, 0.42, 0.17) * (1.0 - light.a) * light.r;
    }
#ifndef ALPINE
    if (active_weather(WX_SHADE)) lit *= mix(vec3(0.59, 0.71, 0.89), vec3(1.0), light.g);
#endif
    return mix(hemi, lit, fade);
}

#ifndef WX_TRANSPORT
// The overlapping fourth component of each slab prevents a discontinuity
// when the ray crosses an RGBA boundary. Clip the march to the mist box.
float wx_voxel(vec3 p) {
    float h = clamp((p.y - WX_BASE) / WX_HEIGHT, 0.0, 1.0);
#ifdef DEEP_MIST
    float slab = min(floor(h * 3.0), 2.0);
    float level = h * 9.0 - slab * 3.0;
#else
    float slab = 0.0;
    float level = h * 3.0;
#endif
    vec4 density = wx_sample(p.xz, 2.0 + slab);
    int i = clamp(int(level), 0, 2);
    return mix(density[i], density[i+1], level - float(i)) * wx_fade(p.xz)
         * smoothstep(0.0, 0.08, h) * (1.0 - smoothstep(0.81, 1.0, h));
}

vec3 app_air(vec3 ray, float distance_to_hit, vec3 hdr) {
    if (!active_weather(WX_FOG)) return hdr;
    vec3 half_size = vec3(WX_RANGE, WX_HEIGHT, WX_RANGE) * 0.5;
    vec3 origin = frame.eye.xyz - vec3(0.0, WX_BASE + half_size.y, 0.0);
    vec3 inv = mix(vec3(-1.0), vec3(1.0), greaterThanEqual(ray, vec3(0.0))) / max(abs(ray), vec3(1e-6));
    vec3 ta = (-half_size - origin) * inv;
    vec3 tb = ( half_size - origin) * inv;
    vec3 lo = min(ta, tb);
    vec3 hi = max(ta, tb);
    float begin = max(max(lo.x, lo.z), max(lo.y, WX_DISTANCE * 0.023));
    float end = min(min(hi.x, hi.z), min(hi.y, min(distance_to_hit, WX_DISTANCE)));
    if (end <= begin) return hdr;
#ifdef DEEP_MIST
    const int STEPS = 8;
#else
    const int STEPS = 4;
#endif
    float stride = (end - begin) / float(STEPS);
    float density = 0.0;
    for (int k = 0; k < STEPS; ++k) {
        float t = begin + (float(k) + 0.5) * stride;
        density += wx_voxel(frame.eye.xyz + ray * t);
    }
    float sunward = pow(max(dot(ray, frame.sun.xyz), 0.0), 9.0);
    float optical = min(density * stride * WX_EXTINCTION, 1.55);
    vec3 air = frame.sky.rgb * vec3(0.76, 0.92, 1.14) + frame.radiance.rgb * (0.013 + 0.082 * sunward);
    return mix(hdr, air, 1.0 - exp(-optical));
}
#endif
