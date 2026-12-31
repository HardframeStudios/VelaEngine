
// Each direction has 16 prefixes of premultiplied single scattering
// and opacity. No scene-depth readback, ray march or phase law in the resolve.
vec2 wx_direction(vec3 v) {
    float q = v.z / max(1e-7, abs(v.x) + abs(v.z));
    if (v.x < 0.0) q = (v.z < 0.0 ? -2.0 : 2.0) - q;
    float y = clamp(v.y * inversesqrt(max(dot(v, v), 1e-12)), -1.0, 1.0);
    return vec2(0.5 + 0.25 * q, 0.5 + 0.5 * sign(y) * sqrt(abs(y)));
}

vec4 wx_prefix(vec2 local, float bank, float index) {
    float row = floor(index * 0.5);
    vec2 origin = vec2((index - row * 2.0) * 0.5, row * 0.125);
    return textureLod(sampler2DArray(forecast, weather_filter), vec3(origin + local, bank + 4.0), 0.0);
}

vec4 wx_integrated(vec3 ray, float d, float bank, vec3 origin, float level, float weight) {
    // Reproject the surface endpoint into this prediction's world-oriented
    // sphere. Camera turns cost no refresh; reject stale fog on teleports.
    vec3 delta = frame.eye.xyz - origin;
    vec2 uv = wx_direction(ray * d + delta);
    float texel = 1.0 / float(textureSize(forecast, 0).x);
    vec2 local = vec2(0.5 * texel) + uv * (vec2(0.5, 0.125) - texel);
    vec4 near = vec4(0.0);
    // Sky and distant terrain only need the last prefix.
    if (level > 0.0 && weight < 1.0) near = wx_prefix(local, bank, level - 1.0);
    vec4 far = wx_prefix(local, bank, level);
    float lag = max(length(delta.xz) / WX_DISTANCE, abs(delta.y) / WX_HEIGHT);
    return mix(near, far, weight) * (1.0 - smoothstep(0.12, 0.62, lag));
}

vec3 app_air(vec3 ray, float distance_to_hit, vec3 hdr) {
    float d = min(distance_to_hit, WX_DISTANCE);
    if (!active_weather(WX_FOG) || d <= WX_DISTANCE * 0.023) return hdr;
    // Endpoints are quadratic in distance. Interpolate in metres, including
    // the implicit transparent prefix at the start of the medium.
    float coord = (d / WX_DISTANCE - 0.023) * (256.0 / 0.977);
    float level = min(floor(sqrt(max(coord, 0.0))), 15.0);
    float weight = clamp((coord - level * level) / (2.0 * level + 1.0), 0.0, 1.0);
#ifdef WX_SPLIT
    vec3 banks = weather.fog.xyz;
#else
    vec3 banks = weather.banks.xyz;
#endif
    vec4 air = wx_integrated(ray, d, banks.y, weather.origin_b.xyz, level, weight);
    if (banks.z < 1.0) {
        vec4 a = wx_integrated(ray, d, banks.x, weather.origin_a.xyz, level, weight);
        air = mix(a, air, banks.z);
    }
    return hdr * (1.0 - air.a) + air.rgb * vec3(2.0, 1.0, 1.0);
}
