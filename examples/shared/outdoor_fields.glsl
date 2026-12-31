// Included in the visibility resolve only when a field was requested. The
// transport basis is attached to world/deck coordinates, not the camera.
layout(set = 2, binding = 21) uniform texture2DArray fields;
layout(set = 2, binding = 22) uniform sampler field_sampler;

Surface app_surface(Surface s, uint id) { return s; }

// G: mean transmission. BA: signed first circular harmonic, projected
// onto the moving sun (the directional component vanishes at noon).
float sun_access(vec4 t) {
    return clamp(t.g + dot(t.ba - vec2(0.5), frame.sun.xz), 0.0, 1.0);
}

#ifdef VELA_APP_INDIRECT
vec3 app_indirect(Surface s, vec3 bent, vec3 hemi) {
    // The atlas covers the starting grove only. Fade before the streamed
    // plots wrap and before reaching the crowns. No screen-space history.
    vec2 xz = abs(s.p.xz);
    float weight = (1.0 - smoothstep(52.0, 64.0, max(xz.x, xz.y)))
                 * (1.0 - smoothstep(2.0, 8.0, s.p.y));
    if (weight <= 0.0) return hemi;
    vec4 t = textureLod(sampler2DArray(fields, field_sampler), vec3(s.p.xz / 128.0 + 0.5, 0.0), 0.0);
    float open = sun_access(t);
    float leaf = (1.0 - t.g) * (1.0 - t.r);
    // Cool skylight in shadow, light returned by the leaves and warm
    // secondary light in gaps. Never change primary sunlight or CSM.
    vec3 filtered = hemi * mix(vec3(0.46, 0.65, 0.94), vec3(1.05, 1.15, 1.24), t.g);
    filtered += frame.sky.rgb * vec3(0.22, 0.58, 0.21) * leaf;
    filtered += frame.radiance.rgb * vec3(0.045, 0.067, 0.081)
              * (open * open * (1.0 - t.r) * (0.65 + 0.35 * bent.y));
    return mix(hemi, filtered, weight);
}
#endif

#ifdef VELA_APP_CLOUD_LIGHT
vec2 app_cloud_light(vec2 p, float bias) {
    // Seamless moving deck. A second, finer octave breaks up the silver
    // lining near the zenith without a second procedural noise chain.
    vec2 uv = (p - vec2(4.0, -5.0)) / 16.0 + 0.5;
    vec4 t = textureLod(sampler2DArray(fields, field_sampler), vec3(uv, CLOUD_LAYER), 0.0);
    float wisp = textureLod(sampler2DArray(fields, field_sampler), vec3(uv * 7.0, CLOUD_LAYER), 0.0).r;
    float density = t.r + bias + (wisp - 0.5) * 0.108;
    float rim = 1.25 * (sun_access(t) - t.g);
    float light = smoothstep(0.02, 0.90, 0.63 * t.g + rim + 0.52 * (0.63 - density));
    return vec2(density, light);
}
#endif
