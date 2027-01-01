// Four lattice corners in parallel. Hash signed cell bits, not large floating
// point products, so the deck stays registered across render backends.
float cloud_noise(vec2 p) {
    uvec2 cell = uvec2(ivec2(floor(p)));
    uvec4 h = (cell.x + uvec4(0, 1, 0, 1)) * 1597334677u
            + (cell.y + uvec4(0, 0, 1, 1)) * 3812015801u;
    h = (h ^ (h >> 16u)) * 2246822519u;
    h = (h ^ (h >> 13u)) * 3266489917u;
    vec4 v = vec4(h >> 8u) * (1.0 / 16777216.0);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    vec2 rows = mix(v.xz, v.yw, f.x);
    return mix(rows.x, rows.y, f.y);
}

float cloud_bank(vec2 p, int octaves) {
    float density = 0.5;
    float amplitude = 0.49;
    for (int i = 0; i < octaves; ++i) {
        density += amplitude * (cloud_noise(p) - 0.5);
        p = vec2(1.64 * p.x - 1.23 * p.y, 1.23 * p.x + 1.64 * p.y);
        amplitude *= 0.57;
    }
    return density;
}

vec3 sunset_sky(vec3 ray, vec3 solar, vec4 deck) {
    float y = max(ray.y, 0.0);
    float separation = length(ray - frame.sun.xyz);
    float glow = exp(-5.0 * separation);
    vec3 sky = mix(vec3(3.4, 0.29, 0.009), vec3(1.25, 0.104, 0.064), smoothstep(0.0, 0.16, y));
    sky = mix(sky, vec3(0.126, 0.15, 0.49), smoothstep(0.1, 0.49, y));
    sky = mix(sky, vec3(0.044, 0.066, 0.24), smoothstep(0.55, 1.0, y));
    sky += glow * vec3(2.6, 0.38, 0.018) + exp(-29.0 * separation) * vec3(14.0, 5.0, 0.055);
    if (y <= 0.008 || deck.z <= 0.0) return sky + solar;

    // Perspective projection with a finite horizon. Probe a shorter octave
    // chain toward the light to separate glowing edges from deep interiors.
    vec2 p = ray.xz * (2.05 / (y + 0.14)) + deck.xy;
    float bias = 0.75 * (deck.z - 0.5);
#ifdef VELA_APP_CLOUD_LIGHT
    vec2 field = app_cloud_light(p, bias);
    float density = field.x;
    float light = field.y;
#else
    float density = cloud_bank(p, 7) + bias;
#endif
    float alpha = smoothstep(0.43, 0.565, density) * smoothstep(0.008, 0.139, y);
    if (alpha <= 0.0) return sky + solar;
#ifndef VELA_APP_CLOUD_LIGHT
    float shadow = cloud_bank(p + frame.sun.xz * 0.18, 5) + bias;
    float light = smoothstep(-0.1, 0.24, density - shadow + 0.33 * (0.54 - density));
#endif
    float heat = 1.0 - smoothstep(0.1, 0.51, y);
    vec3 shade = mix(vec3(0.064, 0.056, 0.155), vec3(0.33, 0.04, 0.057), heat);
    vec3 ember = mix(vec3(0.58, 0.16, 0.27), vec3(2.3, 0.22, 0.036), heat);
    vec3 cloud = mix(shade, ember, light * (0.55 + glow));
    float rim = (1.0 - smoothstep(0.46, 0.585, density)) * smoothstep(0.0, 0.7, light);
    cloud += vec3(3.6, 0.94, 0.18) * rim * (0.1 + heat + glow);
    return mix(sky, cloud, alpha) + solar * exp(-15.0 * alpha);
}
