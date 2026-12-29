#pragma once
// Dielectric detail codes match SurfaceDetail in geometry.rs. No secondary
// textures or geometry passes. Soil and stone use world space so adjacent tiles
// share one continuous pattern; bark and leaves move with their instances.
const float FOLIAGE = -1.0;
const float BARK = -2.0;
const float WEATHERED_STONE = -3.0;
const float SOIL = -4.0;

vec3 surface_color(Surface i, vec3 n, float rough, float dist, vec3 base) {
    float amount = clamp(frame.environment.y, 0.0, 1.0);
    if (amount <= 0.0 || dist >= 28.0) { return base; }
    float weight = amount * smoothstep(0.55, 0.9, rough) * (1.0 - smoothstep(12.0, 28.0, dist));
    // Every branch below mixes from `base` by `weight`: a smooth surface keeps it.
    if (weight <= 0.0) { return base; }
    float kind = i.base.w;
    if (kind == FOLIAGE) {
        // Ambient occlusion at the crown of the root, not on the blade tips.
        float tip = smoothstep(0.0, 0.45, i.object_p.y);
        float variation = grain_noise(i.object_p * 6.0);
        return base * mix(1.0, (0.32 + 0.68 * tip) * (0.63 + 0.82 * variation), weight);
    }
    vec3 p = i.object_p;
    if (kind == BARK) {
        vec3 q = p * vec3(1.0, 0.18, 1.0);
        float warp = grain_noise(q * 7.0);
        float flake = grain_noise(q * 28.0 + vec3(2.4 * warp));
        float fleck = grain_noise(p * 93.0);
        float fissure = smoothstep(0.018, 0.14, abs(flake - 0.46 + 0.13 * (fleck - 0.5)));
        float age = smoothstep(0.05, 0.94, p.y + warp * 0.45);
        float relief = (0.31 + 0.89 * fissure) * (0.12 + 0.94 * fleck + 0.72 * warp);
        vec3 wood = base * relief * (0.43 + 0.57 * age);
        float lichen = smoothstep(0.71, 0.86, warp * 0.64 + fleck * 0.39);
        return mix(base, mix(wood, vec3(0.31, 0.34, 0.19), lichen), weight);
    }
    if (kind == WEATHERED_STONE || kind == SOIL) {
        p = i.p + frame.origin.xyz;
        float broad = grain_noise_tiled(p * 2.4, 3072.0);
        float chips = grain_noise_tiled(p * 17.0 + vec3(broad), 21760.0);
        float grit = grain_noise_tiled(p * 108.0, 138240.0);
        float patch = broad * 0.52 + chips * 0.32 + grit * 0.16;
        vec3 color = base * (0.14 + 0.72 * chips + 0.89 * grit);
        if (kind == WEATHERED_STONE) {
            float moss = smoothstep(0.57, 0.68, patch + 0.20 * n.y);
            color = mix(color, vec3(0.092, 0.144, 0.021) * (0.15 + 1.55 * grit), moss);
        } else {
            color *= 0.34 + 1.28 * broad;
            color = mix(color, vec3(0.33, 0.26, 0.16) * grit, smoothstep(0.61, 0.72, patch));
        }
        return mix(base, color, weight);
    }
    p.y *= 0.15 + 0.85 * abs(n.y);
    float coarse = grain_noise(p * 4.0);
    float ridges = grain_noise(p * 27.0 + vec3(coarse));
    float fine = grain_noise(p * 114.0);
    float grain = clamp(0.93 + (coarse - 0.5) * 0.92 + (ridges - 0.5) * 1.32 + (fine - 0.5) * 1.1, 0.13, 1.95);
    return base * mix(1.0, grain, weight);
}

// Thin sheets transmit most strongly when viewed toward the light. The
// incident flux is still masked by both the static and moving shadow layers.
vec3 transmitted_sun(vec3 albedo, vec3 normal, vec3 view_dir) {
    float forward = max(dot(-view_dir, frame.sun.xyz), 0.0);
    float back = max(-dot(normal, frame.sun.xyz), 0.0);
    float wrap = (0.085 + 0.915 * back) * (0.055 + 0.19 * forward * forward * forward);
    return mix(albedo, sqrt(max(albedo, vec3(0.0))), 0.11) * wrap;
}
