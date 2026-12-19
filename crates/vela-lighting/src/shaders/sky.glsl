#ifdef VELA_SUNSET_CLOUDS
#include "sunset.glsl"
#endif
// Angular separation via chord length retains precision at the solar limb.
// Geometry occludes the disk before the atmosphere attenuates its radiance.
vec3 sky_radiance(vec3 ray_dir) {
    vec3 sky = fog_u.clear_and_observer.rgb;
    float radius = frame.environment.w;
    if (radius > 0.0) {
        // The direct-light input is normal irradiance E. A uniform disk of
        // angular radius theta subtends projected solid angle pi*sin^2(theta).
        // Smooth symmetrically in projected area to retain its flux. Chord
        // length avoids cancellation for small angles: sin^2(t) = c^2(1-c^2/4).
        float sin_radius = sin(clamp(radius, 1e-6, 1.57079633));
        float sin2 = sin_radius * sin_radius;
        vec3 chord = ray_dir - frame.sun.xyz;
        float c2 = dot(chord, chord);
        float projected = c2 * (1.0 - 0.25 * c2);
        float edge = max(min(0.1 * sin2, 1.0 - sin2), 1e-15);
        float disk = (c2 < 2.0) ? smoothstep(-edge, edge, sin2 - projected) : 0.0;
#ifdef VELA_SUNSET_CLOUDS
        if (frame.sunset.w > 0.0) {
            return sunset_sky(ray_dir, frame.radiance.rgb * (disk / (3.14159265 * sin2)), frame.sunset);
        }
#endif
        // At grazing solar elevations, long paths through the atmosphere
        // tint the horizon while preserving the original color overhead.
        float dusk = 1.0 - smoothstep(0.0, 0.4, abs(frame.sun.y));
        float haze = exp(-4.5 * abs(ray_dir.y)) * dusk;
        vec3 amber = frame.radiance.rgb * vec3(0.147, 0.105, 0.060);
        sky = mix(sky, amber, haze);
        // Long, wind-stretched wisps on the upper hemisphere. Use direction
        // rather than screen UVs so the pattern stays put while looking around.
        // The wisps end at the horizon: below it every term is weighted by zero.
        if (ray_dir.y > 0.0) {
            vec3 p = ray_dir * vec3(3.2, 19.0, 3.2);
            float banks = grain_noise(p);
            float streaks = grain_noise(p * 3.1 + vec3(1.8 * banks));
            float mist = smoothstep(0.46, 0.73, 0.67 * banks + 0.33 * streaks);
            sky = mix(sky, mix(vec3(0.88), amber * 1.29, dusk), mist * 0.38 * smoothstep(0.0, 0.14, ray_dir.y));
        }
        sky += frame.radiance.rgb * (disk / (3.14159265 * sin2));
    }
    return sky;
}
