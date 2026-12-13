// Intersect the ray to the sun with the surface. Warped wave fronts create
// narrow bright bands that travel continuously over terrain and moving fish.
public fn caustics(p: vec3f, sun: vec3f, time: f32) -> f32 {
    let q = (p.xz + (12.0 - p.y) * sun.xz / max(sun.y, 0.1)) * 1.6;
    let wave = sin(q + sin(q.yx * 1.7 + time * 0.63) + vec2f(time, -time) * 0.46);
    let focus = 1.0 - smoothstep(0.0, 0.34, abs(wave.x + wave.y));
    return 0.74 + focus * focus * 1.7;
}

public fn scatter(rgb: vec3f, p: vec3f, eye: vec3f) -> vec3f {
    let transmission = exp(-vec3f(0.056, 0.027, 0.021) * distance(p, eye));
    let haze = vec3f(0.007, 0.089, 0.157);
    return mix(haze, rgb, transmission);
}
