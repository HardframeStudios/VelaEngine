// Match the software backend. Work in linear RGB until the sRGB target.
public fn tonemap(radiance: vec3f) -> vec3f {
    let c = max(radiance, vec3f(0.0));
    return (c * (c * 2.51 + 0.03)) / (c * (c * 2.43 + 0.59) + 0.14);
}

// Karis analytical GGX split-sum directional albedo fit (F0 * ab.x + ab.y).
public fn env_brdf_approx(nv: f32, rough: f32) -> vec2f {
    let c0 = vec4f(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4f(1.0, 0.0425, 1.04, -0.04);
    let r = rough * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
    return clamp(vec2f(-1.04, 1.04) * a004 + r.zw, vec2f(0.0), vec2f(1.0));
}
