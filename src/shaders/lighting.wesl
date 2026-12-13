// Match the software backend. Work in linear RGB until the sRGB target.
public fn tonemap(radiance: vec3f) -> vec3f {
    let c = max(radiance, vec3f(0.0));
    return (c * (c * 2.51 + 0.03)) / (c * (c * 2.43 + 0.59) + 0.14);
}
