// Pile that leans one way in one stroke of the brush and the other way in the next. Seen
// along the lean it is light, against it dark: no map can hold that, it depends on the eye.
layout(std140, set = 2, binding = 20) uniform Rug {
    vec4 worn;  // colour and roughness where feet went
    float stroke; // width in metres
    float lean;   // how much the direction shows, 0..1
    float fibres; // per metre
} rug;
layout(set = 2, binding = 21) uniform texture2DArray rug_maps;
layout(set = 2, binding = 22) uniform sampler rug_sampler;

// 0 lies in the world, 1 is a roll that turns with its object.
Surface app_surface(Surface s, uint id) {
    vec3 at = id == 0u ? s.p : s.object_p;
    float across = id == 0u ? at.x : at.y;
    float side = fract(across / (2.0 * rug.stroke)) - 0.5;
    float edge = min(abs(side), 0.5 - abs(side)) * 2.0 * rug.stroke;
    float way = sign(side) * smoothstep(0.0, 0.03, edge);
    vec3 along = id == 0u ? vec3(0.0, 0.0, 1.0) : normalize(cross(vec3(0.0, 1.0, 0.0), s.n) + vec3(1e-4));
    float facing = dot(normalize(frame.eye.xyz - s.p), along) * way;
    float fibre = grain_noise(at * rug.fibres);
    s.base.rgb *= (1.0 + rug.lean * facing) * (0.7 + 0.6 * fibre);
    if (id == 0u) {
        float worn = textureLod(sampler2DArray(rug_maps, rug_sampler), vec3(at.xz / 8.0 + 0.5, 0.0), 0.0).r;
        s.base.rgb = mix(s.base.rgb, rug.worn.rgb * (0.85 + 0.3 * fibre), worn);
        s.glow.w = mix(s.glow.w, rug.worn.a, worn);
    }
    return s;
}
