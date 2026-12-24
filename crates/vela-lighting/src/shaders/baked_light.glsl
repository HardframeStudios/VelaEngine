// Baked light of one surface: what a white matt surface sends out there, linear RGB.
// It travels from the prepass to the resolve as RGB9E5 in an integer target.
const uint NO_LIGHT = 0xffffffffu;

uint pack_rgb9e5(vec3 light) {
    // Below the all-ones pattern, which says "no baked light".
    vec3 c = clamp(light, vec3(0.0), vec3(65280.0));
    float top = max(c.r, max(c.g, c.b));
    int e = max(int(floatBitsToUint(top) >> 23u) - 127, -16) + 1;
    float unit = exp2(float(e - 9));
    if (floor(top / unit + 0.5) >= 512.0) { unit *= 2.0; e += 1; }
    uvec3 q = uvec3(floor(c / unit + vec3(0.5)));
    return q.r | (q.g << 9u) | (q.b << 18u) | (uint(e + 15) << 27u);
}

vec3 unpack_rgb9e5(uint v) {
    float unit = exp2(float(v >> 27u) - 24.0);
    return vec3(uvec3(v, v >> 9u, v >> 18u) & uvec3(511u)) * unit;
}

#if defined(ENTRY_prepass_vs) || defined(ENTRY_prepass_vs_virtual) || defined(ENTRY_prepass_fs) || (defined(ENTRY_vis_resolve_fs) && defined(VELA_BAKED_RESOLVE))
struct BakedInstance {
    vec4 rect;      // offset and scale of the second UV set in its layer
    vec4 weights;
    uvec4 layers;   // of `baked_maps`, NO_LIGHT for none
    uvec4 vertices; // first word, words per vertex, light sets per vertex, 1 when lit by baked light
};
layout(std430, set = 3, binding = 1) readonly buffer BakedInstances { BakedInstance baked_instances[]; };
#endif

#if defined(ENTRY_prepass_fs) || (defined(ENTRY_vis_resolve_fs) && defined(VELA_BAKED_RESOLVE))
layout(set = 3, binding = 2) uniform texture2DArray baked_maps;
layout(set = 3, binding = 3) uniform sampler baked_sampler;
vec3 baked_from_maps(BakedInstance b, vec2 uv1, vec2 dx, vec2 dy) {
    vec2 uv = b.rect.xy + uv1 * b.rect.zw;
    vec3 sum = vec3(0.0);
    for (int k = 0; k < 4; k = k + 1) {
        if (b.layers[k] != NO_LIGHT) {
            sum += b.weights[k] * textureGrad(sampler2DArray(baked_maps, baked_sampler),
                vec3(uv, float(b.layers[k])), dx * b.rect.zw, dy * b.rect.zw).rgb;
        }
    }
    return sum;
}
#endif

#if defined(ENTRY_prepass_vs) || defined(ENTRY_prepass_vs_virtual)
// Per vertex: the second UV set as unorm16x2, then one RGB9E5 word per light set.
layout(std430, set = 3, binding = 0) readonly buffer BakedVertices { uint baked_vertices[]; };
layout(location = 8) out vec2 v_uv1;
layout(location = 9) out vec3 v_baked;
layout(location = 10) flat out uint v_row;
void baked_vertex(uint row, uint vertex) {
    v_row = row;
    v_uv1 = vec2(0.0);
    v_baked = vec3(0.0);
    if (row >= uint(baked_instances.length())) { return; }
    BakedInstance b = baked_instances[row];
    if (b.vertices.w == 0u) { return; }
    uint at = b.vertices.x + vertex * b.vertices.y;
    v_uv1 = unpackUnorm2x16(baked_vertices[at]);
    for (uint k = 0u; k < b.vertices.z; k = k + 1u) {
        v_baked += b.weights[k] * unpack_rgb9e5(baked_vertices[at + 1u + k]);
    }
}
#endif

#ifdef ENTRY_prepass_fs
layout(location = 8) in vec2 v_uv1;
layout(location = 9) in vec3 v_baked;
layout(location = 10) flat in uint v_row;
uint baked_light() {
    vec2 dx = dFdx(v_uv1);
    vec2 dy = dFdy(v_uv1);
    if (v_row >= uint(baked_instances.length())) { return NO_LIGHT; }
    BakedInstance b = baked_instances[v_row];
    if (b.vertices.w == 0u) { return NO_LIGHT; }
#ifdef VELA_BAKED_RESOLVE
    return packUnorm2x16(v_uv1);
#else
    return pack_rgb9e5(v_baked + baked_from_maps(b, v_uv1, dx, dy));
#endif
}
#endif
