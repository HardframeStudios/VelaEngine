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
    uvec4 vertices; // first word, words per vertex, light sets per vertex, maps + 1 when lit by baked light
    vec4 density;   // x: texels of the maps per metre
};
layout(std430, set = 3, binding = 1) readonly buffer BakedInstances { BakedInstance baked_instances[]; };
#endif

#if defined(ENTRY_prepass_fs) || (defined(ENTRY_vis_resolve_fs) && defined(VELA_BAKED_RESOLVE))
layout(set = 3, binding = 2) uniform texture2DArray baked_maps;
layout(set = 3, binding = 3) uniform sampler baked_sampler;
#ifdef VELA_BAKED_RESOLVE
vec3 baked_layer(vec2 uv, float level, uint layer) {
    return textureLod(sampler2DArray(baked_maps, baked_sampler), vec3(uv, float(layer)), level).rgb;
}
vec3 baked_from_maps(uint row, uint count, vec2 uv1, float level) {
    vec4 rect = baked_instances[row].rect;
    vec2 uv = rect.xy + uv1 * rect.zw;
    vec4 weights = baked_instances[row].weights;
    uvec4 layers = baked_instances[row].layers;
    vec3 sum = weights.x * baked_layer(uv, level, layers.x);
    if (count > 1u) { sum += weights.y * baked_layer(uv, level, layers.y); }
    if (count > 2u) { sum += weights.z * baked_layer(uv, level, layers.z); }
    if (count > 3u) { sum += weights.w * baked_layer(uv, level, layers.w); }
    return sum;
}
#else
vec3 baked_layer(vec2 uv, vec2 dx, vec2 dy, uint layer) {
    return textureGrad(sampler2DArray(baked_maps, baked_sampler), vec3(uv, float(layer)), dx, dy).rgb;
}
// Fields are read one by one: a copy of the record or an index that varies costs a prepass
// with much overdraw several times more than the maps themselves.
vec3 baked_from_maps(uint row, uint count, vec2 uv1, vec2 dx, vec2 dy) {
    if (count == 0u) { return vec3(0.0); }
    vec4 rect = baked_instances[row].rect;
    vec2 uv = rect.xy + uv1 * rect.zw;
    vec2 gx = dx * rect.zw;
    vec2 gy = dy * rect.zw;
    vec4 weights = baked_instances[row].weights;
    uvec4 layers = baked_instances[row].layers;
    vec3 sum = weights.x * baked_layer(uv, gx, gy, layers.x);
    if (count > 1u) { sum += weights.y * baked_layer(uv, gx, gy, layers.y); }
    if (count > 2u) { sum += weights.z * baked_layer(uv, gx, gy, layers.z); }
    if (count > 3u) { sum += weights.w * baked_layer(uv, gx, gy, layers.w); }
    return sum;
}
#endif
#endif

#if defined(ENTRY_prepass_vs) || defined(ENTRY_prepass_vs_virtual)
// Per vertex: the second UV set as unorm16x2, then one RGB9E5 word per light set.
layout(std430, set = 3, binding = 0) readonly buffer BakedVertices { uint baked_vertices[]; };
#ifdef VELA_BAKED_RESOLVE
// Vertex light, or the second UV set and -1 where maps light the instance. One varying:
// everything added here is paid for every covered layer of a prepass pixel.
layout(location = 8) out vec3 v_baked;
void baked_vertex(uint row, uint vertex) {
    v_baked = vec3(0.0);
    if (row >= uint(baked_instances.length())) { return; }
    uvec4 at = baked_instances[row].vertices;
    if (at.w == 0u) { return; }
    uint word = at.x + vertex * at.y;
    if (at.w > 1u) {
        v_baked = vec3(unpackUnorm2x16(baked_vertices[word]), -1.0);
        return;
    }
    vec4 weights = baked_instances[row].weights;
    if (at.z > 0u) { v_baked = weights.x * unpack_rgb9e5(baked_vertices[word + 1u]); }
    if (at.z > 1u) { v_baked += weights.y * unpack_rgb9e5(baked_vertices[word + 2u]); }
    if (at.z > 2u) { v_baked += weights.z * unpack_rgb9e5(baked_vertices[word + 3u]); }
    if (at.z > 3u) { v_baked += weights.w * unpack_rgb9e5(baked_vertices[word + 4u]); }
}
#else
layout(location = 8) out vec2 v_uv1;
layout(location = 9) out vec3 v_baked;
layout(location = 10) flat out uint v_row;
void baked_vertex(uint row, uint vertex) {
    v_row = row;
    v_uv1 = vec2(0.0);
    v_baked = vec3(0.0);
    if (row >= uint(baked_instances.length())) { return; }
    uvec4 at = baked_instances[row].vertices;
    if (at.w == 0u) { return; }
    uint word = at.x + vertex * at.y;
    v_uv1 = unpackUnorm2x16(baked_vertices[word]);
    if (at.z == 0u) { return; }
    vec4 weights = baked_instances[row].weights;
    v_baked = weights.x * unpack_rgb9e5(baked_vertices[word + 1u]);
    if (at.z > 1u) { v_baked += weights.y * unpack_rgb9e5(baked_vertices[word + 2u]); }
    if (at.z > 2u) { v_baked += weights.z * unpack_rgb9e5(baked_vertices[word + 3u]); }
    if (at.z > 3u) { v_baked += weights.w * unpack_rgb9e5(baked_vertices[word + 4u]); }
}
#endif
#endif

#ifdef ENTRY_prepass_fs
#ifdef VELA_BAKED_RESOLVE
layout(location = 8) in vec3 v_baked;
uint baked_light() {
    return v_baked.z < -0.5 ? packUnorm2x16(v_baked.xy) : pack_rgb9e5(v_baked);
}
#else
layout(location = 8) in vec2 v_uv1;
layout(location = 9) in vec3 v_baked;
layout(location = 10) flat in uint v_row;
uint baked_light() {
    vec2 dx = dFdx(v_uv1);
    vec2 dy = dFdy(v_uv1);
    if (v_row >= uint(baked_instances.length())) { return NO_LIGHT; }
    uint maps = baked_instances[v_row].vertices.w;
    if (maps == 0u) { return NO_LIGHT; }
    return pack_rgb9e5(v_baked + baked_from_maps(v_row, maps - 1u, v_uv1, dx, dy));
}
#endif
#endif
