#ifdef VELA_BAKED
// Baked light, in units of what a white matte surface sends out. The prepass writes one word
// per pixel, the resolve turns it into light. `gpu_baked.rs` describes the records.
layout(std430, set = 3, binding = 0) readonly buffer BakedRecords { uint baked_records[]; };

const uint BAKED_ROWS = 4u;    // Words before the table of instance rows.
const uint BAKED_LEVELS = 7u;  // Words of a record before its levels, and of each level.
const uint BAKED_MAPPED = 0x80000000u;
const uint NO_LIGHT = 0xffffffffu;

vec3 unpack_rgb9e5(uint word) {
    float quantum = uintBitsToFloat(((word >> 27u) + 103u) << 23u);
    return vec3(float(word & 511u), float((word >> 9u) & 511u), float((word >> 18u) & 511u)) * quantum;
}

#if defined(ENTRY_prepass_vs) || defined(ENTRY_prepass_vs_virtual)
layout(std430, set = 3, binding = 1) readonly buffer BakedVertices { uint baked_vertices[]; };
// Light by vertex. With z = MAPPED: xy is the place in the rectangle of the record.
layout(location = 8) out vec3 v_baked;
#endif
const float MAPPED = -1.0;
const float UNLIT = -2.0;

#if defined(ENTRY_prepass_vs) || defined(ENTRY_prepass_vs_virtual)
// `vertex` counts from the start of the geometry pool.
vec3 baked_vertex(uint row, uint vertex) {
    uint record = baked_records[BAKED_ROWS + row];
    if (record == 0u) { return vec3(0.0, 0.0, UNLIT); }
    uint group = baked_records[record];
    uint kind = baked_records[record + 1u];
    uint level = record + BAKED_LEVELS;
    for (uint i = kind & 0xffffu; i != 0u; --i) {
        uint v = vertex - baked_records[level];
        if (v < baked_records[level + 1u]) {
            if ((kind & BAKED_MAPPED) != 0u) {
                vec2 uv = unpackUnorm2x16(baked_vertices[baked_records[level + 2u] + v]);
                vec4 rect = uintBitsToFloat(uvec4(baked_records[level + 3u], baked_records[level + 4u],
                                                  baked_records[level + 5u], baked_records[level + 6u]));
                return vec3(rect.xy + uv * rect.zw, MAPPED);
            }
            vec3 light = vec3(0.0);
            for (uint k = 0u; k < (baked_records[group] & 7u); ++k) {
                float weight = uintBitsToFloat(baked_records[group + 1u + k]);
                uint plane = baked_records[level + 2u + k];
                if (weight > 0.0 && plane != NO_LIGHT) {
                    light += weight * unpack_rgb9e5(baked_vertices[plane + v]);
                }
            }
            return light;
        }
        level += BAKED_LEVELS;
    }
    return vec3(0.0, 0.0, UNLIT);
}
#endif

#ifdef ENTRY_prepass_fs
// The largest value stays below that of NO_LIGHT. Extrapolation can leave the triangle.
uint pack_rgb9e5(vec3 light) {
    vec3 c = clamp(light, vec3(0.0), vec3(65280.0));
    float top = max(c.r, max(c.g, c.b));
    int e = max(int(floatBitsToUint(top) >> 23u) - 127, -16) + 1;
    float scale = uintBitsToFloat(uint(136 - e) << 23u);
    if (floor(top * scale + 0.5) >= 512.0) { e += 1; scale *= 0.5; }
    uvec3 m = uvec3(floor(c * scale + 0.5));
    return m.r | (m.g << 9u) | (m.b << 18u) | (uint(e + 15) << 27u);
}

uint baked_word(vec3 v) {
    if (v.z < 0.5 * (MAPPED + UNLIT)) { return NO_LIGHT; }
    if (v.z < 0.5 * MAPPED) { return min(packUnorm2x16(v.xy), NO_LIGHT - 1u); }
    return pack_rgb9e5(v);
}
#endif

#ifdef ENTRY_vis_resolve_fs
layout(set = 3, binding = 2) uniform utexture2D baked_tex;
layout(set = 3, binding = 3) uniform texture2DArray baked_maps;
layout(set = 3, binding = 4) uniform sampler baked_sampler;

const uint BAKED_SUN = 1u;
const uint BAKED_SKY = 2u;

struct Baked {
    vec3 light;
    uint replaces; // The live light it stands in for, bits BAKED_SUN and BAKED_SKY.
};

Baked baked_light(ivec2 px, uint row, float depth) {
    uint word = texelFetch(baked_tex, px, 0).r;
    if (word == NO_LIGHT) { return Baked(vec3(0.0), 0u); }
    uint record = baked_records[BAKED_ROWS + row];
    uint group = baked_records[record];
    uint state = baked_records[group];
    uint replaces = state >> 8u;
    if ((baked_records[record + 1u] & BAKED_MAPPED) == 0u) {
        return Baked(unpack_rgb9e5(word), replaces);
    }
    vec4 rect = uintBitsToFloat(uvec4(baked_records[record + 3u], baked_records[record + 4u],
                                      baked_records[record + 5u], baked_records[record + 6u]));
    vec2 uv = rect.xy + unpackUnorm2x16(word) * rect.zw;
    // Neighbouring pixels may belong to other charts, so the mip follows from the distance.
    float pixel = 2.0 * frame.shadow_tuning.z * frame.viewport.z * (frame.parallel.w > 0.0 ? 1.0 : depth);
    float level = log2(max(uintBitsToFloat(baked_records[record + 2u]) * pixel, 1.0));
    bool squared = baked_records[0] != 0u;
    vec3 light = vec3(0.0);
    for (uint k = 0u; k < (state & 7u); ++k) {
        float weight = uintBitsToFloat(baked_records[group + 9u + k]);
        if (weight > 0.0) {
            float layer = float(baked_records[group + 5u + k]);
            vec3 texel = textureLod(sampler2DArray(baked_maps, baked_sampler), vec3(uv, layer), level).rgb;
            light += weight * (squared ? texel * texel : texel);
        }
    }
    return Baked(light, replaces);
}

float baked_luminance(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

// The environment lights a reflection as if nothing stood in the way. Baked light knows how
// much of the sky a place receives.
float baked_reflection(Baked baked, vec3 open_sky) {
    if ((baked.replaces & BAKED_SKY) == 0u) { return 1.0; }
    float share = baked_luminance(baked.light) / max(baked_luminance(open_sky), 1e-6);
    return mix(1.0, min(share, 1.0), uintBitsToFloat(baked_records[1]));
}

// Ambient occlusion of the screen repeats what the bake already holds: its share is a setting.
vec3 baked_diffuse(Baked baked, vec3 albedo, float screen_ao, float map_ao) {
    float ao = mix(1.0, screen_ao, uintBitsToFloat(baked_records[2])) * map_ao;
    return baked.light * ao_multibounce(ao, albedo);
}
#endif
#endif
