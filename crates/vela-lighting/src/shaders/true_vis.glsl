#version 450
// Burns & Hunt True Triangle-ID Visibility Buffer + Decoupled Analytic Barycentric Decode.
//
// 100% WebGPU-core portable (zero PRIMITIVE_INDEX extension):
//   - Pass 1 (`tv_vs_whole`, `tv_vs_virtual`, `tv_fs_solid`, `tv_fs_cutout`):
//     Non-indexed vertex-pulling draws write strictly 12 B/px (`Depth32Float 4 B + Rg32Uint
//     vis_id 8 B`) with zero surface G-buffer writes, zero normal packing, and zero dFdx/dFdy.
//   - Pass 2a (`tv_decode_whole_cs`, `tv_decode_virtual_cs`):
//     Decoupled compute barycentric decode calls `eval_barycentrics_1rcp` once per visible pixel
//     for exact perspective-correct world position, smooth normal, analytic face normal `ng`,
//     and (for DAG UVs) analytic UV + screen-space derivatives `(duv_dx, duv_dy)` & TBN frame.
//   - Pass 2b (`tv_decode_vs`, `tv_decode_fs`, plus Equal-Z `tv_tex_*` under `materials`):
//     Writes final `screen.vis_view` (+ `screen.surface_view` under `materials`) with zero
//     overdraw texture/POM evaluation.

#ifdef ENTRY_tv_fs_cutout
#define ENTRY_coverage_fs
#endif
#ifdef ENTRY_tv_decode_fs
#define ENTRY_prepass_fs
#define NO_DISCARD
#endif
#ifdef ENTRY_tv_tex_fs_solid
#define ENTRY_prepass_fs
#define NO_DISCARD
#endif
#ifdef ENTRY_tv_tex_fs_cutout
#define ENTRY_prepass_fs
#endif

#include "common.glsl"

struct Instance {
    vec4 a;
    vec4 b;
    vec4 c;
    vec4 base;
    vec4 glow;
};

#if defined(ENTRY_tv_prep_virtual_cs) || defined(ENTRY_tv_prep_whole_cs) || defined(ENTRY_tv_fill_inst_batch_cs) || defined(ENTRY_tv_decode_whole_cs) || defined(ENTRY_tv_decode_virtual_cs)
// Group 0 (Compute): matches `GpuClusterCuller::layouts.compact_bgl`.
layout(std140, set = 0, binding = 0) uniform CompactParams {
    mat4 clip;
    vec4 viewport;
    uvec4 limits;
} params;
layout(std430, set = 0, binding = 1) readonly buffer CInstancesBuf {
    Instance c_instances[];
};
layout(std430, set = 0, binding = 2) readonly buffer CPoolVertsBuf {
    float c_pool_verts[];
};
layout(std430, set = 0, binding = 3) readonly buffer CU32ABuf {
    uint c_u32_a[];
};
layout(std430, set = 0, binding = 4) readonly buffer CU32BBuf {
    uint c_u32_b[];
};
layout(std430, set = 0, binding = 5) readonly buffer CUVec4Buf {
    uvec4 c_uvec4[];
};
layout(std430, set = 0, binding = 6) buffer CRwU32Buf {
    uint c_rw_u32[];
};
layout(std430, set = 0, binding = 7) buffer CCtrlBuf {
    uint c_ctrl[];
};

// Group 1 (Compute): caller's `instances` bind group (`self.instances_bgl`).
layout(std430, set = 1, binding = 0) readonly buffer InstancesBuf {
    Instance instances[];
};

// Group 2 (Compute): merged camera/decode uniform, vis_id input, packed Rgba32Uint outputs.
layout(std140, set = 2, binding = 3) uniform TvComputeParams {
    mat4 clip;
    vec4 eye;
    vec4 parallel;
    // xy = 1/width, 1/height; zw = width, height
    vec4 inv_viewport;
    // x = width, y = height, z = is_late / active_batches, w = flags / count
    uvec4 state;
} cs_tv_params;

layout(set = 2, binding = 5) uniform utexture2D cs_vis_id_tex;
layout(set = 2, binding = 6, rgba32ui) uniform writeonly uimage2D cs_decoded_vis;
#if defined(VELA_MATERIALS) && defined(VELA_DAG_UVS)
layout(set = 2, binding = 7, rgba32ui) uniform writeonly uimage2D cs_decoded_dag;
#endif

struct DecodedVert {
    vec3 world;
    vec3 norm;
    vec4 clip_pos;
};

DecodedVert transform_vert_cs(
    Instance inst,
    vec3 vp,
    vec3 vn,
    vec3 cx,
    vec3 cy,
    vec3 cz,
    float det_sign
) {
    vec4 p4 = vec4(vp, 1.0);
    vec3 world = vec3(dot(inst.a, p4), dot(inst.b, p4), dot(inst.c, p4));
    vec3 wn_raw = vec3(dot(cx, vn), dot(cy, vn), dot(cz, vn));
    float l2 = dot(wn_raw, wn_raw);
    vec3 wn = (l2 > 1e-20) ? (wn_raw * inversesqrt(l2) * det_sign) : vec3(0.0, 1.0, 0.0);
    vec4 clip_pos = cs_tv_params.clip * vec4(world, 1.0);
    return DecodedVert(world, wn, clip_pos);
}

#if defined(VELA_MATERIALS) && defined(VELA_DAG_UVS)
vec2 to_oct_uv(vec3 n) {
    float inv_l1 = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-7);
    vec2 oct = n.xy * inv_l1;
    if (n.z < 0.0) {
        oct = (vec2(1.0) - abs(oct.yx)) * vec2(
            (oct.x >= 0.0) ? 1.0 : -1.0,
            (oct.y >= 0.0) ? 1.0 : -1.0
        );
    }
    return oct * 0.5 + 0.5;
}

uint pack_oct7_tang(vec3 t, bool neg_bitangent) {
    vec2 o = to_oct_uv(t);
    uint ux = uint(clamp(int(round(o.x * 127.0)), 0, 127));
    uint uy = uint(clamp(int(round(o.y * 127.0)), 0, 127));
    return ux | (uy << 7u) | (neg_bitangent ? 0x4000u : 0u) | 0x8000u;
}

uint pack_oct8_dir(vec3 v) {
    vec2 o = to_oct_uv(v);
    uint ux = uint(clamp(int(round(o.x * 255.0)), 0, 255));
    uint uy = uint(clamp(int(round(o.y * 255.0)), 0, 255));
    return ux | (uy << 8u);
}

vec2 load_dag_uv_cs(uvec4 vis, uint local_v) {
    uint count = (vis.w >> 7u) & 511u;
    uint words = ((vis.y & 0x80000000u) != 0u) ? (4u + count * 3u) : (count * 6u);
    uint offset = (vis.y & 0x3FFFFFFFu) + words;
    if ((vis.y & 0xC0000000u) == 0xC0000000u) {
        return unpackUnorm2x16(c_u32_a[offset + local_v]);
    }
    uint uv_off = offset + local_v * 2u;
    return uintBitsToFloat(uvec2(c_u32_a[uv_off], c_u32_a[uv_off + 1u]));
}
#endif
#endif

#ifdef ENTRY_tv_prep_virtual_cs
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

void main() {
    uint late = cs_tv_params.state.z;
    uint s_off = (late != 0u) ? 20u : 8u;
    uint c_off = (late != 0u) ? 56u : 48u;
    c_rw_u32[0u] = c_u32_a[s_off];
    c_rw_u32[1u] = 1u;
    c_rw_u32[2u] = c_u32_a[s_off + 2u];
    c_rw_u32[3u] = 0u;
    c_rw_u32[4u] = c_u32_a[c_off];
    c_rw_u32[5u] = 1u;
    c_rw_u32[6u] = c_u32_a[c_off + 2u];
    c_rw_u32[7u] = 0u;
}
#endif

#ifdef ENTRY_tv_prep_whole_cs
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

void main() {
    uint b = gl_GlobalInvocationID.x;
    if (b >= cs_tv_params.state.w) {
        return;
    }
    uvec4 base = c_uvec4[b * 4u];
    uint inst_count = c_u32_a[b * 5u + 1u];
    uint dst = b * 4u;
    c_rw_u32[dst + 0u] = base.y;
    c_rw_u32[dst + 1u] = inst_count;
    c_rw_u32[dst + 2u] = 0u;
    c_rw_u32[dst + 3u] = base.w;
}
#endif

#ifdef ENTRY_tv_fill_inst_batch_cs
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

uint find_whole_batch(uint idx, uint count) {
    if (count <= 1u) {
        return 0u;
    }
    uint lo = 0u;
    uint hi = count - 1u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (idx < c_uvec4[mid * 4u + 1u].y) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    return lo;
}

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= cs_tv_params.state.w) {
        return;
    }
    uint b = find_whole_batch(i, cs_tv_params.state.z);
    uvec4 draw_base = c_uvec4[b * 4u];
    uvec4 count_prefix = c_uvec4[b * 4u + 1u];
    uint local_idx = i - (count_prefix.y - count_prefix.x);
    c_rw_u32[draw_base.w + local_idx] = b;
}
#endif

#ifdef ENTRY_tv_decode_whole_cs
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

void main() {
    uvec2 px = gl_GlobalInvocationID.xy;
    if (px.x >= cs_tv_params.state.x || px.y >= cs_tv_params.state.y) {
        return;
    }
    uvec2 vis_id = texelFetch(cs_vis_id_tex, ivec2(px), 0).rg;
    uint expected = (cs_tv_params.state.z != 0u) ? 0x40000000u : 0u;
    if (vis_id.x == 0u || (vis_id.x & 0xC0000000u) != expected) {
        return;
    }

    uint inst_slot = (vis_id.x & 0x1FFFFFFFu) - 1u;
    uint raw_row = c_u32_b[inst_slot];
    uint row = instance_row(raw_row);
    uint batch_id = c_rw_u32[inst_slot];
    uvec4 draw_base = c_uvec4[batch_id * 4u];
    uint idx_base = draw_base.x + vis_id.y * 3u;
    int bv = int(draw_base.z);
    uint i0 = uint(int(c_u32_a[idx_base + 0u]) + bv) * 6u;
    uint i1 = uint(int(c_u32_a[idx_base + 1u]) + bv) * 6u;
    uint i2 = uint(int(c_u32_a[idx_base + 2u]) + bv) * 6u;

    vec3 vp0 = vec3(c_pool_verts[i0], c_pool_verts[i0 + 1u], c_pool_verts[i0 + 2u]);
    vec3 vn0 = vec3(c_pool_verts[i0 + 3u], c_pool_verts[i0 + 4u], c_pool_verts[i0 + 5u]);
    vec3 vp1 = vec3(c_pool_verts[i1], c_pool_verts[i1 + 1u], c_pool_verts[i1 + 2u]);
    vec3 vn1 = vec3(c_pool_verts[i1 + 3u], c_pool_verts[i1 + 4u], c_pool_verts[i1 + 5u]);
    vec3 vp2 = vec3(c_pool_verts[i2], c_pool_verts[i2 + 1u], c_pool_verts[i2 + 2u]);
    vec3 vn2 = vec3(c_pool_verts[i2 + 3u], c_pool_verts[i2 + 4u], c_pool_verts[i2 + 5u]);

    Instance inst = instances[row];
    vec3 cx = cross(inst.b.xyz, inst.c.xyz);
    vec3 cy = cross(inst.c.xyz, inst.a.xyz);
    vec3 cz = cross(inst.a.xyz, inst.b.xyz);
    float det_sign = sign(dot(cx, inst.a.xyz));
    if (det_sign == 0.0) {
        det_sign = 1.0;
    }

    DecodedVert dv0 = transform_vert_cs(inst, vp0, vn0, cx, cy, cz, det_sign);
    DecodedVert dv1 = transform_vert_cs(inst, vp1, vn1, cx, cy, cz, det_sign);
    DecodedVert dv2 = transform_vert_cs(inst, vp2, vn2, cx, cy, cz, det_sign);

    vec2 screen_uv = (vec2(px) + 0.5) * cs_tv_params.inv_viewport.xy;
    vec2 ndc = vec2(screen_uv.x * 2.0 - 1.0, 1.0 - screen_uv.y * 2.0);
    Barycentrics1Rcp bary = eval_barycentrics_1rcp(
        dv0.clip_pos,
        dv1.clip_pos,
        dv2.clip_pos,
        ndc,
        cs_tv_params.inv_viewport.xy
    );

    vec3 world_p = dv0.world * bary.lambda.x + dv1.world * bary.lambda.y + dv2.world * bary.lambda.z;
    vec3 front_raw = dv0.norm * bary.lambda.x + dv1.norm * bary.lambda.y + dv2.norm * bary.lambda.z;
    float fl2 = dot(front_raw, front_raw);
    vec3 front = (fl2 > 1e-20) ? (front_raw * inversesqrt(fl2)) : vec3(0.0, 1.0, 0.0);
    vec3 view_vec = (cs_tv_params.parallel.w > 0.0)
        ? cs_tv_params.parallel.xyz
        : (cs_tv_params.eye.xyz - world_p);
    float vl2 = dot(view_vec, view_vec);
    vec3 v = (vl2 > 1e-20) ? (view_vec * inversesqrt(vl2)) : vec3(0.0, 0.0, 1.0);
    vec3 raw_ng = cross(dv1.world - dv0.world, dv2.world - dv0.world);
    vec3 ng = (dot(raw_ng, v) < 0.0) ? -raw_ng : raw_ng;
    float ngl2 = dot(ng, ng);
    bool flip_n = (ngl2 > 1e-20) ? (dot(front, ng) < 0.0) : (dot(front, v) < 0.0);
    vec3 n = flip_n ? -front : front;

    uint base_meta = ((vis_id.x & 0x20000000u) != 0u) ? 1u : (row + 1u);
    uint contact_bit = (inst.glow.w >= 0.0) ? 0x80000000u : 0u;
    uint vis_meta = base_meta | contact_bit;
    uint shading = pack_oct_normal(n);
    uint face = 0u;
#ifdef VELA_MATERIALS
    vec3 ng_unit = (ngl2 > 1e-20) ? (ng * inversesqrt(ngl2)) : n;
    face = pack_oct_normal(ng_unit);
    shading = (shading & 0xfff0fff0u) | ((face >> 24u) & 15u) | ((face >> 12u) & 0xf0000u);
#endif
    imageStore(cs_decoded_vis, ivec2(px), uvec4(vis_meta, shading, face, 0u));
}
#endif

#ifdef ENTRY_tv_decode_virtual_cs
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

DecodedVert load_cluster_vert_cs(
    Instance inst,
    uint vert_off,
    bool is_quant,
    uint qoff,
    vec3 origin,
    float q,
    uint local_v,
    vec3 cx,
    vec3 cy,
    vec3 cz,
    float det_sign
) {
    vec3 vp;
    vec3 vn;
    if (is_quant) {
        uint pv = qoff + 4u + local_v * 3u;
        uint w0 = c_u32_a[pv];
        uint w1 = c_u32_a[pv + 1u];
        uint w2 = c_u32_a[pv + 2u];
        float dx = float(w0 & 0x1FFFFFu);
        float dy = float((w0 >> 21u) | ((w1 & 0x3FFu) << 11u));
        float dz = float((w1 >> 10u) & 0x1FFFFFu);
        vp = fma(vec3(dx, dy, dz), vec3(q), origin);
        vn = unpack_oct_normal(w2);
    } else if ((vert_off & 0x40000000u) != 0u) {
        uint pv = (vert_off & 0x3FFFFFFFu) + local_v * 6u;
        vp = uintBitsToFloat(uvec3(c_u32_a[pv], c_u32_a[pv + 1u], c_u32_a[pv + 2u]));
        vn = uintBitsToFloat(uvec3(c_u32_a[pv + 3u], c_u32_a[pv + 4u], c_u32_a[pv + 5u]));
    } else {
        uint gv = c_u32_a[vert_off + local_v] * 6u;
        vp = vec3(c_pool_verts[gv], c_pool_verts[gv + 1u], c_pool_verts[gv + 2u]);
        vn = vec3(c_pool_verts[gv + 3u], c_pool_verts[gv + 4u], c_pool_verts[gv + 5u]);
    }
    return transform_vert_cs(inst, vp, vn, cx, cy, cz, det_sign);
}

void main() {
    uvec2 px = gl_GlobalInvocationID.xy;
    if (px.x >= cs_tv_params.state.x || px.y >= cs_tv_params.state.y) {
        return;
    }
    uvec2 vis_id = texelFetch(cs_vis_id_tex, ivec2(px), 0).rg;
    uint expected = (cs_tv_params.state.z != 0u) ? 0xC0000000u : 0x80000000u;
    if ((vis_id.x & 0xC0000000u) != expected) {
        return;
    }

    uint idx_base = vis_id.y * 3u;
    uint vid0 = c_rw_u32[idx_base + 0u];
    uint vid1 = c_rw_u32[idx_base + 1u];
    uint vid2 = c_rw_u32[idx_base + 2u];
    uint vis_slot = vid0 >> 9u;
    uint lv0 = vid0 & 511u;
    uint lv1 = vid1 & 511u;
    uint lv2 = vid2 & 511u;

    uvec4 vis = c_uvec4[vis_slot];
    uint row = instance_row(vis.x);
    Instance inst = c_instances[row];

    bool is_quant = (vis.y & 0x80000000u) != 0u;
    uint qoff = vis.y & 0x3FFFFFFFu;
    vec3 origin = vec3(0.0);
    float q = 0.0;
    if (is_quant) {
        origin = vec3(
            uintBitsToFloat(c_u32_a[qoff]),
            uintBitsToFloat(c_u32_a[qoff + 1u]),
            uintBitsToFloat(c_u32_a[qoff + 2u])
        );
        q = uintBitsToFloat(c_u32_a[qoff + 3u]);
    }

    vec3 cx = cross(inst.b.xyz, inst.c.xyz);
    vec3 cy = cross(inst.c.xyz, inst.a.xyz);
    vec3 cz = cross(inst.a.xyz, inst.b.xyz);
    float det_sign = sign(dot(cx, inst.a.xyz));
    if (det_sign == 0.0) {
        det_sign = 1.0;
    }

    DecodedVert dv0 = load_cluster_vert_cs(inst, vis.y, is_quant, qoff, origin, q, lv0, cx, cy, cz, det_sign);
    DecodedVert dv1 = load_cluster_vert_cs(inst, vis.y, is_quant, qoff, origin, q, lv1, cx, cy, cz, det_sign);
    DecodedVert dv2 = load_cluster_vert_cs(inst, vis.y, is_quant, qoff, origin, q, lv2, cx, cy, cz, det_sign);

    vec2 screen_uv = (vec2(px) + 0.5) * cs_tv_params.inv_viewport.xy;
    vec2 ndc = vec2(screen_uv.x * 2.0 - 1.0, 1.0 - screen_uv.y * 2.0);
    Barycentrics1Rcp bary = eval_barycentrics_1rcp(
        dv0.clip_pos,
        dv1.clip_pos,
        dv2.clip_pos,
        ndc,
        cs_tv_params.inv_viewport.xy
    );

    vec3 world_p = dv0.world * bary.lambda.x + dv1.world * bary.lambda.y + dv2.world * bary.lambda.z;
    vec3 front_raw = dv0.norm * bary.lambda.x + dv1.norm * bary.lambda.y + dv2.norm * bary.lambda.z;
    float fl2 = dot(front_raw, front_raw);
    vec3 front = (fl2 > 1e-20) ? (front_raw * inversesqrt(fl2)) : vec3(0.0, 1.0, 0.0);
    vec3 view_vec = (cs_tv_params.parallel.w > 0.0)
        ? cs_tv_params.parallel.xyz
        : (cs_tv_params.eye.xyz - world_p);
    float vl2 = dot(view_vec, view_vec);
    vec3 v = (vl2 > 1e-20) ? (view_vec * inversesqrt(vl2)) : vec3(0.0, 0.0, 1.0);
    vec3 raw_ng = cross(dv1.world - dv0.world, dv2.world - dv0.world);
    vec3 ng = (dot(raw_ng, v) < 0.0) ? -raw_ng : raw_ng;
    float ngl2 = dot(ng, ng);
    bool flip_n = (ngl2 > 1e-20) ? (dot(front, ng) < 0.0) : (dot(front, v) < 0.0);
    vec3 n = flip_n ? -front : front;

    uint base_meta = ((vis_id.x & 0x10000000u) != 0u) ? ((vis.y & 0x3FFFFFFFu) + 2u) : (row + 1u);
    uint contact_bit = (inst.glow.w >= 0.0) ? 0x80000000u : 0u;
    uint vis_meta = base_meta | contact_bit;
    uint shading = pack_oct_normal(n);
    uint face = 0u;
#ifdef VELA_MATERIALS
    vec3 ng_unit = (ngl2 > 1e-20) ? (ng * inversesqrt(ngl2)) : n;
    face = pack_oct_normal(ng_unit);
    shading = (shading & 0xfff0fff0u) | ((face >> 24u) & 15u) | ((face >> 12u) & 0xf0000u);
#endif
    uint tbv = 0u;
#if defined(VELA_MATERIALS) && defined(VELA_DAG_UVS)
    if ((vis_id.x & 0x20000000u) != 0u) {
        vec2 uv0 = load_dag_uv_cs(vis, lv0);
        vec2 uv1 = load_dag_uv_cs(vis, lv1);
        vec2 uv2 = load_dag_uv_cs(vis, lv2);
        vec2 uv = uv0 * bary.lambda.x + uv1 * bary.lambda.y + uv2 * bary.lambda.z;
        vec2 duv_dx = uv0 * bary.ddx.x + uv1 * bary.ddx.y + uv2 * bary.ddx.z;
        vec2 duv_dy = uv0 * bary.ddy.x + uv1 * bary.ddy.y + uv2 * bary.ddy.z;
        vec3 dp_dx = dv0.world * bary.ddx.x + dv1.world * bary.ddx.y + dv2.world * bary.ddx.z;
        vec3 dp_dy = dv0.world * bary.ddy.x + dv1.world * bary.ddy.y + dv2.world * bary.ddy.z;
        float det = duv_dx.x * duv_dy.y - duv_dy.x * duv_dx.y;
        uint tang_lo = 0u;
        if (abs(det) > 1e-20) {
            float sdet = sign(det);
            vec3 t = (dp_dx * duv_dy.y - dp_dy * duv_dx.y) * sdet;
            t -= n * dot(n, t);
            float tl2 = dot(t, t);
            if (tl2 >= 1e-30) {
                t *= inversesqrt(tl2);
                vec3 b = cross(n, t);
                bool neg_b = dot(b, (dp_dy * duv_dx.x - dp_dx * duv_dy.x) * sdet) < 0.0;
                tang_lo = pack_oct7_tang(t, neg_b);
            }
        }
        tbv = tang_lo | (pack_oct8_dir(v) << 16u);
        uvec4 dag_pack = uvec4(
            floatBitsToUint(uv.x),
            floatBitsToUint(uv.y),
            packHalf2x16(clamp(duv_dx, vec2(-65504.0), vec2(65504.0))),
            packHalf2x16(clamp(duv_dy, vec2(-65504.0), vec2(65504.0)))
        );
        imageStore(cs_decoded_dag, ivec2(px), dag_pack);
    }
#endif
    imageStore(cs_decoded_vis, ivec2(px), uvec4(vis_meta, shading, face, tbv));
}
#endif

// ============================================================================
// Render stages: Pass 1 (12 B/px Visibility Prepass) & Pass 2b (Decode Output)
// ============================================================================
#if defined(ENTRY_tv_vs_whole) || defined(ENTRY_tv_vs_virtual) || defined(ENTRY_tv_fs_solid) || defined(ENTRY_tv_fs_cutout) || defined(ENTRY_tv_decode_vs) || defined(ENTRY_tv_decode_fs) || defined(ENTRY_tv_tex_vs_whole) || defined(ENTRY_tv_tex_vs_virtual) || defined(ENTRY_tv_tex_fs_solid) || defined(ENTRY_tv_tex_fs_cutout)
layout(std140, set = 0, binding = 8) uniform RenderPrepassUniform {
    mat4 clip;
    vec4 eye;
    vec4 parallel;
    vec4 grad_scale;
} r_prepass;

layout(std140, set = 0, binding = 9) uniform RenderTvParams {
    mat4 clip;
    vec4 eye;
    vec4 parallel;
    vec4 inv_viewport;
    uvec4 state;
} r_tv_params;

layout(std430, set = 1, binding = 0) readonly buffer RenderInstancesBuf {
    Instance instances[];
};
#endif

#if defined(VELA_MATERIALS) && (defined(ENTRY_tv_vs_whole) || defined(ENTRY_tv_vs_virtual) || defined(ENTRY_tv_tex_vs_whole) || defined(ENTRY_tv_tex_vs_virtual))
layout(std430, set = 1, binding = 2) readonly buffer MapIds {
    uint map_ids[];
};
layout(std430, set = 1, binding = 7) readonly buffer Uvs {
    vec2 uvs[];
};
layout(location = 6) flat out uint v_map;
layout(location = 7) out vec2 v_uv;
#endif

#if defined(VELA_MATERIALS) && defined(ENTRY_tv_decode_vs)
layout(location = 6) flat out uint v_map;
layout(location = 7) out vec2 v_uv;
#endif

#if defined(VELA_MATERIALS) && (defined(ENTRY_tv_fs_cutout) || defined(ENTRY_tv_decode_fs) || defined(ENTRY_tv_tex_fs_solid) || defined(ENTRY_tv_tex_fs_cutout))
#include "material_maps.glsl"
#endif

#if defined(ENTRY_tv_vs_whole) || defined(ENTRY_tv_vs_virtual) || defined(ENTRY_tv_tex_vs_whole) || defined(ENTRY_tv_tex_vs_virtual)
layout(std430, set = 2, binding = 0) readonly buffer VPoolVertsBuf {
    float v_pool_verts[];
};
layout(std430, set = 2, binding = 1) readonly buffer VU32ABuf {
    uint v_u32_a[];
};
layout(std430, set = 2, binding = 2) readonly buffer VUVec4Buf {
    uvec4 v_uvec4[];
};
layout(std430, set = 3, binding = 0) readonly buffer VExtraABuf {
    uint v_extra_a[];
};
layout(std430, set = 3, binding = 1) readonly buffer VExtraBBuf {
    uint v_extra_b[];
};

vec3 load_virtual_pos_vs(uvec4 vis, uint local_v) {
    if ((vis.y & 0x80000000u) != 0u) {
        uint qoff = vis.y & 0x3FFFFFFFu;
        float ox = uintBitsToFloat(v_u32_a[qoff]);
        float oy = uintBitsToFloat(v_u32_a[qoff + 1u]);
        float oz = uintBitsToFloat(v_u32_a[qoff + 2u]);
        float q = uintBitsToFloat(v_u32_a[qoff + 3u]);
        uint pv = qoff + 4u + local_v * 3u;
        uint w0 = v_u32_a[pv];
        uint w1 = v_u32_a[pv + 1u];
        float dx = float(w0 & 0x1FFFFFu);
        float dy = float((w0 >> 21u) | ((w1 & 0x3FFu) << 11u));
        float dz = float((w1 >> 10u) & 0x1FFFFFu);
        return fma(vec3(dx, dy, dz), vec3(q), vec3(ox, oy, oz));
    }
    if ((vis.y & 0x40000000u) != 0u) {
        uint pv = (vis.y & 0x3FFFFFFFu) + local_v * 6u;
        return uintBitsToFloat(uvec3(v_u32_a[pv], v_u32_a[pv + 1u], v_u32_a[pv + 2u]));
    }
    uint gv = v_u32_a[vis.y + local_v] * 6u;
    return vec3(v_pool_verts[gv], v_pool_verts[gv + 1u], v_pool_verts[gv + 2u]);
}

vec3 load_virtual_norm_vs(uvec4 vis, uint local_v) {
    if ((vis.y & 0x80000000u) != 0u) {
        uint qoff = vis.y & 0x3FFFFFFFu;
        uint pv = qoff + 4u + local_v * 3u;
        return unpack_oct_normal(v_u32_a[pv + 2u]);
    }
    if ((vis.y & 0x40000000u) != 0u) {
        uint pv = (vis.y & 0x3FFFFFFFu) + local_v * 6u;
        return uintBitsToFloat(uvec3(v_u32_a[pv + 3u], v_u32_a[pv + 4u], v_u32_a[pv + 5u]));
    }
    uint gv = v_u32_a[vis.y + local_v] * 6u;
    return vec3(v_pool_verts[gv + 3u], v_pool_verts[gv + 4u], v_pool_verts[gv + 5u]);
}
#endif

#ifdef ENTRY_tv_vs_whole
invariant gl_Position;
layout(location = 0) flat out uvec2 v_vis_id;
layout(location = 1) flat out uint v_lod;

void main() {
    uint inst_slot = uint(gl_InstanceIndex);
    uint batch_id = v_extra_b[inst_slot];
    uvec4 draw_base = v_uvec4[batch_id * 4u];
    uint raw_row = v_extra_a[inst_slot];
    uint row = instance_row(raw_row);
    uint idx_pos = draw_base.x + uint(gl_VertexIndex);
    uint v_idx = uint(int(v_u32_a[idx_pos]) + int(draw_base.z));
    uint gv = v_idx * 6u;
    vec3 vp = vec3(v_pool_verts[gv], v_pool_verts[gv + 1u], v_pool_verts[gv + 2u]);
    Instance inst = instances[row];
    vec4 p4 = vec4(vp, 1.0);
    vec3 world = vec3(dot(inst.a, p4), dot(inst.b, p4), dot(inst.c, p4));
    gl_Position = r_prepass.clip * vec4(world, 1.0);
    uint late_bit = (r_tv_params.state.z != 0u) ? 0x40000000u : 0u;
    uint dbg_bit = (r_prepass.eye.w == 9.0) ? 0x20000000u : 0u;
    v_vis_id = uvec2(late_bit | dbg_bit | ((inst_slot + 1u) & 0x1FFFFFFFu), uint(gl_VertexIndex) / 3u);
    v_lod = lod_code(raw_row, 0u);
#ifdef VELA_MATERIALS
    v_map = map_ids[row];
    v_uv = (v_map != 0u) ? uvs[v_idx] : vec2(0.0);
#endif
}
#endif

#ifdef ENTRY_tv_vs_virtual
invariant gl_Position;
layout(location = 0) flat out uvec2 v_vis_id;
layout(location = 1) flat out uint v_lod;

void main() {
    uint idx = uint(gl_VertexIndex);
    uint vid = v_extra_a[idx];
    uint vis_slot = vid >> 9u;
    uint local_v = vid & 511u;
    uvec4 vis = v_uvec4[vis_slot];
    uint row = instance_row(vis.x);
    vec3 vp = load_virtual_pos_vs(vis, local_v);
    Instance inst = instances[row];
    vec4 p4 = vec4(vp, 1.0);
    vec3 world = vec3(dot(inst.a, p4), dot(inst.b, p4), dot(inst.c, p4));
    gl_Position = r_prepass.clip * vec4(world, 1.0);

    uint mat_id = 0u;
    uint dag_uv_bit = 0u;
#ifdef VELA_MATERIALS
    mat_id = map_ids[row];
    v_map = mat_id;
    v_uv = vec2(0.0);
    if (mat_id != 0u && (vis.y & 0xC0000000u) == 0u) {
        v_uv = uvs[v_u32_a[vis.y + local_v]];
    }
#ifdef VELA_DAG_UVS
    else if (mat_id != 0u && (vis.z & 0x40000000u) != 0u) {
        dag_uv_bit = 0x20000000u;
        uint count = (vis.w >> 7u) & 511u;
        uint words = ((vis.y & 0x80000000u) != 0u) ? (4u + count * 3u) : (count * 6u);
        uint offset = (vis.y & 0x3FFFFFFFu) + words;
        if ((vis.y & 0xC0000000u) == 0xC0000000u) {
            v_uv = unpackUnorm2x16(v_u32_a[offset + local_v]);
        } else {
            uint uv_off = offset + local_v * 2u;
            v_uv = uintBitsToFloat(uvec2(v_u32_a[uv_off], v_u32_a[uv_off + 1u]));
        }
    }
#endif
#endif
    uint late_bit = (r_tv_params.state.z != 0u) ? 0x40000000u : 0u;
    uint dbg_bit = (r_prepass.eye.w == 9.0) ? 0x10000000u : 0u;
    v_vis_id = uvec2(0x80000000u | late_bit | dag_uv_bit | dbg_bit | ((mat_id + 1u) & 0x0FFFFFFFu), idx / 3u);
    v_lod = lod_code(vis.x, vis.w);
}
#endif

#ifdef ENTRY_tv_fs_solid
layout(location = 0) flat in uvec2 v_vis_id;
layout(location = 0) out uvec2 o_vis_id;

void main() {
    o_vis_id = v_vis_id;
}
#endif

#ifdef ENTRY_tv_fs_cutout
layout(location = 0) flat in uvec2 v_vis_id;
layout(location = 1) flat in uint v_lod;
layout(location = 0) out uvec2 o_vis_id;

void main() {
#ifdef VELA_MATERIALS
    vec2 dx = dFdx(v_uv) * r_prepass.grad_scale.x;
    vec2 dy = dFdy(v_uv) * r_prepass.grad_scale.y;
    if (v_map != 0u) {
        SurfaceMaps mat = materials[v_map];
        if ((mat.layers.x >> 30u) >= 2u) {
            discard;
        }
        uint wrap = mat_wrap(mat);
        vec4 color = base_sample_uv(mat.layers.x, wrap, v_uv, dx, dy);
        coverage_alpha(mat, color.a);
    }
#endif
    if (!lod_visible(gl_FragCoord.xy, v_lod)) {
        discard;
    }
    o_vis_id = v_vis_id;
}
#endif

#ifdef ENTRY_tv_decode_vs
void main() {
    vec2 pos = vec2(
        float((gl_VertexIndex & 1) << 2) - 1.0,
        float((gl_VertexIndex & 2) << 1) - 1.0
    );
    gl_Position = vec4(pos, 0.0, 1.0);
#ifdef VELA_MATERIALS
    v_map = 0u;
    v_uv = vec2(0.0);
#endif
}
#endif

#ifdef ENTRY_tv_decode_fs
layout(set = 0, binding = 10) uniform utexture2D r_decoded_vis;
layout(set = 0, binding = 12) uniform utexture2D r_vis_id;
#if defined(VELA_MATERIALS) && defined(VELA_DAG_UVS)
layout(set = 0, binding = 13) uniform utexture2D r_decoded_dag;

vec3 oct_to_dir(vec2 oct) {
    float nz = 1.0 - abs(oct.x) - abs(oct.y);
    float t = max(-nz, 0.0);
    return normalize(vec3(
        oct.x + ((oct.x >= 0.0) ? -t : t),
        oct.y + ((oct.y >= 0.0) ? -t : t),
        nz
    ));
}

vec3 unpack_oct7(uint code) {
    vec2 oct = vec2(float(code & 127u), float((code >> 7u) & 127u)) * (2.0 / 127.0) - 1.0;
    return oct_to_dir(oct);
}

vec3 unpack_oct8(uint code) {
    vec2 oct = vec2(float(code & 255u), float((code >> 8u) & 255u)) * (2.0 / 255.0) - 1.0;
    return oct_to_dir(oct);
}
#endif

layout(location = 0) out uvec2 o_vis;
#ifdef VELA_MATERIALS
layout(location = 1) out uvec4 o_surface;
#endif

void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
#if defined(VELA_MATERIALS) && defined(VELA_DAG_UVS)
    uvec4 dag_pack = texelFetch(r_decoded_dag, px, 0);
    vec2 uv = uintBitsToFloat(dag_pack.xy);
    vec2 fd_dx = dFdx(uv) * r_prepass.grad_scale.x;
    vec2 fd_dy = dFdy(uv) * r_prepass.grad_scale.y;
#endif
    uvec2 vis_id = texelFetch(r_vis_id, px, 0).rg;
    if (vis_id.x == 0u) {
        o_vis = uvec2(0u);
#ifdef VELA_MATERIALS
        o_surface = uvec4(0u);
#endif
        return;
    }
    uvec4 decoded = texelFetch(r_decoded_vis, px, 0);
    o_vis = decoded.rg;
#ifdef VELA_MATERIALS
    uint face = decoded.b;
    uvec4 surf = uvec4(
        0x00ffffffu | ((face & 0xff00u) << 16u),
        0x3c003c00u,
        0x3c003c00u,
        0x3c003c00u
    );
#ifdef VELA_DAG_UVS
    if ((vis_id.x & 0xA0000000u) == 0xA0000000u) {
        uint mat_id = (vis_id.x & 0x0FFFFFFFu) - 1u;
        if (mat_id != 0u) {
            vec2 raw_dx = unpackHalf2x16(dag_pack.z);
            vec2 raw_dy = unpackHalf2x16(dag_pack.w);
            vec2 dx = (r_tv_params.state.w != 0u) ? (raw_dx * r_prepass.grad_scale.x) : fd_dx;
            vec2 dy = (r_tv_params.state.w != 0u) ? (raw_dy * r_prepass.grad_scale.y) : fd_dy;
            vec3 n = unpack_oct_normal(decoded.y);
            uint tbv = decoded.a;
            vec3 view_dir = unpack_oct8(tbv >> 16u);
            vec3 px_w = vec3(0.0);
            vec3 py_w = vec3(0.0);
            if ((tbv & 0x8000u) != 0u) {
                vec3 t = unpack_oct7(tbv);
                vec3 b = cross(n, t) * (((tbv & 0x4000u) != 0u) ? -1.0 : 1.0);
                px_w = t * dx.x + b * dx.y;
                py_w = t * dy.x + b * dy.y;
            }
            SurfaceMaps mat = materials[mat_id];
#ifdef VELA_PARALLAX
            uv = parallax_uv(mat, uv, n, view_dir, px_w, py_w, dx, dy);
#endif
            uint wrap = mat_wrap(mat);
            vec4 color = base_sample_uv(mat.layers.x, wrap, uv, dx, dy);
            n = mapped_normal_uv(mat, uv, n, px_w, py_w, dx, dy);
            vec3 orm = vec3(1.0);
            vec3 emission = vec3(1.0);
            uint orm_layer = mat_orm(mat);
            uint emissive_layer = mat_emissive(mat);
            if (orm_layer != 0u) {
                orm = orm_sample_uv(orm_layer, wrap, uv, dx, dy);
                orm.r = mix(1.0, orm.r, mat.factors.y);
            }
            if (emissive_layer != 0u) {
                emission = emissive_sample_uv(emissive_layer, wrap, uv, dx, dy);
            }
            uint shading = pack_oct_normal(n);
            shading = (shading & 0xfff0fff0u) | ((face >> 24u) & 15u) | ((face >> 12u) & 0xf0000u);
            o_vis = uvec2(decoded.x, shading);
            surf = uvec4(
                (packUnorm4x8(vec4(orm, 1.0)) & 0x00ffffffu) | ((face & 0xff00u) << 16u),
                packHalf2x16(color.rg),
                packHalf2x16(vec2(color.b, emission.r)),
                packHalf2x16(emission.gb)
            );
        }
    }
#endif
    o_surface = surf;
#endif
}
#endif

#ifdef VELA_MATERIALS
#ifdef ENTRY_tv_tex_vs_whole
invariant gl_Position;
layout(location = 0) out vec3 v_p;
layout(location = 1) out vec3 v_n;
layout(location = 2) flat out uint v_vis_meta;
layout(location = 3) flat out uint v_lod;

void main() {
    uint inst_slot = uint(gl_InstanceIndex);
    uint batch_id = v_extra_b[inst_slot];
    uvec4 draw_base = v_uvec4[batch_id * 4u];
    uint raw_row = v_extra_a[inst_slot];
    uint row = instance_row(raw_row);
    uint mat_id = map_ids[row];
    v_map = mat_id;
    if (mat_id == 0u) {
        gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
        v_p = vec3(0.0);
        v_n = vec3(0.0, 1.0, 0.0);
        v_vis_meta = 0u;
        v_lod = 0u;
        v_uv = vec2(0.0);
        return;
    }
    uint idx_pos = draw_base.x + uint(gl_VertexIndex);
    uint v_idx = uint(int(v_u32_a[idx_pos]) + int(draw_base.z));
    uint gv = v_idx * 6u;
    vec3 vp = vec3(v_pool_verts[gv], v_pool_verts[gv + 1u], v_pool_verts[gv + 2u]);
    vec3 vn = vec3(v_pool_verts[gv + 3u], v_pool_verts[gv + 4u], v_pool_verts[gv + 5u]);
    Instance inst = instances[row];
    vec4 p4 = vec4(vp, 1.0);
    vec3 world = vec3(dot(inst.a, p4), dot(inst.b, p4), dot(inst.c, p4));
    vec3 x = cross(inst.b.xyz, inst.c.xyz);
    vec3 y = cross(inst.c.xyz, inst.a.xyz);
    vec3 z = cross(inst.a.xyz, inst.b.xyz);
    vec3 n = normalize(vec3(dot(x, vn), dot(y, vn), dot(z, vn))) * sign(dot(x, inst.a.xyz));
    uint base_meta = (r_prepass.eye.w == 9.0) ? 1u : (row + 1u);
    uint contact_bit = (inst.glow.w >= 0.0) ? 0x80000000u : 0u;
    gl_Position = r_prepass.clip * vec4(world, 1.0);
    v_p = world;
    v_n = n;
    v_vis_meta = base_meta | contact_bit;
    v_lod = lod_code(raw_row, 0u);
    v_uv = uvs[v_idx];
}
#endif

#ifdef ENTRY_tv_tex_vs_virtual
invariant gl_Position;
layout(location = 0) out vec3 v_p;
layout(location = 1) out vec3 v_n;
layout(location = 2) flat out uint v_vis_meta;
layout(location = 3) flat out uint v_lod;

void main() {
    uint idx = uint(gl_VertexIndex);
    uint vid = v_extra_a[idx];
    uint vis_slot = vid >> 9u;
    uint local_v = vid & 511u;
    uvec4 vis = v_uvec4[vis_slot];
    uint row = instance_row(vis.x);
    uint mat_id = map_ids[row];
    bool handled_by_decode = false;
#ifdef VELA_DAG_UVS
    handled_by_decode = ((vis.y & 0xC0000000u) != 0u) && ((vis.z & 0x40000000u) != 0u);
#endif
    v_map = mat_id;
    if (mat_id == 0u || handled_by_decode) {
        gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
        v_p = vec3(0.0);
        v_n = vec3(0.0, 1.0, 0.0);
        v_vis_meta = 0u;
        v_lod = 0u;
        v_uv = vec2(0.0);
        return;
    }
    vec3 vp = load_virtual_pos_vs(vis, local_v);
    vec3 vn = load_virtual_norm_vs(vis, local_v);
    Instance inst = instances[row];
    vec4 p4 = vec4(vp, 1.0);
    vec3 world = vec3(dot(inst.a, p4), dot(inst.b, p4), dot(inst.c, p4));
    vec3 x = cross(inst.b.xyz, inst.c.xyz);
    vec3 y = cross(inst.c.xyz, inst.a.xyz);
    vec3 z = cross(inst.a.xyz, inst.b.xyz);
    vec3 n = normalize(vec3(dot(x, vn), dot(y, vn), dot(z, vn))) * sign(dot(x, inst.a.xyz));
    uint base_meta = (r_prepass.eye.w == 9.0) ? ((vis.y & 0x3FFFFFFFu) + 2u) : (row + 1u);
    uint contact_bit = (inst.glow.w >= 0.0) ? 0x80000000u : 0u;
    gl_Position = r_prepass.clip * vec4(world, 1.0);
    v_p = world;
    v_n = n;
    v_vis_meta = base_meta | contact_bit;
    v_lod = lod_code(vis.x, vis.w);
    v_uv = ((vis.y & 0xC0000000u) == 0u) ? uvs[v_u32_a[vis.y + local_v]] : vec2(0.0);
}
#endif

#if defined(ENTRY_tv_tex_fs_solid) || defined(ENTRY_tv_tex_fs_cutout)
layout(set = 0, binding = 10) uniform utexture2D r_decoded_vis;

layout(location = 0) in vec3 v_p;
layout(location = 1) in vec3 v_n;
layout(location = 2) flat in uint v_vis_meta;
layout(location = 3) flat in uint v_lod;

layout(location = 0) out uvec2 o_vis;
layout(location = 1) out uvec4 o_surface;

void main() {
    vec2 dx = dFdx(v_uv) * r_prepass.grad_scale.x;
    vec2 dy = dFdy(v_uv) * r_prepass.grad_scale.y;
    vec3 px_w = dFdx(v_p);
    vec3 py_w = dFdy(v_p);
    vec3 v = normalize((r_prepass.parallel.w > 0.0) ? r_prepass.parallel.xyz : (r_prepass.eye.xyz - v_p));
    vec3 front = normalize(v_n);
    ivec2 px = ivec2(gl_FragCoord.xy);
    uint face = texelFetch(r_decoded_vis, px, 0).b;
    vec3 ng = unpack_oct_normal(face);
    bool flip_n = (dot(front, ng) < 0.0);

    vec4 color = vec4(1.0);
    vec3 orm = vec3(1.0);
    vec3 emission = vec3(1.0);
    if (v_map != 0u) {
        SurfaceMaps mat = materials[v_map];
#ifndef NO_DISCARD
        if ((mat.layers.x >> 30u) >= 2u) {
            discard;
        }
#endif
#ifdef VELA_PARALLAX
        vec2 uv = parallax_uv(mat, v_uv, front, v, px_w, py_w, dx, dy);
#else
        vec2 uv = v_uv;
#endif
        uint wrap = mat_wrap(mat);
        color = base_sample_uv(mat.layers.x, wrap, uv, dx, dy);
#ifndef NO_DISCARD
        color.a = coverage_alpha(mat, color.a);
#endif
        front = mapped_normal_uv(mat, uv, front, px_w, py_w, dx, dy);
        uint orm_layer = mat_orm(mat);
        uint emissive_layer = mat_emissive(mat);
        if (orm_layer != 0u) {
            orm = orm_sample_uv(orm_layer, wrap, uv, dx, dy);
            orm.r = mix(1.0, orm.r, mat.factors.y);
        }
        if (emissive_layer != 0u) {
            emission = emissive_sample_uv(emissive_layer, wrap, uv, dx, dy);
        }
    }
    vec3 n = flip_n ? -front : front;
#ifndef NO_DISCARD
    if (!lod_visible(gl_FragCoord.xy, v_lod)) {
        discard;
    }
#endif
    uint shading = pack_oct_normal(n);
    shading = (shading & 0xfff0fff0u) | ((face >> 24u) & 15u) | ((face >> 12u) & 0xf0000u);
    o_vis = uvec2(v_vis_meta, shading);
    o_surface = uvec4(
        (packUnorm4x8(vec4(orm, 1.0)) & 0x00ffffffu) | ((face & 0xff00u) << 16u),
        packHalf2x16(color.rg),
        packHalf2x16(vec2(color.b, emission.r)),
        packHalf2x16(emission.gb)
    );
}
#endif
#else
#if defined(ENTRY_tv_tex_vs_whole) || defined(ENTRY_tv_tex_vs_virtual)
invariant gl_Position;
void main() { gl_Position = vec4(0.0); }
#endif
#if defined(ENTRY_tv_tex_fs_solid) || defined(ENTRY_tv_tex_fs_cutout)
layout(location = 0) out uvec2 o_vis;
void main() { o_vis = uvec2(0u); }
#endif
#endif
