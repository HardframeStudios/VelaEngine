#version 450
// 8x8 Visibility Tile Classification + Pure-Sky Immediate Clear + Indirect Dispatch Prepare.
// Runs reset -> classify -> prepare in ONE compute pass; outputs 3 packed queues inside `tile_lists[]`
// (`[0..4]` = queue counts, `[4..]` = sky, `[4+stride..]` = fast opaque, `[4+2*stride..]` = full PBR)
// and 2D-safe indirect dispatch arguments into `dispatch_args[]` (offsets 0, 16, 32 bytes).

#include "common.glsl"
#define STAGE_FRAGMENT 1
#include "fog_common.glsl"
#undef STAGE_FRAGMENT

const uint STAGE_CLUSTERED_LIGHTS = 64u;
const uint BIT_OPAQUE = 1u;
const uint BIT_SKY = 2u;
const uint BIT_COMPLEX = 4u;
const float FOLIAGE = -1.0;

layout(std140, set = 0, binding = 0) uniform LitFrame {
    mat4 clip;
    mat4 inv_clip_rel;
    mat4 cascade_vp[4];
    mat4 movable_vp[4];
    vec4 movable_texel;
    vec4 movable_depth_bias;
    vec4 cascade_end;
    vec4 cascade_fade_plane;
    vec4 cascade_fade_inv;
    vec4 cascade_texel;
    vec4 cascade_depth_bias;
    vec4 view_z_row;
    vec4 eye;           // xyz = eye, w = exposure
    vec4 parallel;      // xyz = parallel view dir, w = signed texture gradient scale (+ortho, -perspective)
    vec4 sun;           // xyz = sun dir, w = source_radius
    vec4 radiance;      // xyz = sun radiance, w = inv_shadow_size
    vec4 sky;           // xyz = sky ambient, w = normal_bias
    vec4 ground;        // xyz = ground ambient, w = texel_normal_bias
    vec4 shadow_tuning; // tan(sun radius), PCSS limit (world), inv_focal_x, shadow_size_f
    vec4 viewport;      // width, height, inv_w, inv_h
    vec4 z_params;      // b, o, s, 0
    uvec4 grid_dims;    // tiles_x, tiles_y, z_slices, pixel_shift
    uvec4 flags;        // stage_mask, cascade_count, debug_view, cache_hit_mask + (raw_hdr << 16)
    vec4 environment;   // fog density, surface grain, sky fade start, solar radius
#ifdef VELA_MIP_BLUR
    vec4 mip_blur;      // start distance, inverse span, maximum level, opaque bypass
#endif
#ifdef VELA_SUNSET_CLOUDS
    vec4 sunset;        // wind offset.xy, coverage, enabled
#endif
#ifdef VELA_SSR
    vec4 ssr;       // distance, thickness, roughness cutoff, strength
    vec4 ssr_range; // near, far, steps, unused
#endif
#ifdef VELA_COLORED_SHADOWS
    uvec4 lens_count;
    mat4 casters[16];
#endif
} frame;

layout(std140, set = 0, binding = 1) uniform ClassifyUniform {
    vec4 clear_color; // rgb = linear clear color, a = ssr_roughness_cutoff
    uvec4 dims;       // x = width, y = height, z = tile_stride, w = split_fast_opaque
    uvec4 opts;       // x = distance_blur_clear_alpha_zero, yzw = 0
} u;

layout(std430, set = 0, binding = 2) buffer TileCtrlBuf {
    uint tile_ctrl[];
};
layout(std430, set = 0, binding = 3) buffer TileListsBuf {
    uint tile_lists[];
};
layout(std430, set = 0, binding = 4) buffer DispatchArgsBuf {
    uint dispatch_args[];
};
#ifdef VELA_CLUSTERED_LIGHTS
layout(std430, set = 0, binding = 5) readonly buffer CellHeadersBuf {
    uvec2 cell_headers[];
};
#endif
layout(set = 0, binding = 6) uniform utexture2D vis_tex;
layout(set = 0, binding = 7) uniform texture2D vis_depth_tex;
#ifdef VELA_MATERIALS
layout(set = 0, binding = 8) uniform utexture2D surface_tex;
#endif
layout(set = 0, binding = 9, rgba16f) uniform writeonly image2D hdr_out;

struct Instance {
    vec4 a;
    vec4 b;
    vec4 c;
    vec4 base;
    vec4 glow;
};
layout(std430, set = 1, binding = 0) readonly buffer InstancesBuf {
    Instance instances[];
};

#ifdef ENTRY_vis_reset_cs
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

void main() {
    tile_ctrl[0] = 0u;
    tile_ctrl[1] = 0u;
    tile_ctrl[2] = 0u;
}
#endif

#ifdef ENTRY_vis_classify_cs
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

shared uint s_flags;

void main() {
    uint tid = gl_LocalInvocationIndex;
    if (tid == 0u) {
        s_flags = 0u;
    }
    barrier();

    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    ivec2 sz = ivec2(u.dims.xy);
    bool in_bounds = px.x < sz.x && px.y < sz.y;
    uint debug_mode = frame.flags.z;
    uint local_flags = 0u;

    if (in_bounds) {
        if (debug_mode != 0u) {
            local_flags = BIT_OPAQUE | BIT_COMPLEX;
        } else {
            uvec4 vis = texelFetch(vis_tex, px, 0);
            if (vis.x == 0u) {
                local_flags = BIT_SKY;
            } else {
                local_flags = BIT_OPAQUE;
                uint row = (vis.x & 0x7FFFFFFFu) - 1u;
                Instance inst = instances[row];
                if (inst.base.w == FOLIAGE || inst.base.w <= -16.0) {
                    local_flags |= BIT_COMPLEX;
                }
#ifdef VELA_SSR
                if ((local_flags & BIT_COMPLEX) == 0u
                    && frame.ssr.w > 0.0
                    && frame.ssr.x > 0.0
                    && frame.ssr.y > 0.0) {
                    uint env_id = uint(abs(inst.glow.w) * 0.5);
                    float rough = abs(inst.glow.w) - 2.0 * float(env_id);
#ifdef VELA_MATERIALS
                    vec3 orm = unpackUnorm4x8(texelFetch(surface_tex, px, 0).x).rgb;
                    rough *= orm.g;
#endif
                    float cutoff = min(frame.ssr.z, u.clear_color.w);
                    if (rough < cutoff) {
                        local_flags |= BIT_COMPLEX;
                    }
                }
#endif
#ifdef VELA_CLUSTERED_LIGHTS
                if ((local_flags & BIT_COMPLEX) == 0u
                    && (frame.flags.x & STAGE_CLUSTERED_LIGHTS) != 0u
                    && frame.grid_dims.x > 0u
                    && frame.grid_dims.y > 0u
                    && frame.grid_dims.z > 0u) {
                    vec2 pixel = vec2(px) + vec2(0.5);
                    vec2 screen_uv = pixel * frame.viewport.zw;
                    float z_ndc = texelFetch(vis_depth_tex, px, 0).r;
                    vec2 ndc = vec2(screen_uv.x * 2.0 - 1.0, 1.0 - screen_uv.y * 2.0);
                    vec4 h = frame.inv_clip_rel * vec4(ndc.x, ndc.y, z_ndc, 1.0);
                    vec3 world_p = frame.eye.xyz + h.xyz * (1.0 / h.w);
                    float view_depth = max(dot(frame.view_z_row, vec4(world_p, 1.0)), 0.001);
                    uvec2 tile_xy = min(
                        uvec2(px) >> uvec2(frame.grid_dims.w),
                        frame.grid_dims.xy - uvec2(1u)
                    );
                    float z_arg = max(view_depth * frame.z_params.x + frame.z_params.y, 1.0);
                    uint z_slice = min(
                        uint(max(log2(z_arg) * frame.z_params.z, 0.0)),
                        frame.grid_dims.z - 1u
                    );
                    uint cell_idx = (z_slice * frame.grid_dims.y + tile_xy.y) * frame.grid_dims.x + tile_xy.x;
                    if (cell_headers[cell_idx].x > 0u) {
                        local_flags |= BIT_COMPLEX;
                    }
                }
#endif
            }
        }
    }

    if (local_flags != 0u) {
        atomicOr(s_flags, local_flags);
    }
    barrier();

    uint flags = s_flags;
    bool pure_sky = (flags & BIT_OPAQUE) == 0u;
    bool fog_active = fog_u.vol_flags.x != 0u;

    // Pure-sky immediate clear: write constant resolved clear color straight to hdr_out
    // and skip enqueuing this tile into any indirect shading queue.
    if (pure_sky && !fog_active && debug_mode == 0u) {
        if (in_bounds) {
            vec3 col = ((frame.flags.w & 65536u) != 0u)
                ? min(u.clear_color.rgb, vec3(65504.0))
                : tonemap(u.clear_color.rgb * frame.eye.w);
            float alpha = (u.opts.x != 0u) ? 0.0 : 1.0;
            imageStore(hdr_out, px, vec4(col, alpha));
        }
        return;
    }

    if (tid == 0u) {
        uint tile_id = (gl_WorkGroupID.y << 16u) | gl_WorkGroupID.x;
        uint stride = u.dims.z;
        if (pure_sky && debug_mode == 0u) {
            uint slot = atomicAdd(tile_ctrl[0], 1u);
            if (slot < stride) {
                tile_lists[4u + slot] = tile_id;
            }
        } else if ((flags & BIT_SKY) == 0u
            && (flags & BIT_COMPLEX) == 0u
            && debug_mode == 0u
            && u.dims.w != 0u) {
            uint slot = atomicAdd(tile_ctrl[1], 1u);
            if (slot < stride) {
                tile_lists[4u + stride + slot] = tile_id;
            }
        } else {
            uint slot = atomicAdd(tile_ctrl[2], 1u);
            if (slot < stride) {
                tile_lists[4u + 2u * stride + slot] = tile_id;
            }
        }
    }
}
#endif

#ifdef ENTRY_vis_prepare_cs
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

void write_dispatch_2d(uint base_u32, uint count) {
    uint dx = min(count, 65535u);
    uint dy = (count > 0u) ? ((count + 65534u) / 65535u) : 1u;
    dispatch_args[base_u32] = dx;
    dispatch_args[base_u32 + 1u] = dy;
    dispatch_args[base_u32 + 2u] = 1u;
}

void main() {
    uint stride = u.dims.z;
    uint sky_n = min(tile_ctrl[0], stride);
    uint fast_n = min(tile_ctrl[1], stride);
    uint full_n = min(tile_ctrl[2], stride);
    tile_lists[0] = sky_n;
    tile_lists[1] = fast_n;
    tile_lists[2] = full_n;
    tile_lists[3] = 0u;
    write_dispatch_2d(0u, sky_n);
    write_dispatch_2d(4u, fast_n);
    write_dispatch_2d(8u, full_n);
}
#endif
