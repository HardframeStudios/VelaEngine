#version 450
// Single-pass 16x16 Compute Tile-Based Deferred Shading with Harada 2.5D Depth-Bitmask
// Workgroup LDS Light Culling (`render-deferred-tiled`).

// Bind Group 0 (`lit_compute_bg`) uses Group 0 binding 10 for `fog_u` (matching fragment lit).
#define STAGE_FRAGMENT 1
#define VELA_COMPUTE_SHADE 1
// Suppress unused 3D light-grid evaluation inside `lit_shade_core.glsl`; this shader evaluates
// local lights from workgroup LDS (`eval_tiled_local_lights`) inside `shade_tiled()`.
#define VELA_FAST_OPAQUE 1

#include "lit_shade_core.glsl"

#ifdef ENTRY_deferred_tiled_cs
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(std140, set = 2, binding = 0) uniform TiledDeferredUniform {
    mat4 view;         // World -> view (right-handed, -Z forward)
    mat4 proj;         // View -> clip (exact Reverse-Z perspective or orthographic)
    vec4 proj_params;  // inv_fx, inv_fy, near, is_ortho
    vec4 clear_color;  // clear.rgb, exposure
    uvec4 config;      // x = light_count, y = use_25d_mask, z = max_tile_lights, w = flags (bit0=distance_blur, bit1=use_world_planes)
} tiled_u;

layout(set = 2, binding = 10) uniform utexture2D vis_tex;
layout(set = 2, binding = 11) uniform texture2D vis_depth_tex;
#ifdef VELA_MATERIALS
layout(set = 2, binding = 12) uniform utexture2D surface_tex;
#endif
layout(set = 2, binding = 13, rgba16f) uniform writeonly image2D hdr_out;

#ifdef VELA_CLUSTERED_LIGHTS
shared uint s_min_z_u;
shared uint s_max_z_u;
shared uint s_opaque_count;
shared uint s_depth_mask;
shared uint s_light_count;
shared uint s_light_indices[1024];
shared vec4 s_frustum_planes[4];

// Coherent LDS local light evaluation with exact PBR parity against `local_lights.glsl`
// (point, spot, optional rectangular area lights, budgeted local shadows, and spot cookies).
uint eval_tiled_local_lights(
    BrdfEnergy energy,
    vec3 f0,
    float rough,
    vec3 p,
    vec3 n,
    vec3 ng,
    vec3 v,
    inout vec3 direct_diff,
    inout vec3 direct_spec
) {
    if ((frame.flags.x & STAGE_CLUSTERED_LIGHTS) == 0u || tiled_u.config.x == 0u) {
        return 0u;
    }
    // A tile in reach of more lights than its list holds evaluates every light of the scene, as
    // the light grid does: none may go missing. Out of range they add nothing.
    bool listed = s_light_count <= min(tiled_u.config.z, 1024u);
    uint count = listed ? s_light_count : tiled_u.config.x;
    if (count == 0u) {
        return 0u;
    }
#ifdef VELA_SPOT_COOKIES
    bool have_footprint = false;
    mat2x3 footprint = mat2x3(0.0);
#endif

    for (uint k = 0u; k < count; k += 1u) {
        uint light_id = k;
        if (listed) { light_id = s_light_indices[k]; }
        GpuLocalLight light = lights[light_id];
        if (light.spot_dir_cos.w < -2.5) {
#ifdef VELA_AREA_LIGHTS
            vec3 from_rect = p - light.world_pos_radius.xyz;
            float rect_rad = light.world_pos_radius.w;
            if (dot(from_rect, light.spot_dir_cos.xyz) <= 1e-4
                || dot(from_rect, from_rect) >= rect_rad * rect_rad) {
                continue;
            }
            // Exact receiver horizon support-function cull before shadows & LTC/Stokes.
            uint oct_packed = uint(light.attenuation.w + 0.5);
            vec2 oct = vec2(float(oct_packed >> 12u), float(oct_packed & 4095u)) * (2.0 / 4095.0) - vec2(1.0);
            float oct_z = 1.0 - abs(oct.x) - abs(oct.y);
            float oct_t = max(-oct_z, 0.0);
            vec3 lx = normalize(vec3(
                oct.x + ((oct.x >= 0.0) ? -oct_t : oct_t),
                oct.y + ((oct.y >= 0.0) ? -oct_t : oct_t),
                oct_z
            ));
            vec3 ly = cross(light.spot_dir_cos.xyz, lx);
            float rh = abs(dot(n, lx)) * light.attenuation.x + abs(dot(n, ly)) * light.attenuation.z;
            if (-dot(n, from_rect) + rh <= 0.0) {
                continue;
            }
            float vis = 1.0;
#ifdef VELA_LOCAL_SHADOWS
            uint slot_p1 = uint(light.attenuation.y + 0.5);
            if (slot_p1 != 0u) {
                vis = local_shadow_visibility(slot_p1 - 1u, p, n);
                if (vis <= 1e-5) {
                    continue;
                }
            }
#endif
            BrdfSplit ab = eval_rect_area_light(light, energy, rough, p, n, v);
            direct_diff = direct_diff + ab.diffuse * vis;
            direct_spec = direct_spec + ab.specular * vis;
#endif
            continue;
        }
        vec3 to_light = light.world_pos_radius.xyz - p;
        float dist_sq = dot(to_light, to_light);
        float rad = light.world_pos_radius.w;
        float inv_r2 = 1.0 / max(rad * rad, 1e-6);
        float ratio_sq = dist_sq * inv_r2;
        if (ratio_sq >= 1.0 || dist_sq <= 1e-8) {
            continue;
        }
        vec3 l_dir = to_light * inversesqrt(dist_sq);
        float atten = distance_attenuation(dist_sq, ratio_sq, light.attenuation.x, light.color_falloff.w);
        bool is_spot = light.spot_dir_cos.w > -1.5;
        if (is_spot) {
            float cone = clamp((dot(l_dir, -light.spot_dir_cos.xyz) - light.spot_dir_cos.w) * light.attenuation.w, 0.0, 1.0);
            atten = atten * cone * cone;
        }
        if (atten > 1e-5) {
            vec3 cookie = vec3(1.0);
#ifdef VELA_SPOT_COOKIES
            uint cookie_p1 = uint(light.attenuation.z + 0.5);
            if (is_spot && cookie_p1 != 0u) {
                if (!have_footprint) {
                    float view_depth = max(dot(frame.view_z_row, vec4(p, 1.0)), 0.001);
                    footprint = surface_footprint(v, ng, view_depth);
                    have_footprint = true;
                }
                vec2 cuv = spot_cookie_uv(light, p);
                if (cuv.x < 0.0 || cuv.x > 1.0 || cuv.y < 0.0 || cuv.y > 1.0) {
                    continue;
                }
                vec2 cdx = clamp(spot_cookie_uv(light, p + footprint[0]) - cuv, vec2(-0.25), vec2(0.25));
                vec2 cdy = clamp(spot_cookie_uv(light, p + footprint[1]) - cuv, vec2(-0.25), vec2(0.25));
                cookie = textureGrad(
                    sampler2DArray(spot_cookie_array, linear_sampler),
                    vec3(cuv, float(cookie_p1 - 1u)),
                    cdx,
                    cdy
                ).rgb;
                if (max(cookie.r, max(cookie.g, cookie.b)) <= 1e-5) {
                    continue;
                }
            }
#endif
            float vis = 1.0;
#ifdef VELA_LOCAL_SHADOWS
            uint slot_p1 = uint(light.attenuation.y + 0.5);
            if (slot_p1 != 0u) {
                uint slot_idx = slot_p1 - 1u;
                if (!is_spot) {
                    slot_idx = slot_idx + local_point_shadow_face(p - light.world_pos_radius.xyz);
                }
                vis = local_shadow_visibility(slot_idx, p, n);
            }
#endif
            if (vis > 1e-5) {
                BrdfSplit lb = eval_pbr_split(energy, f0, rough, n, v, l_dir);
                vec3 l_rad = light.color_falloff.rgb * (atten * vis) * cookie;
                direct_diff = direct_diff + lb.diffuse * l_rad;
                direct_spec = direct_spec + lb.specular * l_rad;
            }
        }
    }
    return count;
}
#endif

// Exact PBR surface shading matching `lit_shade_core.glsl::shade()`, reading local lights
// directly from workgroup LDS (`eval_tiled_local_lights`) with zero redundant BRDF setup.
Lighting shade_tiled(Surface i, vec4 reflection) {
    float metal = clamp(i.base.w, 0.0, 1.0);
    float rough = clamp(abs(i.glow.w), 0.08, 1.0);
    vec3 to_eye = frame.eye.xyz - i.p;
    float cam_dist = length(to_eye);
    vec3 v = (frame.parallel.w > 0.0) ? frame.parallel.xyz : (to_eye / max(cam_dist, 1e-5));
    vec3 n = normalize(i.n);
    vec3 ng = i.ng;
    if (!i.oriented) {
        ng = (dot(i.ng, v) < 0.0) ? -i.ng : i.ng;
        bool flip_n = (dot(ng, ng) > 1e-20) ? (dot(n, ng) < 0.0) : (dot(n, v) < 0.0);
        n = flip_n ? -n : n;
    }
    vec3 l_sun = frame.sun.xyz;
    float nv = clamp(dot(n, v), 0.001, 1.0);
    float view_depth = max(dot(frame.view_z_row, vec4(i.p, 1.0)), 0.001);

    vec3 base = clamp(i.base.rgb, vec3(0.0), vec3(1.0));
    vec3 f0 = mix(vec3(0.04), base, metal);
    vec3 albedo = clamp(surface_color(i, n, rough, cam_dist, base * (1.0 - metal)), vec3(0.0), vec3(1.0));
    BrdfEnergy energy = brdf_energy(albedo, f0, nv, rough);

    vec2 screen_uv = i.pixel * frame.viewport.zw;
    bool has_sun = max(frame.radiance.r, max(frame.radiance.g, frame.radiance.b)) > 1e-6;
    bool sun_debug = frame.flags.z == DEBUG_CASCADES
        || frame.flags.z == DEBUG_CACHE_STATUS
        || frame.flags.z == DEBUG_CONTACT_SHADOWS;
    vec2 csm = vec2(1.0, 0.0);
    float sun_vis = 1.0;
    vec3 direct_diff = vec3(0.0);
    vec3 direct_spec = vec3(0.0);
    if (has_sun || sun_debug) {
        if (dot(n, l_sun) > 0.0 || i.base.w == FOLIAGE || frame.flags.z == DEBUG_CASCADES || frame.flags.z == DEBUG_CACHE_STATUS) {
#ifdef VELA_CSM
            csm = evaluate_csm(i.p, n, ng, i.base.w == FOLIAGE, view_depth, cam_dist);
#endif
        }
        sun_vis = csm.x;
        if (!i.blend && (frame.flags.x & STAGE_CONTACT_SHADOWS) != 0u) {
            float contact = texelFetch(contact_tex, ivec2(i.pixel), 0).r;
            sun_vis = min(sun_vis, contact);
        }
        if (has_sun) {
#ifdef VELA_FOG
            sun_vis *= sun_transmission(i.p);
#endif
            BrdfSplit sun_brdf = eval_pbr_split(energy, f0, rough, n, v, l_sun);
            if (i.base.w == FOLIAGE) {
                sun_brdf.diffuse += transmitted_sun(albedo, n, v);
            }
            vec3 sunlight = frame.radiance.rgb * sun_vis;
#ifdef VELA_COLORED_SHADOWS
            sunlight *= lens_shadow(i.p);
#endif
            direct_diff = sun_brdf.diffuse * sunlight;
            direct_spec = sun_brdf.specular * sunlight;
        }
    }

    uint cell_light_count = 0u;
#ifdef VELA_CLUSTERED_LIGHTS
    cell_light_count = eval_tiled_local_lights(
        energy, f0, rough, i.p, n, ng, v, direct_diff, direct_spec
    );
#endif

    float gtao_vis = 1.0;
    vec3 indirect_n = n;
    if (!i.blend && (frame.flags.x & STAGE_GTAO) != 0u) {
        vec4 ao_sample = textureLod(sampler2D(gtao_tex, linear_sampler), screen_uv, 0.0);
        gtao_vis = ao_sample.a;
        if ((frame.flags.x & STAGE_BENT_NORMAL) != 0u) {
            vec3 decoded = ao_sample.rgb * 2.0 - vec3(1.0);
            if (dot(decoded, decoded) > 1e-4) {
                indirect_n = normalize(decoded);
            }
        }
    }

    vec3 hemi = mix(frame.ground.rgb, frame.sky.rgb, indirect_n.y * 0.5 + 0.5);
    vec3 refl = reflect(-v, n);
    float sky_weight = specular_sky_weight(n.y, refl.y, rough);
    vec3 env_spec = mix(frame.ground.rgb, frame.sky.rgb, sky_weight);
#ifdef VELA_IBL
    if (environment_installed(i.environment)) {
        hemi = environment_diffuse(i.environment, indirect_n);
        env_spec = environment_specular(i.environment, refl, rough);
    }
#endif
#ifdef VELA_SSR
    env_spec = mix(env_spec, reflection.rgb, reflection.a);
#endif
    gtao_vis *= i.ao;
    vec3 diff_ao = ao_multibounce(gtao_vis, albedo);
    float spec_ao = specular_ao(nv, gtao_vis, rough);
    vec3 indirect_diff = hemi * energy.diffuse * diff_ao;
    vec3 indirect_spec = env_spec * energy.specular * spec_ao;

    return Lighting(direct_diff + direct_spec, indirect_diff + indirect_spec, vec2(sun_vis, csm.y), cell_light_count);
}

#include "visibility_surface.glsl"
#ifdef VELA_SSR
#include "reflections.glsl"

Lighting shade_tiled_reflection(Surface receiver) {
    vec4 hit = vec4(0.0);
    if (frame.ssr.w > 0.0) {
        hit = trace_reflection(receiver);
    }
    Lighting result = Lighting(vec3(0.0), vec3(0.0), vec2(0.0), 0u);
    vec4 reflection = vec4(0.0);
    int count = (hit.w > 0.0) ? 2 : 1;
    for (int i = 0; i < count; ++i) {
        Surface surface = receiver;
        if (i + 1 < count) {
            ivec2 hit_px = ivec2(hit.xy);
            surface = visible_surface(hit_px, vec2(hit_px) + vec2(0.5), texelFetch(vis_tex, hit_px, 0));
        }
        result = shade_tiled(surface, reflection);
        reflection = vec4(surface.glow.rgb + result.direct + result.indirect, hit.w);
    }
    return result;
}
#endif

// Bit 16 in flags.w requests raw radiance before exposure and display mapping.
vec3 resolve_color(vec3 radiance) {
    if ((frame.flags.w & 65536u) != 0u) { return min(radiance, vec3(65504.0)); }
    return tonemap(radiance * frame.eye.w);
}

void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    ivec2 sz = imageSize(hdr_out);
    bool in_bounds = px.x < sz.x && px.y < sz.y;

    uvec4 vis = uvec4(0u);
    bool is_opaque = false;

#ifdef VELA_CLUSTERED_LIGHTS
    uint local_idx = gl_LocalInvocationIndex;
    uint light_count = tiled_u.config.x;
    // Uniform control flow across the entire 16x16 workgroup: when zero local lights are active,
    // skip all shared-memory atomics and workgroup barriers completely.
    if (light_count > 0u) {
        if (local_idx == 0u) {
            s_min_z_u = 0x7F7FFFFFu;
            s_max_z_u = 0u;
            s_opaque_count = 0u;
            s_depth_mask = 0u;
            s_light_count = 0u;
        }
        barrier();

        // Phase 1: Parallel tile depth min/max & opaque occupancy reduction.
        float view_z = 0.0;
        if (in_bounds) {
            vis = texelFetch(vis_tex, px, 0);
            is_opaque = (vis.x != 0u);
            if (is_opaque) {
                float z_ndc = texelFetch(vis_depth_tex, px, 0).r;
                view_z = max(
                    view_depth_from_ndc(
                        z_ndc,
                        fog_u.camera_depth.x,
                        fog_u.camera_depth.y,
                        fog_u.camera_depth.z > 0.5
                    ),
                    1e-4
                );
                uint z_bits = floatBitsToUint(view_z);
                atomicMin(s_min_z_u, z_bits);
                atomicMax(s_max_z_u, z_bits);
                atomicAdd(s_opaque_count, 1u);
            }
        }
        barrier();

        uint opaque_count = s_opaque_count;
        float tile_min_z = uintBitsToFloat(s_min_z_u);
        float tile_max_z = uintBitsToFloat(s_max_z_u);
        float z_span = tile_max_z - tile_min_z;
        bool use_25d = (tiled_u.config.y != 0u) && (z_span > 1e-4);
        float inv_span = use_25d ? (32.0 / z_span) : 0.0;
        bool use_world_planes = (tiled_u.config.w & 2u) != 0u;

        // Phase 3 (Harada 2.5D depth occupancy bitmask) + Thread 0 tile frustum side planes
        // overlap before a single combined workgroup barrier. Pure-sky tiles do zero work.
        if (is_opaque && use_25d) {
            uint bit = uint(clamp(floor((view_z - tile_min_z) * inv_span), 0.0, 31.0));
            atomicOr(s_depth_mask, 1u << bit);
        }
        if (local_idx == 0u && opaque_count != 0u) {
            // Gribb-Hartmann extraction from exact projection (or world clip fallback) supports
            // perspective, orthographic, off-center, and TAA-jittered projections identically.
            mat4 m = use_world_planes ? frame.clip : tiled_u.proj;
            vec4 r0 = vec4(m[0].x, m[1].x, m[2].x, m[3].x);
            vec4 r1 = vec4(m[0].y, m[1].y, m[2].y, m[3].y);
            vec4 r3 = vec4(m[0].w, m[1].w, m[2].w, m[3].w);
            vec2 tile_px0 = vec2(gl_WorkGroupID.xy * 16u);
            vec2 tile_px1 = min(tile_px0 + vec2(16.0), frame.viewport.xy);
            float x_min = tile_px0.x * frame.viewport.z * 2.0 - 1.0;
            float x_max = tile_px1.x * frame.viewport.z * 2.0 - 1.0;
            float y_max = 1.0 - tile_px0.y * frame.viewport.w * 2.0;
            float y_min = 1.0 - tile_px1.y * frame.viewport.w * 2.0;
            vec4 p_left = r0 - x_min * r3;
            vec4 p_right = x_max * r3 - r0;
            vec4 p_bottom = r1 - y_min * r3;
            vec4 p_top = y_max * r3 - r1;
            s_frustum_planes[0] = p_left * inversesqrt(max(dot(p_left.xyz, p_left.xyz), 1e-20));
            s_frustum_planes[1] = p_right * inversesqrt(max(dot(p_right.xyz, p_right.xyz), 1e-20));
            s_frustum_planes[2] = p_bottom * inversesqrt(max(dot(p_bottom.xyz, p_bottom.xyz), 1e-20));
            s_frustum_planes[3] = p_top * inversesqrt(max(dot(p_top.xyz, p_top.xyz), 1e-20));
        }
        barrier();

        // Phase 4: Cooperative 256-thread 2.5D light culling into LDS.
        if (opaque_count != 0u) {
            uint max_tile_lights = min(tiled_u.config.z, 1024u);
            uint tile_depth_mask = s_depth_mask;
            vec4 plane0 = s_frustum_planes[0];
            vec4 plane1 = s_frustum_planes[1];
            vec4 plane2 = s_frustum_planes[2];
            vec4 plane3 = s_frustum_planes[3];
            for (uint i = local_idx; i < light_count; i += 256u) {
                GpuLocalLight L = lights[i];
                float r = L.world_pos_radius.w;
                if (r <= 1e-4) {
                    continue;
                }
                vec3 pos_w = L.world_pos_radius.xyz;
                vec3 test_p;
                float lz;
                if (use_world_planes) {
                    test_p = pos_w;
                    lz = dot(frame.view_z_row, vec4(pos_w, 1.0));
                } else {
                    test_p = (tiled_u.view * vec4(pos_w, 1.0)).xyz;
                    lz = -test_p.z;
                }
                if (lz + r < tile_min_z || lz - r > tile_max_z) {
                    continue;
                }
                if (dot(plane0.xyz, test_p) + plane0.w < -r
                    || dot(plane1.xyz, test_p) + plane1.w < -r
                    || dot(plane2.xyz, test_p) + plane2.w < -r
                    || dot(plane3.xyz, test_p) + plane3.w < -r) {
                    continue;
                }
                if (use_25d) {
                    uint b_lo = uint(clamp(floor((lz - r - tile_min_z) * inv_span), 0.0, 31.0));
                    uint b_hi = uint(clamp(floor((lz + r - tile_min_z) * inv_span), 0.0, 31.0));
                    uint light_mask = (0xFFFFFFFFu << b_lo) & (0xFFFFFFFFu >> (31u - b_hi));
                    if ((light_mask & tile_depth_mask) == 0u) {
                        continue;
                    }
                }
                uint slot = atomicAdd(s_light_count, 1u);
                if (slot < max_tile_lights) {
                    s_light_indices[slot] = i;
                }
            }
        }
        barrier();
    } else if (in_bounds) {
        vis = texelFetch(vis_tex, px, 0);
        is_opaque = (vis.x != 0u);
    }
#else
    if (in_bounds) {
        vis = texelFetch(vis_tex, px, 0);
        is_opaque = (vis.x != 0u);
    }
#endif

    // Phase 5: Per-pixel coherent shading & direct write to HDR target (no barriers below).
    if (!in_bounds) {
        return;
    }

    vec2 pixel = vec2(px) + vec2(0.5);
    vec2 screen_uv = pixel * frame.viewport.zw;
    uint debug_mode = frame.flags.z;
    if (debug_mode == DEBUG_GTAO) {
        float ao = textureLod(sampler2D(gtao_tex, linear_sampler), screen_uv, 0.0).a;
        imageStore(hdr_out, px, vec4(vec3(ao), 1.0));
        return;
    }
    if (debug_mode == DEBUG_BENT_NORMALS) {
        vec3 bn = textureLod(sampler2D(gtao_tex, linear_sampler), screen_uv, 0.0).rgb;
        imageStore(hdr_out, px, vec4(bn, 1.0));
        return;
    }
    if (debug_mode == DEBUG_CONTACT_SHADOWS) {
        float cs = textureLod(sampler2D(contact_tex, linear_sampler), screen_uv, 0.0).r;
        imageStore(hdr_out, px, vec4(vec3(cs), 1.0));
        return;
    }

    // Phase 2 / Sky fast path (pure-sky tiles & sky pixels in mixed tiles).
    if (!is_opaque) {
        if (fog_u.vol_flags.x == 0u) {
            float sky_a = ((tiled_u.config.w & 1u) != 0u) ? 0.0 : 1.0;
            imageStore(hdr_out, px, vec4(resolve_color(tiled_u.clear_color.rgb), sky_a));
            return;
        }
        vec2 sky_ndc = vec2(screen_uv.x * 2.0 - 1.0, 1.0 - screen_uv.y * 2.0);
        vec4 sh = frame.inv_clip_rel * vec4(sky_ndc.x, sky_ndc.y, 0.0, 1.0);
        float sw = (abs(sh.w) < 1e-18) ? ((sh.w < 0.0) ? -1e-18 : 1e-18) : sh.w;
        vec3 ray = (frame.parallel.w > 0.0) ? -frame.parallel.xyz : normalize(sh.xyz / sw);
        Lighting zero_lit = Lighting(vec3(0.0), vec3(0.0), vec2(0.0), 0u);
        vec4 sky_col = finish_surface(ray, vec3(0.0), pixel, zero_lit, true);
        vec4 out_val = vec4(resolve_color(sky_col.rgb), 1.0);
#ifdef VELA_MIP_BLUR
        float mt = smoothstep(0.0, 1.0, -frame.mip_blur.x * frame.mip_blur.y);
        out_val.a = frame.mip_blur.w + mt * frame.mip_blur.z;
#endif
        imageStore(hdr_out, px, out_val);
        return;
    }

    if (debug_mode == DEBUG_GEOMETRY_CLUSTERS) {
        imageStore(hdr_out, px, cluster_debug(vis.x & 0x7FFFFFFFu, unpack_oct_normal(vis.y)));
        return;
    }

    Surface receiver = visible_surface(px, pixel, vis);
    Lighting lit;
#ifdef VELA_SSR
    lit = shade_tiled_reflection(receiver);
#else
    lit = shade_tiled(receiver, vec4(0.0));
#endif
    vec4 color = finish_surface(receiver.p, receiver.glow.rgb, pixel, lit, false);
    vec4 out_val = vec4(resolve_color(color.rgb), 1.0);
#ifdef VELA_MIP_BLUR
    float z = dot(frame.view_z_row, vec4(receiver.p, 1.0));
    float t = smoothstep(0.0, 1.0, (z - frame.mip_blur.x) * frame.mip_blur.y);
    out_val.a = frame.mip_blur.w + t * frame.mip_blur.z;
#endif
    imageStore(hdr_out, px, out_val);
}
#endif
