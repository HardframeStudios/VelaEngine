#version 450
// 8x8 Tile-Classified Split Compute Visibility Shading:
// 1. `vis_shade_sky_cs`  — zero-PBR sky/volumetrics queue (optional 2x2 coarse cloud grid via s_sky[16])
// 2. `vis_shade_fast_cs` — lean low-register opaque PBR (no local lights, no foliage, no SSR, no sky/debug)
// 3. `vis_shade_full_cs` — full PBR parity with `vis_resolve_fs` (all DebugView modes, local lights, foliage, SSR)

#define STAGE_FRAGMENT 1
#define VELA_COMPUTE_SHADE 1
#ifdef ENTRY_vis_shade_fast_cs
#define VELA_FAST_OPAQUE 1
#endif
#ifdef ENTRY_vis_shade_full_cs
#define ENTRY_vis_resolve_fs 1
#endif
#include "lit_shade_core.glsl"
#undef STAGE_FRAGMENT

layout(std140, set = 2, binding = 0) uniform ShadeUniform {
    vec4 clear_color; // rgb = linear clear color, a = clear alpha (0 if distance_blur else 1)
    uvec4 opts;       // x = tile_stride, y = coarse_sky_clouds, zw = 0
} shade_u;

layout(std430, set = 2, binding = 1) readonly buffer TileListsBuf {
    uint tile_lists[];
};
layout(set = 2, binding = 10) uniform utexture2D vis_tex;
layout(set = 2, binding = 11) uniform texture2D vis_depth_tex;
#ifdef VELA_MATERIALS
layout(set = 2, binding = 12) uniform utexture2D surface_tex;
#endif
layout(set = 2, binding = 13, rgba16f) uniform writeonly image2D hdr_out;

vec3 resolve_color(vec3 radiance) {
    if ((frame.flags.w & 65536u) != 0u) {
        return min(radiance, vec3(65504.0));
    }
    return tonemap(radiance * frame.eye.w);
}

vec4 pack_output_color(vec3 radiance, vec3 world_p, bool is_sky) {
    vec4 out_c = vec4(resolve_color(radiance), 1.0);
#ifdef VELA_MIP_BLUR
    float z = is_sky ? 0.0 : dot(frame.view_z_row, vec4(world_p, 1.0));
    float t = smoothstep(0.0, 1.0, (z - frame.mip_blur.x) * frame.mip_blur.y);
    out_c.a = frame.mip_blur.w + t * frame.mip_blur.z;
#endif
    return out_c;
}

vec3 sky_ray_dir(vec2 screen_uv) {
    vec2 sky_ndc = vec2(screen_uv.x * 2.0 - 1.0, 1.0 - screen_uv.y * 2.0);
    vec4 sh = frame.inv_clip_rel * vec4(sky_ndc.x, sky_ndc.y, 0.0, 1.0);
    float sw = (abs(sh.w) < 1e-18) ? ((sh.w < 0.0) ? -1e-18 : 1e-18) : sh.w;
    return (frame.parallel.w > 0.0) ? -frame.parallel.xyz : normalize(sh.xyz / sw);
}

#ifdef ENTRY_vis_shade_sky_cs
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

shared vec3 s_sky[16];

vec3 finish_sky_fast(vec3 ray_dir, vec2 pixel) {
    vec2 screen_uv = pixel * frame.viewport.zw;
    vec3 hdr = vec3(0.0);
#ifdef VELA_FOG
    if (fog_u.vol_flags.x != 0u) {
        uint tile_lfv_count = 0u;
        vec4 vol_result = evaluate_volumetric_stack(
            pixel, screen_uv, ray_dir, fog_u.distance_params.z, tile_lfv_count
        );
        hdr = sky_radiance(ray_dir) * vol_result.a + vol_result.rgb;
    }
#endif
    return hdr;
}

void main() {
    uint slot = gl_WorkGroupID.y * 65535u + gl_WorkGroupID.x;
    // The final dispatch row may be padded. WebGPU cannot prove a count
    // loaded from storage uniform: every lane must reach the coarse sky
    // barrier, even in a padding group. Never read a padded tile index.
    bool valid_tile = slot < tile_lists[0];
    uint tile_id = 0u;
    if (valid_tile) { tile_id = tile_lists[4u + slot]; }
    ivec2 tile_origin = ivec2(int(tile_id & 0xFFFFu) * 8, int(tile_id >> 16u) * 8);
    ivec2 px = tile_origin + ivec2(gl_LocalInvocationID.xy);
    ivec2 sz = imageSize(hdr_out);

    if (shade_u.opts.y != 0u) {
        uint tid = gl_LocalInvocationIndex;
        if (valid_tile && tid < 16u) {
            uint cx = tid & 3u;
            uint cy = tid >> 2u;
            vec2 sample_px = min(
                vec2(tile_origin) + vec2(float(cx) * 2.0 + 1.0, float(cy) * 2.0 + 1.0),
                vec2(sz) - vec2(0.5)
            );
            vec3 ray = sky_ray_dir(sample_px * frame.viewport.zw);
            s_sky[tid] = finish_sky_fast(ray, sample_px);
        }
        barrier();
        if (valid_tile && px.x < sz.x && px.y < sz.y) {
            vec2 g = clamp((vec2(gl_LocalInvocationID.xy) - vec2(0.5)) * 0.5, vec2(0.0), vec2(3.0));
            uvec2 g0 = min(uvec2(floor(g)), uvec2(2u));
            vec2 f = g - vec2(g0);
            uint row0 = g0.y * 4u + g0.x;
            uint row1 = row0 + 4u;
            vec3 c0 = mix(s_sky[row0], s_sky[row0 + 1u], f.x);
            vec3 c1 = mix(s_sky[row1], s_sky[row1 + 1u], f.x);
            vec3 rad = mix(c0, c1, f.y);
            imageStore(hdr_out, px, pack_output_color(rad, vec3(0.0), true));
        }
        return;
    }

    if (!valid_tile || px.x >= sz.x || px.y >= sz.y) {
        return;
    }
    vec2 pixel = vec2(px) + vec2(0.5);
    vec3 ray = sky_ray_dir(pixel * frame.viewport.zw);
    vec3 rad = finish_sky_fast(ray, pixel);
    imageStore(hdr_out, px, pack_output_color(rad, vec3(0.0), true));
}
#endif

#ifdef ENTRY_vis_shade_fast_cs
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

Surface visible_surface_fast(ivec2 px, vec2 pixel, uvec4 vis) {
    vec2 screen_uv = pixel * frame.viewport.zw;
    uint row = (vis.x & 0x7FFFFFFFu) - 1u;
    Instance inst = instances[row];
    vec3 n = unpack_oct_normal(vis.y);
    float z_ndc = texelFetch(vis_depth_tex, px, 0).r;
    vec2 ndc = vec2(screen_uv.x * 2.0 - 1.0, 1.0 - screen_uv.y * 2.0);
    vec4 h = frame.inv_clip_rel * vec4(ndc.x, ndc.y, z_ndc, 1.0);
    vec3 world_p = frame.eye.xyz + h.xyz * (1.0 / h.w);

    // Skip 3x3 cofactor inverse when surface grain is disabled.
    vec3 object_p = vec3(0.0);
    if (frame.environment.y > 0.0) {
        vec3 rel = world_p - vec3(inst.a.w, inst.b.w, inst.c.w);
        vec3 x = cross(inst.b.xyz, inst.c.xyz);
        vec3 y = cross(inst.c.xyz, inst.a.xyz);
        vec3 z = cross(inst.a.xyz, inst.b.xyz);
        object_p = (rel.x * x + rel.y * y + rel.z * z) / dot(inst.a.xyz, x);
    }
    uint environment = instance_environment(inst.glow.w);
    inst.glow.w = instance_roughness(inst.glow.w);
    float ao = 1.0;
    vec3 ng = vec3(0.0);
#ifdef VELA_MATERIALS
    uvec4 packed = texelFetch(surface_tex, px, 0);
    uint face = ((packed.x >> 16u) & 0xff00u) | ((vis.y & 15u) << 24u) | ((vis.y & 0xf0000u) << 12u);
    ng = unpack_oct_normal(face);
    vec3 orm = unpackUnorm4x8(packed.x).rgb;
    vec2 be = unpackHalf2x16(packed.z);
    inst.base.rgb *= vec3(unpackHalf2x16(packed.y), be.x);
    if (inst.base.w >= 0.0) {
        inst.base.w *= orm.b;
    }
    inst.glow *= vec4(be.y, unpackHalf2x16(packed.w), orm.g);
    ao = orm.r;
#endif
    return Surface(object_p, world_p, n, ng, true, inst.base, inst.glow, pixel, ao, false, environment);
}

Lighting shade_fast(Surface i) {
    float metal = clamp(i.base.w, 0.0, 1.0);
    float rough = clamp(abs(i.glow.w), 0.08, 1.0);
    vec3 to_eye = frame.eye.xyz - i.p;
    float cam_dist = length(to_eye);
    vec3 v = (frame.parallel.w > 0.0) ? frame.parallel.xyz : (to_eye / max(cam_dist, 1e-5));
    vec3 n = normalize(i.n);
    vec3 ng = i.ng;
    vec3 l_sun = frame.sun.xyz;
    float nv = clamp(dot(n, v), 0.001, 1.0);
    float view_depth = max(dot(frame.view_z_row, vec4(i.p, 1.0)), 0.001);

    vec3 base = clamp(i.base.rgb, vec3(0.0), vec3(1.0));
    vec3 f0 = mix(vec3(0.04), base, metal);
    vec3 albedo = clamp(surface_color(i, n, rough, cam_dist, base * (1.0 - metal)), vec3(0.0), vec3(1.0));
    BrdfEnergy energy = brdf_energy(albedo, f0, nv, rough);

    vec2 screen_uv = i.pixel * frame.viewport.zw;
    bool has_sun = max(frame.radiance.r, max(frame.radiance.g, frame.radiance.b)) > 1e-6;
    vec2 csm = vec2(1.0, 0.0);
    float sun_vis = 1.0;
    vec3 direct_diff = vec3(0.0);
    vec3 direct_spec = vec3(0.0);
    if (has_sun) {
        if (dot(n, l_sun) > 0.0) {
#ifdef VELA_CSM
            csm = evaluate_csm(i.p, n, ng, false, view_depth, cam_dist);
#endif
        }
        sun_vis = csm.x;
        if ((frame.flags.x & STAGE_CONTACT_SHADOWS) != 0u) {
            float contact = texelFetch(contact_tex, ivec2(i.pixel), 0).r;
            sun_vis = min(sun_vis, contact);
        }
#ifdef VELA_FOG
        sun_vis *= sun_transmission(i.p);
#endif
        BrdfSplit sun_brdf = eval_pbr_split(energy, f0, rough, n, v, l_sun);
        vec3 sunlight = frame.radiance.rgb * sun_vis;
#ifdef VELA_COLORED_SHADOWS
        sunlight *= lens_shadow(i.p);
#endif
        direct_diff = sun_brdf.diffuse * sunlight;
        direct_spec = sun_brdf.specular * sunlight;
    }

    float gtao_vis = 1.0;
    vec3 indirect_n = n;
    if ((frame.flags.x & STAGE_GTAO) != 0u) {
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
    gtao_vis *= i.ao;
    vec3 diff_ao = ao_multibounce(gtao_vis, albedo);
    float spec_ao = specular_ao(nv, gtao_vis, rough);
    vec3 indirect_diff = hemi * energy.diffuse * diff_ao;
    vec3 indirect_spec = env_spec * energy.specular * spec_ao;

    return Lighting(direct_diff + direct_spec, indirect_diff + indirect_spec, vec2(sun_vis, csm.y), 0u);
}

vec3 finish_fast(vec3 p, vec3 glow, vec2 pixel, Lighting lit) {
    vec3 hdr = glow + lit.indirect + lit.direct;
    vec2 screen_uv = pixel * frame.viewport.zw;
    vec3 to_eye = frame.eye.xyz - p;
    float cam_dist = length(to_eye);
    vec3 v = (frame.parallel.w > 0.0) ? frame.parallel.xyz : (to_eye / max(cam_dist, 1e-5));
    float view_depth = max(dot(frame.view_z_row, vec4(p, 1.0)), 0.001);
#ifdef VELA_FOG
    if (fog_u.vol_flags.x != 0u) {
        vec3 ray_dir = -v;
        float start = frame.environment.z;
        float end = fog_u.distance_params.z;
        float dist = (frame.parallel.w > 0.0) ? view_depth : cam_dist;
        bool fade = start > 0.0 && end > start && dist > start;
        float fog_dist = fade ? min(dist, end) : dist;
        uint tile_lfv_count = 0u;
        vec4 vol_result = evaluate_volumetric_stack(pixel, screen_uv, ray_dir, fog_dist, tile_lfv_count);
#ifdef VELA_AERIAL
        if ((fog_u.vol_flags.x & STAGE_HEIGHT_FOG) != 0u && fog_u.layer0_albedo.w == 3.0) {
            float luma = dot(hdr, vec3(0.2126, 0.7152, 0.0722));
            hdr = mix(vec3(luma), hdr, vol_result.a);
        }
#endif
        if (fade) {
            hdr = mix(hdr, sky_radiance(ray_dir), smoothstep(start, end, dist));
        }
        hdr = hdr * vol_result.a + vol_result.rgb;
    } else
#endif
    if (frame.environment.x > 0.0) {
        float optical_depth = cam_dist * frame.environment.x;
        hdr = mix(frame.sky.rgb, hdr, exp(-optical_depth * optical_depth));
    }
    return hdr;
}

void main() {
    uint slot = gl_WorkGroupID.y * 65535u + gl_WorkGroupID.x;
    if (slot >= tile_lists[1]) {
        return;
    }
    uint tile_id = tile_lists[4u + shade_u.opts.x + slot];
    ivec2 px = ivec2(int(tile_id & 0xFFFFu) * 8, int(tile_id >> 16u) * 8) + ivec2(gl_LocalInvocationID.xy);
    ivec2 sz = imageSize(hdr_out);
    if (px.x >= sz.x || px.y >= sz.y) {
        return;
    }
    vec2 pixel = vec2(px) + vec2(0.5);
    uvec4 vis = texelFetch(vis_tex, px, 0);
    Surface receiver = visible_surface_fast(px, pixel, vis);
    Lighting lit = shade_fast(receiver);
    vec3 hdr = finish_fast(receiver.p, receiver.glow.rgb, pixel, lit);
    imageStore(hdr_out, px, pack_output_color(hdr, receiver.p, false));
}
#endif

#ifdef ENTRY_vis_shade_full_cs
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

#include "visibility_surface.glsl"
#ifdef VELA_SSR
#include "reflections.glsl"
#endif

void main() {
    uint slot = gl_WorkGroupID.y * 65535u + gl_WorkGroupID.x;
    if (slot >= tile_lists[2]) {
        return;
    }
    uint tile_id = tile_lists[4u + 2u * shade_u.opts.x + slot];
    ivec2 px = ivec2(int(tile_id & 0xFFFFu) * 8, int(tile_id >> 16u) * 8) + ivec2(gl_LocalInvocationID.xy);
    ivec2 sz = imageSize(hdr_out);
    if (px.x >= sz.x || px.y >= sz.y) {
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

    uvec4 vis = texelFetch(vis_tex, px, 0);
    bool sky = vis.x == 0u;
    vec3 p;
    vec3 glow = vec3(0.0);
    Lighting lit = Lighting(vec3(0.0), vec3(0.0), vec2(0.0), 0u);
    if (sky) {
        if (fog_u.vol_flags.x == 0u) {
            imageStore(hdr_out, px, vec4(resolve_color(shade_u.clear_color.rgb), shade_u.clear_color.a));
            return;
        }
        p = sky_ray_dir(screen_uv);
    } else {
        if (debug_mode == DEBUG_GEOMETRY_CLUSTERS) {
            imageStore(hdr_out, px, cluster_debug(vis.x & 0x7FFFFFFFu, unpack_oct_normal(vis.y)));
            return;
        }
        Surface receiver = visible_surface(px, pixel, vis);
        p = receiver.p;
        glow = receiver.glow.rgb;
#ifdef VELA_SSR
        lit = shade_reflection(receiver);
#else
        lit = shade(receiver, vec4(0.0));
#endif
    }
    vec4 color = finish_surface(p, glow, pixel, lit, sky);
    imageStore(hdr_out, px, pack_output_color(color.rgb, p, sky));
}
#endif
