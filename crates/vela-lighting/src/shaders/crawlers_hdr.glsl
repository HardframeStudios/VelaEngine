#version 450
// LightingPipeline-integrated linear-HDR procedural segmented tube mesh for `gpu-crawlers`.
// Supports whole-worm mode and per-instance variable-length `ChunkMeta` mode (severed halves,
// open torn caps, localized wounds & exposed wet internal liquid core) in one instanced draw.
#include "lit_group0.glsl"

layout(std140, set = 1, binding = 0) uniform CrawlerHdrUniform {
    vec4 params;         // link, radius, roughness, metallic
    vec4 color_a;        // rgb = dark albedo, w = annuli_strength
    vec4 color_b;        // rgb = bright albedo, w = specular_boost (scales specular lobe!)
    vec4 extra;          // x = default_beads, y = use_chunks (>0.5), z = wrap_sss, w = wetness_roughness
    vec4 saddle_params;  // rgb = saddle_color, w = saddle_mix
    vec4 style_params;   // x = head_darken, y = stripe_strength, z = annuli_freq, w = default_wetness
    vec4 clitellum;      // x = in0, y = in1, z = out0, w = out1
    vec4 core_color;     // rgb = internal liquid core color, w = time
    vec4 extra_spot_pos; // pos.xyz, inv_range (<=0 disables)
    vec4 extra_spot_dir; // dir.xyz, cos_outer
    vec4 extra_spot_col; // rgb, cos_inner
    vec4 gore_params;    // x = tear_flare, y = tear_jaggedness, z = core_bulge, w = wound_gash_depth
} crawler;

#ifdef ENTRY_skin_hdr_vs
struct Spine {
    vec4 center; // xyz = world pos, w = tint
    vec4 axis;   // xyz = tangent,   w = avg_link
    vec4 right;  // xyz = right,     w = frequency * 0.1
};
layout(std430, set = 1, binding = 1) readonly buffer Spines {
    Spine spines[];
};

struct ChunkMeta {
    uint bead_offset;
    uint bead_count;
    uint cap_flags;     // bit 0: head torn, bit 1: tail torn
    float u_start;      // global bead coordinate of bead_offset
    float wound_u;      // negative disables wound
    float wound_severity;
    float wetness;
    float total_beads;  // original intact creature length for tail taper continuity
    float wound_angle;  // directional side-carved gash azimuth around spine
    float pad0;
    float pad1;
    float pad2;
};
layout(std430, set = 1, binding = 2) readonly buffer Chunks {
    ChunkMeta chunks[];
};

layout(location = 0) out vec3 v_p;
layout(location = 1) out vec3 v_n;
layout(location = 2) out vec3 v_axis;
layout(location = 3) out vec4 v_coord; // x = global u, y = tint, z = wetness, w = wound/torn mask

void main() {
    uint inst = uint(gl_InstanceIndex);
    int default_beads = max(int(crawler.extra.x + 0.5), 2);
    uint bead_offset = inst * uint(default_beads);
    int beads = default_beads;
    uint cap_flags = 0u;
    float u_start = 0.0;
    float wound_u = -100.0;
    float wound_sev = 0.0;
    float chunk_wet = clamp(crawler.style_params.w, 0.0, 1.0);
    float total_beads = float(default_beads);
    float wound_angle = 0.0;

    if (crawler.extra.y > 0.5) {
        ChunkMeta cm = chunks[inst];
        bead_offset = cm.bead_offset;
        beads = max(int(cm.bead_count), 2);
        cap_flags = cm.cap_flags;
        u_start = cm.u_start;
        wound_u = cm.wound_u;
        wound_sev = clamp(cm.wound_severity, 0.0, 1.0);
        chunk_wet = clamp(cm.wetness, 0.0, 1.0);
        total_beads = max(cm.total_beads, float(beads));
        wound_angle = cm.wound_angle;
    }

    int max_step = (beads - 1) * 2;
    int ring = int(gl_VertexIndex) / 8;
    int step = clamp(ring - 2, 0, max_step);
    int local_i = step / 2;
    uint i = bead_offset + uint(local_i);
    uint j = min(i + 1u, bead_offset + uint(beads - 1));
    bool mid = (step & 1) == 1;

    Spine a = spines[i];
    Spine b = spines[j];
    vec3 center = a.center.xyz;
    vec3 axis = a.axis.xyz;
    vec3 right = a.right.xyz;
    float stretch = a.axis.w / max(crawler.params.x, 1.0e-4);

    if (mid) {
        vec3 delta = b.center.xyz - a.center.xyz;
        float span = length(delta);
        center = 0.5 * (a.center.xyz + b.center.xyz)
            + 0.125 * span * (a.axis.xyz - b.axis.xyz);
        axis = normalize(delta + 0.35 * span * (a.axis.xyz + b.axis.xyz));
        vec3 r_raw = a.right.xyz + b.right.xyz;
        right = normalize(r_raw - axis * dot(r_raw, axis));
        stretch = span / max(crawler.params.x, 1.0e-4);
    }

    vec3 up = cross(axis, right);
    int cap_raw = ring - step - 2;
    // If ring belongs to surplus geometry beyond a shorter torn chunk, collapse at tail cap.
    bool is_head_cap = (ring < 2);
    bool is_tail_cap = (ring > max_step + 2);
    bool head_torn = (cap_flags & 1u) != 0u;
    bool tail_torn = (cap_flags & 2u) != 0u;
    float cap = float(clamp(cap_raw, -2, 2)) * 0.78539816;
    if ((is_head_cap && head_torn) || (is_tail_cap && tail_torn)) {
        // Flatten torn cross-section into a slightly recessed exposed wound end.
        cap *= 0.22;
    }

    float angle = float(gl_VertexIndex & 7) * 0.78539816;
    vec3 radial = right * cos(angle) + up * sin(angle);
    float u_local = float(step) * 0.5;
    float u = u_start + u_local;
    float tail_start = max(total_beads - 6.0, 1.0);
    float tail_end = max(total_beads - 1.0, 2.0);
    float radius = crawler.params.y
        * (0.86 + 0.15 * a.right.w)
        * (1.0 - 0.42 * smoothstep(tail_start, tail_end, u))
        * (1.0 + 0.105 * exp(-4.0 * (u - 3.4) * (u - 3.4)))
        * clamp(mix(1.0, inversesqrt(max(stretch, 0.25)), 0.55), 0.8, 1.2);
    float torn_end = (is_head_cap && head_torn) || (is_tail_cap && tail_torn) ? 1.0 : 0.0;
    float wound_ring = (wound_sev > 0.0) ? wound_sev * exp(-3.5 * (u - wound_u) * (u - wound_u)) : 0.0;
    // Torn cross-section flared jagged collar.
    float head_torn_prox = head_torn ? exp(-4.5 * u_local * u_local) : 0.0;
    float tail_dist = max(float(beads - 1) - u_local, 0.0);
    float tail_torn_prox = tail_torn ? exp(-4.5 * tail_dist * tail_dist) : 0.0;
    float collar_mask = clamp(max(head_torn_prox, tail_torn_prox), 0.0, 1.0);
    float jag = 0.55 * sin(angle * 3.0 + u_start * 2.1) + 0.45 * cos(angle * 5.0 - float(inst) * 1.3);
    radius *= max(1.0 + collar_mask * (crawler.gore_params.x + crawler.gore_params.y * jag), 0.25);

    // Directional side-carved bullet gash + localized wound pinch.
    float dir_align = pow(max(0.5 + 0.5 * cos(angle - wound_angle), 0.0), 3.0);
    float gash = wound_ring * dir_align * clamp(crawler.gore_params.w, 0.0, 0.9);
    float wound_mask = clamp(max(torn_end, wound_ring * mix(1.0, 0.45 + 0.55 * dir_align, step(1.0e-4, crawler.gore_params.w))), 0.0, 1.0);
    radius *= (1.0 - 0.18 * wound_ring) * (1.0 - gash);

    // Pulsing exposed internal liquid core dome closing torn cross-section caps (zero hollow gap).
    float cap_abs = abs(float(clamp(cap_raw, -2, 2)));
    float cap_sign = (cap_raw < 0) ? -1.0 : ((cap_raw > 0) ? 1.0 : 0.0);
    float cap_center = torn_end * clamp(cap_abs * 0.5, 0.0, 1.0);
    float pulse = 0.65 + 0.35 * sin(crawler.core_color.w * 5.5 + float(inst) * 1.7);
    float core_bulge = cap_center * crawler.gore_params.z * pulse * radius;

    vec3 out_dir;
    vec3 p;
    vec3 n;
    if (torn_end > 0.5) {
        // Ring |cap_raw| == 2 collapses to center pole (0.0); |cap_raw| == 1 forms inner beveled ring (0.62).
        float radial_scale = (cap_abs > 1.5) ? 0.0 : ((cap_abs > 0.5) ? 0.62 : 1.0);
        float axial_flat = cap_sign * (0.08 * cap_abs * radius + core_bulge);
        p = center + radial * (radius * radial_scale) + axis * axial_flat;
        n = normalize(radial * (radial_scale * 0.45) + axis * (cap_sign * (0.85 + 0.35 * cap_abs)));
    } else {
        out_dir = radial * cos(cap) + axis * sin(cap);
        p = center + out_dir * radius;
        n = normalize(radial * cos(cap) + axis * (sin(cap) * 1.15));
    }

    v_p = p;
    v_n = n;
    v_axis = axis;
    v_coord = vec4(u + cap * 0.36, a.center.w, chunk_wet, wound_mask);
    gl_Position = frame.clip * vec4(p, 1.0);
}
#endif

#ifdef ENTRY_skin_hdr_fs
layout(location = 0) in vec3 v_p;
layout(location = 1) in vec3 v_n;
layout(location = 2) in vec3 v_axis;
layout(location = 3) in vec4 v_coord;

layout(location = 0) out vec4 o_color;
layout(location = 1) out uvec2 o_vis;

void main() {
    vec3 n = normalize(v_n);
    vec3 axis = normalize(v_axis);
    float u = v_coord.x;
    float tint = v_coord.y;
    float wetness = v_coord.z;
    float wound_mask = v_coord.w;

    // Fine muscular annuli normal perturbation + configurable clitellum saddle.
    float wave_rate = max(crawler.style_params.z, 1.0);
    float rings = sin(u * wave_rate);
    float clitellum = smoothstep(crawler.clitellum.x, crawler.clitellum.y, u)
        * (1.0 - smoothstep(crawler.clitellum.z, crawler.clitellum.w, u));
    float ring_amp = crawler.color_a.w * (1.0 - 0.72 * clitellum) * (1.0 - 0.8 * wound_mask);
    n = normalize(n + axis * (cos(u * wave_rate) * ring_amp));

    vec3 to_eye = frame.eye.xyz - v_p;
    float cam_dist = length(to_eye);
    vec3 v = (frame.parallel.w > 0.0) ? frame.parallel.xyz : (to_eye / max(cam_dist, 1.0e-5));
    if (dot(n, v) < 0.0) {
        n = -n;
    }
    float nv = clamp(dot(n, v), 0.001, 1.0);
    float view_depth = max(dot(frame.view_z_row, vec4(v_p, 1.0)), 0.001);

    // Rich organic albedo: base tint + annuli + dorsal striping + saddle + head darkening + wound core.
    vec3 albedo = mix(crawler.color_a.rgb, crawler.color_b.rgb, clamp(tint, 0.0, 1.0));
    albedo *= (0.90 + 0.10 * rings);
    float stripe = 0.5 + 0.5 * n.y;
    albedo *= mix(1.0 - crawler.style_params.y, 1.0 + crawler.style_params.y * 0.5, stripe);
    albedo = mix(albedo, crawler.saddle_params.rgb, clitellum * crawler.saddle_params.w);
    float head_mask = 1.0 - smoothstep(0.0, 1.8, u);
    albedo *= (1.0 - crawler.style_params.x * head_mask);
    albedo = mix(albedo, crawler.core_color.rgb, wound_mask);

    float base_rough = clamp(crawler.params.z - 0.05 * clitellum, 0.05, 0.95);
    float wet_rough = clamp(crawler.extra.w, 0.04, base_rough);
    float rough = mix(base_rough, wet_rough, clamp(max(wetness, wound_mask), 0.0, 1.0));
    float metal = clamp(crawler.params.w, 0.0, 1.0) * (1.0 - wound_mask);
    vec3 f0 = mix(vec3(0.04), albedo, metal);
    float spec_boost = max(crawler.color_b.w, 0.0) * (1.0 + 0.5 * wound_mask);
    BrdfEnergy energy = brdf_energy(albedo * (1.0 - metal), f0, nv, rough);

    vec3 direct_diff = vec3(0.0);
    vec3 direct_spec = vec3(0.0);
    vec3 sss_accum = vec3(0.0);
    float wrap_sss = max(crawler.extra.z, 0.0);

    // Directional sun + CSM shadow (static + movable cascades).
    vec3 sun_l = frame.sun.xyz;
    float sun_nl = max(dot(n, sun_l), 0.0);
    float sun_wrap = clamp((dot(n, sun_l) + 0.45) / 1.45, 0.0, 1.0);
    if (sun_nl > 0.0 || (wrap_sss > 0.0 && sun_wrap > 0.0)) {
        float vis = lit_csm_shadow(v_p, n, view_depth);
        vec3 sun_rad = frame.radiance.rgb * vis;
        if (sun_nl > 0.0) {
            BrdfSplit sb = eval_pbr_split(energy, f0, rough, n, v, sun_l);
            direct_diff += sb.diffuse * sun_rad;
            direct_spec += sb.specular * sun_rad;
        }
        if (wrap_sss > 0.0) {
            sss_accum += sun_rad * (sun_wrap * (1.0 - sun_nl) * wrap_sss * 0.318309886);
        }
    }

    // Clustered Point / Spot / RectArea lights + local shadow maps + cookies.
    eval_clustered_local_lights(
        gl_FragCoord.xy,
        view_depth,
        energy,
        f0,
        rough,
        v_p,
        n,
        v,
        direct_diff,
        direct_spec
    );
    lit_eval_extra_spot(
        crawler.extra_spot_pos,
        crawler.extra_spot_dir,
        crawler.extra_spot_col,
        v_p,
        n,
        v,
        nv,
        rough,
        f0,
        energy,
        direct_diff,
        direct_spec
    );
    direct_spec *= spec_boost;

    // Indirect IBL / hemisphere ambient.
    vec3 hemi = mix(frame.ground.rgb, frame.sky.rgb, n.y * 0.5 + 0.5);
    vec3 env_diff = hemi * energy.diffuse;
    vec3 env_spec = hemi * energy.specular * 0.35 * spec_boost;
#ifdef VELA_IBL
    if (probe.params.z > 0.0) {
        vec3 pn = probe_direction(n);
        vec3 sh = probe.sh[0].rgb
            + probe.sh[1].rgb * pn.y + probe.sh[2].rgb * pn.z + probe.sh[3].rgb * pn.x
            + probe.sh[4].rgb * (pn.x * pn.y) + probe.sh[5].rgb * (pn.y * pn.z)
            + probe.sh[6].rgb * (3.0 * pn.z * pn.z - 1.0)
            + probe.sh[7].rgb * (pn.x * pn.z)
            + probe.sh[8].rgb * (pn.x * pn.x - pn.y * pn.y);
        env_diff = max(sh, vec3(0.0)) * probe.params.z * energy.diffuse;
        vec3 r = reflect(-v, n);
        float lod = rough * probe.params.w;
        vec3 pref = textureLod(samplerCube(environment_cube, linear_sampler), probe_direction(r), lod).rgb * probe.params.z;
        env_spec = pref * energy.specular * spec_boost;
    }
#endif

    vec3 sss_tint = mix(albedo, crawler.core_color.rgb, 0.5) * vec3(1.25, 0.45, 0.35);
    vec3 hdr = direct_diff + direct_spec + sss_tint * sss_accum + env_diff + env_spec;
    hdr = lit_apply_fog(hdr, v_p, cam_dist);

    o_color = vec4(min(max(hdr, vec3(0.0)), vec3(65504.0)), 1.0);
    // vis.x == 0 marks no rigid-table row so TAA skips stale background motion reprojection.
    o_vis = uvec2(0u, 0u);
}
#endif
