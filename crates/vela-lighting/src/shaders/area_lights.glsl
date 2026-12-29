#pragma once
// Pure-ALU analytic rectangular area light evaluation (Stokes diffuse +
// GGX LTC specular with a fitted matrix, zero LUT textures).

float rect_integrate_edge_z(vec3 v1, vec3 v2) {
    float x = clamp(dot(v1, v2), -0.999999, 0.999999);
    float y = abs(x);
    float a = 0.8543985 + (0.4965155 + 0.0145206 * y) * y;
    float b = 3.4175940 + (4.1616724 + y) * y;
    float v = a / b;
    float theta_sintheta = (x > 0.0) ? v : (0.5 * inversesqrt(max(1.0 - x * x, 1e-7)) - v);
    return (v1.x * v2.y - v1.y * v2.x) * theta_sintheta;
}

// Unclipped quad integral when all four corners already lie above the horizon:
// four fixed edges, no clipping branches or loop counter.
float rect_eval_quad_z(vec3 q0, vec3 q1, vec3 q2, vec3 q3) {
    vec3 first = q0 * inversesqrt(max(dot(q0, q0), 1e-12));
    vec3 prev = q1 * inversesqrt(max(dot(q1, q1), 1e-12));
    float sum = rect_integrate_edge_z(first, prev);
    vec3 next = q2 * inversesqrt(max(dot(q2, q2), 1e-12));
    sum = sum + rect_integrate_edge_z(prev, next);
    prev = q3 * inversesqrt(max(dot(q3, q3), 1e-12));
    sum = sum + rect_integrate_edge_z(next, prev);
    return max(sum + rect_integrate_edge_z(prev, first), 0.0);
}

vec3 rect_to_lobe(vec3 e, float ct, float st, float inv_sx, float inv_sy, float skew) {
    float along = (ct * e.x + st * e.z) * inv_sx;
    return vec3(along, e.y * inv_sy, -st * e.x + ct * e.z + skew * along);
}

struct RectLobe {
    vec3 first;
    vec3 prev;
    float sum;
    int count;
};

void rect_lobe_push(inout RectLobe lobe, vec3 q) {
    vec3 u = q * inversesqrt(max(dot(q, q), 1e-12));
    if (lobe.count == 0) {
        lobe.first = u;
    } else {
        lobe.sum = lobe.sum + rect_integrate_edge_z(lobe.prev, u);
    }
    lobe.prev = u;
    lobe.count = lobe.count + 1;
}

float rect_lobe_finish(RectLobe lobe) {
    if (lobe.count < 3) {
        return 0.0;
    }
    return max(lobe.sum + rect_integrate_edge_z(lobe.prev, lobe.first), 0.0);
}

void rect_clip_spec_edge(inout RectLobe lobe, vec3 qa, vec3 qb) {
    if (qa.z >= 0.0) {
        if (lobe.count < 6) { rect_lobe_push(lobe, qa); }
        if (qb.z < 0.0 && lobe.count < 6) {
            float t = qa.z / max(qa.z - qb.z, 1e-7);
            rect_lobe_push(lobe, mix(qa, qb, t));
        }
    } else if (qb.z >= 0.0 && lobe.count < 6) {
        float t = qa.z / max(qa.z - qb.z, 1e-7);
        rect_lobe_push(lobe, mix(qa, qb, t));
    }
}

struct RectSpecClip {
    vec3 first_q;
    vec3 prev_q;
    RectLobe lobe;
};

void rect_emit_local(
    vec3 v,
    float ct,
    float st,
    float inv_sx,
    float inv_sy,
    float skew,
    inout RectLobe diff,
    inout RectSpecClip spec
) {
    if (diff.count >= 5) {
        return;
    }
    bool is_first = diff.count == 0;
    rect_lobe_push(diff, v);
    float along = (ct * v.x + st * v.z) * inv_sx;
    vec3 q = vec3(along, v.y * inv_sy, -st * v.x + ct * v.z + skew * along);
    if (is_first) {
        spec.first_q = q;
    } else {
        rect_clip_spec_edge(spec.lobe, spec.prev_q, q);
    }
    spec.prev_q = q;
}

void rect_clip_quad_edge(
    vec3 a,
    vec3 b,
    float ct,
    float st,
    float inv_sx,
    float inv_sy,
    float skew,
    inout RectLobe diff,
    inout RectSpecClip spec
) {
    if (a.z >= 0.0) {
        rect_emit_local(a, ct, st, inv_sx, inv_sy, skew, diff, spec);
        if (b.z < 0.0) {
            float t = a.z / max(a.z - b.z, 1e-7);
            rect_emit_local(mix(a, b, t), ct, st, inv_sx, inv_sy, skew, diff, spec);
        }
    } else if (b.z >= 0.0) {
        float t = a.z / max(a.z - b.z, 1e-7);
        rect_emit_local(mix(a, b, t), ct, st, inv_sx, inv_sy, skew, diff, spec);
    }
}

BrdfSplit eval_rect_area_light_frame(
    GpuLocalLight light,
    BrdfEnergy energy,
    float rough,
    vec3 p,
    vec3 n,
    vec3 v,
    float dist_sq,
    vec3 lx,
    vec3 ly
) {
    float rad = light.world_pos_radius.w;
    float ratio_sq = dist_sq / max(rad * rad, 1e-6);
    if (ratio_sq >= 1.0) {
        return BrdfSplit(vec3(0.0), vec3(0.0));
    }
    float w_win = clamp(1.0 - ratio_sq * ratio_sq, 0.0, 1.0);
    float range_win = w_win * w_win;
    if (light.color_falloff.w > 0.0) {
        range_win = pow(clamp(1.0 - ratio_sq, 0.0, 1.0), light.color_falloff.w);
    }

    vec3 center = light.world_pos_radius.xyz;
    vec3 ex = lx * light.attenuation.x;
    vec3 ey = ly * light.attenuation.z;

    // Tangent frame (T1 along V projected onto tangent plane, T2 = N x T1, N).
    float nv = clamp(dot(n, v), 0.001, 1.0);
    vec3 t1_raw = v - n * nv;
    float t1_l2 = dot(t1_raw, t1_raw);
    vec3 t1;
    if (t1_l2 > 1e-8) {
        t1 = t1_raw * inversesqrt(t1_l2);
    } else {
        vec3 up_ref = (abs(n.z) > 0.99) ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 0.0, 1.0);
        t1 = normalize(cross(up_ref, n));
    }
    vec3 t2 = cross(n, t1);

    vec3 d0 = (center - ex - ey) - p;
    vec3 d1 = (center + ex - ey) - p;
    vec3 d2 = (center + ex + ey) - p;
    vec3 d3 = (center - ex + ey) - p;

    vec3 e0 = vec3(dot(t1, d0), dot(t2, d0), dot(n, d0));
    vec3 e1 = vec3(dot(t1, d1), dot(t2, d1), dot(n, d1));
    vec3 e2 = vec3(dot(t1, d2), dot(t2, d2), dot(n, d2));
    vec3 e3 = vec3(dot(t1, d3), dot(t2, d3), dot(n, d3));
    if (max(max(e0.z, e1.z), max(e2.z, e3.z)) < 0.0) {
        return BrdfSplit(vec3(0.0), vec3(0.0));
    }

    // Pure-ALU GGX LTC specular parameters: turn the lobe to its dominant direction, scale it
    // along both axes and skew it (constants fitted to GGX over rectangles, zero LUT textures).
    float a = rough * rough;
    float a2 = a * a;
    float graze = 1.0 - nv;
    float th = acos_fast(nv) * max(0.0, 1.0 - a2 / (0.52 * nv + a * (1.83 * rough - a)));
    float ct = cos(th);
    float st = sin(th);
    float sx = 2.0 * a / (1.0 + a2 * (0.85 - 0.35 * graze));
    float sy = max(0.006, sx * sqrt(nv * nv + a * graze * (0.98 + 0.49 * a)));
    float skew = 0.75 * (1.0 - a2) * (1.0 - nv * nv) * a / (a + 0.05 + 0.4 * nv);
    float inv_sx = 1.0 / max(sx, 0.008);
    float inv_sy = 1.0 / sy;

    // Fast path: when all four corners lie above both the receiver horizon and the
    // specular LTC horizon, neither clip changes the quad; evaluate four fixed edges directly.
    // Few values live at a time: more of them would slow down the clipped lamps as well.
    if (min(min(e0.z, e1.z), min(e2.z, e3.z)) >= 0.0) {
        vec4 along = (ct * vec4(e0.x, e1.x, e2.x, e3.x) + st * vec4(e0.z, e1.z, e2.z, e3.z)) * inv_sx;
        vec4 above = -st * vec4(e0.x, e1.x, e2.x, e3.x) + ct * vec4(e0.z, e1.z, e2.z, e3.z) + skew * along;
        if (min(min(above.x, above.y), min(above.z, above.w)) >= 0.0) {
            float diff_quad = rect_eval_quad_z(e0, e1, e2, e3);
            float spec_quad = rect_eval_quad_z(
                rect_to_lobe(e0, ct, st, inv_sx, inv_sy, skew),
                rect_to_lobe(e1, ct, st, inv_sx, inv_sy, skew),
                rect_to_lobe(e2, ct, st, inv_sx, inv_sy, skew),
                rect_to_lobe(e3, ct, st, inv_sx, inv_sy, skew)
            );
            vec3 radiance = light.color_falloff.rgb * range_win;
            return BrdfSplit(energy.diffuse * (diff_quad * radiance), energy.specular * (spec_quad * radiance));
        }
    }

    // Stream both exact horizon-clipped Stokes diffuse and LTC specular integrals in one pass
    // over the four quad edges without local polygon arrays.
    RectLobe diff = RectLobe(vec3(0.0), vec3(0.0), 0.0, 0);
    RectSpecClip spec = RectSpecClip(vec3(0.0), vec3(0.0), RectLobe(vec3(0.0), vec3(0.0), 0.0, 0));
    for (int i = 0; i < 4; i = i + 1) {
        rect_clip_quad_edge(e0, e1, ct, st, inv_sx, inv_sy, skew, diff, spec);
        vec3 next = e0;
        e0 = e1;
        e1 = e2;
        e2 = e3;
        e3 = next;
    }
    if (diff.count < 3) {
        return BrdfSplit(vec3(0.0), vec3(0.0));
    }
    rect_clip_spec_edge(spec.lobe, spec.prev_q, spec.first_q);

    float diff_lobe = rect_lobe_finish(diff);
    float spec_lobe = rect_lobe_finish(spec.lobe);
    vec3 radiance = light.color_falloff.rgb * range_win;
    return BrdfSplit(
        energy.diffuse * (diff_lobe * radiance),
        energy.specular * (spec_lobe * radiance)
    );
}

BrdfSplit eval_rect_area_light(
    GpuLocalLight light,
    BrdfEnergy energy,
    float rough,
    vec3 p,
    vec3 n,
    vec3 v
) {
    vec3 emit_n = light.spot_dir_cos.xyz;
    vec3 from_light = p - light.world_pos_radius.xyz;
    // Strictly one-sided emitter: zero behind emitter plane.
    if (dot(from_light, emit_n) <= 1e-4) {
        return BrdfSplit(vec3(0.0), vec3(0.0));
    }
    float dist_sq = dot(from_light, from_light);
    uint oct_packed = uint(light.attenuation.w + 0.5);
    vec2 oct = vec2(float(oct_packed >> 12u), float(oct_packed & 4095u)) * (2.0 / 4095.0) - vec2(1.0);
    float oct_z = 1.0 - abs(oct.x) - abs(oct.y);
    float oct_t = max(-oct_z, 0.0);
    vec3 lx = normalize(vec3(
        oct.x + ((oct.x >= 0.0) ? -oct_t : oct_t),
        oct.y + ((oct.y >= 0.0) ? -oct_t : oct_t),
        oct_z
    ));
    vec3 ly = cross(lx, emit_n);
    return eval_rect_area_light_frame(light, energy, rough, p, n, v, dist_sq, lx, ly);
}
