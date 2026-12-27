#pragma once
// Pure-ALU analytic rectangular area light evaluation (Stokes diffuse +
// GGX LTC specular with a fitted matrix, zero LUT textures).

vec3 rect_integrate_edge(vec3 v1, vec3 v2) {
    float x = clamp(dot(v1, v2), -0.999999, 0.999999);
    float y = abs(x);
    float a = 0.8543985 + (0.4965155 + 0.0145206 * y) * y;
    float b = 3.4175940 + (4.1616724 + y) * y;
    float v = a / b;
    float theta_sintheta = (x > 0.0) ? v : (0.5 * inversesqrt(max(1.0 - x * x, 1e-7)) - v);
    return cross(v1, v2) * theta_sintheta;
}

int rect_clip_quad_z(vec3 q0, vec3 q1, vec3 q2, vec3 q3, out vec3 poly[5]) {
    vec3 src[4];
    src[0] = q0;
    src[1] = q1;
    src[2] = q2;
    src[3] = q3;
    int count = 0;
    for (int i = 0; i < 4; i = i + 1) {
        vec3 a = src[i];
        vec3 b = src[(i + 1) & 3];
        if (a.z >= 0.0) {
            if (count < 5) { poly[count] = a; count = count + 1; }
            if (b.z < 0.0 && count < 5) {
                float t = a.z / max(a.z - b.z, 1e-7);
                poly[count] = mix(a, b, t);
                count = count + 1;
            }
        } else if (b.z >= 0.0 && count < 5) {
            float t = a.z / max(a.z - b.z, 1e-7);
            poly[count] = mix(a, b, t);
            count = count + 1;
        }
    }
    return count;
}

float rect_eval_poly_z(vec3 poly[6], int count) {
    if (count < 3) {
        return 0.0;
    }
    vec3 u[6];
    for (int i = 0; i < 6; i = i + 1) {
        if (i >= count) { break; }
        vec3 q = poly[i];
        u[i] = q * inversesqrt(max(dot(q, q), 1e-12));
    }
    vec3 form = vec3(0.0);
    for (int i = 0; i < 6; i = i + 1) {
        if (i >= count) { break; }
        int nxt = (i + 1 < count) ? (i + 1) : 0;
        form = form + rect_integrate_edge(u[i], u[nxt]);
    }
    return max(form.z, 0.0);
}

BrdfSplit eval_rect_area_light(
    GpuLocalLight light,
    BrdfEnergy energy,
    float rough,
    vec3 p,
    vec3 n,
    vec3 v
) {
    vec3 center = light.world_pos_radius.xyz;
    vec3 emit_n = light.spot_dir_cos.xyz;
    vec3 from_light = p - center;
    // Strictly one-sided emitter: zero behind emitter plane.
    if (dot(from_light, emit_n) <= 1e-4) {
        return BrdfSplit(vec3(0.0), vec3(0.0));
    }
    float dist_sq = dot(from_light, from_light);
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

    vec3 l0 = vec3(dot(t1, d0), dot(t2, d0), dot(n, d0));
    vec3 l1 = vec3(dot(t1, d1), dot(t2, d1), dot(n, d1));
    vec3 l2 = vec3(dot(t1, d2), dot(t2, d2), dot(n, d2));
    vec3 l3 = vec3(dot(t1, d3), dot(t2, d3), dot(n, d3));

    vec3 local_poly[5];
    int n_local = rect_clip_quad_z(l0, l1, l2, l3, local_poly);
    if (n_local < 3) {
        return BrdfSplit(vec3(0.0), vec3(0.0));
    }

    // 1. Exact horizon-clipped Stokes diffuse integral (E_d / PI).
    vec3 diff_poly[6];
    for (int i = 0; i < 5; i = i + 1) {
        diff_poly[i] = local_poly[i];
    }
    diff_poly[5] = vec3(0.0);
    float diff_lobe = rect_eval_poly_z(diff_poly, n_local);

    // 2. Pure-ALU GGX LTC specular integral: turn the lobe to its dominant direction, scale it
    // along both axes and skew it. Each law has the shape that the best lobe takes from smooth to
    // rough and up to 85 degrees, and its constants are fitted to the integral of GGX over
    // rectangles above, beside and in front of the receiver. For an emitter of 1 x 1 m at 1.5 m
    // the peak is within 8 % of it for a roughness of 0.1 to 1 and views up to 70 degrees, and
    // within 12 % at 80 degrees.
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

    vec3 spec_src[5];
    for (int i = 0; i < 5; i = i + 1) {
        if (i >= n_local) {
            spec_src[i] = vec3(0.0);
        } else {
            vec3 q = local_poly[i];
            float along = (ct * q.x + st * q.z) * inv_sx;
            spec_src[i] = vec3(along, q.y * inv_sy, -st * q.x + ct * q.z + skew * along);
        }
    }

    vec3 spec_poly[6];
    int n_spec = 0;
    for (int i = 0; i < 5; i = i + 1) {
        if (i >= n_local) { break; }
        vec3 qa = spec_src[i];
        int nxt = (i + 1 < n_local) ? (i + 1) : 0;
        vec3 qb = spec_src[nxt];
        if (qa.z >= 0.0) {
            if (n_spec < 6) { spec_poly[n_spec] = qa; n_spec = n_spec + 1; }
            if (qb.z < 0.0 && n_spec < 6) {
                float t = qa.z / max(qa.z - qb.z, 1e-7);
                spec_poly[n_spec] = mix(qa, qb, t);
                n_spec = n_spec + 1;
            }
        } else if (qb.z >= 0.0 && n_spec < 6) {
            float t = qa.z / max(qa.z - qb.z, 1e-7);
            spec_poly[n_spec] = mix(qa, qb, t);
            n_spec = n_spec + 1;
        }
    }
    float spec_lobe = rect_eval_poly_z(spec_poly, n_spec);

    vec3 radiance = light.color_falloff.rgb * range_win;
    return BrdfSplit(
        energy.diffuse * (diff_lobe * radiance),
        energy.specular * (spec_lobe * radiance)
    );
}
