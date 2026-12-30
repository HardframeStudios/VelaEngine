#version 450
layout(std140,set=0,binding=0) uniform Frame {
    mat4 clip;
    mat4 view;
    vec4 scale;
    vec4 light_dir_spec;    // xyz = normalized view-space dir light, w = specular strength
    vec4 light_color_power; // xyz = direct light color, w = Blinn-Phong specular power
    vec4 ambient_pad;       // xyz = ambient fill color, w = unused
    vec4 spot_pos_inv_range;// xyz = view-space spot/point pos, w = 1/range (<=0 disables)
    vec4 spot_dir_cos_outer;// xyz = view-space spot forward dir, w = cos_outer (-2 for omni point)
    vec4 spot_col_cos_inner;// xyz = spot radiance rgb, w = cos_inner
} frame;

#ifdef ENTRY_vertex
struct Sprite {vec4 point; vec4 motion; vec4 color;};
layout(std430,set=0,binding=1) readonly buffer Sprites { Sprite sprites[]; };
layout(location=0) out vec2 uv;
layout(location=1) out vec4 tint;
layout(location=2) out vec3 v_view_pos;
void main() {
    Sprite p = sprites[gl_InstanceIndex];
    uint index = uint(gl_VertexIndex);
    uint corner = index < 3u ? index : 5u-index;
    uv = vec2(float(corner&1u),float(corner>>1u))*2.0-1.0;
    if(index>=3u) uv = -uv;
    vec4 center = frame.clip*vec4(p.point.xyz,1.0);
    vec4 trail = frame.clip*vec4(p.motion.xyz*p.motion.w,0.0);
    // The streak reaches back to where the exposure began, or to the near plane on the way there.
    float begin = min(max(center.w-center.z,0.0)/max(trail.w-trail.z,0.000001),1.0);
    float begin_w = max(center.w-begin*trail.w,0.0001);
    vec2 velocity = (trail.xy*center.w-center.xy*trail.w)*begin/(begin_w*frame.scale.xy);
    float len = length(velocity);
    vec2 axis = len > 0.00001 ? velocity/max(len,0.00001) : vec2(1,0);
    vec2 delta = p.point.w*(uv.x*axis + uv.y*vec2(-axis.y,axis.x));
    delta += (uv.x-1.0)*0.5*velocity;
    gl_Position = center + vec4(delta*frame.scale.xy,0.0,0.0);
    tint = p.color;
    v_view_pos = (frame.view * vec4(p.point.xyz, 1.0)).xyz;
}
#endif

#ifdef ENTRY_fragment
layout(location=0) in vec2 uv;
layout(location=1) in vec4 tint;
layout(location=2) in vec3 v_view_pos;
layout(location=0) out vec4 color;
void main() {
    float r = dot(uv,uv);
    color = vec4(tint.rgb*tint.a*(exp(-24.0*r)+0.14*exp(-4.5*r)),0.0);
}
#endif

#ifdef ENTRY_fragment_alpha_lit
layout(location=0) in vec2 uv;
layout(location=1) in vec4 tint;
layout(location=2) in vec3 v_view_pos;
layout(location=0) out vec4 color;
void main() {
    // Teardrop silhouette tapering toward the trailing edge (uv.x < 0).
    float taper = mix(0.65, 1.0, clamp(uv.x * 0.5 + 0.5, 0.0, 1.0));
    vec2 q = vec2(uv.x, uv.y / taper);
    float r2 = dot(q, q);
    if (r2 >= 1.0) discard;
    float z = sqrt(max(1.0 - r2, 0.0));
    vec3 n = normalize(vec3(q.x, -q.y, z));
    vec3 view_dir = normalize(-v_view_pos);
    float spec_pow = max(frame.light_color_power.w, 1.0);
    float spec_str = frame.light_dir_spec.w;

    vec3 l = normalize(frame.light_dir_spec.xyz);
    vec3 h = normalize(l + view_dir);
    float diff = max(dot(n, l), 0.0);
    float spec = pow(max(dot(n, h), 0.0), spec_pow) * spec_str;
    vec3 lit = tint.rgb * (frame.ambient_pad.xyz + frame.light_color_power.xyz * diff)
             + frame.light_color_power.xyz * spec;

    // Optional second local spotlight / handheld flashlight in view space.
    float inv_range = frame.spot_pos_inv_range.w;
    if (inv_range > 0.0) {
        vec3 to_light = frame.spot_pos_inv_range.xyz - v_view_pos;
        float dist2 = dot(to_light, to_light);
        float dist = sqrt(max(dist2, 1.0e-8));
        float u = dist * inv_range;
        if (u < 1.0) {
            vec3 sl = to_light / dist;
            float u2 = u * u;
            float win = max(1.0 - u2 * u2, 0.0);
            float atten = (win * win) / max(dist2, 0.04);
            float cos_a = dot(-sl, normalize(frame.spot_dir_cos_outer.xyz));
            float cone = (frame.spot_dir_cos_outer.w < -1.5) ? 1.0 : smoothstep(frame.spot_dir_cos_outer.w, max(frame.spot_col_cos_inner.w, frame.spot_dir_cos_outer.w + 1.0e-4), cos_a);
            vec3 srad = frame.spot_col_cos_inner.rgb * (atten * cone);
            float sdiff = max(dot(n, sl), 0.0);
            vec3 sh = normalize(sl + view_dir);
            float sspec = pow(max(dot(n, sh), 0.0), spec_pow) * spec_str;
            lit += tint.rgb * (srad * sdiff) + srad * sspec;
        }
    }

    float alpha = tint.a * (1.0 - smoothstep(0.62, 1.0, r2));
    color = vec4(lit, alpha);
}
#endif
