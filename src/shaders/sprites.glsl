#version 450
layout(std140,set=0,binding=0) uniform Frame {
    mat4 clip;
    vec4 scale;
    vec4 light_dir_spec;    // xyz = normalized view-space light dir, w = specular strength
    vec4 light_color_power; // xyz = direct light color, w = Blinn-Phong specular power
    vec4 ambient_pad;       // xyz = ambient fill color, w = unused
} frame;

#ifdef ENTRY_vertex
struct Sprite {vec4 point; vec4 motion; vec4 color;};
layout(std430,set=0,binding=1) readonly buffer Sprites { Sprite sprites[]; };
layout(location=0) out vec2 uv;
layout(location=1) out vec4 tint;
void main() {
    Sprite p = sprites[gl_InstanceIndex];
    uint index = uint(gl_VertexIndex);
    uint corner = index < 3u ? index : 5u-index;
    uv = vec2(float(corner&1u),float(corner>>1u))*2.0-1.0;
    if(index>=3u) uv = -uv;
    vec4 center = frame.clip*vec4(p.point.xyz,1.0);
    vec4 trail = frame.clip*vec4(p.motion.xyz*p.motion.w,0.0);
    vec2 velocity = (trail.xy - center.xy*trail.w/max(center.w,0.0001))/frame.scale.xy;
    float len = length(velocity);
    vec2 axis = len > 0.00001 ? velocity/max(len,0.00001) : vec2(1,0);
    vec2 delta = p.point.w*(uv.x*axis + uv.y*vec2(-axis.y,axis.x));
    delta += (uv.x-1.0)*0.5*velocity;
    gl_Position = center + vec4(delta*frame.scale.xy,0.0,0.0);
    tint = p.color;
}
#endif

#ifdef ENTRY_fragment
layout(location=0) in vec2 uv;
layout(location=1) in vec4 tint;
layout(location=0) out vec4 color;
void main() {
    float r = dot(uv,uv);
    color = vec4(tint.rgb*tint.a*(exp(-24.0*r)+0.14*exp(-4.5*r)),0.0);
}
#endif

#ifdef ENTRY_fragment_alpha_lit
layout(location=0) in vec2 uv;
layout(location=1) in vec4 tint;
layout(location=0) out vec4 color;
void main() {
    // Teardrop silhouette tapering toward the trailing edge (uv.x < 0).
    float taper = mix(0.65, 1.0, clamp(uv.x * 0.5 + 0.5, 0.0, 1.0));
    vec2 q = vec2(uv.x, uv.y / taper);
    float r2 = dot(q, q);
    if (r2 >= 1.0) discard;
    float z = sqrt(max(1.0 - r2, 0.0));
    vec3 n = normalize(vec3(q.x, -q.y, z));
    vec3 l = normalize(frame.light_dir_spec.xyz);
    vec3 h = normalize(l + vec3(0.0, 0.0, 1.0));
    float diff = max(dot(n, l), 0.0);
    float spec = pow(max(dot(n, h), 0.0), max(frame.light_color_power.w, 1.0)) * frame.light_dir_spec.w;
    float alpha = tint.a * (1.0 - smoothstep(0.62, 1.0, r2));
    vec3 lit = tint.rgb * (frame.ambient_pad.xyz + frame.light_color_power.xyz * diff)
             + frame.light_color_power.xyz * spec;
    color = vec4(lit, alpha);
}
#endif
