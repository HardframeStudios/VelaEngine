// Whole meshes of the forward pass: every surface without a prepass, or what is transparent.
#ifdef ENTRY_vertex
layout(location = 0) in vec3 in_p;
layout(location = 1) in vec3 in_n;
layout(location = 2) in uint in_row;
layout(location = 0) out vec3 v_p;
layout(location = 1) out vec3 v_n;
layout(location = 2) flat out vec4 v_base;
layout(location = 3) flat out vec4 v_glow;
layout(location = 4) out vec3 v_object_p;
layout(location = 5) flat out uint v_lod;

void main() {
#ifdef VELA_VERTEX_COLORS
    v_tint = vertex_tint(uint(gl_VertexIndex));
#endif
#ifdef VELA_MATERIALS
    v_map = map_ids[instance_row(in_row)];
    v_uv = vec2(0.0);
    if (v_map != 0u) { v_uv = uvs[gl_VertexIndex]; }
#endif
    Instance inst = instances[instance_row(in_row)];
    vec4 p4 = vec4(in_p, 1.0);
    vec3 world = vec3(dot(inst.a, p4), dot(inst.b, p4), dot(inst.c, p4));
    vec3 x = cross(inst.b.xyz, inst.c.xyz);
    vec3 y = cross(inst.c.xyz, inst.a.xyz);
    vec3 z = cross(inst.a.xyz, inst.b.xyz);
    vec3 n = normalize(vec3(dot(x, in_n), dot(y, in_n), dot(z, in_n))) * sign(dot(x, inst.a.xyz));
    vec4 base = (frame.flags.z == DEBUG_GEOMETRY_CLUSTERS) ? vec4(1.0, 0.0, 0.0, 0.0) : inst.base;
    gl_Position = frame.clip * vec4(world, 1.0);
    v_p = world;
    v_n = n;
    v_base = base;
    v_glow = inst.glow;
    v_object_p = p4.xyz;
    v_lod = lod_code(in_row, 0u);
#ifdef VELA_BAKED
    v_baked_row = instance_row(in_row);
    v_baked = baked_vertex(v_baked_row, uint(gl_VertexIndex));
#endif
}
#endif
