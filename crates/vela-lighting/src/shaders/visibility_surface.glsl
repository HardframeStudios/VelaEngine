#ifdef VELA_TINT_TARGET
layout(set = 3, binding = 1) uniform texture2D tint_tex;
#endif
#ifdef VELA_APP_SURFACE
VELA_APP_SURFACE_SOURCE
#endif
// `pixel` is the centre of `px`. The raster position passed as is keeps the
// compiler from converting it to integers and back.
Surface visible_surface(ivec2 px, vec2 pixel, uvec4 vis) {
    vec2 screen_uv = pixel*frame.viewport.zw;
    uint row = (vis.x & 0x7FFFFFFFu) - 1u;
    Instance inst = instances[row];
#ifdef VELA_TINT_TARGET
    inst.base.rgb *= texelFetch(tint_tex, px, 0).rgb;
#endif
    vec3 n = unpack_oct_normal(vis.y);
    float z_ndc = texelFetch(vis_depth_tex, px, 0).r;
    vec2 ndc = vec2(screen_uv.x * 2.0 - 1.0, 1.0 - screen_uv.y * 2.0);
    vec4 h = frame.inv_clip_rel * vec4(ndc.x, ndc.y, z_ndc, 1.0);
    vec3 world_p = frame.eye.xyz + h.xyz * (1.0 / h.w);

    // The prepass oriented n against the rasterized face. Preserve it even
    // where a smooth silhouette normal points slightly away from the eye.
    vec3 rel = world_p - vec3(inst.a.w, inst.b.w, inst.c.w);
    vec3 x = cross(inst.b.xyz, inst.c.xyz);
    vec3 y = cross(inst.c.xyz, inst.a.xyz);
    vec3 z = cross(inst.a.xyz, inst.b.xyz);
    vec3 object_p = (rel.x * x + rel.y * y + rel.z * z) / dot(inst.a.xyz, x);
    uint environment = instance_environment(inst.glow.w);
    inst.glow.w = instance_roughness(inst.glow.w);
    float ao = 1.0;
    vec3 ng = vec3(0.0);
#ifdef VELA_MATERIALS
    uvec4 packed = texelFetch(surface_tex, px, 0);
    // Undo the prepass packing for receiver-plane shadow bias only.
    uint face = ((packed.x >> 16u) & 0xff00u) | ((vis.y & 15u) << 24u) | ((vis.y & 0xf0000u) << 12u);
    ng = unpack_oct_normal(face);
    vec3 orm = unpackUnorm4x8(packed.x).rgb;
#ifdef VELA_BAKED_PACKED
    vec3 tint = vec3(uvec3(packed.y, packed.y >> 11u, packed.y >> 22u) & uvec3(2047u, 2047u, 1023u))
        * vec3(1.0 / 2047.0, 1.0 / 2047.0, 1.0 / 1023.0);
    inst.base.rgb *= tint * tint;
#else
    vec2 be = unpackHalf2x16(packed.z);
    inst.base.rgb *= vec3(unpackHalf2x16(packed.y), be.x);
#endif
    if (inst.base.w >= 0.0) { inst.base.w *= orm.b; }
#ifdef VELA_BAKED_PACKED
    inst.glow *= vec4(unpack_rgb9e5(packed.z), orm.g);
#else
    inst.glow *= vec4(be.y, unpackHalf2x16(packed.w), orm.g);
#endif
    ao = orm.r;
#endif
#ifdef VELA_APP_SURFACE
    // The codes of `SurfaceDetail::App` begin at -16. The function sees an ordinary surface.
    float app = -16.0 - inst.base.w;
    if (app >= 0.0) { inst.base.w = 0.0; }
    Surface s =
#else
    return
#endif
    Surface(object_p,world_p,n,ng,true,inst.base,inst.glow,pixel,ao,false,environment
#ifdef VELA_BAKED
        , baked_light(px, row, max(dot(frame.view_z_row, vec4(world_p, 1.0)), 0.001))
#endif
    );
#ifdef VELA_APP_SURFACE
    if (app >= 0.0) { s = app_surface(s, uint(app)); }
    return s;
#endif
}
