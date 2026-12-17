#ifdef VELA_COLORED_SHADOWS
// Straight-through directional visibility. In this basis the positive Z
// axis points to the source. Clip the chord for receivers inside the lens.
vec3 lens_shadow(vec3 p) {
    vec3 beam = vec3(1.0);
    for (uint i = 0u; i < min(frame.lens_count.x,16u); ++i) {
        mat4 m = frame.casters[i];
        vec4 q = vec4(p,1.0);
        vec2 xy = vec2(dot(m[0],q),dot(m[1],q));
        float r2 = dot(xy,xy);
        if (r2 >= 1.0) { continue; }
        float h = sqrt(1.0-r2);
        float path = clamp(h-dot(m[2],q),0.0,2.0*h);
        if (path > 0.0) {
            vec3 t = m[3].w * exp(-path*m[3].xyz);
            beam *= mix(vec3(1.0),t,smoothstep(0.0,0.08,path));
        }
    }
    return beam;
}
#endif
