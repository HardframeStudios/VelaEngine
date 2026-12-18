#version 450
// Procedural lit sphere over a glossy grid floor: linear HDR radiance and
// reverse-Z depth (a float color target; vela-post samples depth_tex as float).
layout(std140, set = 0, binding = 0) uniform Frame {
    mat4 camera;    // camera-to-world
    vec4 time;      // seconds, jitter uv x/y, tan(vertical fov / 2)
    vec4 viewport;  // physical width, height, near, far
} f;
const vec3 LIGHT = vec3(0.4964, 0.7672, 0.4062);
float hit_sphere(vec3 ro, vec3 rd, vec3 c, float r) {
    vec3 oc = ro - c;
    float b = dot(oc, rd), h = b * b - dot(oc, oc) + r * r;
    return h > 0.0 ? -b - sqrt(h) : -1.0;
}
float reverse_depth(float d) {
    float n = f.viewport.z, far = f.viewport.w;
    return clamp(n * (far - d) / ((far - n) * max(d, 0.0001)), 0.0, 1.0);
}
#ifdef ENTRY_scene_vs
void main() {
    vec2 p = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
#endif
#ifdef ENTRY_scene_fs
layout(location = 0) out vec4 out_color;
layout(location = 1) out float out_depth;
void main() {
    vec2 uv = gl_FragCoord.xy / f.viewport.xy - f.time.yz;
    vec2 ndc = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    float aspect = f.viewport.x / f.viewport.y;
    vec3 cam = normalize(vec3(ndc.x * aspect * f.time.w, ndc.y * f.time.w, -1.0));
    vec3 rd = normalize(f.camera[0].xyz * cam.x + f.camera[1].xyz * cam.y + f.camera[2].xyz * cam.z);
    vec3 ro = f.camera[3].xyz, center = vec3(0.0, 0.72 + 0.1 * sin(f.time.x * 1.7), 0.0);
    float forward = max(dot(rd, -f.camera[2].xyz), 0.0001);
    float ts = hit_sphere(ro, rd, center, 0.62);
    float tf = rd.y < -0.0001 ? -ro.y / rd.y : 1e9;
    vec3 col = mix(vec3(0.012, 0.024, 0.055), vec3(0.002, 0.005, 0.015), clamp(rd.y, 0.0, 1.0));
    float depth = 0.0;
    if (ts > 0.0 && ts < tf) {
        vec3 p = ro + rd * ts, n = normalize(p - center);
        vec3 base = mix(vec3(0.04, 0.34, 0.95), vec3(1.0, 0.32, 0.08), 0.5 + 0.5 * sin(p.y * 5.0 + f.time.x * 1.8));
        float ndl = max(dot(n, LIGHT), 0.0);
        float spec = pow(max(dot(n, normalize(LIGHT - rd)), 0.0), 64.0);
        float rim = pow(1.0 - max(dot(n, -rd), 0.0), 3.0);
        col = base * (vec3(0.08, 0.16, 0.32) + vec3(1.0, 0.92, 0.82) * 3.5 * ndl) * (0.7 + 0.3 * rim);
        col += vec3(1.0, 0.86, 0.66) * spec * 5.0 + vec3(0.2, 0.55, 1.0) * rim * 1.4;
        col += base * 0.3 * (0.5 + 0.5 * sin(f.time.x * 2.0 - p.y * 6.0));
        depth = reverse_depth(ts * forward);
    } else if (tf < 1e8) {
        vec3 p = ro + rd * tf;
        vec2 cell = abs(fract(p.xz * 0.5) - 0.5);
        float grid = smoothstep(0.47, 0.5, max(cell.x, cell.y));
        float shade = 0.3 + 0.7 * smoothstep(0.15, 1.5, length(p.xz - center.xz));
        col = vec3(0.012, 0.018, 0.032) * shade + vec3(0.02, 0.08, 0.12) * grid;
        col += vec3(1.0, 0.34, 0.12) * exp(-0.75 * dot(p.xz, p.xz)) * 0.7 * shade;
        col = mix(col, vec3(0.004, 0.008, 0.02), smoothstep(8.0, 24.0, tf));
        depth = reverse_depth(tf * forward);
    }
    out_color = vec4(col, 1.0);
    out_depth = depth;
}
#endif
