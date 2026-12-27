// Image-based light. A scene holds up to ENVIRONMENTS probes of one size and format, and every
// object names one of them. A probe that is not there leaves the light to the hemisphere.
#ifdef VELA_IBL
#define ENVIRONMENTS 16
struct Probe {
    vec4 sh[9];  // the polynomials of `vela_ibl::basis`, in their order
    vec4 params; // sin(yaw), cos(yaw), intensity, max mip
};
layout(set = 0, binding = 18) uniform textureCubeArray environment_cube;
layout(std140, set = 0, binding = 19) uniform Environments {
    Probe probes[ENVIRONMENTS];
};
bool environment_installed(uint id) {
    // The sine and cosine of a real angle are never both zero.
    // Both sides of `&&` are read and this module has no bounds checks, so the index stays inside.
    vec4 params = probes[min(id, uint(ENVIRONMENTS) - 1u)].params;
    return id < uint(ENVIRONMENTS) && (params.x != 0.0 || params.y != 0.0);
}
vec3 environment_direction(uint id, vec3 d) {
    vec2 yaw = probes[id].params.xy;
    return vec3(d.x * yaw.y - d.z * yaw.x, d.y, dot(d.xz, yaw));
}
// Irradiance over pi around `n`.
vec3 environment_diffuse(uint id, vec3 n) {
    vec3 d = environment_direction(id, n);
    vec3 sum = probes[id].sh[0].rgb + probes[id].sh[1].rgb*d.x + probes[id].sh[2].rgb*d.y + probes[id].sh[3].rgb*d.z
        + probes[id].sh[4].rgb*d.x*d.y + probes[id].sh[5].rgb*d.y*d.z + probes[id].sh[6].rgb*d.z*d.x
        + probes[id].sh[7].rgb*(d.x*d.x-d.y*d.y) + probes[id].sh[8].rgb*(3.0*d.z*d.z-1.0);
    return max(sum, vec3(0.0)) * probes[id].params.z;
}
vec3 environment_specular(uint id, vec3 r, float rough) {
    vec4 at = vec4(environment_direction(id, r), float(id));
    return textureLod(samplerCubeArray(environment_cube, linear_sampler), at, rough * probes[id].params.w).rgb
        * probes[id].params.z;
}
#endif
