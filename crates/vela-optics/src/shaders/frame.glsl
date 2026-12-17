layout(std140,set=0,binding=0) uniform Frame {
    mat4 clip;
    mat4 unproject;
    vec4 sun;       // towards source, environment gain (zero: hemisphere)
    vec4 energy;
    vec4 sky;
    vec4 ground;
    vec4 config;    // reciprocal dimensions, probe distance, receiver height
} frame;
vec3 position_at(vec2 uv,float depth) {
    vec4 p = frame.unproject * vec4(uv*vec2(2.0,-2.0)+vec2(-1.0,1.0),depth,1.0);
    return p.xyz/p.w;
}
