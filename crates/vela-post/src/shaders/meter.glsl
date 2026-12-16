// One 256-lane workgroup, independent of scene resolution. Combine metering
// and disc visibility so neither requires CPU readback or a full-frame mip chain.
layout(local_size_x=16,local_size_y=16,local_size_z=1) in;
layout(rgba16f,set=1,binding=0) uniform writeonly image2D meter_out;
shared vec3 partials[256];
void main() {
    uint id = gl_LocalInvocationIndex;
    vec2 cell = vec2(gl_LocalInvocationID.xy);
    vec3 accum = vec3(0.0);
    if (f.meter.x > 0.0) {
        for (int i=0; i<4; ++i) {
            vec2 uv = (cell*2.0 + vec2(float(i&1),float(i>>1)) + 0.5)/32.0;
            vec2 d = uv - 0.5;
            float weight = 1.0 - 1.75*dot(d,d);
            float value = log2(clamp(luma(source(uv)),0.002,256.0));
            accum.xy += vec2(value,1.0)*weight;
        }
    }
    vec2 disk = (cell-7.5)/8.0;
    if (f.sun.z > 0.0 && dot(disk,disk) <= 1.0) {
        vec2 p = f.sun.xy + f.temporal.xy + disk*f.solar.a*f.size.zw;
        if (all(greaterThanEqual(p,vec2(0.0))) && all(lessThan(p,vec2(1.0))) && depth_at(p)==0.0) {
            accum.z = 1.0/208.0; // 208 of the 16x16 cell centers inside the disc
        }
    }
    partials[id] = accum;
    barrier();
    for (uint step_size=128u; step_size>0u; step_size>>=1u) {
        if (id<step_size) { partials[id] += partials[id+step_size]; }
        barrier();
    }
    if (id == 0u) {
        vec3 total = partials[0];
        vec2 old = texelFetch(meter_tex,ivec2(0),0).rg;
        float gain = 1.0;
        if (f.meter.x > 0.0) {
            gain = clamp(f.meter.x*exp2(-total.x/max(total.y,1.0)),f.meter.y,f.meter.z);
            if (f.clock.w > 0.0) {
                float rate = gain > old.x ? f.rates.x : f.rates.y;
                gain = exp2(mix(log2(max(old.x,1e-5)),log2(gain),1.0-exp(-rate*f.clock.y)));
            }
        }
        float visibility = mix(total.z,old.y,f.clock.w*exp(-f.rates.z*f.clock.y));
        imageStore(meter_out,ivec2(0),vec4(gain,visibility,0.0,1.0));
    }
}
