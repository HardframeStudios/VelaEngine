// Fixed 32x32 stratified meter and solar disc test in one workgroup. Histogram
// weights and sub-bin moments are integers, independent of atomic ordering.
layout(local_size_x=16,local_size_y=16,local_size_z=1) in;
layout(rgba16f,set=1,binding=0) uniform writeonly image2D meter_out;
shared uint weights[64];
shared uint moments[64];
shared uint visible;

void main() {
    uint id = gl_LocalInvocationIndex;
    if (id < 64u) { weights[id] = 0u; moments[id] = 0u; }
    if (id == 0u) { visible = 0u; }
    barrier();
    vec2 cell = vec2(gl_LocalInvocationID.xy);
    if (f.meter.x > 0.0) {
        for (int i=0; i<4; ++i) {
            vec2 uv = (cell*2.0 + vec2(float(i&1),float(i>>1)) + 0.5)/32.0;
            vec2 d = uv*64.0 - 32.0;
            uint weight = uint(1024.0 - 0.5*dot(d,d));
            // 64 quarter-stop bins spanning [-9,7] EV. Accumulate the
            // fractional stop too, so adaptation never steps by a whole bin.
            float v = clamp(4.0*log2(max(luma(source(uv)),0.001953125))+36.0,0.0,64.0);
            uint bin = min(63u,uint(v));
            atomicAdd(weights[bin],weight);
            atomicAdd(moments[bin],weight*uint((v-float(bin))*1024.0+0.5));
        }
    }
    vec2 disk = (cell-7.5)/8.0;
    if (f.sun.z > 0.0 && dot(disk,disk) <= 1.0) {
        vec2 p = f.sun.xy + f.temporal.xy + disk*f.solar.a*f.size.zw;
        if (all(greaterThanEqual(p,vec2(0.0))) && all(lessThan(p,vec2(1.0))) && depth_at(p)==0.0) {
            atomicAdd(visible,1u);
        }
    }
    barrier();
    if (id == 0u) {
        vec3 old = texelFetch(meter_tex,ivec2(0),0).rgb;
        old.x += old.z;
        float gain = 1.0;
        if (f.meter.x > 0.0) {
            // Mean squared odd coordinate = (32^2-1)/3 = 341. Total weight
            // = 1024*(1024-341). Even one full bin's moment fits in u32.
            vec2 bounds = f.percentiles*699392.0;
            float cdf = 0.0;
            float sum = 0.0;
            for (uint j=0u; j<64u; ++j) {
                float mass = float(weights[j]);
                float kept = min(cdf+mass,bounds.y)-max(cdf,bounds.x);
                if (kept > 0.0) {
                    float fraction = float(moments[j]) / (1024.0*mass);
                    sum += kept*(float(j)+fraction);
                }
                cdf += mass;
                if (cdf >= bounds.y) { break; }
            }
            float ev = 0.25*sum/(bounds.y-bounds.x)-9.0;
            gain = clamp(f.meter.x*exp2(-ev),f.meter.y,f.meter.z);
            if (f.rates.w > 1.5) {
                float rate = gain > old.x ? f.rates.x : f.rates.y;
                float adapted = exp2(mix(log2(max(old.x,1e-5)),log2(gain),1.0-exp(-rate*f.clock.y)));
                gain = clamp(adapted,f.meter.y,f.meter.z);
            }
        }
        float visibility = mix(float(visible)/208.0,old.y,max(0.0,f.rates.w-1.0)*exp(-f.rates.z*f.clock.y));
        // Carry the rounding residual across frames. Otherwise a small
        // adaptation step can disappear every frame in the half-float target.
        float rounded = unpackHalf2x16(packHalf2x16(vec2(gain,0.0))).x;
        imageStore(meter_out,ivec2(0),vec4(rounded,visibility,gain-rounded,1.0));
    }
}
