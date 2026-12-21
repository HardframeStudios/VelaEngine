// Screen-space DDA on final opaque depth. Reverse device depth is affine
// along the projected segment, unlike axial distance. Shade only a confirmed
// hit from visibility instead of reading the active attachment or retaining
// a second HDR buffer. The hit itself always uses environment specular.
float ssr_depth(float z) {
    return view_depth_from_ndc(z,frame.ssr_range.x,frame.ssr_range.y,frame.parallel.w > 0.0);
}

vec4 trace_reflection(Surface receiver) {
    float rough = abs(receiver.glow.w);
    if (rough >= frame.ssr.z || frame.ssr.x <= 0.0 || frame.ssr.y <= 0.0) { return vec4(0.0); }
    vec3 incident = frame.parallel.w > 0.0 ? -frame.parallel.xyz : normalize(receiver.p-frame.eye.xyz);
    vec3 ray = reflect(incident,receiver.n);
    float facing = dot(ray,receiver.n);
    if (facing <= 0.001) { return vec4(0.0); }
    vec4 start = frame.clip*vec4(receiver.p,1.0);
    vec4 dir = frame.clip*vec4(ray,0.0);
    float travel = frame.ssr.x;
    // Clip against near (z=w), far (z=0) and the viewport before dividing.
    if (dir.z > dir.w) { travel = min(travel,(start.w-start.z)/(dir.z-dir.w)); }
    if (dir.z < 0.0) { travel = min(travel,-start.z/dir.z); }
    vec2 side = sign(dir.xy*start.w-start.xy*dir.w);
    // Clip to the outermost texel centers, not the exclusive width/height.
    // Shorten travel itself so the final depth and refinement stay on the ray.
    vec2 bound = 1.0-frame.viewport.zw;
    vec2 rate = dir.xy*side-dir.w*bound;
    vec2 room = start.w*bound-start.xy*side;
    if (rate.x > 0.0) { travel = min(travel,room.x/rate.x); }
    if (rate.y > 0.0) { travel = min(travel,room.y/rate.y); }
    vec4 finish = start+dir*travel;
    if (travel <= 0.0 || finish.w <= 0.0 || start.w <= 0.0) { return vec4(0.0); }
    vec3 origin = vec3(receiver.pixel,start.z/start.w);
    vec3 end_ndc = finish.xyz/finish.w;
    vec2 end_pixel = (end_ndc.xy*vec2(0.5,-0.5)+0.5)*frame.viewport.xy;
    vec3 delta = vec3(clamp(end_pixel,vec2(0.5),frame.viewport.xy-0.5),end_ndc.z)-origin;
    float span = max(abs(delta.x),abs(delta.y));
    if (span < 2.0) { return vec4(0.0); }
    int steps = int(min(ceil(span),frame.ssr_range.z));
    float previous = 0.0;
    for (int k=1; k<=steps; ++k) {
        float t = float(k)/float(steps);
        vec3 point = origin+delta*t;
        float depth = texelFetch(vis_depth_tex,ivec2(point.xy),0).r;
        if (depth <= 0.0 || point.z >= depth || t*span < 1.5) {
            previous = t;
            continue;
        }
        // Refine the first front-to-back crossing. Never march through an
        // unrelated foreground occluder if its thickness test fails.
        for (int j=0; j<5 && (t-previous)*span > 1.0; ++j) {
            float mid = (previous+t)*0.5;
            vec3 q = origin+delta*mid;
            float z = texelFetch(vis_depth_tex,ivec2(q.xy),0).r;
            if (z > q.z) { t = mid; point = q; depth = z; } else { previous = mid; }
        }
        // The slab cannot be thinner than the depth the ray covers in one refined step.
        float slab = frame.ssr.y+abs(ssr_depth(point.z)-ssr_depth(origin.z+delta.z*previous));
        float gap = ssr_depth(point.z)-ssr_depth(depth);
        if (gap > slab || t*span < 1.5) { break; }
        ivec2 pixel = ivec2(point.xy);
        uvec4 vis = texelFetch(vis_tex,pixel,0);
        if (vis.x == 0u || dot(unpack_oct_normal(vis.y),ray) >= -0.01) { break; }
        vec2 uv = point.xy*frame.viewport.zw;
        vec2 edge = min(uv,1.0-uv);
        float weight = frame.ssr.w*smoothstep(0.0,0.06,min(edge.x,edge.y));
        weight *= 1.0-smoothstep(frame.ssr.z*0.35,frame.ssr.z,rough);
        float distance = travel*t*start.w/mix(finish.w,start.w,t);
        weight *= 1.0-smoothstep(0.65,1.0,distance/frame.ssr.x);
        weight *= 1.0-smoothstep(0.5,1.0,gap/slab);
        if (weight > 0.0) {
            return vec4(point.xy,0.0,weight);
        }
        break;
    }
    return vec4(0.0);
}

#ifdef ENTRY_vis_resolve_fs
// Share one physical lighting kernel between both evaluations. This keeps
// the bulky shadow and clustered light loops out of the ray march.
Lighting shade_reflection(Surface receiver) {
    vec4 hit = vec4(0.0);
    if (frame.ssr.w > 0.0) { hit = trace_reflection(receiver); }
    Lighting result;
    vec4 reflection = vec4(0.0);
    int count = hit.w > 0.0 ? 2 : 1;
    for (int i=0; i<count; ++i) {
        Surface surface = receiver;
        if (i+1 < count) {
            ivec2 px = ivec2(hit.xy);
            surface = visible_surface(px,vec2(px)+0.5,texelFetch(vis_tex,px,0));
        }
        result = shade(surface,reflection);
        reflection = vec4(surface.glow.rgb+result.direct+result.indirect,hit.w);
    }
    return result;
}

#endif
