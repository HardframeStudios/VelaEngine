// Stage 3 — HDR Rgba16Float ACES tonemap resolve & full-screen diagnostic visualizers.

import package::common::tonemap;

const DEBUG_GTAO: u32 = 5u;
const DEBUG_BENT_NORMALS: u32 = 6u;
const DEBUG_CONTACT_SHADOWS: u32 = 7u;

struct ResolveUniform {
    exposure: f32,
    debug_view: u32,
    stage_mask: u32,
    pad: u32,
}

@group(0) @binding(0) var<uniform> r: ResolveUniform;
@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var gtao_tex: texture_2d<f32>;
@group(0) @binding(3) var contact_tex: texture_2d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;

struct ResolveOut {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
}

@vertex fn resolve_vs(@builtin(vertex_index) vid: u32) -> ResolveOut {
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32((vid >> 1u) & 1u) * 4 - 1);
    let uv = vec2f(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return ResolveOut(vec4f(x, y, 0.0, 1.0), uv);
}

@fragment fn resolve_fs(i: ResolveOut) -> @location(0) vec4f {
    if r.debug_view == DEBUG_GTAO {
        let ao = textureSampleLevel(gtao_tex, linear_sampler, i.uv, 0.0).a;
        return vec4f(vec3f(ao), 1.0);
    }
    if r.debug_view == DEBUG_BENT_NORMALS {
        let bn = textureSampleLevel(gtao_tex, linear_sampler, i.uv, 0.0).rgb;
        return vec4f(bn, 1.0);
    }
    if r.debug_view == DEBUG_CONTACT_SHADOWS {
        let cs = textureSampleLevel(contact_tex, linear_sampler, i.uv, 0.0).r;
        return vec4f(vec3f(cs), 1.0);
    }
    let hdr = textureSampleLevel(hdr_tex, linear_sampler, i.uv, 0.0).rgb;
    return vec4f(tonemap(hdr * r.exposure), 1.0);
}
