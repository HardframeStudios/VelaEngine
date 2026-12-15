//! Dual GLSL (`#version 450`) and TSL (`NodeMaterial`) animated PBR surface shaders
//! compiling through Vela's shared [`scene_contract`], plus a TSL full-screen visual diff pass.

use std::{
    f32::consts::{PI, TAU},
    time::Instant,
};
use vela::{
    gpu::wgpu as w,
    shader::{
        CompiledShader, FAST_PIPELINE_OPTIONS, MaterialContext, NodeMaterial, ShaderContract,
        ShaderError, StageMask, VertexContext, bind_group_layout_from_contract, compile_glsl_str,
        create_shader_module, scene_contract,
        tsl::{self, TslType},
        tsl_ops::{
            Float, Vec3Node, f32_from_u32, float, i32_from_u32, int, ivec2, select, u32_from_f32,
            uint, vec3, vec3_splat, vec4, vec4_xyz,
        },
    },
};

/// Number of static architectural meshes placed at instance rows `0..STATIC_MESH_COUNT`.
/// Rows `>= STATIC_MESH_COUNT` are animated hero sculptures with wave displacement & iridescence.
pub const STATIC_MESH_COUNT: u32 = 8;

/// Shared Vela lighting helpers (`tonemap`, `env_brdf_approx`) included by [`CUSTOM_GLSL_SHADER`].
pub const LIGHTING_GLSL: &str = include_str!("../../src/shaders/lighting.glsl");

/// Custom animated procedural surface shader authored in GLSL `#version 450` targeting
/// Vela's canonical [`scene_contract`] (`depth`, `vertex`, `fragment`).
pub const CUSTOM_GLSL_SHADER: &str = r#"#version 450

#include "lighting.glsl"

layout(std140, set = 0, binding = 0) uniform Frame {
    mat4 clip;
    mat4 shadow;
    vec4 eye;
    vec4 parallel;
    vec4 sun;
    vec4 radiance;
    vec4 sky;
    vec4 ground;
} frame;

layout(set = 0, binding = 1) uniform texture2D shadow_map;
layout(set = 0, binding = 2) uniform samplerShadow shadow_sampler;

struct Instance {
    vec4 a;
    vec4 b;
    vec4 c;
    vec4 base;
    vec4 glow;
};

layout(std430, set = 0, binding = 3) readonly buffer InstancesBuf {
    Instance instances[];
};

vec3 world_pos(vec3 local_p, Instance inst) {
    vec4 p = vec4(local_p, 1.0);
    return vec3(dot(inst.a, p), dot(inst.b, p), dot(inst.c, p));
}

vec3 displace_local(vec3 p, vec3 n, uint row, float time) {
    float phase = float(row) * 0.85;
    float w1 = sin(p.x * 5.0 + time * 2.4 + phase) * cos(p.z * 5.0 - time * 1.9);
    float w2 = sin(p.y * 6.5 - time * 3.1 + phase * 0.5);
    float amp = w1 * 0.042 + w2 * 0.024;
    return (row >= 8u) ? (p + n * amp) : p;
}

#ifdef ENTRY_depth
layout(location = 0) in vec3 i_p;
layout(location = 1) in vec3 i_n;
layout(location = 2) in uint i_row;

void main() {
    uint row = i_row & 0x03ffffffu;
    Instance inst = instances[row];
    vec3 local_p = displace_local(i_p, i_n, row, frame.eye.w);
    gl_Position = frame.shadow * vec4(world_pos(local_p, inst), 1.0);
}
#endif

#ifdef ENTRY_vertex
layout(location = 0) in vec3 i_p;
layout(location = 1) in vec3 i_n;
layout(location = 2) in uint i_row;

layout(location = 0) out vec3 v_p;
layout(location = 1) out vec3 v_n;
layout(location = 2) flat out vec4 v_base;
layout(location = 3) flat out vec4 v_glow;
layout(location = 4) flat out uint v_draw;
layout(location = 5) out vec3 v_local_p;

void main() {
    uint row = i_row & 0x03ffffffu;
    Instance inst = instances[row];
    vec3 local_p = displace_local(i_p, i_n, row, frame.eye.w);
    vec3 p = world_pos(local_p, inst);
    vec3 x = cross(inst.b.xyz, inst.c.xyz);
    vec3 y = cross(inst.c.xyz, inst.a.xyz);
    vec3 z = cross(inst.a.xyz, inst.b.xyz);
    vec3 n = normalize(vec3(dot(x, i_n), dot(y, i_n), dot(z, i_n))) * sign(dot(x, inst.a.xyz));
    gl_Position = frame.clip * vec4(p, 1.0);
    v_p = p;
    v_n = n;
    v_base = inst.base;
    v_glow = inst.glow;
    v_draw = i_row;
    v_local_p = local_p;
}
#endif

#ifdef ENTRY_fragment
layout(location = 0) in vec3 v_p;
layout(location = 1) in vec3 v_n;
layout(location = 2) flat in vec4 v_base;
layout(location = 3) flat in vec4 v_glow;
layout(location = 4) flat in uint v_draw;
layout(location = 5) in vec3 v_local_p;

layout(location = 0) out vec4 o_color;

float visibility(vec3 p, vec3 n, float nl) {
    if (frame.radiance.w == 0.0) {
        return 1.0;
    }
    vec3 l = frame.sun.xyz;
    vec3 perp = n - l * dot(n, l);
    float perp_len = length(perp);
    vec3 n_perp = (perp_len > 1e-4) ? (perp / max(perp_len, 1e-5)) : n;
    vec4 q0 = frame.shadow * vec4(p, 1.0);
    float texel_world = frame.sky.w * max(abs(q0.w), 1e-5);
    float offset = max(0.0002, texel_world * 1.35) * sqrt(max(1.0 - nl * nl, 0.0));
    vec4 q = frame.shadow * vec4(p + n_perp * offset, 1.0);
    vec3 ndc = q.xyz / q.w;
    if (any(greaterThan(abs(ndc.xy), vec2(1.0))) || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }
    vec2 uv = ndc.xy * vec2(0.5, -0.5) + 0.5;
    return texture(
        sampler2DShadow(shadow_map, shadow_sampler),
        vec3(uv, min(ndc.z + frame.sun.w * 0.5, 1.0))
    );
}

void main() {
    uint split = (v_draw >> 26u) & 31u;
    if (split != 0u) {
        vec2 px = gl_FragCoord.xy + vec2(5.588238 * float(v_draw & 255u));
        float rank = fract(52.9829189 * fract(0.06711056 * px.x + 0.00583715 * px.y));
        if ((rank * 32.0 < float(split)) != ((v_draw >> 31u) != 0u)) {
            discard;
        }
    }

    vec3 v = normalize((frame.parallel.w > 0.0) ? frame.parallel.xyz : (frame.eye.xyz - v_p));
    vec3 front = normalize(v_n);
    vec3 raw_ng = cross(dFdx(v_p), dFdy(v_p));
    vec3 ng = (dot(raw_ng, v) < 0.0) ? -raw_ng : raw_ng;
    bool flip = (dot(ng, ng) > 1e-20) ? (dot(front, ng) < 0.0) : (dot(front, v) < 0.0);
    vec3 n = flip ? -front : front;

    uint row = v_draw & 0x03ffffffu;
    bool is_hero = row >= 8u;
    float time = frame.eye.w;

    float ndotv = clamp(dot(n, v), 0.0, 1.0);
    float f1 = 1.0 - ndotv;
    float fresnel = f1 * f1 * f1;
    float wave = sin(v_local_p.y * 6.0 + v_local_p.x * 3.5 - time * 2.2) * 0.5 + 0.5;
    float phase = (fresnel * 2.8 + wave * 0.75 + time * 0.28) * 6.2831855;
    vec3 irid = vec3(
        cos(phase) * 0.5 + 0.5,
        cos(phase + 2.094395) * 0.5 + 0.5,
        cos(phase + 4.18879) * 0.5 + 0.5
    );

    float gx = abs(cos(v_p.x * 3.1415927));
    float gz = abs(cos(v_p.z * 3.1415927));
    float grid_raw = smoothstep(0.985, 0.998, max(gx, gz));
    float radial = sqrt(v_p.x * v_p.x + v_p.z * v_p.z);
    float fade = 1.0 - smoothstep(6.0, 13.0, radial);
    float grid_floor = (n.y > 0.7) ? (grid_raw * fade) : 0.0;

    float irid_mix = clamp(fresnel * 0.72 + wave * 0.14, 0.0, 0.85);
    vec3 hero_color = mix(v_base.rgb, irid, irid_mix);
    vec3 stage_color = mix(v_base.rgb, vec3(0.18, 0.34, 0.52), grid_floor);
    vec3 base_rgb = is_hero ? hero_color : stage_color;

    float base_rough = abs(v_glow.w);
    float hero_rough = clamp(base_rough + (wave - 0.5) * 0.18 - fresnel * 0.08, 0.08, 0.85);
    float stage_rough = clamp(base_rough - grid_floor * 0.30, 0.15, 0.95);
    float rough = clamp(is_hero ? hero_rough : stage_rough, 0.08, 1.0);

    float hero_metal = clamp(v_base.w + fresnel * 0.25, 0.0, 1.0);
    float metal = clamp(is_hero ? hero_metal : v_base.w, 0.0, 1.0);

    float pulse = sin(v_local_p.y * 5.0 - time * 3.0) * 0.5 + 0.5;
    vec3 hero_emissive = v_glow.rgb + irid * (fresnel * (pulse * 0.45 + 0.35));
    vec3 stage_emissive = v_glow.rgb + vec3(0.05, 0.16, 0.28) * grid_floor;
    vec3 emissive = is_hero ? hero_emissive : stage_emissive;

    vec3 l = frame.sun.xyz;
    vec3 h = normalize(v + l);
    float nl = max(dot(n, l), 0.0);
    float nv = max(dot(n, v), 0.001);
    float nh = max(dot(n, h), 0.0);
    float a2 = rough * rough * rough * rough;
    float denom = nh * nh * (a2 - 1.0) + 1.0;
    float d = a2 / (3.1415927 * denom * denom);
    float smith = 0.5 / max(
        nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2),
        0.00001
    );
    vec3 f0 = mix(vec3(0.04), base_rgb, metal);
    vec3 f = mix(f0, vec3(1.0), pow(1.0 - clamp(dot(v, h), 0.0, 1.0), 5.0));
    vec3 albedo = base_rgb * (1.0 - metal);
    vec3 diffuse = albedo * (vec3(1.0) - f);
    vec3 direct = (diffuse / 3.1415927 + f * (d * smith)) * frame.radiance.rgb * (nl * visibility(v_p, n, nl));
    vec2 ab = env_brdf_approx(nv, rough);
    vec3 f_env = clamp(f0 * ab.x + vec3(ab.y), vec3(0.0), vec3(1.0));
    vec3 r_dir = reflect(-v, n);
    vec3 hemi_diff = mix(frame.ground.rgb, frame.sky.rgb, n.y * 0.5 + 0.5);
    vec3 hemi_spec = mix(frame.ground.rgb, frame.sky.rgb, r_dir.y * 0.5 + 0.5);
    vec3 ambient = hemi_diff * albedo * (vec3(1.0) - f_env) + hemi_spec * f_env;
    o_color = vec4(tonemap(emissive + ambient + direct), 1.0);
}
#endif
"#;

/// Shared Fresnel, wave, and thin-film iridescence factors deduplicated across TSL hooks by CSE.
pub fn surface_factors(ctx: MaterialContext) -> (Float, Float, Vec3Node) {
    let ndotv = ctx
        .normal_world
        .dot(ctx.view_dir)
        .clamp(float(0.0), float(1.0));
    let f1 = float(1.0) - ndotv;
    let fresnel = f1 * f1 * f1;
    let wave = (ctx.position_local.y() * 6.0 + ctx.position_local.x() * 3.5 - ctx.time * 2.2).sin()
        * 0.5
        + 0.5;
    let phase = (fresnel * 2.8 + wave * 0.75 + ctx.time * 0.28) * TAU;
    let irid = vec3(
        phase.cos() * 0.5 + 0.5,
        (phase + 2.094_395).cos() * 0.5 + 0.5,
        (phase + 4.188_79).cos() * 0.5 + 0.5,
    );
    (fresnel, wave, irid)
}

/// Architectural 1 m studio floor grid factor deduplicated across TSL hooks by CSE.
pub fn floor_grid_factor(ctx: MaterialContext) -> Float {
    let gx = (ctx.position_world.x() * PI).cos().abs();
    let gz = (ctx.position_world.z() * PI).cos().abs();
    let grid_raw = gx.max(gz).smoothstep(float(0.985), float(0.998));
    let radial = (ctx.position_world.x() * ctx.position_world.x()
        + ctx.position_world.z() * ctx.position_world.z())
    .sqrt();
    let fade = float(1.0) - radial.smoothstep(float(6.0), float(13.0));
    select(
        ctx.normal_world.y().gt(float(0.7)),
        grid_raw * fade,
        float(0.0),
    )
}

/// Build the mathematically identical Three.js-style TSL [`NodeMaterial`] targeting [`scene_contract`].
pub fn build_tsl_material() -> NodeMaterial {
    NodeMaterial::standard()
        .position_node(|ctx: VertexContext| {
            let phase = f32_from_u32(ctx.instance_row) * 0.85;
            let w1 = (ctx.position_local.x() * 5.0 + ctx.time * 2.4 + phase).sin()
                * (ctx.position_local.z() * 5.0 - ctx.time * 1.9).cos();
            let w2 = (ctx.position_local.y() * 6.5 - ctx.time * 3.1 + phase * 0.5).sin();
            let amp = w1 * 0.042 + w2 * 0.024;
            select(
                ctx.instance_row.ge(uint(STATIC_MESH_COUNT)),
                ctx.position_local + ctx.normal_local * amp,
                ctx.position_local,
            )
        })
        .color_node(|ctx: MaterialContext| {
            let (fresnel, wave, irid) = surface_factors(ctx);
            let grid_floor = floor_grid_factor(ctx);
            let irid_mix = (fresnel * 0.72 + wave * 0.14).clamp(float(0.0), float(0.85));
            let hero_color = ctx.base_color.mix(irid, irid_mix);
            let stage_color = ctx
                .base_color
                .mix(vec3(float(0.18), float(0.34), float(0.52)), grid_floor);
            select(
                ctx.instance_row.ge(uint(STATIC_MESH_COUNT)),
                hero_color,
                stage_color,
            )
        })
        .roughness_node(|ctx: MaterialContext| {
            let (fresnel, wave, _) = surface_factors(ctx);
            let grid_floor = floor_grid_factor(ctx);
            let hero_rough = (ctx.roughness + (wave - 0.5) * 0.18 - fresnel * 0.08)
                .clamp(float(0.08), float(0.85));
            let stage_rough = (ctx.roughness - grid_floor * 0.30).clamp(float(0.15), float(0.95));
            select(
                ctx.instance_row.ge(uint(STATIC_MESH_COUNT)),
                hero_rough,
                stage_rough,
            )
        })
        .metalness_node(|ctx: MaterialContext| {
            let (fresnel, _, _) = surface_factors(ctx);
            let hero_metal = (ctx.metalness + fresnel * 0.25).clamp(float(0.0), float(1.0));
            select(
                ctx.instance_row.ge(uint(STATIC_MESH_COUNT)),
                hero_metal,
                ctx.metalness,
            )
        })
        .emissive_node(|ctx: MaterialContext| {
            let (fresnel, _, irid) = surface_factors(ctx);
            let grid_floor = floor_grid_factor(ctx);
            let pulse = (ctx.position_local.y() * 5.0 - ctx.time * 3.0).sin() * 0.5 + 0.5;
            let hero_emissive = ctx.emissive + irid * (fresnel * (pulse * 0.45 + 0.35));
            let stage_emissive =
                ctx.emissive + vec3(float(0.05), float(0.16), float(0.28)) * grid_floor;
            select(
                ctx.instance_row.ge(uint(STATIC_MESH_COUNT)),
                hero_emissive,
                stage_emissive,
            )
        })
}

/// Compile [`CUSTOM_GLSL_SHADER`] through `vela::shader::compile_glsl_str` against [`scene_contract`].
pub fn compile_custom_glsl() -> Result<CompiledShader, ShaderError> {
    compile_glsl_str(
        CUSTOM_GLSL_SHADER,
        &[("lighting.glsl", LIGHTING_GLSL)],
        scene_contract(),
    )
}

/// Compile [`build_tsl_material`] through `NodeMaterial::compile` against [`scene_contract`].
pub fn compile_custom_tsl() -> Result<CompiledShader, ShaderError> {
    build_tsl_material().compile()
}

/// Compiled GLSL and TSL shaders along with startup compilation latency in microseconds.
pub struct CompiledPair {
    pub glsl: CompiledShader,
    pub tsl: CompiledShader,
    pub glsl_us: f64,
    pub tsl_us: f64,
}

impl CompiledPair {
    pub fn speedup(&self) -> f64 {
        self.glsl_us / self.tsl_us.max(0.001)
    }
}

/// Compile both GLSL `#version 450` and TSL `NodeMaterial` variants and record compile durations.
pub fn compile_pair() -> Result<CompiledPair, ShaderError> {
    let t0 = Instant::now();
    let glsl = compile_custom_glsl()?;
    let glsl_us = t0.elapsed().as_secs_f64() * 1e6;

    let t1 = Instant::now();
    let tsl = compile_custom_tsl()?;
    let tsl_us = t1.elapsed().as_secs_f64() * 1e6;

    Ok(CompiledPair {
        glsl,
        tsl,
        glsl_us,
        tsl_us,
    })
}

/// Contract for the full-screen `|GLSL - TSL| * 16` visual diff pass.
pub fn diff_contract() -> ShaderContract {
    ShaderContract::new("shader_lab_diff")
        .texture_2d(0, 0, "tex_glsl", StageMask::FRAGMENT, false)
        .texture_2d(0, 1, "tex_tsl", StageMask::FRAGMENT, false)
        .vertex_entry("vertex")
        .fragment_entry("fragment")
}

/// Compile the full-screen visual diff shader using Vela's low-level TSL arena API.
pub fn compile_diff_shader() -> Result<CompiledShader, ShaderError> {
    tsl::compile(diff_contract(), |prog| {
        let tex_glsl = prog.texture_2d(0, 0, "tex_glsl");
        let tex_tsl = prog.texture_2d(0, 1, "tex_tsl");

        prog.vertex("vertex", false, |b| {
            let vid = b.vertex_index();
            let x = f32_from_u32((vid & uint(1)) << uint(2)) - 1.0;
            let y = f32_from_u32((vid & uint(2)) << uint(1)) - 1.0;
            let clip = vec4(x, y, float(0.0), float(1.0));
            b.output_position(clip.0, false);
        });

        prog.fragment("fragment", |b| {
            let frag = b.frag_coord();
            let px = ivec2(
                i32_from_u32(u32_from_f32(frag.x())),
                i32_from_u32(u32_from_f32(frag.y())),
            );
            let a = tex_glsl.load(px, int(0)).rgb();
            let c = tex_tsl.load(px, int(0)).rgb();
            let diff = ((a - c).abs() * 16.0).clamp(vec3_splat(float(0.0)), vec3_splat(float(1.0)));
            let out = vec4_xyz(diff, float(1.0));
            b.output_location(0, "color", TslType::Vec4F, out.0, false);
        });
    })
}

/// GPU full-screen pipeline rendering amplified `|GLSL - TSL| * 16` directly from two render targets.
pub struct DiffPipeline {
    pub layout: w::BindGroupLayout,
    pub pipeline: w::RenderPipeline,
}

impl DiffPipeline {
    pub fn new(device: &w::Device, format: w::TextureFormat) -> Result<Self, ShaderError> {
        let compiled = compile_diff_shader()?;
        let layout = bind_group_layout_from_contract(
            device,
            &compiled.contract,
            0,
            Some("shader lab diff bgl"),
        );
        let pipeline_layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("shader lab diff pl"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = create_shader_module(device, &compiled, Some("shader lab diff shader"));
        let pipeline = device.create_render_pipeline(&w::RenderPipelineDescriptor {
            label: Some("shader lab diff"),
            layout: Some(&pipeline_layout),
            vertex: w::VertexState {
                module: &module,
                entry_point: Some("vertex"),
                compilation_options: FAST_PIPELINE_OPTIONS,
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(w::FragmentState {
                module: &module,
                entry_point: Some("fragment"),
                compilation_options: FAST_PIPELINE_OPTIONS,
                targets: &[Some(format.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        Ok(Self { layout, pipeline })
    }

    pub fn bind_group(
        &self,
        device: &w::Device,
        glsl: &w::TextureView,
        tsl: &w::TextureView,
    ) -> w::BindGroup {
        device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("shader lab diff bg"),
            layout: &self.layout,
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: w::BindingResource::TextureView(glsl),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: w::BindingResource::TextureView(tsl),
                },
            ],
        })
    }

    pub fn draw(&self, pass: &mut w::RenderPass<'_>, group: &w::BindGroup) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.draw(0..3, 0..1);
    }
}
