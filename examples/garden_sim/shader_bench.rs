//! Interactive GLSL `#version 450` / TSL `NodeMaterial` shader lab and live 95k-mesh
//! woodland shader pipeline benchmark for `examples/garden.rs`.

use crate::{
    GardenDemo,
    bench::{self, Stats, opt_round3, round3},
    fmt_ms, frame_height, frame_width,
    world::{PRESETS, step_world},
};
use anyhow::Result;
use std::{fmt::Write, hint::black_box, sync::Arc, time::Instant};
use vela::{
    devtools::{Value, json},
    gpu::{
        CLOUD_COMPUTE_SHADER, CLOUD_RENDER_SHADER, PassTimer, Renderer, SHADER as SCENE_WGSL,
        SharedGpuScene, begin_pass_timed, build_auto_shadow_view, depth_texture, lock_scene,
        pool::INSTANCE_SCATTER_SHADER, wgpu as w,
    },
    lighting::{contracts as lc, gpu_cull, gpu_layouts, gpu_occlusion, gpu_pyramid},
    prelude::*,
    shader::{
        CompiledShader, NodeMaterial, ShaderContract, cloud_compute_contract,
        cloud_render_contract, compile_glsl_str, hud_contract, instance_scatter_contract,
        scene_contract, tsl_ops,
    },
};

pub const LIGHTING_GLSL: &str = include_str!("../../src/shaders/lighting.glsl");
pub const SCENE_GLSL: &str = include_str!("../../src/shaders/scene.glsl");
pub const HUD_GLSL: &str = include_str!("../../src/shaders/hud.glsl");
pub const COMPILE_ITERS: usize = 50;

/// Custom GLSL `#version 450` Woodland Wind-Sway + Sunlit Canopy Rim shader targeting
/// [`vela::shader::scene_contract`]. Algebraically identical to [`woodland_node_material`].
pub const WOODLAND_GLSL: &str = r#"#version 450
#include "lighting.glsl"
layout(std140, set = 0, binding = 0) uniform Frame { mat4 clip; mat4 shadow; vec4 eye; vec4 parallel; vec4 sun; vec4 radiance; vec4 sky; vec4 ground; } frame;
layout(set = 0, binding = 1) uniform texture2D shadow_map;
layout(set = 0, binding = 2) uniform samplerShadow shadow_sampler;
struct Instance { vec4 a; vec4 b; vec4 c; vec4 base; vec4 glow; };
layout(std430, set = 0, binding = 3) readonly buffer InstancesBuf { Instance instances[]; };
vec3 woodland_sway(vec3 p, uint id, float t) {
    float h = clamp((p.y - 0.95) * 0.22, 0.0, 1.0); float ph = t * 1.6 + float(id & 255u) * 0.137 + p.y * 0.35; float amp = (h * h) * 0.085;
    return p + vec3((sin(ph) + sin(ph * 2.1 + 0.7) * 0.35) * amp, 0.0, cos(ph * 0.85) * (amp * 0.6));
}
vec3 world_pos(vec3 lp, Instance i) { vec4 p = vec4(lp, 1.0); return vec3(dot(i.a, p), dot(i.b, p), dot(i.c, p)); }
#ifdef ENTRY_depth
layout(location = 0) in vec3 i_p; layout(location = 2) in uint i_row;
void main() { uint id = i_row & 0x03ffffffu; gl_Position = frame.shadow * vec4(world_pos(woodland_sway(i_p, id, frame.eye.w), instances[id]), 1.0); }
#endif
#ifdef ENTRY_vertex
layout(location = 0) in vec3 i_p; layout(location = 1) in vec3 i_n; layout(location = 2) in uint i_row;
layout(location = 0) out vec3 v_p; layout(location = 1) out vec3 v_n; layout(location = 2) flat out vec4 v_base; layout(location = 3) flat out vec4 v_glow; layout(location = 4) flat out uint v_draw;
void main() {
    uint id = i_row & 0x03ffffffu; Instance inst = instances[id]; vec3 p = world_pos(woodland_sway(i_p, id, frame.eye.w), inst);
    vec3 x = cross(inst.b.xyz, inst.c.xyz); vec3 y = cross(inst.c.xyz, inst.a.xyz); vec3 z = cross(inst.a.xyz, inst.b.xyz);
    v_n = normalize(vec3(dot(x, i_n), dot(y, i_n), dot(z, i_n))) * sign(dot(x, inst.a.xyz));
    gl_Position = frame.clip * vec4(p, 1.0); v_p = p; v_base = inst.base; v_glow = inst.glow; v_draw = i_row;
}
#endif
#ifdef ENTRY_fragment
layout(location = 0) in vec3 v_p; layout(location = 1) in vec3 v_n; layout(location = 2) flat in vec4 v_base; layout(location = 3) flat in vec4 v_glow; layout(location = 4) flat in uint v_draw;
layout(location = 0) out vec4 o_color;
float visibility(vec3 p, vec3 n, float nl) {
    if (frame.radiance.w == 0.0) { return 1.0; }
    vec3 l = frame.sun.xyz; vec3 perp = n - l * dot(n, l); float pl = length(perp); vec3 np = (pl > 1e-4) ? (perp / max(pl, 1e-5)) : n;
    vec4 q0 = frame.shadow * vec4(p, 1.0); vec4 q = frame.shadow * vec4(p + np * (max(0.0002, frame.sky.w * max(abs(q0.w), 1e-5) * 1.35) * sqrt(max(1.0 - nl * nl, 0.0))), 1.0);
    vec3 ndc = q.xyz / q.w; if (any(greaterThan(abs(ndc.xy), vec2(1.0))) || ndc.z < 0.0 || ndc.z > 1.0) { return 1.0; }
    return texture(sampler2DShadow(shadow_map, shadow_sampler), vec3(ndc.xy * vec2(0.5, -0.5) + 0.5, min(ndc.z + frame.sun.w * 0.5, 1.0)));
}
void main() {
    float metal = max(v_base.w, 0.0); float rough = abs(v_glow.w); vec3 v = normalize((frame.parallel.w > 0.0) ? frame.parallel.xyz : (frame.eye.xyz - v_p));
    vec3 front = normalize(v_n); vec3 raw_ng = cross(dFdx(v_p), dFdy(v_p)); uint split = (v_draw >> 26u) & 31u;
    if (split != 0u) { vec2 p = gl_FragCoord.xy + vec2(5.588238 * float(v_draw & 255u)); if ((fract(52.9829189 * fract(0.06711056 * p.x + 0.00583715 * p.y)) * 32.0 < float(split)) != ((v_draw >> 31u) != 0u)) { discard; } }
    vec3 ng = (dot(raw_ng, v) < 0.0) ? -raw_ng : raw_ng; vec3 n = ((dot(ng, ng) > 1e-20) ? (dot(front, ng) < 0.0) : (dot(front, v) < 0.0)) ? -front : front;
    vec3 l = frame.sun.xyz; vec3 h = normalize(v + l); float nl = max(dot(n, l), 0.0); float nv = max(dot(n, v), 0.001); float nh = max(dot(n, h), 0.0);
    float a2 = rough * rough * rough * rough; float denom = nh * nh * (a2 - 1.0) + 1.0; float d = a2 / (3.14159265 * denom * denom);
    float smith = 0.5 / max(nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2), 0.00001);
    vec3 f0 = mix(vec3(0.04), v_base.rgb, metal); vec3 f = mix(f0, vec3(1.0), pow(1.0 - clamp(dot(v, h), 0.0, 1.0), 5.0));
    vec3 albedo = v_base.rgb * (1.0 - metal); vec3 direct = (albedo * (vec3(1.0) - f) / 3.14159265 + f * d * smith) * frame.radiance.rgb * nl * visibility(v_p, n, nl);
    vec2 ab = karis_approx(nv, rough); vec3 f_env = clamp(f0 * ab.x + vec3(ab.y), vec3(0.0), vec3(1.0));
    vec3 ambient = mix(frame.ground.rgb, frame.sky.rgb, n.y * 0.5 + 0.5) * albedo * (vec3(1.0) - f_env) + mix(frame.ground.rgb, frame.sky.rgb, reflect(-v, n).y * 0.5 + 0.5) * f_env;
    float inv = 1.0 - clamp(dot(n, v), 0.0, 1.0);
    float rim = (inv * inv * inv) * clamp(dot(n, l) * 0.5 + 0.5, 0.0, 1.0) * (clamp((v_p.y - 0.6) * 0.25, 0.0, 1.0) * 0.75 + 0.25) * (0.85 + sin(frame.eye.w * 2.0 + v_p.x * 0.5 + v_p.z * 0.5) * 0.15) * 0.65;
    o_color = vec4(tonemap(v_glow.rgb + vec3(1.15, 0.78, 0.32) * rim + ambient + direct), 1.0);
}
#endif
"#;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShaderMode {
    #[default]
    Lighting,
    Glsl,
    Tsl,
}

impl ShaderMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Lighting => "Lighting (Stages 1-6)",
            Self::Glsl => "GLSL #450 (Woodland)",
            Self::Tsl => "TSL Arena (Woodland)",
        }
    }
    pub fn next(self) -> Self {
        match self {
            Self::Lighting => Self::Glsl,
            Self::Glsl => Self::Tsl,
            Self::Tsl => Self::Lighting,
        }
    }
    pub fn parse(arg: &str) -> Result<Self> {
        match arg.to_ascii_lowercase().as_str() {
            "lighting" | "lit" => Ok(Self::Lighting),
            "glsl" => Ok(Self::Glsl),
            "tsl" | "node" => Ok(Self::Tsl),
            _ => anyhow::bail!("--shader-mode requires lighting|glsl|tsl"),
        }
    }
}

/// Build the TSL Rust arena [`NodeMaterial`] matching [`WOODLAND_GLSL`] algebraically.
pub fn woodland_node_material() -> NodeMaterial {
    use tsl_ops::{f32_from_u32, float, uint, vec3};
    NodeMaterial::standard()
        .position_node(|c| {
            let h = ((c.position_local.y() - 0.95) * 0.22).clamp(float(0.0), float(1.0));
            let ph = c.time * 1.6
                + f32_from_u32(c.instance_row & uint(255)) * 0.137
                + c.position_local.y() * 0.35;
            let amp = (h * h) * 0.085;
            let gx = (ph.sin() + (ph * 2.1 + 0.7).sin() * 0.35) * amp;
            c.position_local + vec3(gx, float(0.0), (ph * 0.85).cos() * (amp * 0.6))
        })
        .emissive_node(|c| {
            let inv = float(1.0) - c.normal_world.dot(c.view_dir).clamp(float(0.0), float(1.0));
            let sun = (c.normal_world.dot(c.sun_dir) * 0.5 + 0.5).clamp(float(0.0), float(1.0));
            let canopy = ((c.position_world.y() - 0.6) * 0.25).clamp(float(0.0), float(1.0));
            let wave =
                (c.time * 2.0 + c.position_world.x() * 0.5 + c.position_world.z() * 0.5).sin();
            let rim =
                (inv * inv * inv) * sun * (canopy * 0.75 + 0.25) * (wave * 0.15 + 0.85) * 0.65;
            c.emissive + vec3(float(1.15), float(0.78), float(0.32)) * rim
        })
}

pub fn shared_compiled(
    dev: &w::Device,
    fmt: w::TextureFormat,
    dim: u32,
    sh: &CompiledShader,
    scene_gpu: SharedGpuScene,
) -> Result<Renderer> {
    let mut r = Renderer::with_compiled_shader(dev, fmt, dim, sh)?;
    r.share_gpu_scene(scene_gpu);
    Ok(r)
}

pub struct GardenShaderLab {
    pub glsl_renderer: Renderer,
    pub tsl_renderer: Renderer,
    pub shadow_list: RenderList,
    pub depth: Option<(w::TextureView, [u32; 2])>,
    pub timer: Option<PassTimer>,
    pub last_gpu_ms: Option<f64>,
    pub glsl_compile_us: f64,
    pub tsl_compile_us: f64,
    pub glsl_wgsl_bytes: usize,
    pub tsl_wgsl_bytes: usize,
}

impl GardenShaderLab {
    pub fn new(
        dev: &w::Device,
        q: &w::Queue,
        fmt: w::TextureFormat,
        sh_sz: u32,
        gpu: SharedGpuScene,
    ) -> Result<Self> {
        let dim = sh_sz.clamp(512, 2048);
        let t0 = Instant::now();
        let glsl = compile_glsl_str(
            WOODLAND_GLSL,
            &[("lighting.glsl", LIGHTING_GLSL)],
            scene_contract(),
        )?;
        let (glsl_compile_us, glsl_wgsl_bytes) =
            (t0.elapsed().as_secs_f64() * 1e6, glsl.wgsl.len());
        let glsl_renderer = shared_compiled(dev, fmt, dim, &glsl, Arc::clone(&gpu))?;
        let t1 = Instant::now();
        let tsl = woodland_node_material().compile()?;
        let (tsl_compile_us, tsl_wgsl_bytes) = (t1.elapsed().as_secs_f64() * 1e6, tsl.wgsl.len());
        let tsl_renderer = shared_compiled(dev, fmt, dim, &tsl, gpu)?;
        Ok(Self {
            glsl_renderer,
            tsl_renderer,
            shadow_list: RenderList::new().with_skip_cpu_instances(true),
            depth: None,
            timer: PassTimer::new(dev, q),
            last_gpu_ms: None,
            glsl_compile_us,
            tsl_compile_us,
            glsl_wgsl_bytes,
            tsl_wgsl_bytes,
        })
    }
}

pub fn extract_woodland(
    view: &mut RenderList,
    sh_list: &mut RenderList,
    scene: &Scene,
    cam: Object,
    sz: [u32; 2],
    shadows: Option<u32>,
) -> Result<(Light, bool)> {
    (
        view.gpu_clusters,
        view.skip_cpu_instances,
        view.cluster_group,
    ) = (false, true, 0);
    view.extract(scene, cam, sz[0], sz[1])?;
    let light = Light::from_scene(scene);
    let ok = shadows
        .is_some_and(|d| build_auto_shadow_view(sh_list, scene, view, light.direction, 64.0, d));
    Ok((light, ok))
}

pub fn draw_shader_mode(
    demo: &mut GardenDemo,
    target: &w::TextureView,
    width: u32,
    height: u32,
    cpu_start: Instant,
) -> Result<f64> {
    if demo.shader_lab.is_none() {
        demo.shader_lab = Some(GardenShaderLab::new(
            &demo.device,
            &demo.queue,
            demo.pipeline.renderer.surface_format,
            demo.opts.shadow_size,
            Arc::clone(&demo.pipeline.scene_gpu),
        )?);
    }
    let Some(lab) = demo.shader_lab.as_mut() else {
        anyhow::bail!("shader lab initialization failed");
    };
    let is_glsl = demo.opts.shader_mode == ShaderMode::Glsl;
    let (us, bytes) = if is_glsl {
        (lab.glsl_compile_us, lab.glsl_wgsl_bytes)
    } else {
        (lab.tsl_compile_us, lab.tsl_wgsl_bytes)
    };
    let r = if is_glsl {
        &mut lab.glsl_renderer
    } else {
        &mut lab.tsl_renderer
    };
    let (light, has_sh) = extract_woodland(
        &mut demo.view,
        &mut lab.shadow_list,
        &demo.world.scene,
        demo.world.camera,
        [width, height],
        demo.opts.shadows.then_some(r.shadow_size),
    )?;
    r.time_seconds = demo.world.time;
    r.prepare_with_mode(
        &demo.queue,
        &demo.view,
        light,
        has_sh.then_some(&lab.shadow_list),
        true,
    )?;
    let extract_ms = cpu_start.elapsed().as_secs_f64() * 1000.0;
    if lab
        .depth
        .as_ref()
        .is_none_or(|(_, m)| *m != [width, height])
    {
        lab.depth = Some((depth_texture(&demo.device, width, height), [width, height]));
    }
    if let Some(ms) = lab.timer.as_mut().and_then(PassTimer::take_ms) {
        lab.last_gpu_ms = Some(ms);
    }
    let gpu_ms = lab.last_gpu_ms;
    let (sum, st) = (demo.frames.summary(), demo.view.stats());
    let vis = st.considered.saturating_sub(st.culled);
    let (preset, lbl) = (
        PRESETS[demo.world.preset_index].name,
        demo.opts.shader_mode.label(),
    );
    let mut enc = demo.device.create_command_encoder(&Default::default());
    lock_scene(&r.scene_gpu).instances.flush_scatter(&mut enc);
    r.draw_shadows(&mut enc);
    if let Some((depth, _)) = &lab.depth {
        let mut pass = begin_pass_timed(
            &mut enc,
            target,
            depth,
            demo.world.scene.background,
            lab.timer.as_ref().and_then(PassTimer::writes),
        );
        r.draw(&mut pass);
        if demo.opts.hud {
            demo.hud.begin(width, height);
            let l1 = format!(
                "VELA GARDEN ({preset}) | {lbl}  {:5.1} FPS  GPU {}  CPU {extract_ms:4.2}ms",
                sum.fps,
                fmt_ms(gpu_ms)
            );
            let l2 = format!(
                "COMPILE {us:6.1} us  WGSL {bytes} B  VIS {vis}/{}  TRIS {}",
                st.considered, st.triangles
            );
            let l3 = "Woodland Wind-Sway + Sun-Rim | M cycle shader (Lighting/GLSL/TSL) | H HUD";
            let w_px = [(1.25_f32, l1.as_str()), (1.2, l2.as_str()), (1.1, l3)]
                .into_iter()
                .map(|(s, t)| t.chars().count() as f32 * s * 8.0)
                .fold(0.0_f32, f32::max);
            demo.hud.rect(
                [
                    12.0,
                    12.0,
                    (w_px + 20.0).min(width.saturating_sub(24) as f32),
                    82.0,
                ],
                [8, 12, 22, 200],
            );
            demo.hud.text([22.0, 22.0], 1.25, [245, 250, 255, 255], &l1);
            demo.hud.text([22.0, 42.0], 1.2, [155, 245, 195, 255], &l2);
            demo.hud.text([22.0, 62.0], 1.1, [255, 220, 145, 255], l3);
            demo.hud.draw(&demo.device, &demo.queue, &mut pass);
        }
    }
    if let Some(t) = &mut lab.timer {
        t.resolve(&mut enc);
    }
    demo.queue.submit([enc.finish()]);
    demo.status.clear();
    let _ = write!(
        demo.status,
        "Garden [{preset} · {lbl}] {:5.1} FPS | cpu {extract_ms:4.2}ms | gpu {} | compile {us:.1}us | wgsl {bytes}B | vis {vis}/{}",
        sum.fps,
        fmt_ms(gpu_ms),
        st.considered,
    );
    Ok(extract_ms)
}

#[derive(Clone, Debug)]
pub struct ShaderRowResult {
    pub label: String,
    pub compile_us: f64,
    pub wgsl_bytes: usize,
    pub cpu_p50: f64,
    pub frame_p50: f64,
    pub frame_p95: f64,
    pub gpu_p50: Option<f64>,
    pub wall_fps: f64,
}

#[derive(Clone, Debug)]
pub struct ShaderBenchResults {
    pub mesh_count: usize,
    pub visible_meshes: usize,
    pub tsl_compile_us: f64,
    pub glsl_woodland_compile_us: f64,
    pub glsl_scene_compile_us: f64,
    pub all_contracts_validate_us: f64,
    pub tsl_vs_glsl_speedup: f64,
    pub rows: Vec<ShaderRowResult>,
    pub glsl_tsl_psnr_db: f64,
    pub glsl_tsl_mean_diff: f64,
}

pub struct BenchCtx<'a> {
    pub demo: &'a mut GardenDemo,
    pub target: &'a w::TextureView,
    pub depth: &'a w::TextureView,
    pub shadow_list: &'a mut RenderList,
    pub timer: &'a mut Option<PassTimer>,
    pub warmup: u32,
    pub frames: u32,
}

pub fn median_us(
    samples: &mut Vec<f64>,
    warmup: usize,
    mut f: impl FnMut() -> Result<()>,
) -> Result<f64> {
    for _ in 0..warmup {
        f()?;
    }
    samples.clear();
    for _ in 0..COMPILE_ITERS {
        let t = Instant::now();
        f()?;
        samples.push(t.elapsed().as_secs_f64() * 1e6);
    }
    Ok(Stats::compute(samples).p50)
}

pub fn all_contract_pairs(hud_wgsl: &str) -> [(ShaderContract, &str); 18] {
    [
        (scene_contract(), SCENE_WGSL),
        (instance_scatter_contract(), INSTANCE_SCATTER_SHADER),
        (cloud_compute_contract(), CLOUD_COMPUTE_SHADER),
        (cloud_render_contract(), CLOUD_RENDER_SHADER),
        (hud_contract(), hud_wgsl),
        (lc::forward_lit_contract(), gpu_layouts::FORWARD_LIT_SHADER),
        (
            lc::depth_pyramid_contract(),
            gpu_pyramid::DEPTH_PYRAMID_SHADER,
        ),
        (lc::occlusion_contract(), gpu_occlusion::OCCLUSION_SHADER),
        (lc::cluster_cull_contract(), gpu_cull::CLUSTER_CULL_SHADER),
        (lc::dag_cull_contract(), gpu_cull::DAG_CULL_SHADER),
        (
            lc::cluster_compact_contract(),
            gpu_cull::CLUSTER_COMPACT_SHADER,
        ),
        (lc::instance_cull_contract(), gpu_cull::INSTANCE_CULL_SHADER),
        (
            lc::shadow_depth_contract(),
            gpu_layouts::SHADOW_DEPTH_SHADER,
        ),
        (lc::prepass_contract(), gpu_layouts::PREPASS_SHADER),
        (lc::tonemap_contract(), gpu_layouts::TONEMAP_SHADER),
        (lc::gtao_contract(), gpu_layouts::GTAO_SHADER),
        (lc::contact_shadows_contract(), gpu_layouts::CONTACT_SHADER),
        (lc::light_grid_contract(), gpu_layouts::LIGHT_GRID_SHADER),
    ]
}

pub fn measure_shader_row(
    ctx: &mut BenchCtx<'_>,
    r: &mut Renderer,
    label: &str,
    compile_us: f64,
    wgsl_bytes: usize,
) -> Result<ShaderRowResult> {
    bench::reset_pose(ctx.demo);
    let cap = ctx.frames as usize;
    let (mut cpu_s, mut frm_s, mut gpu_s) = (
        Vec::with_capacity(cap),
        Vec::with_capacity(cap),
        Vec::with_capacity(cap),
    );
    let mut wall_start = Instant::now();
    for step in 0..(ctx.warmup + ctx.frames) {
        if step == ctx.warmup {
            wall_start = Instant::now();
        }
        if !ctx.demo.opts.frozen {
            step_world(&mut ctx.demo.world, 1.0 / 60.0, ctx.demo.opts.sun_move);
        }
        ctx.demo.update_camera()?;
        let t = Instant::now();
        ctx.demo.world.scene.update_world();
        let (light, has_sh) = extract_woodland(
            &mut ctx.demo.view,
            ctx.shadow_list,
            &ctx.demo.world.scene,
            ctx.demo.world.camera,
            [frame_width(), frame_height()],
            ctx.demo.opts.shadows.then_some(r.shadow_size),
        )?;
        r.time_seconds = ctx.demo.world.time;
        r.prepare_with_mode(
            &ctx.demo.queue,
            &ctx.demo.view,
            light,
            has_sh.then_some(&*ctx.shadow_list),
            true,
        )?;
        let cpu_ms = t.elapsed().as_secs_f64() * 1000.0;
        let mut enc = ctx.demo.device.create_command_encoder(&Default::default());
        lock_scene(&r.scene_gpu).instances.flush_scatter(&mut enc);
        r.draw_shadows(&mut enc);
        {
            let mut pass = begin_pass_timed(
                &mut enc,
                ctx.target,
                ctx.depth,
                ctx.demo.world.scene.background,
                ctx.timer.as_ref().and_then(PassTimer::writes),
            );
            r.draw(&mut pass);
        }
        if let Some(tm) = ctx.timer.as_mut() {
            tm.resolve(&mut enc);
        }
        ctx.demo.queue.submit([enc.finish()]);
        ctx.demo.device.poll(w::PollType::wait_indefinitely())?;
        let frm_ms = t.elapsed().as_secs_f64() * 1000.0;
        let gpu_ms = ctx.timer.as_mut().and_then(PassTimer::take_ms);
        if step >= ctx.warmup {
            cpu_s.push(cpu_ms);
            frm_s.push(frm_ms);
            if let Some(ms) = gpu_ms {
                gpu_s.push(ms);
            }
        }
    }
    let (cpu, frame) = (Stats::compute(&mut cpu_s), Stats::compute(&mut frm_s));
    Ok(ShaderRowResult {
        label: label.to_string(),
        compile_us,
        wgsl_bytes,
        cpu_p50: cpu.p50,
        frame_p50: frame.p50,
        frame_p95: frame.p95,
        gpu_p50: (!gpu_s.is_empty()).then(|| Stats::compute(&mut gpu_s).p50),
        wall_fps: f64::from(ctx.frames) / wall_start.elapsed().as_secs_f64().max(1e-9),
    })
}

pub fn render_parity_rgba(
    demo: &GardenDemo,
    r: &mut Renderer,
    light: Light,
    sh: Option<&RenderList>,
    tex: &w::Texture,
    depth: &w::TextureView,
) -> Result<Vec<u8>> {
    let target = tex.create_view(&Default::default());
    r.time_seconds = demo.world.time;
    r.prepare_with_mode(&demo.queue, &demo.view, light, sh, true)?;
    let sz = tex.size();
    let stride = (sz.width * 4).next_multiple_of(w::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buf = demo.device.create_buffer(&w::BufferDescriptor {
        label: Some("vela shader parity readback"),
        size: u64::from(stride) * u64::from(sz.height),
        usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = demo.device.create_command_encoder(&Default::default());
    lock_scene(&r.scene_gpu).instances.flush_scatter(&mut enc);
    r.draw_shadows(&mut enc);
    {
        let mut pass =
            begin_pass_timed(&mut enc, &target, depth, demo.world.scene.background, None);
        r.draw(&mut pass);
    }
    enc.copy_texture_to_buffer(
        tex.as_image_copy(),
        w::TexelCopyBufferInfo {
            buffer: &buf,
            layout: w::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        sz,
    );
    demo.queue.submit([enc.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    buf.slice(..).map_async(w::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    demo.device.poll(w::PollType::wait_indefinitely())?;
    rx.recv()??;
    let mapped = buf.slice(..).get_mapped_range()?;
    let row_bytes = (sz.width as usize) * 4;
    let mut out = Vec::with_capacity(row_bytes * sz.height as usize);
    for row in mapped.chunks_exact(stride as usize) {
        out.extend_from_slice(&row[..row_bytes]);
    }
    drop(mapped);
    buf.unmap();
    Ok(out)
}

pub fn compute_psnr_and_mean_diff(a: &[u8], b: &[u8]) -> (f64, f64) {
    let (mut sq, mut abs, mut ch) = (0.0_f64, 0.0_f64, 0u64);
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()) {
        for (&ca, &cb) in pa[..3].iter().zip(&pb[..3]) {
            let d = f64::from(ca) - f64::from(cb);
            sq += d * d;
            abs += d.abs();
        }
        ch += 3;
    }
    if ch == 0 {
        return (100.0, 0.0);
    }
    let mse = sq / ch as f64;
    let psnr = if mse <= 1e-12 {
        100.0
    } else {
        (10.0 * (255.0_f64 * 255.0 / mse).log10()).min(100.0)
    };
    (psnr, abs / ch as f64)
}

pub fn run_shader_bench(
    demo: &mut GardenDemo,
    view: &w::TextureView,
    warmup: u32,
    frames: u32,
) -> Result<ShaderBenchResults> {
    let inc = [("lighting.glsl", LIGHTING_GLSL)];
    let mat = woodland_node_material();
    let mut samples = Vec::with_capacity(COMPILE_ITERS);
    let tsl_c = mat.compile()?;
    let tsl_compile_us = median_us(&mut samples, 3, || {
        black_box(mat.compile()?);
        Ok(())
    })?;
    let glsl_c = compile_glsl_str(WOODLAND_GLSL, &inc, scene_contract())?;
    let glsl_woodland_compile_us = median_us(&mut samples, 3, || {
        black_box(compile_glsl_str(WOODLAND_GLSL, &inc, scene_contract())?);
        Ok(())
    })?;
    let glsl_scene_compile_us = median_us(&mut samples, 3, || {
        black_box(compile_glsl_str(SCENE_GLSL, &inc, scene_contract())?);
        Ok(())
    })?;
    let hud_c = compile_glsl_str(HUD_GLSL, &[], hud_contract())?;
    let pairs = all_contract_pairs(&hud_c.wgsl);
    let all_contracts_validate_us = median_us(&mut samples, 2, || {
        for (c, w) in &pairs {
            c.validate_wgsl(w)?;
        }
        Ok(())
    })?;
    let tsl_vs_glsl_speedup = glsl_woodland_compile_us / tsl_compile_us.max(1e-9);

    let (fmt, dim, shared) = (
        demo.pipeline.renderer.surface_format,
        demo.opts.shadow_size.clamp(512, 2048),
        Arc::clone(&demo.pipeline.scene_gpu),
    );
    let mut trusted = Renderer::new(&demo.device, fmt, dim);
    trusted.share_gpu_scene(Arc::clone(&shared));
    let mut glsl_r = shared_compiled(&demo.device, fmt, dim, &glsl_c, Arc::clone(&shared))?;
    let mut tsl_r = shared_compiled(&demo.device, fmt, dim, &tsl_c, shared)?;

    let depth = depth_texture(&demo.device, frame_width(), frame_height());
    let mut sh_list = RenderList::new().with_skip_cpu_instances(true);
    let mut timer = PassTimer::new(&demo.device, &demo.queue);
    let mut rows = Vec::with_capacity(3);
    {
        let mut ctx = BenchCtx {
            demo,
            target: view,
            depth: &depth,
            shadow_list: &mut sh_list,
            timer: &mut timer,
            warmup,
            frames,
        };
        for (r, lbl, us, b) in [
            (
                &mut trusted,
                "shader: built-in GLSL (trusted)",
                0.0,
                SCENE_WGSL.len(),
            ),
            (
                &mut glsl_r,
                "shader: runtime GLSL #450",
                glsl_woodland_compile_us,
                glsl_c.wgsl.len(),
            ),
            (
                &mut tsl_r,
                "shader: runtime TSL NodeMaterial",
                tsl_compile_us,
                tsl_c.wgsl.len(),
            ),
        ] {
            rows.push(measure_shader_row(&mut ctx, r, lbl, us, b)?);
        }
    }

    bench::reset_pose(demo);
    demo.world.time = 1.75;
    step_world(&mut demo.world, 1.0 / 60.0, false);
    demo.update_camera()?;
    demo.world.scene.update_world();
    let (light, has_sh) = extract_woodland(
        &mut demo.view,
        &mut sh_list,
        &demo.world.scene,
        demo.world.camera,
        [frame_width(), frame_height()],
        demo.opts.shadows.then_some(glsl_r.shadow_size),
    )?;
    let tex = demo.device.create_texture(&w::TextureDescriptor {
        label: Some("vela shader parity target"),
        size: w::Extent3d {
            width: frame_width(),
            height: frame_height(),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format: fmt,
        usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let sh_ref = has_sh.then_some(&sh_list);
    let glsl_px = render_parity_rgba(demo, &mut glsl_r, light, sh_ref, &tex, &depth)?;
    let tsl_px = render_parity_rgba(demo, &mut tsl_r, light, sh_ref, &tex, &depth)?;
    let (glsl_tsl_psnr_db, glsl_tsl_mean_diff) = compute_psnr_and_mean_diff(&glsl_px, &tsl_px);
    let st = demo.view.stats();
    Ok(ShaderBenchResults {
        mesh_count: st.considered,
        visible_meshes: st.considered.saturating_sub(st.culled),
        tsl_compile_us,
        glsl_woodland_compile_us,
        glsl_scene_compile_us,
        all_contracts_validate_us,
        tsl_vs_glsl_speedup,
        rows,
        glsl_tsl_psnr_db,
        glsl_tsl_mean_diff,
    })
}

pub fn print_shader_bench(res: &ShaderBenchResults) {
    println!(
        "\nShader Pipeline Benchmark (GLSL #450 vs TSL Arena -> Contract -> WGSL -> wgpu)\n\
         \x20 TSL NodeMaterial::compile (Woodland):       {:>8.1} us ({:.2}x vs GLSL #450)\n\
         \x20 GLSL #450 compile_glsl_str (Woodland):      {:>8.1} us\n\
         \x20 GLSL #450 compile_glsl_str (scene.glsl):    {:>8.1} us\n\
         \x20 Validate all 18 contracts (5 root + 13 lit):{:>8.1} us\n\n\
         Live Woodland GPU Forward+Shadow A/B ({} meshes, {} visible, {}x{})",
        res.tsl_compile_us,
        res.tsl_vs_glsl_speedup,
        res.glsl_woodland_compile_us,
        res.glsl_scene_compile_us,
        res.all_contracts_validate_us,
        res.mesh_count,
        res.visible_meshes,
        frame_width(),
        frame_height(),
    );
    println!(
        "{:<34} {:>10} {:>8} {:>8} {:>8} {:>8} {:>8} {:>9}",
        "Pipeline", "Compile us", "WGSL B", "CPU p50", "Frm p50", "Frm p95", "GPU p50", "Wall FPS"
    );
    for r in &res.rows {
        println!(
            "{:<34} {:>10.1} {:>8} {:>8.3} {:>8.3} {:>8.3} {:>8} {:>9.1}",
            r.label,
            r.compile_us,
            r.wgsl_bytes,
            r.cpu_p50,
            r.frame_p50,
            r.frame_p95,
            bench::fmt_opt(r.gpu_p50),
            r.wall_fps,
        );
    }
    println!(
        "  Visual Parity (GLSL #450 vs TSL NodeMaterial): PSNR {:.2} dB | mean diff {:.4} / 255",
        res.glsl_tsl_psnr_db, res.glsl_tsl_mean_diff
    );
}

pub fn shader_bench_json(res: &ShaderBenchResults) -> Value {
    let r1 = |v: f64| (v * 10.0).round() / 10.0;
    let r2 = |v: f64| (v * 100.0).round() / 100.0;
    let mut rows = Vec::with_capacity(res.rows.len());
    for r in &res.rows {
        rows.push(json!({
            "label": r.label, "compile_us": r1(r.compile_us), "wgsl_bytes": r.wgsl_bytes,
            "cpu_ms_p50": round3(r.cpu_p50), "frame_ms_p50": round3(r.frame_p50),
            "frame_ms_p95": round3(r.frame_p95), "gpu_ms_p50": opt_round3(r.gpu_p50), "wall_fps": r1(r.wall_fps),
        }));
    }
    json!({
        "mesh_count": res.mesh_count, "visible_meshes": res.visible_meshes,
        "compiler": {
            "tsl_compile_us": r1(res.tsl_compile_us), "glsl_woodland_compile_us": r1(res.glsl_woodland_compile_us),
            "glsl_scene_compile_us": r1(res.glsl_scene_compile_us),
            "all_contracts_validate_us": r1(res.all_contracts_validate_us),
            "tsl_vs_glsl_speedup": r2(res.tsl_vs_glsl_speedup),
        },
        "gpu_ab": rows,
        "parity": {
            "glsl_tsl_psnr_db": r2(res.glsl_tsl_psnr_db),
            "glsl_tsl_mean_diff": (res.glsl_tsl_mean_diff * 10000.0).round() / 10000.0,
        }
    })
}
