//! Integration tests for Vela's unified GLSL (`#version 450`) + TSL -> `ShaderContract` -> WGSL pipeline.
#![cfg(all(feature = "gpu", feature = "glsl", not(target_arch = "wasm32")))]

use crate::support;
use std::borrow::Cow;
use vela::{
    gpu::{self, wgpu as w},
    prelude::*,
    shader::{
        self, StageMask, compile_glsl_str,
        tsl_ops::{Uint, float, if_, loop_range, uint, vec3, workgroup_barrier},
    },
};

pub type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

pub const PARITY_HEADER_GLSL: &str =
    "#pragma once\nuint fold_term(uint v, uint s, uint k, uint i) { return v * s + k + i; }\n";

pub const PARITY_COMPUTE_GLSL: &str = r#"#version 450
#include "math_util.glsl"
#include "math_util.glsl"
layout(std140, set = 0, binding = 0) uniform Cfg { uint count; uint scale; uint bias; uint iters; } cfg;
layout(std430, set = 0, binding = 1) readonly buffer InBuf { uint input_vals[]; };
layout(std430, set = 0, binding = 2) buffer OutBuf { uint output_vals[]; };
layout(std430, set = 0, binding = 3) buffer StatsBuf { uint stats[]; };
#ifdef ENTRY_reset
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
void main() { stats[0u] = 0u; stats[1u] = 0u; stats[2u] = 0u; }
#endif
#ifdef ENTRY_reduce
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
shared uint wg_sum;
void main() {
    uint lid = gl_LocalInvocationIndex; uint idx = gl_GlobalInvocationID.x;
    if (lid == 0u) { wg_sum = 0u; }
    barrier();
    if (idx < cfg.count) {
        uint k = cfg.scale * cfg.bias + 3u; uint v = input_vals[idx]; uint acc = 0u;
        for (uint i = 0u; i < cfg.iters; i = i + 1u) { acc = acc + fold_term(v, cfg.scale, k, i); }
        if ((idx & 1u) == 0u) { acc = acc + k; }
        output_vals[idx] = acc; atomicAdd(wg_sum, acc); atomicMax(stats[1u], acc);
    }
    barrier();
    if (lid == 0u) { uint t = wg_sum; atomicAdd(stats[0u], t); uint s = stats[0u]; stats[2u] = s + 1u; }
}
#endif
"#;

pub const ANIMATED_SCENE_GLSL: &str = r#"#version 450
#include "lighting.glsl"
layout(std140, set = 0, binding = 0) uniform Frame {
    mat4 clip; mat4 shadow; vec4 eye; vec4 parallel;
    vec4 sun; vec4 radiance; vec4 sky; vec4 ground;
} frame;
layout(set = 0, binding = 1) uniform texture2D shadow_map;
layout(set = 0, binding = 2) uniform samplerShadow shadow_sampler;
struct Instance { vec4 a; vec4 b; vec4 c; vec4 base; vec4 glow; };
layout(std430, set = 0, binding = 3) readonly buffer InstancesBuf { Instance instances[]; };
vec3 anim_world(vec3 p, Instance inst, float t) {
    vec4 p4 = vec4(p.x, p.y + sin(p.x * 2.0 + t) * 0.12, p.z, 1.0);
    return vec3(dot(inst.a, p4), dot(inst.b, p4), dot(inst.c, p4));
}
#ifdef ENTRY_depth
layout(location = 0) in vec3 i_p; layout(location = 2) in uint i_row;
void main() {
    Instance inst = instances[i_row & 0x03ffffffu];
    gl_Position = frame.shadow * vec4(anim_world(i_p, inst, frame.eye.w), 1.0);
}
#endif
#ifdef ENTRY_vertex
layout(location = 0) in vec3 i_p; layout(location = 1) in vec3 i_n; layout(location = 2) in uint i_row;
layout(location = 0) out vec3 v_p; layout(location = 1) out vec3 v_n; layout(location = 2) flat out vec4 v_base;
void main() {
    Instance inst = instances[i_row & 0x03ffffffu];
    vec3 p = anim_world(i_p, inst, frame.eye.w);
    vec3 x = cross(inst.b.xyz, inst.c.xyz); vec3 y = cross(inst.c.xyz, inst.a.xyz); vec3 z = cross(inst.a.xyz, inst.b.xyz);
    gl_Position = frame.clip * vec4(p, 1.0); v_p = p; v_base = inst.base;
    v_n = normalize(vec3(dot(x, i_n), dot(y, i_n), dot(z, i_n))) * sign(dot(x, inst.a.xyz));
}
#endif
#ifdef ENTRY_fragment
layout(location = 0) in vec3 v_p; layout(location = 1) in vec3 v_n; layout(location = 2) flat in vec4 v_base;
layout(location = 0) out vec4 o_color;
void main() {
    vec3 v = normalize((frame.parallel.w > 0.0) ? frame.parallel.xyz : (frame.eye.xyz - v_p));
    vec3 front = normalize(v_n); vec3 raw_ng = cross(dFdx(v_p), dFdy(v_p));
    vec3 ng = (dot(raw_ng, v) < 0.0) ? -raw_ng : raw_ng;
    vec3 n = ((dot(ng, ng) > 1e-20) ? (dot(front, ng) < 0.0) : (dot(front, v) < 0.0)) ? -front : front;
    float vis = 1.0;
    if (frame.radiance.w != 0.0) { vis = texture(sampler2DShadow(shadow_map, shadow_sampler), vec3(0.5, 0.5, 0.5)); }
    float ndv = clamp(dot(n, v), 0.0, 1.0);
    o_color = vec4(tonemap(v_base.rgb * (sin(frame.eye.w) * 0.25 + 0.75) * (ndv * 0.6 + 0.4) * vis), 1.0);
}
#endif
"#;

pub fn assert_clean_wgsl(name: &str, wgsl: &str) {
    for bad in [
        "_vela_mem",
        "subgroupBarrier()",
        "textureBarrier()",
        "storageBarrier()",
    ] {
        assert!(!wgsl.contains(bad), "WGSL `{name}` leaked `{bad}`");
    }
}

pub fn run_parity_compute(
    device: &w::Device,
    queue: &w::Queue,
    bgl: &w::BindGroupLayout,
    compiled: &CompiledShader,
    inputs: &[u32],
    cfg: [u32; 4],
) -> TestResult<(Vec<u32>, Vec<u32>)> {
    let out_bytes = (inputs.len() * 4) as u64;
    let buf = |size, usage| {
        device.create_buffer(&w::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let cfg_buf = buf(16, w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST);
    let in_buf = buf(
        out_bytes,
        w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
    );
    let out_buf = buf(
        out_bytes,
        w::BufferUsages::STORAGE | w::BufferUsages::COPY_SRC,
    );
    let stats_buf = buf(16, w::BufferUsages::STORAGE | w::BufferUsages::COPY_SRC);
    let staging = buf(
        out_bytes + 12,
        w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
    );
    queue.write_buffer(&cfg_buf, 0, bytemuck::cast_slice(&cfg));
    queue.write_buffer(&in_buf, 0, bytemuck::cast_slice(inputs));
    let module = shader::create_shader_module(device, compiled, Some("parity compute"));
    let pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    let pipe = |ep| {
        device.create_compute_pipeline(&w::ComputePipelineDescriptor {
            label: None,
            layout: Some(&pl),
            module: &module,
            entry_point: Some(ep),
            compilation_options: shader::FAST_PIPELINE_OPTIONS,
            cache: None,
        })
    };
    let (reset_p, reduce_p) = (pipe("reset"), pipe("reduce"));
    let bg = device.create_bind_group(&w::BindGroupDescriptor {
        label: None,
        layout: bgl,
        entries: &[
            w::BindGroupEntry {
                binding: 0,
                resource: cfg_buf.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 1,
                resource: in_buf.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 2,
                resource: out_buf.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 3,
                resource: stats_buf.as_entire_binding(),
            },
        ],
    });
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_bind_group(0, &bg, &[]);
        pass.set_pipeline(&reset_p);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(&reduce_p);
        pass.dispatch_workgroups(1, 1, 1);
    }
    enc.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, out_bytes);
    enc.copy_buffer_to_buffer(&stats_buf, 0, &staging, out_bytes, 12);
    let bytes = support::read_buffer(device, queue, enc, &staging)?;
    let words: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let (out, stats) = words.split_at(inputs.len());
    Ok((out.to_vec(), stats.to_vec()))
}

pub fn render_scene_64(
    device: &w::Device,
    queue: &w::Queue,
    renderer: &mut gpu::Renderer,
    scene: &mut Scene,
    camera: Object,
) -> TestResult<Vec<u8>> {
    let tex = support::target(device, w::TextureFormat::Rgba8UnormSrgb, [64, 64]);
    renderer.render(queue, scene, camera, &tex.create_view(&Default::default()))?;
    Ok(support::read_pixels(device, queue, &tex)?)
}

#[test]
fn engine_contracts_validate_compiled_wgsl() -> TestResult {
    let root = shader::all_root_contracts();
    let total = 2
        + 2 * usize::from(cfg!(feature = "clouds"))
        + usize::from(cfg!(feature = "hud"))
        + usize::from(cfg!(feature = "particle-sprites"))
        + usize::from(cfg!(feature = "gpu-water"))
        + usize::from(cfg!(feature = "gpu-liquid"))
        + usize::from(cfg!(feature = "textures"))
        + usize::from(cfg!(feature = "texture-render-target"))
        + 2 * usize::from(cfg!(feature = "vertex-colors"))
        + usize::from(cfg!(feature = "pbr"))
        + usize::from(cfg!(feature = "forward-transmittance"))
        + usize::from(cfg!(feature = "forward-ao"))
        + usize::from(cfg!(feature = "gpu-skinning"))
        + usize::from(cfg!(all(feature = "gpu-skinning", feature = "post")))
        + usize::from(cfg!(feature = "crawler-view"))
        + usize::from(cfg!(feature = "hud-images"))
        + usize::from(cfg!(feature = "debug-draw"));
    assert_eq!(root.len(), total);
    let mut checked = 0usize;
    for contract in root {
        let wgsl: Cow<'static, str> = match contract.name.as_ref() {
            "scene" => Cow::Borrowed(gpu::SHADER),
            #[cfg(feature = "vertex-colors")]
            "scene_vc" => Cow::Borrowed(gpu::vertex_colors::SHADER),
            #[cfg(feature = "vertex-colors")]
            "scene_textured_vc" => Cow::Borrowed(gpu::vertex_colors::TEXTURED_SHADER),
            #[cfg(feature = "debug-draw")]
            "debug_lines" => Cow::Borrowed(vela::debug_draw::DEBUG_LINES_SHADER),
            #[cfg(feature = "hud-images")]
            "hud_image" => Cow::Borrowed(vela::hud::HUD_IMAGE_SHADER),
            #[cfg(feature = "particle-sprites")]
            "sprites" => Cow::Borrowed(gpu::effects::SPRITES_SHADER),
            #[cfg(feature = "gpu-water")]
            "water" => Cow::Borrowed(gpu::effects::WATER_SHADER),
            #[cfg(feature = "gpu-liquid")]
            "liquid" => Cow::Borrowed(gpu::liquid::SHADER),
            #[cfg(feature = "textures")]
            "scene_textured" => Cow::Borrowed(gpu::textures::BUILTIN_SHADER),
            #[cfg(feature = "texture-render-target")]
            "mip_gen" => Cow::Borrowed(gpu::mips::MIP_GEN_SHADER),
            #[cfg(feature = "pbr")]
            "scene_pbr" => Cow::Borrowed(gpu::pbr::SHADER),
            #[cfg(feature = "forward-transmittance")]
            "scene_pbr_transmittance" => Cow::Borrowed(gpu::pbr_hooks::TRANSMITTANCE_SHADER),
            #[cfg(feature = "forward-ao")]
            "forward_ao" => Cow::Borrowed(gpu::ao::FORWARD_AO_SHADER),
            #[cfg(feature = "gpu-skinning")]
            "skinning" => Cow::Borrowed(gpu::skinning::SHADER),
            #[cfg(all(feature = "gpu-skinning", feature = "post"))]
            "deformation" => Cow::Borrowed(vela::lighting::motion::deformation::SHADER),
            #[cfg(feature = "crawler-view")]
            "crawlers" => Cow::Borrowed(vela::crawlers::render::SHADER),
            "instance_scatter" => Cow::Borrowed(gpu::pool::INSTANCE_SCATTER_SHADER),
            #[cfg(feature = "clouds")]
            "cloud_compute" => Cow::Borrowed(gpu::CLOUD_COMPUTE_SHADER),
            #[cfg(feature = "clouds")]
            "cloud_render" => Cow::Borrowed(gpu::CLOUD_RENDER_SHADER),
            #[cfg(feature = "hud")]
            "hud" => {
                let p =
                    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/shaders/hud.glsl");
                shader::compile_glsl_file(p, contract.clone())?.wgsl
            }
            other => return Err(format!("unexpected root contract `{other}`").into()),
        };
        contract.validate_wgsl(&wgsl)?;
        assert_clean_wgsl(&contract.name, &wgsl);
        checked += 1;
    }
    assert_eq!(checked, total);

    #[cfg(feature = "lighting")]
    {
        use vela::lighting::{contracts::all_lighting_contracts, gpu as lg};
        let table = [
            #[cfg(feature = "mip-blur")]
            ("mip_blur", vela::lighting::gpu_mip_blur::SHADER),
            #[cfg(feature = "gpu-crawlers")]
            (
                "crawlers_hdr",
                vela::lighting::gpu_crawlers::CRAWLERS_HDR_SHADER,
            ),
            #[cfg(feature = "hdr-water")]
            ("water_hdr", vela::lighting::gpu_water::WATER_HDR_SHADER),
            #[cfg(feature = "decals")]
            ("decals_hdr", vela::lighting::gpu_decals::DECALS_HDR_SHADER),
            #[cfg(feature = "hdr-liquid")]
            ("liquid_hdr", vela::lighting::gpu_liquid::LIQUID_HDR_SHADER),
            ("forward_lit", lg::FORWARD_LIT_SHADER),
            ("depth_pyramid", lg::DEPTH_PYRAMID_SHADER),
            ("occlusion", lg::OCCLUSION_SHADER),
            ("cluster_cull", lg::CLUSTER_CULL_SHADER),
            ("dag_cull", lg::DAG_CULL_SHADER),
            ("cluster_compact", lg::CLUSTER_COMPACT_SHADER),
            ("instance_cull", lg::INSTANCE_CULL_SHADER),
            ("shadow_depth", lg::SHADOW_DEPTH_SHADER),
            ("prepass", lg::PREPASS_SHADER),
            ("tonemap", lg::TONEMAP_SHADER),
            ("gtao", lg::GTAO_SHADER),
            ("contact_shadows", lg::CONTACT_SHADER),
            ("light_grid", lg::LIGHT_GRID_SHADER),
            ("god_rays", lg::GOD_RAYS_SHADER),
            ("froxel_scatter", lg::FROXEL_SCATTER_SHADER),
            ("froxel_integrate", lg::FROXEL_INTEGRATE_SHADER),
        ];
        let lighting = all_lighting_contracts();
        assert_eq!(lighting.len(), table.len());
        for contract in lighting {
            let wgsl = table
                .iter()
                .find(|(n, _)| *n == contract.name)
                .ok_or("missing lighting WGSL")?
                .1;
            contract.validate_wgsl(wgsl)?;
            assert_clean_wgsl(&contract.name, wgsl);
        }
        #[cfg(feature = "baked-light")]
        {
            use vela::lighting::{baked_contracts as contracts, gpu_baked as shaders};
            for (contract, wgsl) in [
                (
                    contracts::prepass_baked_contract(),
                    shaders::PREPASS_BAKED_SHADER,
                ),
                (
                    contracts::vis_resolve_baked_contract(),
                    shaders::VIS_RESOLVE_BAKED_SHADER,
                ),
            ] {
                contract.validate_wgsl(wgsl)?;
                assert_clean_wgsl(&contract.name, wgsl);
            }
        }
    }
    Ok(())
}

#[cfg(feature = "textures")]
#[test]
fn native_texture_uploads_include_partial_blocks_and_small_mips() -> TestResult {
    use vela::texture::{Texture, TextureLayout, formats::FORMATS};
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    for &format in FORMATS {
        let layout = TextureLayout {
            format,
            size: w::Extent3d {
                width: 12,
                height: 8,
                depth_or_array_layers: 2,
            },
            mip_count: 4,
        };
        let levels = (0..4)
            .map(|mip| layout.level(mip).map(|info| vec![0; info.bytes]))
            .collect::<Result<Vec<_>, _>>()?;
        let texture = Texture::upload(&device, &queue, layout, &levels);
        if device.features().contains(format.required_features()) {
            assert_eq!(texture?.texture.mip_level_count(), 4);
        } else {
            assert!(matches!(
                texture,
                Err(vela::texture::TextureError::UnsupportedFormat(_))
            ));
        }
    }
    queue.submit([]);
    device.poll(w::PollType::wait_indefinitely())?;
    Ok(())
}

#[cfg(feature = "texture-rgba8")]
#[test]
fn shared_geometry_samples_uvs_and_independent_map_layers() -> TestResult {
    use vela::texture::{Texture, TextureLayout};
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let fmt = w::TextureFormat::Rgba8UnormSrgb;
    let layout = TextureLayout {
        size: w::Extent3d {
            width: 2,
            height: 2,
            depth_or_array_layers: 2,
        },
        format: fmt,
        mip_count: 1,
    };
    let pixels: [[u8; 4]; 8] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255; 4],
        [0, 255, 0, 255],
        [0, 255, 0, 255],
        [0, 255, 0, 255],
        [0, 255, 0, 255],
    ];
    let maps = Texture::upload(&device, &queue, layout, &[pixels.as_flattened()])?;
    let mut scene = Scene::new();
    let plane = Geometry::plane_geometry(1., 1.)?;
    let left = scene
        .add("left")
        .at(-0.5, 0., 0.)
        .with(Mesh::new(plane.clone(), 0xffffff).with_base_map(0))
        .id();
    scene
        .add("right")
        .at(0.5, 0., 0.)
        .with(Mesh::new(plane, 0xffffff).with_base_map(1));
    scene
        .add("light")
        .with(HemisphereLight::new(Vec3::ONE, Vec3::ONE, 1.));
    let camera = scene
        .add("cam")
        .at(0., 0., 5.)
        .with(Camera::orthographic(2., 0.1, 10.))
        .id();
    let mut plain = gpu::Renderer::new(&device, fmt, 1);
    let white = render_scene_64(&device, &queue, &mut plain, &mut scene, camera)?;
    assert!(gpu::lock_scene(&plain.scene_gpu).pool.uvs.is_none());
    let mut renderer =
        gpu::Renderer::with_textures_and_scene(&device, fmt, 1, maps, plain.scene_gpu);
    let image = render_scene_64(&device, &queue, &mut renderer, &mut scene, camera)?;
    for (x, y, dominant) in [(8, 40, 0), (24, 40, 1), (8, 24, 2), (40, 40, 1)] {
        let start = (y * 64 + x) * 4;
        let rgb = &image[start..start + 3];
        assert!(
            rgb[dominant] > 140 && rgb[(dominant + 1) % 3] < 100,
            "{x},{y}: {rgb:?}"
        );
    }
    {
        let mut gpu = gpu::lock_scene(&renderer.scene_gpu);
        let capacity = gpu.pool.vertex_capacity;
        assert!(gpu.pool.grow_base_buffers(&device, &queue, capacity, 0));
    }
    assert_eq!(
        render_scene_64(&device, &queue, &mut renderer, &mut scene, camera)?,
        image
    );
    for layer in [None, Some(u32::MAX)] {
        scene.get_mut::<Mesh>(left).ok_or("missing plane")?.base_map = layer;
        let changed = render_scene_64(&device, &queue, &mut renderer, &mut scene, camera)?;
        let p = (40 * 64 + 8) * 4;
        assert_eq!(&changed[p..p + 4], &white[p..p + 4]);
    }
    Ok(())
}

#[cfg(all(feature = "pbr", feature = "texture-rgba8"))]
#[test]
fn standard_maps_and_shared_slot_updates() -> TestResult {
    use vela::texture::{Texture, TextureLayout};
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let fmt = w::TextureFormat::Rgba8UnormSrgb;
    let upload = |pixels: &[[u8; 4]], format| {
        Texture::upload(
            &device,
            &queue,
            TextureLayout {
                format,
                size: w::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: pixels.len() as u32,
                },
                mip_count: 1,
            },
            &[pixels.as_flattened()],
        )
    };
    let colors = upload(&[[255, 0, 0, 128], [0, 255, 0, 255], [0, 0, 255, 255]], fmt)?;
    let linear = upload(
        &[
            [128, 255, 128, 255],
            [0, 255, 255, 255],
            [255, 255, 0, 255],
            [255, 64, 255, 255],
        ],
        w::TextureFormat::Rgba8Unorm,
    )?;
    let red = PbrMaterial {
        base_map: Some(0),
        ..Default::default()
    };
    let green = PbrMaterial {
        base_map: Some(1),
        ..Default::default()
    };
    let mut table = MaterialTable::new(colors.clone(), [red, green]);
    table.normal = Some(colors.clone());
    assert!(table.validate().is_err());
    table.normal = Some(linear.clone());
    table.orm = Some(linear);
    table.emissive = Some(colors);
    let mut renderer = gpu::Renderer::with_materials(&device, fmt, 64, table)?;
    let mut scene = Scene::new();
    let plane = Geometry::plane_geometry(1., 1.)?;
    // Submit near before far, sharing geometry. Blend must reverse their order.
    let front = scene
        .add("front")
        .at(0., 0., 1.)
        .with(Mesh::new(plane.clone(), 0xffffff).with_material_id(0))
        .id();
    scene
        .add("back")
        .with(Mesh::new(plane, 0xffffff).with_material_id(1));
    scene
        .add("sky")
        .with(HemisphereLight::new(Vec3::ONE, Vec3::ZERO, 1.));
    let camera = scene
        .add("cam")
        .at(0., 0., 5.)
        .with(Camera::orthographic(2., 0.1, 10.))
        .id();
    let pixel = |renderer: &mut gpu::Renderer, scene: &mut Scene| -> TestResult<[u8; 3]> {
        let frame = render_scene_64(&device, &queue, renderer, scene, camera)?;
        let i = (32 * 64 + 32) * 4;
        Ok(frame[i..i + 3].try_into()?)
    };
    let update = |renderer: &mut gpu::Renderer, id, entry| -> TestResult {
        assert!(
            renderer
                .pbr
                .as_mut()
                .ok_or("no materials")?
                .set_material(&queue, id, entry)
        );
        Ok(())
    };
    let opaque = pixel(&mut renderer, &mut scene)?;
    assert!(opaque[0] > 100 && opaque[1] < 70, "{opaque:?}");
    let mesh = scene.get_mut::<Mesh>(front).ok_or("front")?;
    mesh.base_map = Some(0);
    mesh.material_id = None;
    assert_eq!(pixel(&mut renderer, &mut scene)?, opaque);
    scene.get_mut::<Mesh>(front).ok_or("front")?.material_id = Some(u32::MAX);
    let scalar = pixel(&mut renderer, &mut scene)?;
    assert_eq!(scalar[0], scalar[1]);
    scene.get_mut::<Mesh>(front).ok_or("front")?.material_id = Some(0);
    update(
        &mut renderer,
        0,
        PbrMaterial {
            alpha: AlphaMode::Mask(0.51),
            ..red
        },
    )?;
    let mask = pixel(&mut renderer, &mut scene)?;
    assert!(mask[1] > 100 && mask[0] < 70, "{mask:?}");
    update(
        &mut renderer,
        0,
        PbrMaterial {
            alpha: AlphaMode::Mask(0.5),
            ..red
        },
    )?;
    assert_eq!(pixel(&mut renderer, &mut scene)?, opaque);
    update(
        &mut renderer,
        0,
        PbrMaterial {
            alpha: AlphaMode::Blend,
            ..red
        },
    )?;
    let blended = pixel(&mut renderer, &mut scene)?;
    assert!(blended[0] > 80 && blended[1] > 80, "{blended:?}");
    update(
        &mut renderer,
        1,
        PbrMaterial {
            alpha: AlphaMode::Blend,
            ..green
        },
    )?;
    assert_eq!(pixel(&mut renderer, &mut scene)?, blended);
    update(
        &mut renderer,
        0,
        PbrMaterial {
            normal_map: Some(0),
            ..red
        },
    )?;
    let normal = pixel(&mut renderer, &mut scene)?;
    assert!(normal[0].abs_diff(opaque[0]) > 12, "{normal:?} {opaque:?}");
    update(
        &mut renderer,
        0,
        PbrMaterial {
            normal_map: Some(0),
            normal_scale: 0.,
            orm_map: Some(1),
            occlusion_strength: 0.,
            ..red
        },
    )?;
    assert_eq!(pixel(&mut renderer, &mut scene)?, opaque);
    update(
        &mut renderer,
        0,
        PbrMaterial {
            orm_map: Some(1),
            emissive_map: Some(2),
            ..red
        },
    )?;
    assert_eq!(pixel(&mut renderer, &mut scene)?, [0; 3]);
    let mesh = scene.get_mut::<Mesh>(front).ok_or("front")?;
    mesh.material.emissive = Vec3::ONE;
    let glow = pixel(&mut renderer, &mut scene)?;
    assert!(glow[2] > 160 && glow[0] == 0 && glow[1] == 0, "{glow:?}");
    let mesh = scene.get_mut::<Mesh>(front).ok_or("front")?;
    mesh.material.emissive = Vec3::ZERO;
    mesh.material.metalness = 1.;
    mesh.material.roughness = 1.;
    scene
        .add("sun")
        .at(0., 0., 5.)
        .with(DirectionalLight::new(Vec3::ONE, 1.).with_shadows(true));
    let mut samples = [[0; 3]; 3];
    for (layer, sample) in [u32::MAX, 2, 3].into_iter().zip(&mut samples) {
        update(
            &mut renderer,
            0,
            PbrMaterial {
                orm_map: Some(layer),
                ..red
            },
        )?;
        *sample = pixel(&mut renderer, &mut scene)?;
    }
    assert_ne!(samples[0], samples[1], "metallic");
    assert_ne!(samples[0], samples[2], "roughness");

    // Move the caster out of the center pixel's line of sight but keep it
    // between the receiver and a diagonal sun. Only shadow coverage can change.
    scene.transform_mut(front)?.position = Vec3::new(1., 0., 1.);
    let sun = scene.iter::<DirectionalLight>().next().ok_or("sun")?.0;
    scene.transform_mut(sun)?.position = Vec3::new(5., 0., 5.);
    update(&mut renderer, 1, green)?;
    update(&mut renderer, 0, red)?;
    let shadowed = pixel(&mut renderer, &mut scene)?;
    update(
        &mut renderer,
        0,
        PbrMaterial {
            alpha: AlphaMode::Mask(0.51),
            ..red
        },
    )?;
    let lit = pixel(&mut renderer, &mut scene)?;
    assert!(lit[1] > shadowed[1], "masked {lit:?}, opaque {shadowed:?}");
    update(
        &mut renderer,
        0,
        PbrMaterial {
            alpha: AlphaMode::Blend,
            ..red
        },
    )?;
    assert_eq!(pixel(&mut renderer, &mut scene)?, lit);
    Ok(())
}

#[test]
fn tsl_snapshots_and_bounded_expression_growth() -> TestResult {
    let contract = ShaderContract::new("snapshot")
        .storage_rw(0, 0, "values", StageMask::COMPUTE, Some(4))
        .storage_atomic(0, 1, "stats", StageMask::COMPUTE)
        .compute_entry("run", [1, 1, 1]);
    let shader = tsl::compile(contract, |p| {
        let values = p.storage_rw(0, 0, "values", "u32");
        let stats = p.storage_rw(0, 1, "stats", "atomic<u32>");
        p.compute("run", [1, 1, 1], |_| {
            let mut x: Uint = values.load(uint(0));
            values.store(uint(0), uint(7));
            for _ in 0..20 {
                x = x * x + x;
            }
            let old = stats.atomic_add(uint(0), uint(1));
            let _ = stats.atomic_add(uint(1), uint(2));
            for _ in 0..256 {
                x = x + uint(1);
            }
            values.store(uint(1), x + old + old);
        });
    })?;
    assert_eq!(shader.wgsl.matches("atomicAdd(").count(), 2);
    assert!(shader.wgsl.len() < 10000);
    assert_clean_wgsl("snapshot", &shader.wgsl);
    Ok(())
}

#[test]
fn glsl_and_tsl_common_contract_gpu_parity() -> TestResult {
    let contract = ShaderContract::new("parity_compute")
        .uniform(0, 0, "cfg", StageMask::COMPUTE, Some(16))
        .storage_ro(0, 1, "input_vals", StageMask::COMPUTE, Some(4))
        .storage_rw(0, 2, "output_vals", StageMask::COMPUTE, Some(4))
        .storage_atomic(0, 3, "stats", StageMask::COMPUTE)
        .compute_entry("reset", [1, 1, 1])
        .compute_entry("reduce", [64, 1, 1]);

    let glsl_c = compile_glsl_str(
        PARITY_COMPUTE_GLSL,
        &[("math_util.glsl", PARITY_HEADER_GLSL)],
        contract.clone(),
    )?;
    assert!(glsl_c.wgsl.contains("workgroupBarrier()"));
    assert!(glsl_c.wgsl.contains("atomicAdd") && glsl_c.wgsl.contains("atomicMax"));
    assert!(glsl_c.wgsl.contains("atomicLoad") && glsl_c.wgsl.contains("atomicStore"));
    assert_clean_wgsl("parity_compute_glsl", &glsl_c.wgsl);

    let (mut cse_same, mut cse_hits) = (false, 0u32);
    let tsl_c = tsl::compile(contract.clone(), |prog| {
        prog.wgsl_decl("struct Cfg { count: u32, scale: u32, bias: u32, iters: u32 }");
        let cfg = prog.uniform_struct(0, 0, "cfg", "Cfg");
        let input_vals = prog.storage_ro(0, 1, "input_vals", "u32");
        let output_vals = prog.storage_rw(0, 2, "output_vals", "u32");
        let stats = prog.storage_rw(0, 3, "stats", "atomic<u32>");
        let wg_sum = tsl::StorageRef {
            id: prog.workgroup_var("wg_sum", "array<atomic<u32>, 1>"),
            name: Cow::Borrowed("wg_sum"),
        };
        prog.compute("reset", [1, 1, 1], |_| {
            for s in 0..3u32 {
                stats.atomic_store(uint(s), uint(0));
            }
        });
        prog.compute("reduce", [64, 1, 1], |b| {
            let (idx, lid) = (b.global_invocation_id().x(), b.local_invocation_index());
            if_(lid.eq(uint(0)), || wg_sum.atomic_store(uint(0), uint(0)));
            workgroup_barrier();
            let (count, scale, bias, iters): (Uint, Uint, Uint, Uint) = (
                cfg.field("count"),
                cfg.field("scale"),
                cfg.field("bias"),
                cfg.field("iters"),
            );
            let _dead = uint(0xDEAD_BEEF) + uint(42);
            let (k1, k2) = (scale * bias + uint(3), scale * bias + uint(3));
            cse_same = k1.0 == k2.0;
            cse_hits = tsl::with_arena(|a| a.cse_hits);
            if_(idx.lt(count), || {
                let v: Uint = input_vals.load(idx);
                let acc = uint(0).to_var_named("acc");
                loop_range(uint(0), iters, |i| acc.add_assign(v * scale + k1 + i));
                if_((idx & uint(1)).eq(uint(0)), || acc.add_assign(k2));
                let val = acc.get();
                output_vals.store(idx, val);
                let _ = wg_sum.atomic_add(uint(0), val).to_var_named("wg_p");
                let _ = stats.atomic_max(uint(1), val).to_var_named("mx_p");
            });
            workgroup_barrier();
            if_(lid.eq(uint(0)), || {
                let total = wg_sum.atomic_load(uint(0)).to_var_named("tot");
                let _ = stats.atomic_add(uint(0), total.get()).to_var_named("sm_p");
                let snap = stats.atomic_load(uint(0)).to_var_named("snap");
                stats.atomic_store(uint(2), snap.get() + uint(1));
            });
        });
    })?;
    assert!(
        cse_same
            && cse_hits > 0
            && tsl_c.wgsl.contains("let _t")
            && !tsl_c.wgsl.contains("3735928559")
    );
    assert!(tsl_c.wgsl.contains("for (var ") && tsl_c.wgsl.contains("if ("));
    assert_clean_wgsl("parity_compute_tsl", &tsl_c.wgsl);

    let lighting_inc = [("lighting.glsl", shader::LIGHTING_GLSL)];
    let glsl_s = compile_glsl_str(ANIMATED_SCENE_GLSL, &lighting_inc, shader::scene_contract())?;
    let node_mat = NodeMaterial::standard()
        .position_node(|v| {
            let wave = (v.position_local.x() * 2.0 + v.time).sin() * 0.12;
            vec3(
                v.position_local.x(),
                v.position_local.y() + wave,
                v.position_local.z(),
            )
        })
        .emissive_node(|m| {
            let ndv = m.normal_world.dot(m.view_dir).clamp(float(0.0), float(1.0));
            m.base_color * (m.time.sin() * 0.25 + 0.75) * (ndv * 0.6 + 0.4)
        });
    let tsl_s = node_mat.compile()?;
    assert_clean_wgsl("animated_scene_glsl", &glsl_s.wgsl);
    assert_clean_wgsl("animated_scene_tsl", &tsl_s.wgsl);

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let bgl = shader::bind_group_layout_from_contract(&device, &contract, 0, None);
    let inputs: Vec<u32> = (0..64u32).map(|i| i * 3 + 5).collect();
    let cfg = [64u32, 2, 7, 4];
    let expected_out: Vec<u32> = inputs
        .iter()
        .enumerate()
        .map(|(idx, &v)| {
            let k = cfg[1] * cfg[2] + 3;
            let acc: u32 = (0..cfg[3]).map(|i| v * cfg[1] + k + i).sum();
            if (idx & 1) == 0 { acc + k } else { acc }
        })
        .collect();
    let sum: u32 = expected_out.iter().copied().sum();
    let expected_stats = vec![
        sum,
        expected_out.iter().copied().max().unwrap_or(0),
        sum + 1,
    ];

    let (g_out, g_stats) = run_parity_compute(&device, &queue, &bgl, &glsl_c, &inputs, cfg)?;
    let (t_out, t_stats) = run_parity_compute(&device, &queue, &bgl, &tsl_c, &inputs, cfg)?;
    assert_eq!((&g_out, &g_stats), (&expected_out, &expected_stats));
    assert_eq!((&t_out, &t_stats), (&expected_out, &expected_stats));

    let mut scene = Scene::new();
    scene.background = Color::hex(0x102030);
    scene
        .add("box")
        .with(Mesh::new(Geometry::box_geometry(2., 2., 2.)?, 0xe09040));
    let camera = scene
        .add("cam")
        .at(0., 0., 5.)
        .with(Camera::perspective(50., 0.1, 100.))
        .id();

    let fmt = w::TextureFormat::Rgba8UnormSrgb;
    let mut r_glsl = gpu::Renderer::with_glsl(&device, fmt, 1, ANIMATED_SCENE_GLSL, &lighting_inc)?;
    let mut r_tsl = gpu::Renderer::with_node_material(&device, fmt, 1, &node_mat)?;
    r_glsl.time_seconds = 0.75;
    r_tsl.time_seconds = 0.75;
    let px_glsl = render_scene_64(&device, &queue, &mut r_glsl, &mut scene, camera)?;
    let px_tsl = render_scene_64(&device, &queue, &mut r_tsl, &mut scene, camera)?;
    let c = (32 * 64 + 32) * 4;
    assert!(
        px_glsl[c] > 80 && px_tsl[c] > 80,
        "center={:?} vs {:?}",
        &px_glsl[c..c + 4],
        &px_tsl[c..c + 4]
    );
    for (i, (&a, &b)) in px_glsl.iter().zip(&px_tsl).enumerate() {
        assert!(
            (i32::from(a) - i32::from(b)).abs() <= 2,
            "pixel byte {i}: GLSL={a} vs TSL={b}"
        );
    }
    // Emission alone does not exercise the GGX fit or multiscatter gain.
    let mut lit = Scene::new();
    let mut mesh = Mesh::new(Geometry::sphere_geometry(1., 32, 16)?, 0xe09040);
    mesh.material.roughness = 0.9;
    mesh.material.metalness = 1.;
    lit.add("sphere").with(mesh);
    lit.add("sky")
        .with(HemisphereLight::new(Vec3::ONE, Vec3::splat(0.1), 1.));
    lit.add("sun")
        .at(1., 2., 4.)
        .with(DirectionalLight::new(Vec3::ONE, 2.));
    let cam = lit
        .add("eye")
        .at(0., 0., 4.)
        .with(Camera::perspective(50., 0.1, 100.))
        .id();
    let mut standard = gpu::Renderer::new(&device, fmt, 1);
    let mut nodes = gpu::Renderer::with_node_material(&device, fmt, 1, &NodeMaterial::standard())?;
    let expected = render_scene_64(&device, &queue, &mut standard, &mut lit, cam)?;
    let got = render_scene_64(&device, &queue, &mut nodes, &mut lit, cam)?;
    assert!(expected[c] > 80);
    let worst = got.iter().zip(expected).map(|(a, b)| a.abs_diff(b)).max();
    assert!(
        worst.is_some_and(|d| d <= 2),
        "lit material delta {worst:?}"
    );
    Ok(())
}

#[test]
fn shader_contract_rejects_invalid_glsl_and_mismatches() -> TestResult {
    let basic = || ShaderContract::new("err_check").compute_entry("main", [1, 1, 1]);
    let expanded = shader::glsl::preprocess_str(
        "/*\n#include \"missing\"\n*/\n#if 0\n#include \"missing\"\n#else\n#include \"a\" // active\n#endif",
        &[("a", "const float ok = 1.0;")],
    )?;
    assert!(expanded.source.contains("const float ok"));
    let attributes =
        "@vertex fn vs(@location(0) n: u32) -> @builtin(position) vec4f {return vec4f(f32(n));}";
    let vertex = ShaderContract::new("input").vertex_entry("vs");
    assert!(vertex.validate_wgsl(attributes).is_err());
    for (format, offset, valid) in [
        (shader::AttrFormat::Float32, 0, false),
        (shader::AttrFormat::Uint32, 4, false),
        (shader::AttrFormat::Uint32, 0, true),
    ] {
        let contract = vertex.clone().vertex_stream(
            0,
            4,
            shader::VertexStep::Vertex,
            &[shader::VertexAttrSpec {
                location: 0,
                offset,
                format,
            }],
        );
        assert_eq!(contract.validate_wgsl(attributes).is_ok(), valid);
    }
    let cycle = compile_glsl_str(
        "#version 450\n#include \"a.glsl\"\n",
        &[
            ("a.glsl", "#include \"b.glsl\"\n"),
            ("b.glsl", "#include \"a.glsl\"\n"),
        ],
        basic(),
    );
    assert!(
        matches!(cycle, Err(ShaderError::IncludeCycle(_))),
        "{cycle:?}"
    );
    let missing = compile_glsl_str("#version 450\n#include \"nope.glsl\"\n", &[], basic());
    assert!(
        matches!(missing, Err(ShaderError::MissingInclude(_))),
        "{missing:?}"
    );
    let parse = compile_glsl_str(
        "#version 450\nlayout(local_size_x = 1) in;\nvoid main() { uint x = ; }\n",
        &[],
        basic(),
    );
    assert!(
        matches!(parse, Err(ShaderError::GlslParse { .. })),
        "{parse:?}"
    );
    let wrong_ubo = compile_glsl_str(
        "#version 450\nlayout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;\n\
         layout(std140, set = 0, binding = 0) uniform U { vec4 a; } u;\n\
         layout(std430, set = 0, binding = 1) buffer O { float o[]; };\nvoid main() { o[0] = u.a.x; }\n",
        &[],
        ShaderContract::new("ubo_size")
            .uniform(0, 0, "u", StageMask::COMPUTE, Some(32))
            .storage_rw(0, 1, "o", StageMask::COMPUTE, Some(4))
            .compute_entry("main", [1, 1, 1]),
    );
    assert!(
        matches!(wrong_ubo, Err(ShaderError::ContractMismatch(_))),
        "{wrong_ubo:?}"
    );
    let missing_ep = ShaderContract::new("missing_ep")
        .compute_entry("expected_entry", [1, 1, 1])
        .validate_wgsl("@compute @workgroup_size(1, 1, 1) fn other_entry() {}");
    assert!(
        matches!(missing_ep, Err(ShaderError::ContractMismatch(_))),
        "{missing_ep:?}"
    );
    let wrong_wg = compile_glsl_str(
        "#version 450\nlayout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;\nvoid main() {}\n",
        &[],
        ShaderContract::new("bad_wg").compute_entry("main", [64, 1, 1]),
    );
    assert!(
        matches!(wrong_wg, Err(ShaderError::ContractMismatch(_))),
        "{wrong_wg:?}"
    );
    let undeclared = compile_glsl_str(
        "#version 450\nlayout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;\n\
         layout(std430, set = 0, binding = 5) buffer Rogue { uint r[]; };\nvoid main() { r[0] = 1u; }\n",
        &[],
        basic(),
    );
    assert!(
        matches!(undeclared, Err(ShaderError::ContractMismatch(_))),
        "{undeclared:?}"
    );
    Ok(())
}

#[test]
fn glsl_switch_return_parallax_reflection_and_common_material_preview() -> TestResult {
    use naga::{
        back,
        proc::{BoundsCheckPolicies, BoundsCheckPolicy},
        valid::{Capabilities, ValidationFlags, Validator},
    };
    use vela::shader::{PARALLAX_GLSL, ShaderContract, StageMask, compile_glsl_str};

    let check_all_backends = |label: &str, wgsl: &str| -> TestResult {
        let module = naga::front::wgsl::parse_str(wgsl)
            .map_err(|e| format!("{label} WGSL parse: {}", e.emit_to_string(wgsl)))?;
        let info = Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .map_err(|e| format!("{label} validate: {e}"))?;
        let _ = back::spv::write_vec(&module, &info, &back::spv::Options::default(), None)
            .map_err(|e| format!("{label} SPV: {e}"))?;
        let _ = back::msl::write_string(
            &module,
            &info,
            &back::msl::Options {
                bounds_check_policies: BoundsCheckPolicies {
                    index: BoundsCheckPolicy::ReadZeroSkipWrite,
                    buffer: BoundsCheckPolicy::ReadZeroSkipWrite,
                    image_load: BoundsCheckPolicy::ReadZeroSkipWrite,
                    binding_array: BoundsCheckPolicy::ReadZeroSkipWrite,
                },
                ..Default::default()
            },
            &back::msl::PipelineOptions::default(),
        )
        .map_err(|e| format!("{label} MSL: {e}"))?;
        let _ = back::hlsl::Writer::new(
            String::new(),
            &back::hlsl::Options::default(),
            &back::hlsl::PipelineOptions::default(),
        )
        .write(&module, &info, None)
        .map_err(|e| format!("{label} HLSL: {e}"))?;
        Ok(())
    };

    // 1. Lookup `switch` with `case N: return ...; default: return ...;` translates cleanly across backends.
    let switch_glsl = r#"#version 450
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(std430, set = 0, binding = 0) buffer Out { uint values[]; };
uint lookup(uint k) {
    switch (k) {
        case 0u: return 10u;
        case 1u: return 20u;
        case 2u: return 30u;
        default: return 99u;
    }
}
void main() {
    values[gl_GlobalInvocationID.x] = lookup(gl_GlobalInvocationID.x);
}
"#;
    let sw_compiled = compile_glsl_str(
        switch_glsl,
        &[],
        ShaderContract::new("switch_lookup")
            .storage_rw(0, 0, "out", StageMask::COMPUTE, Some(4))
            .compute_entry("main", [1, 1, 1]),
    )?;
    check_all_backends("switch_lookup", &sw_compiled.wgsl)?;

    // 2. CompiledShader member-offset reflection detects swapped lanes and generates Rust offset constants.
    let reflect_glsl = r#"#version 450
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(std140, set = 0, binding = 0) uniform MaterialBlock {
    vec4 albedo_rough;
    vec4 metal_ao;
    vec4 coat_params;
} mat;
layout(std430, set = 0, binding = 1) buffer Out { vec4 dst[]; };
void main() {
    dst[0] = mat.albedo_rough + mat.metal_ao + mat.coat_params;
}
"#;
    let ref_compiled = compile_glsl_str(
        reflect_glsl,
        &[],
        ShaderContract::new("reflect_test")
            .uniform(0, 0, "mat", StageMask::COMPUTE, Some(48))
            .storage_rw(0, 1, "dst", StageMask::COMPUTE, Some(16))
            .compute_entry("main", [1, 1, 1]),
    )?;
    assert_eq!(ref_compiled.member_offset(0, 0, "albedo_rough"), Some(0));
    assert_eq!(ref_compiled.member_offset(0, 0, "metal_ao"), Some(16));
    assert_eq!(ref_compiled.member_offset(0, 0, "coat_params"), Some(32));
    ref_compiled.assert_member_offsets(
        0,
        0,
        &[("albedo_rough", 0), ("metal_ao", 16), ("coat_params", 32)],
    )?;
    assert!(
        ref_compiled
            .assert_member_offsets(0, 0, &[("metal_ao", 0), ("albedo_rough", 16)])
            .is_err(),
        "swapped equal-sized lanes must fail assert_member_offsets"
    );
    let block = ref_compiled.block(0, 0).ok_or("missing reflected block")?;
    assert_eq!(ref_compiled.member_size(0, 0, "metal_ao"), Some(16));
    block.assert_member_layouts(&[
        ("albedo_rough", 0, 16),
        ("metal_ao", 16, 16),
        ("coat_params", 32, 16),
    ])?;
    ref_compiled.assert_member_layouts(
        0,
        0,
        &[
            ("albedo_rough", 0, 16),
            ("metal_ao", 16, 16),
            ("coat_params", 32, 16),
        ],
    )?;
    let rs = block.generate_offsets_rs("MAT_");
    assert!(rs.contains("pub const MAT_ALBEDO_ROUGH: u32 = 0;"));
    assert!(rs.contains("pub const MAT_METAL_AO: u32 = 16;"));
    assert!(rs.contains("pub const MAT_COAT_PARAMS: u32 = 32;"));

    // 2b. Shortening a middle std140 vec4 lane to vec3 leaves offsets 0/16/32 and total span 48
    // unchanged, so assert_member_offsets passes while assert_member_layouts catches size 12 != 16.
    let narrowed_glsl = r#"#version 450
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(std140, set = 0, binding = 0) uniform MaterialBlock {
    vec4 albedo_rough;
    vec3 metal_ao;
    vec4 coat_params;
} mat;
layout(std430, set = 0, binding = 1) buffer Out { vec4 dst[]; };
void main() {
    dst[0] = mat.albedo_rough + vec4(mat.metal_ao, 0.0) + mat.coat_params;
}
"#;
    let narrowed = compile_glsl_str(
        narrowed_glsl,
        &[],
        ShaderContract::new("reflect_narrowed")
            .uniform(0, 0, "mat", StageMask::COMPUTE, Some(48))
            .storage_rw(0, 1, "dst", StageMask::COMPUTE, Some(16))
            .compute_entry("main", [1, 1, 1]),
    )?;
    narrowed.assert_member_offsets(
        0,
        0,
        &[("albedo_rough", 0), ("metal_ao", 16), ("coat_params", 32)],
    )?;
    let narrow_block = narrowed.block(0, 0).ok_or("missing narrowed block")?;
    assert_eq!(narrow_block.size, 48);
    assert_eq!(narrow_block.member_size("metal_ao"), Some(12));
    let narrow_err = narrow_block
        .assert_member_layouts(&[
            ("albedo_rough", 0, 16),
            ("metal_ao", 16, 16),
            ("coat_params", 32, 16),
        ])
        .err()
        .ok_or("narrowed vec3 lane must fail assert_member_layouts")?
        .to_string();
    assert!(
        narrow_err.contains("@group(0) @binding(0)")
            && narrow_err.contains("metal_ao")
            && narrow_err.contains("16")
            && narrow_err.contains("12"),
        "unexpected layout error: {narrow_err}"
    );
    assert!(
        narrowed
            .assert_member_layouts(0, 0, &[("metal_ao", 16, 16)])
            .is_err()
    );

    // 2c. TSL compile and CompiledShader::from_wgsl populate reflected layouts in a single parse.
    let tsl_compiled = NodeMaterial::standard().compile()?;
    assert!(tsl_compiled.block(0, 0).is_some());
    assert!(tsl_compiled.block(0, 3).is_some());
    let from_wgsl =
        CompiledShader::from_wgsl(vela::shader::scene_contract(), tsl_compiled.wgsl.clone())?;
    assert_eq!(from_wgsl.layouts, tsl_compiled.layouts);

    // 3. Binding-free `parallax.glsl` helper compiles and translates across all Naga backends.
    let parallax_glsl = format!(
        r#"#version 450
#ifdef ENTRY_vertex
layout(location = 0) out vec2 v_uv;
void main() {{
    vec2 p = vec2(float((gl_VertexIndex & 1) * 4 - 1), float(((gl_VertexIndex >> 1) & 1) * 4 - 1));
    v_uv = p * 0.5 + 0.5;
    gl_Position = vec4(p, 0.0, 1.0);
}}
#endif
#ifdef ENTRY_fragment
layout(set = 0, binding = 0) uniform texture2D h_tex;
layout(set = 0, binding = 1) uniform sampler h_samp;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_color;
{PARALLAX_GLSL}
void main() {{
    vec2 dx = dFdx(v_uv);
    vec2 dy = dFdy(v_uv);
    vec3 hit = height_ray_march(h_tex, h_samp, vec4(1.0, 0.0, 0.0, 0.0), v_uv, dx, dy, normalize(vec3(0.3, 0.2, 0.9)), 0.05, 8);
    float s = height_ray_shadow(h_tex, h_samp, vec4(1.0, 0.0, 0.0, 0.0), hit.xy, hit.z, dx, dy, normalize(vec3(0.4, 0.3, 0.85)), 0.05, 6);
    o_color = vec4(hit, s);
}}
#endif
"#
    );
    let px_compiled = compile_glsl_str(
        &parallax_glsl,
        &[],
        ShaderContract::new("parallax_helper_test")
            .texture_2d(0, 0, "h_tex", StageMask::FRAGMENT, true)
            .sampler(0, 1, "h_samp", StageMask::FRAGMENT)
            .vertex_entry("vertex")
            .fragment_entry("fragment"),
    )?;
    check_all_backends("parallax_helper", &px_compiled.wgsl)?;

    // 4. Fullscreen procedural material preview using `vela_lighting::shader_include_dir()` + `common.glsl` + `ggx_interval`.
    #[cfg(feature = "lighting")]
    {
        use vela::shader::{compile_preprocessed, preprocess_str_with_includes};
        let preview_glsl = r#"#version 450
#ifdef ENTRY_vertex
layout(location = 0) out vec2 v_uv;
void main() {
    vec2 p = vec2(float((gl_VertexIndex & 1) * 4 - 1), float(((gl_VertexIndex >> 1) & 1) * 4 - 1));
    v_uv = p * 0.5 + 0.5;
    gl_Position = vec4(p, 0.0, 1.0);
}
#endif
#ifdef ENTRY_fragment
#include "common.glsl"
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_color;
void main() {
    vec3 n = normalize(vec3(v_uv * 2.0 - 1.0, 1.0));
    vec3 v = vec3(0.0, 0.0, 1.0);
    vec3 l = normalize(vec3(0.4, 0.6, 0.7));
    vec3 albedo = vec3(0.7, 0.25, 0.18);
    vec3 f0 = vec3(0.04);
    float rough = 0.3;
    float nv = clamp(dot(n, v), 0.001, 1.0);
    BrdfEnergy energy = brdf_energy(albedo, f0, nv, rough);
    BrdfSplit split = eval_pbr_split(energy, f0, rough, n, v, l);
    vec3 ao = ao_multibounce(0.85, albedo);
    float window_w = ggx_interval(0.35, 0.15, rough * rough);
    vec3 radiance = (split.diffuse + split.specular) * 2.5
        + energy.diffuse * ao * 0.2
        + energy.specular * window_w * 0.5;
    o_color = vec4(tonemap(radiance), 1.0);
}
#endif
"#;
        let include_dir = vela::lighting::shader_include_dir();
        let pre = preprocess_str_with_includes(preview_glsl, &[std::path::Path::new(include_dir)])?;
        let mat_compiled = compile_preprocessed(
            pre,
            ShaderContract::new("material_preview")
                .vertex_entry("vertex")
                .fragment_entry("fragment"),
        )?;
        check_all_backends("material_preview", &mat_compiled.wgsl)?;
    }

    Ok(())
}

#[cfg(all(feature = "vertex-colors", feature = "texture-rgba8"))]
#[test]
fn vertex_colors_modulate_textures_and_leave_plain_meshes_white() -> TestResult {
    use vela::texture::{Texture, TextureLayout};
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let maps = Texture::upload(
        &device,
        &queue,
        TextureLayout {
            size: w::Extent3d::default(),
            format,
            mip_count: 1,
        },
        &[&[255, 255, 0, 255]],
    )?;
    let mut scene = Scene::new();
    let plane = Geometry::plane_geometry(1., 1.)?;
    let left = scene
        .add("left")
        .at(-0.5, 0., 0.)
        .with(Mesh::new(plane.clone(), 0xffffff).with_base_map(0))
        .id();
    scene
        .add("right")
        .at(0.5, 0., 0.)
        .with(Mesh::new(plane.clone(), 0xffffff));
    scene
        .add("sky")
        .with(HemisphereLight::new(Vec3::ONE, Vec3::ONE, 1.));
    let camera = scene
        .add("camera")
        .at(0., 0., 5.)
        .with(Camera::orthographic(2., 0.1, 10.))
        .id();
    let mut renderer = gpu::Renderer::with_textures(&device, format, 1, maps);
    let plain = render_scene_64(&device, &queue, &mut renderer, &mut scene, camera)?;
    assert!(renderer.vertex_colors.is_none());
    let tinted = plane.with_colors(vec![[0., 1., 1., 1.]; 4])?;
    scene
        .get_mut::<Mesh>(left)
        .ok_or("left")?
        .set_geometry(tinted.clone());
    let image = render_scene_64(&device, &queue, &mut renderer, &mut scene, camera)?;
    {
        let mut gpu = gpu::lock_scene(&renderer.scene_gpu);
        let capacity = gpu.pool.vertex_capacity;
        assert!(gpu.pool.grow_base_buffers(&device, &queue, capacity, 0));
    }
    for _ in 0..1025 {
        scene
            .add("offscreen")
            .at(50., 0., 0.)
            .with(Mesh::new(plane.clone(), 0xffffff));
    }
    for _ in 0..20 {
        scene.transform_mut(left)?.position.x = -12.;
        render_scene_64(&device, &queue, &mut renderer, &mut scene, camera)?;
        assert!(!renderer.color.has_vertex_colors);
        scene.transform_mut(left)?.position.x = -0.5;
        assert_eq!(
            render_scene_64(&device, &queue, &mut renderer, &mut scene, camera)?,
            image
        );
    }
    assert!(gpu::lock_scene(&renderer.scene_gpu).instances.capacity > 1024);
    assert!(
        renderer
            .textures
            .as_ref()
            .is_some_and(|t| t.ids.size() > 1024)
    );
    assert_eq!(renderer.color_pipeline_builds, 1);
    let p = (32 * 64 + 16) * 4;
    let rgb = &image[p..p + 3];
    assert!(rgb[0] < 100 && rgb[1] > 140 && rgb[2] < 100, "{rgb:?}");
    let q = p + 32 * 4;
    assert_eq!(&image[q..q + 4], &plain[q..q + 4]);
    let mut solid = gpu::Renderer::with_gpu_scene(&device, format, 1, renderer.scene_gpu.clone());
    let cyan = render_scene_64(&device, &queue, &mut solid, &mut scene, camera)?;
    assert!(cyan[p] < 100 && cyan[p + 1] > 140 && cyan[p + 2] > 140);
    #[cfg(feature = "virtual-geometry")]
    {
        let dag = tinted.virtualized(16)?;
        assert!(dag.dag().is_some());
        scene.get_mut::<Mesh>(left).ok_or("left")?.set_geometry(dag);
        for _ in 0..2 {
            assert_eq!(
                render_scene_64(&device, &queue, &mut renderer, &mut scene, camera)?,
                plain
            );
        }
    }
    scene
        .get_mut::<Mesh>(left)
        .ok_or("left")?
        .set_geometry(plane);
    assert_eq!(
        render_scene_64(&device, &queue, &mut renderer, &mut scene, camera)?,
        plain
    );
    assert!(!renderer.color.has_vertex_colors);
    assert_eq!(renderer.color_pipeline_builds, 1);
    Ok(())
}
