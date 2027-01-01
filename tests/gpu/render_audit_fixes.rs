//! Regression tests for P0 renderer, parallax occupancy, render-method, and C240/C276 fixes.
#![cfg(all(feature = "gpu", not(target_arch = "wasm32")))]

#[cfg(any(
    feature = "glsl",
    all(
        feature = "post",
        feature = "hdr-transparency",
        feature = "texture-rgba8"
    ),
    all(feature = "parallax", feature = "texture-rgba8"),
    all(
        feature = "render-hybrid",
        feature = "clustered-lights",
        feature = "hdr-transparency",
        feature = "texture-rgba8"
    )
))]
use crate::support::{self, read_pixels};
use anyhow::{Result, ensure};
#[cfg(any(
    feature = "glsl",
    all(
        feature = "post",
        feature = "hdr-transparency",
        feature = "texture-rgba8"
    ),
    all(feature = "parallax", feature = "texture-rgba8"),
    all(
        feature = "render-hybrid",
        feature = "clustered-lights",
        feature = "hdr-transparency",
        feature = "texture-rgba8"
    )
))]
use std::sync::{Arc, Mutex, PoisonError};
#[cfg(any(
    feature = "glsl",
    all(
        feature = "post",
        feature = "hdr-transparency",
        feature = "texture-rgba8"
    ),
    all(feature = "parallax", feature = "texture-rgba8"),
    all(
        feature = "render-hybrid",
        feature = "clustered-lights",
        feature = "hdr-transparency",
        feature = "texture-rgba8"
    )
))]
use vela::gpu::wgpu as w;
use vela::{gpu, prelude::*};

#[cfg(any(
    feature = "glsl",
    all(
        feature = "post",
        feature = "hdr-transparency",
        feature = "texture-rgba8"
    ),
    all(feature = "parallax", feature = "texture-rgba8"),
    all(
        feature = "render-hybrid",
        feature = "clustered-lights",
        feature = "hdr-transparency",
        feature = "texture-rgba8"
    )
))]
pub fn record_uncaptured_errors(device: &w::Device) -> Arc<Mutex<Vec<String>>> {
    let errors = Arc::new(Mutex::new(Vec::<String>::new()));
    let sink = errors.clone();
    device.on_uncaptured_error(Arc::new(move |err| {
        sink.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(err.to_string());
    }));
    errors
}

#[cfg(any(
    all(
        feature = "surface-shader",
        feature = "glsl",
        feature = "render-hybrid",
        feature = "texture-rgba8"
    ),
    all(
        feature = "render-hybrid",
        feature = "clustered-lights",
        feature = "hdr-transparency",
        feature = "texture-rgba8"
    )
))]
pub fn psnr_rgb(a: &[u8], b: &[u8]) -> f64 {
    let mut sq = 0.0_f64;
    let mut n = 0_u64;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for c in 0..3 {
            let d = f64::from(pa[c]) - f64::from(pb[c]);
            sq += d * d;
            n += 1;
        }
    }
    if n == 0 || sq <= 0.0 {
        return 100.0;
    }
    let mse = sq / n as f64;
    10.0 * ((255.0 * 255.0) / mse).log10()
}

/// C240: custom GLSL shaders omitting shadow map & shadow sampler bindings must work with
/// `Renderer::with_glsl` without a bind-group layout mismatch validation error.
#[cfg(feature = "glsl")]
#[test]
pub fn custom_glsl_omitting_shadows_renders_without_validation_error() -> Result<()> {
    const NO_SHADOW_GLSL: &str = r#"#version 450
layout(std140, set = 0, binding = 0) uniform Frame {
    mat4 clip; mat4 shadow; vec4 eye; vec4 parallel;
    vec4 sun; vec4 radiance; vec4 sky; vec4 ground;
} frame;
struct Instance { vec4 a; vec4 b; vec4 c; vec4 base; vec4 glow; };
layout(std430, set = 0, binding = 3) readonly buffer InstancesBuf { Instance instances[]; };
vec3 xform(vec3 p, Instance inst) {
    vec4 p4 = vec4(p, 1.0);
    return vec3(dot(inst.a, p4), dot(inst.b, p4), dot(inst.c, p4));
}
#ifdef ENTRY_depth
layout(location = 0) in vec3 i_p;
layout(location = 2) in uint i_row;
void main() {
    Instance inst = instances[i_row & 0x03ffffffu];
    gl_Position = frame.shadow * vec4(xform(i_p, inst), 1.0);
}
#endif
#ifdef ENTRY_vertex
layout(location = 0) in vec3 i_p;
layout(location = 1) in vec3 i_n;
layout(location = 2) in uint i_row;
layout(location = 0) flat out vec3 v_color;
void main() {
    Instance inst = instances[i_row & 0x03ffffffu];
    gl_Position = frame.clip * vec4(xform(i_p, inst), 1.0);
    v_color = inst.base.rgb;
}
#endif
#ifdef ENTRY_fragment
layout(location = 0) flat in vec3 v_color;
layout(location = 0) out vec4 o_color;
void main() {
    o_color = vec4(v_color, 1.0);
}
#endif
"#;

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let errors = record_uncaptured_errors(&device);
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let mut renderer = gpu::Renderer::with_glsl(&device, format, 64, NO_SHADOW_GLSL, &[])?;

    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    scene
        .add("quad")
        .with(Mesh::new(Geometry::plane_geometry(3., 3.)?, 0xe05020));
    let cam = scene
        .add("cam")
        .at(0., 0., 4.)
        .with(Camera::perspective(45., 0.1, 20.))
        .id();
    let target = support::target(&device, format, [32, 32]);
    let view = target.create_view(&Default::default());
    renderer.render(&queue, &mut scene, cam, &view)?;
    let px = read_pixels(&device, &queue, &target)?;
    let center = (16 * 32 + 16) * 4;
    ensure!(
        px[center] > 150 && px[center + 2] < 100,
        "unexpected center color {:?}",
        &px[center..center + 4]
    );
    let seen = errors.lock().unwrap_or_else(PoisonError::into_inner);
    ensure!(seen.is_empty(), "uncaptured wgpu errors: {seen:?}");
    Ok(())
}

/// C276: `build_auto_shadow_view` must ignore non-shadow-casting meshes so huge skyboxes or
/// unshadowed backdrops do not blow up the directional shadow frustum.
#[test]
pub fn auto_shadow_bounds_ignore_non_casters() -> Result<()> {
    let mut scene = Scene::new();
    scene
        .add("caster")
        .at(0., 1., 0.)
        .with(Mesh::new(Geometry::box_geometry(1., 1., 1.)?, 0xffffff));
    scene
        .add("backdrop")
        .at(0., 0., -200.)
        .with(Mesh::new(Geometry::box_geometry(400., 400., 400.)?, 0x202020).with_shadows(false));
    let cam = scene
        .add("cam")
        .at(0., 2., 6.)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(50., 0.1, 1000.))
        .id();
    let mut main_list = vela::view::RenderList::new();
    main_list.capture(&mut scene, cam, 64, 64)?;
    let mut shadow_list = vela::view::RenderList::new();
    let ok = gpu::build_auto_shadow_view(
        &mut shadow_list,
        &scene,
        &main_list,
        Vec3::new(0.4, 1.0, 0.3).normalize(),
        0.0,
        256,
    );
    ensure!(ok, "shadow view should be built for active caster");
    // Orthographic projection stores `1 / half_width` in `x_axis.x`. A tight caster fit has
    // radius ~0.91 (`x_axis.x > 0.5`), whereas including the 400m backdrop would shrink it < 0.01.
    let inv_half_w = shadow_list.projection_matrix().x_axis.x.abs();
    ensure!(
        inv_half_w > 0.5,
        "shadow frustum was inflated by non-caster (inv_half_w = {inv_half_w:.4})"
    );
    Ok(())
}

/// H1: Disabling HDR (`hdr.enabled = false`) with an active `PostProcessor` and `AlphaMode::Blend`
/// material must not attach a 1x1 `hdr_view` to a full-size `depth_view` or overwrite output with
/// black.
#[cfg(all(
    feature = "post",
    feature = "hdr-transparency",
    feature = "texture-rgba8"
))]
#[test]
pub fn ldr_disabled_hdr_with_post_and_blend_renders_without_crash_or_black() -> Result<()> {
    use vela::{
        lighting::{LightingPipeline, STAGE_HDR},
        post::PostSettings,
        texture::{AlphaMode, MaterialTable, PbrMaterial, Texture, TextureLayout},
    };

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let errors = record_uncaptured_errors(&device);
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let tex = Texture::upload(
        &device,
        &queue,
        TextureLayout {
            size: w::Extent3d {
                width: 2,
                height: 2,
                depth_or_array_layers: 1,
            },
            format: w::TextureFormat::Rgba8UnormSrgb,
            mip_count: 1,
        },
        &[&[220u8, 120, 60, 220].repeat(4)],
    )?;
    let table = MaterialTable::new(
        tex,
        [PbrMaterial {
            base_map: Some(0),
            alpha: AlphaMode::Blend,
            opacity: 0.85,
            ..Default::default()
        }],
    );

    let mut pipe = LightingPipeline::new(&device, &queue, format, 64, 64, 64);
    pipe.settings.stages = STAGE_HDR;
    pipe.settings.hdr.enabled = false;
    pipe.enable_post(PostSettings::linear());
    pipe.set_materials(table)?;

    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    scene
        .add("opaque")
        .at(0., 0., -0.5)
        .with(Mesh::new(Geometry::plane_geometry(5., 5.)?, 0xd07030));
    scene
        .add("plane")
        .with(Mesh::new(Geometry::plane_geometry(2.5, 2.5)?, 0xffffff).with_material_id(0));
    scene
        .add("sun")
        .at(0., 1., 4.)
        .with(DirectionalLight::new(Vec3::ONE, 2.5));
    scene
        .add("sky")
        .with(HemisphereLight::new(Vec3::ONE, Vec3::splat(0.4), 1.0));
    let cam = scene
        .add("cam")
        .at(0., 0., 4.)
        .with(Camera::perspective(45., 0.1, 20.))
        .id();

    let target = support::target(&device, format, [64, 64]);
    let view = target.create_view(&Default::default());
    pipe.render(&queue, &mut scene, cam, &view)?;
    let px = read_pixels(&device, &queue, &target)?;
    let center = (32 * 64 + 32) * 4;
    ensure!(
        px[center] > 40,
        "LDR (hdr.enabled=false) + Post + Blend rendered black/wrong at center: {:?}",
        &px[center..center + 4]
    );
    let seen = errors.lock().unwrap_or_else(PoisonError::into_inner);
    ensure!(seen.is_empty(), "uncaptured wgpu errors: {seen:?}");
    Ok(())
}

/// MAPS_PARALLAX override constant stays false when no material uses parallax, flips true when a
/// material sets `parallax_scale > 0`, and produces measurable parallax UV relief.
#[cfg(all(feature = "parallax", feature = "texture-rgba8"))]
#[test]
pub fn maps_parallax_toggles_flag_and_renders_relief() -> Result<()> {
    use vela::{
        lighting::{LightingPipeline, STAGE_HDR},
        texture::{MaterialTable, PbrMaterial, Texture, TextureLayout, pack_ormh},
    };

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let errors = record_uncaptured_errors(&device);
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let side = 16usize;
    let mut base = Vec::with_capacity(side * side * 4);
    let mut ao = Vec::with_capacity(side * side);
    let mut rough = Vec::with_capacity(side * side);
    let mut metal = Vec::with_capacity(side * side);
    let mut height = Vec::with_capacity(side * side);
    for y in 0..side {
        for x in 0..side {
            let stripe = ((x / 2 + y / 2) & 1) == 0;
            base.extend_from_slice(if stripe {
                &[240, 40, 40, 255]
            } else {
                &[30, 80, 240, 255]
            });
            ao.push(255);
            rough.push(180);
            metal.push(0);
            height.push(if x < side / 2 { 16 } else { 245 });
        }
    }
    let mut ormh = vec![[0u8; 4]; side * side];
    pack_ormh(&mut ormh, &ao, &rough, &metal, &height)?;
    let base_tex = Texture::upload(
        &device,
        &queue,
        TextureLayout {
            size: w::Extent3d {
                width: side as u32,
                height: side as u32,
                depth_or_array_layers: 1,
            },
            format: w::TextureFormat::Rgba8UnormSrgb,
            mip_count: 1,
        },
        &[&base],
    )?;
    let orm_tex = Texture::upload(
        &device,
        &queue,
        TextureLayout {
            size: w::Extent3d {
                width: side as u32,
                height: side as u32,
                depth_or_array_layers: 1,
            },
            format: w::TextureFormat::Rgba8Unorm,
            mip_count: 1,
        },
        &[ormh.as_flattened()],
    )?;

    let mut flat_table = MaterialTable::new(
        base_tex.clone(),
        [PbrMaterial {
            base_map: Some(0),
            orm_map: Some(0),
            ..Default::default()
        }],
    );
    flat_table.orm = Some(orm_tex.clone());
    ensure!(!flat_table.has_parallax());

    let mut relief_table = MaterialTable::new(
        base_tex,
        [PbrMaterial {
            base_map: Some(0),
            orm_map: Some(0),
            ..Default::default()
        }
        .with_parallax_scale(0.12)],
    );
    relief_table.orm = Some(orm_tex);
    ensure!(relief_table.has_parallax());

    let mut pipe = LightingPipeline::new(&device, &queue, format, 64, 64, 64);
    pipe.settings.stages = STAGE_HDR;
    pipe.set_materials(flat_table)?;
    ensure!(!pipe.renderer.map_wraps.parallax());

    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    scene
        .add("quad")
        .with(Mesh::new(Geometry::plane_geometry(2.5, 2.5)?, 0xffffff).with_material_id(0));
    scene
        .add("sun")
        .at(2., 2., 4.)
        .with(DirectionalLight::new(Vec3::ONE, 2.5));
    let cam = scene
        .add("cam")
        .at(1.8, 0.2, 1.4)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(45., 0.1, 20.))
        .id();
    let target = support::target(&device, format, [64, 64]);
    let view = target.create_view(&Default::default());
    pipe.render(&queue, &mut scene, cam, &view)?;
    let flat_px = read_pixels(&device, &queue, &target)?;

    pipe.set_materials(relief_table)?;
    ensure!(pipe.renderer.map_wraps.parallax());
    pipe.render(&queue, &mut scene, cam, &view)?;
    let relief_px = read_pixels(&device, &queue, &target)?;

    let changed = flat_px
        .as_chunks::<4>()
        .0
        .iter()
        .zip(relief_px.as_chunks::<4>().0)
        .filter(|(a, b)| a[0].abs_diff(b[0]) > 10 || a[2].abs_diff(b[2]) > 10)
        .count();
    ensure!(
        changed > 40,
        "LightingPipeline parallax should shift pixels vs scale 0.0 (only {changed} differed)"
    );
    let seen = errors.lock().unwrap_or_else(PoisonError::into_inner);
    ensure!(seen.is_empty(), "uncaptured wgpu errors: {seen:?}");
    Ok(())
}

/// H4: `RenderMethod::Hybrid` with `HybridResolve::Compute` falling back to `vis_resolve` with an
/// active `SurfaceShader` on an SDR target must tonemap into the target rather than outputting raw
/// HDR.
#[cfg(all(
    feature = "surface-shader",
    feature = "glsl",
    feature = "render-hybrid",
    feature = "texture-rgba8"
))]
#[test]
pub fn hybrid_compute_surface_shader_sdr_matches_fragment_resolve() -> Result<()> {
    use vela::{
        lighting::{
            HybridResolve, HybridTuning, LightingPipeline, RenderMethod, STAGE_HDR,
            gpu_surface::SurfaceInputs, surface_shader::SurfaceShader,
        },
        texture::{Texture, TextureLayout},
    };

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let errors = record_uncaptured_errors(&device);
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let shader = SurfaceShader::compile(
        "Surface app_surface(Surface s, uint id) { s.base.rgb *= vec3(0.9, 0.5, 0.3); return s; }",
    )?;
    let params = device.create_buffer(&w::BufferDescriptor {
        label: Some("h4 params"),
        size: 16,
        usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mask = Texture::upload(
        &device,
        &queue,
        TextureLayout {
            size: w::Extent3d {
                width: 2,
                height: 2,
                depth_or_array_layers: 1,
            },
            format: w::TextureFormat::Rgba8Unorm,
            mip_count: 1,
        },
        &[&[255u8; 16]],
    )?;
    let inputs = SurfaceInputs {
        params,
        maps: mask.view.clone(),
        sampler: mask.sampler.clone(),
    };

    let mut pipe = LightingPipeline::new(&device, &queue, format, 96, 64, 64);
    pipe.settings.stages = STAGE_HDR;
    pipe.settings.hdr.enabled = true;
    pipe.settings.hdr.linear_output = false;
    pipe.settings.hdr.edge_aa = false;
    pipe.settings.render_method = RenderMethod::Hybrid;
    pipe.settings.render_config.hybrid.tuning = HybridTuning::Tiled;
    pipe.renderer.set_surface_shader(Some((&shader, inputs)));

    let mut scene = Scene::new();
    scene.background = Vec3::new(0.15, 0.25, 0.45);
    let mut mesh = Mesh::new(Geometry::sphere_geometry(1.2, 24, 16)?, 0xffffff);
    mesh.surface_detail = SurfaceDetail::App(0);
    scene.add("sphere").with(mesh);
    scene
        .add("sun")
        .at(2., 3., 4.)
        .with(DirectionalLight::new(Vec3::ONE, 6.0));
    scene
        .add("sky")
        .with(HemisphereLight::new(Vec3::ONE, Vec3::splat(0.2), 0.6));
    let cam = scene
        .add("cam")
        .at(0., 0., 4.)
        .with(Camera::perspective(45., 0.1, 20.))
        .id();
    let target = support::target(&device, format, [96, 64]);
    let view = target.create_view(&Default::default());

    pipe.settings.render_config.hybrid.resolve = HybridResolve::Fragment;
    pipe.settings.render_config.hybrid.enable_solid_hsr = false;
    pipe.render(&queue, &mut scene, cam, &view)?;
    let ref_px = read_pixels(&device, &queue, &target)?;

    for resolve in [HybridResolve::Compute, HybridResolve::Auto] {
        pipe.settings.render_config.hybrid.resolve = resolve;
        pipe.settings.render_config.hybrid.enable_solid_hsr = true;
        pipe.render(&queue, &mut scene, cam, &view)?;
        let got = read_pixels(&device, &queue, &target)?;
        let psnr = psnr_rgb(&ref_px, &got);
        ensure!(
            psnr >= 40.0,
            "Hybrid ({resolve:?}) + surface-shader SDR PSNR {psnr:.2} dB < 40 dB (raw-HDR blowout)"
        );
    }
    let seen = errors.lock().unwrap_or_else(PoisonError::into_inner);
    ensure!(seen.is_empty(), "uncaptured wgpu errors: {seen:?}");
    Ok(())
}

/// H3: `RenderMethod::Hybrid` with `HybridResolve::Compute` must keep the 3D light grid populated
/// so late transparent surfaces reading `cell_headers` / `cell_indices` receive local lights.
#[cfg(all(
    feature = "render-hybrid",
    feature = "clustered-lights",
    feature = "hdr-transparency",
    feature = "texture-rgba8"
))]
#[test]
pub fn hybrid_compute_transparent_receives_local_light() -> Result<()> {
    use vela::{
        lighting::{
            HybridResolve, HybridTuning, LightingPipeline, RenderMethod, STAGE_CLUSTERED_LIGHTS,
            STAGE_HDR,
        },
        texture::{AlphaMode, MaterialTable, PbrMaterial, Texture, TextureLayout},
    };

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let errors = record_uncaptured_errors(&device);
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let tex = Texture::upload(
        &device,
        &queue,
        TextureLayout {
            size: w::Extent3d {
                width: 2,
                height: 2,
                depth_or_array_layers: 1,
            },
            format: w::TextureFormat::Rgba8UnormSrgb,
            mip_count: 1,
        },
        &[&[255u8, 255, 255, 200].repeat(4)],
    )?;
    let table = MaterialTable::new(
        tex,
        [PbrMaterial {
            base_map: Some(0),
            alpha: AlphaMode::Blend,
            opacity: 0.8,
            ..Default::default()
        }],
    );

    let mut pipe = LightingPipeline::new(&device, &queue, format, 64, 64, 64);
    pipe.settings.stages = STAGE_HDR | STAGE_CLUSTERED_LIGHTS;
    pipe.settings.render_method = RenderMethod::Hybrid;
    pipe.settings.render_config.hybrid.tuning = HybridTuning::Tiled;
    pipe.set_materials(table)?;

    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    scene
        .add("backdrop")
        .at(0., 0., -1.5)
        .with(Mesh::new(Geometry::plane_geometry(5., 5.)?, 0x303030));
    scene
        .add("glass")
        .with(Mesh::new(Geometry::plane_geometry(3., 3.)?, 0xffffff).with_material_id(0));
    scene
        .add("lamp")
        .at(0., 0., 1.2)
        .with(PointLight::new(Vec3::new(1.0, 0.4, 0.2), 18.0, 10.0));
    let cam = scene
        .add("cam")
        .at(0., 0., 4.)
        .with(Camera::perspective(45., 0.1, 20.))
        .id();
    let target = support::target(&device, format, [64, 64]);
    let view = target.create_view(&Default::default());

    pipe.settings.render_config.hybrid.resolve = HybridResolve::Fragment;
    pipe.settings.render_config.hybrid.enable_solid_hsr = false;
    pipe.render(&queue, &mut scene, cam, &view)?;
    let ref_px = read_pixels(&device, &queue, &target)?;

    pipe.settings.render_config.hybrid.resolve = HybridResolve::Compute;
    pipe.settings.render_config.hybrid.enable_solid_hsr = true;
    pipe.render(&queue, &mut scene, cam, &view)?;
    let compute_px = read_pixels(&device, &queue, &target)?;

    let c = (32 * 64 + 32) * 4;
    let psnr = psnr_rgb(&ref_px, &compute_px);
    ensure!(
        compute_px[c] > 80 && psnr >= 45.0,
        "Hybrid (Compute) transparent missed local light: center={:?} vs ref={:?}, PSNR={psnr:.2}",
        &compute_px[c..c + 4],
        &ref_px[c..c + 4]
    );
    let seen = errors.lock().unwrap_or_else(PoisonError::into_inner);
    ensure!(seen.is_empty(), "uncaptured wgpu errors: {seen:?}");
    Ok(())
}
