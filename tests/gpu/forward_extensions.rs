//! GPU tests for forward PBR/textured extensions:
//! - E2: `Renderer::with_textures` + `instance-uv-phase` + CPU exporter parity
//! - E5 + E11: `PbrPipelines` prewarm, `Renderer::attach_materials`, and `instance-materials`
//! - E6: `LayerMipGenerator` dirty-layer sRGB/normal/ORM mip generation without touching siblings
//! - E7 + E10: `render_with_opaque_hook`, `ScenePipelineSpec` `Equal` depth test, and `ShadowCache`
//! - E8a + E8b: `AlphaMode::Glass` back-lit diffuse transmission, `SunTransmittanceProjector`,
//!   and `ForwardPbrShader` pre-BRDF + lighting hooks
//! - E9: `ForwardAoPass` / `Renderer::forward_ao` orthographic contact-shadow AO

#![cfg(all(feature = "gpu", not(target_arch = "wasm32")))]

pub mod regressions;

use crate::support;
use anyhow::Result;
use glam::Vec3;
use vela::{
    geometry::{Geometry, Mesh},
    gpu::{
        Renderer, ScenePipelineSpec, ShadowCache, begin_load_pass, scene_pipeline_layout,
        scene_pipeline_with, wgpu as w,
    },
    lights::{DirectionalLight, HemisphereLight},
    scene::Scene,
    view::Camera,
};

#[cfg(feature = "texture-rgba8")]
fn white_maps(device: &w::Device, queue: &w::Queue) -> Result<vela::texture::Texture> {
    use vela::texture::{Extent3d, Texture, TextureFormat, TextureLayout};
    let layout = TextureLayout {
        size: Extent3d {
            width: 2,
            height: 4,
            depth_or_array_layers: 1,
        },
        format: TextureFormat::Rgba8UnormSrgb,
        mip_count: 1,
    };
    Ok(Texture::upload(device, queue, layout, &[&[255; 32]])?)
}

#[cfg(all(
    feature = "textures",
    feature = "instance-uv-phase",
    feature = "texture-rgba8"
))]
#[test]
fn textured_renderer_instance_uv_phase_and_cpu_exporter_parity() -> Result<()> {
    use glam::{Affine3A, Vec2};
    use vela::{
        geometry::{Material, Vertex},
        texture::{Extent3d, SamplerConfig, Texture, TextureFormat, TextureLayout},
        three::InstancedMesh,
    };

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;

    // 2x4 texture: rows 0..2 bright red, rows 2..4 bright green.
    let mut bytes = Vec::with_capacity(2 * 4 * 4);
    for y in 0..4 {
        for _ in 0..2 {
            if y < 2 {
                bytes.extend_from_slice(&[240, 20, 20, 255]);
            } else {
                bytes.extend_from_slice(&[20, 240, 20, 255]);
            }
        }
    }
    let nearest = SamplerConfig {
        mag_filter: w::FilterMode::Nearest,
        min_filter: w::FilterMode::Nearest,
        ..Default::default()
    };
    let layout = TextureLayout {
        size: Extent3d {
            width: 2,
            height: 4,
            depth_or_array_layers: 1,
        },
        format: TextureFormat::Rgba8UnormSrgb,
        mip_count: 1,
    };
    let maps = Texture::upload_with_sampler(
        &device,
        &queue,
        layout,
        &[&bytes[..]],
        nearest.create(&device),
    )?;

    // Plane whose V spans [0.0, 0.25] (stays inside top red half unless shifted by phase.y = 0.5).
    let quad = Geometry::surface_grid_with_uvs(1, 1, |c, r| {
        let x = if c == 0 { -0.45 } else { 0.45 };
        let y = if r == 0 { -0.45 } else { 0.45 };
        (
            Vertex::new(Vec3::new(x, y, 0.0), Vec3::Z),
            [c as f32 * 0.5, r as f32 * 0.25],
        )
    })?;
    let mut inst = InstancedMesh::new(
        quad,
        Material {
            color: Vec3::ONE,
            roughness: 0.9,
            ..Default::default()
        },
        2,
    );
    inst.mesh = inst.mesh.with_base_map(0);
    inst.set_matrix_at(0, Affine3A::from_translation(Vec3::new(-0.6, 0.0, 0.0)));
    inst.set_matrix_at(1, Affine3A::from_translation(Vec3::new(0.6, 0.0, 0.0)));
    inst.set_uv_phase_at(0, Vec2::new(0.0, 0.0));
    inst.set_uv_phase_at(1, Vec2::new(0.0, 0.5));
    let expected_q = inst.quantized_uv_phase_at(1);
    assert!((expected_q.y - 0.5).abs() < 1e-4);

    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    let cam = scene
        .add("cam")
        .at(0.0, 0.0, 3.0)
        .look_at(Vec3::ZERO)
        .with(Camera::orthographic(2.0, 0.1, 10.0))
        .id();
    scene
        .add("hemi")
        .with(HemisphereLight::new(Vec3::ONE, Vec3::ONE, 1.0));
    scene.add("boards").with(inst);

    let format = w::TextureFormat::Rgba8UnormSrgb;
    let mut renderer = Renderer::with_textures(&device, format, 1, maps);
    let color = support::target(&device, format, [64, 32]);
    let view = color.create_view(&Default::default());
    renderer.render(&queue, &mut scene, cam, &view)?;

    // Verify CPU exporter accessor on RenderList matches InstancedMesh bit-for-bit.
    assert_eq!(renderer.list.uv_phase_at(1), expected_q);

    let pixels = support::read_pixels(&device, &queue, &color)?;
    let px = |x: usize, y: usize| -> [u8; 4] {
        let i = (y * 64 + x) * 4;
        [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
    };
    let left = px(20, 16);
    let right = px(44, 16);
    assert!(
        left[0] > left[1] + 60,
        "left board (phase 0.0) should sample red: {left:?}"
    );
    assert!(
        right[1] > right[0] + 60,
        "right board (phase 0.5) should sample green in one batch: {right:?}"
    );

    #[cfg(all(feature = "forward-hooks", feature = "forward-transmittance"))]
    regressions::phase_after_attach(&mut renderer, &queue, &mut scene, cam, &color)?;
    Ok(())
}

#[cfg(all(feature = "texture-rgba8", feature = "instance-uv-phase"))]
#[test]
fn public_textured_module_matches_custom_shader_bindings() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let shader =
        vela::shader::create_checked_shader_module(&device, None, vela::gpu::textures::SHADER);
    Renderer::with_textured_shader(
        &device,
        w::TextureFormat::Rgba8UnormSrgb,
        1,
        white_maps(&device, &queue)?,
        vela::gpu::GpuScene::shared(&device),
        &shader,
    );
    Ok(())
}

#[cfg(all(
    feature = "pbr",
    feature = "instance-materials",
    feature = "texture-rgba8"
))]
#[test]
fn pbr_pipelines_prewarm_attach_materials_and_instance_materials() -> Result<()> {
    use glam::Affine3A;
    use vela::{
        geometry::{Material, Vertex},
        gpu::pbr::{PbrPipelineOptions, PbrPipelines},
        texture::{Extent3d, MaterialTable, PbrMaterial, Texture, TextureFormat, TextureLayout},
        three::InstancedMesh,
    };

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;

    let format = w::TextureFormat::Rgba8UnormSrgb;
    // 1. Prewarm PBR pipelines BEFORE any MaterialTable array slices exist.
    let prewarmed = PbrPipelines::with_options(
        &device,
        format,
        PbrPipelineOptions {
            wraps: false,
            warm_blend: true,
            warm_uv_phase: false,
        },
    );
    // Start in plain massing mode.
    let mut renderer = Renderer::new(&device, format, 1);

    let quad = Geometry::surface_grid_with_uvs(1, 1, |c, r| {
        (
            Vertex::new(
                Vec3::new(
                    if c == 0 { -0.4 } else { 0.4 },
                    if r == 0 { -0.4 } else { 0.4 },
                    0.0,
                ),
                Vec3::Z,
            ),
            [c as f32, r as f32],
        )
    })?;
    let mut rooms = InstancedMesh::new(
        quad,
        Material {
            color: Vec3::ONE,
            roughness: 0.9,
            ..Default::default()
        },
        2,
    );
    rooms.set_matrix_at(0, Affine3A::from_translation(Vec3::new(-0.6, 0.0, 0.0)));
    rooms.set_matrix_at(1, Affine3A::from_translation(Vec3::new(0.6, 0.0, 0.0)));
    rooms.set_material_id_at(0, Some(0));
    rooms.set_material_id_at(1, Some(1));

    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    let cam = scene
        .add("cam")
        .at(0.0, 0.0, 3.0)
        .look_at(Vec3::ZERO)
        .with(Camera::orthographic(2.0, 0.1, 10.0))
        .id();
    scene
        .add("hemi")
        .with(HemisphereLight::new(Vec3::ONE, Vec3::ONE, 1.0));
    let rooms = scene.add("rooms").with(rooms).id();

    let color = support::target(&device, format, [64, 32]);
    let view = color.create_view(&Default::default());
    // Render one massing frame first so geometry & instances are live in shared scene_gpu.
    renderer.render(&queue, &mut scene, cam, &view)?;

    // 2. Lazily allocate MaterialTable (layer 0 = red, layer 1 = blue) and attach using prewarmed pipelines.
    let layout = TextureLayout {
        size: Extent3d {
            width: 2,
            height: 2,
            depth_or_array_layers: 2,
        },
        format: TextureFormat::Rgba8UnormSrgb,
        mip_count: 1,
    };
    let mut tex_bytes = Vec::with_capacity(2 * 2 * 2 * 4);
    for _ in 0..4 {
        tex_bytes.extend_from_slice(&[240, 20, 20, 255]);
    }
    for _ in 0..4 {
        tex_bytes.extend_from_slice(&[20, 40, 240, 255]);
    }
    let base = Texture::upload(&device, &queue, layout, &[&tex_bytes[..]])?;
    let table = MaterialTable::new(
        base,
        [
            PbrMaterial {
                base_map: Some(0),
                ..Default::default()
            },
            PbrMaterial {
                base_map: Some(1),
                ..Default::default()
            },
        ],
    );
    renderer.attach_materials(table, prewarmed)?;
    renderer.render(&queue, &mut scene, cam, &view)?;

    // Single InstancedMesh stays in one draw batch while selecting two distinct PBR materials.
    assert_eq!(renderer.list.batches().len(), 1);
    let pixels = support::read_pixels(&device, &queue, &color)?;
    let left = &pixels[(16 * 64 + 20) * 4..][..4];
    let right = &pixels[(16 * 64 + 44) * 4..][..4];
    assert!(
        left[0] > left[2] + 60,
        "instance 0 (material_id 0) should be red: {left:?}"
    );
    assert!(
        right[2] > right[0] + 60,
        "instance 1 (material_id 1) should be blue in same batch: {right:?}"
    );
    regressions::repaint_room(
        &mut renderer,
        &queue,
        &mut scene,
        (cam, rooms),
        &color,
        right,
    )?;
    Ok(())
}

#[cfg(all(feature = "texture-render-target", feature = "texture-rgba8"))]
#[test]
fn layer_mip_generator_filters_dirty_layer_srgb_normal_and_orm_without_touching_siblings()
-> Result<()> {
    use vela::{
        gpu::{LayerMipGenerator, MipFilter},
        texture::{Extent3d, RenderableArrayOptions, Texture, TextureFormat, TextureLayout},
    };

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let mut mipgen = LayerMipGenerator::new(&device);

    // 1. sRGB base stored in Rgba8Unorm with Rgba8UnormSrgb sampled view (manual linear sRGB path).
    let layout = TextureLayout {
        size: Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 2,
        },
        format: TextureFormat::Rgba8Unorm,
        mip_count: 3,
    };
    let base_opts = RenderableArrayOptions {
        sampled_format: Some(TextureFormat::Rgba8UnormSrgb),
        ..Default::default()
    };
    let base = Texture::allocate_renderable(&device, layout, base_opts)?;
    // Copy-capable texture check: allocate with COPY_SRC isn't default on allocate_renderable,
    // so verify via GPU blit or create a COPY_SRC renderable texture directly for exact readback.
    let make_copyable = |format: w::TextureFormat| -> Texture {
        let raw = device.create_texture(&w::TextureDescriptor {
            label: Some("mipgen test array"),
            size: w::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 2,
            },
            mip_level_count: 3,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format,
            usage: w::TextureUsages::RENDER_ATTACHMENT
                | w::TextureUsages::TEXTURE_BINDING
                | w::TextureUsages::COPY_DST
                | w::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = raw.create_view(&w::TextureViewDescriptor {
            dimension: Some(w::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let sampler = device.create_sampler(&Default::default());
        Texture {
            texture: raw,
            view,
            sampler,
        }
    };
    // Verify allocate_renderable also works with LayerMipGenerator without error.
    let mut enc0 = device.create_command_encoder(&Default::default());
    assert_eq!(
        mipgen.generate_layer(&device, &mut enc0, &base, 1, MipFilter::SrgbBase)?,
        2
    );
    queue.submit([enc0.finish()]);

    // Readback verification on COPY_SRC arrays:
    let srgb_arr = make_copyable(w::TextureFormat::Rgba8Unorm);
    // Sentinel value in layer 0 mip 1 (must remain untouched when only layer 1 is dirty!).
    let sentinel = [42u8, 84, 126, 255];
    let sentinel_mip1: Vec<u8> = sentinel.repeat(4);
    queue.write_texture(
        w::TexelCopyTextureInfo {
            texture: &srgb_arr.texture,
            mip_level: 1,
            origin: w::Origin3d { x: 0, y: 0, z: 0 },
            aspect: w::TextureAspect::All,
        },
        &sentinel_mip1,
        w::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(8),
            rows_per_image: Some(2),
        },
        w::Extent3d {
            width: 2,
            height: 2,
            depth_or_array_layers: 1,
        },
    );
    // Checkerboard 0 / 255 in layer 1 mip 0: linear average is 0.5 -> sRGB ~188 (NOT naive 128!).
    let mut checker = Vec::with_capacity(4 * 4 * 4);
    for y in 0..4 {
        for x in 0..4 {
            let v = if (x + y) % 2 == 0 { 255u8 } else { 0u8 };
            checker.extend_from_slice(&[v, v, v, 255]);
        }
    }
    queue.write_texture(
        w::TexelCopyTextureInfo {
            texture: &srgb_arr.texture,
            mip_level: 0,
            origin: w::Origin3d { x: 0, y: 0, z: 1 },
            aspect: w::TextureAspect::All,
        },
        &checker,
        w::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(16),
            rows_per_image: Some(4),
        },
        w::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
    );

    // 2. ORM array: alternating roughness 0.0 and 1.0 -> linear avg = 0.5, energy r^4 avg = 0.5^0.25 ~= 0.841 (~214).
    let orm_arr = make_copyable(w::TextureFormat::Rgba8Unorm);
    let mut orm_data = Vec::with_capacity(4 * 4 * 4);
    for y in 0..4 {
        for x in 0..4 {
            let r = if (x + y) % 2 == 0 { 255u8 } else { 0u8 };
            orm_data.extend_from_slice(&[200, r, 0, 255]);
        }
    }
    queue.write_texture(
        w::TexelCopyTextureInfo {
            texture: &orm_arr.texture,
            mip_level: 0,
            origin: w::Origin3d { x: 0, y: 0, z: 1 },
            aspect: w::TextureAspect::All,
        },
        &orm_data,
        w::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(16),
            rows_per_image: Some(4),
        },
        w::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
    );

    // 3. Normal array: alternating +X/+Z and -X/+Z normals -> renormalizes cleanly to (0, 0, 1) -> [128, 128, 255].
    let norm_arr = make_copyable(w::TextureFormat::Rgba8Unorm);
    let mut norm_data = Vec::with_capacity(4 * 4 * 4);
    for y in 0..4 {
        for x in 0..4 {
            if (x + y) % 2 == 0 {
                norm_data.extend_from_slice(&[255, 128, 200, 255]);
            } else {
                norm_data.extend_from_slice(&[0, 128, 200, 255]);
            }
        }
    }
    queue.write_texture(
        w::TexelCopyTextureInfo {
            texture: &norm_arr.texture,
            mip_level: 0,
            origin: w::Origin3d { x: 0, y: 0, z: 1 },
            aspect: w::TextureAspect::All,
        },
        &norm_data,
        w::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(16),
            rows_per_image: Some(4),
        },
        w::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
    );

    // Encode all three dirty layers into ONE CommandEncoder (zero write_buffer races!).
    let mut encoder = device.create_command_encoder(&Default::default());
    mipgen.generate_layer(&device, &mut encoder, &srgb_arr, 1, MipFilter::SrgbBase)?;
    mipgen.generate_layer(
        &device,
        &mut encoder,
        &orm_arr,
        1,
        MipFilter::Orm { energy: true },
    )?;
    mipgen.generate_layer(&device, &mut encoder, &norm_arr, 1, MipFilter::Normal)?;
    queue.submit([encoder.finish()]);

    let read_layer_mip = |tex: &Texture, layer: u32, mip: u32| -> Result<[u8; 4]> {
        let src = w::TexelCopyTextureInfo {
            texture: &tex.texture,
            mip_level: mip,
            origin: w::Origin3d {
                x: 0,
                y: 0,
                z: layer,
            },
            aspect: w::TextureAspect::All,
        };
        let bytes = support::read_rect(&device, &queue, src, [1, 1])?;
        Ok([bytes[0], bytes[1], bytes[2], bytes[3]])
    };

    // Sibling layer 0 mip 1 must remain completely untouched!
    assert_eq!(read_layer_mip(&srgb_arr, 0, 1)?, sentinel);
    // Dirty layer 1 sRGB average of 0 and 255 in linear light is ~188.
    let srgb_mip1 = read_layer_mip(&srgb_arr, 1, 1)?;
    assert!(
        (182..=192).contains(&srgb_mip1[0]),
        "expected linear sRGB mid-gray ~188, got {srgb_mip1:?}"
    );
    // ORM energy-preserving roughness average of 0 and 1 is 0.5^0.25 ~= 0.841 (~214), AO stays 200.
    let orm_mip1 = read_layer_mip(&orm_arr, 1, 1)?;
    assert!(
        (198..=202).contains(&orm_mip1[0]) && (210..=218).contains(&orm_mip1[1]),
        "expected ORM AO~200 and r^4 roughness~214, got {orm_mip1:?}"
    );
    // Normal average renormalizes cleanly to +Z (0, 0, 1) -> [128, 128, 255].
    let norm_mip1 = read_layer_mip(&norm_arr, 1, 1)?;
    assert!(
        (126..=130).contains(&norm_mip1[0]) && norm_mip1[2] >= 250,
        "expected renormalized +Z normal, got {norm_mip1:?}"
    );
    Ok(())
}

fn shadow_scene() -> Result<(Scene, vela::scene::Object)> {
    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    let cam = scene
        .add("cam")
        .at(0.0, 2.0, 5.0)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(45.0, 0.1, 40.0))
        .id();
    scene
        .add("sun")
        .at(3.0, 6.0, 3.0)
        .with(DirectionalLight::new(Vec3::ONE, 2.5).with_shadows(true));
    scene.add("hemi").with(HemisphereLight::new(
        Vec3::splat(0.3),
        Vec3::splat(0.1),
        1.0,
    ));
    scene.add("floor").at(0.0, -0.5, 0.0).with(Mesh::new(
        Geometry::box_geometry(6.0, 0.2, 6.0)?,
        0xcccccc_u32,
    ));
    let post = Mesh::new(Geometry::box_geometry(0.8, 1.8, 0.8)?, 0xdd6644_u32);
    #[cfg(feature = "pbr")]
    let post = post.with_material_id(1);
    scene.add("post").at(0.0, 0.5, 0.0).with(post);
    Ok((scene, cam))
}

#[test]
fn opaque_hook_equal_depth_and_shadow_cache_flythrough() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;

    let (mut scene, cam) = shadow_scene()?;

    let format = w::TextureFormat::Rgba8UnormSrgb;
    let mut renderer = Renderer::new(&device, format, 256);
    renderer.enable_shadow_cache(ShadowCache::new());

    // Build an Equal-depth blended overlay pipeline reusing the exact scene shader!
    let shader = vela::shader::create_checked_shader_module(
        &device,
        Some("equal overlay"),
        vela::gpu::SHADER,
    );
    let pipe_layout = scene_pipeline_layout(&device);
    let equal_pipe = scene_pipeline_with(
        &device,
        &shader,
        ScenePipelineSpec::blended(format, false, w::BlendState::ALPHA_BLENDING)
            .with_layout(&pipe_layout)
            .with_depth_compare(w::CompareFunction::Equal),
    );

    let color = support::target(&device, format, [64, 64]);
    let view = color.create_view(&Default::default());

    #[cfg(feature = "texture-rgba8")]
    {
        let maps = white_maps(&device, &queue)?;
        let mut textured = Renderer::with_textures(&device, format, 256, maps);
        textured.render_with_opaque_hook(
            &queue,
            &mut scene,
            cam,
            &view,
            |r, encoder, tgt, depth| {
                let mut pass = begin_load_pass(encoder, tgt, depth, true);
                pass.set_pipeline(&equal_pipe);
                pass.set_bind_group(0, &r.group, &[]);
                let gpu = vela::gpu::lock_scene(&r.scene_gpu);
                r.color.draw(&mut pass, &gpu.pool);
            },
        )?;
    }
    // Frame 1: shadow cache miss (initial shadow map render) + opaque hook runs Equal-depth pass.
    let mut hook_ran = false;
    renderer.render_with_opaque_hook(
        &queue,
        &mut scene,
        cam,
        &view,
        |r, encoder, tgt, depth| {
            hook_ran = true;
            let mut pass = begin_load_pass(encoder, tgt, depth, true);
            pass.set_pipeline(&equal_pipe);
            pass.set_bind_group(0, &r.group, &[]);
            let gpu = vela::gpu::lock_scene(&r.scene_gpu);
            r.color.draw(&mut pass, &gpu.pool);
        },
    )?;
    assert!(hook_ran);
    let cache1 = renderer
        .shadow_cache
        .ok_or_else(|| anyhow::anyhow!("missing shadow_cache"))?;
    assert_eq!(cache1.misses, 1);
    assert_eq!(cache1.hits, 0);

    // Frame 2: camera-only move -> shadow cache HIT (0 extra misses, skips shadow extraction & draw)!
    scene.transform_mut(cam)?.position = Vec3::new(0.4, 2.1, 4.9);
    renderer.render(&queue, &mut scene, cam, &view)?;
    let px_cached = support::read_pixels(&device, &queue, &color)?;
    let cache2 = renderer
        .shadow_cache
        .ok_or_else(|| anyhow::anyhow!("missing shadow_cache"))?;
    assert_eq!(cache2.misses, 1);
    assert_eq!(cache2.hits, 1);

    // Frame 3: explicit caster revision bump forces shadow re-render and produces identical pixels.
    renderer.bump_shadow_caster_revision();
    renderer.render(&queue, &mut scene, cam, &view)?;
    let px_fresh = support::read_pixels(&device, &queue, &color)?;
    let cache3 = renderer
        .shadow_cache
        .ok_or_else(|| anyhow::anyhow!("missing shadow_cache"))?;
    assert_eq!(cache3.misses, 2);
    assert_eq!(cache3.hits, 1);
    assert_eq!(
        px_cached, px_fresh,
        "cached shadow frame must match freshly rendered shadow map pixel-for-pixel"
    );

    Ok(())
}

#[cfg(all(
    feature = "pbr-glass",
    feature = "forward-transmittance",
    feature = "forward-hooks",
    feature = "texture-rgba8"
))]
#[test]
fn forward_glass_diffuse_transmission_sun_transmittance_and_hooks() -> Result<()> {
    use vela::{
        geometry::Material,
        gpu::{
            ForwardHookSource, ForwardPbrShader, SunTransmittanceProjector, SunTransmittanceSpec,
        },
        texture::{
            AlphaMode, Extent3d, MaterialTable, PbrMaterial, SamplerConfig, Texture, TextureFormat,
            TextureLayout,
        },
    };

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;

    // Neutral white 2x2 base array (1 layer).
    let white = [255u8; 2 * 2 * 4];
    let layout = TextureLayout {
        size: Extent3d {
            width: 2,
            height: 2,
            depth_or_array_layers: 1,
        },
        format: TextureFormat::Rgba8UnormSrgb,
        mip_count: 1,
    };
    let base = Texture::upload(&device, &queue, layout, &[&white[..]])?;
    let table = MaterialTable::new(
        base,
        [
            // 0: opaque white floor/receiver
            PbrMaterial {
                base_map: Some(0),
                ..Default::default()
            },
            // 1: plain closed glass (diffuse_transmission == 0)
            PbrMaterial {
                base_map: Some(0),
                alpha: AlphaMode::Glass,
                opacity: 0.2,
                ..Default::default()
            },
            // 2: frosted amber glass with back-lit diffuse transmission
            PbrMaterial {
                base_map: Some(0),
                alpha: AlphaMode::Glass,
                opacity: 0.2,
                ..Default::default()
            }
            .with_diffuse_transmission(0.9, [1.0, 0.55, 0.1]),
        ],
    );
    let mut renderer = Renderer::with_materials(&device, format, 256, table)?;

    // Part A: Back-lit closed AlphaMode::Glass block viewed from opposite side of sun.
    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    let cam = scene
        .add("cam")
        .at(0.0, 0.0, 3.0)
        .look_at(Vec3::ZERO)
        .with(Camera::orthographic(2.0, 0.1, 20.0))
        .id();
    // Sun behind the glass block (-Z) shining toward camera (+Z).
    scene
        .add("sun")
        .at(0.0, 0.0, -8.0)
        .with(DirectionalLight::new(Vec3::ONE, 6.0).with_shadows(true));
    scene.add("hemi").with(HemisphereLight::new(
        Vec3::splat(0.02),
        Vec3::splat(0.02),
        1.0,
    ));
    let pane_geo = Geometry::box_geometry(1.2, 1.2, 0.2)?;
    let pane = scene
        .add("pane")
        .at(0.0, 0.0, 0.0)
        .with(
            Mesh::new(
                pane_geo,
                Material {
                    color: Vec3::ONE,
                    roughness: 0.4,
                    ..Default::default()
                },
            )
            .with_material_id(1),
        )
        .id();
    // Opaque mullion behind the pane (hidden initially) to verify entrance-face occlusion.
    let mullion = scene
        .add("mullion")
        .at(0.0, 0.0, -1.0)
        .with(Mesh::new(Geometry::box_geometry(0.4, 1.4, 0.2)?, 0x222222_u32).with_material_id(0))
        .id();
    let _ = scene.set_visible(mullion, false);

    let color = support::target(&device, format, [48, 48]);
    let view = color.create_view(&Default::default());
    renderer.render(&queue, &mut scene, cam, &view)?;
    let plain_px = support::read_texel::<4>(&device, &queue, &color, [24, 24])?;

    regressions::glass_lighting(&mut renderer, &queue, &mut scene, cam, &color)?;
    if let Some(m) = scene.get_mut::<Mesh>(pane) {
        m.material_id = Some(2);
    }
    renderer.render(&queue, &mut scene, cam, &view)?;
    let trans_px = support::read_texel::<4>(&device, &queue, &color, [24, 24])?;
    assert!(
        trans_px[0] > plain_px[0].saturating_add(40) && trans_px[0] > trans_px[2] + 30,
        "backlit frosted amber glass should glow warm compared to plain glass: plain={plain_px:?} trans={trans_px:?}"
    );

    // Enable opaque mullion behind the entrance face -> local shadow must occlude center transmission!
    let _ = scene.set_visible(mullion, true);
    renderer.render(&queue, &mut scene, cam, &view)?;
    let occluded_px = support::read_texel::<4>(&device, &queue, &color, [24, 24])?;
    assert!(
        occluded_px[0] + 25 < trans_px[0],
        "opaque mullion behind entrance face must occlude glass diffuse transmission: unoccluded={trans_px:?} occluded={occluded_px:?}"
    );

    // Part B: Planar RGB SunTransmittanceProjector tints direct sunlight on white floor while preserving fill.
    let mut scene_b = Scene::new();
    scene_b.background = Vec3::ZERO;
    let cam_b = scene_b
        .add("cam")
        .at(0.0, 0.0, 3.0)
        .look_at(Vec3::ZERO)
        .with(Camera::orthographic(2.0, 0.1, 20.0))
        .id();
    // Sun in front (+Z) shining onto the floor plane at z = 0.
    scene_b
        .add("sun")
        .at(0.0, 0.0, 10.0)
        .with(DirectionalLight::new(Vec3::ONE, 4.0).with_shadows(false));
    scene_b.add("hemi").with(HemisphereLight::new(
        Vec3::splat(0.1),
        Vec3::splat(0.1),
        1.0,
    ));
    scene_b.add("floor").with(
        Mesh::new(
            Geometry::box_geometry(2.0, 2.0, 0.1)?,
            Material {
                color: Vec3::ONE,
                roughness: 0.9,
                ..Default::default()
            },
        )
        .with_material_id(0),
    );
    // 2x1 transmittance atlas: left half amber [255, 110, 10], right half open white [255, 255, 255].
    let atlas_bytes = [255u8, 110, 10, 255, 255, 255, 255, 255];
    let atlas_tex = Texture::upload_with_sampler(
        &device,
        &queue,
        TextureLayout {
            size: Extent3d {
                width: 2,
                height: 1,
                depth_or_array_layers: 1,
            },
            format: TextureFormat::Rgba8UnormSrgb,
            mip_count: 1,
        },
        &[&atlas_bytes[..]],
        SamplerConfig {
            mag_filter: w::FilterMode::Nearest,
            min_filter: w::FilterMode::Nearest,
            ..Default::default()
        }
        .create(&device),
    )?;
    let projector = SunTransmittanceProjector::from_texture(
        &device,
        SunTransmittanceSpec {
            origin: Vec3::new(-1.0, -1.0, 1.0),
            u_axis: Vec3::new(2.0, 0.0, 0.0),
            v_axis: Vec3::new(0.0, 2.0, 0.0),
            strength: 1.0,
            max_distance: 0.0,
            outside_rgb: [1.0; 3],
        },
        &atlas_tex,
    )?;
    assert!(renderer.set_sun_transmittance(Some(&projector)));
    renderer.render(&queue, &mut scene_b, cam_b, &view)?;
    let amber_side = support::read_texel::<4>(&device, &queue, &color, [12, 24])?;
    let open_side = support::read_texel::<4>(&device, &queue, &color, [36, 24])?;
    assert!(
        amber_side[0] > amber_side[2] + 80
            && (open_side[0] as i32 - open_side[2] as i32).abs() <= 4,
        "planar atlas projector must tint amber cell and keep open cell neutral: amber={amber_side:?} open={open_side:?}"
    );
    renderer.set_sun_transmittance(None);

    // Part C: Runtime-compiled ForwardPbrShader pre-BRDF surface hook (base_color + roughness affecting specular).
    let hook_shader = ForwardPbrShader::compile(&ForwardHookSource {
        helpers: String::new(),
        surface_body: "s.base_color = (s.position.x < 0.0) ? vec3(0.05, 0.85, 0.1) : vec3(0.1, 0.15, 0.9); s.roughness = (s.position.y > 0.0) ? 0.25 : 0.95;".into(),
        sun_transmittance_body: "return vec3(1.0);".into(),
        lighting_body: String::new(),
    })?;
    let empty_layout = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
        label: Some("empty hook g2"),
        entries: &[],
    });
    let empty_group = device.create_bind_group(&w::BindGroupDescriptor {
        label: Some("empty hook g2"),
        layout: &empty_layout,
        entries: &[],
    });
    assert!(renderer.set_forward_hook(Some((&hook_shader, &empty_layout, empty_group))));
    renderer.render(&queue, &mut scene_b, cam_b, &view)?;
    // Lower half (roughness = 0.95): diffuse matte color separates green (left) vs blue (right).
    let hook_left = support::read_texel::<4>(&device, &queue, &color, [12, 36])?;
    let hook_right = support::read_texel::<4>(&device, &queue, &color, [36, 36])?;
    assert!(
        hook_left[1] > hook_left[2].saturating_add(60)
            && hook_right[2] > hook_right[1].saturating_add(60),
        "pre-BRDF hook should shade left green and right blue: left={hook_left:?} right={hook_right:?}"
    );
    // Upper half (roughness = 0.25 at mirror angle nh == 1): brighter specular highlight than matte lower half!
    let hook_gloss = support::read_texel::<4>(&device, &queue, &color, [12, 12])?;
    assert!(
        hook_gloss[0] > hook_left[0].saturating_add(80),
        "pre-BRDF roughness hook must amplify direct specular highlight: gloss={hook_gloss:?} matte={hook_left:?}"
    );
    Ok(())
}

#[cfg(feature = "forward-ao")]
#[test]
fn forward_ao_darkens_orthographic_crevice_and_zero_cost_when_none() -> Result<()> {
    use vela::gpu::ForwardAoOptions;

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;

    // L-shaped orthographic corner: back wall at z = 0, perpendicular fin projecting to +Z along x = 0.
    let mut scene = Scene::new();
    scene.background = Vec3::new(0.2, 0.4, 0.8);
    let cam = scene
        .add("cam")
        .at(0.0, 0.0, 5.0)
        .look_at(Vec3::ZERO)
        .with(Camera::orthographic(2.0, 0.1, 20.0))
        .id();
    scene
        .add("hemi")
        .with(HemisphereLight::new(Vec3::ONE, Vec3::ONE, 1.0));
    // Back wall covers only lower half so top row stays sky (verifying sky stays untouched).
    scene.add("back").at(0.0, -0.2, 0.0).with(Mesh::new(
        Geometry::box_geometry(1.6, 1.2, 0.1)?,
        0xe0e0e0_u32,
    ));
    // Deep recessed crevice made by two projecting walls framing x = 0.
    scene.add("fin_l").at(-0.22, -0.2, 0.45).with(Mesh::new(
        Geometry::box_geometry(0.3, 1.2, 0.85)?,
        0xe0e0e0_u32,
    ));
    scene.add("fin_r").at(0.22, -0.2, 0.45).with(Mesh::new(
        Geometry::box_geometry(0.3, 1.2, 0.85)?,
        0xe0e0e0_u32,
    ));

    let color = support::target(&device, format, [64, 64]);
    let view = color.create_view(&Default::default());
    let mut renderer = Renderer::new(&device, format, 1);

    // Default: forward_ao == None -> pass is never even allocated!
    renderer.render(&queue, &mut scene, cam, &view)?;
    assert!(renderer.forward_ao_pass.is_none());
    let sky_no_ao = support::read_texel::<4>(&device, &queue, &color, [32, 4])?;
    let crevice_no_ao = support::read_texel::<4>(&device, &queue, &color, [32, 38])?;

    // Enable forward_ao -> crevice darkens while sky stays untouched!
    renderer.set_forward_ao(Some(ForwardAoOptions {
        radius: 0.4,
        strength: 1.0,
        bias: 0.01,
        contact_distance: 1.0,
        directions: 8,
        steps: 3,
    }));
    renderer.render(&queue, &mut scene, cam, &view)?;
    assert!(renderer.forward_ao_pass.is_some());
    let sky_with_ao = support::read_texel::<4>(&device, &queue, &color, [32, 4])?;
    let crevice_with_ao = support::read_texel::<4>(&device, &queue, &color, [32, 38])?;
    assert_eq!(
        sky_no_ao, sky_with_ao,
        "forward AO must leave sky pixels completely untouched"
    );
    assert!(
        crevice_with_ao[0] + 15 < crevice_no_ao[0],
        "orthographic forward AO must darken recessed crevice: without={crevice_no_ao:?} with={crevice_with_ao:?}"
    );

    regressions::ao_after_opaque(&mut renderer, &queue, &mut scene, cam, &color)?;
    Ok(())
}
