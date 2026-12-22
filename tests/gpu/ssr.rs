#![cfg(all(feature = "ssr", not(target_arch = "wasm32")))]

use crate::support;
use anyhow::Result;
use vela::{
    gpu::wgpu as w,
    lighting::{LightingPipeline, STAGE_HDR, STAGE_SSR},
    prelude::*,
};

#[test]
fn glossy_floor_reflects_emitter_but_not_sky_or_rough_surfaces() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8Unorm;
    let target = support::target(&device, format, [96, 96]);
    let view = target.create_view(&Default::default());
    let mut pipe = LightingPipeline::new(&device, &queue, format, 96, 96, 64);
    pipe.settings.stages = STAGE_HDR;
    let mut scene = Scene::new();
    let camera = scene
        .add("camera")
        .with(Camera::perspective(60., 0.1, 100.))
        .id();
    scene.add("mirror").at(0., -1.1, -5.).with(Mesh::new(
        Geometry::box_geometry(12., 0.2, 12.)?,
        Material::metal(Vec3::ONE, 0.1),
    ));
    let emitter = scene
        .add("red")
        .at(0., 0.5, -8.)
        .with(Mesh::new(
            Geometry::box_geometry(4., 3., 0.2)?,
            Material::glow(Vec3::X * 5.),
        ))
        .id();
    let sample = |pipe: &mut LightingPipeline, scene: &mut Scene, camera| -> Result<[u8; 4]> {
        pipe.render(&queue, scene, camera, &view)?;
        support::read_texel(&device, &queue, &target, [48, 72])
    };
    let env = sample(&mut pipe, &mut scene, camera)?;
    pipe.settings.set_stage(STAGE_SSR, true);
    let hit = sample(&mut pipe, &mut scene, camera)?;
    assert!(
        hit[0] > hit[1].saturating_add(80) && hit != env,
        "hit={hit:?} env={env:?}"
    );
    pipe.settings.ssr.max_roughness = 0.09;
    assert_eq!(sample(&mut pipe, &mut scene, camera)?, env);
    pipe.settings.ssr.max_roughness = 0.5;
    scene.transform_mut(emitter)?.position.x = 30.;
    assert_eq!(sample(&mut pipe, &mut scene, camera)?, env);
    // A single stride reaches the bottom viewport edge. Only the final
    // interval crosses the panel, well before the edge fade begins.
    let mut scene = Scene::new();
    let camera = scene
        .add("orthographic")
        .with(Camera::orthographic(4., 0.1, 100.))
        .id();
    scene
        .add("tilted mirror")
        .at(0., -1., -5.)
        .rotate(Quat::from_rotation_x(0.8_f32.asin()))
        .with(Mesh::new(
            Geometry::plane_geometry(3., 1.)?,
            Material::metal(Vec3::ONE, 0.1),
        ));
    scene.add("edge panel").at(0., -1.9, -5.18).with(Mesh::new(
        Geometry::plane_geometry(3., 0.8)?,
        Material::glow(Vec3::X * 5.),
    ));
    pipe.settings.ssr.steps = 1;
    let edge = sample(&mut pipe, &mut scene, camera)?;
    assert!(
        edge[0] > edge[1].saturating_add(80),
        "last interval: {edge:?}"
    );
    Ok(())
}

#[cfg(all(
    feature = "ssr",
    feature = "hdr-transparency",
    feature = "gpu-crawlers",
    feature = "hdr-water",
    feature = "mip-blur",
    feature = "clustered-lights",
    feature = "area-lights"
))]
#[test]
fn low_roughness_ssr_hdr_water_crawlers_and_post_effects_mips() -> Result<()> {
    use vela::lighting::{
        CrawlerHdrConfig, CrawlerHdrPass, HdrWaterConfig, HdrWaterPass, STAGE_SSR,
    };
    use vela::physics::crawlers::{
        Colony, POINTS, Spine, SpinePackParams, WormFrame, pack_chain_spines,
    };

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let mut pipe = LightingPipeline::new(&device, &queue, format, 96, 96, 64);
    pipe.settings.hdr.enabled = true;
    pipe.settings.hdr.linear_output = true;
    pipe.settings.hdr.hdr_blur_mips_after_effects = true;
    pipe.settings.set_stage(STAGE_SSR, true);
    // Test roughness < 0.08 works with max_roughness = 0.06 (previously broken by >= 0.08 clamp!)
    pipe.settings.ssr.max_roughness = 0.06;

    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    let camera = scene
        .add("camera")
        .at(0., 1.2, 3.2)
        .look_at(Vec3::new(0., 0.1, 0.))
        .with(Camera::perspective(55., 0.1, 50.))
        .id();
    // Mirror-smooth dark floor (roughness = 0.02 < 0.08) + bright red emissive panel above it
    scene.add("mirror_floor").at(0., -0.2, 0.).with(Mesh::new(
        Geometry::plane_geometry(8., 8.)?,
        Material::metal(Vec3::splat(0.9), 0.02),
    ));
    scene.add("red_lamp").at(0., 1.2, -1.5).with(Mesh::new(
        Geometry::plane_geometry(2.5, 1.5)?,
        Material::glow(Vec3::new(8., 0., 0.)),
    ));

    // Render linear HDR with CrawlerHdrPass + HdrWaterPass inside `effects`!
    let mut crawler_pass = CrawlerHdrPass::new(&device, &pipe.renderer.lit_bgl, POINTS * 4);
    let mut water_pass = HdrWaterPass::new(&device, &pipe.renderer.lit_bgl);
    let col = Colony::new(
        vela::physics::crawlers::Settings {
            count: 2,
            settle_ticks: 2,
            ..Default::default()
        },
        &[],
    )
    .ok_or_else(|| anyhow::anyhow!("colony init failed"))?;
    let mut spines: Vec<Spine> = vec![[[0.; 4]; 3]; col.points.len()];
    for (w_idx, worm) in col.worms.iter().enumerate() {
        let mut hf: Option<WormFrame> = None;
        let off = w_idx * POINTS;
        pack_chain_spines(
            &col.previous[off..off + POINTS],
            &col.points[off..off + POINTS],
            SpinePackParams {
                alpha: 1.0,
                tint: worm.tint,
                frequency: worm.frequency,
                fallback_axis: worm.axis,
            },
            &mut hf,
            &mut spines[off..off + POINTS],
        );
    }
    crawler_pass.prepare(&device, &queue, &spines, CrawlerHdrConfig::default());

    let water_cfg = HdrWaterConfig {
        origin: [-3., -3.],
        size: [6., 6.],
        water_y: 0.05,
        ssr_strength: 0.9,
        ..Default::default()
    };

    pipe.capture_extent(&mut scene, camera, [96, 96])?;
    pipe.render_captured_hdr_with_effects(
        &queue,
        &mut scene,
        camera,
        [96, 96],
        (
            |_, _| Ok(()),
            |p, list, enc| {
                p.draw_crawlers_hdr(&crawler_pass, enc, 2);
                p.draw_water_hdr(&mut water_pass, &queue, enc, list, water_cfg);
                p.encode_hdr_blur_mips(enc);
            },
        ),
        |_| {},
    )?;
    // Verify post-effects HDR mip pyramid was built cleanly (>= 5 mips for 96x96)
    let views = pipe.screen_views();
    assert!(
        views.hdr_mip_count >= 5,
        "expected 5 HDR mips, got {}",
        views.hdr_mip_count
    );

    // Explicit front-face winding + STAGE_SHADOW_CACHE CSM visibility check for CrawlerHdrPass:
    // Place a single straight worm right across the center of view, lit by sun + point light.
    let mut worm_scene = Scene::new();
    worm_scene.background = Vec3::ZERO;
    worm_scene.add("sun").at(0., 5., 5.).with(
        DirectionalLight::new(Vec3::ONE, 4.0)
            .with_target(Vec3::ZERO)
            .with_shadows(true),
    );
    let worm_cam = worm_scene
        .add("cam")
        .at(0., 0., 2.2)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(55., 0.1, 50.))
        .id();
    let straight: Vec<vela::glam::Vec3A> = (0..POINTS)
        .map(|i| vela::glam::Vec3A::new(-0.9 + i as f32 * 0.14, 0., 0.))
        .collect();
    let mut straight_spines: Vec<Spine> = vec![[[0.; 4]; 3]; POINTS];
    let mut straight_hf: Option<WormFrame> = None;
    pack_chain_spines(
        &straight,
        &straight,
        SpinePackParams {
            alpha: 1.0,
            tint: 0.5,
            frequency: 6.0,
            fallback_axis: vela::glam::Vec3A::Z,
        },
        &mut straight_hf,
        &mut straight_spines,
    );
    crawler_pass.prepare(
        &device,
        &queue,
        &straight_spines,
        CrawlerHdrConfig {
            link: 0.14,
            radius: 0.25,
            ..Default::default()
        },
    );
    pipe.capture_extent(&mut worm_scene, worm_cam, [64, 64])?;
    pipe.render_captured_hdr_with_effects(
        &queue,
        &mut worm_scene,
        worm_cam,
        [64, 64],
        (
            |_, _| Ok(()),
            |p, _list, enc| {
                p.draw_crawlers_hdr(&crawler_pass, enc, 1);
            },
        ),
        |_| {},
    )?;
    let worm_px: [u8; 8] =
        support::read_texel(&device, &queue, &pipe.renderer.screen.hdr_texture, [32, 32])?;
    let wr = u16::from_le_bytes([worm_px[0], worm_px[1]]);
    let wg = u16::from_le_bytes([worm_px[2], worm_px[3]]);
    let wb = u16::from_le_bytes([worm_px[4], worm_px[5]]);
    // FP16 0x2c00 is 0.0625; a sunlit worm right in front of the camera must be clearly lit!
    assert!(
        wr > 0x2c00 || wg > 0x2c00 || wb > 0x2c00,
        "CrawlerHdrPass center pixel was black/culled: fp16=({wr:#x}, {wg:#x}, {wb:#x})"
    );

    // Pitch-black indoor water sanity check: zero lights, zero emissive, zero sky -> water stays dark!
    let mut dark_scene = Scene::new();
    dark_scene.background = Vec3::ZERO;
    dark_scene.add("dark_hemi").with(HemisphereLight {
        sky_color: Vec3::ZERO,
        ground_color: Vec3::ZERO,
        intensity: 0.,
    });
    let dark_cam = dark_scene
        .add("cam")
        .at(0., 1.2, 3.0)
        .look_at(Vec3::new(0., 0.0, 0.))
        .with(Camera::perspective(55., 0.1, 50.))
        .id();
    dark_scene
        .add("basement_floor")
        .at(0., -0.5, 0.)
        .with(Mesh::new(
            Geometry::plane_geometry(8., 8.)?,
            Material::from(Vec3::splat(0.3)),
        ));
    pipe.capture_extent(&mut dark_scene, dark_cam, [64, 64])?;
    pipe.render_captured_hdr_with_effects(
        &queue,
        &mut dark_scene,
        dark_cam,
        [64, 64],
        (
            |_, _| Ok(()),
            |p, list, enc| {
                p.draw_water_hdr(&mut water_pass, &queue, enc, list, water_cfg);
            },
        ),
        |_| {},
    )?;
    // Read center texel from dark HDR target -> must be ~0 (no hardcoded blue sky / cyan rim glow!)
    let mut enc = device.create_command_encoder(&Default::default());
    let buf = device.create_buffer(&w::BufferDescriptor {
        label: Some("dark water probe"),
        size: 256,
        usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    enc.copy_texture_to_buffer(
        w::TexelCopyTextureInfo {
            texture: &pipe.renderer.screen.hdr_texture,
            mip_level: 0,
            origin: w::Origin3d { x: 32, y: 32, z: 0 },
            aspect: w::TextureAspect::All,
        },
        w::TexelCopyBufferInfo {
            buffer: &buf,
            layout: w::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: Some(1),
            },
        },
        w::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([enc.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    buf.slice(..).map_async(w::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device.poll(w::PollType::wait_indefinitely())?;
    rx.recv()??;
    let raw = buf.slice(..8).get_mapped_range()?;
    let r = u16::from_le_bytes([raw[0], raw[1]]);
    let g = u16::from_le_bytes([raw[2], raw[3]]);
    let b = u16::from_le_bytes([raw[4], raw[5]]);
    drop(raw);
    buf.unmap();
    // FP16 0x0000 is exact 0.0 (allowing tiny < 0.001 = 0x1400)
    assert!(
        r < 0x1400 && g < 0x1400 && b < 0x1400,
        "pitch-black indoor HdrWaterPass glowed: fp16=({r:#x}, {g:#x}, {b:#x})"
    );
    Ok(())
}

#[cfg(all(feature = "ssr", feature = "hdr-transparency", feature = "pbr"))]
#[test]
fn low_roughness_mirror_and_blend_puddle_reflect_emissive_via_ssr() -> Result<()> {
    use vela::texture::{AlphaMode, MaterialTable, PbrMaterial, Texture, TextureLayout};

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8Unorm;
    let target = support::target(&device, format, [96, 96]);
    let view = target.create_view(&Default::default());
    let mut pipe = LightingPipeline::new(&device, &queue, format, 96, 96, 64);
    pipe.settings.stages = STAGE_HDR;

    // 1. Opaque mirror with roughness = 0.02 (< old hardcoded 0.08 clamp) and max_roughness = 0.05!
    let mut scene = Scene::new();
    let camera = scene
        .add("camera")
        .with(Camera::perspective(60., 0.1, 100.))
        .id();
    scene.add("mirror").at(0., -1.1, -5.).with(Mesh::new(
        Geometry::box_geometry(12., 0.2, 12.)?,
        Material::metal(Vec3::ONE, 0.02),
    ));
    scene.add("red").at(0., 0.5, -8.).with(Mesh::new(
        Geometry::box_geometry(4., 3., 0.2)?,
        Material::glow(Vec3::X * 5.),
    ));
    pipe.settings.ssr.max_roughness = 0.05;
    pipe.render(&queue, &mut scene, camera, &view)?;
    let env: [u8; 4] = support::read_texel(&device, &queue, &target, [48, 72])?;
    pipe.settings.set_stage(STAGE_SSR, true);
    pipe.render(&queue, &mut scene, camera, &view)?;
    let mirror_hit: [u8; 4] = support::read_texel(&device, &queue, &target, [48, 72])?;
    assert!(
        mirror_hit[0] > mirror_hit[1].saturating_add(80) && mirror_hit != env,
        "roughness=0.02 failed SSR with max_roughness=0.05: hit={mirror_hit:?} env={env:?}"
    );

    // 2. Translucent AlphaMode::Blend puddle (roughness = 0.04, opacity = 0.75) over dark floor!
    let white = Texture::upload(
        &device,
        &queue,
        TextureLayout {
            size: w::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            format: w::TextureFormat::Rgba8UnormSrgb,
            mip_count: 1,
        },
        &[&[255; 4]],
    )?;
    pipe.set_materials(MaterialTable::new(
        white,
        [PbrMaterial {
            base_map: Some(0),
            alpha: AlphaMode::Blend,
            opacity: 0.75,
            ..Default::default()
        }],
    ))?;
    let mut blend_scene = Scene::new();
    let bcam = blend_scene
        .add("camera")
        .with(Camera::perspective(60., 0.1, 100.))
        .id();
    blend_scene
        .add("dark_base")
        .at(0., -1.35, -5.)
        .with(Mesh::new(
            Geometry::box_geometry(12., 0.2, 12.)?,
            Material::from(Vec3::splat(0.05)),
        ));
    blend_scene.add("puddle").at(0., -1.1, -5.).with(
        Mesh::new(
            Geometry::box_geometry(12., 0.2, 12.)?,
            Material::metal(Vec3::ONE, 0.04),
        )
        .with_material_id(0),
    );
    blend_scene.add("red_lamp").at(0., 0.5, -8.).with(Mesh::new(
        Geometry::box_geometry(4., 3., 0.2)?,
        Material::glow(Vec3::X * 6.),
    ));
    pipe.settings.ssr.max_roughness = 0.25;
    pipe.settings.set_stage(STAGE_SSR, false);
    pipe.render(&queue, &mut blend_scene, bcam, &view)?;
    let blend_no_ssr: [u8; 4] = support::read_texel(&device, &queue, &target, [48, 72])?;
    pipe.settings.set_stage(STAGE_SSR, true);
    pipe.render(&queue, &mut blend_scene, bcam, &view)?;
    let blend_ssr: [u8; 4] = support::read_texel(&device, &queue, &target, [48, 72])?;
    assert!(
        blend_ssr[0] > blend_no_ssr[0].saturating_add(40)
            && blend_ssr[0] > blend_ssr[1].saturating_add(40),
        "AlphaMode::Blend puddle failed SSR reflection: ssr={blend_ssr:?} no_ssr={blend_no_ssr:?}"
    );
    Ok(())
}

#[cfg(all(
    feature = "lighting",
    feature = "mip-blur",
    feature = "hdr-water",
    feature = "gpu-crawlers",
    feature = "decals",
    feature = "water",
    feature = "crawlers",
    feature = "post"
))]
#[test]
fn hdr_blur_views_water_chunks_decals_and_group0_includes() -> Result<()> {
    use vela::lighting::{
        CrawlerChunkMeta, CrawlerHdrConfig, CrawlerHdrPass, DecalInstance, HdrBlurMips,
        HdrDecalsConfig, HdrDecalsPass, HdrExtraSpot, HdrWaterConfig, HdrWaterPass, HdrWaterWave,
        LightingPipeline, STAGE_CLUSTERED_LIGHTS, STAGE_HDR, STAGE_HEIGHT_FOG,
    };
    use vela::physics::crawlers::{SpinePackParams, WormFrame, pack_chain_spines};
    use vela::water::Ripples;

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;

    // 1. Validate custom Group 0 GLSL shader compilation via shader_include_dir() + lit_group0_defines().
    let custom_glsl = r#"#version 450
#include "lit_group0.glsl"
#ifdef STAGE_VERTEX
void main() {
    vec2 p = vec2(gl_VertexIndex == 1 ? 3.0 : -1.0, gl_VertexIndex == 2 ? 3.0 : -1.0);
    gl_Position = vec4(p, 0.5, 1.0);
}
#endif
#ifdef STAGE_FRAGMENT
layout(location = 0) out vec4 o_color;
void main() {
    vec3 c = lit_apply_fog(frame.radiance.rgb * 0.1, vec3(0.0), 4.0);
    o_color = vec4(c, 1.0);
}
#endif
"#;
    let inc_dir = std::path::Path::new(vela::lighting::shader_include_dir());
    let defines = vela::lighting::lit_group0_defines();
    let mut pp = vela_shader::preprocess_str_with_includes(custom_glsl, &[inc_dir])?;
    pp.define_enabled(&defines);
    let contract = vela::lighting::contracts::lit_group0_contract("custom_group0_test")
        .vertex_entry("custom_vs")
        .fragment_entry("custom_fs");
    let compiled = vela_shader::compile_preprocessed(pp, contract)?;
    assert!(compiled.wgsl.contains("@vertex") && compiled.wgsl.contains("@fragment"));

    // 2. Setup indoor HDR pipeline with STAGE_HEIGHT_FOG and AfterEffects mip blur.
    let mut pipe = LightingPipeline::new(
        &device,
        &queue,
        w::TextureFormat::Rgba8UnormSrgb,
        64,
        64,
        64,
    );
    pipe.settings.stages = STAGE_HDR | STAGE_CLUSTERED_LIGHTS | STAGE_HEIGHT_FOG;
    pipe.settings.hdr.enabled = true;
    pipe.settings.hdr.linear_output = true;
    pipe.settings.hdr.blur_mips = Some(HdrBlurMips::AfterEffects);

    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    scene
        .add("lamp")
        .at(0.0, 2.2, 0.0)
        .with(PointLight::new(Vec3::ONE, 12.0, 12.0));
    scene.add("floor").at(0.0, 0.0, 0.0).with(Mesh::new(
        Geometry::box_geometry(10.0, 0.2, 10.0)?,
        Material::from(Vec3::splat(0.55)),
    ));
    let cam = scene
        .add("cam")
        .at(0.0, 2.2, 2.2)
        .look_at(Vec3::new(0.0, 0.1, 0.0))
        .with(Camera::perspective(55.0, 0.1, 40.0))
        .id();

    // 3. Verify HdrDecalsPass projects onto floor with Group 0 lighting, preserves HDR alpha,
    //    and reuses 2-slot camera cache cleanly on Metal.
    let mut decals_pass = HdrDecalsPass::new(&device, &pipe.renderer.lit_bgl, 16);
    let red_decal = DecalInstance::from_surface(
        Vec3::new(0.0, 0.1, 0.0),
        Vec3::Y,
        Vec3::X,
        Vec3::new(2.0, 2.0, 0.6),
        [0.95, 0.05, 0.05, 0.92],
    )
    .with_material(0.18, 1.4, 0.2, 0.15);
    decals_pass.prepare(&device, &queue, &[red_decal], HdrDecalsConfig::default());

    // Baseline without decal.
    pipe.capture_extent(&mut scene, cam, [64, 64])?;
    pipe.render_captured_hdr_with_effects(
        &queue,
        &mut scene,
        cam,
        [64, 64],
        (|_, _| Ok(()), |_p, _l, _e| {}),
        |_| {},
    )?;
    let base_px: [u8; 8] =
        support::read_texel(&device, &queue, &pipe.renderer.screen.hdr_texture, [32, 32])?;
    let base_r = u16::from_le_bytes([base_px[0], base_px[1]]);
    let base_g = u16::from_le_bytes([base_px[2], base_px[3]]);

    // With red OBB decal + verifying disjoint hdr_blur_view & single-dispatch skip!
    let mut blur_view_present = false;
    let mut max_lod = 0.0f32;
    pipe.capture_extent(&mut scene, cam, [64, 64])?;
    pipe.render_captured_hdr_with_effects(
        &queue,
        &mut scene,
        cam,
        [64, 64],
        (
            |_, _| Ok(()),
            |p, _l, enc| {
                p.draw_decals_hdr(&mut decals_pass, enc, 1);
                p.encode_hdr_blur_mips(enc);
                let v = p.screen_views();
                blur_view_present = v.hdr_blur_view.is_some();
                max_lod = v.max_blur_lod();
            },
        ),
        |_| {},
    )?;
    assert!(
        blur_view_present,
        "hdr_blur_view (mips 1..N) should be present when hdr_mip_count > 1"
    );
    assert!(
        max_lod >= 1.0,
        "max_blur_lod() should be >= 1.0, got {max_lod}"
    );
    assert!(
        pipe.renderer.vis_resolve.mips_encoded.get(),
        "mips_encoded should record explicit effects-stage dispatch"
    );

    let decal_px: [u8; 8] =
        support::read_texel(&device, &queue, &pipe.renderer.screen.hdr_texture, [32, 32])?;
    let dec_r = u16::from_le_bytes([decal_px[0], decal_px[1]]);
    let dec_g = u16::from_le_bytes([decal_px[2], decal_px[3]]);
    let dec_a = u16::from_le_bytes([decal_px[6], decal_px[7]]);
    assert!(
        dec_r > dec_g && dec_g < base_g,
        "red OBB decal should redden center floor texel: base=({base_r:#x},{base_g:#x}) decal=({dec_r:#x},{dec_g:#x})"
    );
    assert_eq!(
        dec_a, 0x3c00,
        "ColorWrites::COLOR must preserve hdr_view alpha == 1.0 (0x3c00), got {dec_a:#x}"
    );

    // 4. Dual-camera extent swap (64x64 <-> 48x48) populates both slots cleanly.
    pipe.capture_extent(&mut scene, cam, [48, 48])?;
    pipe.render_captured_hdr_with_effects(
        &queue,
        &mut scene,
        cam,
        [48, 48],
        (
            |_, _| Ok(()),
            |p, _l, enc| p.draw_decals_hdr(&mut decals_pass, enc, 1),
        ),
        |_| {},
    )?;
    assert!(
        decals_pass.slots[0].is_some() && decals_pass.slots[1].is_some(),
        "HdrDecalsPass 2-slot cache should hold both camera extents"
    );

    // 5. HdrWaterPass with sliding Ripples::shift_cells + 4 Gerstner waves + HdrExtraSpot + 2-slot cache.
    let mut ripples =
        Ripples::new(32, 32, 0.25, 0.4).ok_or_else(|| anyhow::anyhow!("Ripples::new failed"))?;
    ripples.origin = vela::glam::Vec2::new(-4.0, -4.0);
    ripples.splash(vela::glam::Vec2::ZERO, 0.35, 1.0);
    ripples.step(1.0 / 60.0);
    ripples.shift_cells(2, -1);
    assert!((ripples.origin.x - (-3.5)).abs() < 1e-4 && (ripples.origin.y - (-4.25)).abs() < 1e-4);

    let mut heights = vec![0.0f32; ripples.width * ripples.height];
    assert!(ripples.pack_interior(&mut heights));

    let mut water_pass = HdrWaterPass::new(&device, &pipe.renderer.lit_bgl);
    water_pass.upload_ripples(
        &device,
        &queue,
        ripples.width as u32,
        ripples.height as u32,
        &heights,
    );
    let extra_spot = HdrExtraSpot {
        position: [0.0, 2.2, 2.2],
        range: 12.0,
        direction: [0.0, -0.7, -0.7],
        cos_outer: 0.75,
        color: [14.0, 12.6, 11.2],
        cos_inner: 0.92,
    };
    let mut water_cfg = HdrWaterConfig {
        origin: [-3.0, -3.0],
        size: [6.0, 6.0],
        water_y: 0.3,
        ripple_origin: [ripples.origin.x, ripples.origin.y],
        ripple_spacing: ripples.spacing,
        ripple_scale: 0.2,
        wave_count: 1,
        extra_spot,
        ..Default::default()
    };
    water_cfg.waves[0] = HdrWaterWave {
        direction: [0.97, 0.24],
        k: std::f32::consts::TAU / 1.4,
        amplitude: 0.015,
        omega: 3.5,
        phase: 0.0,
    };
    for extent in [[64, 64], [48, 48]] {
        pipe.capture_extent(&mut scene, cam, extent)?;
        pipe.render_captured_hdr_with_effects(
            &queue,
            &mut scene,
            cam,
            extent,
            (
                |_, _| Ok(()),
                |p, list, enc| p.draw_water_hdr(&mut water_pass, &queue, enc, list, water_cfg),
            ),
            |_| {},
        )?;
    }
    assert!(
        water_pass.slots[0].is_some() && water_pass.slots[1].is_some(),
        "HdrWaterPass 2-slot cache should hold both camera extents"
    );

    // 6. CrawlerHdrPass::with_bead_count + prepare_chunks (torn front/rear halves + wound + extra_spot).
    const BEADS: u32 = 12;
    let mut crawler_pass =
        CrawlerHdrPass::with_bead_count(&device, &pipe.renderer.lit_bgl, 8, BEADS);
    let pts_a: Vec<vela::glam::Vec3A> = (0..6)
        .map(|i| vela::glam::Vec3A::new(-0.9 + i as f32 * 0.14, 0.35, 0.0))
        .collect();
    let pts_b: Vec<vela::glam::Vec3A> = (0..6)
        .map(|i| vela::glam::Vec3A::new(0.2 + i as f32 * 0.14, 0.35, 0.0))
        .collect();
    let mut spines = vec![[[0.0f32; 4]; 3]; 12];
    let (mut hf_a, mut hf_b): (Option<WormFrame>, Option<WormFrame>) = (None, None);
    pack_chain_spines(
        &pts_a,
        &pts_a,
        SpinePackParams {
            alpha: 1.0,
            tint: 0.4,
            frequency: 5.0,
            fallback_axis: vela::glam::Vec3A::Z,
        },
        &mut hf_a,
        &mut spines[0..6],
    );
    pack_chain_spines(
        &pts_b,
        &pts_b,
        SpinePackParams {
            alpha: 1.0,
            tint: 0.4,
            frequency: 5.0,
            fallback_axis: vela::glam::Vec3A::Z,
        },
        &mut hf_b,
        &mut spines[6..12],
    );
    let metas = [
        CrawlerChunkMeta {
            bead_offset: 0,
            bead_count: 6,
            cap_flags: 2,
            u_start: 0.0,
            wound_u: 5.0,
            wound_severity: 0.9,
            wetness: 0.85,
            total_beads: 12.0,
            wound_angle: 0.5,
            _pad: [0.0; 3],
        },
        CrawlerChunkMeta {
            bead_offset: 6,
            bead_count: 6,
            cap_flags: 1,
            u_start: 6.0,
            wound_u: 6.5,
            wound_severity: 0.9,
            wetness: 0.85,
            total_beads: 12.0,
            wound_angle: -0.7,
            _pad: [0.0; 3],
        },
    ];
    let crawler_cfg = CrawlerHdrConfig {
        link: 0.14,
        radius: 0.2,
        extra_spot,
        wetness: 0.2,
        time: 1.25,
        tear_flare: 0.25,
        tear_jaggedness: 0.18,
        core_bulge: 0.35,
        wound_gash_depth: 0.45,
        ..Default::default()
    };
    crawler_pass.prepare_chunks(&device, &queue, &spines, &metas, crawler_cfg);

    pipe.capture_extent(&mut scene, cam, [64, 64])?;
    pipe.render_captured_hdr_with_effects(
        &queue,
        &mut scene,
        cam,
        [64, 64],
        (
            |_, _| Ok(()),
            |p, _l, enc| p.draw_crawlers_hdr(&crawler_pass, enc, 2),
        ),
        |_| {},
    )?;

    // 7. Offscreen HdrWaterPass frustum culling skips snapshot allocation completely.
    let mut culled_water = HdrWaterPass::new(&device, &pipe.renderer.lit_bgl);
    let mut offscreen_cfg = water_cfg;
    offscreen_cfg.origin = [500.0, 500.0];
    offscreen_cfg.size = [4.0, 4.0];
    offscreen_cfg.cull_frustum = true;
    offscreen_cfg.ceiling_bounce = 0.6;
    offscreen_cfg.wave_amp = 0.01;
    offscreen_cfg.wave_freq = 4.0;
    pipe.capture_extent(&mut scene, cam, [64, 64])?;
    pipe.render_captured_hdr_with_effects(
        &queue,
        &mut scene,
        cam,
        [64, 64],
        (
            |_, _| Ok(()),
            |p, list, enc| p.draw_water_hdr(&mut culled_water, &queue, enc, list, offscreen_cfg),
        ),
        |_| {},
    )?;
    assert!(
        culled_water.slots[0].is_none() && culled_water.slots[1].is_none(),
        "offscreen water basin with cull_frustum=true must skip HDR snapshot copy"
    );

    // 8. HdrDecalsPass supports stable seed, wall drips, age drying, and decal kinds.
    let mut drip_decals = HdrDecalsPass::new(&device, &pipe.renderer.lit_bgl, 8);
    let d0 = DecalInstance::from_surface(
        Vec3::new(0.0, 0.5, 0.0),
        Vec3::Z,
        Vec3::X,
        Vec3::new(0.6, 0.6, 0.2),
        [0.45, 0.01, 0.01, 0.95],
    )
    .with_seed(42.0)
    .with_age(2.5)
    .with_drip_rate(0.22)
    .with_kind(0.0);
    let d1 = d0.with_kind(1.0).with_seed(17.0);
    drip_decals.prepare(
        &device,
        &queue,
        &[d0, d1],
        HdrDecalsConfig {
            extra_spot,
            ..Default::default()
        },
    );
    pipe.render_captured_hdr_with_effects(
        &queue,
        &mut scene,
        cam,
        [64, 64],
        (
            |_, _| Ok(()),
            |p, _l, enc| p.draw_decals_hdr(&mut drip_decals, enc, 2),
        ),
        |_| {},
    )?;
    Ok(())
}
