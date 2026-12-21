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
