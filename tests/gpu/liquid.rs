use crate::support;
use anyhow::{Context, Result};
use vela::{
    fluid::Liquid,
    gpu::{liquid::LiquidPass, wgpu as w},
    prelude::*,
};

#[test]
fn retiring_the_last_spray_preserves_the_bulk_layer() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let mut pass = LiquidPass::new(
        &device,
        w::TextureFormat::Rgba8UnormSrgb,
        w::Extent3d::default(),
        3,
    )
    .context("liquid pass")?;
    let view = RenderList::new();
    let mut bulk = Liquid::new(1, 0.5).context("bulk")?;
    let mut spray = Liquid::new(2, 0.1).context("spray")?;
    bulk.ball(Vec3::NEG_Z, 0., Vec3::ZERO, 0);
    for p in [Vec3::ZERO, Vec3::X * 0.1] {
        spray.ball(p, 0., Vec3::ZERO, 1);
    }
    spray.refresh_neighbors();
    assert_eq!(spray.pairs.len(), 1);
    assert!(pass.upload_layers(&queue, &view, &[&spray, &bulk]));
    assert_eq!(pass.instances.len(), 3);

    // Partial compaction still requires fresh pairs; a fully retired layer does not.
    spray.parcels.truncate(1);
    assert!(!pass.upload_layers(&queue, &view, &[&bulk, &spray]));
    assert!(pass.instances.is_empty());
    spray.parcels.clear();
    for layers in [[&spray, &bulk], [&bulk, &spray]] {
        assert!(pass.upload_layers(&queue, &view, &layers));
        assert_eq!(pass.instances.len(), 1);
    }
    Ok(())
}

#[cfg(all(feature = "hdr-liquid", feature = "lighting"))]
#[test]
fn indoor_hdr_liquid_stays_dark_without_lights_and_shades_crimson_under_point_light() -> Result<()>
{
    use vela::lighting::{
        HdrLiquidConfig, HdrLiquidResolve, LightingPipeline, STAGE_CLUSTERED_LIGHTS, STAGE_HDR,
    };

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;

    let mut pipe = LightingPipeline::new(
        &device,
        &queue,
        w::TextureFormat::Rgba8UnormSrgb,
        64,
        64,
        64,
    );
    pipe.settings.stages = STAGE_HDR | STAGE_CLUSTERED_LIGHTS;
    pipe.settings.hdr.enabled = true;
    pipe.settings.hdr.linear_output = true;

    let mut liquid = Liquid::new(16, 0.35).context("liquid")?;
    liquid.ball(Vec3::new(0.0, 0.0, 0.0), 0.25, Vec3::ZERO, 0);
    liquid.refresh_neighbors();

    let mut pass = LiquidPass::new(
        &device,
        w::TextureFormat::Rgba16Float,
        w::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
        32,
    )
    .context("liquid pass")?;
    let mut resolve = HdrLiquidResolve::new(&device, &pipe.renderer.lit_bgl);

    let cfg = HdrLiquidConfig::default();

    // 1. Pitch-black interior: zero lights, zero sky -> liquid must stay dark (no hardcoded blue sky!).
    let mut dark_scene = Scene::new();
    dark_scene.background = Vec3::ZERO;
    dark_scene.add("dark_hemi").with(HemisphereLight {
        sky_color: Vec3::ZERO,
        ground_color: Vec3::ZERO,
        intensity: 0.0,
    });
    let cam = dark_scene
        .add("cam")
        .at(0.0, 0.0, 2.0)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(55.0, 0.1, 40.0))
        .id();

    pipe.capture_extent(&mut dark_scene, cam, [64, 64])?;
    assert!(pass.upload(&queue, &pipe.list, &liquid));
    pipe.render_captured_hdr_with_effects(
        &queue,
        &mut dark_scene,
        cam,
        [64, 64],
        (
            |_, _| Ok(()),
            |p, list, enc| p.draw_liquid_hdr(&mut pass, &mut resolve, &queue, enc, list, cfg),
        ),
        |_| {},
    )?;
    let dark_px: [u8; 8] =
        support::read_texel(&device, &queue, &pipe.renderer.screen.hdr_texture, [32, 32])?;
    let dr = u16::from_le_bytes([dark_px[0], dark_px[1]]);
    let dg = u16::from_le_bytes([dark_px[2], dark_px[3]]);
    let db = u16::from_le_bytes([dark_px[4], dark_px[5]]);
    let da = u16::from_le_bytes([dark_px[6], dark_px[7]]);
    assert!(
        dr < 0x1400 && dg < 0x1400 && db < 0x1400,
        "pitch-black indoor HdrLiquidResolve glowed: fp16=({dr:#x},{dg:#x},{db:#x})"
    );
    assert_eq!(
        da, 0x3c00,
        "ColorWrites::COLOR must preserve hdr_view alpha == 1.0"
    );

    // 2. Lit interior with a bright white point light -> dark crimson blood shades red > green/blue!
    dark_scene
        .add("lamp")
        .at(0.4, 1.0, 1.5)
        .with(PointLight::new(Vec3::ONE, 18.0, 12.0));
    pipe.capture_extent(&mut dark_scene, cam, [64, 64])?;
    assert!(pass.upload(&queue, &pipe.list, &liquid));
    pipe.render_captured_hdr_with_effects(
        &queue,
        &mut dark_scene,
        cam,
        [64, 64],
        (
            |_, _| Ok(()),
            |p, list, enc| p.draw_liquid_hdr(&mut pass, &mut resolve, &queue, enc, list, cfg),
        ),
        |_| {},
    )?;
    let lit_px: [u8; 8] =
        support::read_texel(&device, &queue, &pipe.renderer.screen.hdr_texture, [32, 32])?;
    let lr = u16::from_le_bytes([lit_px[0], lit_px[1]]);
    let lg = u16::from_le_bytes([lit_px[2], lit_px[3]]);
    let lb = u16::from_le_bytes([lit_px[4], lit_px[5]]);
    assert!(
        lr > 0x2c00 && lr > lg && lr > lb,
        "lit crimson HdrLiquidResolve should be visibly red under PointLight: fp16=({lr:#x},{lg:#x},{lb:#x})"
    );
    Ok(())
}
