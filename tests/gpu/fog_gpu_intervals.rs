//! The same homogeneous medium should transmit the same light regardless of
//! which passes own the near, shaft and far intervals of a camera ray.
#![cfg(all(feature = "gpu", feature = "lighting", not(target_arch = "wasm32")))]

use crate::support;
use anyhow::Result;
use vela::{
    gpu::wgpu as w,
    lighting::{
        DebugView, LightingPipeline, STAGE_FROXEL_FOG, STAGE_GOD_RAYS, STAGE_HDR, STAGE_HEIGHT_FOG,
    },
    prelude::*,
};

#[test]
fn one_medium_across_shrinking_grid_sky_and_geometry() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let target = |height| support::target(&device, format, [128, height]);
    let small = target(64);
    let view = small.create_view(&Default::default());
    let mut scene = Scene::new();
    let cam = scene
        .add("eye")
        .with(Camera::perspective(70.0, 0.1, 200.0))
        .id();
    scene
        .add("foreground")
        .at(0.0, 0.0, -6.0)
        .with(Mesh::new(Geometry::box_geometry(3.0, 3.0, 1.0)?, Vec3::ONE));
    scene.update_world();
    let mut pipe = LightingPipeline::new(&device, &queue, format, 128, 64, 512);
    pipe.settings.debug_view = DebugView::FogTransmittance;
    pipe.settings.fog.layers[0].density = 0.04;
    pipe.settings.fog.layers[0].falloff = 0.0;
    pipe.settings.fog.sky_max_distance = 40.0;
    pipe.settings.stages = STAGE_HDR | STAGE_HEIGHT_FOG;
    pipe.render(&queue, &mut scene, cam, &view)?;
    let reference = support::read_pixels(&device, &queue, &small)?;
    let samples = [(64, 32), (16, 16), (104, 48)].map(|(x, y)| (y * 128 + x) * 4);
    assert!(
        reference[samples[0]] > reference[samples[1]],
        "missing foreground"
    );

    pipe.settings.stages = STAGE_HDR | STAGE_GOD_RAYS;
    pipe.settings.god_rays.extinction = 0.04;
    pipe.settings.god_rays.max_distance = 40.0;
    pipe.render(&queue, &mut scene, cam, &view)?;
    let shafts = support::read_pixels(&device, &queue, &small)?;
    pipe.settings.stages |= STAGE_HEIGHT_FOG | STAGE_FROXEL_FOG;
    pipe.settings.god_rays.extinction = 0.3; // ignored when sharing height fog
    pipe.settings.god_rays.max_distance = 23.0;
    pipe.settings.froxel_fog.max_distance = 12.0;
    pipe.settings.froxel_fog.tile_pixel_shift = 3;
    let large = target(96);
    pipe.render(
        &queue,
        &mut scene,
        cam,
        &large.create_view(&Default::default()),
    )?;
    pipe.settings.froxel_fog.z_slices = 16;
    for _ in 0..2 {
        pipe.render(&queue, &mut scene, cam, &view)?;
    }
    let combined = support::read_pixels(&device, &queue, &small)?;
    assert_eq!(pipe.renderer.volumetric.froxel_alloc, [16, 8, 16]);
    for i in samples {
        for actual in [shafts[i], combined[i]] {
            assert!(
                reference[i].abs_diff(actual) <= 3,
                "pixel {}: analytic {}, measured {actual}",
                i / 4,
                reference[i]
            );
        }
    }

    // Emptying the medium must leave neither an illuminated history trail
    // nor residual shafts from the independent GodRayConfig.extinction.
    pipe.settings.debug_view = DebugView::VolumetricInscatter;
    pipe.settings.fog.layers[0].density = 0.0;
    pipe.render(&queue, &mut scene, cam, &view)?;
    let cleared = support::read_pixels(&device, &queue, &small)?;
    for i in samples {
        assert_eq!(&cleared[i..i + 3], &[0, 0, 0]);
    }
    pipe.settings.debug_view = DebugView::Lit;
    for enabled in [false, true, false] {
        pipe.settings.hdr.edge_aa = enabled;
        pipe.render(&queue, &mut scene, cam, &view)?;
        assert_eq!(
            pipe.renderer.screen.hdr_texture.width(),
            if enabled { 128 } else { 1 }
        );
    }
    Ok(())
}
