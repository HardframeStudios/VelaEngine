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
