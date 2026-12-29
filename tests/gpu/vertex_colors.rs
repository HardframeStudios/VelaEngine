//! Opaque vertex tint in direct lighting and the visibility prepass.
#![cfg(all(
    feature = "vertex-colors",
    feature = "hdr",
    not(target_arch = "wasm32")
))]

use crate::support;
use vela::{
    gpu::wgpu as w,
    lighting::{LightingPipeline, STAGE_HDR},
    prelude::*,
};

#[test]
pub fn lighting_tints_whole_meshes_and_flat_clusters() -> Result<(), Box<dyn std::error::Error>> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let tex = support::target(&device, format, [64, 64]);
    let view = tex.create_view(&Default::default());
    let mut scene = Scene::new();
    scene
        .add("sky")
        .with(HemisphereLight::new(Vec3::ONE, Vec3::ONE, 1.));
    let camera = scene
        .add("camera")
        .at(0., 0., 3.)
        .with(Camera::orthographic(2., 0.1, 20.))
        .id();
    let mut lit = LightingPipeline::new(&device, &queue, format, 64, 64, 64);
    let plane = Geometry::plane_geometry(0.9, 0.9)?;
    scene
        .add("white")
        .at(0.5, 0., 0.)
        .with(Mesh::new(plane.clone(), Vec3::ONE));
    lit.render(&queue, &mut scene, camera, &view)?;
    assert!(lit.color_stream.is_none() && lit.renderer.vertex_colors.is_none());
    let id = scene
        .add("green")
        .at(-0.5, 0., 0.)
        .with(Mesh::new(
            plane.with_colors(vec![[0., 1., 0., 1.]; 4])?,
            Vec3::ONE,
        ))
        .id();
    for clustered in [false, true] {
        if clustered {
            let grid = Geometry::surface(16, 16, |u, v| {
                Vertex::new(Vec3::new(1.2 * u - 0.6, 2.4 * v - 1.2, 0.), Vec3::Z)
            })?;
            let green = grid.with_colors(vec![[0., 1., 0., 1.]; grid.vertices().len()])?;
            scene
                .get_mut::<Mesh>(id)
                .ok_or("missing mesh")?
                .set_geometry(green.clustered(16)?);
        }
        for stages in [0, STAGE_HDR] {
            lit.settings.stages = stages;
            lit.render(&queue, &mut scene, camera, &view)?;
            let frame = support::read_pixels(&device, &queue, &tex)?;
            let pixel = |x: usize| {
                let p = (64 * 32 + x) * 4;
                &frame[p..p + 3]
            };
            let (left, right) = (pixel(16), pixel(48));
            if clustered && lit.renderer.supports_gpu_cull {
                assert!(lit.color.total_gpu_clusters > 0);
            }
            assert!(left[1] > 140 && left[0] < 100 && left[2] < 100, "{left:?}");
            assert!(right.iter().all(|&c| c > 140), "{right:?}");
        }
    }
    Ok(())
}
