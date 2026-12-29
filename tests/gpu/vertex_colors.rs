//! Vertex tint in the built-in opaque passes.
#![cfg(all(
    feature = "vertex-colors",
    any(feature = "hdr", all(feature = "pbr", feature = "texture-rgba8")),
    not(target_arch = "wasm32")
))]

use crate::support;
#[cfg(feature = "hdr")]
use vela::lighting::{LightingPipeline, STAGE_HDR};
use vela::{gpu::wgpu as w, prelude::*};

#[cfg(feature = "hdr")]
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

#[cfg(all(feature = "pbr", feature = "texture-rgba8"))]
#[test]
pub fn pbr_tint_matches_material_rgb_for_opaque_and_mask() -> Result<(), Box<dyn std::error::Error>>
{
    use vela::{
        geometry::Material,
        gpu::Renderer,
        texture::{Texture, TextureLayout},
    };
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let target = support::target(&device, format, [64, 64]);
    let view = target.create_view(&Default::default());
    let base = Texture::upload(
        &device,
        &queue,
        TextureLayout {
            format,
            size: w::Extent3d::default(),
            mip_count: 1,
        },
        &[&[255, 255, 0, 180]],
    )?;
    let table = MaterialTable::new(
        base,
        [
            AlphaMode::Opaque,
            AlphaMode::Mask(0.5),
            AlphaMode::Mask(0.9),
        ]
        .map(|alpha| PbrMaterial {
            base_map: Some(0),
            alpha,
            ..Default::default()
        }),
    );
    #[cfg(feature = "glsl")]
    for contract in vela::shader_contracts::pbr_color_contracts() {
        use vela::gpu::vertex_colors;
        let wgsl = match contract.name.as_ref() {
            "scene_pbr_vc" => vertex_colors::PBR_SHADER,
            #[cfg(feature = "forward-transmittance")]
            "scene_pbr_transmittance_vc" => vertex_colors::PROJECTOR_SHADER,
            name => return Err(format!("unknown colored PBR variant {name}").into()),
        };
        contract.validate_wgsl(wgsl)?;
        crate::shaders::assert_clean_wgsl(&contract.name, wgsl);
    }
    let mut renderer = Renderer::with_materials(&device, format, 1, table)?;
    let plane = Geometry::plane_geometry(0.5, 0.5)?;
    let cyan = Vec3::new(0., 1., 1.);
    let tinted = plane.with_colors(vec![[0., 1., 1., 1.]; 4])?;
    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    scene
        .add("sky")
        .with(HemisphereLight::new(Vec3::ONE, Vec3::ONE, 1.));
    let camera = scene
        .add("camera")
        .at(0., 0., 3.)
        .with(Camera::orthographic(2., 0.1, 20.))
        .id();
    let mut objects = Vec::with_capacity(3);
    for id in 0..3 {
        let material = Material {
            color: cyan,
            metalness: if id == 0 { 1. } else { 0. },
            ..Default::default()
        };
        let mesh = Mesh::new(plane.clone(), material).with_material_id(id);
        objects.push(
            scene
                .add("pbr")
                .at((id as f32 - 1.) * 0.65, 0., 0.)
                .with(mesh)
                .id(),
        );
    }
    renderer.render(&queue, &mut scene, camera, &view)?;
    let expected = support::read_pixels(&device, &queue, &target)?;
    assert!(renderer.vertex_colors.is_none());
    for x in [11, 32] {
        assert!(expected[(32 * 64 + x) * 4 + 1] > 140);
    }
    assert_eq!(expected[(32 * 64 + 53) * 4 + 1], 0);
    for object in objects {
        let mesh = scene.get_mut::<Mesh>(object).ok_or("missing mesh")?;
        mesh.material.color = Vec3::ONE;
        mesh.set_geometry(tinted.clone());
    }
    for _ in 0..2 {
        renderer.render(&queue, &mut scene, camera, &view)?;
        let frame = support::read_pixels(&device, &queue, &target)?;
        assert!(
            frame == expected,
            "vertex tint should match the same base factor before the BRDF"
        );
    }
    assert_eq!(renderer.color_pipeline_builds, 1);
    Ok(())
}
