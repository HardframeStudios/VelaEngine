//! Transparent surfaces of `LightingPipeline`, read before exposure and tone mapping.
#![cfg(all(
    feature = "lighting",
    feature = "hdr-transparency",
    feature = "texture-rgba8",
    not(target_arch = "wasm32")
))]
use crate::support;
use anyhow::{Context, Result, ensure};
use vela::{
    gpu::wgpu as w,
    lighting::{LightingPipeline, STAGE_HDR},
    prelude::*,
    simd::f16_to_f32,
    texture::{AlphaMode, MaterialTable, PbrMaterial, Texture, TextureLayout},
};

const SIZE: [u32; 2] = [32, 32];
const OPACITIES: [f32; 4] = [0., 0.12, 0.5, 1.];
/// Alpha of the layers of the base map.
const COVER: [u8; 3] = [255, 0, 51];

/// Clear glass keeps its whole reflection. Opacity dims what is behind it and brings in its
/// own diffuse light. A metal fades as a whole. The alpha of a map is another matter: nothing is there where it is zero.
#[test]
fn glass_keeps_its_reflection() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let texels = COVER.map(|alpha| [255, 255, 255, alpha]);
    let layout = TextureLayout {
        size: w::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: COVER.len() as u32,
        },
        format,
        mip_count: 1,
    };
    let maps = Texture::upload(&device, &queue, layout, &[texels.as_flattened()])?;
    let entry = |layer: u32, opacity: f32| PbrMaterial {
        base_map: Some(layer),
        alpha: AlphaMode::Blend,
        opacity,
        ..Default::default()
    };
    let mut entries = Vec::with_capacity(OPACITIES.len() + COVER.len());
    entries.extend(OPACITIES.map(|opacity| entry(0, opacity)));
    entries.extend((0..COVER.len() as u32).map(|layer| entry(layer, 0.5)));
    let mut pipe = LightingPipeline::new(&device, &queue, format, SIZE[0], SIZE[1], 32);
    pipe.settings.stages = STAGE_HDR;
    pipe.settings.hdr.linear_output = true;
    pipe.set_materials(MaterialTable::new(maps, entries))?;
    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    let camera = scene
        .add("camera")
        .at(0., 0., 4.)
        .with(Camera::orthographic(4., 0.1, 10.))
        .id();
    let quad = Geometry::plane_geometry(3., 3.)?;
    let wall = scene
        .add("wall")
        .with(Mesh::new(quad.clone(), Material::glow(Vec3::ZERO)))
        .id();
    let glass = Material {
        color: Vec3::splat(0.6),
        roughness: 0.1,
        ..Default::default()
    };
    let pane = scene
        .add("pane")
        .at(0., 0., 1.)
        .with(Mesh::new(quad, glass).with_material_id(0))
        .id();
    scene
        .add("sky")
        .with(HemisphereLight::new(Vec3::splat(4.), Vec3::splat(4.), 1.));
    let target = support::target(&device, format, SIZE).create_view(&Default::default());
    // The light in front of a dark and of a glowing wall: what the pane adds and lets through.
    let mut measure = |id: Option<u32>, metalness: f32| -> Result<(f32, f32)> {
        scene.set_visible(pane, id.is_some())?;
        let mesh = scene.get_mut::<Mesh>(pane).context("pane")?;
        (mesh.material_id, mesh.material.metalness) = (id, metalness);
        let mut seen = [0.; 2];
        for (light, seen) in [0., 8.].into_iter().zip(&mut seen) {
            let wall = scene.get_mut::<Mesh>(wall).context("wall")?;
            wall.material.emissive = Vec3::splat(light);
            pipe.render(&queue, &mut scene, camera, &target)?;
            let hdr = &pipe.renderer.screen.hdr_texture;
            let texel: [u8; 8] = support::read_texel(&device, &queue, hdr, [16, 16])?;
            *seen = f16_to_f32(u16::from_le_bytes([texel[0], texel[1]]));
        }
        Ok((seen[0], (seen[1] - seen[0]) / 8.))
    };
    let (wall, _) = measure(None, 0.)?;
    let mut panes = [(0., 0.); OPACITIES.len()];
    for (id, pane) in (0..).zip(&mut panes) {
        *pane = measure(Some(id), 0.)?;
        println!("opacity {}: {pane:?}", OPACITIES[id as usize]);
    }
    let near = |a: f32, b: f32| (a - b).abs() < 0.01 * b.abs().max(1.);
    let ([(clear, clears), .., (solid, solids)], add) = (panes, |(add, _): (f32, f32)| add);
    // Without opacity: the reflection of a dielectric seen straight on, about 4 %, and the rest
    // of the wall. The dark wall reflects a little of the sky as well.
    let own = clear - clears * wall;
    ensure!((0.93..0.98).contains(&clears), "lets through {clears}");
    ensure!(near(own, 4. * (1. - clears)), "reflects {own} of 4");
    ensure!(
        solids == 0. && solid > 5. * own,
        "opaque: {solid}, {solids}"
    );
    for (opacity, pane) in OPACITIES.into_iter().zip(panes) {
        let through = (1. - opacity) * clears;
        let want = own + opacity * (solid - own) + through * wall;
        ensure!(near(pane.1, through), "{opacity}: {pane:?}, {through}");
        ensure!(near(add(pane), want), "{opacity}: {pane:?}, {want}");
    }
    // The reflection of a metal is its colour: opacity takes it like the colour of paint.
    let (solid, _) = measure(Some(3), 1.)?;
    let (metal, through) = measure(Some(2), 1.)?;
    ensure!(near(through, 0.5), "half a metal lets through {through}");
    ensure!(near(metal, 0.5 * (solid + wall)), "{metal} for {solid}");
    let half = panes[2];
    for (id, cover) in (OPACITIES.len() as u32..).zip(COVER) {
        let (pane, cover) = (measure(Some(id), 0.)?, f32::from(cover) / 255.);
        let through = 1. - cover * (1. - half.1);
        let want = wall + cover * (half.0 - wall);
        ensure!(near(pane.1, through), "cover {cover}: {pane:?}, {through}");
        ensure!(near(pane.0, want), "cover {cover}: {pane:?}, {want}");
    }
    Ok(())
}
