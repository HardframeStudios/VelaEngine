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
/// own diffuse light. A metal fades as a whole, and so does everything with `Blend`: at zero it
/// is gone. Nothing is there either where the alpha of the map is zero.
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
    let entry = |alpha, layer: u32, opacity: f32| PbrMaterial {
        base_map: Some(layer),
        alpha,
        opacity,
        ..Default::default()
    };
    let (glass, blend) = (AlphaMode::Glass, AlphaMode::Blend);
    let mut entries = Vec::with_capacity(2 * OPACITIES.len() + COVER.len());
    entries.extend(OPACITIES.map(|opacity| entry(glass, 0, opacity)));
    entries.extend(OPACITIES.map(|opacity| entry(blend, 0, opacity)));
    entries.extend((0..COVER.len() as u32).map(|layer| entry(glass, layer, 0.5)));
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
    let bare = measure(None, 0.)?;
    let (wall, _) = bare;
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
    let first = OPACITIES.len() as u32;
    ensure!(measure(Some(first), 0.)? == bare, "a trace of what is gone");
    for (id, opacity) in (first..).zip(OPACITIES) {
        let (pane, want) = (measure(Some(id), 0.)?, wall + opacity * (solid - wall));
        ensure!(near(pane.1, 1. - opacity), "fade {opacity}: {pane:?}");
        ensure!(near(pane.0, want), "fade {opacity}: {pane:?}, {want}");
    }
    // The reflection of a metal is its colour: opacity takes it like the colour of paint.
    let (solid, _) = measure(Some(3), 1.)?;
    let (metal, through) = measure(Some(2), 1.)?;
    ensure!(near(through, 0.5), "half a metal lets through {through}");
    ensure!(near(metal, 0.5 * (solid + wall)), "{metal} for {solid}");
    let half = panes[2];
    for (id, cover) in (2 * first..).zip(COVER) {
        let (pane, cover) = (measure(Some(id), 0.)?, f32::from(cover) / 255.);
        let through = 1. - cover * (1. - half.1);
        let want = wall + cover * (half.0 - wall);
        ensure!(near(pane.1, through), "cover {cover}: {pane:?}, {through}");
        ensure!(near(pane.0, want), "cover {cover}: {pane:?}, {want}");
    }
    Ok(())
}

/// Neither kind of transparent surface writes depth or a shadow, an opaque one does both.
#[cfg(feature = "csm")]
#[test]
fn transparent_surfaces_cast_no_shadow() -> Result<()> {
    use vela::lighting::STAGE_CSM;
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let layout = TextureLayout {
        size: w::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        format,
        mip_count: 1,
    };
    let entries =
        [AlphaMode::Opaque, AlphaMode::Blend, AlphaMode::Glass].map(|alpha| PbrMaterial {
            alpha,
            opacity: 0.5,
            ..Default::default()
        });
    let white = Texture::upload(&device, &queue, layout, &[&[255; 4]])?;
    let mut pipe = LightingPipeline::new(&device, &queue, format, SIZE[0], SIZE[1], 256);
    pipe.settings.stages = STAGE_HDR | STAGE_CSM;
    pipe.settings.hdr.linear_output = true;
    pipe.set_materials(MaterialTable::new(white, entries))?;
    let mut scene = Scene::new();
    let camera = scene
        .add("camera")
        .at(0., 0., 4.)
        .with(Camera::orthographic(4., 0.1, 10.))
        .id();
    let paper = Material {
        color: Vec3::ONE,
        roughness: 1.,
        ..Default::default()
    };
    let wall = Mesh::new(Geometry::plane_geometry(8., 8.)?, paper);
    scene.add("wall").with(wall.with_shadows(true));
    // The sun comes from the right, so the shadow lies to the left of what casts it.
    let sun = DirectionalLight::new(Vec3::ONE, 3.).with_shadows(true);
    scene.add("sun").at(5., 0., 5.).with(sun);
    let slab = Geometry::box_geometry(1., 1., 0.1)?;
    let slab = scene
        .add("slab")
        .at(0.2, 0., 1.)
        .with(Mesh::new(slab, paper).with_shadows(true))
        .id();
    let target = support::target(&device, format, SIZE).create_view(&Default::default());
    let mut shade = |id: Option<u32>| -> Result<f32> {
        scene.set_visible(slab, id.is_some())?;
        scene.get_mut::<Mesh>(slab).context("slab")?.material_id = id;
        pipe.render(&queue, &mut scene, camera, &target)?;
        let hdr = &pipe.renderer.screen.hdr_texture;
        // 0.8 metres to the left of the middle.
        let texel: [u8; 8] = support::read_texel(&device, &queue, hdr, [9, 16])?;
        Ok(f16_to_f32(u16::from_le_bytes([texel[0], texel[1]])))
    };
    let lit = shade(None)?;
    let opaque = shade(Some(0))?;
    ensure!(opaque < 0.5 * lit, "no shadow to miss: {opaque} of {lit}");
    for id in [1, 2] {
        let seen = shade(Some(id))?;
        ensure!(
            (seen - lit).abs() < 0.01 * lit,
            "mode {id}: {seen} of {lit}"
        );
    }
    Ok(())
}

/// The modes of a `.vela` file.
#[cfg(feature = "asset")]
#[test]
fn a_file_names_every_alpha_mode() -> Result<()> {
    use vela::asset::{AssetData, Surface};
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let codes = [0, 1, 2, 3];
    let asset = AssetData::<&str, ()> {
        materials: codes
            .map(|alpha| Surface {
                alpha,
                ..Default::default()
            })
            .into(),
        geometries: Vec::new(),
        nodes: Vec::new(),
        #[cfg(feature = "asset-volume")]
        volumes: Vec::new(),
        #[cfg(feature = "asset-scene")]
        components: Vec::new(),
        images: Default::default(),
        #[cfg(feature = "asset-light")]
        light: Default::default(),
        diffuse: None,
    };
    let layout = TextureLayout {
        size: w::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        format: w::TextureFormat::Rgba8UnormSrgb,
        mip_count: 1,
    };
    let white = || Texture::upload(&device, &queue, layout, &[&[255; 4]]);
    let table = asset.material_table(|_| Ok(None), white)?;
    let modes = table.entries.iter().map(|entry| entry.alpha);
    let all = [
        AlphaMode::Opaque,
        AlphaMode::Mask(0.5),
        AlphaMode::Blend,
        AlphaMode::Glass,
    ];
    ensure!(modes.eq(all), "{:?}", table.entries);
    Ok(())
}
