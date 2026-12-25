//! Maps that mirror or hold their edge: the shader turns the coordinate of a repeating sampler.
#![cfg(all(
    feature = "hdr-transparency",
    feature = "csm",
    feature = "texture-rgba8",
    not(target_arch = "wasm32")
))]
use crate::support;
use anyhow::{Context, Result, ensure};
use vela::{
    gpu::{self, wgpu as w},
    lighting::{LightingPipeline, STAGE_CSM, STAGE_HDR},
    prelude::*,
    simd::f16_to_f32,
    texture::{AlphaMode, MaterialTable, PbrMaterial, SamplerConfig, Texture, TextureLayout, Wrap},
};

const SIZE: [u32; 2] = [128, 96];
/// Texels along each side of the base map; the others are smaller, to have margins of their own.
const SIDE: u32 = 16;
/// The wall shows this range of coordinates: edges at -1, 0, 1 and 2, whole and odd copies.
const RANGE: [f32; 2] = [-1.7, 2.3];
const MODES: [[Wrap; 2]; 5] = [
    [Wrap::Mirror, Wrap::Mirror],
    [Wrap::Mirror, Wrap::Repeat],
    [Wrap::Repeat, Wrap::Mirror],
    [Wrap::Clamp, Wrap::Mirror],
    [Wrap::Clamp, Wrap::Clamp],
];

/// Dark at one side and bright at the other, so an edge that meets the opposite one shows.
fn texels(side: u32, salt: u32) -> Vec<u8> {
    (0..side * side)
        .flat_map(|i| {
            let (x, y) = (i % side * 15 / (side - 1), i / side * 15 / (side - 1));
            let noise = (i * 37 + salt * 101) % 23;
            let hole = if (x / 3 + y / 5) % 3 == 0 { 0 } else { 255 };
            [x * 14 + noise, y * 14 + noise, 230 - x * 7 - y * 5, hole].map(|c| c as u8)
        })
        .collect()
}

/// Up to +-0.4 aside, positive Z.
fn normals(side: u32) -> Vec<u8> {
    let mut texels = texels(side, 5);
    for [x, y, z, _] in texels.as_chunks_mut::<4>().0 {
        (*x, *y, *z) = (77 + *x / 5 * 2, 77 + *y / 5 * 2, 240);
    }
    texels
}

fn map(device: &w::Device, queue: &w::Queue, side: u32, mip0: Vec<u8>) -> Result<Texture> {
    let mut levels = vec![mip0];
    for mip in 1..=side.ilog2() {
        let (from, to) = ((side >> (mip - 1)) as usize, (side >> mip) as usize);
        let above = levels.last().context("mip")?;
        let mean = |i: usize| {
            let (x, y) = (i / 4 % to * 2, i / 4 / to * 2);
            let at = |dx, dy| u32::from(above[((y + dy) * from + x + dx) * 4 + i % 4]);
            ((at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1) + 2) / 4) as u8
        };
        let next = (0..to * to * 4).map(mean).collect();
        levels.push(next);
    }
    let layout = TextureLayout {
        size: w::Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: 1,
        },
        format: w::TextureFormat::Rgba8Unorm,
        mip_count: levels.len() as u32,
    };
    Ok(Texture::upload(device, queue, layout, &levels)?)
}

fn wall(width: f32, height: f32) -> Result<Geometry> {
    let [a, b] = RANGE;
    Ok(Geometry::plane_geometry(width, height)?.with_uvs(vec![[a, a], [b, a], [b, b], [a, b]])?)
}

fn hdr(device: &w::Device, queue: &w::Queue, pipe: &LightingPipeline) -> Result<Vec<[f32; 3]>> {
    let bytes = support::read_pixels(device, queue, &pipe.renderer.screen.hdr_texture)?;
    let half = |b: &[u8]| f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
    Ok(bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|p| [half(p), half(&p[2..]), half(&p[4..])])
        .collect())
}

/// What a sampler with this mode returns for a magnified map, from its description.
fn sample(texels: &[u8], side: u32, wrap: [Wrap; 2], uv: [f32; 2]) -> [f32; 3] {
    let side = side as i32;
    let texel = |i: i32, wrap| match wrap {
        Wrap::Repeat => i.rem_euclid(side),
        Wrap::Mirror => {
            let i = i.rem_euclid(2 * side);
            i.min(2 * side - 1 - i)
        }
        Wrap::Clamp => i.clamp(0, side - 1),
    };
    let [x, y] = uv.map(|c| c * side as f32 - 0.5);
    let mut sum = [0.; 3];
    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
        let share = |c: f32, d| {
            if d == 1 {
                c - c.floor()
            } else {
                1. - (c - c.floor())
            }
        };
        let weight = share(x, dx) * share(y, dy);
        let column = texel(x.floor() as i32 + dx, wrap[0]);
        let row = texel(y.floor() as i32 + dy, wrap[1]);
        for (c, sum) in sum.iter_mut().enumerate() {
            let value = texels[((row * side + column) * 4) as usize + c];
            *sum += weight * f32::from(value) / 255.;
        }
    }
    sum
}

/// Every pixel of a magnified map is what the definition of the mode says.
#[test]
fn a_mirrored_tile_matches_its_definition() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let source = texels(SIDE, 1);
    let maps = map(&device, &queue, SIDE, source.clone())?;
    let modes = [&MODES[..], &[[Wrap::Repeat; 2]]].concat();
    let entries: Vec<_> = modes
        .iter()
        .map(|&[u, v]| {
            let entry = PbrMaterial {
                emissive_map: Some(0),
                ..Default::default()
            };
            entry.with_wrap(u, v)
        })
        .collect();
    let mut table = MaterialTable::new(maps.clone(), entries);
    table.emissive = Some(maps);
    let mut pipe = LightingPipeline::new(&device, &queue, format, SIZE[0], SIZE[1], 4);
    pipe.settings.stages = STAGE_HDR;
    pipe.settings.hdr.linear_output = true;
    // The pipelines are there for maps that repeat; the table asks for the other ones.
    let mut repeating = table.clone();
    repeating.entries = [PbrMaterial {
        wrap: [Wrap::Repeat; 2],
        ..table.entries[0]
    }]
    .into();
    pipe.set_materials(repeating.clone())?;
    ensure!(!pipe.renderer.map_wraps.get());
    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    let camera = scene
        .add("camera")
        .at(0., 0., 4.)
        .with(Camera::orthographic(3., 0.1, 10.))
        .id();
    let quad = scene
        .add("wall")
        .with(Mesh::new(wall(4., 3.)?, Material::glow(Vec3::ONE)).with_material_id(0))
        .id();
    let target = support::target(&device, format, SIZE).create_view(&Default::default());
    pipe.render(&queue, &mut scene, camera, &target)?;
    let plain = hdr(&device, &queue, &pipe)?;
    pipe.set_materials(table)?;
    ensure!(pipe.renderer.map_wraps.get());
    for (id, &wrap) in modes.iter().enumerate() {
        scene.get_mut::<Mesh>(quad).context("wall")?.material_id = Some(id as u32);
        pipe.render(&queue, &mut scene, camera, &target)?;
        let mut worst = 0f32;
        for (i, seen) in hdr(&device, &queue, &pipe)?.iter().enumerate() {
            let (x, y) = (i as u32 % SIZE[0], i as u32 / SIZE[0]);
            let along = |c: f32| RANGE[0] + (RANGE[1] - RANGE[0]) * c;
            let u = along((x as f32 + 0.5) / SIZE[0] as f32);
            let v = along(1. - (y as f32 + 0.5) / SIZE[1] as f32);
            let expected = sample(&source, SIDE, wrap, [u, v]);
            for (seen, expected) in seen.iter().zip(expected) {
                worst = worst.max((seen - expected).abs());
            }
        }
        println!("{wrap:?}: at most {worst:.4} off");
        // Samplers place a texel on a grid of 1/256; a step between texels is up to 0.4 here.
        ensure!(worst < 0.008, "{wrap:?}: {worst}");
    }
    scene.get_mut::<Mesh>(quad).context("wall")?.material_id = Some(0);
    pipe.set_materials(repeating)?;
    pipe.render(&queue, &mut scene, camera, &target)?;
    ensure!(hdr(&device, &queue, &pipe)? == plain, "no way back");
    Ok(())
}

/// The forward renderer, against the sampler that mirrors in hardware.
#[test]
fn the_forward_renderer_mirrors_too() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8Unorm;
    let maps = map(&device, &queue, SIDE, texels(SIDE, 1))?;
    let mut scene = Scene::new();
    scene
        .add("wall")
        .with(Mesh::new(wall(4., 3.)?, 0xffffff).with_material_id(0));
    scene
        .add("sky")
        .with(HemisphereLight::new(Vec3::ONE, Vec3::ONE, 1.));
    let camera = scene
        .add("camera")
        .at(0., 0., 4.)
        .with(Camera::orthographic(3., 0.1, 10.))
        .id();
    let mirror = w::AddressMode::MirrorRepeat;
    for alpha in [AlphaMode::Opaque, AlphaMode::Mask(0.5), AlphaMode::Blend] {
        let entry = PbrMaterial {
            base_map: Some(0),
            alpha,
            ..Default::default()
        };
        let mut shot = |mode: Wrap, address| -> Result<Vec<u8>> {
            let mut table = MaterialTable::new(maps.clone(), [entry.with_wrap(mode, mode)]);
            let sampler = SamplerConfig {
                address_mode_u: address,
                address_mode_v: address,
                ..Default::default()
            };
            table.set_sampler(&device, sampler);
            let mut renderer = gpu::Renderer::with_materials(&device, format, 64, table)?;
            let pbr = renderer.pbr.as_mut().context("materials")?;
            let kept = pbr.set_material(&queue, 0, entry.with_wrap(Wrap::Mirror, mode));
            ensure!(kept == (mode == Wrap::Mirror), "{mode:?} took a mirror");
            let target = support::target(&device, format, SIZE);
            renderer.render(
                &queue,
                &mut scene,
                camera,
                &target.create_view(&Default::default()),
            )?;
            support::read_pixels(&device, &queue, &target)
        };
        let turned = shot(Wrap::Mirror, w::AddressMode::Repeat)?;
        let hardware = shot(Wrap::Repeat, mirror)?;
        let repeated = shot(Wrap::Repeat, w::AddressMode::Repeat)?;
        let off = |other: &[u8]| turned.iter().zip(other).map(|(a, b)| a.abs_diff(*b)).max();
        println!("{alpha:?}: {:?}", off(&hardware));
        ensure!(off(&hardware) <= Some(3), "{alpha:?}: {:?}", off(&hardware));
        ensure!(off(&repeated) > Some(40), "{alpha:?}: nothing to see");
    }
    Ok(())
}

/// All maps, ways to draw and distances against the sampler that has the mode in hardware.
#[test]
fn turned_coordinates_match_the_sampler() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let entry = |alpha| PbrMaterial {
        base_map: Some(0),
        normal_map: Some(0),
        orm_map: Some(0),
        emissive_map: Some(0),
        opacity: if alpha == AlphaMode::Mask(0.5) {
            1.
        } else {
            0.7
        },
        alpha,
        ..Default::default()
    };
    let alphas = [
        AlphaMode::Opaque,
        AlphaMode::Mask(0.5),
        AlphaMode::Blend,
        AlphaMode::Glass,
    ];
    let mut plain = MaterialTable::new(map(&device, &queue, SIDE, texels(SIDE, 1))?, []);
    plain.normal = Some(map(&device, &queue, 8, normals(8))?);
    plain.orm = Some(map(&device, &queue, 8, texels(8, 3))?);
    plain.emissive = Some(map(&device, &queue, 4, texels(4, 4))?);
    let pipeline = || {
        let mut pipe = LightingPipeline::new(&device, &queue, format, SIZE[0], SIZE[1], 8);
        pipe.settings.stages = STAGE_HDR | STAGE_CSM;
        pipe.settings.hdr.linear_output = true;
        pipe
    };
    let (mut turned, mut hardware) = (pipeline(), pipeline());
    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    let camera = scene
        .add("camera")
        .with(Camera::perspective(40., 0.1, 100.))
        .id();
    let tile = Material {
        color: Vec3::ONE,
        roughness: 1.,
        metalness: 0.3,
        emissive: Vec3::splat(0.2),
    };
    let quad = scene
        .add("wall")
        .with(Mesh::new(wall(4., 3.)?, tile).with_material_id(0))
        .id();
    // Shows the shadow of the holes of the cut-out wall.
    scene
        .add("behind")
        .at(0.3, -0.2, -1.)
        .with(Mesh::new(Geometry::plane_geometry(9., 9.)?, 0xffffff));
    scene
        .add("sun")
        .at(1., 2., 6.)
        .with(DirectionalLight::new(Vec3::ONE, 2.).with_shadows(true));
    scene
        .add("sky")
        .with(HemisphereLight::new(Vec3::ONE, Vec3::splat(0.3), 0.5));
    let target = support::target(&device, format, SIZE).create_view(&Default::default());
    // Magnified, minified about 3 and 12 times, and seen along the wall.
    let views = [
        ("near", Vec3::new(0.2, 0.1, 3.), 0.006),
        ("far", Vec3::new(1., 0.5, 14.), 0.01),
        ("farther", Vec3::new(1., 0.5, 50.), 0.01),
        ("along", Vec3::new(3.6, 0.2, 0.7), 0.025),
    ];
    for wrap in [MODES[0], MODES[1], MODES[3]] {
        let [u, v] = wrap;
        let mut table = plain.clone();
        table.entries = alphas.map(|alpha| entry(alpha).with_wrap(u, v)).into();
        turned.set_materials(table)?;
        let mut table = plain.clone();
        table.entries = alphas.map(entry).into();
        let address = |wrap| match wrap {
            Wrap::Repeat => w::AddressMode::Repeat,
            Wrap::Mirror => w::AddressMode::MirrorRepeat,
            Wrap::Clamp => w::AddressMode::ClampToEdge,
        };
        let sampler = SamplerConfig {
            address_mode_u: address(u),
            address_mode_v: address(v),
            ..Default::default()
        };
        table.set_sampler(&device, sampler);
        hardware.set_materials(table)?;
        for (name, eye, limit) in views {
            let place = scene.transform_mut(camera)?;
            place.position = eye;
            place.look_at(Vec3::ZERO, Vec3::Y);
            for (id, alpha) in alphas.iter().enumerate() {
                scene.get_mut::<Mesh>(quad).context("wall")?.material_id = Some(id as u32);
                turned.render(&queue, &mut scene, camera, &target)?;
                hardware.render(&queue, &mut scene, camera, &target)?;
                let a = hdr(&device, &queue, &turned)?;
                let b = hdr(&device, &queue, &hardware)?;
                let light = |p: &[f32; 3]| p.iter().sum::<f32>();
                let whole: f32 = b.iter().map(light).sum();
                let apart = |(a, b): (&[f32; 3], &[f32; 3])| {
                    a.iter().zip(b).map(|(a, b)| (a - b).abs()).sum::<f32>()
                };
                let off = a.iter().zip(&b).map(apart).sum::<f32>() / whole;
                println!("{wrap:?} {name} {alpha:?}: {:.3} %", 100. * off);
                ensure!(
                    whole > 1. && off < limit,
                    "{wrap:?} {name} {alpha:?}: {off}"
                );
            }
        }
    }
    Ok(())
}
