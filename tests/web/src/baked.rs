//! Prototype check: baked light by map and by vertex, on surfaces without a base texture.
use crate::{Checked, SIZE, read_back, text};
use vela::{
    gpu::wgpu as w,
    lighting::{LightingPipeline, gpu_baked::*},
    prelude::*,
};

fn pack(light: [f32; 3]) -> u32 {
    let top = light.iter().fold(0f32, |a, b| a.max(*b));
    let e = (top.log2().floor() as i32).max(-16) + 1;
    let unit = 2f32.powi(e - 9);
    let q = light.map(|c| (c / unit).round() as u32);
    q[0] | q[1] << 9 | q[2] << 18 | ((e + 15) as u32) << 27
}

/// `common.glsl::tonemap` of `light` as an 8-bit pixel.
fn pixel(light: [f32; 3]) -> [i32; 3] {
    light.map(|c| {
        let c = (c * (c * 2.51 + 0.03)) / (c * (c * 2.43 + 0.59) + 0.14);
        (c.clamp(0., 1.) * 255.).round() as i32
    })
}

pub async fn baked(device: &w::Device, queue: &w::Queue, target: &w::Texture) -> Checked<String> {
    let view = target.create_view(&Default::default());
    let mut pipe = LightingPipeline::new(device, queue, target.format(), SIZE, SIZE, 64);
    pipe.pipelines().compile().await;
    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    let camera = scene
        .add("camera")
        .at(0., 0., 4.)
        .with(Camera::orthographic(4., 0.1, 10.))
        .id();
    // By map, by vertex, switched off, a metal by map, and one with no baked light at all.
    let panel = Geometry::plane_geometry(0.6, 3.).map_err(text)?;
    let matt = Material {
        roughness: 1.,
        ..Default::default()
    };
    let kinds = [
        matt,
        matt,
        matt,
        Material {
            metalness: 1.,
            ..matt
        },
        matt,
    ];
    for (i, material) in kinds.into_iter().enumerate() {
        scene
            .add("panel")
            .at(i as f32 * 0.8 - 1.6, 0., 0.)
            .with(Mesh::new(panel.clone(), material));
    }
    let ambient = 0.2;
    scene
        .add("ambient")
        .with(HemisphereLight::new(Vec3::ONE, Vec3::ONE, ambient));

    // Two layers, the left and the right half of the first apart: the rectangle picks a half.
    let (first, second, wrong) = ([0.2, 0.4, 0.1], [0.1, 0.05, 0.3], [5., 0., 0.]);
    let weights = [0.5, 2., 0., 0.];
    let sum: [f32; 3] = std::array::from_fn(|c| first[c] * weights[0] + second[c] * weights[1]);
    const SIDE: u32 = 4;
    let maps = BakedLight::maps(device, SIDE, 2);
    for level in 0..maps.mip_level_count() {
        let side = SIDE >> level;
        for layer in 0..2 {
            let texels: Vec<u32> = (0..side * side)
                .map(|i| match layer {
                    0 if side > 1 && i % side >= side / 2 => pack(wrong),
                    0 => pack(first),
                    _ => pack(second),
                })
                .collect();
            queue.write_texture(
                w::TexelCopyTextureInfo {
                    texture: &maps,
                    mip_level: level,
                    origin: w::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
                    aspect: w::TextureAspect::All,
                },
                bytemuck_bytes(&texels).as_slice(),
                w::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(side * 4),
                    rows_per_image: Some(side),
                },
                w::Extent3d {
                    width: side,
                    height: side,
                    depth_or_array_layers: 1,
                },
            );
        }
    }
    // Words per vertex: uv1, then the light of two sets.
    let vertices: Vec<u32> = (0..4096)
        .flat_map(|_| [0x8000_8000, pack(first), pack(second)])
        .collect();
    let row = |layers: [u32; 4], sets, weights| BakedInstance {
        rect: [0., 0., 0.5, 1.],
        weights,
        layers,
        vertices: [
            0,
            3,
            sets,
            1 + layers.iter().filter(|l| **l != NO_LIGHT).count() as u32,
        ],
        density: [1., 0., 0., 0.],
    };
    let by_map = [0, 1, NO_LIGHT, NO_LIGHT];
    let none = [NO_LIGHT; 4];
    let rows = [
        row(by_map, 0, weights),
        row(none, 2, weights),
        row(by_map, 0, [0.; 4]),
        row(by_map, 0, weights),
    ];
    let state = &pipe.renderer.baked;
    pipe.renderer.baked.bg = BakedLight::bind(
        device,
        queue,
        &state.bgl,
        &state.sampler,
        Some(&vertices),
        &rows,
        &maps,
    );
    for _ in 0..2 {
        pipe.render(queue, &mut scene, camera, &view)
            .map_err(text)?;
    }
    let dark = read_back(device, queue, target).await?;
    let at = |pixels: &[u8], i: usize| {
        let x = ((i as f32 * 0.8 - 1.6 + 2.) * 16.) as usize;
        let at = (SIZE as usize * 32 + x) * 4;
        [0, 1, 2].map(|c| i32::from(pixels[at + c]))
    };
    let seen: Vec<_> = (0..5).map(|i| at(&dark, i)).collect();

    // White at normal incidence, roughness 1: what `brdf_energy` leaves to the diffuse part.
    let white = 1.
        - (0.0009550482
            + 0.04361319
            + 0.02689388
            + 0.09557713
            + 0.07216771
            + 0.2860915
            + 0.1683745)
            / (0.07274718
                + 0.2099944
                + 0.005873079
                + 0.1696892
                + 0.1063894
                + 0.1869936
                + 0.02473659
                + 0.2234005);
    let specular = 0.04 * white * (1. + 0.04 * (1. / white - 1.));
    let lit = pixel(sum.map(|c| c * (1. - specular) + ambient * specular));
    let off = pixel([ambient * specular; 3]);
    let plain = pixel([ambient; 3]);
    let said = format!("seen {seen:?}, expected {lit:?} {lit:?} {off:?} {plain:?} {plain:?}");
    let near = |a: [i32; 3], b: [i32; 3]| a.iter().zip(b).all(|(a, b)| (a - b).abs() <= 2);
    if ![lit, lit, off, plain, plain]
        .iter()
        .zip(&seen)
        .all(|(e, s)| near(*e, *s))
    {
        return Err(format!("baked light: {said}"));
    }

    // The sun is in the baked light: only its glint may be added, while the plain panel brightens.
    scene
        .add("sun")
        .at(0., 0., 5.)
        .with(DirectionalLight::new(Vec3::ONE, 3.));
    pipe.render(queue, &mut scene, camera, &view)
        .map_err(text)?;
    let sunny = read_back(device, queue, target).await?;
    let gain: Vec<_> = (0..5).map(|i| at(&sunny, i)[0] - seen[i][0]).collect();
    if gain[0] > 20 || gain[0] != gain[1] || gain[4] < 60 {
        return Err(format!("the sun added {gain:?} of 255"));
    }
    Ok(format!("{said}; the sun added {gain:?}"))
}

fn bytemuck_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}
