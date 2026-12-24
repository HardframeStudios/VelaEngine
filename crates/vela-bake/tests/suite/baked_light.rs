//! Light by vertex and the second UV set reach the file without loss.
use crate::vertices::{Doc, Random};
use anyhow::{Context, Result, ensure};
use std::sync::Arc;
use vela::asset::{Asset, light::*};
use vela_bake::{Bake, BakeOptions, gltf::import_with_options, light::*};

/// Two nodes share one grid of split quads: every corner is there twice, with the same
/// position and normal. `layers` planes of uneven light for both nodes.
fn scene(layers: usize, uv1: bool, color: bool) -> Result<(Vec<u8>, LightInput, Vec<[f32; 3]>)> {
    let mut random = Random(7);
    let mut positions = Vec::new();
    for quad in 0..6u8 {
        let x = f32::from(quad);
        positions.extend([[x, 0., 0.], [x + 1., 0., 0.], [x + 1., 1., 0.], [x, 1., 0.]]);
    }
    let n = positions.len();
    let indices: Vec<u32> = (0..6)
        .flat_map(|q| [0, 1, 2, 0, 2, 3].map(|i| q * 4 + i))
        .collect();
    let mut d = Doc::default();
    let (p, i) = (d.floats(&positions), d.indices(&indices));
    let normals = d.floats(&vec![[0., 0., 1.]; n]);
    let mut attributes = format!(r#""POSITION":{p},"NORMAL":{normals}"#);
    if uv1 {
        let uvs: Vec<_> = (0..n)
            .map(|v| [v as f32 / 97., 1. - v as f32 / 89.])
            .collect();
        attributes += &format!(r#","TEXCOORD_1":{}"#, d.floats(&uvs));
    }
    if color {
        attributes += &format!(r#","COLOR_0":{}"#, d.floats(&vec![[0.25, 0.5, 1.]; n]));
    }
    let glb = d.glb(&format!(
        r#""meshes":[{{"primitives":[{{"attributes":{{{attributes}}},"indices":{i}}}]}}],"nodes":[{{"mesh":0}},{{"mesh":0,"translation":[0,3,0]}}],"scenes":[{{"nodes":[0,1]}}],"scene":0"#
    ))?;
    let mut input = LightInput {
        layers: (0..layers)
            .map(|l| LightLayer {
                name: format!("layer {l}"),
                contains: CONTAINS_LOCAL,
            })
            .collect(),
        groups: vec![LightGroup {
            layers: [layers.min(1) as u32, 0, 0, 0],
            weights: [1., 0., 0., 0.],
        }],
        ..LightInput::default()
    };
    for node in 0..2 {
        let mut plane = || (0..n).map(|_| random.below(1 << 30) as u32).collect();
        let planes = (0..layers).map(|_| plane()).collect();
        input
            .by_vertex
            .insert((node, 0), SourceLight { planes, group: 1 });
    }
    Ok((glb, input, positions))
}

fn bake(glb: &[u8], input: &LightInput) -> Result<Bake> {
    let opts = BakeOptions {
        light: Some(Arc::new(input.clone())),
        light_uv: Some(1),
        ..BakeOptions::default()
    };
    import_with_options(glb, None, &opts)
}

#[test]
fn every_corner_keeps_its_light_through_the_file() -> Result<()> {
    for layers in [1, 3, 5] {
        for (uv1, color) in [(false, false), (true, false), (true, true)] {
            let (glb, input, positions) = scene(layers, uv1, color)?;
            let bytes = bake(&glb, &input)?.encode()?;
            let asset = Asset::read(&bytes)?;
            ensure!(
                asset.geometries.len() == 1,
                "light must not copy the geometry"
            );
            ensure!(asset.light.layers == input.layers && asset.light.surfaces.len() == 2);
            let g = &asset.geometries[0];
            ensure!(g.attributes().light_uvs.is_some() == uv1 && g.colors().is_some() == color);
            let clusters = g.clusters().context("clusters")?;
            let faces = clusters.source_triangles.as_deref().context("faces")?;
            for surface in &asset.light.surfaces {
                let stream = &asset.light.streams[surface.stream as usize - 1];
                let source = &input.by_vertex[&(surface.node as usize - 1, 0)];
                for (tri, &face) in g.indices().as_chunks::<3>().0.iter().zip(faces) {
                    let quad = face as usize / 2 * 4;
                    let own = [[0, 1, 2], [0, 2, 3]][face as usize % 2].map(|i| quad + i);
                    for &v in tri {
                        let place = g.vertices()[v as usize].position;
                        let at = own
                            .into_iter()
                            .find(|&i| positions[i] == place)
                            .context("corner")?;
                        for (plane, wanted) in stream.planes.iter().zip(&source.planes) {
                            assert_eq!(plane[v as usize], wanted[at]);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn a_file_without_light_keeps_its_bytes() -> Result<()> {
    let (glb, _, _) = scene(0, false, true)?;
    let plain = import_with_options(&glb, None, &BakeOptions::default())?.encode()?;
    assert_eq!(plain, bake(&glb, &LightInput::default())?.encode()?);
    assert!(u32::from_le_bytes(plain[4..8].try_into()?) < LIGHT_VERSION);
    Ok(())
}

#[test]
fn broken_light_is_an_error() -> Result<()> {
    let (glb, input, _) = scene(3, true, false)?;
    let mut short = input.clone();
    short.by_vertex.get_mut(&(1, 0)).context("light")?.planes[1].pop();
    assert!(bake(&glb, &short).is_err());
    let mut few = input.clone();
    few.by_vertex
        .get_mut(&(0, 0))
        .context("light")?
        .planes
        .pop();
    assert!(bake(&glb, &few).is_err());
    let good = bake(&glb, &input)?;
    let bytes = good.encode()?;
    for end in 0..bytes.len() {
        assert!(Asset::read(&bytes[..end]).is_err(), "cut at {end}");
    }
    type Spoil = fn(&mut AssetLight);
    let spoils: [Spoil; 7] = [
        |l| l.layers = vec![LightLayer::default(); MAX_LAYERS + 1],
        |l| l.groups[0].layers[3] = 4,
        |l| l.groups[0].weights[2] = -0.5,
        |l| l.groups[0].weights[0] = f32::NAN,
        |l| l.surfaces[1].node = 9,
        |l| l.surfaces[1].stream = 3,
        |l| {
            (l.layers[0].contains, l.layers[1].contains) = (CONTAINS_SUN, CONTAINS_SKY);
            l.groups[0].layers = [1, 2, 0, 0];
        },
    ];
    for (i, spoil) in spoils.into_iter().enumerate() {
        let mut bad = bake(&glb, &input)?;
        spoil(&mut bad.light);
        if bad.light.layers.len() > MAX_LAYERS {
            let plane = bad.light.streams[0].planes[0].clone();
            for s in &mut bad.light.streams {
                s.planes = vec![plane.clone(); MAX_LAYERS + 1];
            }
        }
        assert!(bad.encode().is_err(), "spoiled light {i} was accepted");
    }
    Ok(())
}

#[test]
fn shared_exponent_colours_round_to_the_nearest() {
    let unpack =
        |w: u32| [0, 9, 18].map(|s| (w >> s & 511) as f32 * 2f32.powi((w >> 27) as i32 - 24));
    let mut random = Random(11);
    for _ in 0..20_000 {
        let c = [(); 3].map(|()| 2f32.powf(random.below(3000) as f32 / 100. - 15.) * 1.0371);
        let top = c.into_iter().fold(0., f32::max);
        for (a, b) in c.into_iter().zip(unpack(pack_rgb9e5(c))) {
            assert!((a - b).abs() <= top / 510., "{c:?}");
        }
    }
    assert_eq!(pack_rgb9e5([f32::NAN, -1., 0.]) & 0x7ff_ffff, 0);
    assert_eq!(unpack(pack_rgb9e5([1e9; 3])), [RGB9E5_MAX; 3]);
}
