//! Baked light and the second UV set reach the file without loss.
use crate::vertices::{Doc, Random};
use anyhow::{Context, Result, ensure};
use std::sync::Arc;
use vela::asset::{Asset, AssetError, LIGHT_VERSION, light::*};
use vela_bake::{Bake, BakeOptions, WarningKind, gltf::import_with_options, light::*};

const QUADS: usize = 6;

/// What the primitive holds besides positions and normals.
#[derive(Clone, Copy, Default)]
struct Look {
    light_uv: bool,
    color: bool,
    /// Leave the normals out, so every corner becomes a vertex of its own.
    flat: bool,
}

/// Two nodes share a strip of quads. Where quads meet, every corner is there twice with the
/// same position and normal.
fn strip(look: Look) -> Result<(Vec<u8>, Vec<[f32; 3]>)> {
    let mut positions = Vec::with_capacity(QUADS * 4);
    for quad in 0..QUADS as u8 {
        let x = f32::from(quad);
        positions.extend([[x, 0., 0.], [x + 1., 0., 0.], [x + 1., 1., 0.], [x, 1., 0.]]);
    }
    let n = positions.len();
    let indices: Vec<u32> = (0..QUADS as u32)
        .flat_map(|q| [0, 1, 2, 0, 2, 3].map(|i| q * 4 + i))
        .collect();
    let mut d = Doc::default();
    let (p, i) = (d.floats(&positions), d.indices(&indices));
    let mut attributes = format!(r#""POSITION":{p}"#);
    if !look.flat {
        let normals = d.floats(&vec![[0., 0., 1.]; n]);
        attributes += &format!(r#","NORMAL":{normals}"#);
    }
    if look.light_uv {
        attributes += &format!(r#","TEXCOORD_1":{}"#, d.floats(&light_uvs()));
    }
    if look.color {
        let colors = d.floats(&vec![[0.25, 0.5, 1.]; n]);
        attributes += &format!(r#","COLOR_0":{colors}"#);
    }
    let glb = d.glb(&format!(
        r#""meshes":[{{"primitives":[{{"attributes":{{{attributes}}},"indices":{i}}}]}}],"nodes":[{{"mesh":0}},{{"mesh":0,"translation":[0,3,0]}}],"scenes":[{{"nodes":[0,1]}}],"scene":0"#
    ))?;
    Ok((glb, positions))
}

fn light_uvs() -> Vec<[f32; 2]> {
    let uv = |v: usize| [v as f32 / 97., 1. - v as f32 / 89.];
    (0..QUADS * 4).map(uv).collect()
}

fn layer(l: usize) -> LightLayer {
    LightLayer {
        name: format!("layer {l}"),
        contains: LightContent::LOCAL,
        map: Some(LightMap {
            file: format!("maps/{l}.ktx2"),
            size: 64,
            encoding: LightEncoding::SquareRoot {
                range: 1.5 + l as f32,
            },
        }),
    }
}

/// Uneven light by vertex for both nodes, each in a group of its own.
fn by_vertex(layers: usize) -> LightInput {
    let mut random = Random(7);
    let mut input = LightInput {
        layers: (0..layers).map(layer).collect(),
        groups: vec![LightGroup::default(); 2],
        ..LightInput::default()
    };
    input.groups[1].active[2] = (layers as u32, 0.25);
    for node in 0..2 {
        let mut plane = || {
            let value = |_| random.below(1 << 30) as u32;
            Some((0..QUADS * 4).map(value).collect())
        };
        let light = SourceSurface::Vertices((0..layers).map(|_| plane()).collect());
        let group = node as u32 + 1;
        input
            .surfaces
            .insert((node, 0), SourceLight { group, light });
    }
    input
}

fn by_map(input: &mut LightInput, node: usize) {
    let light = SourceSurface::Maps {
        rect: [0.25, 0.5, 0.5, 0.25],
        texels_per_metre: 40.,
    };
    input
        .surfaces
        .insert((node, 0), SourceLight { group: 2, light });
}

fn bake(glb: &[u8], input: &LightInput) -> Result<Bake> {
    let opts = BakeOptions {
        light: Some(Arc::new(input.clone())),
        light_uv: Some(1),
        ..BakeOptions::default()
    };
    import_with_options(glb, None, &opts)
}

/// Compare the light, and the UV set when there is one, of every corner of every node.
fn compare(asset: &Asset<'_>, input: &LightInput, positions: &[[f32; 3]]) -> Result<()> {
    let uvs = light_uvs();
    for surface in &asset.light.surfaces {
        let source = &input.surfaces[&(surface.node as usize - 1, 0)];
        assert_eq!(surface.group, source.group);
        let geometry = asset.nodes[surface.node as usize - 1].0.geometry;
        let g = &asset.geometries[geometry as usize - 1];
        let faces = g
            .clusters()
            .and_then(|c| c.source_triangles.as_deref())
            .context("source faces")?;
        ensure!(faces.len() == QUADS * 2);
        for (tri, &face) in g.indices().as_chunks::<3>().0.iter().zip(faces) {
            let quad = face as usize / 2 * 4;
            let own = [[0, 1, 2], [0, 2, 3]][face as usize % 2].map(|i| quad + i);
            for &v in tri {
                let place = g.vertices()[v as usize].position;
                let at = own
                    .into_iter()
                    .find(|&i| positions[i] == place)
                    .context("corner")?;
                if let Some(light_uvs) = g.light_uvs() {
                    let wanted = uvs[at].map(|x| (x * 65535.).round() as u16);
                    assert_eq!(light_uvs[v as usize], wanted);
                }
                match (surface.light, &source.light) {
                    (BakedSurface::Vertices { stream }, SourceSurface::Vertices(wanted)) => {
                        let stream = &asset.light.streams[stream as usize - 1];
                        assert_eq!(stream.planes.len(), wanted.len());
                        for (plane, wanted) in stream.planes.iter().zip(wanted) {
                            let value = plane.as_ref().map_or(0, |p| p[v as usize]);
                            assert_eq!(value, wanted.as_ref().map_or(0, |w| w[at]));
                        }
                    }
                    (
                        BakedSurface::Maps {
                            rect,
                            texels_per_metre,
                        },
                        SourceSurface::Maps {
                            rect: wanted,
                            texels_per_metre: density,
                        },
                    ) => {
                        ensure!(rect == *wanted && texels_per_metre == *density);
                        ensure!(g.light_uvs().is_some());
                    }
                    _ => anyhow::bail!("other kind of light"),
                }
            }
        }
    }
    Ok(())
}

#[test]
fn every_corner_keeps_its_light() -> Result<()> {
    for layers in [1, 3, 5, 40] {
        for (color, flat) in [(false, false), (true, false), (false, true)] {
            let (glb, positions) = strip(Look {
                light_uv: true,
                color,
                flat,
            })?;
            let mut input = by_vertex(layers);
            // Then with one node lit by map, and with both, where only the UV set keeps
            // vertices apart.
            for mapped in 0..3 {
                if mapped > 0 {
                    by_map(&mut input, 2 - mapped);
                }
                let baked = bake(&glb, &input)?;
                ensure!(baked.warnings.iter().all(|w| w.kind != WarningKind::Light));
                let bytes = baked.encode()?;
                let asset = Asset::read(&bytes)?;
                ensure!(asset.geometries.len() == 1, "light copied the geometry");
                ensure!(asset.light.layers == input.layers && asset.light.groups == input.groups);
                ensure!(asset.light.surfaces.len() == 2);
                ensure!(asset.light.streams.len() == 2 - mapped);
                let g = &asset.geometries[0];
                ensure!(g.colors().is_some() == color);
                // The second UV set only costs bytes where a map needs it.
                ensure!(g.light_uvs().is_some() == (mapped > 0));
                compare(&asset, &input, &positions)?;
            }
        }
    }
    Ok(())
}

#[test]
fn equal_light_merges_vertices_and_other_light_keeps_them() -> Result<()> {
    let (glb, _) = strip(Look::default())?;
    let merged = (QUADS + 1) * 2;
    let mut input = by_vertex(2);
    let vertices = |input: &LightInput| -> Result<usize> {
        Ok(bake(&glb, input)?.geometries[0].vertices().len())
    };
    assert_eq!(vertices(&input)?, QUADS * 4);
    for light in input.surfaces.values_mut() {
        light.light = SourceSurface::Vertices(vec![Some(vec![77; QUADS * 4]), None]);
    }
    assert_eq!(vertices(&input)?, merged);
    // One corner of one node differs from its twin.
    let light = input.surfaces.get_mut(&(1, 0)).context("light")?;
    if let SourceSurface::Vertices(planes) = &mut light.light
        && let Some(plane) = &mut planes[0]
    {
        plane[1] = 78;
    }
    assert_eq!(vertices(&input)?, merged + 1);
    assert_eq!(vertices(&LightInput::default())?, merged);
    Ok(())
}

#[test]
fn layers_without_light_take_no_room() -> Result<()> {
    let (glb, positions) = strip(Look::default())?;
    let full = by_vertex(3);
    let mut dark = full.clone();
    let light = dark.surfaces.get_mut(&(0, 0)).context("light")?;
    if let SourceSurface::Vertices(planes) = &mut light.light {
        planes[0] = None;
        // Black, though the exponent is not zero.
        planes[2] = Some(vec![9 << 27; QUADS * 4]);
    }
    let [all, some] = [&full, &dark].map(|input| bake(&glb, input).and_then(|b| b.encode()));
    let (all, some) = (all?, some?);
    assert_eq!(all.len() - some.len(), 2 * QUADS * 4 * 4);
    let asset = Asset::read(&some)?;
    let stored: Vec<_> = (asset.light.streams.iter())
        .map(|s| s.planes.iter().map(Option::is_some).collect::<Vec<_>>())
        .collect();
    assert_eq!(stored, [[false, true, false], [true; 3]]);
    if let SourceSurface::Vertices(planes) =
        &mut dark.surfaces.get_mut(&(0, 0)).context("light")?.light
    {
        planes[2] = None;
    }
    compare(&asset, &dark, &positions)
}

#[test]
fn a_file_without_light_keeps_its_bytes() -> Result<()> {
    let (glb, _) = strip(Look {
        light_uv: true,
        color: true,
        flat: false,
    })?;
    let plain = import_with_options(&glb, None, &BakeOptions::default())?.encode()?;
    assert_eq!(plain, bake(&glb, &LightInput::default())?.encode()?);
    assert!(u32::from_le_bytes(plain[4..8].try_into()?) < LIGHT_VERSION);
    // The same mesh costs nothing more in a scene where nothing is lit.
    let mut elsewhere = by_vertex(1);
    elsewhere.surfaces = [((5, 0), elsewhere.surfaces[&(0, 0)].clone())].into();
    let bake = bake(&glb, &elsewhere)?;
    assert_eq!(plain, bake.encode()?);
    let lost: Vec<_> = (bake.warnings.iter())
        .filter(|w| w.kind == WarningKind::Light)
        .map(|w| w.place.as_str())
        .collect();
    assert_eq!(lost, ["node 5 primitive 0"]);
    Ok(())
}

#[test]
fn light_that_does_not_fit_is_an_error() -> Result<()> {
    let (glb, _) = strip(Look {
        light_uv: true,
        ..Look::default()
    })?;
    let good = by_vertex(3);
    ensure!(bake(&glb, &good).is_ok());
    type Spoil = fn(&mut LightInput);
    let planes: [fn(&mut Planes); 3] = [
        |p| p[1] = Some(vec![0; QUADS * 4 - 1]),
        |p| p[1] = Some(vec![0; QUADS * 4 + 1]),
        |p| p.truncate(2),
    ];
    for (i, spoil) in planes.into_iter().enumerate() {
        let mut bad = good.clone();
        let light = bad.surfaces.get_mut(&(1, 0)).context("light")?;
        if let SourceSurface::Vertices(planes) = &mut light.light {
            spoil(planes);
        }
        assert!(bake(&glb, &bad).is_err(), "plane {i}");
    }
    let spoils: [Spoil; 13] = [
        |l| l.groups[0].active[3] = (4, 1.),
        |l| l.groups[0].active[0] = (1, -0.5),
        |l| l.groups[0].active[0] = (1, f32::NAN),
        |l| l.groups[0].active[0] = (1, f32::INFINITY),
        |l| l.groups.truncate(1),
        |l| l.layers[0].contains = LightContent(8),
        |l| l.layers[1].map.iter_mut().for_each(|m| m.size = 32),
        |l| l.layers[1].map.iter_mut().for_each(|m| m.file.clear()),
        |l| {
            let map = l.layers[1].map.iter_mut();
            map.for_each(|m| m.encoding = LightEncoding::Linear);
        },
        |l| {
            let map = l.layers[1].map.iter_mut();
            map.for_each(|m| m.encoding = LightEncoding::SquareRoot { range: 0. });
        },
        |l| {
            l.layers[0].contains = LightContent::SUN;
            l.layers[1].contains = LightContent::SKY;
            l.groups[0].active = [(1, 1.), (2, 1.), (0, 0.), (0, 0.)];
        },
        // A surface lit by map whose group has a layer without one.
        |l| {
            by_map(l, 0);
            l.layers[2].map = None;
        },
        |l| {
            let light = SourceSurface::Maps {
                rect: [0.75, 0., 0.5, 1.],
                texels_per_metre: 1.,
            };
            l.surfaces.insert((0, 0), SourceLight { group: 1, light });
        },
    ];
    for (i, spoil) in spoils.into_iter().enumerate() {
        let mut bad = good.clone();
        spoil(&mut bad);
        assert!(bake(&glb, &bad).is_err(), "spoiled light {i} was accepted");
    }
    // Neither does the map without its UV set, nor more layers than a texture has.
    let mut mapped = good.clone();
    by_map(&mut mapped, 0);
    assert!(bake(&strip(Look::default())?.0, &mapped).is_err());
    assert!(bake(&glb, &by_vertex(MAX_LAYERS)).is_ok());
    assert!(bake(&glb, &by_vertex(MAX_LAYERS + 1)).is_err());
    // Light changed after the import is checked again.
    let mut late = bake(&glb, &good)?;
    late.light.surfaces[1].node = 9;
    assert!(late.encode().is_err());
    Ok(())
}

#[test]
fn whole_number_light_uvs_keep_every_bit() -> Result<()> {
    let bake_as = |normalized: &str, kind: u32, values: &[u8]| -> Result<Vec<[u16; 2]>> {
        let mut d = Doc::default();
        let p = d.floats(&[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]);
        let n = d.floats(&[[0., 0., 1.]; 3]);
        let view = d.view(values, "");
        let spec = format!(r#""componentType":{kind},"type":"VEC2"{normalized}"#);
        let uv = d.accessor(view, 3, &spec);
        let glb = d.glb(&format!(
            r#""extensionsUsed":["KHR_mesh_quantization"],"extensionsRequired":["KHR_mesh_quantization"],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{p},"NORMAL":{n},"TEXCOORD_1":{uv}}}}}]}}],"nodes":[{{"mesh":0}}],"scenes":[{{"nodes":[0]}}],"scene":0"#
        ))?;
        let mut input = by_vertex(1);
        input.surfaces.clear();
        by_map(&mut input, 0);
        let bake = bake(&glb, &input)?;
        Ok(bake.geometries[0].light_uvs().context("light UV")?.to_vec())
    };
    let wanted = [[1, 65535], [30_000, 2], [65534, 777]];
    let bytes: Vec<_> = (wanted.as_flattened().iter())
        .flat_map(|x: &u16| x.to_le_bytes())
        .collect();
    assert_eq!(bake_as(r#","normalized":true"#, 5123, &bytes)?, wanted);
    // Whole numbers that are not fractions of a map leave it.
    assert!(bake_as("", 5123, &bytes).is_err());
    Ok(())
}

/// Where a cluster vertex of the strip comes from: its place on the map names the corner.
fn corners_by_uv() -> std::collections::HashMap<u32, usize> {
    let word = |uv: [f32; 2]| {
        let [u, v] = uv.map(|x| (x * 65535.).round() as u32);
        u | v << 16
    };
    (light_uvs().into_iter().map(word)).zip(0..).collect()
}

#[test]
fn clusters_keep_the_light_of_every_node() -> Result<()> {
    for color in [false, true] {
        let look = Look {
            light_uv: true,
            color,
            ..Look::default()
        };
        let (glb, positions) = strip(look)?;
        for layers in [1, 3, 5] {
            // One more surface takes its light from a map, so the UV set is kept.
            let mut input = by_vertex(layers);
            let vertex_lit = bake(&glb, &input)?;
            by_map(&mut input, 1);
            let mapped = bake(&glb, &input)?;
            assert!(vertex_lit.geometries[0].light_uvs().is_none());
            for mut bake in [vertex_lit, mapped] {
                bake.build_dag = true;
                let mut file = Vec::new();
                bake.write(&mut file)?;
                assert_eq!(file[4..8], LIGHT_VERSION.to_le_bytes());
                let asset = Asset::read(&file)?;
                compare(&asset, &input, &positions).or_else(|error| {
                    // Without maps the second node has light by vertex.
                    let plain = bake.light.streams.len() == 2;
                    if plain {
                        compare(&asset, &by_vertex(layers), &positions)
                    } else {
                        Err(error)
                    }
                })?;
                let g = &asset.geometries[0];
                let dag = g.dag().context("hierarchy")?;
                let vertices = g.vertices().len();
                for stream in &asset.light.streams {
                    for plane in stream.planes.iter().flatten() {
                        assert_eq!(plane.len(), vertices + dag.light_vertices());
                    }
                }
                let leaves = (0..dag.clusters.len())
                    .filter(|&c| dag.clusters[c].generating_group == vela::dag::INVALID_GROUP);
                let sources = corners_by_uv();
                for cluster in leaves {
                    let Some(uvs) = dag.cluster_light_uvs(cluster) else {
                        assert!(g.light_uvs().is_none());
                        continue;
                    };
                    let start = vertices + dag.light_start(cluster);
                    for (v, uv) in uvs.iter().enumerate() {
                        let corner = sources[uv];
                        let SourceSurface::Vertices(wanted) = &input.surfaces[&(0, 0)].light else {
                            anyhow::bail!("light by vertex");
                        };
                        for (plane, wanted) in asset.light.streams[0].planes.iter().zip(wanted) {
                            let value = plane.as_ref().context("plane")?[start + v];
                            let wanted = wanted.as_ref().context("source")?[corner];
                            assert_eq!(unpack_rgb9e5(value), unpack_rgb9e5(wanted));
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn a_hierarchy_the_geometry_came_with_brings_its_light() -> Result<()> {
    let (glb, _) = strip(Look::default())?;
    let mut built = bake(&glb, &by_vertex(3))?;
    built.build_dag = true;
    let mut wanted = Vec::new();
    built.write(&mut wanted)?;
    let mut ready = bake(&glb, &by_vertex(3))?;
    let planes = planes_of(&ready, 1)
        .into_iter()
        .map(<[u32]>::to_vec)
        .collect::<Vec<_>>();
    let slices: Vec<_> = planes.iter().map(Vec::as_slice).collect();
    let (geometry, clusters) = ready.geometries[0].virtualized_lit(built.dag_config(), &slices)?;
    ready.geometries[0] = geometry;
    let mut all = planes.iter().zip(&clusters);
    for stream in &mut ready.light.streams {
        for plane in stream.planes.iter_mut().flatten() {
            let (base, clusters) = all.next().context("plane")?;
            *plane = [base.as_slice(), clusters].concat().into();
        }
    }
    let mut file = Vec::new();
    ready.write(&mut file)?;
    // The file stores its vertices in another order, the clusters and their light are the same.
    let [a, b] = [Asset::read(&file)?, Asset::read(&wanted)?];
    let [ga, gb] = [&a, &b].map(|asset| &asset.geometries[0]);
    let (da, db) = (
        ga.dag().context("hierarchy")?,
        gb.dag().context("hierarchy")?,
    );
    assert_eq!(
        (&da.vert_words, &da.local_tris),
        (&db.vert_words, &db.local_tris)
    );
    for (a, b) in a.light.streams.iter().zip(&b.light.streams) {
        for (a, b) in a.planes.iter().flatten().zip(b.planes.iter().flatten()) {
            assert_eq!(a[ga.vertices().len()..], b[gb.vertices().len()..]);
        }
    }
    // Light for the vertices alone is too short.
    ready.light = bake(&glb, &by_vertex(3))?.light;
    assert!(ready.write(&mut file).is_err());
    Ok(())
}

#[test]
fn full_sun_and_sky_replace_the_live_light_together() -> Result<(), AssetError> {
    let mut layers: Vec<_> = (0..4).map(layer).collect();
    let day = LightContent::SUN | LightContent::SKY;
    (layers[0].contains, layers[1].contains) = (day, day | LightContent::LOCAL);
    let group = |active: &[(u32, f32)]| LightGroup::new(active).ok_or(AssetError::Light);
    // Weight zero still replaces: a faded layer must not let the live sun back in.
    let replaced = group(&[(3, 1.), (1, 0.), (4, 1.), (2, 0.5)])?.replaced(&layers)?;
    assert_eq!(replaced, day);
    let local = group(&[(3, 1.), (4, 1.)])?.replaced(&layers)?;
    assert_eq!(local, LightContent::NONE);
    layers[3].contains = LightContent::SUN;
    for order in [[(1, 1.), (4, 1.)], [(4, 1.), (1, 1.)]] {
        assert!(group(&order)?.replaced(&layers).is_err());
    }
    assert!(LightGroup::new(&[(1, 1.); 5]).is_none());
    Ok(())
}

#[test]
fn shared_exponent_colours_round_to_the_nearest() {
    let mut random = Random(11);
    for _ in 0..20_000 {
        let c = [(); 3].map(|()| 2f32.powf(random.below(3000) as f32 / 100. - 15.) * 1.0371);
        let top = c.into_iter().fold(0., f32::max);
        for (a, b) in c.into_iter().zip(unpack_rgb9e5(pack_rgb9e5(c))) {
            assert!((a - b).abs() <= top / 510., "{c:?}");
        }
    }
    assert_eq!(pack_rgb9e5([f32::NAN, -1., 0.]) & 0x7ff_ffff, 0);
    assert_eq!(unpack_rgb9e5(pack_rgb9e5([1e9; 3])), [RGB9E5_MAX; 3]);
}

/// `tests/gpu/baked_light.vela` of the engine, drawn there, is what the baker writes today.
/// One node is lit by vertex, every quad in a colour of its own, the other by map.
#[test]
fn the_engine_draws_a_file_of_this_baker() -> Result<()> {
    let (glb, _) = strip(Look {
        light_uv: true,
        ..Look::default()
    })?;
    let mut input = by_vertex(2);
    for layer in &mut input.layers {
        layer.contains = LightContent::SKY;
        layer.map = Some(LightMap {
            file: format!("{}.ktx2", layer.name),
            size: 4,
            encoding: LightEncoding::SquareRoot { range: 2. },
        });
    }
    input.groups[0].active[0] = (1, 0.5);
    input.groups[1].active = [(1, 1.), (2, 1.), (0, 0.), (0, 0.)];
    let quads = |color: fn(f32) -> [f32; 3]| {
        let vertex = |v: usize| pack_rgb9e5(color((v / 4) as f32));
        Some((0..QUADS * 4).map(vertex).collect())
    };
    let planes = vec![quads(|q| [q + 1., 6. - q, 0.]), quads(|_| [9.; 3])];
    let light = SourceSurface::Vertices(planes);
    let source = SourceLight { group: 1, light };
    input.surfaces.insert((0, 0), source);
    by_map(&mut input, 1);
    let bytes = bake(&glb, &input)?.encode()?;
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/gpu/baked_light.vela"
    );
    if std::fs::read(path).ok().as_ref() != Some(&bytes) {
        let new = concat!(env!("CARGO_TARGET_TMPDIR"), "/baked_light.vela");
        std::fs::write(new, &bytes)?;
        anyhow::bail!("the format changed: copy {new} to {path}");
    }
    Ok(())
}
