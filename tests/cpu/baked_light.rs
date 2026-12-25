//! The light section of a V6 file through both readers of the format.
use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, bytes_of, cast_slice};
use vela::{
    asset::{light::*, *},
    clusters::GpuClusterDesc,
    geometry::Vertex,
};

const LAYERS: usize = 34;
const CORNERS: [u32; 2] = [4, 3];
/// The first geometry also has a hierarchy of one cluster.
const CLUSTER_CORNERS: [u32; 2] = [4, 0];

fn mesh(out: &mut Vec<u8>, corners: u32, attributes: u32) {
    let triangles = corners - 2;
    let header = MeshHeader {
        vertices: corners,
        attributes,
        clusters: 1,
        local_vertices: corners,
        triangles,
        center: [0.5, 0.5, 0.],
        half: [0.5, 0.5, 0.],
    };
    out.extend(bytes_of(&header));
    for at in [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]]
        .iter()
        .take(corners as usize)
    {
        out.extend(bytes_of(&Vertex {
            position: *at,
            normal: [0., 0., 1.],
        }));
    }
    let floats = [(UV, 2), (COLOR, 4), (TANGENT, 4)]
        .iter()
        .map(|(bit, n)| if attributes & bit != 0 { *n } else { 0 })
        .sum::<u32>();
    out.extend(cast_slice(&vec![0.5f32; (floats * corners) as usize]));
    if attributes & LIGHT_UV != 0 {
        out.extend((0..corners).flat_map(|v| bytes_of(&[v as u16, 65535]).to_vec()));
    }
    out.extend(bytes_of(&GpuClusterDesc {
        center: header.center,
        radius: 1.,
        half: header.half,
        cone: 0x7F00_0000,
        vert_offset: 0,
        vert_count: corners,
        tri_offset: 0,
        tri_count: triangles,
    }));
    out.extend((0..corners).flat_map(u32::to_le_bytes));
    out.extend((0..triangles).flat_map(|t| ((t + 1) << 9 | (t + 2) << 18).to_le_bytes()));
    out.extend((0..triangles).flat_map(u32::to_le_bytes));
    if attributes & DAG != 0 {
        hierarchy(out, &header);
    }
}

fn hierarchy(out: &mut Vec<u8>, mesh: &MeshHeader) {
    let (corners, tris) = (mesh.vertices, mesh.triangles);
    // Full vertices and a word each for the light map.
    let words = corners * 7;
    out.extend(bytes_of(&DagHeader {
        origin: [0.; 3],
        exp: -10,
        max_child_error: 0.,
        max_lod: 0,
        leaf_clusters: 1,
        leaf_triangles: tris,
        clusters: 1,
        groups: 1,
        vert_words: words,
        local_tris: tris,
    }));
    out.extend(bytes_of(&DagClusterRecord {
        center: mesh.center,
        radius: 1.,
        half: mesh.half,
        sphere_center: mesh.center,
        sphere_radius: 1.,
        cone: 0x7F00_0000,
        storage_group: 0,
        generating_group: u32::MAX,
        lod_level: 0,
        tri_count: tris as u16,
        vert_count: corners as u16,
        quantized: 0,
        vert_word_offset: 0,
        vert_word_count: words,
        tri_offset: 0,
    }));
    out.extend(bytes_of(&DagGroupRecord {
        sphere_center: mesh.center,
        sphere_radius: 1.,
        error: 1e30,
        lod_level: 0,
        cluster_count: 1,
        first_cluster: 0,
        vert_word_offset: 0,
        vert_word_count: words,
        tri_offset: 0,
        tri_count: tris,
        parents: [u32::MAX; 16],
        parent_count: 0,
    }));
    out.extend(cast_slice(&vec![0.5f32; corners as usize * 6]));
    out.extend((0..corners).flat_map(|v| (v << 16 | 7).to_le_bytes()));
    out.extend((0..tris).flat_map(|t| ((t + 1) << 9 | (t + 2) << 18).to_le_bytes()));
}

fn light() -> AssetLight {
    let plane = |geometry: u32, layer: usize| {
        let value = |v| geometry * 1000 + layer as u32 * 10 + v;
        // The holes differ, and one layer has no light at all.
        let dark = layer == 7 || (layer + geometry as usize).is_multiple_of(3);
        let own = geometry as usize - 1;
        (!dark).then(|| {
            (0..CORNERS[own] + CLUSTER_CORNERS[own])
                .map(value)
                .collect()
        })
    };
    let stream = |geometry| LightStream {
        geometry,
        planes: (0..LAYERS).map(|l| plane(geometry, l)).collect(),
    };
    let surface = |node, group, light| LightSurface { node, group, light };
    let layer = |l: usize| LightLayer {
        name: "ü".repeat(l % 5),
        contains: LightContent(l as u32 % 2 * 4),
        map: (l > 30).then(|| LightMap {
            file: format!("{l}.map"),
            size: 128,
            encoding: LightEncoding::Linear,
        }),
    };
    AssetLight {
        layers: (0..LAYERS).map(layer).collect(),
        groups: vec![
            LightGroup {
                active: [(1, 0.5), (0, 0.), (34, 0.), (2, 3.)],
            },
            LightGroup {
                active: [(0, 0.), (32, 1.), (33, 0.25), (0, 0.)],
            },
        ],
        surfaces: vec![
            surface(1, 1, BakedSurface::Vertices { stream: 2 }),
            surface(
                2,
                2,
                BakedSurface::Maps {
                    rect: [0.5, 0., 0.5, 1.],
                    texels_per_metre: 12.,
                },
            ),
            surface(4, 1, BakedSurface::Vertices { stream: 3 }),
        ],
        streams: vec![stream(1), stream(2), stream(1)],
    }
}

/// Everything a V6 file can hold, with an image behind the light. Returns where the light
/// section starts and ends too.
fn file(light: &AssetLight) -> Result<(Vec<u8>, [usize; 2])> {
    fn put<T: Pod>(out: &mut Vec<u8>, record: &T) {
        out.extend(bytes_of(record));
    }
    let geometry = [2, 1, 0, 1];
    let mut out = Vec::with_capacity(4096);
    let header = Header {
        magic: MAGIC,
        version: LIGHT_VERSION,
        materials: 1,
        geometries: 2,
        nodes: geometry.len() as u32,
        textures: 1,
    };
    put(&mut out, &header);
    put(&mut out, &Surface::default());
    mesh(&mut out, CORNERS[0], UV | COLOR | TANGENT | LIGHT_UV | DAG);
    mesh(&mut out, CORNERS[1], 0);
    for g in geometry {
        let node = Node {
            geometry: g,
            material: g.min(1),
            name_len: 3,
            ..Node::default()
        };
        put(&mut out, &node);
        out.extend(b"abc");
    }
    out.extend(1u32.to_le_bytes());
    put(
        &mut out,
        &components::Component {
            node: 3,
            kind: components::ComponentKind::from_code(components::SUN),
            color: [1.; 3],
            value: 1.,
            params: [0.01, 0.],
            aspect: 0.,
        },
    );
    let start = out.len();
    let lit = |v: usize| LitGeometry {
        vertices: CORNERS[v],
        cluster_vertices: CLUSTER_CORNERS[v],
        light_uvs: v == 0,
    };
    light.write(&mut out, &geometry, &[lit(0), lit(1)])?;
    let end = out.len();
    let image = ImageHeader {
        slot: Slot::Base as u32,
        width: 4,
        height: 4,
        layers: 1,
    };
    put(&mut out, &image);
    out.extend((0..48u8).collect::<Vec<_>>());
    Ok((out, [start, end]))
}

#[test]
fn the_light_section_survives_and_nothing_after_it_moves() -> Result<()> {
    let light = light();
    let (bytes, _) = file(&light)?;
    let asset = Asset::read(&bytes)?;
    ensure!(asset.light == light);
    let uvs = asset.geometries[0].light_uvs().context("light UV")?;
    assert_eq!(uvs, [[0, 65535], [1, 65535], [2, 65535], [3, 65535]]);
    let dag = asset.geometries[0].dag().context("hierarchy")?;
    let uvs = dag
        .cluster_light_uvs(0)
        .context("light UV of the cluster")?;
    assert_eq!(uvs, [7, 1 << 16 | 7, 2 << 16 | 7, 3 << 16 | 7]);
    ensure!(asset.geometries[1].light_uvs().is_none() && asset.components.len() == 1);
    let image = asset.images[0].as_ref().context("image")?;
    assert_eq!(image.levels[2], (32..48u8).collect::<Vec<_>>());
    Ok(())
}

#[test]
fn cut_or_changed_light_never_panics() -> Result<()> {
    let (bytes, [start, end]) = file(&light())?;
    for cut in 0..bytes.len() {
        assert!(Asset::read(&bytes[..cut]).is_err(), "cut at {cut}");
    }
    let mut accepted = 0;
    for at in start..end {
        for value in [0, 1, 0x7f, 0x80, 0xff] {
            let mut bad = bytes.clone();
            bad[at] = value;
            accepted += usize::from(Asset::read(&bad).is_ok());
        }
    }
    // Names and light values are free, counts and references are not.
    ensure!(accepted > 0);
    // The second UV set belongs to V6, with or without light.
    let mut old = bytes.clone();
    old.drain(start..end);
    old[4] = DAG_VERSION as u8;
    assert_eq!(Asset::read(&old).err(), Some(AssetError::Geometry));
    // Light for the vertices alone, as before clusters had their own.
    let mut short = light();
    for stream in &mut short.streams {
        let own = CORNERS[stream.geometry as usize - 1] as usize;
        for plane in stream.planes.iter_mut().flatten() {
            *plane = plane[..own].into();
        }
    }
    let flat = CORNERS.map(|vertices| LitGeometry {
        vertices,
        light_uvs: true,
        ..LitGeometry::default()
    });
    let mut section = Vec::new();
    short.write(&mut section, &[2, 1, 0, 1], &flat)?;
    let old = [&bytes[..start], &section, &bytes[end..]].concat();
    assert!(Asset::read(&old).is_err());
    // More streams than there are, up to an overflowing size.
    for streams in [4u32, 1 << 30, u32::MAX] {
        let mut bad = bytes.clone();
        bad[start + 12..start + 16].copy_from_slice(&streams.to_le_bytes());
        assert!(Asset::read(&bad).is_err());
    }
    Ok(())
}

#[cfg(feature = "asset-cache")]
#[test]
fn meshes_with_other_light_uvs_stay_apart_in_the_cache() -> Result<()> {
    let (bytes, _) = file(&light())?;
    use std::sync::Arc;
    let cache = cache::ResourceCache::default();
    let first = cache.decode(bytes.clone())?;
    let same = cache.decode(bytes.clone())?;
    ensure!(first.light == light() && Arc::ptr_eq(&first.geometries[0].0, &same.geometries[0].0));
    let uv = [0u16, 65535, 1, 65535].map(u16::to_le_bytes).concat();
    let at = bytes.windows(uv.len()).position(|w| w == uv);
    let mut moved = bytes.clone();
    moved[at.context("light UV")?] = 9;
    let moved = cache.decode(moved)?;
    ensure!(!Arc::ptr_eq(&first.geometries[0].0, &moved.geometries[0].0));
    let changed = moved.geometries[0].light_uvs().context("light UV")?;
    assert_eq!(changed[0], [9, 65535]);
    Ok(())
}

#[cfg(feature = "range-streaming")]
#[test]
fn the_range_reader_indexes_past_the_light() -> Result<()> {
    let light = light();
    let (bytes, [start, end]) = file(&light)?;
    let path = std::env::temp_dir().join(format!("vela-light-{}.vela", std::process::id()));
    let index = |bytes: &[u8], limit| -> std::io::Result<cache::CachedAsset> {
        std::fs::write(&path, bytes)?;
        ranges::Source::index(&path, limit)
    };
    let metadata = bytes.len() - 48;
    let asset = index(&bytes, metadata)?;
    ensure!(asset.light == light && asset.components.len() == 1);
    let image = asset.images[0].as_ref().context("image")?;
    assert_eq!(image.levels[2], bytes.len() - 16..bytes.len());
    // The light counts against the budget of the metadata.
    assert!(index(&bytes, metadata - 1).is_err());
    // Both readers agree on every changed byte.
    for at in (start..end).step_by(3) {
        let mut bad = bytes.clone();
        bad[at] ^= 0x81;
        assert_eq!(
            index(&bad, bytes.len()).is_ok(),
            Asset::read(&bad).is_ok(),
            "byte {at}"
        );
    }
    let mut future = bytes.clone();
    future[4] = 7;
    let error = index(&future, bytes.len()).err().context("version 7")?;
    ensure!(error.to_string().contains("UnsupportedVersion(7)"));
    std::fs::remove_file(&path)?;
    Ok(())
}
