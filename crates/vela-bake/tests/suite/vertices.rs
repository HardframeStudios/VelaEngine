//! A glTF primitive keeps the vertices it draws, each once, and nothing else changes.
use anyhow::{Context, Result, ensure};
use std::collections::HashSet;
use vela::{
    asset::Asset,
    geometry::{Bounds, Geometry, Vertex},
    glam::Vec3,
};
use vela_bake::{Bake, BakeOptions, gltf::import, gltf::import_with_options};

/// Collects accessors over one GLB binary chunk.
#[derive(Default)]
pub struct Doc {
    pub bin: Vec<u8>,
    pub views: Vec<String>,
    pub accessors: Vec<String>,
}

impl Doc {
    pub fn view(&mut self, bytes: &[u8], extra: &str) -> usize {
        self.bin.resize(self.bin.len().next_multiple_of(4), 0);
        self.views.push(format!(
            r#"{{"buffer":0,"byteOffset":{},"byteLength":{}{extra}}}"#,
            self.bin.len(),
            bytes.len()
        ));
        self.bin.extend_from_slice(bytes);
        self.views.len() - 1
    }
    pub fn accessor(&mut self, view: usize, count: usize, spec: &str) -> usize {
        self.accessors.push(format!(
            r#"{{"bufferView":{view},"count":{count},"min":[0,0,0],"max":[1,1,1],{spec}}}"#
        ));
        if !spec.contains("VEC3") {
            // Bounds are only required, and only valid, for three components.
            let last = self.accessors.len() - 1;
            self.accessors[last] =
                self.accessors[last].replace(r#""min":[0,0,0],"max":[1,1,1],"#, "");
        }
        self.accessors.len() - 1
    }
    pub fn floats<const N: usize>(&mut self, data: &[[f32; N]]) -> usize {
        let view = self.view(bytemuck::cast_slice(data.as_flattened()), "");
        let spec = format!(r#""componentType":5126,"type":"VEC{N}""#);
        self.accessor(view, data.len(), &spec)
    }
    pub fn indices(&mut self, data: &[u32]) -> usize {
        let view = self.view(bytemuck::cast_slice(data), "");
        self.accessor(view, data.len(), r#""componentType":5125,"type":"SCALAR""#)
    }
    pub fn glb(&self, rest: &str) -> Result<Vec<u8>> {
        let mut json = format!(
            r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{}}}],"bufferViews":[{}],"accessors":[{}],{rest}}}"#,
            self.bin.len(),
            self.views.join(","),
            self.accessors.join(",")
        )
        .into_bytes();
        json.resize(json.len().next_multiple_of(4), b' ');
        let bin = self.bin.len().next_multiple_of(4);
        let size = 28 + json.len() + bin;
        let mut out = Vec::with_capacity(size);
        for word in [0x4654_6C67, 2, size.try_into()?, json.len().try_into()?] {
            out.extend_from_slice(&u32::to_le_bytes(word));
        }
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(&json);
        out.extend_from_slice(&u32::try_from(bin)?.to_le_bytes());
        out.extend_from_slice(b"BIN\0");
        out.extend_from_slice(&self.bin);
        out.resize(size, 0);
        Ok(out)
    }
}

/// Repeatable, deliberately uneven numbers.
pub struct Random(pub u64);
impl Random {
    pub fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(0x9E37_79B9);
        (self.0 >> 33) as usize % n
    }
    pub fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len())]
    }
}

/// Zeros of both signs: equal as numbers, different as vertices.
const COORDINATES: [f32; 5] = [0., -0., 0.37, -1.213, 2.618];
const NORMALS: [[f32; 3]; 3] = [[0., 0., 1.], [-0., 0., 1.], [0.48, -0.6, 0.64]];

pub fn bits<const N: usize>(v: [f32; N]) -> Vec<u32> {
    v.map(f32::to_bits).to_vec()
}

pub fn face_normal([a, b, c]: [[f32; 3]; 3], fallback: Vec3) -> Vec3 {
    let [a, b, c] = [a, b, c].map(Vec3::from);
    (b - a).cross(c - a).normalize_or(fallback)
}

/// A curved tile, one metre wide, at `x`.
pub fn tile(x: f32) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>) {
    const SIDE: usize = 7;
    let mut positions = Vec::with_capacity(SIDE * SIDE);
    let mut normals = Vec::with_capacity(SIDE * SIDE);
    for i in 0..SIDE * SIDE {
        let (u, v) = ((i % SIDE) as f32 / 6., (i / SIDE) as f32 / 6.);
        positions.push([x + u, v, (u * 2.3 + x).sin() * 0.071]);
        normals.push(Vec3::new(u * 0.31, v * 0.17, 1.).normalize().to_array());
    }
    let mut indices = Vec::with_capacity((SIDE - 1) * (SIDE - 1) * 6);
    for q in 0..(SIDE - 1) * (SIDE - 1) {
        let a = (q / (SIDE - 1) * SIDE + q % (SIDE - 1)) as u32;
        let b = a + SIDE as u32;
        indices.extend([a, a + 1, b + 1, a, b + 1, b]);
    }
    (positions, normals, indices)
}

/// Exporters often write one vertex buffer per mesh and an index range per part.
#[test]
fn parts_of_a_shared_buffer_bake_like_parts_with_their_own() -> Result<()> {
    const TILES: usize = 9;
    let tiles: Vec<_> = (0..TILES).map(|k| tile(k as f32 * 1.5)).collect();
    let size = tiles[0].0.len();
    let scene = |d: &Doc, parts: &[(usize, usize, usize)]| {
        let parts: Vec<_> = parts
            .iter()
            .map(|(p, n, i)| {
                format!(r#"{{"attributes":{{"POSITION":{p},"NORMAL":{n}}},"indices":{i}}}"#)
            })
            .collect();
        d.glb(&format!(
            r#""meshes":[{{"primitives":[{}]}}]"#,
            parts.join(",")
        ))
    };
    let mut d = Doc::default();
    let own: Vec<_> = tiles
        .iter()
        .map(|(p, n, i)| (d.floats(p), d.floats(n), d.indices(i)))
        .collect();
    let expected = import(&scene(&d, &own)?, None)?.encode()?;

    // Tiles one after another, then the vertices of all tiles alternating.
    let after = |k: usize, i: usize| 1 + k * size + i;
    let alternating = |k: usize, i: usize| 1 + i * TILES + k;
    let layouts: [&dyn Fn(usize, usize) -> usize; 2] = [&after, &alternating];
    for place in layouts {
        // Vertices nobody refers to: far away, not a number, without a normal.
        let mut positions = vec![[f32::NAN, 9e9, -9e9]; TILES * size + 2];
        let mut normals = vec![[0.; 3]; positions.len()];
        for (k, (p, n, _)) in tiles.iter().enumerate() {
            for i in 0..size {
                positions[place(k, i)] = p[i];
                normals[place(k, i)] = n[i];
            }
        }
        let mut d = Doc::default();
        let (p, n) = (d.floats(&positions), d.floats(&normals));
        let mut parts = Vec::with_capacity(TILES);
        for (k, (_, _, indices)) in tiles.iter().enumerate() {
            let global: Vec<_> = indices
                .iter()
                .map(|&i| place(k, i as usize) as u32)
                .collect();
            parts.push((p, n, d.indices(&global)));
        }
        let bake = import(&scene(&d, &parts)?, None)?;
        for (k, g) in bake.geometries.iter().enumerate() {
            ensure!(
                g.vertices().len() == size,
                "tile {k} holds foreign vertices"
            );
            let bounds = g.bounds();
            ensure!(
                (bounds.center.x - (k as f32 * 1.5 + 0.5)).abs() < 1e-5,
                "tile {k} centre"
            );
            ensure!((bounds.half_size.x - 0.5).abs() < 1e-5, "tile {k} width");
        }
        ensure!(
            bake.encode()? == expected,
            "a shared buffer changed the file"
        );
    }
    Ok(())
}

/// Every corner of the source, in order: position, normal, UV and colour bits.
pub fn corners(g: &Geometry) -> Result<Vec<Vec<u32>>> {
    let (uvs, colors) = (g.uvs().context("uvs")?, g.colors().context("colors")?);
    let corner = |&i: &u32| {
        let v = g.vertices()[i as usize];
        let i = i as usize;
        [
            bits(v.position),
            bits(v.normal),
            bits(uvs[i]),
            bits(colors[i]),
        ]
        .concat()
    };
    Ok(g.indices().iter().map(corner).collect())
}

#[test]
fn equal_vertices_merge_and_no_corner_changes() -> Result<()> {
    let mut random = Random(0x51_7E);
    for round in 0..24 {
        let (vertices, triangles) = (3 + random.below(400), 1 + random.below(700));
        let indexed = round % 3 != 0;
        let has_normals = round % 2 == 0;
        let strip = round % 4 == 1;
        let count = if indexed {
            vertices
        } else {
            vertices.next_multiple_of(3)
        };
        let mut position = || std::array::from_fn(|_| random.pick(&COORDINATES));
        let p: Vec<[f32; 3]> = (0..count).map(|_| position()).collect();
        let n: Vec<_> = (0..count).map(|_| random.pick(&NORMALS)).collect();
        let t: Vec<[f32; 2]> = (0..count)
            .map(|_| [random.pick(&[0., -0., 0.73]), 0.29])
            .collect();
        let c: Vec<[f32; 4]> = (0..count)
            .map(|_| [0.2, random.pick(&[0.4, 0.6]), 1., 1.])
            .collect();
        // Repeated indices give degenerate triangles, and so do equal vertices.
        let list: Vec<u32> = if indexed {
            (0..triangles * 3)
                .map(|_| random.below(count) as u32)
                .collect()
        } else {
            (0..count as u32).collect()
        };
        let mut d = Doc::default();
        let mut attributes = format!(
            r#""POSITION":{},"TEXCOORD_0":{},"COLOR_0":{}"#,
            d.floats(&p),
            d.floats(&t),
            d.floats(&c)
        );
        if has_normals {
            attributes += &format!(r#","NORMAL":{}"#, d.floats(&n));
        }
        let index = if indexed {
            format!(r#","indices":{}"#, d.indices(&list))
        } else {
            String::new()
        };
        let mode = if strip { 5 } else { 4 };
        let source = d.glb(&format!(
            r#""meshes":[{{"primitives":[{{"mode":{mode},"attributes":{{{attributes}}}{index}}}]}}]"#
        ))?;
        let faces: Vec<[u32; 3]> = if strip {
            let face = |(i, w): (usize, &[u32])| match i % 2 {
                0 => [w[0], w[1], w[2]],
                _ => [w[1], w[0], w[2]],
            };
            list.windows(3).enumerate().map(face).collect()
        } else {
            list.as_chunks::<3>().0.to_vec()
        };
        let mut expected = Vec::with_capacity(faces.len() * 3);
        for face in &faces {
            let face = face.map(|i| i as usize);
            let flat = face_normal(face.map(|i| p[i]), Vec3::Y).to_array();
            expected.extend(face.map(|i| {
                let normal = if has_normals { n[i] } else { flat };
                [bits(p[i]), bits(normal), bits(t[i]), bits(c[i])].concat()
            }));
        }
        let distinct = expected.iter().collect::<HashSet<_>>().len();
        for build_dag in [false, true] {
            let bake = Bake {
                build_dag,
                ..import(&source, None)?
            };
            let g = &bake.geometries[0];
            ensure!(corners(g)? == expected, "round {round}: a corner changed");
            ensure!(
                g.vertices().len() == distinct,
                "round {round}: vertex count"
            );
            let bytes = bake.encode()?;
            let asset = Asset::read(&bytes)?;
            let mesh = &asset.geometries[0];
            ensure!(
                mesh.vertices().len() == distinct,
                "round {round}: baked count"
            );
            // Picking reports these IDs: they must name the source triangle.
            let sources = mesh.clusters().and_then(|c| c.source_triangles.as_deref());
            let sources = sources.context("source triangles")?;
            ensure!(
                sources.len() == faces.len(),
                "round {round}: lost triangles"
            );
            let mut seen = vec![false; faces.len()];
            let baked = corners(mesh)?;
            for (&face, baked) in sources.iter().zip(baked.as_chunks::<3>().0) {
                let face = face as usize;
                ensure!(!std::mem::replace(&mut seen[face], true), "repeated source");
                ensure!(
                    baked[..] == expected[face * 3..][..3],
                    "round {round}: source {face}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn a_drawn_nan_is_still_an_error() -> Result<()> {
    let mut points = vec![[0., 0., 0.], [1.7, 0., 0.], [0., 0.9, 0.], [f32::NAN; 3]];
    let bake = |points: &[[f32; 3]], indices: &[u32]| {
        let mut d = Doc::default();
        let (p, i) = (d.floats(points), d.indices(indices));
        import(
            &d.glb(&format!(
                r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":{p}}},"indices":{i}}}]}}]"#
            ))?,
            None,
        )
    };
    ensure!(bake(&points, &[0, 1, 2]).is_ok(), "unused NaN");
    ensure!(bake(&points, &[0, 1, 3]).is_err(), "drawn NaN");
    ensure!(bake(&points, &[0, 1, 4]).is_err(), "index out of range");
    points.swap(0, 3);
    ensure!(bake(&points, &[3, 1, 2]).is_ok(), "unused NaN first");
    Ok(())
}

/// The same numbers packed, interleaved, sparse, and at an odd address.
#[test]
fn every_buffer_layout_reads_the_same_part() -> Result<()> {
    let (mut p, n, mut i) = tile(0.31);
    let t: Vec<[f32; 2]> = p.iter().map(|p| [p[0] * 0.7, p[1] * 1.3]).collect();
    // Skip the first two rows, so every column starts inside its accessor.
    i.retain(|&v| v >= 14);
    i.truncate(i.len() / 3 * 3);
    let index = |d: &mut Doc| -> Result<usize> {
        let short: Vec<u16> = i
            .iter()
            .map(|&v| u16::try_from(v))
            .collect::<Result<_, _>>()?;
        let view = d.view(bytemuck::cast_slice(&short), "");
        Ok(d.accessor(view, short.len(), r#""componentType":5123,"type":"SCALAR""#))
    };
    let glb = |d: &Doc, [p, n, t, i]: [usize; 4]| {
        d.glb(&format!(
            r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":{p},"NORMAL":{n},"TEXCOORD_0":{t}}},"indices":{i}}}]}}]"#
        ))
    };
    let mut interleaved = Doc::default();
    let rows: Vec<[f32; 9]> = (0..p.len())
        .map(|v| [&p[v][..], &n[v], &t[v], &[f32::NAN]].concat())
        .map(|row| std::array::from_fn(|k| row[k]))
        .collect();
    let view = interleaved.view(
        bytemuck::cast_slice(rows.as_flattened()),
        r#","byteStride":36"#,
    );
    let mut parts = [0; 4];
    for (part, (offset, kind)) in parts.iter_mut().zip([(0, 3), (12, 3), (24, 2)]) {
        let spec = format!(r#""byteOffset":{offset},"componentType":5126,"type":"VEC{kind}""#);
        *part = interleaved.accessor(view, rows.len(), &spec);
    }
    parts[3] = index(&mut interleaved)?;
    let interleaved = glb(&interleaved, parts)?;

    let mut packed = Doc::default();
    let parts = [
        packed.floats(&p),
        packed.floats(&n),
        packed.floats(&t),
        index(&mut packed)?,
    ];
    let packed = glb(&packed, parts)?;

    // Vertices 3 and 20 come from the sparse part.
    let mut sparse = Doc::default();
    let moved = [p[3], p[20]];
    p[3] = [8.; 3];
    p[20] = [9.; 3];
    let at = sparse.view(bytemuck::cast_slice(&[3u32, 20]), "");
    let values = sparse.view(bytemuck::cast_slice(moved.as_flattened()), "");
    let base = sparse.view(bytemuck::cast_slice(p.as_flattened()), "");
    let spec = format!(
        r#""componentType":5126,"type":"VEC3","sparse":{{"count":2,"indices":{{"bufferView":{at},"componentType":5125}},"values":{{"bufferView":{values}}}}}"#
    );
    let position = sparse.accessor(base, p.len(), &spec);
    let parts = [
        position,
        sparse.floats(&n),
        sparse.floats(&t),
        index(&mut sparse)?,
    ];
    let sparse = glb(&sparse, parts)?;

    let expected = import(&packed, None)?.encode()?;
    ensure!(
        import(&interleaved, None)?.encode()? == expected,
        "interleaved"
    );
    ensure!(import(&sparse, None)?.encode()? == expected, "sparse");
    for shift in 1..4 {
        let moved = [&vec![0; shift][..], &packed].concat();
        ensure!(
            import(&moved[shift..], None)?.encode()? == expected,
            "address + {shift}"
        );
    }
    Ok(())
}

/// A 1 x 1 white pixel.
const PIXEL: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg==";

/// Two primitives share a geometry exactly when they decode to the same one.
#[test]
fn one_geometry_serves_all_materials_that_decode_it_alike() -> Result<()> {
    let (p, n, mut i) = tile(-2.7);
    let mut d = Doc::default();
    let [t0, t1] = [0.83, 1.91].map(|scale| {
        let uv: Vec<[f32; 2]> = p.iter().map(|p| [p[0] * scale, p[1] - scale]).collect();
        d.floats(&uv)
    });
    let color = d.floats(&vec![[0.3f32, 0.5, 0.7, 1.]; p.len()]);
    let (p, n) = (d.floats(&p), d.floats(&n));
    let all = d.indices(&i);
    i.truncate(27);
    let some = d.indices(&i);
    let turn = r#""extensions":{"KHR_texture_transform":{"rotation":0.61,"scale":[1.7,0.9]}}"#;
    let shift = r#""extensions":{"KHR_texture_transform":{"offset":[0.13,0]}}"#;
    let textured = |rest: &str| {
        format!(r#"{{"pbrMetallicRoughness":{{"baseColorTexture":{{"index":0{rest}}}}}}}"#)
    };
    let materials = [
        r#"{"pbrMetallicRoughness":{"roughnessFactor":0.2}}"#.into(),
        r#"{"pbrMetallicRoughness":{"roughnessFactor":0.7}}"#.into(),
        textured(""),
        textured(&format!(",{turn}")),
        textured(&format!(r#","texCoord":0,{turn}"#)),
        textured(&format!(",{shift}")),
        textured(r#","texCoord":1"#),
    ];
    let base = format!(r#""POSITION":{p},"NORMAL":{n},"TEXCOORD_0":{t0},"TEXCOORD_1":{t1}"#);
    let part = |material: usize, attributes: &str, indices: usize, rest: &str| {
        format!(
            r#"{{"material":{material},"attributes":{{{attributes}}},"indices":{indices}{rest}}}"#
        )
    };
    let scene = |primitives: &[String]| {
        // The same parts again in a second mesh.
        let parts = primitives.join(",");
        d.glb(&format!(
            r#""extensionsUsed":["KHR_texture_transform"],"images":[{{"uri":"{PIXEL}"}}],"textures":[{{"source":0}}],"materials":[{}],"meshes":[{{"primitives":[{parts}]}},{{"primitives":[{parts}]}}],"nodes":[{{"mesh":0}},{{"mesh":1}}],"scenes":[{{"nodes":[0,1]}}]"#,
            materials.join(",")
        ))
    };
    let colored = format!(r#"{base},"COLOR_0":{color}"#);
    // Expected geometry of each part.
    let parts = [
        (1, part(0, &base, all, "")),
        (1, part(1, &base, all, "")),
        (1, part(2, &base, all, "")),
        (2, part(3, &base, all, "")),
        (2, part(4, &base, all, "")),
        (3, part(5, &base, all, "")),
        (4, part(6, &base, all, "")),
        (5, part(0, &colored, all, "")),
        (6, part(0, &base, some, "")),
        (7, part(0, &base, some, r#","mode":5"#)),
        (1, part(1, &base, all, r#","mode":4"#)),
    ];
    let source = scene(&parts.clone().map(|(_, part)| part))?;
    let bake = import(&source, None)?;
    let expected: Vec<u32> = parts.iter().map(|&(id, _)| id).collect();
    let ids: Vec<u32> = bake
        .nodes
        .iter()
        .map(|(n, _)| n.geometry)
        .filter(|&g| g != 0)
        .collect();
    assert_eq!(ids, [&expected[..], &expected].concat());
    assert_eq!(bake.geometries.len(), 7);
    // A shared geometry equals the one its primitive decodes to alone.
    for (id, primitive) in &parts {
        let alone = import(&scene(std::slice::from_ref(primitive))?, None)?;
        let [a, b] = [&bake.geometries[*id as usize - 1], &alone.geometries[0]];
        ensure!(a.indices() == b.indices(), "indices of geometry {id}");
        ensure!(
            a.uvs() == b.uvs() && a.colors() == b.colors(),
            "streams of geometry {id}"
        );
    }
    // An unsupported part is not hidden by a supported one with the same streams.
    let morph = part(
        0,
        &base,
        all,
        &format!(r#","targets":[{{"POSITION":{p}}}]"#),
    );
    assert!(import(&scene(&[part(0, &base, all, ""), morph])?, None).is_err());
    let stripped = BakeOptions {
        strip_tangents: true,
        ..BakeOptions::default()
    };
    assert_eq!(
        import_with_options(&source, None, &stripped)?
            .geometries
            .len(),
        7
    );
    Ok(())
}

/// The file drops vertices no triangle uses, so its box must not cover them.
#[test]
fn a_written_box_covers_the_written_vertices() -> Result<()> {
    let (p, n, indices) = tile(3.3);
    let mut vertices: Vec<_> = p
        .iter()
        .zip(&n)
        .map(|(&position, &normal)| Vertex { position, normal })
        .collect();
    let written = |g: &Geometry| -> Result<Bounds> {
        let bake = Bake {
            geometries: vec![g.clone()],
            ..Bake::default()
        };
        Ok(Asset::read(&bake.encode()?)?.geometries[0].bounds())
    };
    let same = |a: Bounds, b: Bounds| (a.center, a.half_size) == (b.center, b.half_size);
    let tight = Geometry::new(vertices.clone(), indices.clone())?;
    vertices.push(Vertex::new(Vec3::splat(77.7), Vec3::X));
    let mut loose = Geometry::new(vertices, indices)?;
    ensure!(same(written(&tight)?, tight.bounds()), "all vertices used");
    ensure!(same(written(&loose)?, tight.bounds()), "spare vertex");
    // A box the caller widened, for example to an animation envelope, stays.
    let wide = Bounds::from_min_max(Vec3::splat(-90.), Vec3::splat(91.));
    std::sync::Arc::get_mut(&mut loose.0)
        .context("shared geometry")?
        .bounds = wide;
    ensure!(same(written(&loose)?, wide), "widened box");
    Ok(())
}

/// Vertices that look equal at rest may still move apart.
#[cfg(feature = "animation")]
#[test]
fn skins_and_morphs_keep_equal_looking_vertices_apart() -> Result<()> {
    use vela::{
        animation::{Influence, MorphTargets, SurfacePoint},
        glam::{Mat4, Quat},
    };
    const TARGETS: usize = 3;
    let bones = [
        Mat4::from_rotation_translation(Quat::from_rotation_y(0.7), Vec3::new(0.3, -1.1, 0.2)),
        Mat4::from_scale_rotation_translation(
            Vec3::new(1.3, 0.8, 1.1),
            Quat::from_rotation_x(-1.9),
            Vec3::X,
        ),
        Mat4::from_rotation_z(2.4),
    ];
    let morph_weights = [0.37, -0.81, 1.29];
    let mut random = Random(0xA41);
    for round in 0..16 {
        let has_normals = round % 2 == 0;
        let has_target_normals = round % 4 < 2;
        let skinned = round % 8 < 6;
        let targets = if round % 5 == 0 { 0 } else { TARGETS };
        ensure!(
            skinned || targets != 0 || round == 15,
            "static round {round}"
        );
        // Few distinct values, so that all partial matches occur. The last
        // vertices are never drawn.
        let (count, drawn) = (700, 640);
        let mut points = |from: &[f32]| -> Vec<[f32; 3]> {
            let mut point = || std::array::from_fn(|_| random.pick(from));
            (0..count).map(|_| point()).collect()
        };
        let p = points(&[0., -0., 1.37]);
        let moves: Vec<_> = (0..targets).map(|_| points(&[0., 0., 0., 0.59])).collect();
        let turns: Vec<_> = (0..targets).map(|_| points(&[0., 0., 0., 0.21])).collect();
        let n: Vec<_> = (0..count).map(|_| random.pick(&NORMALS)).collect();
        let t: Vec<[f32; 2]> = (0..count)
            .map(|_| [random.pick(&[0.11, 0.47]), 0.])
            .collect();
        let joints: Vec<[u8; 4]> = (0..count)
            .map(|_| random.pick(&[[0, 1, 2, 0], [0, 2, 1, 0]]))
            .collect();
        let weights: Vec<[f32; 4]> = (0..count)
            .map(|_| random.pick(&[[0.7, 0.3, 0., 0.], [0.3, 0.3, 0.4, 0.]]))
            .collect();
        let indices: Vec<u32> = (0..2400)
            .map(|_| 5 + random.below(drawn - 5) as u32)
            .collect();

        let mut d = Doc::default();
        let mut attributes = format!(
            r#""POSITION":{},"TEXCOORD_0":{}"#,
            d.floats(&p),
            d.floats(&t)
        );
        if has_normals {
            attributes += &format!(r#","NORMAL":{}"#, d.floats(&n));
        }
        if skinned {
            let view = d.view(joints.as_flattened(), "");
            let j = d.accessor(view, count, r#""componentType":5121,"type":"VEC4""#);
            attributes += &format!(r#","JOINTS_0":{j},"WEIGHTS_0":{}"#, d.floats(&weights));
        }
        let mut list = Vec::with_capacity(targets);
        for (moves, turns) in moves.iter().zip(&turns) {
            let mut target = format!(r#""POSITION":{}"#, d.floats(moves));
            if has_target_normals {
                target += &format!(r#","NORMAL":{}"#, d.floats(turns));
            }
            list.push(format!("{{{target}}}"));
        }
        let morphs = if targets == 0 {
            String::new()
        } else {
            format!(r#","targets":[{}]"#, list.join(","))
        };
        let skin = if skinned { r#","skin":0"# } else { "" };
        let i = d.indices(&indices);
        let source = d.glb(&format!(
            r#""meshes":[{{"primitives":[{{"attributes":{{{attributes}}},"indices":{i}{morphs}}}]}}],"nodes":[{{"children":[1,2,3]}},{{}},{{}},{{}},{{"mesh":0{skin}}}],"skins":[{{"joints":[1,2,3]}}]"#
        ))?;
        let asset = vela_bake::animation::import(&source, None)?;
        let mesh = &asset.meshes[0];

        // Every drawn corner straight from the source arrays.
        let mut expected = Vec::with_capacity(indices.len());
        let mut resting = HashSet::with_capacity(indices.len());
        for face in indices.as_chunks::<3>().0 {
            let face = face.map(|i| i as usize);
            let flat = face_normal(face.map(|i| p[i]), Vec3::Y);
            for i in face {
                let normal = if has_normals { n[i].into() } else { flat };
                let base = SurfacePoint {
                    position: p[i].into(),
                    normal,
                };
                let mut deltas = Vec::with_capacity(targets);
                for (moves, turns) in moves.iter().zip(&turns) {
                    let turn = if has_target_normals {
                        turns[i].into()
                    } else if has_normals {
                        Vec3::ZERO
                    } else {
                        let moved =
                            face.map(|i| (Vec3::from(p[i]) + Vec3::from(moves[i])).to_array());
                        face_normal(moved, flat) - flat
                    };
                    deltas.push(SurfacePoint {
                        position: moves[i].into(),
                        normal: turn,
                    });
                }
                let influence = Influence {
                    joints: joints[i].map(u16::from),
                    weights: weights[i],
                };
                let influence = skinned.then(|| influence.normalized(3)).transpose()?;
                resting.insert([bits(p[i]), bits(normal.to_array()), bits(t[i])].concat());
                expected.push((base, t[i], influence, deltas));
            }
        }
        let point = |p: &SurfacePoint| [p.position, p.normal].map(|v| bits(v.to_array())).concat();
        let stored = |(base, uv, influence, deltas): &(
            SurfacePoint,
            [f32; 2],
            Option<Influence>,
            Vec<SurfacePoint>,
        )| {
            let mut key = [point(base), bits(*uv)].concat();
            if let Some(i) = influence {
                key.extend(i.joints.map(u32::from));
                key.extend(bits(i.weights));
            }
            key.extend(deltas.iter().flat_map(point));
            key
        };
        // Pose one corner alone, so that its place in the buffer cannot matter.
        let pose = |(base, _, influence, deltas): &(
            SurfacePoint,
            [f32; 2],
            Option<Influence>,
            Vec<SurfacePoint>,
        )|
         -> Result<Vec<u32>> {
            let mut out = [*base];
            let morphs = MorphTargets {
                vertices: 1,
                deltas: deltas.clone(),
            };
            morphs.apply(&morph_weights[..deltas.len()], &[*base], &mut out)?;
            Ok(point(&match influence {
                Some(i) => i.deform(out[0], &bones)?,
                None => out[0],
            }))
        };
        let size = mesh.vertices.len();
        ensure!(mesh.morphs.vertices == size && mesh.morphs.deltas.len() == size * targets);
        ensure!(mesh.uvs.len() == size, "round {round}: uvs");
        ensure!(
            mesh.influences.len() == if skinned { size } else { 0 },
            "influences"
        );
        ensure!(
            mesh.indices.len() == indices.len(),
            "round {round}: indices"
        );
        let mut distinct = HashSet::with_capacity(expected.len());
        for (corner, (&i, expected)) in mesh.indices.iter().zip(&expected).enumerate() {
            let i = i as usize;
            let deltas = (0..targets)
                .map(|k| mesh.morphs.deltas[k * size + i])
                .collect();
            let actual = (
                mesh.vertices[i],
                mesh.uvs[i],
                mesh.influences.get(i).copied(),
                deltas,
            );
            ensure!(
                stored(&actual) == stored(expected),
                "round {round}: corner {corner}"
            );
            ensure!(
                pose(&actual)? == pose(expected)?,
                "round {round}: pose of {corner}"
            );
            distinct.insert(stored(expected));
        }
        ensure!(
            size == distinct.len(),
            "round {round}: {size} of {}",
            distinct.len()
        );
        // The trap is real: a key without the deformation would merge more.
        if skinned || targets != 0 {
            ensure!(resting.len() < size, "round {round}: nothing to keep apart");
        }
    }
    Ok(())
}
