//! `KHR_meshopt_compression`, `EXT_meshopt_compression` and `KHR_mesh_quantization`, against
//! another decoder.
//!
//! `fixtures/make_meshopt.mjs` writes the first two files. The fallback buffer of `packed.glb`
//! is the output of meshoptimizer, `plain.glb` the scene as glTF Transform reads it.
//! `fixtures/make_meshopt_khr.mjs` writes `khr.glb`, streams of the newer extension alone.
use anyhow::{Context, Result, ensure};
use gltf::{
    binary::Glb,
    json::{Value, deserialize::from_slice},
    mesh::Semantic,
};
use std::borrow::Cow;
use vela::{
    geometry::Geometry,
    glam::{Affine3A, Quat, Vec3},
};
use vela_bake::{
    Bake, BakeOptions,
    gltf::{document, import, import_with_options, quantized},
    meshopt::{self, Filter, Layout, Mode},
};

const PACKED: &[u8] = include_bytes!("../fixtures/packed.glb");
const PLAIN: &[u8] = include_bytes!("../fixtures/plain.glb");
const KHR: &[u8] = include_bytes!("../fixtures/khr.glb");
const NAME: &str = "EXT_meshopt_compression";
const KHR_NAME: &str = "KHR_meshopt_compression";

/// The file with another JSON chunk.
fn edited(source: &[u8], edit: impl FnOnce(&mut Value) -> Option<()>) -> Result<Vec<u8>> {
    let mut glb = Glb::from_slice(source)?;
    let mut json: Value = from_slice(&glb.json)?;
    edit(&mut json).context("the file has no such field")?;
    glb.json = Cow::Owned(json.to_string().into_bytes());
    Ok(glb.to_vec()?)
}

/// Without the data for loaders that lack the extension, as files are in practice.
fn placeholder() -> Result<Vec<u8>> {
    edited(PACKED, |json| {
        json["buffers"][1].as_object_mut()?.remove("uri").map(drop)
    })
}

/// With this value in the extension of a buffer view.
fn changed(view: usize, field: &str, value: Value) -> Result<Vec<u8>> {
    edited(PACKED, |json| {
        json["bufferViews"][view]["extensions"][NAME][field] = value;
        Some(())
    })
}

/// A layout, its compressed bytes and what the other decoder makes of them.
type Packed = (Layout, Vec<u8>, Vec<u8>);

/// Every stream of the file of the older extension.
fn streams() -> Result<Vec<Packed>> {
    streams_of(PACKED, NAME)
}

fn streams_of(file: &[u8], name: &str) -> Result<Vec<Packed>> {
    let glb = Glb::from_slice(file)?;
    let json: Value = from_slice(&glb.json)?;
    let bin = glb.bin.context("BIN")?;
    let uri = json["buffers"][1]["uri"].as_str().context("fallback")?;
    let fallback = vela_bake::gltf::resource(uri, None)?;
    let views = json["bufferViews"].as_array().context("views")?;
    let read = |view: &Value| {
        let e = &view["extensions"][name];
        let n = |v: &Value| v.as_u64().map(|v| v as usize);
        let layout = Layout {
            mode: Mode::parse(e["mode"].as_str()?)?,
            filter: Filter::parse(e["filter"].as_str().unwrap_or("NONE"))?,
            stride: n(&e["byteStride"])?,
            count: n(&e["count"])?,
        };
        let (from, at) = (n(&e["byteOffset"])?, n(&view["byteOffset"])?);
        Some((
            layout,
            bin.get(from..from + n(&e["byteLength"])?)?.to_vec(),
            fallback.get(at..at + n(&view["byteLength"])?)?.to_vec(),
        ))
    };
    views.iter().map(|v| read(v).context("view")).collect()
}

#[test]
fn every_mode_and_filter_decodes_to_the_same_bytes() -> Result<()> {
    let streams = streams()?;
    for (layout, source, expected) in &streams {
        let mut bytes = vec![0; layout.size()?];
        meshopt::decode(*layout, source, &mut bytes)?;
        ensure!(bytes == *expected, "{layout:?}");
        ensure!(layout.smallest() <= source.len(), "{layout:?}: lower bound");
    }
    let has = |mode, filter, stride| {
        let found = |l: Layout| (l.mode, l.filter, l.stride) == (mode, filter, stride);
        streams.iter().any(|s| found(s.0))
    };
    for (mode, filter, stride) in [
        (Mode::Attributes, Filter::None, 4),
        (Mode::Attributes, Filter::None, 8),
        (Mode::Attributes, Filter::Octahedral, 4),
        (Mode::Attributes, Filter::Octahedral, 8),
        (Mode::Attributes, Filter::Quaternion, 8),
        (Mode::Attributes, Filter::Exponential, 8),
        (Mode::Attributes, Filter::Exponential, 12),
        (Mode::Triangles, Filter::None, 2),
        (Mode::Indices, Filter::None, 4),
    ] {
        ensure!(
            has(mode, filter, stride),
            "no stream of {mode:?} {filter:?}"
        );
    }
    Ok(())
}

/// Equal bytes. The decoders of meshoptimizer themselves differ by one in 65535 in some colours of 16 bits.
fn same(layout: Layout, found: &[u8], expected: &[u8]) -> bool {
    if (layout.filter, layout.stride) != (Filter::Color, 8) {
        return found == expected;
    }
    let shorts = |b: &[u8]| -> Vec<_> {
        b.as_chunks()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect()
    };
    let (found, expected) = (shorts(found), shorts(expected));
    found.len() == expected.len() && found.iter().zip(expected).all(|(a, b)| a.abs_diff(b) <= 1)
}

/// Every channel, every way to store a block and every width of a group is in the file.
#[test]
fn version_1_and_colours_decode_to_the_same_bytes() -> Result<()> {
    let (mut channels, mut controls) = ([false; 3], [false; 4]);
    let mut turned = false;
    let streams = streams_of(KHR, KHR_NAME)?;
    for (layout, source, expected) in &streams {
        ensure!(source[0] == meshopt::VERTEX_HEADER_1, "{layout:?}: version");
        let words = layout.stride / 4;
        for &control in &source[1..=words] {
            (0..4).for_each(|i| controls[usize::from(control >> (i * 2) & 3)] = true);
        }
        for &code in &source[source.len() - words..] {
            channels[usize::from(code & 3)] = true;
            turned |= code & 3 == 2 && code >> 4 != 0;
        }
        let mut bytes = vec![0; layout.size()?];
        meshopt::decode(*layout, source, &mut bytes)?;
        ensure!(same(*layout, &bytes, expected), "{layout:?}");
        ensure!(layout.smallest() <= source.len(), "{layout:?}: lower bound");
    }
    ensure!(channels == [true; 3] && turned, "channels {channels:?}");
    ensure!(controls == [true; 4], "controls {controls:?}");
    for stride in [4, 8] {
        let color = |l: Layout| (l.filter, l.stride) == (Filter::Color, stride);
        ensure!(streams.iter().any(|s| color(s.0)), "colours of {stride}");
    }
    // The same through the import, with the views of the document.
    let (doc, buffers) = document(KHR, None)?;
    for (view, (layout, _, expected)) in doc.views().zip(&streams) {
        let from = view.offset();
        let bytes = buffers[view.buffer().index()].get(from..from + view.length());
        let bytes = bytes.context("a view outside its buffer")?;
        ensure!(same(*layout, bytes, expected), "{layout:?}: imported");
    }
    Ok(())
}

/// Written by `meshopt_encodeIndexBuffer` and `meshopt_encodeIndexSequence` of the C++ library.
#[test]
fn version_0_of_the_index_codecs_is_read() -> Result<()> {
    let triangles = [
        224, 254, 31, 16, 15, 16, 15, 255, 255, 15, 8, 2, 2, 2, 255, 4, 2, 3, 255, 44, 2, 3, 0,
        118, 135, 86, 103, 120, 169, 134, 101, 137, 104, 152, 1, 105, 0, 0,
    ];
    let sequence = [
        208, 0, 4, 12, 0, 10, 16, 14, 4, 12, 0, 10, 16, 14, 4, 12, 0, 10, 16, 8, 4, 6, 88, 4, 6, 0,
        0, 0, 0,
    ];
    let list = [
        0, 1, 4, 4, 1, 5, 1, 2, 5, 5, 2, 6, 2, 3, 6, 6, 3, 7, 9, 10, 8, 30, 31, 29,
    ];
    for (mode, source, expected) in [
        (
            Mode::Triangles,
            &triangles[..],
            [
                0, 1, 4, 4, 1, 5, 5, 1, 2, 5, 2, 6, 6, 2, 3, 6, 3, 7, 9, 10, 8, 30, 31, 29,
            ],
        ),
        (Mode::Indices, &sequence[..], list),
    ] {
        let layout = Layout {
            mode,
            filter: Filter::None,
            stride: 2,
            count: expected.len(),
        };
        let mut bytes = [0; 48];
        meshopt::decode(layout, source, &mut bytes)?;
        let found = bytes.as_chunks().0.iter().map(|b| u16::from_le_bytes(*b));
        ensure!(found.eq(expected), "{mode:?}");
    }
    Ok(())
}

/// The older extension has no colours. A colour without its highest alpha bit has no scale.
#[test]
fn a_colour_out_of_place_is_an_error() -> Result<()> {
    let error = document(&changed(5, "filter", "COLOR".into())?, None).err();
    let error = format!("{:#}", error.context("COLOR in the older extension")?);
    ensure!(error.contains("not in this extension"), "{error}");
    ensure!(meshopt::color([1, 0, 0, 0], 255.).is_err(), "no scale");
    ensure!(meshopt::color([127, 0, 0, 255], 255.)? == [127, 127, 127, 255]);
    Ok(())
}

#[test]
fn a_broken_vertex_stream_is_an_error() -> Result<()> {
    broken_streams(true)
}

#[test]
fn a_broken_index_stream_is_an_error() -> Result<()> {
    broken_streams(false)
}

pub fn broken_streams(attributes: bool) -> Result<()> {
    let newer = streams_of(KHR, KHR_NAME)?.into_iter();
    // Every byte is broken in turn, so only the short ones.
    let newer = newer.filter(|(_, source, _)| source.len() < 256);
    let streams = streams()?.into_iter().chain(newer);
    for (layout, mut source, expected) in streams {
        if matches!(layout.mode, Mode::Attributes) != attributes {
            continue;
        }
        let mut bytes = vec![0; expected.len()];
        for end in 0..source.len() {
            let cut = meshopt::decode(layout, &source[..end], &mut bytes);
            ensure!(cut.is_err(), "{layout:?}: cut at {end}");
        }
        // One byte between the data and the tail belongs to neither.
        let tail = match layout.mode {
            Mode::Attributes if source[0] == meshopt::VERTEX_HEADER_1 => {
                (layout.stride / 4 * 5).max(meshopt::VERTEX_TAIL_1)
            }
            Mode::Attributes => meshopt::VERTEX_TAIL,
            Mode::Triangles => meshopt::TRIANGLE_TAIL,
            Mode::Indices => meshopt::SEQUENCE_TAIL,
        };
        let extra = source.len() - tail;
        source.insert(extra, 0);
        let result = meshopt::decode(layout, &source, &mut bytes);
        ensure!(result.is_err(), "{layout:?}: one byte too many");
        source.remove(extra);
        // Wrong bytes may still be a stream. They must not panic or read elsewhere.
        for at in 0..source.len() {
            let original = source[at];
            for flip in [1, 0x0f, 0x80, 0xff] {
                source[at] = original ^ flip;
                let result = meshopt::decode(layout, &source, &mut bytes);
                // The lowest bit of the header makes it another version.
                let header = at == 0 && flip != 1;
                ensure!(!header || result.is_err(), "{layout:?}: header");
            }
            source[at] = original;
        }
    }
    Ok(())
}

#[test]
fn an_index_out_of_range_is_an_error() -> Result<()> {
    // A sequence of one index: zigzag of the difference, times two for the base.
    let sequence = |index: u32| {
        let mut code = vec![meshopt::SEQUENCE_HEADER];
        let mut value = index << 2;
        while value > 127 {
            code.push(value as u8 | 128);
            value >>= 7;
        }
        code.extend([value as u8, 0, 0, 0, 0]);
        code
    };
    let decode = |index, stride: usize| {
        let layout = Layout {
            mode: Mode::Indices,
            filter: Filter::None,
            stride,
            count: 1,
        };
        let mut bytes = [0; 4];
        meshopt::decode(layout, &sequence(index), &mut bytes[..stride]).map(|()| bytes)
    };
    ensure!(decode(65_535, 2)? == [255, 255, 0, 0], "largest short");
    ensure!(decode(65_536, 2).is_err(), "too large for a short");
    ensure!(decode(65_536, 4)? == [0, 0, 1, 0], "fits four bytes");
    // An index that is a number, but of no vertex: the positions lose their last ones.
    let short = edited(PACKED, |json| {
        let count = 200;
        for i in 0..6 {
            json["accessors"][i]["count"] = count.into();
        }
        Some(())
    })?;
    let error = import(&short, None).err().context("200 of 289 vertices")?;
    ensure!(
        format!("{error:#}").contains("invalid triangle index"),
        "{error:#}"
    );
    Ok(())
}

#[test]
fn a_wrong_description_is_an_error() -> Result<()> {
    let huge = u64::MAX;
    for (view, field, value) in [
        (0, "mode", "POINTS".into()),
        (0, "mode", "TRIANGLES".into()),
        (0, "mode", Value::Null),
        (0, "filter", "COLOR".into()),
        (3, "filter", "QUATERNION".into()),
        (6, "filter", "OCTAHEDRAL".into()),
        (0, "count", 288.into()),
        (0, "count", huge.into()),
        (0, "count", (-1).into()),
        (0, "byteStride", 4.into()),
        (0, "byteStride", 0.into()),
        (0, "byteStride", huge.into()),
        (0, "byteOffset", huge.into()),
        (0, "byteLength", huge.into()),
        (0, "byteLength", 0.into()),
        (0, "byteLength", 40.into()),
        (0, "buffer", 9.into()),
        // The placeholder holds no streams.
        (0, "buffer", 1.into()),
    ] {
        let text = format!("view {view}: {field} = {value}");
        ensure!(
            document(&changed(view, field, value)?, None).is_err(),
            "{text}"
        );
    }
    // A view of a placeholder that is not compressed has no data at all.
    let bare = edited(&placeholder()?, |json| {
        json["bufferViews"][0]
            .as_object_mut()?
            .remove("extensions")
            .map(drop)
    })?;
    ensure!(document(&bare, None).is_err(), "a view without data");
    Ok(())
}

#[test]
fn the_decoded_size_is_limited_before_allocation() -> Result<()> {
    let total: usize = streams()?
        .iter()
        .map(|s| s.2.len().next_multiple_of(4))
        .sum();
    let import = |limit| {
        let opts = BakeOptions {
            max_decompressed_size: limit,
            ..BakeOptions::default()
        };
        import_with_options(PACKED, None, &opts)
    };
    ensure!(import(total).is_ok(), "the exact size");
    let error = import(total - 1).err().context("one byte less")?;
    ensure!(
        format!("{error:#}").contains("exceed the limit"),
        "{error:#}"
    );
    // A few bytes cannot promise terabytes, however large the limit is.
    let bomb = edited(PACKED, |json| {
        let count = 1u64 << 40;
        let view = &mut json["bufferViews"][0];
        view["byteLength"] = (count * 8).into();
        view["extensions"][NAME]["count"] = count.into();
        json["buffers"][1]["byteLength"] = (count * 9).into();
        Some(())
    })?;
    let opts = BakeOptions {
        max_decompressed_size: usize::MAX,
        ..BakeOptions::default()
    };
    let error = import_with_options(&bomb, None, &opts).err();
    let error = format!("{:#}", error.context("a bomb")?);
    ensure!(error.contains("truncated compressed data"), "{error}");
    Ok(())
}

/// World position, normal, UV and colour of every corner, by node and triangle.
fn corners(bake: &Bake) -> Result<Vec<[f32; 12]>> {
    let mut world: Vec<Affine3A> = Vec::with_capacity(bake.nodes.len());
    let mut out = Vec::new();
    for (node, _) in &bake.nodes {
        let local = Affine3A::from_scale_rotation_translation(
            node.scale.into(),
            Quat::from_array(node.rotation),
            node.translation.into(),
        );
        let parent = node.parent.checked_sub(1).map(|p| world[p as usize]);
        let place = parent.map_or(local, |p| p * local);
        world.push(place);
        let Some(g) = node.geometry.checked_sub(1) else {
            continue;
        };
        let g: &Geometry = &bake.geometries[g as usize];
        let turn = place.matrix3.inverse().transpose();
        let uvs = g.uvs().context("uvs")?;
        for &i in g.indices() {
            let (i, v) = (i as usize, g.vertices()[i as usize]);
            let position = place.transform_point3(v.position.into());
            let normal = (turn * Vec3::from(v.normal)).normalize();
            let color = g.colors().map_or([0.; 4], |c| c[i]);
            let mut corner = [0.; 12];
            corner[..3].copy_from_slice(&position.to_array());
            corner[3..6].copy_from_slice(&normal.to_array());
            corner[6..8].copy_from_slice(&uvs[i]);
            corner[8..].copy_from_slice(&color);
            out.push(corner);
        }
    }
    Ok(out)
}

#[test]
fn the_scene_is_the_one_another_reader_sees() -> Result<()> {
    let expected = corners(&import(PLAIN, None)?)?;
    ensure!(expected.len() == 2 * 1536 + 32 * 3, "{}", expected.len());
    // Without the extension the views point to the other decoder's bytes.
    let raw = edited(PACKED, |json| {
        for view in json["bufferViews"].as_array_mut()? {
            view.as_object_mut()?.remove("extensions");
        }
        json["buffers"][1].as_object_mut()?.remove("extensions");
        for list in ["extensionsUsed", "extensionsRequired"] {
            json[list].as_array_mut()?.retain(|name| name != NAME);
        }
        Some(())
    })?;
    let raw = import(&raw, None)?.encode()?;
    for (name, file) in [("data", PACKED.to_vec()), ("placeholder", placeholder()?)] {
        let bake = import(&file, None)?;
        let found = corners(&bake)?;
        ensure!(found.len() == expected.len(), "{name}: corners");
        for (i, (a, b)) in found.iter().zip(&expected).enumerate() {
            let near = a
                .iter()
                .zip(b)
                .all(|(a, b)| (a - b).abs() < 2e-6 * b.abs().max(1.));
            ensure!(near, "{name}: corner {i}: {a:?} is not {b:?}");
        }
        ensure!(bake.encode()? == raw, "{name}: another baked file");
    }
    Ok(())
}

/// Every attribute as stored, also those a material does not choose.
#[test]
fn quantized_attributes_are_read_as_floats() -> Result<()> {
    let (packed, packed_buffers) = document(PACKED, None)?;
    let (plain, plain_buffers) = document(PLAIN, None)?;
    let mut seen = 0;
    for (a, b) in packed.meshes().zip(plain.meshes()) {
        for (a, b) in a.primitives().zip(b.primitives()) {
            for (semantic, a) in a.attributes() {
                let b = b.get(&semantic).context("attribute")?;
                let n = a.count();
                macro_rules! compare {
                    ($size:literal, $read:ident) => {{
                        let a = quantized::$read::<$size>(&a, &packed_buffers, 0, n)?;
                        let b = quantized::$read::<$size>(&b, &plain_buffers, 0, n)?;
                        // glTF Transform keeps the length of a quantized direction.
                        for (a, b) in a.iter().zip(b.iter()) {
                            let unit = |v: &[f32; $size]| {
                                let l = v.iter().take(3).map(|c| c * c).sum::<f32>().sqrt();
                                let turned =
                                    matches!(semantic, Semantic::Normals | Semantic::Tangents);
                                let mut v = *v;
                                if turned {
                                    v.iter_mut().take(3).for_each(|c| *c /= l);
                                }
                                v
                            };
                            let (x, y) = (unit(a), unit(b));
                            let same = x
                                .iter()
                                .zip(&y)
                                .all(|(x, y)| (x - y).abs() < 1e-6 * y.abs().max(1.));
                            ensure!(same, "{semantic:?}: {a:?} is not {b:?}");
                        }
                    }};
                }
                match semantic {
                    Semantic::Positions => compare!(3, vectors),
                    Semantic::Normals => {
                        compare!(3, directions);
                        let unit = quantized::directions::<3>(&a, &packed_buffers, 0, n)?;
                        let unit = unit.iter().all(|v| Vec3::from(*v).is_normalized());
                        ensure!(unit, "a normal of another length");
                    }
                    Semantic::Tangents => {
                        compare!(4, directions);
                        let v = quantized::directions::<4>(&a, &packed_buffers, 0, n)?;
                        ensure!(v.iter().all(|v| v[3].abs() == 1.), "tangent sign");
                        ensure!(v.iter().any(|v| v[3] < 0.), "both signs");
                    }
                    Semantic::TexCoords(_) => compare!(2, vectors),
                    _ => continue,
                }
                seen += 1;
            }
        }
    }
    ensure!(seen == 5 + 5 + 3, "{seen} attributes");
    Ok(())
}

/// The component types the fixture does not have, and the ends of their ranges.
#[test]
fn every_component_type_is_converted() -> Result<()> {
    use crate::vertices::Doc;
    let read = |bytes: &[u8], code: u32, normalized: bool| -> Result<[f32; 3]> {
        let mut d = Doc::default();
        let v = d.view(bytes, "");
        let spec = format!(r#""componentType":{code},"normalized":{normalized},"type":"VEC3""#);
        d.accessor(v, 1, &spec);
        let source = d.glb(r#""meshes":[]"#)?;
        let (doc, buffers) = document(&source, None)?;
        let a = doc.accessors().next().context("accessor")?;
        Ok(quantized::vectors::<3>(&a, &buffers, 0, 1)?[0])
    };
    let i16s = [i16::MIN, i16::MAX, -200];
    let u16s = [0, u16::MAX, 300];
    let (i16s, u16s) = (bytemuck::cast_slice(&i16s), bytemuck::cast_slice(&u16s));
    let (i8s, u8s) = ([128, 127, 251], [0, 255, 7]);
    for (bytes, code, plain, normal) in [
        (&i8s[..], 5120, [-128., 127., -5.], [-1., 1., -5. / 127.]),
        (&u8s[..], 5121, [0., 255., 7.], [0., 1., 7. / 255.]),
        (
            i16s,
            5122,
            [-32768., 32767., -200.],
            [-1., 1., -200. / 32767.],
        ),
        (u16s, 5123, [0., 65535., 300.], [0., 1., 300. / 65535.]),
    ] {
        ensure!(read(bytes, code, false)? == plain, "{code}");
        ensure!(read(bytes, code, true)? == normal, "{code} normalized");
    }
    Ok(())
}

#[cfg(feature = "animation")]
#[test]
fn quantized_morph_targets_are_read_as_floats() -> Result<()> {
    use crate::vertices::Doc;
    let points = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    let deltas = [[0i16, 0, 32767], [-16384, 0, 0], [5, 6, 7]];
    let floats = deltas.map(|d| d.map(|c| f32::from(c) / 32767.));
    let morph = |quantized: bool| -> Result<_> {
        let mut d = Doc::default();
        let (p, i) = (d.floats(&points), d.indices(&[0, 1, 2]));
        let target = if quantized {
            let rows = deltas.map(|[x, y, z]| [x, y, z, 0]);
            let v = d.view(bytemuck::cast_slice(&rows), r#","byteStride":8"#);
            d.accessor(
                v,
                3,
                r#""componentType":5122,"normalized":true,"type":"VEC3""#,
            )
        } else {
            d.floats(&floats)
        };
        let source = d.glb(&format!(
            r#""nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{p}}},"indices":{i},"targets":[{{"POSITION":{target}}}]}}]}}]"#
        ))?;
        let asset = vela_bake::animation::import(&source, None)?;
        let mut out = Vec::new();
        asset.write(&mut out)?;
        Ok(out)
    };
    ensure!(morph(true)? == morph(false)?, "morph deltas");
    Ok(())
}

#[cfg(feature = "animation")]
#[test]
fn filtered_animation_tracks_are_the_same() -> Result<()> {
    let bytes = |source: &[u8]| -> Result<Vec<u8>> {
        let mut asset = vela_bake::animation::import(source, None)?;
        // The meshes differ by the rounding the other test allows.
        asset.meshes.clear();
        let mut out = Vec::new();
        asset.write(&mut out)?;
        Ok(out)
    };
    let plain = bytes(PLAIN)?;
    ensure!(bytes(PACKED)? == plain, "with fallback data");
    ensure!(bytes(&placeholder()?)? == plain, "with a placeholder");
    Ok(())
}
