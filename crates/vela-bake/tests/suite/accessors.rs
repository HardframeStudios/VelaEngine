//! Only the elements a primitive draws count, and only inside their buffer view.
use crate::vertices::Doc;
use anyhow::{Context, Result, ensure};
use std::borrow::Cow;

/// Bytes 0..72 hold six points, the next 72 bytes belong to somebody else.
const POINTS: [[f32; 3]; 12] = [
    [0.13, 0., 0.],
    [1.71, 0.2, 0.],
    [0.4, 0.93, 0.],
    [0.6, 1.37, 0.1],
    [2.3, 1.1, 0.7],
    [0.9, 0.8, 0.5],
    [31., 7., 5.],
    [37., 11., 3.],
    [41., 13., 2.],
    [43., 17., 9.],
    [47., 19., 8.],
    [53., 23., 6.],
];

/// Decode the first primitive without the checks of the whole document.
fn decode(source: &[u8]) -> Result<usize> {
    let file = gltf::Gltf::from_slice(source)?;
    let buffers = [Cow::Borrowed(file.blob.as_deref().context("missing BIN")?)];
    let mesh = file.document.meshes().next().context("missing mesh")?;
    let primitive = mesh.primitives().next().context("missing primitive")?;
    let g = vela_bake::gltf::primitive(&primitive, &buffers)?;
    Ok(g.vertices().len())
}

/// A triangle whose `target` stream uses the given view and accessor offset.
fn triangle(target: &str, view: &str, offset: u64) -> Result<Vec<u8>> {
    let mut d = Doc::default();
    let good = d.view(bytemuck::cast_slice(POINTS.as_flattened()), "");
    d.views.push(format!(r#"{{"buffer":0,{view}}}"#));
    let tested = d.views.len() - 1;
    let mut stream = |name: &str, spec: &str| {
        if name == target {
            d.accessor(tested, 6, &format!(r#""byteOffset":{offset},{spec}"#))
        } else {
            d.accessor(good, 6, spec)
        }
    };
    let position = stream("POSITION", r#""componentType":5126,"type":"VEC3""#);
    let color = stream(
        "COLOR_0",
        r#""componentType":5123,"normalized":true,"type":"VEC4""#,
    );
    let uv = stream("TEXCOORD_0", r#""componentType":5126,"type":"VEC2""#);
    let indices = d.indices(&[1, 3, 4]);
    d.glb(&format!(
        r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":{position},"COLOR_0":{color},"TEXCOORD_0":{uv}}},"indices":{indices}}}]}}]"#
    ))
}

const STREAMS: [(&str, u64); 3] = [("POSITION", 12), ("COLOR_0", 8), ("TEXCOORD_0", 8)];

#[test]
fn a_stream_ends_with_its_buffer_view() -> Result<()> {
    for (name, size) in STREAMS {
        let all = size * 6;
        let run = |view: String, offset| decode(&triangle(name, &view, offset)?);
        ensure!(
            run(format!(r#""byteLength":{all}"#), 0)? == 3,
            "{name}: exact view"
        );
        let shifted = format!(r#""byteOffset":{size},"byteLength":{}"#, all + size);
        ensure!(run(shifted, size)? == 3, "{name}: view with an offset");
        // The buffer holds enough bytes in all these cases, the view does not.
        for length in [size, all - 1] {
            ensure!(
                run(format!(r#""byteLength":{length}"#), 0).is_err(),
                "{name}: {length} bytes"
            );
        }
        ensure!(
            run(format!(r#""byteLength":{all}"#), size).is_err(),
            "{name}: shifted out"
        );
        // Offsets that wrap around to the start of the buffer.
        let wrapped = 0u64.wrapping_sub(size);
        ensure!(
            run(format!(r#""byteLength":{all}"#), wrapped).is_err(),
            "{name}: accessor wraps"
        );
        let view = format!(r#""byteOffset":{wrapped},"byteLength":{all}"#);
        ensure!(run(view, 0).is_err(), "{name}: view wraps");
        let view = r#""byteLength":1048576"#;
        ensure!(run(view.into(), 0).is_err(), "{name}: view past the buffer");
    }
    Ok(())
}

#[test]
fn indices_end_with_their_buffer_view() -> Result<()> {
    let wrapped = 0u64.wrapping_sub(4);
    // Offset and length of the view, offset of the accessor.
    for (start, length, offset, ok) in [
        (0, 12, 0, true),
        (4, 16, 4, true),
        (0, 4, 0, false),
        (0, 11, 0, false),
        (0, 12, 4, false),
        (0, 12, wrapped, false),
        (wrapped, 12, 0, false),
    ] {
        let mut d = Doc::default();
        // All words are valid indices, so only the extent can be wrong.
        d.view(bytemuck::cast_slice(&[1u32, 3, 4, 0, 2, 5]), "");
        d.views[0] = format!(r#"{{"buffer":0,"byteOffset":{start},"byteLength":{length}}}"#);
        let spec = format!(r#""byteOffset":{offset},"componentType":5125,"type":"SCALAR""#);
        let i = d.accessor(0, 3, &spec);
        let p = d.floats(&POINTS[..6]);
        let source = d.glb(&format!(
            r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":{p}}},"indices":{i}}}]}}]"#
        ))?;
        ensure!(
            decode(&source).is_ok() == ok,
            "view {start}+{length}, offset {offset}"
        );
    }
    Ok(())
}

#[test]
fn a_stride_below_the_element_size_is_an_error() -> Result<()> {
    for (name, size) in STREAMS {
        for stride in (4..=size + 4).step_by(4) {
            let view = format!(r#""byteLength":140,"byteStride":{stride}"#);
            let result = decode(&triangle(name, &view, 0)?);
            ensure!(
                result.is_ok() == (stride >= size),
                "{name}: stride {stride}"
            );
        }
    }
    Ok(())
}

/// Two characters in one buffer: neither may be judged by the vertices of the other.
#[cfg(feature = "animation")]
#[test]
fn a_skin_answers_only_for_its_own_vertices() -> Result<()> {
    use crate::vertices::tile;
    use vela::animation::Influence;
    const SETS: usize = 2;
    let (p, n, _) = tile(0.7);
    // Mesh 0 has one joint, mesh 1 has two. Nobody draws vertex 6.
    let parts: [(&[u32], u16); 2] = [(&[1, 3, 9, 9, 3, 11], 1), (&[0, 2, 8, 8, 2, 12], 2)];
    let mut joints = vec![[0u16; 4]; p.len()];
    let mut weights = vec![[0.62f32, 0., 0., 0.]; p.len()];
    for &v in parts[1].0 {
        joints[v as usize] = [1, 0, 0, 0];
        weights[v as usize] = [0.31, 0.44, 0., 0.];
    }
    joints[6] = [900; 4];
    weights[6] = [-1., f32::NAN, 0., 0.];
    let mut moves = vec![[0.17f32, -0.29, 0.43]; p.len()];
    moves[6] = [f32::NAN, f32::INFINITY, 0.];
    let build = |sets: usize, normals: bool, drawn: Option<u32>| {
        let mut d = Doc::default();
        let mut attributes = format!(r#""POSITION":{}"#, d.floats(&p));
        if normals {
            attributes += &format!(r#","NORMAL":{}"#, d.floats(&n));
        }
        for set in 0..sets {
            let view = d.view(bytemuck::cast_slice(joints.as_flattened()), "");
            let j = d.accessor(view, p.len(), r#""componentType":5123,"type":"VEC4""#);
            let w = d.floats(&weights);
            attributes += &format!(r#","JOINTS_{set}":{j},"WEIGHTS_{set}":{w}"#);
        }
        let target = d.floats(&moves);
        let meshes = parts.map(|(indices, _)| {
            let mut indices = indices.to_vec();
            if let Some(v) = drawn {
                indices[4] = v;
            }
            let i = d.indices(&indices);
            format!(
                r#"{{"primitives":[{{"attributes":{{{attributes}}},"indices":{i},"targets":[{{"POSITION":{target},"NORMAL":{target}}}]}}]}}"#
            )
        });
        d.glb(&format!(
            r#""meshes":[{}],"nodes":[{{"children":[1]}},{{}},{{"mesh":0,"skin":0}},{{"mesh":1,"skin":1}}],"skins":[{{"joints":[1]}},{{"joints":[0,1]}}]"#,
            meshes.join(",")
        ))
    };
    for (sets, normals) in [(1, true), (1, false), (SETS, true), (SETS, false)] {
        let asset = vela_bake::animation::import(&build(sets, normals, None)?, None)
            .with_context(|| format!("{sets} sets, normals {normals}"))?;
        for (mesh, (indices, count)) in asset.meshes.iter().zip(parts) {
            ensure!(mesh.indices.len() == indices.len(), "lost triangles");
            for (&i, &v) in mesh.indices.iter().zip(indices) {
                let (i, v) = (i as usize, v as usize);
                ensure!(mesh.vertices[i].position.to_array() == p[v], "vertex {v}");
                ensure!(
                    mesh.morphs.deltas[i].position.to_array() == moves[v],
                    "delta {v}"
                );
                let actual = mesh.influences[i];
                if sets == 1 {
                    let source = Influence {
                        joints: joints[v],
                        weights: weights[v],
                    };
                    let expected = source.normalized(count.into())?;
                    ensure!(actual.joints == expected.joints, "joints of {v}");
                    ensure!(actual.weights == expected.weights, "weights of {v}");
                } else {
                    // Repeated sets merge and leave the proportions alone.
                    let total: f32 = weights[v].iter().sum();
                    for joint in 0..count {
                        let share = |j: &[u16; 4], w: &[f32; 4]| -> f32 {
                            j.iter()
                                .zip(w)
                                .filter(|(j, _)| **j == joint)
                                .map(|(_, w)| w)
                                .sum()
                        };
                        let expected = share(&joints[v], &weights[v]) / total;
                        let actual = share(&actual.joints, &actual.weights);
                        ensure!((actual - expected).abs() < 1e-6, "share of {joint} at {v}");
                    }
                }
            }
        }
        // The same vertex counts as soon as a triangle draws it.
        for v in [2, 6] {
            let source = build(sets, normals, Some(v))?;
            ensure!(
                vela_bake::animation::import(&source, None).is_err(),
                "drawn {v}"
            );
        }
    }
    Ok(())
}

/// Bad morph data fails by itself, without a skin that would fail first.
#[cfg(feature = "animation")]
#[test]
fn a_morph_target_answers_only_for_drawn_vertices() -> Result<()> {
    let (p, _, _) = crate::vertices::tile(1.9);
    let mut moves = vec![[0.23f32, 0.51, -0.37]; p.len()];
    moves[5][1] = f32::NAN;
    for (indices, ok) in [([2u32, 4, 10], true), ([2, 5, 10], false)] {
        let mut d = Doc::default();
        let (points, target, i) = (d.floats(&p), d.floats(&moves), d.indices(&indices));
        let source = d.glb(&format!(
            r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":{points}}},"indices":{i},"targets":[{{"POSITION":{target}}}]}}]}}],"nodes":[{{"mesh":0}}]"#
        ))?;
        ensure!(
            vela_bake::animation::import(&source, None).is_ok() == ok,
            "{indices:?}"
        );
    }
    Ok(())
}

/// The influences of a direct caller are checked like the other streams.
#[cfg(feature = "animation")]
#[test]
fn influences_stay_inside_their_buffer_view() -> Result<()> {
    use vela_bake::animation::{Binding, primitive};
    // Bytes of the view, its stride, and whether six elements of 8 bytes fit.
    for (length, stride, ok) in [(48, 8, true), (8, 8, false), (47, 8, false), (48, 4, false)] {
        let mut d = Doc::default();
        let p = d.floats(&POINTS[..6]);
        let w = d.floats(&[[1f32, 0., 0., 0.]; 6]);
        let offset = d.bin.len();
        d.bin.resize(offset + 96, 0);
        d.views.push(format!(
            r#"{{"buffer":0,"byteOffset":{offset},"byteLength":{length},"byteStride":{stride}}}"#
        ));
        let j = d.accessor(
            d.views.len() - 1,
            6,
            r#""componentType":5123,"type":"VEC4""#,
        );
        let i = d.indices(&[1, 3, 4]);
        let source = d.glb(&format!(
            r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":{p},"JOINTS_0":{j},"WEIGHTS_0":{w}}},"indices":{i}}}]}}],"nodes":[{{"mesh":0,"skin":0}}],"skins":[{{"joints":[0]}}]"#
        ))?;
        let file = gltf::Gltf::from_slice(&source)?;
        let buffers = [Cow::Borrowed(file.blob.as_deref().context("missing BIN")?)];
        let mesh = file.document.meshes().next().context("missing mesh")?;
        let part = mesh.primitives().next().context("missing primitive")?;
        let result = primitive(
            &part,
            &buffers,
            Binding::default(),
            file.document.skins().next(),
        );
        ensure!(result.is_ok() == ok, "{length} bytes, stride {stride}");
    }
    Ok(())
}
