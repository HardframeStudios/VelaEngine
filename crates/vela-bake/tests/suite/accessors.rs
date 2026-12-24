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
