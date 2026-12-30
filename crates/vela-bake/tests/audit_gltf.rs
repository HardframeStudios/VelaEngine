//! Audit PoCs: what the glTF baker keeps, drops or changes.
//! cargo test --release -j 6 -p vela-bake --all-features --test audit_gltf -- --nocapture --test-threads 1
#![cfg(feature = "gltf")]
use anyhow::{Context, Result};
use base64::{Engine, engine::general_purpose::STANDARD};
use vela::{asset::*, prelude::*};
use vela_bake::gltf::import;

#[derive(Default)]
pub struct Doc {
    pub bin: Vec<u8>,
    pub views: Vec<String>,
    pub accessors: Vec<String>,
}
impl Doc {
    pub fn view(&mut self, data: &[u8]) -> usize {
        self.bin.resize(self.bin.len().next_multiple_of(4), 0);
        self.views.push(format!(
            r#"{{"buffer":0,"byteOffset":{},"byteLength":{}}}"#,
            self.bin.len(),
            data.len()
        ));
        self.bin.extend_from_slice(data);
        self.views.len() - 1
    }
    pub fn accessor(
        &mut self,
        data: &[u8],
        count: usize,
        ty: &str,
        component: u32,
        extra: &str,
    ) -> usize {
        let v = self.view(data);
        self.accessors.push(format!(
            r#"{{"bufferView":{v},"componentType":{component},"type":"{ty}","count":{count}{extra}}}"#
        ));
        self.accessors.len() - 1
    }
    pub fn positions(&mut self, p: &[[f32; 3]]) -> usize {
        self.accessor(
            bytemuck::cast_slice(p),
            p.len(),
            "VEC3",
            5126,
            r#","min":[-9,-9,-9],"max":[9,9,9]"#,
        )
    }
    pub fn json(&self, rest: &str) -> String {
        format!(
            r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{},"uri":"data:application/octet-stream;base64,{}"}}],"bufferViews":[{}],"accessors":[{}],{rest}}}"#,
            self.bin.len(),
            STANDARD.encode(&self.bin),
            self.views.join(","),
            self.accessors.join(",")
        )
    }
}
pub const QUAD: [[f32; 3]; 4] = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]];
pub const UV: [[f32; 2]; 4] = [[0., 0.], [1., 0.], [0., 1.], [1., 1.]];

pub fn png(side: u32, px: impl Fn(u32, u32) -> [u8; 4]) -> Result<Vec<u8>> {
    let img = image::RgbaImage::from_fn(side, side, |x, y| image::Rgba(px(x, y)));
    let mut out = std::io::Cursor::new(Vec::with_capacity(1024));
    img.write_to(&mut out, image::ImageFormat::Png)?;
    Ok(out.into_inner())
}
pub fn textured(sampler: &str, info: &str, used: &str) -> Result<String> {
    let mut d = Doc::default();
    let p = d.positions(&QUAD);
    let uv = d.accessor(bytemuck::cast_slice(&UV), 4, "VEC2", 5126, "");
    let i = d.accessor(
        bytemuck::cast_slice(&[0u16, 1, 2, 2, 1, 3]),
        6,
        "SCALAR",
        5123,
        "",
    );
    let pic = STANDARD.encode(png(
        8,
        |x, _| if x < 4 { [0, 0, 0, 255] } else { [255; 4] },
    )?);
    Ok(d.json(&format!(
        r#"{used}"images":[{{"uri":"data:image/png;base64,{pic}"}}],"samplers":[{sampler}],"textures":[{{"source":0,"sampler":0}}],"materials":[{{"pbrMetallicRoughness":{{"baseColorTexture":{{"index":0{info}}}}}}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{p},"TEXCOORD_0":{uv}}},"indices":{i},"material":0}}]}}],"nodes":[{{"mesh":0}}],"scenes":[{{"nodes":[0]}}],"scene":0"#
    )))
}

/// B-1: core glTF sampler state leaves no trace in the asset and no error.
#[test]
fn samplers_are_dropped() -> Result<()> {
    let bake =
        |s: &str| -> Result<Vec<u8>> { import(textured(s, "", "")?.as_bytes(), None)?.encode() };
    let repeat = bake(r#"{"wrapS":10497,"wrapT":10497}"#)?;
    for (name, s) in [
        ("CLAMP_TO_EDGE", r#"{"wrapS":33071,"wrapT":33071}"#),
        ("MIRRORED_REPEAT", r#"{"wrapS":33648,"wrapT":33648}"#),
        ("NEAREST", r#"{"magFilter":9728,"minFilter":9728}"#),
    ] {
        let same = bake(s)? == repeat;
        println!("{name}: bakes without error, bytes identical to REPEAT: {same}");
        assert!(same);
    }
    // The only sampler is Repeat/Linear (vela-texture/src/gpu.rs:70). Left half black, right half white.
    let row = [0f32, 0., 0., 0., 1., 1., 1., 1.];
    let at = |u: f32, clamp: bool| {
        let x = u * 8. - 0.5;
        let f = x - x.floor();
        let pick = |i: i32| {
            row[if clamp {
                i.clamp(0, 7)
            } else {
                i.rem_euclid(8)
            } as usize]
        };
        pick(x.floor() as i32) * (1. - f) + pick(x.floor() as i32 + 1) * f
    };
    println!(
        "CLAMP texture at u=0: expected {}, engine {}",
        at(0., true),
        at(0., false)
    );
    println!(
        "MIRRORED at u=1.25: expected {}, engine {}",
        at(0.75, true),
        at(0.25, false)
    );
    Ok(())
}

/// B-2: an optional extension that changes the picture is dropped silently.
#[test]
fn optional_extensions_are_dropped() -> Result<()> {
    let s = r#"{"wrapS":10497}"#;
    let plain = import(textured(s, "", "")?.as_bytes(), None)?.encode()?;
    let moved = textured(
        s,
        r#","extensions":{"KHR_texture_transform":{"offset":[0.5,0],"scale":[4,4]}}"#,
        r#""extensionsUsed":["KHR_texture_transform"],"#,
    )?;
    let got = import(moved.as_bytes(), None)?.encode()?;
    println!(
        "KHR_texture_transform scale 4 offset 0.5: baked, no error, identical to none: {}",
        got == plain
    );
    assert!(got == plain);
    for ext in [
        "KHR_materials_unlit",
        "KHR_materials_transmission",
        "KHR_materials_clearcoat",
        "KHR_materials_specular",
        "KHR_materials_ior",
        "KHR_lights_punctual",
        "KHR_texture_basisu",
        "EXT_mesh_gpu_instancing",
    ] {
        let text = textured(s, "", &format!(r#""extensionsUsed":["{ext}"],"#))?;
        let same = import(text.as_bytes(), None)?.encode()? == plain;
        println!("extensionsUsed {ext}: no error or warning, output unchanged: {same}");
    }
    let required = moved.replace("\"extensionsUsed\"", "\"extensionsRequired\"");
    println!(
        "required: {:?}",
        import(required.as_bytes(), None)
            .err()
            .map(|e| e.to_string())
    );
    Ok(())
}

/// B-3: COLOR_0 and TANGENT are stored, loaded, and read by no renderer.
#[test]
fn vertex_colors_cost_bytes_only() -> Result<()> {
    let mesh = |colors: bool| -> Result<Vec<u8>> {
        let mut d = Doc::default();
        let p = d.positions(&QUAD);
        let c = d.accessor(
            &[255, 0, 0, 255].repeat(4),
            4,
            "VEC4",
            5121,
            r#","normalized":true"#,
        );
        let t = d.accessor(
            bytemuck::cast_slice(&[[1f32, 0., 0., 1.]; 4]),
            4,
            "VEC4",
            5126,
            "",
        );
        let n = d.accessor(
            bytemuck::cast_slice(&[[0f32, 0., 1.]; 4]),
            4,
            "VEC3",
            5126,
            "",
        );
        let i = d.accessor(
            bytemuck::cast_slice(&[0u16, 1, 2, 2, 1, 3]),
            6,
            "SCALAR",
            5123,
            "",
        );
        let extra = if colors {
            format!(r#","COLOR_0":{c},"TANGENT":{t}"#)
        } else {
            String::new()
        };
        import(
            d.json(&format!(
                r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":{p},"NORMAL":{n}{extra}}},"indices":{i}}}]}}],"nodes":[{{"mesh":0}}]"#
            ))
            .as_bytes(),
            None,
        )?
        .encode()
    };
    let (with, without) = (mesh(true)?, mesh(false)?);
    let asset = Asset::read(&with)?;
    let g = &asset.geometries[0];
    println!(
        "COLOR_0 kept: {:?}; +{} B per vertex on top of 24",
        g.colors().map(|c| c[0]),
        (with.len() - without.len()) / 4
    );
    Ok(())
}

/// Conformance checks that should hold.
#[test]
fn transforms_indices_and_topologies() -> Result<()> {
    // Mirrored and rotated column-major matrix: compare with the world matrix.
    let m = Mat4::from_scale_rotation_translation(
        Vec3::new(-2., 3., 0.5),
        Quat::from_rotation_y(0.7) * Quat::from_rotation_x(0.3),
        Vec3::new(4., 5., 6.),
    );
    let cells = m.to_cols_array().map(|x| format!("{x:?}")).join(",");
    let mut d = Doc::default();
    let p = d.positions(&QUAD);
    let text = d.json(&format!(
        r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":{p}}},"mode":5}}]}}],"nodes":[{{"matrix":[{cells}],"mesh":0}}]"#
    ));
    let bytes = import(text.as_bytes(), None)?.encode()?;
    let asset = Asset::read(&bytes)?;
    let mut scene = Scene::new();
    let ids = asset.instantiate(&mut scene)?;
    scene.update_world();
    let world = Mat4::from(scene.world_matrix(ids[0]).context("world")?);
    let error = (0..4)
        .map(|i| (world.col(i) - m.col(i)).abs().max_element())
        .fold(0f32, f32::max);
    println!("mirrored matrix: max element error {error:e}");
    assert!(error < 1e-5);

    let face = |g: &Geometry| {
        let mut v: Vec<_> = g
            .indices()
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| Vec3::from(g.vertices()[i as usize].position));
                ((b - a).cross(c - a).z * 8.) as i32
            })
            .collect();
        v.sort_unstable();
        v
    };
    for (name, mode, component, index, want) in [
        (
            "strip u16",
            5,
            5123,
            bytemuck::cast_slice(&[0u16, 1, 2, 3]).to_vec(),
            vec![8, 8],
        ),
        ("strip u8", 5, 5121, vec![0, 1, 2, 3], vec![8, 8]),
        (
            "strip u32",
            5,
            5125,
            bytemuck::cast_slice(&[0u32, 1, 2, 3]).to_vec(),
            vec![8, 8],
        ),
        (
            "fan u16",
            6,
            5123,
            bytemuck::cast_slice(&[0u16, 1, 3, 2]).to_vec(),
            vec![8, 8],
        ),
    ] {
        let mut d = Doc::default();
        let p = d.positions(&QUAD);
        let i = d.accessor(&index, 4, "SCALAR", component, "");
        let text = d.json(&format!(
            r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":{p}}},"indices":{i},"mode":{mode}}}]}}],"nodes":[{{"mesh":0}}]"#
        ));
        let bytes = import(text.as_bytes(), None)?.encode()?;
        let got = face(&Asset::read(&bytes)?.geometries[0]);
        println!("{name}: signed areas*8 {got:?}");
        assert_eq!(got, want);
    }
    // Sparse override of vertex 1 and normalized u16 UVs.
    let mut d = Doc::default();
    let base = d.view(bytemuck::cast_slice(&QUAD));
    let idx = d.view(&[1, 0]);
    let val = d.view(bytemuck::cast_slice(&[[2f32, 0., 0.]]));
    d.accessors.push(format!(
        r#"{{"bufferView":{base},"componentType":5126,"type":"VEC3","count":4,"min":[0,0,0],"max":[2,1,0],"sparse":{{"count":1,"indices":{{"bufferView":{idx},"componentType":5123}},"values":{{"bufferView":{val}}}}}}}"#
    ));
    let uv = d.accessor(
        bytemuck::cast_slice(&[[0u16, 0], [65535, 0], [0, 65535], [65535, 32768]]),
        4,
        "VEC2",
        5123,
        r#","normalized":true"#,
    );
    let text = d.json(&format!(
        r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"TEXCOORD_0":{uv}}},"mode":5}}]}}],"nodes":[{{"mesh":0}}]"#
    ));
    let bytes = import(text.as_bytes(), None)?.encode()?;
    let asset = Asset::read(&bytes)?;
    let far = asset.geometries[0]
        .vertices()
        .iter()
        .map(|v| v.position[0])
        .fold(0., f32::max);
    let top = asset.geometries[0]
        .uvs()
        .context("uv")?
        .iter()
        .map(|u| u[0])
        .fold(0., f32::max);
    println!("sparse max x {far} (2), normalized u16 max u {top} (1)");
    assert_eq!((far, top), (2., 1.));
    Ok(())
}

/// Path traversal attempts must fail.
#[test]
fn external_paths_stay_inside() -> Result<()> {
    let root = std::env::temp_dir().join(format!("vela-audit-root-{}", std::process::id()));
    let inner = root.join("model");
    std::fs::create_dir_all(&inner)?;
    std::fs::write(root.join("secret.bin"), [0; 64])?;
    std::fs::write(inner.join("ok.bin"), [0; 64])?;
    std::os::unix::fs::symlink(root.join("secret.bin"), inner.join("link.bin"))?;
    let abs = root.join("secret.bin").display().to_string();
    for (uri, good) in [
        ("ok.bin", true),
        ("./ok.bin", true),
        ("../secret.bin", false),
        ("..%2Fsecret.bin", false),
        ("%2E%2E/secret.bin", false),
        ("link.bin", false),
        (abs.as_str(), false),
        ("file:///etc/hostname", false),
    ] {
        let ok = vela_bake::gltf::resource(uri, Some(&inner)).is_ok();
        println!("{uri}: read {ok}");
        assert_eq!(ok, good);
    }
    std::fs::remove_dir_all(root)?;
    Ok(())
}

/// B-4: meshes and images no scene uses are still baked.
#[test]
fn unused_content_is_baked() -> Result<()> {
    let mut d = Doc::default();
    let p = d.positions(&QUAD);
    let pic = STANDARD.encode(png(64, |x, y| [x as u8, y as u8, 9, 255])?);
    let text = d.json(&format!(
        r#""images":[{{"uri":"data:image/png;base64,{pic}"}}],"textures":[{{"source":0}}],"materials":[{{"pbrMetallicRoughness":{{"baseColorTexture":{{"index":0}}}}}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{p}}},"mode":5}}]}},{{"primitives":[{{"attributes":{{"POSITION":{p}}},"mode":5}}]}}],"nodes":[{{"mesh":0}},{{"mesh":1}}],"scenes":[{{"nodes":[0]}},{{"nodes":[1]}}],"scene":0"#
    ));
    let bytes = import(text.as_bytes(), None)?.encode()?;
    let a = Asset::read(&bytes)?;
    println!(
        "scene uses 1 mesh, 0 textures; baked {} meshes, texture arrays {}, {} B",
        a.geometries.len(),
        a.images.iter().flatten().count(),
        bytes.len()
    );
    Ok(())
}

/// B-5: more than 256 distinct maps bake into one array no default device can create.
#[test]
fn array_layer_limit() -> Result<()> {
    let mut d = Doc::default();
    let p = d.positions(&QUAD);
    let uv = d.accessor(bytemuck::cast_slice(&UV), 4, "VEC2", 5126, "");
    let n = 257;
    let mut images = Vec::with_capacity(n);
    for i in 0..n {
        images.push(format!(
            r#"{{"uri":"data:image/png;base64,{}"}}"#,
            STANDARD.encode(png(4, |x, _| [i as u8, (i >> 8) as u8, x as u8, 255])?)
        ));
    }
    let textures: Vec<_> = (0..n).map(|i| format!(r#"{{"source":{i}}}"#)).collect();
    let materials: Vec<_> = (0..n)
        .map(|i| format!(r#"{{"pbrMetallicRoughness":{{"baseColorTexture":{{"index":{i}}}}}}}"#))
        .collect();
    let text = d.json(&format!(
        r#""images":[{}],"textures":[{}],"materials":[{}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{p},"TEXCOORD_0":{uv}}},"mode":5,"material":0}}]}}],"nodes":[{{"mesh":0}}]"#,
        images.join(","),
        textures.join(","),
        materials.join(",")
    ));
    let bytes = import(text.as_bytes(), None)?.encode()?;
    let a = Asset::read(&bytes)?;
    println!(
        "{n} materials bake and read fine; layers {:?}",
        a.images
            .iter()
            .flatten()
            .map(|i| i.header.layers)
            .collect::<Vec<_>>()
    );
    Ok(())
}

/// B-6: one odd primitive rejects the whole file.
#[test]
fn valid_files_rejected() -> Result<()> {
    let mut d = Doc::default();
    let p = d.positions(&QUAD);
    let line = d.json(&format!(
        r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":{p}}},"mode":5}},{{"attributes":{{"POSITION":{p}}},"mode":1}}]}}],"nodes":[{{"mesh":0}}]"#
    ));
    println!(
        "mesh + line list: {:?}",
        import(line.as_bytes(), None)
            .err()
            .map(|e| format!("{e:#}"))
    );
    let quat = d.json(&format!(
        r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":{p}}},"mode":5}}]}}],"nodes":[{{"mesh":0,"rotation":[0,0.7072,0,0.7072]}}]"#
    ));
    let q = import(quat.as_bytes(), None)?.encode();
    println!(
        "rotation rounded to 4 digits (0.7072): {:?}",
        q.err().map(|e| format!("{e:#}"))
    );
    let hidden = d.json(&format!(
        r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":{p}}},"mode":5}}]}}],"nodes":[{{"mesh":0,"matrix":[0,0,0,0,0,0,0,0,0,0,0,0,1,2,3,1]}}]"#
    ));
    let h = import(hidden.as_bytes(), None)?.encode();
    println!(
        "zero-scale matrix (hidden node): {:?}",
        h.err().map(|e| format!("{e:#}"))
    );
    Ok(())
}

/// B-7: a 600-byte file with a sparse accessor and no base view allocates count * 12 B.
#[test]
fn sparse_count_bomb() -> Result<()> {
    let mut d = Doc::default();
    let idx = d.view(&[1, 0]);
    let val = d.view(bytemuck::cast_slice(&[[2f32, 0., 0.]]));
    let count = 60_000_000;
    d.accessors.push(format!(
        r#"{{"componentType":5126,"type":"VEC3","count":{count},"min":[0,0,0],"max":[2,1,0],"sparse":{{"count":1,"indices":{{"bufferView":{idx},"componentType":5123}},"values":{{"bufferView":{val}}}}}}}"#
    ));
    let text =
        d.json(r#""meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],"nodes":[{"mesh":0}]"#);
    let before = rss_peak()?;
    let t = std::time::Instant::now();
    let r = import(text.as_bytes(), None).map(|b| b.geometries[0].vertices().len());
    println!(
        "{} B file, count {count}: {:?}, peak RSS {} -> {} MiB, {:?}",
        text.len(),
        r.map_err(|e| format!("{e:#}")),
        before,
        rss_peak()?,
        t.elapsed()
    );
    Ok(())
}
pub fn rss_peak() -> Result<u64> {
    let s = std::fs::read_to_string("/proc/self/status")?;
    let line = s
        .lines()
        .find(|l| l.starts_with("VmHWM"))
        .context("VmHWM")?;
    Ok(line
        .split_whitespace()
        .nth(1)
        .context("value")?
        .parse::<u64>()?
        / 1024)
}
