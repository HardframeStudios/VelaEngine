//! Audit mutation fuzzer for every parser a baked or source file reaches.
//! ulimit -v 16000000; cargo test --release -j 6 -p vela-bake --all-features --test audit_fuzz -- --nocapture --test-threads 1
#![cfg(all(
    feature = "gltf",
    feature = "obj",
    feature = "hdr",
    feature = "async-asset"
))]
use anyhow::{Context, Result};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    collections::BTreeMap,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
};
use vela::{asset::*, prelude::*};
use vela_bake::Bake;

pub struct Meter;
pub static LIVE: AtomicUsize = AtomicUsize::new(0);
pub static PEAK: AtomicUsize = AtomicUsize::new(0);
// SAFETY: every call is forwarded unchanged to the system allocator.
unsafe impl GlobalAlloc for Meter {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        PEAK.fetch_max(LIVE.fetch_add(l.size(), Relaxed) + l.size(), Relaxed);
        // SAFETY: forwarded.
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        PEAK.fetch_max(LIVE.fetch_add(l.size(), Relaxed) + l.size(), Relaxed);
        // SAFETY: forwarded.
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Relaxed);
        // SAFETY: forwarded.
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
pub static METER: Meter = Meter;

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() >> 8) as usize % n.max(1)
    }
}
pub const WORDS: [u32; 18] = [
    0,
    1,
    2,
    3,
    4,
    5,
    127,
    128,
    255,
    256,
    511,
    512,
    0x7fff_ffff,
    0x8000_0000,
    u32::MAX,
    u32::MAX - 3,
    0x7fc0_0000,
    0x7f7f_ffff,
];

pub fn mutate(rng: &mut Rng, base: &[u8], out: &mut Vec<u8>) {
    out.clear();
    out.extend_from_slice(base);
    for _ in 0..1 + rng.below(3) {
        if out.len() < 8 {
            return;
        }
        let i = rng.below(out.len());
        let word = rng.below(out.len() / 4) * 4;
        match rng.below(8) {
            0 => out[i] ^= 1 << rng.below(8),
            1 => out[i] = rng.next() as u8,
            2 | 3 => {
                out[word..word + 4].copy_from_slice(&WORDS[rng.below(WORDS.len())].to_le_bytes())
            }
            4 => {
                let mut v = [0; 4];
                v.copy_from_slice(&out[word..word + 4]);
                let d = [1u32, u32::MAX, 4, 16, 0x100][rng.below(5)];
                out[word..word + 4]
                    .copy_from_slice(&u32::from_le_bytes(v).wrapping_add(d).to_le_bytes());
            }
            5 => out.truncate(i),
            6 => {
                let n = rng.below(64).min(out.len() - i);
                let from = rng.below(out.len() - n);
                out.copy_within(from..from + n, i);
            }
            _ => {
                // Headers live at the front: hit them more often.
                let w = rng.below(24.min(out.len() / 4)) * 4;
                out[w..w + 4].copy_from_slice(&WORDS[rng.below(WORDS.len())].to_le_bytes());
            }
        }
    }
}

pub fn png(side: u32, px: impl Fn(u32, u32) -> [u8; 4]) -> Result<Vec<u8>> {
    let img = image::RgbaImage::from_fn(side, side, |x, y| image::Rgba(px(x, y)));
    let mut out = std::io::Cursor::new(Vec::with_capacity(1024));
    img.write_to(&mut out, image::ImageFormat::Png)?;
    Ok(out.into_inner())
}

pub fn native() -> Result<Vec<u8>> {
    let mesh = Geometry::sphere_geometry(1., 12, 6)?;
    let layer =
        image::RgbaImage::from_fn(8, 8, |x, y| image::Rgba([x as u8 * 9, y as u8 * 7, 3, 255]));
    let mut bake = Bake {
        materials: vec![
            Surface::default(),
            Surface {
                maps: [1, 0, 0, 0],
                ..Surface::default()
            },
        ],
        geometries: vec![mesh],
        nodes: vec![
            (Node::default(), "root".into()),
            (
                Node {
                    parent: 1,
                    geometry: 1,
                    material: 2,
                    ..Node::default()
                },
                "ball".into(),
            ),
        ],
        ..Bake::default()
    };
    bake.textures[0] = Some(vela_bake::maps::compress(Slot::Base, &[layer])?);
    bake.textures[4] = Some(vela_bake::environment::compress(
        &[[4., 1., 0.5]],
        [1, 1],
        4,
        4,
    )?);
    bake.encode()
}

pub fn quiet<T>(f: impl FnOnce() -> T) -> std::result::Result<T, String> {
    catch_unwind(AssertUnwindSafe(f)).map_err(|e| {
        e.downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| (*s).into()))
            .unwrap_or_default()
    })
}
pub static WHERE: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());
pub fn hook() {
    std::panic::set_hook(Box::new(|i| {
        if let (Ok(mut w), Some(l)) = (WHERE.lock(), i.location()) {
            *w = format!(
                "{}:{}",
                l.file().rsplit('/').take(3).collect::<Vec<_>>().join("<"),
                l.line()
            );
        }
    }));
}
pub fn place() -> String {
    WHERE.lock().map(|w| w.clone()).unwrap_or_default()
}

/// Every reference a renderer later follows must be in range.
pub fn check(a: &Asset<'_>) -> Vec<&'static str> {
    let mut odd = Vec::with_capacity(4);
    for g in &a.geometries {
        let n = g.vertices().len() as u32;
        if g.indices().iter().any(|&i| i >= n) {
            odd.push("UNSAFE index >= vertices");
        }
        let Some(c) = g.clusters() else { continue };
        let b = g.bounds();
        let slack = Vec3::splat(1e-3) + b.half_size * 1e-3;
        if g.vertices().iter().any(|v| {
            (Vec3::from(v.position) - b.center)
                .abs()
                .cmpgt(b.half_size + slack)
                .any()
        }) {
            odd.push("vertex outside mesh bounds");
        }
        for d in &c.gpu_clusters {
            let verts = &c.local_verts[d.vert_offset as usize..][..d.vert_count as usize];
            let (center, half) = (Vec3::from(d.center), Vec3::from(d.half));
            if verts.iter().any(|&i| {
                let p = Vec3::from(g.vertices()[i as usize].position);
                (p - center).abs().cmpgt(half + slack).any()
                    || (p - center).length() > d.radius * 1.001 + 1e-3
            }) {
                odd.push("vertex outside cluster bounds");
            }
        }
    }
    if a.materials.iter().any(|s| {
        s.roughness < 0.
            || s.roughness > 1.
            || s.metallic < 0.
            || s.metallic > 1.
            || s.base.iter().any(|c| *c < 0.)
    }) {
        odd.push("material factor outside 0..1");
    }
    if a.nodes.iter().any(|(n, _)| n.scale.contains(&0.)) {
        odd.push("zero scale");
    }
    odd.sort_unstable();
    odd.dedup();
    odd
}

#[test]
fn native_container() -> Result<()> {
    hook();
    let base = native()?;
    assert!(check(&Asset::read(&base)?).is_empty());
    let path = std::path::PathBuf::from(format!("/dev/shm/vela-audit-{}.vela", std::process::id()));
    let mut rng = Rng(7);
    let mut bytes = Vec::with_capacity(base.len());
    let mut tally: BTreeMap<String, u64> = BTreeMap::new();
    let mut worst = 0f64;
    let cases = 600_000;
    for case in 0..cases {
        mutate(&mut rng, &base, &mut bytes);
        let live = LIVE.load(Relaxed);
        PEAK.store(live, Relaxed);
        let key = match quiet(|| {
            Asset::read(&bytes).map(|a| {
                let odd = check(&a);
                let mut scene = Scene::new();
                let ok = a.instantiate(&mut scene).is_ok();
                scene.update_world();
                (odd, ok)
            })
        }) {
            Err(e) => format!("PANIC {} {e}", place()),
            Ok(Err(e)) => format!("rejected {e:?}"),
            Ok(Ok((odd, ok))) if odd.is_empty() => format!("accepted (instantiated {ok})"),
            Ok(Ok((odd, _))) => format!("accepted with {odd:?}"),
        };
        let used = PEAK.load(Relaxed).saturating_sub(live) as f64 / bytes.len().max(1) as f64;
        worst = worst.max(used);
        *tally.entry(key).or_default() += 1;
        if case % 8 == 0 {
            std::fs::write(&path, &bytes)?;
            let whole = quiet(|| Asset::read(&bytes).is_ok());
            let index = quiet(|| ranges::Source::index(&path, 1 << 20).is_ok());
            if whole != index {
                *tally
                    .entry(format!("DIFFER read {whole:?} index {index:?} {}", place()))
                    .or_default() += 1;
            }
            let cache = cache::ResourceCache::default();
            if let Err(e) = quiet(|| cache.decode(bytes.clone()).is_ok()) {
                *tally
                    .entry(format!("PANIC decode {} {e}", place()))
                    .or_default() += 1;
            }
        }
    }
    std::fs::remove_file(path)?;
    println!(
        "VELA: {cases} cases, base {} B, peak allocation {worst:.1}x file",
        base.len()
    );
    for (k, v) in tally {
        println!("  {v:>7} {k}");
    }
    Ok(())
}

pub fn gltf_source() -> Result<(String, Vec<u8>)> {
    let picture = png(8, |x, y| [x as u8 * 30, y as u8 * 30, 99, 255])?;
    let mut bin = Vec::with_capacity(512);
    bin.extend_from_slice(bytemuck::cast_slice(&[
        0f32, 0., 0., 1., 0., 0., 0., 1., 0., 1., 1., 0., // positions 0..48
        0., 0., 1., 0., 0., 1., 1., 1., // uvs 48..80
        0., 0., 1., 0., 0., 1., 0., 0., 1., 0., 0., 1., // normals 80..128
    ]));
    bin.extend_from_slice(bytemuck::cast_slice(&[0u16, 1, 2, 2, 1, 3])); // 128..140
    bin.extend_from_slice(bytemuck::cast_slice(&[1u16, 0])); // sparse index 140..144
    bin.extend_from_slice(bytemuck::cast_slice(&[2f32, 0., 0.])); // sparse value 144..156
    let at = bin.len();
    bin.extend_from_slice(&picture);
    bin.resize(bin.len().next_multiple_of(4), 0);
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"children":[1],"translation":[1,2,3]}},{{"mesh":0,"rotation":[0,0,0,1],"scale":[1,1,1]}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"TEXCOORD_0":1,"NORMAL":2}},"indices":3,"material":0,"mode":4}},{{"attributes":{{"POSITION":4,"TEXCOORD_0":1}},"indices":3,"mode":5}}]}}],"materials":[{{"pbrMetallicRoughness":{{"baseColorTexture":{{"index":0,"texCoord":0}},"metallicFactor":0.5}},"alphaMode":"MASK","alphaCutoff":0.5}}],"textures":[{{"source":0,"sampler":0}}],"samplers":[{{"wrapS":33071,"wrapT":33648}}],"images":[{{"bufferView":5,"mimeType":"image/png"}}],"accessors":[{{"bufferView":0,"componentType":5126,"type":"VEC3","count":4,"min":[0,0,0],"max":[1,1,0]}},{{"bufferView":1,"componentType":5126,"type":"VEC2","count":4}},{{"bufferView":2,"componentType":5126,"type":"VEC3","count":4}},{{"bufferView":3,"componentType":5123,"type":"SCALAR","count":6}},{{"bufferView":0,"componentType":5126,"type":"VEC3","count":4,"min":[0,0,0],"max":[2,1,0],"sparse":{{"count":1,"indices":{{"bufferView":4,"componentType":5123}},"values":{{"bufferView":6}}}}}}],"bufferViews":[{{"buffer":0,"byteLength":48}},{{"buffer":0,"byteOffset":48,"byteLength":32}},{{"buffer":0,"byteOffset":80,"byteLength":48}},{{"buffer":0,"byteOffset":128,"byteLength":12}},{{"buffer":0,"byteOffset":140,"byteLength":4}},{{"buffer":0,"byteOffset":{at},"byteLength":{}}},{{"buffer":0,"byteOffset":144,"byteLength":12}}],"buffers":[{{"byteLength":{}}}]}}"#,
        picture.len(),
        bin.len()
    );
    Ok((json, bin))
}
pub fn glb(json: &str, bin: &[u8]) -> Vec<u8> {
    let mut text = json.as_bytes().to_vec();
    text.resize(text.len().next_multiple_of(4), b' ');
    let size = 28 + text.len() + bin.len();
    let mut out = Vec::with_capacity(size);
    for w in [0x46546c67u32, 2, size as u32, text.len() as u32, 0x4e4f534a] {
        out.extend(w.to_le_bytes());
    }
    out.extend(text);
    out.extend((bin.len() as u32).to_le_bytes());
    out.extend(0x004e4942u32.to_le_bytes());
    out.extend_from_slice(bin);
    out
}

/// Replace one number (or enum word) of the JSON; keep it parseable.
pub fn mutate_json(rng: &mut Rng, json: &str) -> String {
    let bytes = json.as_bytes();
    let mut spans = Vec::with_capacity(256);
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() && matches!(bytes[i - 1], b':' | b'[' | b',') {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                i += 1;
            }
            spans.push(start..i);
        }
        i += 1;
    }
    let span = spans[rng.below(spans.len())].clone();
    let values = [
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "255",
        "65535",
        "5120",
        "5121",
        "5122",
        "5123",
        "5125",
        "5126",
        "1000000",
        "4294967295",
        "18446744073709551615",
        "-1",
        "0.5",
        "1e38",
        "1e-38",
    ];
    format!(
        "{}{}{}",
        &json[..span.start],
        values[rng.below(values.len())],
        &json[span.end..]
    )
}

#[test]
fn gltf_and_glb() -> Result<()> {
    hook();
    let (json, bin) = gltf_source()?;
    let base = glb(&json, &bin);
    let first = vela_bake::gltf::import(&base, None)?;
    assert_eq!(
        first.encode()?,
        vela_bake::gltf::import(&base, None)?.encode()?
    );
    println!("glTF base bakes; two bakes byte-identical");
    let mut rng = Rng(11);
    let mut bytes = Vec::with_capacity(base.len());
    let mut tally: BTreeMap<String, (u64, String)> = BTreeMap::new();
    let mut worst = (0, String::new());
    let cases = 250_000;
    for case in 0..cases {
        let mut label = String::new();
        if case % 2 == 0 {
            let mut text = mutate_json(&mut rng, &json);
            if rng.below(2) == 0 {
                text = mutate_json(&mut rng, &text);
            }
            bytes = glb(&text, &bin);
            label = text;
        } else {
            mutate(&mut rng, &base, &mut bytes);
        }
        let live = LIVE.load(Relaxed);
        PEAK.store(live, Relaxed);
        let key = match quiet(|| vela_bake::gltf::import(&bytes, None).map(|b| b.encode())) {
            Err(e) => format!("PANIC {} {e}", place()),
            Ok(Err(_)) => "rejected by import".into(),
            Ok(Ok(Err(e))) => format!("import ok, encode failed: {e:#}"),
            Ok(Ok(Ok(_))) => "baked".into(),
        };
        let used = PEAK.load(Relaxed).saturating_sub(live);
        if used > worst.0 {
            worst = (used, label.clone());
        }
        let e = tally.entry(key).or_insert((0, label));
        e.0 += 1;
    }
    println!(
        "glTF: {cases} cases, base {} B, peak allocation {} B",
        base.len(),
        worst.0
    );
    for (k, (n, example)) in tally {
        let diff: String = example
            .split(',')
            .zip(json.split(','))
            .filter(|(a, b)| a != b)
            .map(|(a, _)| a)
            .take(3)
            .collect::<Vec<_>>()
            .join(" | ");
        println!("  {n:>7} {k}   e.g. {diff}");
    }
    Ok(())
}

#[test]
fn obj_text() -> Result<()> {
    hook();
    let base = b"o A\nv 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\nvt 0 0\nvt 1 0\nvn 0 0 1\nvn 0 0 0\nusemtl m\nf 1/1/1 2/2/1 3/1/2\nf 2//1 4//1 3//1\no B\nf -1 -2 -3\nf 1 2 4 3\ns 1\ng C\nf 1 2 3\n";
    Bake::obj(base).context("base")?.encode()?;
    let mut rng = Rng(5);
    let mut tally: BTreeMap<String, (u64, String)> = BTreeMap::new();
    let tokens: [&[u8]; 14] = [
        b"0",
        b"-9",
        b"99999999999",
        b"4294967295",
        b"nan",
        b"inf",
        b"1e39",
        b"/",
        b"//",
        b"\n",
        b" ",
        b"f 1 1 1\n",
        b"-1",
        b"18446744073709551615",
    ];
    let cases = 600_000;
    for _ in 0..cases {
        let mut text = base.to_vec();
        for _ in 0..1 + rng.below(4) {
            let i = rng.below(text.len());
            match rng.below(4) {
                0 => text[i] = rng.next() as u8,
                1 => {
                    let end = (i + rng.below(12)).min(text.len());
                    text.drain(i..end);
                }
                _ => {
                    let t = tokens[rng.below(tokens.len())];
                    let end = (i + rng.below(3)).min(text.len());
                    text.splice(i..end, t.iter().copied());
                }
            }
            if text.is_empty() {
                text.push(b'v');
            }
        }
        let shown = String::from_utf8_lossy(&text).replace('\n', ";");
        for (name, r) in [
            (
                "groups",
                quiet(|| Bake::obj(&text).map(|b| b.encode().map(|_| ()))),
            ),
            (
                "merged",
                quiet(|| {
                    vela::obj::decode(&text)
                        .map(|_| Ok(()))
                        .map_err(anyhow::Error::from)
                }),
            ),
        ] {
            let key = match r {
                Err(e) => format!("{name}: PANIC {} {e}", place()),
                Ok(Err(_)) => format!("{name}: rejected"),
                Ok(Ok(Err(e))) => format!("{name}: decoded, encode failed: {e:#}"),
                Ok(Ok(Ok(()))) => format!("{name}: ok"),
            };
            tally.entry(key).or_insert((0, shown.clone())).0 += 1;
        }
    }
    println!("OBJ: {cases} cases");
    for (k, (n, example)) in tally {
        println!(
            "  {n:>7} {k}   e.g. {}",
            example.chars().take(260).collect::<String>()
        );
    }
    Ok(())
}
