//! Audit mutation fuzzer for KTX2 + Zstandard.
//! ulimit -v 16000000; cargo test --release -j 6 -p vela-texture --features rgba8,bc7,zstd --test audit_ktx -- --nocapture
#![cfg(all(feature = "zstd", feature = "rgba8", feature = "bc7"))]
use std::{
    alloc::{GlobalAlloc, Layout, System},
    collections::BTreeMap,
    error::Error,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
};
use vela_texture::{
    Ktx2,
    container::ktx2::{Format, Header, Index, LevelIndex, SupercompressionScheme, dfd},
};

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
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Relaxed);
        // SAFETY: forwarded.
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
pub static METER: Meter = Meter;

pub fn file(format: Format, side: u32, layers: u32, zstd: bool) -> Result<Vec<u8>, Box<dyn Error>> {
    let (basic, type_size) = dfd::Basic::from_format(format).map_err(|e| format!("{e:?}"))?;
    let block = dfd::Block::Basic(basic);
    let length = 4 + block.serialized_length();
    let mips = side.ilog2() + 1;
    let start = 80 + 24 * mips as usize;
    let mut payloads = Vec::with_capacity(mips as usize);
    for m in 0..mips {
        let s = (side >> m).max(1);
        let n = if format == Format::BC7_SRGB_BLOCK {
            (s.div_ceil(4) * s.div_ceil(4) * 16) as usize
        } else {
            (s * s * 4) as usize
        } * layers as usize;
        let raw: Vec<u8> = (0..n).map(|i| (i / 3 * 7) as u8).collect();
        let stored = if zstd {
            ruzstd::encoding::compress_to_vec(
                raw.as_slice(),
                ruzstd::encoding::CompressionLevel::Fastest,
            )
        } else {
            raw.clone()
        };
        payloads.push((n, stored));
    }
    let header = Header {
        format: Some(format),
        type_size,
        pixel_width: side,
        pixel_height: side,
        pixel_depth: 0,
        layer_count: layers,
        face_count: 1,
        level_count: mips,
        supercompression_scheme: zstd.then_some(SupercompressionScheme::Zstandard),
        index: Index {
            dfd_byte_offset: start as u32,
            dfd_byte_length: length as u32,
            kvd_byte_offset: 0,
            kvd_byte_length: 0,
            sgd_byte_offset: 0,
            sgd_byte_length: 0,
        },
    };
    let mut out = vec![0; start + length];
    out[..80].copy_from_slice(&header.as_bytes());
    out[start..start + 4].copy_from_slice(&(length as u32).to_le_bytes());
    block.to_bytes(&mut out[start + 4..start + length]);
    for (m, (n, data)) in payloads.iter().enumerate() {
        out.resize(out.len().next_multiple_of(16), 0);
        let level = LevelIndex {
            byte_offset: out.len() as u64,
            byte_length: data.len() as u64,
            uncompressed_byte_length: *n as u64,
        };
        out[80 + 24 * m..104 + 24 * m].copy_from_slice(&level.as_bytes());
        out.extend_from_slice(data);
    }
    Ok(out)
}

#[test]
fn mutations() -> Result<(), Box<dyn Error>> {
    static PLACE: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());
    std::panic::set_hook(Box::new(|i| {
        if let (Ok(mut p), Some(l)) = (PLACE.lock(), i.location()) {
            *p = format!(
                "{}:{}",
                l.file().rsplit('/').take(3).collect::<Vec<_>>().join("<"),
                l.line()
            );
        }
    }));
    let mut first: Option<(usize, String)> = None;
    let mut seed = 0x1234_5678_9abc_def1u64;
    let mut rnd = move |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 9) as usize % n.max(1)
    };
    for (format, zstd) in [
        (Format::R8G8B8A8_SRGB, false),
        (Format::R8G8B8A8_SRGB, true),
        (Format::BC7_SRGB_BLOCK, true),
    ] {
        let base = file(format, 32, 2, zstd)?;
        let mut levels = 0;
        Ktx2::parse(&base)?.visit(1 << 20, |_, d| levels += d.len())?;
        let mut tally: BTreeMap<String, u64> = BTreeMap::new();
        let mut worst = 0;
        let cases = 300_000;
        for _ in 0..cases {
            let mut b = base.clone();
            for _ in 0..1 + rnd(3) {
                let i = rnd(b.len().max(1));
                match rnd(5) {
                    0 => b.truncate(i),
                    1 | 2 if b.len() > 4 => {
                        let front = if rnd(2) == 0 { 240 } else { usize::MAX };
                        let w = rnd(b.len().min(front) / 4) * 4;
                        let v = [
                            0,
                            1,
                            2,
                            4,
                            31,
                            255,
                            0x7fff_ffff,
                            u32::MAX,
                            u32::MAX - 15,
                            0x1_0000,
                        ][rnd(10)];
                        b[w..w + 4].copy_from_slice(&v.to_le_bytes());
                    }
                    _ if i < b.len() => b[i] ^= 1 << rnd(8),
                    _ => (),
                }
            }
            let live = LIVE.load(Relaxed);
            PEAK.store(live, Relaxed);
            let r = catch_unwind(AssertUnwindSafe(|| {
                Ktx2::parse(&b)
                    .and_then(|k| k.visit(1 << 20, |info, d| assert_eq!(info.bytes, d.len())))
            }));
            worst = worst.max(PEAK.load(Relaxed).saturating_sub(live));
            if r.is_err() && first.is_none() {
                let diff: Vec<_> = (0..b.len().min(base.len()))
                    .filter(|&i| b[i] != base[i])
                    .map(|i| (i, b[i]))
                    .collect();
                first = Some((b.len(), format!("{diff:?} at {:?}", PLACE.lock())));
            }
            let key = match r {
                Err(e) => format!(
                    "PANIC {:?}",
                    e.downcast_ref::<String>()
                        .cloned()
                        .or_else(|| e.downcast_ref::<&str>().map(|s| (*s).into()))
                ),
                Ok(Ok(())) => "decoded".into(),
                Ok(Err(e)) => format!("{e:?}")
                    .split(['(', ' ', '{'])
                    .next()
                    .unwrap_or_default()
                    .into(),
            };
            *tally.entry(key).or_default() += 1;
        }
        println!(
            "{format:?} zstd {zstd}: {cases} cases, {} B file, {levels} B decoded, peak allocation {worst} B (budget 1 MiB)",
            base.len()
        );
        println!("  first panic: {first:?}");
        for (k, v) in tally {
            println!("  {v:>7} {k}");
        }
    }
    Ok(())
}
