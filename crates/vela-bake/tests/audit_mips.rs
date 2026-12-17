//! Audit PoCs on baked mip chains, decoded with an independent BC7/BC5 decoder.
//! cargo test --release -j 6 -p vela-bake --all-features --test audit_mips -- --nocapture --test-threads 1
#![cfg(feature = "png")]
use anyhow::{Context, Result};
use image::{Rgba, RgbaImage};
use vela::asset::Slot;
use vela_bake::{TextureData, maps::compress};

/// RGBA8 texels of one mip of layer 0.
pub fn decode(t: &TextureData, mip: u32) -> Result<(usize, usize, Vec<[u8; 4]>)> {
    let h = t.header;
    let skip: usize = (0..mip).filter_map(|m| h.level_bytes(m)).sum();
    let (w, t2) = (
        (h.width >> mip).max(1) as usize,
        (h.height >> mip).max(1) as usize,
    );
    let cols = w.div_ceil(4);
    let len = h.level_bytes(mip).context("level")? / h.layers as usize;
    let mut out = vec![[0; 4]; w * t2];
    for (i, block) in t.bytes[skip..skip + len].chunks(16).enumerate() {
        let mut px = [0u8; 64];
        if h.slot & 255 == Slot::Normal as u32 {
            let mut rg = [0u8; 32];
            bcdec_rs::bc5(block, &mut rg, 8, false);
            for (d, s) in px.chunks_mut(4).zip(rg.chunks(2)) {
                d[..2].copy_from_slice(s);
            }
        } else {
            bcdec_rs::bc7(block, &mut px, 16);
        }
        for (k, p) in px.as_chunks::<4>().0.iter().enumerate() {
            let (x, y) = (i % cols * 4 + k % 4, i / cols * 4 + k / 4);
            if x < w && y < t2 {
                out[y * w + x] = *p;
            }
        }
    }
    Ok((w, t2, out))
}
pub fn linear(b: u8) -> f64 {
    let x = f64::from(b) / 255.;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

pub fn leaf(kind: usize, x: u32, y: u32) -> bool {
    match kind {
        // Thin vertical blades, 3 of 16 texels.
        0 => (x + (y / 24) * 5) % 16 < 3,
        // Needles: 2 texel diagonal lines.
        1 => (x + y * 2) % 13 < 2,
        // Leaves: discs on a jittered grid.
        _ => {
            let (cx, cy) = (x / 32, y / 32);
            let h = (cx * 7919 + cy * 104_729).wrapping_mul(2_654_435_761) >> 20;
            let (dx, dy) = (
                (x % 32) as f32 - 10. - (h % 12) as f32,
                (y % 32) as f32 - 10. - (h / 12 % 12) as f32,
            );
            dx * dx + dy * dy * 1.8 < 90.
        }
    }
}

/// M-1 and M-2: cut-out textures lose coverage and darken down the chain.
#[test]
fn cutout_coverage_and_fringe() -> Result<()> {
    for (kind, name) in ["blades", "needles", "leaves"].into_iter().enumerate() {
        let src = RgbaImage::from_fn(512, 512, |x, y| {
            // Transparent texels are black, as most painters export them.
            Rgba(if leaf(kind, x, y) {
                [60, 160, 40, 255]
            } else {
                [0, 0, 0, 0]
            })
        });
        let t = compress(Slot::Base, &[src])?;
        let mut coverage = Vec::with_capacity(8);
        let mut green = Vec::with_capacity(8);
        for mip in 0..8 {
            let (_, _, px) = decode(&t, mip)?;
            let kept: Vec<_> = px.iter().filter(|p| p[3] >= 128).collect();
            coverage.push(format!("{:.3}", kept.len() as f64 / px.len() as f64));
            let mean = kept.iter().map(|p| linear(p[1])).sum::<f64>() / kept.len().max(1) as f64;
            green.push(format!("{:.2}", mean / linear(160)));
        }
        println!(
            "{name}: coverage at cutoff 0.5 by mip {}",
            coverage.join(" ")
        );
        println!(
            "{name}: linear green of kept texels / source  {}",
            green.join(" ")
        );
    }
    Ok(())
}

/// Checks that should hold: linear-light averaging, unit normals, odd sizes.
#[test]
fn srgb_average_normals_and_sizes() -> Result<()> {
    let checker = RgbaImage::from_fn(64, 64, |x, y| {
        let v = if (x + y) % 2 == 0 { 255 } else { 0 };
        Rgba([v, v, v, 255])
    });
    let t = compress(Slot::Base, std::slice::from_ref(&checker))?;
    for mip in 1..6 {
        let (_, _, px) = decode(&t, mip)?;
        let mid = px[px.len() / 2][0];
        println!("checker mip {mip}: {mid} (linear-light answer 188, naive sRGB 128)");
        assert!(mid.abs_diff(188) <= 3);
    }
    let orm = compress(Slot::Orm, &[checker])?;
    let mid = decode(&orm, 2)?.2[5][1];
    println!("same checker as ORM: {mid} (linear data, 128)");
    assert!(mid.abs_diff(128) <= 2);
    let bumps = RgbaImage::from_fn(64, 64, |x, _| {
        Rgba(if x % 2 == 0 {
            [218, 128, 218, 255]
        } else {
            [38, 128, 218, 255]
        })
    });
    let n = compress(Slot::Normal, &[bumps])?;
    for mip in [0, 1, 3] {
        let p = decode(&n, mip)?.2[0];
        println!("+-45 degree bumps mip {mip}: xy {:?}", &p[..2]);
    }
    for (w, h) in [(1, 1), (5, 3), (3, 257), (1, 64), (100, 60), (4, 4)] {
        let img = RgbaImage::from_fn(w, h, |x, y| {
            Rgba([(x * 255 / w) as u8, (y * 255 / h) as u8, 7, 255])
        });
        let t = compress(Slot::Base, &[img])?;
        let last = decode(&t, t.header.mip_count() - 1)?;
        println!(
            "{w}x{h} -> {}x{}, {} mips, last {:?}",
            t.header.width,
            t.header.height,
            t.header.mip_count(),
            last.2
        );
    }
    Ok(())
}

/// M-3: tiling textures get a seam, because the filter clamps at the border.
#[test]
fn repeat_border_is_clamped() -> Result<()> {
    // One period of a smooth ramp-free pattern, offset so the border is steep.
    let f = |x: u32| ((f64::from(x) + 0.5) / 256. * std::f64::consts::TAU).sin() * 0.5 + 0.5;
    let src = RgbaImage::from_fn(256, 256, |x, _| {
        Rgba([(f(x) * 255.).round() as u8, 0, 0, 255])
    });
    let t = compress(Slot::Orm, std::slice::from_ref(&src))?;
    let rolled = RgbaImage::from_fn(256, 256, |x, y| *src.get_pixel((x + 128) % 256, y));
    let r = compress(Slot::Orm, &[rolled])?;
    for mip in 1..7 {
        let (w, _, a) = decode(&t, mip)?;
        let (_, _, b) = decode(&r, mip)?;
        // A wrap-aware filter commutes with a shift by half the width.
        let edge = a[0][0]
            .abs_diff(b[w / 2][0])
            .max(a[w - 1][0].abs_diff(b[w / 2 - 1][0]));
        let inner = (w / 4..w / 4 + 1)
            .map(|x| a[x][0].abs_diff(b[(x + w / 2) % w][0]))
            .max();
        println!("mip {mip}: border error {edge}/255, interior {inner:?}");
    }
    Ok(())
}

/// Waste: every layer of an array is stored at the largest extent.
#[test]
fn layers_share_the_largest_extent() -> Result<()> {
    let sizes = [1024u32, 256, 256, 256, 256, 256, 256, 256];
    let layers: Vec<_> = sizes.iter().map(|&s| RgbaImage::new(s, s)).collect();
    let one = compress(Slot::Base, &layers)?.bytes.len();
    let ideal: usize = layers
        .iter()
        .map(|l| compress(Slot::Base, std::slice::from_ref(l)).map(|t| t.bytes.len()))
        .sum::<Result<usize>>()?;
    println!(
        "1x1024 + 7x256: one array {one} B, per-layer sizes {ideal} B, x{:.1}",
        one as f64 / ideal as f64
    );
    Ok(())
}
