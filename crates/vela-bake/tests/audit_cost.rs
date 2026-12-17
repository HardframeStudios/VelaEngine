//! Audit measurements: baker encode time and what a loaded asset keeps alive.
//! cargo test --release -j 6 -p vela-bake --all-features --test audit_cost -- --nocapture --test-threads 1
#![cfg(all(feature = "png", feature = "async-asset"))]
use anyhow::{Context, Result};
use image::{Rgba, RgbaImage};
use std::time::Instant;
use texture_compressor::{Effort, Format, ImageView, Settings, encode_into, encode_into_parallel};
use vela::{asset::*, prelude::*};
use vela_bake::{Bake, maps::compress};

pub fn noise(side: u32) -> RgbaImage {
    RgbaImage::from_fn(side, side, |x, y| {
        let h = (x / 3 * 7919 + y / 5 * 104_729).wrapping_mul(2_654_435_761);
        Rgba([
            (h >> 24) as u8 / 2 + 60,
            (x / 9) as u8,
            (h >> 16) as u8,
            255,
        ])
    })
}

/// C-1: BC7 rows are independent, but the baker encodes them on one thread.
#[test]
fn encoder_uses_one_thread() -> Result<()> {
    let side = 1024;
    let img = noise(side);
    let t = Instant::now();
    let _ = compress(Slot::Base, std::slice::from_ref(&img))?;
    let whole = t.elapsed();
    let settings = Settings::new(Format::Bc7, Effort::Fast);
    let view = ImageView::rgba8(img.as_raw(), side, side, side as usize * 4)?;
    let mut a = vec![0; (side * side) as usize];
    let mut b = a.clone();
    let mut times = [Vec::with_capacity(31), Vec::with_capacity(31)];
    for _ in 0..31 {
        let t = Instant::now();
        encode_into(view, &settings, &mut a)?;
        times[0].push(t.elapsed().as_secs_f64() * 1e3);
        let t = Instant::now();
        encode_into_parallel(view, &settings, &mut b)?;
        times[1].push(t.elapsed().as_secs_f64() * 1e3);
        assert!(a == b);
    }
    for (name, v) in ["serial", "parallel"].into_iter().zip(&mut times) {
        v.sort_by(f64::total_cmp);
        println!(
            "BC7 {side}x{side} {name}: p10 {:.1} p50 {:.1} p90 {:.1} ms",
            v[3], v[15], v[27]
        );
    }
    println!("compress() for the same map with mips: {whole:?}; outputs identical");
    Ok(())
}

pub fn rss() -> Result<i64> {
    let s = std::fs::read_to_string("/proc/self/status")?;
    let line = s
        .lines()
        .find(|l| l.starts_with("VmRSS"))
        .context("VmRSS")?;
    Ok(line
        .split_whitespace()
        .nth(1)
        .context("value")?
        .parse::<i64>()?
        / 1024)
}

/// C-2: one small texture keeps the bytes of the whole file in memory.
#[test]
fn images_pin_the_whole_file() -> Result<()> {
    let mut bake = Bake {
        materials: vec![Surface::default()],
        geometries: vec![Geometry::sphere_geometry(1., 1400, 700)?],
        ..Bake::default()
    };
    for textured in [false, true] {
        if textured {
            bake.textures[0] = Some(compress(Slot::Base, &[RgbaImage::new(4, 4)])?);
        }
        let file = bake.encode()?;
        let size = file.len() / (1 << 20);
        let cache = cache::ResourceCache::default();
        let before = rss()?;
        let asset = cache.decode(file.clone())?;
        let held = asset
            .images
            .iter()
            .flatten()
            .map(|i| i.file.len())
            .max()
            .unwrap_or(0);
        println!(
            "file {size} MiB, texture payload {} B: image holds {held} B, RSS +{} MiB",
            asset
                .images
                .iter()
                .flatten()
                .flat_map(|i| &i.levels)
                .map(|r| r.len())
                .sum::<usize>(),
            rss()? - before
        );
    }
    Ok(())
}

/// V-1: every version problem gives the same message as a file that is not VELA.
#[test]
fn version_errors() -> Result<()> {
    let good = Bake::default().encode()?;
    for (name, at, value) in [
        ("version 4 (future)", 4, 4u32),
        ("version 0", 4, 0),
        ("not a VELA file", 0, 0x46546c67),
    ] {
        let mut b = good.clone();
        b[at..at + 4].copy_from_slice(&value.to_le_bytes());
        println!("{name}: {:?}", Asset::read(&b).err().map(|e| e.to_string()));
    }
    Ok(())
}

/// Two bakes of one source must be byte-identical.
#[test]
fn deterministic() -> Result<()> {
    let make = || -> Result<Vec<u8>> {
        Bake {
            geometries: vec![
                Geometry::sphere_geometry(1., 200, 100)?,
                Geometry::box_geometry(1., 2., 3.)?,
            ],
            textures: {
                let mut t: [Option<vela_bake::TextureData>; IMAGE_SLOTS] =
                    [const { None }; IMAGE_SLOTS];
                t[0] = Some(compress(Slot::Base, &[noise(64)])?);
                t
            },
            ..Bake::default()
        }
        .encode()
    };
    assert!(make()? == make()?);
    println!("identical");
    Ok(())
}
