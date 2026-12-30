//! Audit checks that streamed bytes land where they belong, read back from the GPU,
//! plus large-world rebasing.
//! VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test --release -j 6 \
//!   --features streaming-demo --test audit_content -- --nocapture --test-threads 1
#![cfg(all(feature = "resource-streaming", feature = "texture-bc7"))]
use anyhow::{Context, Result};
use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};
use vela::{
    asset::{
        cache::{ResourceCache, SharedImage},
        instances::InstanceStream,
        ranges::Source,
        residency::{ResidencyManager, ResourceBudget},
        *,
    },
    gpu::{self, GeometryPool, wgpu as w},
    prelude::*,
};

pub struct Temp(pub PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
pub struct Rng(pub u64);
impl Rng {
    pub fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 5) % n
    }
}

pub fn read_buffer(
    device: &w::Device,
    queue: &w::Queue,
    size: u64,
    record: impl FnOnce(&mut w::CommandEncoder, &w::Buffer),
) -> Result<Vec<u8>> {
    let out = device.create_buffer(&w::BufferDescriptor {
        label: None,
        size,
        usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    record(&mut encoder, &out);
    queue.submit([encoder.finish()]);
    out.slice(..).map_async(w::MapMode::Read, |_| {});
    device.poll(w::PollType::wait_indefinitely())?;
    let data = out.slice(..).get_mapped_range()?.to_vec();
    Ok(data)
}

/// Compare every mip and layer of the resident texture with the source bytes.
pub fn verify(
    device: &w::Device,
    queue: &w::Queue,
    m: &ResidencyManager,
    s: &Arc<SharedImage>,
    truth: &[u8],
) -> Result<usize> {
    let Some(e) = m.entries.get(&Arc::as_ptr(s).addr()) else {
        return Ok(0);
    };
    let Some(active) = &e.active else {
        return Ok(0);
    };
    let layout = s.header.layout(active.tail.first)?;
    let mut bytes = 0;
    for mip in 0..layout.mip_count {
        let level = layout.level(mip)?;
        let pitch = level.bytes_per_row.next_multiple_of(256);
        let size = u64::from(pitch) * u64::from(level.rows_per_image) * u64::from(s.header.layers);
        let got = read_buffer(device, queue, size, |encoder, out| {
            encoder.copy_texture_to_buffer(
                w::TexelCopyTextureInfo {
                    mip_level: mip,
                    ..active.texture.texture.as_image_copy()
                },
                w::TexelCopyBufferInfo {
                    buffer: out,
                    layout: w::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(pitch),
                        rows_per_image: Some(level.rows_per_image),
                    },
                },
                level.physical,
            );
        })?;
        let want = &truth[s.levels[(active.tail.first + mip) as usize].clone()];
        for (row, expect) in got
            .chunks(pitch as usize)
            .zip(want.chunks(level.bytes_per_row as usize))
        {
            anyhow::ensure!(
                &row[..expect.len()] == expect,
                "mip {mip} of tail {} differs",
                active.tail.first
            );
            bytes += expect.len();
        }
    }
    Ok(bytes)
}

#[test]
fn streamed_texels_match_the_file() -> Result<()> {
    let adapter = pollster::block_on(w::Instance::default().request_adapter(&Default::default()))?;
    let (device, queue) = pollster::block_on(gpu::request_device(&adapter))?;
    let mut pool = GeometryPool::new(&device);
    let mut rng = Rng(77);
    let cache = ResourceCache::default();
    let mut sources = Vec::with_capacity(12);
    for i in 0..12u64 {
        let h = ImageHeader {
            slot: 0,
            width: [16, 64, 128, 256][i as usize % 4],
            height: [64, 64, 32, 256][i as usize % 4],
            layers: 1 + (i % 3) as u32,
        };
        let size: usize = (0..h.mip_count()).filter_map(|m| h.level_bytes(m)).sum();
        let mut file = Vec::with_capacity(40 + size);
        file.extend_from_slice(bytemuck::bytes_of(&Header {
            magic: MAGIC,
            version: VERSION,
            materials: 0,
            geometries: 0,
            nodes: 0,
            textures: 1,
        }));
        file.extend_from_slice(bytemuck::bytes_of(&h));
        // BC7 mode 6 blocks with random payload: any other mode could be rejected.
        while file.len() < 40 + size {
            let a = rng.below(u64::MAX >> 6) << 7 | 0x40;
            file.extend_from_slice(&a.to_le_bytes());
            file.extend_from_slice(&(rng.below(u64::MAX >> 6)).to_le_bytes());
        }
        let path = Temp(
            std::env::temp_dir().join(format!("vela-audit-tex-{}-{i}.vela", std::process::id())),
        );
        std::fs::write(&path.0, &file)?;
        let asset = if i % 2 == 0 {
            Source::index(&path.0, 4096)?
        } else {
            cache.decode(file.clone())?
        };
        let image = asset.images[0].clone().context("image")?;
        sources.push((image, file, path));
    }
    let (mut checked, mut frames) = (0, 0);
    for _ in 0..12 {
        let mut m = ResidencyManager::new(
            &device,
            &queue,
            ResourceBudget {
                texture_bytes: 20_000 + rng.below(400_000),
                upload_bytes_per_frame: 16 * (1 + rng.below(3000)),
                ..Default::default()
            },
        );
        m.pages.budget = 16 * (1 + rng.below(8000)) as usize;
        for frame in 0..150 {
            m.begin_frame(&mut pool);
            for (s, ..) in &sources {
                if rng.below(4) != 0 {
                    m.request(s, 1 << rng.below(10), rng.below(100) as u32);
                }
            }
            m.update(&mut pool)?;
            queue.submit([]);
            std::thread::sleep(Duration::from_micros(200));
            frames += 1;
            if frame % 10 == 9 {
                for (s, file, _) in &sources {
                    checked += verify(&device, &queue, &m, s, file)?;
                }
            }
        }
    }
    println!("{frames} frames, {checked} bytes read back, all equal to the files");
    Ok(())
}

#[test]
fn instance_slots_hold_their_page() -> Result<()> {
    let adapter = pollster::block_on(w::Instance::default().request_adapter(&Default::default()))?;
    let (device, queue) = pollster::block_on(gpu::request_device(&adapter))?;
    let mut pool = GeometryPool::new(&device);
    let (pages, page) = (64usize, 4096usize);
    let path =
        Temp(std::env::temp_dir().join(format!("vela-audit-inst-{}.bin", std::process::id())));
    let data: Vec<u8> = (0..pages * page).map(|i| (i / page) as u8 + 1).collect();
    std::fs::write(&path.0, &data)?;
    let source = Arc::new(Source {
        file: std::fs::File::open(&path.0)?,
        path: path.0.clone(),
        len: data.len() as u64,
    });
    let mut rng = Rng(5);
    let (mut seen, mut wrong, mut unrequested) = (0, 0, 0);
    for _ in 0..8 {
        let mut stream =
            InstanceStream::new(&device, source.clone(), page, 1 + rng.below(20) as u32)?;
        stream.buffer = device.create_buffer(&w::BufferDescriptor {
            label: Some("readable instances"),
            size: stream.buffer.size(),
            usage: stream.buffer.usage() | w::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut m = ResidencyManager::new(
            &device,
            &queue,
            ResourceBudget {
                upload_bytes_per_frame: 4 * (1 + rng.below(8000)),
                ..Default::default()
            },
        );
        m.pages.budget = 16 * (1 + rng.below(4000)) as usize;
        for _ in 0..200 {
            m.begin_frame(&mut pool);
            let mut asked = vec![false; pages];
            for _ in 0..rng.below(30) {
                let p = rng.below(pages as u64) as usize;
                asked[p] = true;
                stream.request(p * page, rng.below(1000) as u32)?;
            }
            m.stream_instances(&mut stream, u64::MAX)?;
            m.update(&mut pool)?;
            let got = read_buffer(&device, &queue, stream.buffer.size(), |e, out| {
                e.copy_buffer_to_buffer(&stream.buffer, 0, out, 0, stream.buffer.size());
            })?;
            for &slot in &stream.active {
                let bytes = &got[slot as usize * page..][..page];
                seen += 1;
                wrong += usize::from(bytes.iter().any(|b| *b != bytes[0]) || bytes[0] == 0);
                unrequested += usize::from(!asked[(bytes[0].max(1) - 1) as usize]);
            }
            std::thread::sleep(Duration::from_micros(200));
        }
    }
    println!(
        "{seen} active slots read back: {wrong} torn or empty, {unrequested} not requested this frame"
    );
    assert_eq!((wrong, unrequested), (0, 0));
    Ok(())
}

/// L-1: no hysteresis at an origin cell border; L-2: a parented WorldPos.
#[test]
fn rebase_border_and_children() -> Result<()> {
    let mut scene = Scene::new();
    for i in 0..100_000 {
        scene.spawn_at_world("rock", [f64::from(i), 0., 0.]);
    }
    scene.update_world();
    let (mut moved, mut times) = (0, Vec::with_capacity(60));
    for frame in 0..60 {
        // A camera hovering at the border of a 1024 m cell, +-10 cm.
        let x = 512. + if frame % 2 == 0 { 0.1 } else { -0.1 };
        let t = Instant::now();
        moved += usize::from(scene.rebase_origin([x, 0., 0.], 1024.));
        scene.update_world();
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(f64::total_cmp);
    println!(
        "+-10 cm at a cell border: {moved}/60 frames rebase 100000 nodes, p50 {:.2} ms, p90 {:.2} ms",
        times[30], times[54]
    );

    let mut scene = Scene::new();
    let parent = scene.add("ship").at(10., 0., 0.).id();
    let child = scene.child(parent, "lamp")?.id();
    scene.set_world_pos(child, [100., 0., 0.])?;
    scene.update_world();
    println!(
        "set_world_pos(child, x=100) under a parent at x=10: drawn at x={:?}, world_pos says {:?}",
        scene.world_matrix(child).map(|m| m.translation.x),
        scene.world_pos(child).map(|p| p[0])
    );
    Ok(())
}

/// Precision far from the origin with rebasing.
#[test]
fn precision_after_rebase() -> Result<()> {
    let mut worst = 0f64;
    let mut scene = Scene::new();
    let mut rng = Rng(3);
    let mut ids = Vec::with_capacity(1000);
    let base = 1.5e11; // one astronomical unit, in metres
    for _ in 0..1000 {
        let p = [
            base + rng.below(2000) as f64 + 0.125,
            rng.below(2000) as f64,
            -base + rng.below(2000) as f64,
        ];
        ids.push((scene.spawn_at_world("x", p).id(), p));
    }
    for step in 0..20 {
        scene.rebase_origin([base + f64::from(step) * 100., 0., -base], 1024.);
        scene.update_world();
        for (id, p) in &ids {
            let t = scene.world_matrix(*id).context("world")?.translation;
            let got = [0, 1, 2].map(|i| scene.origin[i] + f64::from(t[i]));
            for i in 0..3 {
                worst = worst.max((got[i] - p[i]).abs());
            }
        }
    }
    println!("1 AU from zero, 20 rebases: worst position error {worst:e} m");
    Ok(())
}
