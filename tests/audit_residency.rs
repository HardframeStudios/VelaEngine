//! Audit PoCs for texture residency. Each test prints numbers and asserts the
//! behaviour observed at 2aecab7, so a fix makes the matching test fail.
//! VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test --release -j 6 \
//!   --features streaming-demo --test audit_residency -- --nocapture --test-threads 1
#![cfg(all(feature = "resource-streaming", feature = "texture-bc7"))]
use anyhow::{Context, Result};
use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};
use vela::{
    asset::{
        cache::{CachedAsset, ResourceCache, SharedImage},
        ranges::Source,
        residency::{ResidencyManager, ResourceBudget},
        *,
    },
    gpu::{self, GeometryPool, wgpu as w},
};

pub struct Temp(pub PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
impl Temp {
    pub fn new(name: &str, bytes: &[u8]) -> Result<Self> {
        let path = std::env::temp_dir().join(format!("vela-audit-{}-{name}", std::process::id()));
        std::fs::write(&path, bytes)?;
        Ok(Self(path))
    }
}

pub fn file(side: u32, layers: u32, value: u8) -> Result<Vec<u8>> {
    let image = ImageHeader {
        slot: 0,
        width: side,
        height: side,
        layers,
    };
    let size: usize = (0..image.mip_count())
        .filter_map(|m| image.level_bytes(m))
        .sum();
    let mut out = Vec::with_capacity(40 + size);
    out.extend_from_slice(bytemuck::bytes_of(&Header {
        magic: MAGIC,
        version: VERSION,
        materials: 0,
        geometries: 0,
        nodes: 0,
        textures: 1,
    }));
    out.extend_from_slice(bytemuck::bytes_of(&image));
    out.resize(40 + size, value);
    Ok(out)
}

pub struct Rig {
    pub device: w::Device,
    pub queue: w::Queue,
    pub pool: GeometryPool,
}
pub fn rig() -> Result<Rig> {
    let adapter = pollster::block_on(w::Instance::default().request_adapter(&Default::default()))?;
    println!("adapter {}", adapter.get_info().name);
    let (device, queue) = pollster::block_on(gpu::request_device(&adapter))?;
    let pool = GeometryPool::new(&device);
    Ok(Rig {
        device,
        queue,
        pool,
    })
}
pub fn image(asset: &CachedAsset) -> Result<&Arc<SharedImage>> {
    asset.images[0].as_ref().context("image")
}
pub fn width(m: &ResidencyManager, s: &Arc<SharedImage>) -> u32 {
    m.texture(s).map_or(0, |t| t.texture.width())
}

/// R-1: a disk tail above 64 KiB can never replace a larger resident, so the
/// bytes the plan already gave to another texture never become free.
#[test]
fn demotion_deadlock() -> Result<()> {
    let mut r = rig()?;
    let files = [
        Temp::new("a.vela", &file(1024, 1, 1)?)?,
        Temp::new("b.vela", &file(1024, 1, 2)?)?,
    ];
    for disk in [false, true] {
        let cache = ResourceCache::default();
        let load = |t: &Temp| -> Result<CachedAsset> {
            Ok(if disk {
                Source::index(&t.0, 4096)?
            } else {
                cache.decode(std::fs::read(&t.0)?)?
            })
        };
        let (a, b) = (load(&files[0])?, load(&files[1])?);
        let (a, b) = (image(&a)?, image(&b)?);
        let budget = ResourceBudget {
            texture_bytes: 2_000_000,
            ..Default::default()
        };
        let mut m = ResidencyManager::new(&r.device, &r.queue, budget);
        let mut step = |m: &mut ResidencyManager, demand: &[(&Arc<SharedImage>, u32, u32)]| {
            m.begin_frame(&mut r.pool);
            for &(s, side, priority) in demand {
                m.request(s, side, priority);
            }
            let stats = m.update(&mut r.pool);
            r.queue.submit([]);
            std::thread::sleep(Duration::from_millis(1));
            stats
        };
        for _ in 0..400 {
            step(&mut m, &[(a, 1024, 100)])?;
        }
        let before = width(&m, a);
        let mut solved = None;
        let mut last = Default::default();
        for frame in 0..2000 {
            last = step(&mut m, &[(a, 512, 100), (b, 1024, 1000)])?;
            if width(&m, b) == 1024 {
                solved = Some(frame);
                break;
            }
        }
        let need = a.tail(512, u64::MAX, 8192).context("tail")?.bytes
            + b.tail(1024, u64::MAX, 8192).context("tail")?.bytes;
        println!(
            "disk {disk}: A was {before}; need {need} of {} B; B reached 1024 at {solved:?}; now A {} B {} {last:?}",
            budget.texture_bytes,
            width(&m, a),
            width(&m, b)
        );
        assert_eq!(solved.is_some(), !disk);
    }
    Ok(())
}

/// R-2: one image that cannot be read or created makes every later update
/// return Err, and nothing ranked after it is uploaded.
#[test]
fn one_bad_image_stops_all() -> Result<()> {
    let mut r = rig()?;
    let layers = r.device.limits().max_texture_array_layers;
    println!("device max_texture_array_layers {layers}");
    for case in [
        "control",
        "file rewritten in place",
        "one layer too many",
        "codec not in this build",
    ] {
        let bad = Temp::new("bad.vela", &file(256, 1, 3)?)?;
        let cache = ResourceCache::default();
        let a = if case == "one layer too many" {
            cache.decode(file(4, layers + 1, 3)?)?
        } else if case == "codec not in this build" {
            let mut astc = file(256, 1, 3)?;
            astc[4..8].copy_from_slice(&PROFILE_VERSION.to_le_bytes());
            astc[24..28].copy_from_slice(&256u32.to_le_bytes());
            cache.decode(astc)?
        } else {
            Source::index(&bad.0, 4096)?
        };
        if case == "file rewritten in place" {
            // vela-bake's std::fs::write truncates the file the engine holds open.
            std::fs::write(&bad.0, b"")?;
        }
        let mut good = Vec::with_capacity(32);
        for i in 0..32 {
            good.push(cache.decode(file(64, 1, 100 + i)?)?);
        }
        let mut m = ResidencyManager::new(&r.device, &r.queue, ResourceBudget::default());
        let (mut errors, mut first) = (0, None);
        for frame in 0..600 {
            m.begin_frame(&mut r.pool);
            m.request(image(&a)?, 256, 1000);
            // The rest of the world streams in a little later.
            if frame >= 50 {
                for g in &good {
                    m.request(image(g)?, 64, 10);
                }
            }
            if let Err(e) = m.update(&mut r.pool) {
                errors += 1;
                first.get_or_insert(format!("{e}"));
            }
            r.queue.submit([]);
            std::thread::sleep(Duration::from_micros(300));
        }
        let ready = good
            .iter()
            .filter(|g| image(g).is_ok_and(|s| width(&m, s) == 64))
            .count();
        println!(
            "{case}: {errors}/600 updates failed ({first:?}); {ready}/32 healthy textures at full size"
        );
        if case == "control" {
            assert_eq!((errors, ready), (0, 32));
        } else {
            assert!(errors > 500 && ready == 0);
        }
    }
    Ok(())
}

/// R-2 sibling: a flat mesh above the frame allowance blocks the ones after it.
#[test]
fn one_big_mesh_stops_all() -> Result<()> {
    use vela::prelude::*;
    let mut r = rig()?;
    let mut meshes = vec![Geometry::sphere_geometry(1., 700, 350)?];
    for _ in 0..8 {
        meshes.push(Geometry::box_geometry(1., 1., 1.)?);
    }
    let mut m = ResidencyManager::new(&r.device, &r.queue, ResourceBudget::default());
    let mut errors = 0;
    let mut text = String::new();
    for _ in 0..100 {
        m.begin_frame(&mut r.pool);
        if let Err(e) = m.prepare_meshes(&mut r.pool, &meshes) {
            errors += 1;
            text = format!("{e:?}");
        }
        m.update(&mut r.pool)?;
        r.queue.submit([]);
    }
    let ready = meshes[1..]
        .iter()
        .filter(|g| r.pool.slot(g.key()).is_some())
        .count();
    println!(
        "{} triangles first: {errors}/100 calls failed ({text}); {ready}/8 small meshes admitted",
        meshes[0].indices().len() / 3
    );
    Ok(())
}

/// R-3: one 64 KiB window per texture per frame, whatever the upload budget.
#[test]
fn one_window_per_frame() -> Result<()> {
    let mut r = rig()?;
    for (side, layers) in [(1024, 1), (2048, 1), (2048, 4)] {
        let bytes = file(side, layers, 9)?;
        let total = bytes.len() - 40;
        let f = Temp::new("win.vela", &bytes)?;
        let cache = ResourceCache::default();
        for disk in [false, true] {
            let a = if disk {
                Source::index(&f.0, 4096)?
            } else {
                cache.decode(bytes.clone())?
            };
            let s = image(&a)?;
            let mut m = ResidencyManager::new(&r.device, &r.queue, ResourceBudget::default());
            let mut frames = 0;
            while width(&m, s) != side && frames < 10_000 {
                frames += 1;
                m.begin_frame(&mut r.pool);
                m.request(s, side, 100);
                m.update(&mut r.pool)?;
                r.queue.submit([]);
                // A 2 ms frame: the read of a cached 64 KiB page is long done.
                std::thread::sleep(Duration::from_millis(2));
            }
            println!(
                "{side}x{side}x{layers} disk {disk}: {total} B, {frames} frames, {} B/frame (allowed {}), {:.2} s at 60 Hz",
                total / frames,
                m.budget.upload_bytes_per_frame,
                frames as f64 / 60.
            );
        }
    }
    Ok(())
}

/// R-4: demand is the object's screen size; the UV range is never consulted.
#[test]
fn atlas_demand_ignores_uv_range() -> Result<()> {
    use vela::{geometry::VertexAttributes, prelude::*, view::RenderList};
    let mut r = rig()?;
    let cache = ResourceCache::default();
    let mut asset = cache.decode(file(4096, 1, 5)?)?;
    asset.materials = vec![Surface {
        maps: [1, 0, 0, 0],
        ..Surface::default()
    }];
    for (cells, uv) in [(1u32, 1f32), (8, 0.125), (16, 0.0625), (0, 64.)] {
        let quad = Geometry::new_with_attributes(
            [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]]
                .map(|[x, y]| Vertex::new(Vec3::new(x, y, 0.), Vec3::Z))
                .into(),
            vec![0, 1, 2, 0, 2, 3],
            VertexAttributes {
                uvs: Some(vec![[0., uv], [uv, uv], [uv, 0.], [0., 0.]].into()),
                ..Default::default()
            },
        )?;
        let mut scene = Scene::new();
        let camera = scene
            .add("camera")
            .with(Camera::orthographic(2., 0.1, 10.))
            .id();
        scene
            .add("quad")
            .at(0., 0., -5.)
            .with(Mesh::new(quad, Vec3::ONE).with_material_id(0));
        let mut list = RenderList::new();
        list.capture(&mut scene, camera, 1024, 1024)?;
        let mut m = ResidencyManager::new(&r.device, &r.queue, ResourceBudget::default());
        let s = image(&asset)?;
        for _ in 0..30 {
            m.begin_frame(&mut r.pool);
            m.request_view(&asset, &list, 1024);
            m.update(&mut r.pool)?;
            r.queue.submit([]);
        }
        let got = width(&m, s);
        let texels = got as f32 * uv;
        // The GPU samples the mip whose texel covers one pixel.
        let need = ((1024. / uv) as u32).min(4096);
        println!(
            "uv range {uv} (atlas {cells}): quad covers 1024 px, resident {got}, {texels} texels across it; the sampler wants mip side {need}; {} mips off",
            need.ilog2() as i32 - got.ilog2() as i32
        );
    }
    Ok(())
}

/// R-5: CPU time of begin_frame + requests + update with everything resident.
#[test]
fn update_cost() -> Result<()> {
    let mut r = rig()?;
    let bytes = Arc::new(vec![7u8; 16]);
    for n in [1_000usize, 10_000, 100_000] {
        let images: Vec<_> = (0..n)
            .map(|_| {
                Arc::new(SharedImage {
                    header: ImageHeader {
                        slot: 0,
                        width: 4,
                        height: 4,
                        layers: 1,
                    },
                    file: bytes.clone(),
                    disk: None,
                    levels: vec![0..16, 0..16, 0..16],
                })
            })
            .collect();
        let mut m = ResidencyManager::new(&r.device, &r.queue, ResourceBudget::default());
        let start = Instant::now();
        let mut longest = Duration::ZERO;
        loop {
            m.begin_frame(&mut r.pool);
            for (i, s) in images.iter().enumerate() {
                m.request(s, 4, i as u32);
            }
            let t = Instant::now();
            let stats = m.update(&mut r.pool)?;
            longest = longest.max(t.elapsed());
            r.queue.submit([]);
            if stats.pending == 0 {
                break;
            }
        }
        let warm = start.elapsed();
        let mut request = Vec::with_capacity(60);
        let mut update = Vec::with_capacity(60);
        for _ in 0..60 {
            m.begin_frame(&mut r.pool);
            let t = Instant::now();
            for (i, s) in images.iter().enumerate() {
                m.request(s, 4, i as u32);
            }
            request.push(t.elapsed().as_nanos() as u64);
            let t = Instant::now();
            let stats = m.update(&mut r.pool)?;
            update.push(t.elapsed().as_nanos() as u64);
            assert_eq!(stats.resident, n);
        }
        request.sort_unstable();
        update.sort_unstable();
        let p = |v: &[u64]| [v[6], v[30], v[53]].map(|x| x as f64 / 1e3);
        println!(
            "{n} entries: request {:?} us, update {:?} us (p10/p50/p90); cold fill {warm:?}, longest update {longest:?}",
            p(&request),
            p(&update)
        );
    }
    Ok(())
}

/// R-6: random demand against an exact byte ledger, then a fixed demand that
/// has to settle (no transfers, no evictions).
#[test]
fn ledger_and_convergence() -> Result<()> {
    let mut r = rig()?;
    let cache = ResourceCache::default();
    let mut assets = Vec::with_capacity(24);
    for i in 0..24u32 {
        assets.push(cache.decode(file([16, 32, 64, 128][i as usize % 4], 1 + i % 3, i as u8)?)?);
    }
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = move |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    let (mut frames, mut over, mut unsettled) = (0u64, 0u64, 0u64);
    for round in 0..400 {
        let mut m = ResidencyManager::new(
            &r.device,
            &r.queue,
            ResourceBudget {
                texture_bytes: 16 * (1 + rnd(8000)),
                upload_bytes_per_frame: 16 * (1 + rnd(4000)),
                ..Default::default()
            },
        );
        m.eviction_limit = 1 + rnd(8) as usize;
        let check = |m: &ResidencyManager| -> bool {
            let held: u64 = m
                .entries
                .values()
                .map(|e| {
                    e.active.as_ref().map_or(0, |a| a.tail.bytes)
                        + e.pending.as_ref().map_or(0, |p| p.allocation.tail.bytes)
                })
                .sum();
            assert_eq!(held, m.stats.texture_bytes, "round {round}");
            held > m.budget.texture_bytes
        };
        for _ in 0..40 {
            if rnd(10) == 0 {
                m.budget.texture_bytes = 16 * rnd(8000);
            }
            m.begin_frame(&mut r.pool);
            for a in &assets {
                if rnd(3) != 0 {
                    m.request(image(a)?, 1 << rnd(8), rnd(1000) as u32);
                } else if rnd(4) == 0 {
                    m.prefetch(image(a)?);
                }
            }
            m.update(&mut r.pool)?;
            over += u64::from(check(&m));
            frames += 1;
        }
        let demand: Vec<_> = assets
            .iter()
            .map(|_| (rnd(3) != 0, 1u32 << rnd(8), rnd(1000) as u32))
            .collect();
        let mut moved = 0;
        let frames_fixed = 300 + 4 * 16 * 8000 / m.budget.upload_bytes_per_frame;
        for frame in 0..frames_fixed {
            m.begin_frame(&mut r.pool);
            for (a, &(on, side, priority)) in assets.iter().zip(&demand) {
                if on {
                    m.request(image(a)?, side, priority);
                }
            }
            let s = m.update(&mut r.pool)?;
            over += u64::from(check(&m));
            if frame + 50 >= frames_fixed {
                moved += s.texture_uploaded + s.evicted as u64;
            }
        }
        r.queue.submit([]);
        if moved != 0 {
            unsettled += 1;
            println!(
                "round {round}: still moving {moved} B+evictions in the last 50 of {frames_fixed} frames, {:?}",
                m.budget
            );
        }
    }
    println!(
        "{frames} random frames + 400x300 fixed: ledger exact, over budget {over}, unsettled rounds {unsettled}"
    );
    Ok(())
}

/// R-1 with a memory source: the same wait when one frame's upload allowance is
/// smaller than the demoted tail.
#[test]
fn demotion_waits_for_bandwidth_forever() -> Result<()> {
    let mut r = rig()?;
    let cache = ResourceCache::default();
    let (a, b) = (
        cache.decode(file(1024, 1, 1)?)?,
        cache.decode(file(1024, 1, 2)?)?,
    );
    let (a, b) = (image(&a)?, image(&b)?);
    for upload in [512u64 << 10, 256 << 10] {
        let mut m = ResidencyManager::new(
            &r.device,
            &r.queue,
            ResourceBudget {
                texture_bytes: 2_000_000,
                upload_bytes_per_frame: upload,
                ..Default::default()
            },
        );
        let mut solved = None;
        for frame in 0..3000 {
            m.begin_frame(&mut r.pool);
            if frame < 1000 {
                m.request(a, 1024, 100);
            } else {
                m.request(a, 512, 100);
                m.request(b, 1024, 1000);
            }
            m.update(&mut r.pool)?;
            r.queue.submit([]);
            if width(&m, b) == 1024 {
                solved = Some(frame - 1000);
                break;
            }
        }
        println!(
            "upload {upload} B/frame, demoted tail {} B: B at 1024 after {solved:?} frames (A {}, B {})",
            a.tail(512, u64::MAX, 8192).context("tail")?.bytes,
            width(&m, a),
            width(&m, b)
        );
    }
    Ok(())
}

/// R-7: the frame allowance counts bytes, not textures.
#[test]
fn creation_burst() -> Result<()> {
    let mut r = rig()?;
    let bytes = file(128, 1, 3)?;
    let cache = ResourceCache::default();
    let proto = cache.decode(bytes)?;
    let proto = image(&proto)?;
    let mut runs = Vec::with_capacity(30);
    let n = 4096;
    for _ in 0..30 {
        let images: Vec<_> = (0..n)
            .map(|_| {
                Arc::new(SharedImage {
                    header: proto.header,
                    file: proto.file.clone(),
                    disk: None,
                    levels: proto.levels.clone(),
                })
            })
            .collect();
        let mut m = ResidencyManager::new(&r.device, &r.queue, ResourceBudget::default());
        m.begin_frame(&mut r.pool);
        for s in &images {
            m.request(s, 4, 1);
        }
        let t = Instant::now();
        let stats = m.update(&mut r.pool)?;
        runs.push(t.elapsed().as_secs_f64() * 1e3);
        assert_eq!(stats.resident, n);
        println!(
            "{} B uploaded of {}",
            stats.texture_uploaded, m.budget.upload_bytes_per_frame
        );
        r.queue.submit([]);
        r.device.poll(w::PollType::wait_indefinitely())?;
    }
    runs.sort_by(f64::total_cmp);
    println!(
        "{n} first previews in one update: p10 {:.1} p50 {:.1} p90 {:.1} ms",
        runs[3], runs[15], runs[26]
    );
    Ok(())
}

/// R-8: every eviction rescans every resident DAG group.
#[test]
fn geometry_trim_cost() -> Result<()> {
    use vela::{dag::DagBuildConfig, prelude::*};
    let mut r = rig()?;
    for side in [256, 512, 1024, 2048] {
        let g = Geometry::sphere_geometry(1., side, side / 2)?
            .virtualized_with(DagBuildConfig::default())?;
        let mut pool = GeometryPool::new(&r.device);
        pool.ensure(&r.device, &r.queue, &g)?;
        let groups = pool.streamer.latest_stats.total_groups.max(
            pool.streamer
                .assets
                .iter()
                .map(|a| a.groups.len() as u32)
                .sum(),
        );
        let resident = pool.streamer.resident_bytes;
        let mut m = ResidencyManager::new(
            &r.device,
            &r.queue,
            ResourceBudget {
                geometry_bytes: 1,
                ..Default::default()
            },
        );
        let t = Instant::now();
        m.begin_frame(&mut pool);
        println!(
            "{groups} groups, {resident} -> {} B: begin_frame {:?}",
            pool.streamer.resident_bytes,
            t.elapsed()
        );
        r.pool = pool;
    }
    Ok(())
}

/// R-9: Source::index reads every record with its own syscall.
#[test]
fn index_syscalls() -> Result<()> {
    let nodes = 100_000u32;
    let mut bytes = Vec::with_capacity(24 + nodes as usize * 64);
    bytes.extend_from_slice(bytemuck::bytes_of(&Header {
        magic: MAGIC,
        version: VERSION,
        materials: 0,
        geometries: 0,
        nodes,
        textures: 0,
    }));
    for _ in 0..nodes {
        bytes.extend_from_slice(bytemuck::bytes_of(&Node {
            name_len: 8,
            ..Node::default()
        }));
        bytes.extend_from_slice(b"fragment");
    }
    let f = Temp::new("nodes.vela", &bytes)?;
    let mut times = [Vec::with_capacity(31), Vec::with_capacity(31)];
    for _ in 0..31 {
        let t = Instant::now();
        let a = Source::index(&f.0, 64 << 20)?;
        times[0].push(t.elapsed().as_secs_f64() * 1e3);
        let t = Instant::now();
        let raw = std::fs::read(&f.0)?;
        let b = Asset::read(&raw)?;
        times[1].push(t.elapsed().as_secs_f64() * 1e3);
        assert_eq!(a.nodes.len(), b.nodes.len());
    }
    for (name, v) in ["Source::index", "read + Asset::read"]
        .into_iter()
        .zip(&mut times)
    {
        v.sort_by(f64::total_cmp);
        println!(
            "{nodes} nodes, {} B, {name}: p10 {:.2} p50 {:.2} p90 {:.2} ms",
            bytes.len(),
            v[3],
            v[15],
            v[27]
        );
    }
    Ok(())
}

/// R-10: a parent chain is valid input; does anything recurse on it?
#[test]
fn deep_node_chain() -> Result<()> {
    use vela::prelude::*;
    let nodes = 200_000u32;
    let mut bytes = Vec::with_capacity(24 + nodes as usize * 56);
    bytes.extend_from_slice(bytemuck::bytes_of(&Header {
        magic: MAGIC,
        version: VERSION,
        materials: 0,
        geometries: 0,
        nodes,
        textures: 0,
    }));
    for i in 0..nodes {
        bytes.extend_from_slice(bytemuck::bytes_of(&Node {
            parent: i,
            ..Node::default()
        }));
    }
    let asset = Asset::read(&bytes)?;
    let mut scene = Scene::new();
    let t = Instant::now();
    let ids = asset.instantiate(&mut scene)?;
    scene.update_world();
    println!("{nodes}-deep chain: instantiate + update {:?}", t.elapsed());
    scene.remove(ids[0])?;
    println!("removed");
    Ok(())
}
