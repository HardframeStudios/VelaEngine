#![cfg(feature = "asset-cache")]
use std::sync::Arc;
use vela::asset::{
    cache::{ResourceCache, fingerprint},
    *,
};

pub fn image_file(slot: u32, value: u8) -> Vec<u8> {
    let header = Header {
        magic: MAGIC,
        version: VERSION,
        materials: 0,
        geometries: 0,
        nodes: 0,
        textures: 1,
    };
    let image = ImageHeader {
        slot,
        width: 8,
        height: 8,
        layers: 1,
    };
    let mut bytes = Vec::with_capacity(152);
    bytes.extend_from_slice(bytemuck::bytes_of(&header));
    bytes.extend_from_slice(bytemuck::bytes_of(&image));
    bytes.resize(152, value);
    bytes
}

#[test]
fn exact_sharing_across_files_and_formats() -> anyhow::Result<()> {
    let cache = ResourceCache::default();
    let mut padded = image_file(0, 5);
    padded.reserve_exact(16384);
    let a = cache.decode(padded)?;
    let b = cache.decode(image_file(3, 5))?;
    let c = cache.decode(image_file(2, 5))?;
    let d = cache.decode(image_file(0, 6))?;
    let first = a.images[0].as_ref().ok_or(AssetError::Texture)?;
    assert_eq!(first.file.len(), 112);
    assert_eq!(first.levels[0].start, 0);
    assert!(Arc::ptr_eq(
        first,
        b.images[3].as_ref().ok_or(AssetError::Texture)?
    ));
    assert!(!Arc::ptr_eq(
        first,
        c.images[2].as_ref().ok_or(AssetError::Texture)?
    ));
    assert!(!Arc::ptr_eq(
        first,
        d.images[0].as_ref().ok_or(AssetError::Texture)?
    ));
    assert_eq!(first.level(3), Some([5; 16].as_slice()));
    Ok(())
}

#[test]
fn simd_works_on_unaligned_blocks_and_all_tails() {
    let bytes: Vec<u8> = (0..200).collect();
    for n in 0..196 {
        let slice = &bytes[3..3 + n];
        let (blocks, tail) = slice.as_chunks::<16>();
        let mut h = [0u32; 4];
        for block in blocks {
            for (x, word) in h.iter_mut().zip(block.as_chunks::<4>().0) {
                *x = x.wrapping_mul(33) ^ u32::from_le_bytes(*word);
            }
        }
        let scalar = h
            .into_iter()
            .map(u64::from)
            .chain(tail.iter().copied().map(u64::from))
            .fold(n as u64, |a, b| a.wrapping_mul(0x100000001b3) ^ b);
        assert_eq!(fingerprint(slice), scalar);
    }
}

#[cfg(feature = "async-asset")]
#[test]
fn single_flight_and_invalidation() -> anyhow::Result<()> {
    let _pool = crate::exclusive_pool();
    use std::fs;
    let loader = loader::AssetLoader::default();
    let path = std::env::temp_dir().join(format!("vela-stream-{}.vela", std::process::id()));
    fs::write(&path, image_file(0, 23))?;
    let a = loader.request(&path)?;
    let b = loader.request(&path)?;
    assert!(Arc::ptr_eq(&a, &b));
    assert!(a.wait().is_ok());
    assert!(loader.invalidate(&path)?);
    fs::write(&path, b"broken")?;
    let c = loader.request(&path)?;
    assert!(
        c.wait()
            .as_ref()
            .is_err_and(|e| e.kind() == std::io::ErrorKind::InvalidData)
    );
    fs::remove_file(path)?;
    Ok(())
}

/// An asset that owns its bytes uploads what a borrowed one does, as often as asked.
#[cfg(all(feature = "pbr", feature = "texture-bc7"))]
#[test]
fn owned_assets_upload_at_once() -> anyhow::Result<()> {
    use vela::gpu::wgpu as w;
    let _pool = crate::exclusive_pool();
    let Some(lease) = crate::support::lease() else {
        return Ok(());
    };
    if !lease
        .adapter
        .features()
        .contains(w::Features::TEXTURE_COMPRESSION_BC)
    {
        return Ok(());
    }
    let bytes = image_file(0, 5);
    let owned = ResourceCache::default().decode(bytes.clone())?;
    for _ in 0..2 {
        let (device, queue) = pollster::block_on(vela::gpu::request_device(&lease.adapter))?;
        let scope = device.push_error_scope(w::ErrorFilter::Validation);
        let borrowed = Asset::read(&bytes)?.upload_materials(&device, &queue)?;
        let table = owned.upload_materials(&device, &queue)?;
        let seen = |t: &w::Texture| (t.size(), t.format(), t.mip_level_count());
        assert_eq!(seen(&table.base.texture), seen(&borrowed.base.texture));
        assert_eq!(table.base.texture.mip_level_count(), 4);
        assert!(table.normal.is_none());
        if let Some(error) = pollster::block_on(scope.pop()) {
            anyhow::bail!("{error}");
        }
    }
    let image = owned.images[0].as_ref().ok_or(AssetError::Texture)?;
    let data = Asset::read(&bytes)?;
    let source = data.images[0].as_ref().ok_or(AssetError::Texture)?;
    assert_eq!(image.image()?.levels, source.levels);
    Ok(())
}

#[cfg(all(feature = "texture-streaming", feature = "texture-bc7"))]
#[test]
fn streaming_under_block_and_memory_limits() -> anyhow::Result<()> {
    let _pool = crate::exclusive_pool();
    use residency::{ResidencyManager, ResourceBudget};
    use vela::{
        gpu::{self, wgpu as w},
        streaming::StreamingPolicy,
    };
    let Some(lease) = crate::support::lease() else {
        return Ok(());
    };
    if !lease
        .adapter
        .features()
        .contains(w::Features::TEXTURE_COMPRESSION_BC)
    {
        return Ok(());
    }
    // No shared pipelines: this test checks the scope of a `PipelineLibrary`.
    let (device, queue) = pollster::block_on(gpu::request_device(&lease.adapter))?;
    let mut pool = gpu::GeometryPool::new(&device);
    let cache = ResourceCache::default();
    let asset = cache.decode(image_file(0, 5))?;
    let other = cache.decode(image_file(0, 6))?;
    let image = asset.images[0].as_ref().ok_or(AssetError::Texture)?;
    let mut m = ResidencyManager::new(
        &device,
        &queue,
        ResourceBudget {
            geometry_bytes: 1024,
            texture_bytes: 160,
            upload_bytes_per_frame: 16,
        },
    );
    let transfers = if cfg!(feature = "mip-reuse") { 7 } else { 10 };
    for i in 0..transfers {
        if i == 1 {
            m.begin_frame(&mut pool);
            let paused = m.update(&mut pool)?;
            assert_eq!((paused.texture_uploaded, paused.texture_bytes), (0, 48));
        }
        m.begin_frame(&mut pool);
        m.request_asset(&asset, 4, 0);
        m.request(image, 8, 1);
        let stats = m.update(&mut pool)?;
        assert_eq!(stats.texture_uploaded, 16);
        if cfg!(feature = "mip-reuse") && i + 1 == transfers {
            assert_eq!(stats.texture_copied, 48);
        }
        assert!(stats.texture_bytes <= 160);
        assert!(matches!(
            pool.policy,
            StreamingPolicy::Budgeted {
                upload_bytes_per_frame: 0,
                ..
            }
        ));
        assert_eq!(
            m.texture(image).map(|t| t.texture.width()),
            match i {
                0..=1 => None,
                _ if i + 1 < transfers => Some(4),
                _ => Some(8),
            }
        );
        queue.submit([]);
    }
    m.begin_frame(&mut pool);
    m.request_asset(&asset, 8, 1);
    let stats = m.update(&mut pool)?;
    assert_eq!(
        (
            stats.cache_hits,
            stats.texture_uploaded,
            stats.texture_bytes
        ),
        (1, 0, 112)
    );
    assert_eq!(m.stats.texture_copied, 0);
    let challenger = other.images[0].as_ref().ok_or(AssetError::Texture)?;
    m.budget.texture_bytes = 112;
    m.begin_frame(&mut pool);
    m.request(image, 4, 100);
    m.prefetch(challenger);
    let stable = m.update(&mut pool)?;
    assert_eq!((stable.texture_uploaded, stable.texture_bytes), (0, 112));
    assert_eq!(m.texture(image).map(|t| t.texture.width()), Some(8));
    // Demotions use the resident suffix even when host bandwidth is only one block.
    m.begin_frame(&mut pool);
    m.request(image, 4, 100);
    m.request(challenger, 4, 1);
    let smaller = m.update(&mut pool)?;
    assert_eq!(
        (smaller.evicted, smaller.texture_copied, smaller.resident),
        (1, 48, 1)
    );
    assert_eq!(m.texture(image).map(|t| t.texture.width()), Some(4));
    m.budget.texture_bytes = 160;
    m.budget.upload_bytes_per_frame = 112;
    m.begin_frame(&mut pool);
    m.request(image, 8, 100);
    m.request(challenger, 4, 1);
    m.update(&mut pool)?;
    m.begin_frame(&mut pool);
    m.request(image, 8, 100);
    m.request(challenger, 4, 1);
    assert_eq!(m.update(&mut pool)?.texture_bytes, 160);
    // An unaffordable atomic promotion must not displace funded detail.
    for (geometry, instances) in [(16, 0), (0, 16)] {
        m.begin_frame(&mut pool);
        m.stats.geometry_uploaded = geometry;
        m.stats.instance_uploaded = instances;
        m.request(challenger, 8, 100);
        m.request(image, 8, 1);
        let stable = m.update(&mut pool)?;
        assert_eq!((stable.texture_uploaded, stable.texture_bytes), (0, 160));
        assert_eq!(m.texture(image).map(|t| t.texture.width()), Some(8));
    }
    m.budget.texture_bytes = 48;
    m.budget.upload_bytes_per_frame = 48;
    m.begin_frame(&mut pool);
    m.request_asset(&asset, 8, 1);
    m.request_asset(&other, 8, 2);
    let stats = m.update(&mut pool)?;
    assert_eq!(
        (stats.denied, stats.evicted, stats.texture_bytes),
        (1, 1, 48)
    );
    assert!(m.texture(image).is_none());
    for i in 0..32 {
        m.begin_frame(&mut pool);
        m.request(image, 8, 100 + i % 2);
        m.request(challenger, 8, 101 - i % 2);
        let stable = m.update(&mut pool)?;
        assert_eq!((stable.evicted, stable.texture_uploaded), (0, 0));
    }
    m.budget.texture_bytes = 0;
    m.begin_frame(&mut pool);
    assert_eq!(m.update(&mut pool)?.texture_bytes, 0);
    // A cut with no remaining bandwidth must not flush the outgoing view.
    m.budget.texture_bytes = 96;
    m.budget.upload_bytes_per_frame = 96;
    m.eviction_limit = 1;
    m.begin_frame(&mut pool);
    m.request(image, 4, 1);
    m.request(challenger, 4, 1);
    assert_eq!(m.update(&mut pool)?.resident, 2);
    let incoming = [
        cache.decode(image_file(0, 9))?,
        cache.decode(image_file(0, 10))?,
    ];
    for (used, evictions, pending) in [(96, 0, 2), (0, 1, 1), (0, 1, 0)] {
        m.begin_frame(&mut pool);
        m.stats.instance_uploaded = used;
        for next in &incoming {
            m.request_asset(next, 4, 100);
        }
        let stats = m.update(&mut pool)?;
        assert_eq!((stats.evicted, stats.pending), (evictions, pending));
        assert_eq!((stats.resident, stats.texture_bytes), (2, 96));
        assert_eq!(stats.texture_uploaded, 48 * evictions as u64);
    }
    #[cfg(feature = "range-streaming")]
    if vela::workers::global_pool().helper_count > 0 {
        let path = std::env::temp_dir().join(format!("vela-cut-{}.vela", std::process::id()));
        std::fs::write(&path, image_file(0, 11))?;
        let disk = ranges::Source::index(&path, 40)?;
        let generation = m.generation;
        m.begin_frame(&mut pool);
        m.request_asset(&disk, 4, 200);
        let miss = m.update(&mut pool)?;
        assert_eq!((miss.evicted, miss.resident, miss.pending), (0, 2, 1));
        assert_eq!(m.generation, generation);
        assert!(m.entries.values().all(|e| e.pending.is_none()));
        let completion = m.pages.rx.recv_timeout(std::time::Duration::from_secs(2))?;
        m.pages.tx.send(completion)?;
        m.begin_frame(&mut pool);
        m.request_asset(&disk, 4, 200);
        let hit = m.update(&mut pool)?;
        assert_eq!(
            (hit.evicted, hit.resident, hit.texture_uploaded),
            (1, 2, 48)
        );
        // An atomic upgrade misses on disk. Keep the other visible image
        // at full detail until the page actually arrives.
        m.budget.texture_bytes = 160;
        m.budget.upload_bytes_per_frame = 112;
        m.begin_frame(&mut pool);
        m.request_asset(&disk, 4, 200);
        m.request(image, 8, 100);
        assert_eq!(m.update(&mut pool)?.texture_bytes, 160);
        m.begin_frame(&mut pool);
        m.request_asset(&disk, 8, 200);
        m.request(image, 8, 100);
        assert_eq!(m.update(&mut pool)?.texture_uploaded, 0);
        assert_eq!(m.texture(image).map(|t| t.texture.width()), Some(8));
        let done = m.pages.rx.recv_timeout(std::time::Duration::from_secs(2))?;
        m.pages.tx.send(done)?;
        for uploaded in [0, 112] {
            m.begin_frame(&mut pool);
            m.request_asset(&disk, 8, 200);
            m.request(image, 8, 100);
            assert_eq!(m.update(&mut pool)?.texture_uploaded, uploaded);
        }
        // The 48-byte demotion never needs a 16-byte disk page.
        m.pages.budget = 16;
        m.begin_frame(&mut pool);
        m.request_asset(&disk, 4, 100);
        m.request(image, 8, 200);
        let smaller = m.update(&mut pool)?;
        assert_eq!((smaller.evicted, smaller.texture_copied), (1, 48));
        assert_eq!(m.pages.stats.pending, 0);
        std::fs::remove_file(path)?;
    }
    // External budget cuts must be honored even above the turnover limit.
    m.budget.texture_bytes = 0;
    m.begin_frame(&mut pool);
    let empty = m.update(&mut pool)?;
    assert_eq!((empty.evicted, empty.texture_bytes), (2, 0));
    // A single eviction buys a preview immediately, even if detail needs
    // more turnover than the quota allows. Refinement must still converge.
    m.budget.texture_bytes = 144;
    m.budget.upload_bytes_per_frame = 144;
    m.begin_frame(&mut pool);
    for old in [&asset, &other, &incoming[0]] {
        m.request_asset(old, 4, 1);
    }
    assert_eq!(m.update(&mut pool)?.resident, 3);
    let next = incoming[1].images[0].as_ref().ok_or(AssetError::Texture)?;
    for (width, uploaded) in [(4, 48), (4, 0), (8, 112)] {
        m.begin_frame(&mut pool);
        m.request(next, 8, 100);
        let stats = m.update(&mut pool)?;
        assert_eq!((stats.evicted, stats.texture_uploaded), (1, uploaded));
        assert_eq!(m.texture(next).map(|t| t.texture.width()), Some(width));
    }
    m.budget.texture_bytes = 0;
    m.begin_frame(&mut pool);
    m.update(&mut pool)?;
    m.budget.upload_bytes_per_frame = 48;
    // Exactly one full tail fits alongside the display cache, not an extra
    // preview. Neither a partial transfer nor an exhausted frame may unbind it.
    m.display_bytes = 16;
    m.budget.texture_bytes = 128;
    m.begin_frame(&mut pool);
    m.request(image, 4, 1);
    assert_eq!(m.update(&mut pool)?.texture_bytes, 64);
    let generation = m.generation;
    for bandwidth in [0, 16, 96, 48] {
        m.budget.upload_bytes_per_frame = bandwidth;
        m.begin_frame(&mut pool);
        m.request(image, 8, 1);
        let stats = m.update(&mut pool)?;
        assert_eq!(
            (stats.evicted, stats.texture_uploaded, stats.pending),
            (0, 0, 1)
        );
        assert_eq!(stats.texture_bytes, 64);
        assert_eq!(m.generation, generation);
        assert_eq!(m.texture(image).map(|t| t.texture.width()), Some(4));
    }
    m.budget.upload_bytes_per_frame = 112;
    m.begin_frame(&mut pool);
    m.stats.geometry_uploaded = 16;
    m.request(image, 8, 1);
    assert_eq!(m.update(&mut pool)?.texture_uploaded, 0);
    assert_eq!(m.texture(image).map(|t| t.texture.width()), Some(4));
    m.begin_frame(&mut pool);
    m.request(image, 8, 1);
    let stats = m.update(&mut pool)?;
    assert_eq!((stats.texture_uploaded, stats.texture_bytes), (112, 128));
    assert_eq!(m.texture(image).map(|t| t.texture.width()), Some(8));
    m.display_bytes = 0;
    m.budget.texture_bytes = 0;
    m.begin_frame(&mut pool);
    m.update(&mut pool)?;
    // The display consumes 4 or 32, never the intermediate 8-pixel mip.
    m.detail_side = Some(32);
    m.budget.texture_bytes = 160;
    for expected in [48, 0] {
        m.begin_frame(&mut pool);
        m.request(image, 32, 1);
        assert_eq!(m.update(&mut pool)?.texture_uploaded, expected);
        assert_eq!(m.texture(image).map(|t| t.texture.width()), Some(4));
    }
    m.detail_side = None;
    m.budget.texture_bytes = 0;
    m.begin_frame(&mut pool);
    m.update(&mut pool)?;
    let mut mesh = cache.decode(image_file(0, 5))?;
    let geometry = vela::geometry::Geometry::sphere_geometry(1., 8, 4)?;
    let bytes = geometry.vertices().len() as u64 * 32 + geometry.indices().len() as u64 * 4;
    mesh.geometries = vec![geometry.clone(), geometry];
    m.budget.geometry_bytes = bytes - 1;
    m.budget.texture_bytes = 112;
    m.budget.upload_bytes_per_frame = bytes + 16;
    m.begin_frame(&mut pool);
    assert!(m.prepare_geometry(&mut pool, &mesh).is_err());
    assert!(pool.slots.is_empty());
    m.budget.geometry_bytes = bytes;
    m.begin_frame(&mut pool);
    m.stats.instance_uploaded = 32;
    assert!(!m.prepare_geometry(&mut pool, &mesh)?);
    assert_eq!(m.stats.geometry_uploaded, 0);
    m.begin_frame(&mut pool);
    assert!(m.prepare_geometry(&mut pool, &mesh)?);
    m.request_asset(&mesh, 8, 1);
    let stats = m.update(&mut pool)?;
    assert_eq!(
        (stats.geometry_uploaded, stats.texture_uploaded),
        (bytes, 16)
    );
    assert_eq!(pool.slots.len(), 1);
    m.begin_frame(&mut pool);
    assert!(m.prepare_geometry(&mut pool, &mesh)?);
    assert_eq!(m.stats.geometry_uploaded, 0);
    drop(mesh);
    m.begin_frame(&mut pool);
    assert_eq!(m.stats.geometry_bytes, 0);
    #[cfg(feature = "visibility-streaming")]
    {
        use vela::prelude::*;
        let mut mapped = cache.decode(image_file(0, 7))?;
        mapped.materials = vec![
            Surface {
                maps: [1, 0, 0, 0],
                ..Surface::default()
            },
            Surface {
                maps: [0, 1, 0, 0],
                ..Surface::default()
            },
        ];
        mapped.images[1] = cache.decode(image_file(1, 8))?.images[1].clone();
        let mut scene = Scene::new();
        let camera = scene
            .add("camera")
            .with(Camera::orthographic(20., 0.1, 100.))
            .id();
        let mesh = Mesh::new(Geometry::box_geometry(2., 2., 2.)?, Vec3::ONE);
        scene
            .add("visible")
            .at(0., 0., -5.)
            .with(mesh.clone().with_material_id(0));
        scene
            .add("behind")
            .at(0., 0., 5.)
            .with(mesh.with_material_id(1));
        let mut list = RenderList::new();
        list.capture(&mut scene, camera, 200, 200)?;
        m.begin_frame(&mut pool);
        m.request_view(&mapped, &list, 30);
        let key = Arc::as_ptr(mapped.images[0].as_ref().ok_or(AssetError::Texture)?).addr();
        assert_eq!(m.entries[&key].side, 4);
        m.request_view(&mapped, &list, 200);
        m.request_view(&mapped, &list, 30);
        assert_eq!(m.entries[&key].side, 8);
        assert_eq!(
            m.entries
                .values()
                .filter(|e| e.last_seen == m.frame)
                .count(),
            1
        );
        if device
            .features()
            .contains(w::Features::INDIRECT_FIRST_INSTANCE)
        {
            let mut scene = Scene::new();
            let camera = scene.add("camera").with(Camera::default()).id();
            let geometry = Geometry::sphere_geometry(1., 48, 24)?.virtualized(64)?;
            let dag = geometry.dag().ok_or(AssetError::Geometry)?;
            let fixed = gpu::GeometryPool::dag_metadata_bytes(
                dag.tiles.len() as u32,
                dag.groups.len() as u32,
            );
            let pages = dag.pinned_group_count();
            let pinned = (0..pages).map(|i| dag.group_payload_bytes(i)).sum::<u64>();
            let upload = fixed + pinned + 4 * pages as u64;
            scene
                .add("virtual")
                .at(0., 0., -6.)
                .with(Mesh::new(geometry.clone(), Vec3::ONE));
            list.gpu_clusters = true;
            list.capture(&mut scene, camera, 200, 200)?;
            m.budget.geometry_bytes = fixed + pinned;
            m.budget.upload_bytes_per_frame = upload;
            m.begin_frame(&mut pool);
            m.stats.instance_uploaded = 1;
            assert!(!m.prepare_view(&mut pool, &mapped, &list, 200)?);
            assert!(pool.slot(geometry.key()).is_none());
            m.begin_frame(&mut pool);
            assert!(m.prepare_view(&mut pool, &mapped, &list, 200)?);
            assert_eq!(m.stats.geometry_uploaded, upload);
            assert_eq!(m.remaining_upload(), 0);
            assert_eq!(pool.slot(geometry.key()).map(|s| s.index_count), Some(0));
            m.begin_frame(&mut pool);
            assert!(m.prepare_view(&mut pool, &mapped, &list, 200)?);
            assert_eq!(m.stats.geometry_uploaded, 0);
            assert_eq!(m.stats.geometry_bytes, fixed + pinned);
            // Add an indexed instance of that same geometry: charge only its
            // missing base ranges, not another cut or nonexistent flat clusters.
            scene
                .add("fallback")
                .at(0., 0., -6.)
                .with(Mesh::new(geometry.clone(), Vec3::ONE).with_clusters_enabled(false));
            list.capture(&mut scene, camera, 200, 200)?;
            let base = geometry.vertices().len() as u64 * 32 + geometry.indices().len() as u64 * 4;
            m.budget.geometry_bytes += base;
            m.budget.upload_bytes_per_frame = base;
            assert!(m.prepare_view(&mut pool, &mapped, &list, 200)?);
            assert_eq!(m.stats.geometry_uploaded, base);
            m.begin_frame(&mut pool);
            assert_eq!(m.stats.geometry_bytes, fixed + pinned + base);
        }
    }
    #[cfg(feature = "pipeline-cache")]
    {
        let library = gpu::PipelineLibrary::new(&device);
        library.scope(|| {
            assert_eq!(
                gpu::PipelineLibrary::current(&device).is_some(),
                device.features().contains(w::Features::PIPELINE_CACHE)
            )
        });
        assert!(gpu::PipelineLibrary::current(&device).is_none());
        if let Some(data) = library.data() {
            // SAFETY: freshly serialized by the same device, not read from disk.
            let restored = unsafe { gpu::PipelineLibrary::from_trusted_data(&device, Some(&data)) };
            assert!(restored.cache.is_some());
        }
    }
    queue.submit([]);
    Ok(())
}

#[cfg(feature = "range-streaming")]
#[test]
fn indexed_tail_and_bounded_pages() -> anyhow::Result<()> {
    let _pool = crate::exclusive_pool();
    use ranges::{PageCache, Source};
    use std::fs;
    let path = std::env::temp_dir().join(format!("vela-pages-{}.vela", std::process::id()));
    let mut file = image_file(0, 42);
    fs::write(&path, &file)?;
    assert!(Source::index(&path, 39).is_err());
    assert!(Source::index_limited(&path, 40, 151).is_err());
    let asset = Source::index(&path, 40)?;
    let image = asset.images[0].as_ref().ok_or(AssetError::Texture)?;
    assert!(image.file.is_empty());
    assert_eq!(image.levels, [40..104, 104..120, 120..136, 136..152]);
    let source = image.disk.as_ref().ok_or(AssetError::Texture)?;
    assert!(source.read(145, 8).is_err());
    let mut pages = PageCache::new(16);
    if vela::workers::global_pool().helper_count > 0 {
        for offset in [32, 16, 0] {
            assert!(pages.window(source, 104..152, offset)?.is_none());
            assert!(pages.window(source, 104..152, offset)?.is_none());
            assert_eq!(pages.stats.pending, 1);
            let completion = pages.rx.recv_timeout(std::time::Duration::from_secs(2))?;
            pages.tx.send(completion)?;
            pages.poll();
            // A competing instance read cannot steal the new page before
            // its consumer gets a turn in this frame.
            assert!(pages.window(source, 40..56, 0)?.is_none());
            assert_eq!(pages.stats.pending, 0);
            assert_eq!(
                pages.window(source, 104..152, offset)?,
                Some([42u8; 16].as_slice())
            );
            assert_eq!(pages.stats.bytes, 16);
        }
        assert_eq!((pages.stats.evicted, pages.stats.read), (2, 48));
        pages.budget = 0;
        pages.poll();
        assert_eq!(pages.stats.bytes, 0);
        let tail = image.tail(8, 112, 8).ok_or(AssetError::Texture)?;
        assert!(!image.can_replace(tail, 112, &mut pages)?);
        pages.budget = 112;
        assert!(!image.can_replace(tail, 96, &mut pages)?);
        assert_eq!(pages.stats.pending, 0);
        assert!(!image.can_replace(tail, 112, &mut pages)?);
        let completion = pages.rx.recv_timeout(std::time::Duration::from_secs(2))?;
        pages.tx.send(completion)?;
        pages.poll();
        assert!(image.can_replace(tail, 112, &mut pages)?);
    }
    file.pop();
    fs::write(&path, &file)?;
    assert!(Source::index(&path, 40).is_err());
    assert!(source.read(136, 16).is_err());
    fs::remove_file(path)?;
    Ok(())
}

#[cfg(feature = "visibility-streaming")]
#[test]
fn projected_lod_and_mip_hysteresis() -> anyhow::Result<()> {
    use vela::prelude::*;
    let asset = ResourceCache::default().decode(image_file(0, 5))?;
    let image = asset.images[0].as_ref().ok_or(AssetError::Texture)?;
    assert_eq!(image.resolution(4, None), 4);
    assert_eq!(image.resolution(5, Some(4)), 8);
    assert_eq!(image.resolution(4, Some(8)), 8);
    assert_eq!(image.resolution(3, Some(8)), 4);
    let mut scene = Scene::new();
    let camera = scene
        .add("camera")
        .with(Camera::perspective(90., 0.1, 100.))
        .id();
    let ortho = scene
        .add("orthographic")
        .with(Camera::orthographic(20., 0.1, 100.))
        .id();
    let mesh = Mesh::new(Geometry::box_geometry(2., 2., 2.)?, Vec3::ONE).with_material_id(0);
    for z in [-5., -10., -15., -20., -25., 10.] {
        scene.add("box").at(0., 0., z).with(mesh.clone());
    }
    let mut list = RenderList::new();
    list.capture(&mut scene, camera, 200, 200)?;
    let mut sizes = Vec::with_capacity(5);
    visibility::projected(&list, 200, |_, p| sizes.push(p));
    sizes.sort_unstable();
    assert_eq!(sizes.len(), 5);
    assert!(sizes[4] > sizes[0] * 4);
    list.capture(&mut scene, ortho, 200, 200)?;
    sizes.clear();
    visibility::projected(&list, 200, |_, p| sizes.push(p));
    assert_eq!(sizes, [20; 5]);
    Ok(())
}

#[cfg(feature = "range-streaming")]
#[test]
fn instance_pages_are_atomic_and_reuse_slots() -> anyhow::Result<()> {
    let _pool = crate::exclusive_pool();
    use instances::InstanceStream;
    use ranges::Source;
    use residency::{ResidencyManager, ResourceBudget};
    use std::{fs, time::Duration};
    use vela::gpu;
    if vela::workers::global_pool().helper_count == 0 {
        return Ok(());
    }
    let Some(lease) = crate::support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let path = std::env::temp_dir().join(format!("vela-instances-{}.bin", std::process::id()));
    fs::write(&path, [3u8; 64])?;
    let source = Arc::new(Source {
        file: fs::File::open(&path)?,
        path: path.clone(),
        len: 64,
    });
    let mut stream = InstanceStream::new(&device, source, 32, 1)?;
    let mut manager = ResidencyManager::new(
        &device,
        &queue,
        ResourceBudget {
            upload_bytes_per_frame: 24,
            ..Default::default()
        },
    );
    manager.pages.budget = 16;
    let mut pool = gpu::GeometryPool::new(&device);
    assert!(stream.request(33, 1).is_err());
    for offset in [0, 32] {
        for frame in 0..=3 {
            manager.begin_frame(&mut pool);
            manager.stats.geometry_uploaded = 8;
            stream.request(offset, 9)?;
            stream.request(offset, 1)?;
            stream.request(32 - offset, 2)?;
            manager.stream_instances(&mut stream, 32)?;
            let stats = manager.update(&mut pool)?;
            assert_eq!(
                stats.instance_uploaded,
                if matches!(frame, 1 | 2) { 16 } else { 0 }
            );
            let waiting = offset == 32 && frame == 0;
            assert_eq!(stream.active.len(), usize::from(frame >= 2 || waiting));
            assert_eq!(stream.order.len(), 1);
            assert!(manager.pages.stats.bytes <= 16);
            if frame < 2 {
                assert_eq!(manager.pages.stats.pending, 1);
                let done = manager.pages.rx.recv_timeout(Duration::from_secs(2))?;
                manager.pages.tx.send(done)?;
            } else {
                assert_eq!(stream.slots[&offset].index, 0);
            }
            queue.submit([]);
        }
    }
    for i in 0..16 {
        manager.begin_frame(&mut pool);
        stream.request(0, 100 + i % 2)?;
        stream.request(32, 101 - i % 2)?;
        manager.stream_instances(&mut stream, 32)?;
        assert_eq!(stream.active, [0]);
        assert_eq!(stream.order[0].1, 32);
        assert_eq!(manager.update(&mut pool)?.instance_uploaded, 0);
    }
    for cap in [0, 15] {
        manager.pages.budget = cap;
        manager.begin_frame(&mut pool);
        stream.request(32, 1)?;
        stream.request(0, 100)?;
        manager.stream_instances(&mut stream, 32)?;
        assert_eq!(stream.active, [0]);
        assert_eq!(manager.pages.stats.bytes, 0);
        assert_eq!(manager.update(&mut pool)?.instance_uploaded, 0);
    }
    assert_eq!(stream.evictions, 1);
    assert_eq!(manager.pages.stats.read, 64);
    fs::remove_file(path)?;
    Ok(())
}

#[cfg(all(feature = "range-streaming", not(target_arch = "wasm32")))]
#[test]
fn page_cache_failed_page_releases_budget_and_never_starves_healthy_pages() -> anyhow::Result<()> {
    use std::{fs, io, time::Duration};
    use vela::asset::ranges::{PageCache, Source};

    let _pool = crate::exclusive_pool();
    if vela::workers::global_pool().helper_count == 0 {
        return Ok(());
    }
    let path = std::env::temp_dir().join(format!("vela-c150-pagecache-{}.bin", std::process::id()));
    let mut file_bytes = vec![0x11u8; 64];
    file_bytes.extend_from_slice(&[0x22u8; 64]);
    fs::write(&path, &file_bytes)?;
    // Claim 192 B (3 x 64 B pages) on a 128 B file so page 2 fails with UnexpectedEof.
    let source = Arc::new(Source {
        file: fs::File::open(&path)?,
        path: path.clone(),
        len: 192,
    });

    let mut pages = PageCache::new(64);
    assert!(pages.window(&source, 128..192, 0)?.is_none());
    assert_eq!(pages.stats.pending, 1);
    assert_eq!(pages.stats.bytes, 64);

    let done = pages.rx.recv_timeout(Duration::from_secs(5))?;
    pages.tx.send(done)?;
    pages.poll();

    assert_eq!(pages.stats.pending, 0);
    assert_eq!(
        pages.stats.bytes, 0,
        "failed page must release its byte charge immediately"
    );
    assert!(pages.pages.is_empty());
    assert!(pages.lru.is_empty());

    // Repeated hits on the failed page must neither charge bytes nor re-enqueue I/O.
    for _ in 0..11 {
        let err = pages.window(&source, 128..192, 0);
        assert!(matches!(err, Err(e) if e.kind() == io::ErrorKind::UnexpectedEof));
        assert_eq!(pages.stats.bytes, 0);
        assert_eq!(pages.stats.hits, 0);
        assert_eq!(pages.stats.pending, 0);
    }

    // Both healthy 64 B pages must load cleanly inside the 64 B budget.
    for (range, byte) in [(0..64, 0x11u8), (64..128, 0x22u8)] {
        assert!(pages.window(&source, range.clone(), 0)?.is_none());
        let done = pages.rx.recv_timeout(Duration::from_secs(5))?;
        pages.tx.send(done)?;
        pages.poll();
        let expected = [byte; 64];
        assert_eq!(pages.window(&source, range, 0)?, Some(expected.as_slice()));
        assert_eq!(pages.stats.bytes, 64);
    }

    let _ = fs::remove_file(&path);
    Ok(())
}

#[cfg(all(feature = "range-streaming", not(target_arch = "wasm32")))]
#[test]
fn instance_stream_isolates_corrupt_page_and_retains_healthy_slots_over_eleven_ticks()
-> anyhow::Result<()> {
    use std::{fs, io, time::Duration};
    use vela::{
        asset::{
            instances::InstanceStream,
            ranges::Source,
            residency::{ResidencyManager, ResourceBudget},
        },
        gpu,
    };

    let _pool = crate::exclusive_pool();
    if vela::workers::global_pool().helper_count == 0 {
        return Ok(());
    }
    let Some(lease) = crate::support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;

    let path = std::env::temp_dir().join(format!("vela-c150-instances-{}.bin", std::process::id()));
    let mut payload = vec![0xAAu8; 64];
    payload.extend_from_slice(&[0xBBu8; 64]);
    fs::write(&path, &payload)?;
    let source = Arc::new(Source {
        file: fs::File::open(&path)?,
        path: path.clone(),
        len: 192,
    });

    let mut stream = InstanceStream::new(&device, source, 64, 3)?;
    let mut manager = ResidencyManager::new(
        &device,
        &queue,
        ResourceBudget {
            upload_bytes_per_frame: 256,
            ..Default::default()
        },
    );
    // Exact 1-page CPU budget: any pinned failed page would starve both healthy pages.
    manager.pages.budget = 64;
    let mut pool = gpu::GeometryPool::new(&device);

    for tick in 0..11 {
        manager.begin_frame(&mut pool);
        // Corrupt page 128 has the highest priority to ensure it is visited first.
        stream.request(128, 100)?;
        stream.request(0, 50)?;
        stream.request(64, 10)?;
        manager.stream_instances(&mut stream, 256)?;
        let _ = manager.update(&mut pool)?;

        let pending = manager.pages.stats.pending;
        for _ in 0..pending {
            let done = manager.pages.rx.recv_timeout(Duration::from_secs(5))?;
            manager.pages.tx.send(done)?;
        }
        queue.submit([]);

        assert!(
            manager.pages.stats.bytes <= 64,
            "tick {tick}: cache exceeded budget ({})",
            manager.pages.stats.bytes
        );
        if tick >= 3 {
            assert_eq!(
                stream.active.len(),
                2,
                "tick {tick}: both healthy slots must remain active alongside corrupt page"
            );
            assert_eq!(stream.failed.get(&128), Some(&io::ErrorKind::UnexpectedEof));
            assert_eq!(manager.stats.failed, 1);
        }
    }

    // Zeroing the CPU page budget must drain stats.bytes to 0 (nothing pinned by failed page),
    // while both GPU-resident healthy slots remain active.
    manager.pages.budget = 0;
    manager.begin_frame(&mut pool);
    assert_eq!(manager.pages.stats.bytes, 0);
    stream.request(128, 100)?;
    stream.request(0, 50)?;
    stream.request(64, 10)?;
    manager.stream_instances(&mut stream, 256)?;
    assert_eq!(stream.active.len(), 2);
    assert_eq!(manager.pages.stats.bytes, 0);
    queue.submit([]);

    let _ = fs::remove_file(&path);
    Ok(())
}
