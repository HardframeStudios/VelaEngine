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
    let a = cache.decode(image_file(0, 5))?;
    let b = cache.decode(image_file(3, 5))?;
    let c = cache.decode(image_file(2, 5))?;
    let d = cache.decode(image_file(0, 6))?;
    let first = a.images[0].as_ref().ok_or(AssetError::Texture)?;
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

#[cfg(all(feature = "texture-streaming", feature = "texture-bc7"))]
#[test]
fn streaming_under_block_and_memory_limits() -> anyhow::Result<()> {
    use residency::{ResidencyManager, ResourceBudget};
    use vela::{
        gpu::{self, wgpu as w},
        streaming::StreamingPolicy,
    };
    let Ok(adapter) =
        pollster::block_on(w::Instance::default().request_adapter(&Default::default()))
    else {
        return Ok(());
    };
    if !adapter
        .features()
        .contains(w::Features::TEXTURE_COMPRESSION_BC)
    {
        return Ok(());
    }
    let (device, queue) = pollster::block_on(gpu::request_device(&adapter))?;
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
    for i in 0..10 {
        m.begin_frame(&mut pool);
        m.request_asset(&asset, 4, 0);
        m.request(image, 8, 1);
        let stats = m.update(&mut pool)?;
        assert_eq!(stats.texture_uploaded, 16);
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
                2..=8 => Some(4),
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
    m.budget.texture_bytes = 0;
    m.begin_frame(&mut pool);
    assert_eq!(m.update(&mut pool)?.texture_bytes, 0);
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
    queue.submit([]);
    Ok(())
}
