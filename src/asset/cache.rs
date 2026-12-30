//! CPU content interning. Hashes only select candidates; equality is exact.
//! GPU pools use the resulting Arc identity rather than hashing per frame.
use super::*;
use crate::geometry::Data;
use std::{
    collections::HashMap,
    ops::Range,
    sync::{Arc, Mutex, Weak},
};

pub type CachedAsset = AssetData<Box<str>, Arc<SharedImage>>;

#[derive(Debug)]
pub struct SharedImage {
    pub header: ImageHeader,
    pub file: Arc<Vec<u8>>,
    #[cfg(feature = "range-streaming")]
    pub disk: Option<Arc<super::ranges::Source>>,
    pub levels: Vec<Range<usize>>,
}

impl SharedImage {
    pub fn level(&self, mip: usize) -> Option<&[u8]> {
        self.file.get(self.levels.get(mip)?.clone())
    }
}

/// Four parallel wrapping polynomial hashes. The SIMD and portable paths
/// produce identical little-endian words, including on unaligned files.
pub fn fingerprint(bytes: &[u8]) -> u64 {
    let (blocks, tail) = bytes.as_chunks::<16>();
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let words = {
        use core::arch::aarch64::*;
        // SAFETY: NEON is enabled at compile time. Each unaligned load spans
        // exactly one complete 16-byte block; the destination holds four u32s.
        unsafe {
            let mut h = vdupq_n_u32(0);
            for block in blocks {
                let v = vreinterpretq_u32_u8(vld1q_u8(block.as_ptr()));
                h = veorq_u32(vaddq_u32(vshlq_n_u32::<5>(h), h), v);
            }
            let mut result = [0; 4];
            vst1q_u32(result.as_mut_ptr(), h);
            result
        }
    };
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    let words = {
        use core::arch::x86_64::*;
        // SAFETY: SSE2 is enabled, and loadu/storeu each access exactly 16
        // initialized bytes of the chunk or the four-word output array.
        unsafe {
            let mut h = _mm_setzero_si128();
            for block in blocks {
                let v = _mm_loadu_si128(block.as_ptr().cast());
                h = _mm_xor_si128(_mm_add_epi32(_mm_slli_epi32::<5>(h), h), v);
            }
            let mut result = [0u32; 4];
            _mm_storeu_si128(result.as_mut_ptr().cast(), h);
            result
        }
    };
    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "x86_64", target_feature = "sse2")
    )))]
    let words = {
        let mut h = [0u32; 4];
        for block in blocks {
            for (x, b) in h.iter_mut().zip(block.as_chunks::<4>().0) {
                *x = x.wrapping_mul(33) ^ u32::from_le_bytes(*b);
            }
        }
        h
    };
    words
        .into_iter()
        .map(u64::from)
        .chain(tail.iter().copied().map(u64::from))
        .fold(bytes.len() as u64, |h, v| h.wrapping_mul(0x100000001b3) ^ v)
}

pub struct ResourceCache {
    pub images: Mutex<HashMap<u64, Weak<SharedImage>>>,
    pub meshes: Mutex<HashMap<u64, Weak<Data>>>,
}

impl Default for ResourceCache {
    fn default() -> Self {
        Self {
            images: Mutex::new(HashMap::with_capacity(32)),
            meshes: Mutex::new(HashMap::with_capacity(32)),
        }
    }
}

impl ResourceCache {
    /// Keep texture-dominated files zero-copy. Detach small payloads from
    /// geometry-heavy files so a cached mip cannot pin the entire input.
    pub fn decode(&self, bytes: Vec<u8>) -> Result<CachedAsset, AssetError> {
        let file = Arc::new(bytes);
        let asset = Asset::read(&file)?;
        let texture_bytes: usize = asset
            .images
            .iter()
            .flatten()
            .flat_map(|image| &image.levels)
            .map(|level| level.len())
            .sum();
        let detach = texture_bytes < file.capacity() / 2;
        let images = asset.images.map(|image| {
            image.map(|image| {
                // Binding and layer IDs belong to the material. Only the format
                // matters here: emissive and base both use sRGB BC7.
                let mut header = image.header;
                let binding = header.binding() % 5;
                header.slot = (header.slot & !255)
                    | if binding == Slot::Emissive as usize {
                        0
                    } else {
                        binding as u32
                    };
                let mut levels: Vec<_> = image
                    .levels
                    .iter()
                    .map(|data| {
                        let start = data.as_ptr().addr() - file.as_ptr().addr();
                        start..start + data.len()
                    })
                    .collect();
                let range = levels[0].start..levels[levels.len() - 1].end;
                let offset = range.start;
                let bytes = &file[range];
                let key = fingerprint(bytes) ^ fingerprint(bytemuck::bytes_of(&header));
                let mut cache = self
                    .images
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(found) = cache.get(&key).and_then(Weak::upgrade)
                    && bytemuck::bytes_of(&found.header) == bytemuck::bytes_of(&header)
                    && found
                        .levels
                        .iter()
                        .map(|r| &found.file[r.clone()])
                        .eq(image.levels)
                {
                    return found;
                }
                let payload = if detach {
                    for r in &mut levels {
                        *r = r.start - offset..r.end - offset;
                    }
                    Arc::new(bytes.to_vec())
                } else {
                    Arc::clone(&file)
                };
                let shared = Arc::new(SharedImage {
                    header,
                    levels,
                    file: payload,
                    #[cfg(feature = "range-streaming")]
                    disk: None,
                });
                if cache.len() == cache.capacity() {
                    cache.retain(|_, weak| weak.strong_count() != 0);
                }
                cache.insert(key, Arc::downgrade(&shared));
                shared
            })
        });
        let mut geometries = asset.geometries;
        for mesh in &mut geometries {
            let data = &mesh.0;
            // glTF primitives can share positions and topology but use
            // different UV sets, tangents or vertex colors.
            let mut key = fingerprint(bytemuck::cast_slice(&data.vertices))
                ^ fingerprint(bytemuck::cast_slice(&data.indices)).rotate_left(23);
            for stream in [
                data.attributes.uvs.as_deref().map(bytemuck::cast_slice),
                data.attributes
                    .tangents
                    .as_deref()
                    .map(bytemuck::cast_slice),
                data.attributes.colors.as_deref().map(bytemuck::cast_slice),
                #[cfg(feature = "asset-light")]
                (data.attributes.light_uvs)
                    .as_deref()
                    .map(bytemuck::cast_slice),
            ] {
                key = key.rotate_left(13) ^ stream.map_or(0, fingerprint);
            }
            // Flat and virtual bakes can have identical indexed streams.
            // Include both packed streams here and verify all metadata below.
            if let Some(dag) = mesh.dag() {
                key = key.rotate_left(13)
                    ^ fingerprint(bytemuck::cast_slice(&dag.vert_words))
                    ^ fingerprint(bytemuck::cast_slice(&dag.local_tris)).rotate_left(29);
            }
            let mut cache = self
                .meshes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(other) = cache.get(&key).and_then(Weak::upgrade)
                && same_mesh(data, &other)
            {
                mesh.0 = other;
            } else {
                if cache.len() == cache.capacity() {
                    cache.retain(|_, weak| weak.strong_count() != 0);
                }
                cache.insert(key, Arc::downgrade(data));
            }
        }
        Ok(CachedAsset {
            materials: asset.materials,
            geometries,
            images,
            diffuse: asset.diffuse,
            #[cfg(feature = "asset-light")]
            light: asset.light,
            #[cfg(feature = "asset-scene")]
            components: asset.components,
            nodes: asset
                .nodes
                .into_iter()
                .map(|(n, name)| (n, name.into()))
                .collect(),
        })
    }

    pub fn prune(&self) {
        self.images
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|_, v| v.strong_count() > 0);
        self.meshes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|_, v| v.strong_count() > 0);
    }
}

/// Whether the second UV sets are equal, always so in a build without them.
pub fn same_light_uvs(_a: &Data, _b: &Data) -> bool {
    #[cfg(feature = "asset-light")]
    return _a.attributes.light_uvs == _b.attributes.light_uvs;
    #[cfg(not(feature = "asset-light"))]
    true
}

/// Native assets reconstruct the remaining cluster fields from these streams.
pub fn same_mesh(a: &Data, b: &Data) -> bool {
    let (Some(c), Some(d)) = (&a.clusters, &b.clusters) else {
        return false;
    };
    a.bounds.center == b.bounds.center
        && a.bounds.half_size == b.bounds.half_size
        && a.indices == b.indices
        && bytemuck::cast_slice::<_, u8>(&a.vertices) == bytemuck::cast_slice::<_, u8>(&b.vertices)
        && a.attributes.uvs == b.attributes.uvs
        && a.attributes.colors == b.attributes.colors
        && a.attributes.tangents == b.attributes.tangents
        && same_light_uvs(a, b)
        && c.dag == d.dag
        && c.local_verts == d.local_verts
        && c.local_tris == d.local_tris
        && c.source_triangles == d.source_triangles
        && bytemuck::cast_slice::<_, u8>(&c.gpu_clusters)
            == bytemuck::cast_slice::<_, u8>(&d.gpu_clusters)
}

/// Streams of [`same_mesh`] that only exist with baked light.
pub fn same_light_uvs(_a: &Data, _b: &Data) -> bool {
    #[cfg(feature = "asset-light")]
    return _a.attributes.light_uvs == _b.attributes.light_uvs;
    #[cfg(not(feature = "asset-light"))]
    true
}
