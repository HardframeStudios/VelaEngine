//! Persistent virtual layers: page BC7 or ASTC 4×4 tiles into two single-slice atlases.
//! The pack is immutable, so replacing a source tail never invalidates a tile
//! copied from the same image and mip. No resident texture handles are pinned.
use super::{TEXTURES, image_header};
use anyhow::{Context, Result, ensure};
use std::sync::Arc;
use vela::{
    asset::{BUCKET, Profile, cache::SharedImage, residency::ResidencyManager},
    gpu::wgpu as w,
    lighting::LightingPipeline,
    texture::{AlphaMode, MaterialTable, PbrMaterial, Texture, TextureLayout, pbr::TILE_SHIFT},
};

pub const SIDE: [u32; 2] = [4, 32];

pub struct DisplayArrays {
    pub free: [Vec<u32>; 2],
    pub layers: [u32; 2],
    pub generation: Option<u64>,
    pub slots: Vec<[Option<u32>; 2]>,
    pub copies: usize,
    pub scratch: w::Buffer,
    pub packed: Vec<[u32; 8]>,
}

impl DisplayArrays {
    pub fn new(
        manager: &mut ResidencyManager,
        pipe: &mut LightingPipeline,
        profile: Profile,
    ) -> Result<Self> {
        // Both compressed formats have the same 4x4, 16-byte block footprint.
        let header = image_header(profile);
        ensure!(header.block() == (4, 16), "invalid display block footprint");
        let format = header.layout(0)?.format;
        let cap = manager.budget.texture_bytes.saturating_sub(16);
        manager.detail_side = Some(SIDE[1]);
        ensure!(
            cap >= 64,
            "need 48 bytes for a compressed tail, 16 for its display tile and 16 for staging"
        );
        // A 32px compressed tail needs 1392 bytes including its smaller levels.
        // Reserve a 1024-byte tile for every such tail that could possibly
        // fit, then a 16-byte tile for every remaining 48-byte minimum tail.
        // Neither visibility order nor cold entries can starve a visible map.
        let limit = manager.device.limits().max_texture_dimension_2d;
        let shape = |side: u32, count: u32| {
            let cols = count.div_ceil(limit / side).max(1);
            (cols, count.div_ceil(cols))
        };
        let detail = (cap / (1392 + 1024)).min(TEXTURES as u64) as u32;
        let (cols, rows) = shape(SIDE[1], detail);
        let remaining = cap - u64::from(cols * rows) * 1024;
        let previews = (remaining.saturating_add(16) / 64).min(TEXTURES as u64) as u32;
        let mut allocate = |side: u32, count: u32| -> Result<Texture> {
            let (cols, rows) = shape(side, count);
            let layout = TextureLayout {
                size: w::Extent3d {
                    width: cols * side,
                    height: rows * side,
                    depth_or_array_layers: 1,
                },
                mip_count: 1,
                format,
            };
            manager.display_bytes += layout.level(0)?.bytes as u64;
            Ok(Texture::allocate(&manager.device, layout)?)
        };
        let base = allocate(SIDE[0], previews)?;
        // A missing preview has no coverage in either the depth or the color
        // pass. Never display a scalar placeholder while disk reads are pending.
        let missing = PbrMaterial {
            alpha: AlphaMode::Mask(0.5),
            opacity: 0.,
            ..Default::default()
        };
        let mut table = MaterialTable::new(base, vec![missing; TEXTURES]);
        if detail != 0 {
            table.buckets[0] = Some(allocate(SIDE[1], detail)?);
        }
        let packed = vec![table.pack(missing); TEXTURES];
        pipe.set_materials(table)?;
        manager.display_bytes += 16;
        let scratch = manager.device.create_buffer(&w::BufferDescriptor {
            label: Some("compressed tile staging"),
            size: 16,
            usage: w::BufferUsages::COPY_SRC | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Self {
            scratch,
            slots: vec![[None; 2]; TEXTURES],
            free: [previews, detail].map(|n| (0..n).rev().collect()),
            layers: [0; 2],
            generation: None,
            copies: 0,
            packed,
        })
    }

    pub fn bind(
        &mut self,
        pipe: &mut LightingPipeline,
        manager: &ResidencyManager,
        images: &[Arc<SharedImage>],
    ) -> Result<()> {
        self.copies = 0;
        if self.generation == Some(manager.generation) {
            return Ok(());
        }
        let table = pipe
            .materials
            .table
            .as_mut()
            .context("missing display atlases")?;
        // Keep the original preview through promotion and through disk
        // faults during demotion. An admitted pending allocation also costs
        // at least 48 bytes, so it has room in the preview reservation.
        for (image, slots) in images.iter().zip(&mut self.slots) {
            let admitted = manager.entries.get(&Arc::as_ptr(image).addr());
            let detail = admitted
                .and_then(|e| e.active.as_ref())
                .is_some_and(|a| a.texture.texture.width() >= SIDE[1]);
            for (bucket, keep) in [admitted.is_some(), detail].into_iter().enumerate() {
                if !keep && let Some(tile) = slots[bucket].take() {
                    self.free[bucket].push(tile);
                }
            }
        }
        let mut encoder = None;
        self.layers.fill(0);
        let mut dirty = None;
        let mut bridging = false;
        for (id, image) in images.iter().enumerate() {
            let slots = &mut self.slots[id];
            if let Some(src) = manager.texture(image) {
                let width = src.texture.width();
                let finest = usize::from(width >= SIDE[1]);
                self.layers[finest] += 1;
                for (bucket, slot) in slots[..=finest].iter_mut().enumerate() {
                    if slot.is_some() {
                        continue;
                    }
                    let tile = self.free[bucket]
                        .pop()
                        .context("display reservation exhausted")?;
                    let side = SIDE[bucket];
                    let atlas = if bucket == 0 {
                        &table.base
                    } else {
                        table.buckets[0].as_ref().context("missing detail atlas")?
                    };
                    let cols = atlas.texture.width() / side;
                    let copy = encoder.get_or_insert_with(|| {
                        manager.device.create_command_encoder(&Default::default())
                    });
                    let from = w::TexelCopyTextureInfo {
                        mip_level: (width / side).ilog2(),
                        ..src.texture.as_image_copy()
                    };
                    let to = w::TexelCopyTextureInfo {
                        origin: w::Origin3d {
                            x: tile % cols * side,
                            y: tile / cols * side,
                            z: 0,
                        },
                        ..atlas.texture.as_image_copy()
                    };
                    let extent = w::Extent3d {
                        width: side,
                        height: side,
                        depth_or_array_layers: 1,
                    };
                    if bucket == 0 {
                        // On Metal a whole one-block compressed texture blit can land
                        // at (0,0) regardless of the destination origin. Copy
                        // through one ordered GPU block; no CPU round trip.
                        let block = w::TexelCopyBufferInfo {
                            buffer: &self.scratch,
                            layout: Default::default(),
                        };
                        copy.copy_texture_to_buffer(from, block, extent);
                        copy.copy_buffer_to_texture(block, to, extent);
                    } else {
                        copy.copy_texture_to_texture(from, to, extent);
                    }
                    *slot = Some(tile);
                    self.copies += 1;
                }
            } else if slots[0].is_some() {
                bridging = true;
            }
            let entry = &mut table.entries[id];
            let bucket = usize::from(slots[1].is_some());
            entry.base_map = slots[bucket].map(|tile| {
                tile | (SIDE[bucket].ilog2() << TILE_SHIFT) | if bucket == 1 { BUCKET } else { 0 }
            });
            entry.opacity = f32::from(entry.base_map.is_some());
            let record = table.pack(table.entries[id]);
            if self.packed[id] != record {
                self.packed[id] = record;
                dirty.get_or_insert(id);
            } else if let Some(first) = dirty.take() {
                manager.queue.write_buffer(
                    &pipe.materials.records,
                    (first as u64 + 1) * 32,
                    bytemuck::cast_slice(&self.packed[first..id]),
                );
            }
        }
        if let Some(first) = dirty {
            manager.queue.write_buffer(
                &pipe.materials.records,
                (first as u64 + 1) * 32,
                bytemuck::cast_slice(&self.packed[first..]),
            );
        }
        ensure!(
            self.layers.iter().sum::<u32>() as usize == manager.stats.resident,
            "unbound resident texture"
        );
        if let Some(encoder) = encoder {
            manager.queue.submit([encoder.finish()]);
        }
        // Pending uploads may be cancelled without changing the active set.
        self.generation = (!bridging).then_some(manager.generation);
        Ok(())
    }
}
