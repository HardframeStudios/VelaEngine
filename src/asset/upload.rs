//! Direct queue writes; feature and adapter checks are shared with KTX2.
use super::*;
use crate::texture::{Texture, TextureError, TextureFormat as F, TextureLayout};
use wgpu as w;

impl ImageHeader {
    /// A suffix is a real smaller allocation, not a sampler LOD restriction.
    /// A BC mip whose logical dimensions aren't block-aligned cannot be a base.
    pub fn layout(self, first: u32) -> Result<TextureLayout, TextureError> {
        let slot = Slot::semantic(self.binding()).ok_or(TextureError::InvalidSize)?;
        let srgb = matches!(slot, Slot::Base | Slot::Emissive);
        let format = match self.profile().ok_or(TextureError::InvalidSize)? {
            Profile::Bc => match slot {
                Slot::Base | Slot::Emissive => F::Bc7RgbaUnormSrgb,
                Slot::Normal => F::Bc5RgUnorm,
                Slot::Orm => F::Bc7RgbaUnorm,
                Slot::Environment => F::Bc6hRgbUfloat,
            },
            _ if slot == Slot::Environment => F::Rgba16Float,
            Profile::Etc2 if srgb => F::Etc2Rgba8UnormSrgb,
            Profile::Etc2 => F::Etc2Rgba8Unorm,
            Profile::Astc => F::Astc {
                block: w::AstcBlock::B4x4,
                channel: if srgb {
                    w::AstcChannel::UnormSrgb
                } else {
                    w::AstcChannel::Unorm
                },
            },
        };
        if first >= self.mip_count() {
            return Err(TextureError::InvalidMipCount);
        }
        Ok(TextureLayout {
            size: w::Extent3d {
                width: self.width >> first,
                height: self.height >> first,
                depth_or_array_layers: self.layers,
            },
            format,
            mip_count: self.mip_count() - first,
        })
    }
}

/// One runtime texture layer to append when uploading a baked asset's material
/// arrays. `levels` must hold every mip largest-first for that single layer.
#[cfg(feature = "pbr")]
#[derive(Clone, Copy, Debug)]
pub struct ExtraLayer<'a> {
    pub slot: Slot,
    pub layout: TextureLayout,
    pub levels: &'a [&'a [u8]],
}

#[cfg(feature = "pbr")]
impl<'a> ExtraLayer<'a> {
    pub fn new(slot: Slot, width: u32, height: u32, format: F, levels: &'a [&'a [u8]]) -> Self {
        Self {
            slot,
            layout: TextureLayout {
                size: w::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                format,
                mip_count: u32::try_from(levels.len()).unwrap_or(u32::MAX),
            },
            levels,
        }
    }
}

impl Image<'_> {
    pub fn upload(&self, device: &w::Device, queue: &w::Queue) -> Result<Texture, TextureError> {
        Texture::upload(device, queue, self.header.layout(0)?, &self.levels)
    }

    /// Upload this baked array plus additional per-layer mip chains directly
    /// into one GPU texture without copying the baked layers on the CPU.
    pub fn upload_with_extra(
        &self,
        device: &w::Device,
        queue: &w::Queue,
        extra: &[&[&[u8]]],
    ) -> Result<Texture, TextureError> {
        Texture::upload_with_extra(device, queue, self.header.layout(0)?, &self.levels, extra)
    }
}

#[cfg(feature = "pbr")]
pub fn scalar_binding(device: &w::Device) -> Result<Texture, TextureError> {
    // No record samples this binding. WebGPU initializes unused texels to zero.
    let (width, format) = if crate::texture::formats::enabled(F::Rgba8Unorm) {
        (1, F::Rgba8Unorm)
    } else {
        (4, F::Bc7RgbaUnorm)
    };
    Texture::allocate(
        device,
        TextureLayout {
            size: w::Extent3d {
                width,
                height: width,
                depth_or_array_layers: 1,
            },
            format,
            mip_count: 1,
        },
    )
}

#[cfg(feature = "pbr")]
impl<N, I> AssetData<N, I> {
    pub fn material_table(
        &self,
        mut resolve: impl FnMut(usize) -> Result<Option<Texture>, TextureError>,
        fallback: impl FnOnce() -> Result<Texture, TextureError>,
    ) -> Result<crate::texture::MaterialTable, TextureError> {
        use crate::texture::{AlphaMode, MaterialTable, PbrMaterial};
        let base = resolve(0)?;
        let has_base = base.is_some();
        let entries: Vec<_> = self
            .materials
            .iter()
            .map(|s| {
                let [base_map, normal_map, orm_map, emissive_map] =
                    s.maps.map(|id| id.checked_sub(1));
                PbrMaterial {
                    base_map: base_map.filter(|id| has_base || id & BUCKET != 0),
                    normal_map,
                    orm_map,
                    emissive_map,
                    normal_scale: s.normal_scale,
                    occlusion_strength: s.occlusion_strength,
                    opacity: s.base[3],
                    alpha: match s.alpha {
                        1 => AlphaMode::Mask(s.cutoff),
                        2 => AlphaMode::Blend,
                        _ => AlphaMode::Opaque,
                    },
                }
            })
            .collect();
        let mut table = MaterialTable::new(
            match base {
                Some(texture) => texture,
                None => fallback()?,
            },
            entries,
        );
        table.normal = resolve(1)?;
        table.orm = resolve(2)?;
        table.emissive = resolve(3)?;
        #[cfg(feature = "texture-buckets")]
        for (i, bucket) in table.buckets.iter_mut().enumerate() {
            *bucket = resolve(i + 5)?;
        }
        Ok(table)
    }
}

impl Asset<'_> {
    /// Inspect the primary and (with `texture-buckets`) secondary resolution
    /// layouts already occupied for a material slot.
    pub fn slot_layouts(&self, slot: Slot) -> Result<[Option<TextureLayout>; 2], TextureError> {
        if slot == Slot::Environment {
            return Err(TextureError::InvalidSize);
        }
        let primary = self.images[slot as usize]
            .as_ref()
            .map(|i| i.header.layout(0))
            .transpose()?;
        #[cfg(feature = "texture-buckets")]
        let secondary = self.images[slot as usize + 5]
            .as_ref()
            .map(|i| i.header.layout(0))
            .transpose()?;
        #[cfg(not(feature = "texture-buckets"))]
        let secondary = None;
        Ok([primary, secondary])
    }

    #[cfg(feature = "pbr")]
    pub fn upload_materials(
        &self,
        device: &w::Device,
        queue: &w::Queue,
    ) -> Result<crate::texture::MaterialTable, TextureError> {
        self.material_table(
            |index| {
                self.images[index]
                    .as_ref()
                    .map(|i| i.upload(device, queue))
                    .transpose()
            },
            || scalar_binding(device),
        )
    }

    /// Upload all baked material arrays and append runtime layers directly into
    /// matching primary or secondary resolution buckets without copying existing
    /// baked mip payloads. Returns the table and one bucket-aware map ID per
    /// entry in `extra`, ready for [`crate::texture::PbrMaterial`].
    #[cfg(feature = "pbr")]
    pub fn upload_materials_with_extra(
        &self,
        device: &w::Device,
        queue: &w::Queue,
        extra: &[ExtraLayer<'_>],
    ) -> Result<(crate::texture::MaterialTable, Vec<u32>), TextureError> {
        let mut existing: [Option<TextureLayout>; IMAGE_SLOTS] = [None; IMAGE_SLOTS];
        for (slot, img) in existing.iter_mut().zip(&self.images) {
            if let Some(img) = img {
                *slot = Some(img.header.layout(0)?);
            }
        }
        let mut planned: [Option<TextureLayout>; IMAGE_SLOTS] = [None; IMAGE_SLOTS];
        let mut counts = [0usize; IMAGE_SLOTS];
        let mut assignments = Vec::with_capacity(extra.len());
        let mut ids = Vec::with_capacity(extra.len());
        let max_layers = device.limits().max_texture_array_layers;
        let same_shape = |a: TextureLayout, b: TextureLayout| {
            a.size.width == b.size.width
                && a.size.height == b.size.height
                && a.format == b.format
                && a.mip_count == b.mip_count
        };
        for layer in extra {
            if layer.slot == Slot::Environment || layer.layout.size.depth_or_array_layers != 1 {
                return Err(TextureError::InvalidSize);
            }
            let fmt = layer.layout.format;
            if matches!(layer.slot, Slot::Normal | Slot::Orm) {
                let min_channels = if layer.slot == Slot::Normal { 2 } else { 3 };
                if fmt.is_srgb() || fmt.components() < min_channels {
                    return Err(TextureError::UnsupportedFormat(fmt));
                }
            }
            if !device.features().contains(fmt.required_features()) {
                return Err(TextureError::UnsupportedFormat(fmt));
            }
            if layer.levels.len() != layer.layout.mip_count as usize {
                return Err(TextureError::InvalidMipCount);
            }
            for (mip, data) in (0..layer.layout.mip_count).zip(layer.levels) {
                layer.layout.level(mip)?.check(data.len() as u64)?;
            }
            let base_slot = layer.slot as usize;
            #[cfg(feature = "texture-buckets")]
            let candidates = [base_slot, base_slot + 5];
            #[cfg(not(feature = "texture-buckets"))]
            let candidates = [base_slot];
            let mut chosen = candidates.into_iter().find(|&b| {
                existing[b]
                    .or(planned[b])
                    .is_some_and(|l| same_shape(l, layer.layout))
            });
            if chosen.is_none() {
                chosen = candidates
                    .into_iter()
                    .find(|&b| existing[b].is_none() && planned[b].is_none());
                if let Some(b) = chosen {
                    planned[b] = Some(layer.layout);
                }
            }
            let binding = match chosen {
                Some(b) => b,
                None => {
                    let format_mismatch = candidates.into_iter().any(|b| {
                        existing[b].or(planned[b]).is_some_and(|l| {
                            l.size.width == layer.layout.size.width
                                && l.size.height == layer.layout.size.height
                                && l.format != layer.layout.format
                        })
                    });
                    return Err(if format_mismatch {
                        TextureError::UnsupportedFormat(layer.layout.format)
                    } else {
                        TextureError::InvalidSize
                    });
                }
            };
            let base_count = self.images[binding].as_ref().map_or(0, |i| i.header.layers);
            let added = u32::try_from(counts[binding]).map_err(|_| TextureError::InvalidSize)?;
            let layer_index = base_count
                .checked_add(added)
                .filter(|&i| i < BUCKET && i < max_layers)
                .ok_or(TextureError::InvalidSize)?;
            counts[binding] += 1;
            assignments.push((binding, layer.levels));
            ids.push(if binding >= 5 {
                layer_index | BUCKET
            } else {
                layer_index
            });
        }
        let mut per_binding: [Vec<&[&[u8]]>; IMAGE_SLOTS] =
            std::array::from_fn(|i| Vec::with_capacity(counts[i]));
        for (binding, levels) in assignments {
            per_binding[binding].push(levels);
        }
        let table = self.material_table(
            |index| {
                if let Some(img) = &self.images[index] {
                    if per_binding[index].is_empty() {
                        img.upload(device, queue).map(Some)
                    } else {
                        img.upload_with_extra(device, queue, &per_binding[index])
                            .map(Some)
                    }
                } else if let Some(layout) = planned[index] {
                    Texture::upload_per_layer(device, queue, layout, &per_binding[index]).map(Some)
                } else {
                    Ok(None)
                }
            },
            || scalar_binding(device),
        )?;
        Ok((table, ids))
    }

    #[cfg(feature = "ibl")]
    pub fn upload_environment(
        &self,
        renderer: &mut crate::lighting::gpu::LitRenderer,
        queue: &w::Queue,
    ) -> Result<bool, TextureError> {
        let Some(image) = &self.images[Slot::Environment as usize] else {
            return Ok(false);
        };
        let texture = image.upload(&renderer.device, queue)?;
        install_environment(
            renderer,
            queue,
            &texture,
            self.diffuse.as_ref().ok_or(TextureError::InvalidSize)?,
        );
        Ok(true)
    }
}

#[cfg(feature = "ibl")]
pub fn install_environment(
    renderer: &mut crate::lighting::gpu::LitRenderer,
    queue: &w::Queue,
    texture: &Texture,
    sh: &[[f32; 4]; 9],
) {
    use crate::lighting::{gpu_ibl::Environment, gpu_layouts::uniform_buffer};
    let env = Environment {
        installed: true,
        cube: texture.texture.create_view(&w::TextureViewDescriptor {
            dimension: Some(w::TextureViewDimension::Cube),
            ..Default::default()
        }),
        uniform: uniform_buffer(&renderer.device, "vela SH", 160),
        max_lod: (texture.texture.mip_level_count() - 1) as f32,
    };
    queue.write_buffer(&env.uniform, 0, bytemuck::bytes_of(sh));
    env.set_orientation(queue, 0., 1.);
    renderer.environment = env;
    renderer.rebuild_bind_groups();
}
