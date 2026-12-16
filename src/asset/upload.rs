//! Direct queue writes; feature and adapter checks are shared with KTX2.
use super::*;
use crate::texture::{Texture, TextureError, TextureFormat as F, TextureLayout};
use wgpu as w;

impl Image<'_> {
    pub fn upload(&self, device: &w::Device, queue: &w::Queue) -> Result<Texture, TextureError> {
        let h = self.header;
        let format = match Slot::ALL
            .get(h.slot as usize)
            .ok_or(TextureError::InvalidSize)?
        {
            Slot::Base | Slot::Emissive => F::Bc7RgbaUnormSrgb,
            Slot::Normal => F::Bc5RgUnorm,
            Slot::Orm => F::Bc7RgbaUnorm,
            Slot::Environment => F::Bc6hRgbUfloat,
        };
        Texture::upload(
            device,
            queue,
            TextureLayout {
                size: w::Extent3d {
                    width: h.width,
                    height: h.height,
                    depth_or_array_layers: h.layers,
                },
                format,
                mip_count: h.mip_count(),
            },
            &self.levels,
        )
    }
}

impl Asset<'_> {
    #[cfg(feature = "pbr")]
    pub fn upload_materials(
        &self,
        device: &w::Device,
        queue: &w::Queue,
    ) -> Result<crate::texture::MaterialTable, TextureError> {
        use crate::texture::{AlphaMode, MaterialTable, PbrMaterial};
        let map = |slot: Slot| {
            self.images[slot as usize]
                .as_ref()
                .map(|i| i.upload(device, queue))
                .transpose()
        };
        let base = match map(Slot::Base)? {
            Some(base) => base,
            // The table requires a binding even for scalar-only materials. No entry samples this layer.
            None if crate::texture::formats::enabled(F::Rgba8Unorm) => Texture::upload(
                device,
                queue,
                TextureLayout {
                    size: w::Extent3d::default(),
                    format: F::Rgba8Unorm,
                    mip_count: 1,
                },
                &[[255; 4]],
            )?,
            None => Texture::upload(
                device,
                queue,
                TextureLayout {
                    size: w::Extent3d {
                        width: 4,
                        height: 4,
                        depth_or_array_layers: 1,
                    },
                    format: F::Bc7RgbaUnorm,
                    mip_count: 1,
                },
                &[[0x40; 16]],
            )?,
        };
        let entries = self
            .materials
            .iter()
            .map(|s| {
                let [base_map, normal_map, orm_map, emissive_map] =
                    s.maps.map(|id| id.checked_sub(1));
                PbrMaterial {
                    base_map,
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
        Ok(MaterialTable {
            base,
            normal: map(Slot::Normal)?,
            orm: map(Slot::Orm)?,
            emissive: map(Slot::Emissive)?,
            entries,
        })
    }

    /// Install the full compressed cube and SH without a CPU transcode. Missing
    /// probes leave the current lighting untouched, as do unsupported formats.
    #[cfg(feature = "ibl")]
    pub fn upload_environment(
        &self,
        renderer: &mut crate::lighting::gpu::LitRenderer,
        queue: &w::Queue,
    ) -> Result<bool, TextureError> {
        use crate::lighting::{gpu_ibl::Environment, gpu_layouts::uniform_buffer};
        let Some(image) = &self.images[Slot::Environment as usize] else {
            return Ok(false);
        };
        let sh = self.diffuse.as_ref().ok_or(TextureError::InvalidSize)?;
        let texture = image.upload(&renderer.device, queue)?.texture;
        let env = Environment {
            cube: texture.create_view(&w::TextureViewDescriptor {
                dimension: Some(w::TextureViewDimension::Cube),
                ..Default::default()
            }),
            uniform: uniform_buffer(&renderer.device, "vela SH", 160),
            max_lod: (texture.mip_level_count() - 1) as f32,
        };
        queue.write_buffer(&env.uniform, 0, bytemuck::bytes_of(sh));
        env.set_orientation(queue, 0., 1.);
        renderer.environment = env;
        renderer.rebuild_bind_groups();
        Ok(true)
    }
}
