//! Queue writes accept tight block rows; no CPU repacking or 256-byte padding.
use crate::{MipLayout, TextureError, TextureLayout};
use wgpu as w;

#[derive(Clone, Debug)]
pub struct Texture {
    pub texture: w::Texture,
    /// Always a D2Array, including single-image textures.
    pub view: w::TextureView,
    pub sampler: w::Sampler,
}

impl Texture {
    /// Upload precomputed levels from largest to smallest. Never generates mips.
    pub fn upload(
        device: &w::Device,
        queue: &w::Queue,
        layout: TextureLayout,
        levels: &[impl AsRef<[u8]>],
    ) -> Result<Self, TextureError> {
        if levels.len() != layout.mip_count as usize {
            return Err(TextureError::InvalidMipCount);
        }
        for (mip, data) in (0..layout.mip_count).zip(levels) {
            layout.level(mip)?.check(data.as_ref().len() as u64)?;
        }
        let result = Self::allocate(device, layout)?;
        for (mip, data) in (0..layout.mip_count).zip(levels) {
            result.write(queue, layout.level(mip)?, data.as_ref());
        }
        Ok(result)
    }

    pub fn allocate(device: &w::Device, layout: TextureLayout) -> Result<Self, TextureError> {
        layout.level(0)?;
        let TextureLayout {
            size,
            format,
            mip_count,
        } = layout;
        let limits = device.limits();
        if size.width.max(size.height) > limits.max_texture_dimension_2d
            || size.depth_or_array_layers > limits.max_texture_array_layers
        {
            return Err(TextureError::InvalidSize);
        }
        if !device.features().contains(format.required_features()) {
            return Err(TextureError::UnsupportedFormat(format));
        }
        let texture = device.create_texture(&w::TextureDescriptor {
            label: Some("vela texture"),
            size,
            format,
            dimension: w::TextureDimension::D2,
            mip_level_count: mip_count,
            sample_count: 1,
            usage: w::TextureUsages::TEXTURE_BINDING
                | w::TextureUsages::COPY_DST
                | if cfg!(feature = "copy-source") {
                    w::TextureUsages::COPY_SRC
                } else {
                    w::TextureUsages::empty()
                },
            view_formats: &[],
        });
        let view = texture.create_view(&w::TextureViewDescriptor {
            dimension: Some(w::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let sampler = device.create_sampler(&w::SamplerDescriptor {
            address_mode_u: w::AddressMode::Repeat,
            address_mode_v: w::AddressMode::Repeat,
            mag_filter: w::FilterMode::Linear,
            min_filter: w::FilterMode::Linear,
            mipmap_filter: w::MipmapFilterMode::Linear,
            ..Default::default()
        });
        Ok(Self {
            texture,
            view,
            sampler,
        })
    }

    /// Write one validated level of this texture (all layers).
    pub fn write(&self, queue: &w::Queue, level: MipLayout, data: &[u8]) {
        queue.write_texture(
            w::TexelCopyTextureInfo {
                mip_level: level.mip,
                ..self.texture.as_image_copy()
            },
            data,
            w::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(level.bytes_per_row),
                rows_per_image: Some(level.rows_per_image),
            },
            level.physical,
        );
    }
}
