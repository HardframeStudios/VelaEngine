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

impl Image<'_> {
    pub fn upload(&self, device: &w::Device, queue: &w::Queue) -> Result<Texture, TextureError> {
        Texture::upload(device, queue, self.header.layout(0)?, &self.levels)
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
