//! Persistent split-sum environment. Changing yaw or intensity writes 16 bytes.
use crate::{gpu::LitRenderer, ibl::Probe};
use wgpu as w;

pub struct Environment {
    pub cube: w::TextureView,
    pub uniform: w::Buffer,
    pub max_lod: f32,
    pub installed: bool,
}

impl Environment {
    pub fn new(device: &w::Device, size: u32) -> Self {
        let levels = size.ilog2() + 1;
        let texture = device.create_texture(&w::TextureDescriptor {
            label: Some("vela GGX environment"),
            size: w::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 6,
            },
            dimension: w::TextureDimension::D2,
            format: w::TextureFormat::Rgba16Float,
            mip_level_count: levels,
            sample_count: 1,
            view_formats: &[],
            usage: w::TextureUsages::TEXTURE_BINDING | w::TextureUsages::COPY_DST,
        });
        let cube = texture.create_view(&w::TextureViewDescriptor {
            dimension: Some(w::TextureViewDimension::Cube),
            ..Default::default()
        });
        Self {
            cube,
            uniform: crate::gpu_layouts::uniform_buffer(device, "vela SH", 160),
            max_lod: (levels - 1) as f32,
            installed: false,
        }
    }

    pub fn set_orientation(&self, queue: &w::Queue, yaw: f32, intensity: f32) {
        if !self.installed {
            return;
        }
        let (s, c) = yaw.sin_cos();
        queue.write_buffer(
            &self.uniform,
            144,
            bytemuck::bytes_of(&[s, c, intensity.max(0.), self.max_lod]),
        );
    }
}

impl LitRenderer {
    /// Install a baked probe. None restores the original hemisphere fallback.
    /// Reject malformed external mip chains before replacing the active probe.
    pub fn set_environment(&mut self, queue: &w::Queue, probe: Option<&Probe>) -> bool {
        if let Some(p) = probe {
            if !p.size.is_power_of_two()
                || p.size > self.device.limits().max_texture_dimension_2d
                || p.texels.len() != 8 * p.size as usize * p.size as usize - 2
            {
                return false;
            }
            let mut env = Environment::new(&self.device, p.size);
            env.installed = true;
            let mut offset = 0;
            for mip in 0..=p.size.ilog2() {
                let side = p.size >> mip;
                let end = offset + 6 * side as usize * side as usize;
                queue.write_texture(
                    w::TexelCopyTextureInfo {
                        mip_level: mip,
                        ..env.cube.texture().as_image_copy()
                    },
                    bytemuck::cast_slice(&p.texels[offset..end]),
                    w::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(side * 8),
                        rows_per_image: Some(side),
                    },
                    w::Extent3d {
                        width: side,
                        height: side,
                        depth_or_array_layers: 6,
                    },
                );
                offset = end;
            }
            queue.write_buffer(&env.uniform, 0, bytemuck::bytes_of(&p.diffuse));
            env.set_orientation(queue, 0., 1.);
            self.environment = env;
        } else {
            self.environment = Environment::new(&self.device, 1);
        }
        self.rebuild_bind_groups();
        true
    }
}
