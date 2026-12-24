//! Prototype: baked light of the instances, one group (`@group(3)`) of the prepass.

use bytemuck::{Pod, Zeroable};
use wgpu as w;

/// No layer of the light maps.
pub const NO_LIGHT: u32 = u32::MAX;

/// Row `i` lights instance row `i`; without a row, or with `vertices[3] == 0`, an instance
/// takes the ambient light of the scene.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct BakedInstance {
    pub rect: [f32; 4],
    pub weights: [f32; 4],
    pub layers: [u32; 4],
    pub vertices: [u32; 4],
    pub density: [f32; 4],
}

pub struct BakedLight {
    pub bgl: w::BindGroupLayout,
    pub bg: w::BindGroup,
    #[cfg(feature = "baked-light-resolve")]
    pub resolve_bg: w::BindGroup,
    pub sampler: w::Sampler,
}

impl BakedLight {
    pub fn new(device: &w::Device, queue: &w::Queue) -> Self {
        let bgl = crate::contracts::prepass_contract().create_bind_group_layout(
            device,
            3,
            Some("vela-lighting baked light bgl"),
        );
        let sampler = device.create_sampler(&w::SamplerDescriptor {
            label: Some("vela-lighting baked light"),
            mag_filter: w::FilterMode::Linear,
            min_filter: w::FilterMode::Linear,
            mipmap_filter: w::MipmapFilterMode::Linear,
            ..Default::default()
        });
        // Prototype only: a load for measurements, VELA_BAKED=<maps>,<sets by vertex>.
        let asked = std::env::var("VELA_BAKED").unwrap_or_default();
        let mut asked = asked
            .split(',')
            .filter(|n| !n.is_empty())
            .map(|n| n.parse().unwrap_or(0u32));
        let (maps, sets) = (asked.next(), asked.next().unwrap_or(0));
        let side = if maps.is_some_and(|n| n > 0) { 2048 } else { 1 };
        let texture = Self::maps(device, side, maps.unwrap_or(0).max(1));
        let (rows, words) = if maps.is_some() {
            (1 << 18, 1 << 24)
        } else {
            (1, 1)
        };
        let used = maps.unwrap_or(0);
        let row = BakedInstance {
            rect: [0., 0., 1., 1.],
            weights: [0.25; 4],
            layers: std::array::from_fn(|k| {
                if (k as u32) < used {
                    k as u32
                } else {
                    NO_LIGHT
                }
            }),
            vertices: [0, 1 + sets, sets, maps.map_or(0, |n| n + 1)],
            density: [20., 0., 0., 0.],
        };
        let vertices: Vec<u32> = (0..words as u32)
            .map(|i| i.wrapping_mul(0x9E37_79B1) >> 3)
            .collect();
        let rows = vec![row; rows];
        let bg = Self::bind(
            device,
            queue,
            &bgl,
            &sampler,
            Some(&vertices),
            &rows,
            &texture,
        );
        Self {
            #[cfg(feature = "baked-light-resolve")]
            resolve_bg: Self::bind(
                device,
                queue,
                &crate::passes::vis_resolve_contract().create_bind_group_layout(device, 3, None),
                &sampler,
                None,
                &rows,
                &texture,
            ),
            bgl,
            bg,
            sampler,
        }
    }

    /// Light the instances: words of the vertices, a record per instance row, the maps.
    pub fn set(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        vertices: &[u32],
        rows: &[BakedInstance],
        maps: &w::Texture,
    ) {
        let sampler = &self.sampler;
        #[cfg(feature = "baked-light-resolve")]
        {
            let bgl =
                crate::passes::vis_resolve_contract().create_bind_group_layout(device, 3, None);
            self.resolve_bg = Self::bind(device, queue, &bgl, sampler, None, rows, maps);
        }
        self.bg = Self::bind(
            device,
            queue,
            &self.bgl,
            sampler,
            Some(vertices),
            rows,
            maps,
        );
    }

    pub fn maps(device: &w::Device, side: u32, layers: u32) -> w::Texture {
        device.create_texture(&w::TextureDescriptor {
            label: Some("vela-lighting baked light maps"),
            size: w::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: layers,
            },
            mip_level_count: side.ilog2() + 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: w::TextureFormat::Rgb9e5Ufloat,
            usage: w::TextureUsages::TEXTURE_BINDING | w::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    }

    pub fn bind(
        device: &w::Device,
        queue: &w::Queue,
        bgl: &w::BindGroupLayout,
        sampler: &w::Sampler,
        vertices: Option<&[u32]>,
        instances: &[BakedInstance],
        maps: &w::Texture,
    ) -> w::BindGroup {
        let buffer = |label, bytes: &[u8]| {
            let buffer = device.create_buffer(&w::BufferDescriptor {
                label: Some(label),
                size: bytes.len() as u64,
                usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&buffer, 0, bytes);
            buffer
        };
        let vertices =
            vertices.map(|v| buffer("vela-lighting baked vertices", bytemuck::cast_slice(v)));
        let instances = buffer(
            "vela-lighting baked instances",
            bytemuck::cast_slice(instances),
        );
        let view = maps.create_view(&w::TextureViewDescriptor {
            dimension: Some(w::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let mut entries = Vec::with_capacity(4);
        entries.extend(vertices.as_ref().map(|v| w::BindGroupEntry {
            binding: 0,
            resource: v.as_entire_binding(),
        }));
        entries.extend([
            w::BindGroupEntry {
                binding: 1,
                resource: instances.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 2,
                resource: w::BindingResource::TextureView(&view),
            },
            w::BindGroupEntry {
                binding: 3,
                resource: w::BindingResource::Sampler(sampler),
            },
        ]);
        device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela-lighting baked light"),
            layout: bgl,
            entries: &entries,
        })
    }
}
