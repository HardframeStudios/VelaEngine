//! GPU frustum and projected-size classification. Only compacted ID/tile pairs
//! cross the compute/render boundary. All four indexed draws stay on device.
use super::catalog::{PER_PAGE, SLOTS};
use anyhow::{Context, Result};
use std::sync::{Arc, mpsc};
use vela::{
    asset::{cache::SharedImage, instances::InstanceStream, residency::ResidencyManager},
    gpu::wgpu::{self as w, util::DeviceExt},
    lighting::LightingPipeline,
    prelude::Geometry,
    shader::{self, AttrFormat, ShaderContract, StageMask, VertexAttrSpec, VertexStep},
};

// 128 sectors per major ring plus a co-orbiting fine grid. Compute writes
// max projected diameters AFTER the indirect arguments, including cache misses.
pub const SECTORS: usize = 5 * 128;
pub const ARG_BYTES: u64 = LODS.len() as u64 * 32;
pub const FEEDBACK_BYTES: u64 = ARG_BYTES + SECTORS as u64 * 4;
pub const CAPACITY: u32 = (SLOTS * PER_PAGE) as u32;

// (longitude segments, latitude segments, maximum compacted instances).
// Dense close-ups can overflow a bin; descend a level instead of dropping IDs.
pub const LODS: [(u32, u32, u32); 4] = [
    (4, 2, CAPACITY),
    (7, 4, 65536),
    (14, 9, 8192),
    (40, 26, 1024),
];

pub struct Debris {
    pub classify: w::ComputePipeline,
    pub compute_group: w::BindGroup,
    pub commands: w::Buffer,
    pub visible: w::Buffer,
    pub directions: w::Buffer,
    pub pipeline: w::RenderPipeline,
    pub group: w::BindGroup,
    pub indices: w::Buffer,
    pub depth: w::TextureView,
    pub count: u32,
    pub page_table: w::Buffer,
    pub previous: Vec<u32>,
    pub drawn: u32,
    pub pixels: [u32; SECTORS],
    pub staging: w::Buffer,
    pub pending: Option<u32>,
    pub classified: u32,
    pub tx: mpsc::SyncSender<bool>,
    pub rx: mpsc::Receiver<bool>,
}

impl Debris {
    pub fn new(
        device: &w::Device,
        format: w::TextureFormat,
        depth: &w::TextureView,
        uniform: &w::Buffer,
        pipe: &LightingPipeline,
        stream: &InstanceStream,
    ) -> Result<Self> {
        let mut indices = Vec::with_capacity(
            LODS.iter()
                .map(|(x, y, _)| (x * (y - 1) * 6) as usize)
                .sum(),
        );
        let mut directions = Vec::with_capacity(
            LODS.iter()
                .map(|(x, y, _)| (x * (y - 1) + 2) as usize)
                .sum(),
        );
        let mut args = [[0u32; 8]; LODS.len() + SECTORS / 8];
        let mut base = 0;
        for (level, (x, y, capacity)) in LODS.into_iter().enumerate() {
            let sphere = Geometry::sphere_geometry(1., x, y)?;
            // Five DrawIndexedIndirect arguments followed by the bin's offset,
            // capacity and reservation counter. firstInstance stays zero.
            args[level] = [
                sphere.indices().len() as u32,
                0,
                indices.len() as u32,
                0,
                0,
                base,
                capacity,
                0,
            ];
            base += capacity;
            let first = directions.len() as u16;
            // There are no UVs here. Weld the seam and poles, particularly
            // for the distant octahedra (six vertex invocations, not thirteen).
            indices.extend(sphere.indices().iter().map(|i| {
                let row = i / (x + 1);
                let col = i % (x + 1);
                let index = match row {
                    0 => 0,
                    r if r == y => (y - 1) * x + 1,
                    _ => 1 + (row - 1) * x + col % x,
                };
                first + index as u16
            }));
            for (row, ring) in sphere.vertices().chunks_exact(x as usize + 1).enumerate() {
                let count = if row == 0 || row == y as usize {
                    1
                } else {
                    x as usize
                };
                directions.extend(ring[..count].iter().map(|v| {
                    let [x, y, z] = v.position;
                    [x, y, z, level as f32]
                }));
            }
        }
        let buffer = |label, contents, usage| {
            device.create_buffer_init(&w::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        let indices = buffer(
            "ice facets",
            bytemuck::cast_slice(&indices),
            w::BufferUsages::INDEX,
        );
        let directions = buffer(
            "ice directions",
            bytemuck::cast_slice(&directions),
            w::BufferUsages::VERTEX,
        );
        let commands = buffer(
            "ice draws",
            bytemuck::cast_slice(&args),
            w::BufferUsages::STORAGE
                | w::BufferUsages::INDIRECT
                | w::BufferUsages::COPY_DST
                | w::BufferUsages::COPY_SRC,
        );
        let visible = device.create_buffer(&w::BufferDescriptor {
            label: Some("ice visible IDs"),
            size: u64::from(base) * 8,
            usage: w::BufferUsages::STORAGE | w::BufferUsages::VERTEX,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&w::BufferDescriptor {
            label: Some("ring demand readback"),
            size: FEEDBACK_BYTES,
            usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let page_table = device.create_buffer(&w::BufferDescriptor {
            label: Some("active orbital pages"),
            size: SLOTS as u64 * 4,
            usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (tx, rx) = mpsc::sync_channel(1);
        let contract = ShaderContract::new("ring classification")
            .uniform(0, 0, "cam", StageMask::COMPUTE, Some(112))
            .storage_atomic(0, 1, "commands", StageMask::COMPUTE)
            .storage_rw(0, 2, "visible", StageMask::COMPUTE, Some(8))
            .storage_ro(0, 3, "records", StageMask::COMPUTE, Some(16))
            .storage_ro(0, 4, "orbits", StageMask::COMPUTE, Some(8))
            .storage_ro(0, 5, "pages", StageMask::COMPUTE, Some(4))
            .compute_entry("classify", [128, 1, 1]);
        let compiled = shader::compile_glsl_str(include_str!("debris.glsl"), &[], contract)?;
        let module = shader::create_shader_module(device, &compiled, Some("ring classification"));
        let layout = shader::bind_group_layout_from_contract(device, &compiled.contract, 0, None);
        let pipeline_layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let classify = device.create_compute_pipeline(&w::ComputePipelineDescriptor {
            label: Some("ring classification"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("classify"),
            compilation_options: Default::default(),
            cache: vela::vela_shader::pipeline_cache!(device),
        });
        let compute_group = device.create_bind_group(&w::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: commands.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 2,
                    resource: visible.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 3,
                    resource: pipe.materials.records.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 4,
                    resource: stream.buffer.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 5,
                    resource: page_table.as_entire_binding(),
                },
            ],
        });
        let contract = ShaderContract::new("ring particles")
            .vertex_stream(
                0,
                16,
                VertexStep::Vertex,
                &[VertexAttrSpec {
                    location: 0,
                    offset: 0,
                    format: AttrFormat::Float32x4,
                }],
            )
            .vertex_stream(
                1,
                8,
                VertexStep::Instance,
                &[VertexAttrSpec {
                    location: 1,
                    offset: 0,
                    format: AttrFormat::Uint32x2,
                }],
            )
            .uniform(0, 0, "cam", StageMask::VERTEX_FRAGMENT, Some(112))
            .texture_2d(0, 1, "preview", StageMask::FRAGMENT, false)
            .texture_2d(0, 2, "detail", StageMask::FRAGMENT, false)
            .storage_ro(0, 4, "orbits", StageMask::VERTEX, Some(8))
            .vertex_entry("vertex")
            .fragment_entry("fragment");
        let compiled = shader::compile_glsl_str(include_str!("debris.glsl"), &[], contract)?;
        let module = shader::create_shader_module(device, &compiled, Some("ring particles"));
        let layout = shader::bind_group_layout_from_contract(device, &compiled.contract, 0, None);
        let table = pipe
            .materials
            .table
            .as_ref()
            .context("missing ring textures")?;
        let preview = table.base.texture.create_view(&Default::default());
        let detail = table.buckets[0]
            .as_ref()
            .unwrap_or(&table.base)
            .texture
            .create_view(&Default::default());
        let group = device.create_bind_group(&w::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: w::BindingResource::TextureView(&preview),
                },
                w::BindGroupEntry {
                    binding: 2,
                    resource: w::BindingResource::TextureView(&detail),
                },
                w::BindGroupEntry {
                    binding: 4,
                    resource: stream.buffer.as_entire_binding(),
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&w::RenderPipelineDescriptor {
            label: Some("ring particles"),
            layout: Some(&pipeline_layout),
            vertex: w::VertexState {
                module: &module,
                entry_point: Some("vertex"),
                compilation_options: Default::default(),
                buffers: &[
                    Some(w::VertexBufferLayout {
                        array_stride: 16,
                        step_mode: w::VertexStepMode::Vertex,
                        attributes: &w::vertex_attr_array![0=>Float32x4],
                    }),
                    Some(w::VertexBufferLayout {
                        array_stride: 8,
                        step_mode: w::VertexStepMode::Instance,
                        attributes: &w::vertex_attr_array![1=>Uint32x2],
                    }),
                ],
            },
            fragment: Some(w::FragmentState {
                module: &module,
                entry_point: Some("fragment"),
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            primitive: w::PrimitiveState {
                cull_mode: Some(w::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(w::DepthStencilState {
                format: depth.texture().format(),
                depth_write_enabled: Some(true),
                depth_compare: Some(w::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: vela::vela_shader::pipeline_cache!(device),
        });
        Ok(Self {
            classify,
            compute_group,
            commands,
            visible,
            directions,
            pipeline,
            group,
            indices,
            depth: depth.clone(),
            count: 0,
            page_table,
            previous: Vec::with_capacity(SLOTS),
            drawn: 0,
            pixels: [0; SECTORS],
            staging,
            pending: None,
            classified: 0,
            tx,
            rx,
        })
    }

    pub fn bind_pages(&mut self, queue: &w::Queue, stream: &mut InstanceStream) {
        // Priority changes must not cause page-table churn in a stationary set.
        stream.active.sort_unstable();
        self.count = (stream.active.len() * PER_PAGE) as u32;
        if self.previous != stream.active {
            if self.count != 0 {
                queue.write_buffer(&self.page_table, 0, bytemuck::cast_slice(&stream.active));
            }
            self.previous.clone_from(&stream.active);
        }
    }

    /// Reuse the last complete feedback while the next readback is in flight.
    /// Never block the renderer or let a missed poll expire the working set.
    pub fn request(
        &mut self,
        manager: &mut ResidencyManager,
        images: &[Arc<SharedImage>],
    ) -> Result<()> {
        if let Ok(mapped) = self.rx.try_recv()
            && let Some(count) = self.pending.take()
            && mapped
        {
            self.classified = count;
            {
                let bytes = self.staging.get_mapped_range(..)?;
                let words: &[u32] = bytemuck::cast_slice(&bytes);
                let (args, demand) = words.split_at(LODS.len() * 8);
                self.drawn = args.as_chunks::<8>().0.iter().map(|a| a[1]).sum();
                self.pixels.copy_from_slice(demand);
            }
            self.staging.unmap();
        }
        for (&diameter, image) in self.pixels.iter().zip(images) {
            if diameter != 0 {
                manager.request_projected(image, diameter);
                // Each sector shades hundreds of bodies. Weight admission by
                // aggregate coverage, not the resolution of one giant rock.
                manager.request(image, 1, diameter.saturating_mul(32));
            }
        }
        Ok(())
    }

    pub fn draw(&mut self, encoder: &mut w::CommandEncoder, view: &w::TextureView) {
        encoder.clear_buffer(&self.commands, ARG_BYTES, None);
        for lod in 0..LODS.len() as u64 {
            encoder.clear_buffer(&self.commands, lod * 32 + 4, Some(4));
            encoder.clear_buffer(&self.commands, lod * 32 + 28, Some(4));
        }
        if self.count != 0 {
            let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor::default());
            pass.set_pipeline(&self.classify);
            pass.set_bind_group(0, &self.compute_group, &[]);
            pass.dispatch_workgroups(self.count.div_ceil(128), 1, 1);
        }
        if self.pending.is_none() {
            encoder.copy_buffer_to_buffer(&self.commands, 0, &self.staging, 0, FEEDBACK_BYTES);
            let tx = self.tx.clone();
            encoder.map_buffer_on_submit(&self.staging, w::MapMode::Read, .., move |result| {
                let _ = tx.try_send(result.is_ok());
            });
            self.pending = Some(self.count);
        }
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("ring particles"),
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load: w::LoadOp::Load,
                    store: w::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                view: &self.depth,
                depth_ops: Some(w::Operations {
                    load: w::LoadOp::Load,
                    store: w::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.set_index_buffer(self.indices.slice(..), w::IndexFormat::Uint16);
        pass.set_vertex_buffer(0, self.directions.slice(..));
        let mut base = 0;
        for (lod, (_, _, capacity)) in LODS.into_iter().enumerate() {
            let end = base + u64::from(capacity) * 8;
            pass.set_vertex_buffer(1, self.visible.slice(base..end));
            pass.draw_indexed_indirect(&self.commands, lod as u64 * 32);
            base = end;
        }
    }
}
