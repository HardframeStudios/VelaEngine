//! Optional live SCI post-process. Input and output stay in display RGB;
//! the HUD is drawn afterwards. L bypasses the entire experiment, including
//! readback. The native control uses the very same learned weights on wgpu.
#[path = "exposure/link.rs"]
pub mod link;

use anyhow::{Result, ensure};
use link::Link;
use vela::{
    devtools::json,
    glam::Mat4,
    gpu::wgpu::{self as w, BindingResource as Resource, util::DeviceExt},
    lighting::{
        LightingPipeline,
        gpu_layouts::{create_compute_pipeline, create_resolve_pipeline},
        gpu_timers::SLOT_POST,
    },
    vela_shader::{
        ShaderContract, StageMask, StorageFormat, StorageTextureAccess, compile_glsl_str,
    },
};

pub const WIDTH: u32 = 320;
pub const HEIGHT: u32 = 180;
pub const SIZE: w::Extent3d = w::Extent3d {
    width: WIDTH,
    height: HEIGHT,
    depth_or_array_layers: 1,
};

#[derive(Clone, Debug)]
pub enum Source {
    Stream { request: String, sync: bool },
    Device(String),
    Table(String),
}

pub enum Method {
    Stream {
        link: Link,
        sync: bool,
    },
    Device {
        pipeline: w::ComputePipeline,
        layers: Vec<w::BindGroup>,
        lookup: bool,
    },
}

pub struct Frame {
    pub color: w::TextureView,
    pub depth: w::TextureView,
    pub warp: w::Buffer,
    pub pack: w::BindGroup,
    pub composite: w::BindGroup,
}

pub struct Effect {
    pub enabled: bool,
    pub method: Method,
    pub pack: w::ComputePipeline,
    pub composite: w::RenderPipeline,
    pub small: w::Texture,
    pub light: w::Texture,
    pub frame: Frame,
    pub source_clip: Mat4,
    pub pending_clip: Mat4,
    pub count: u64,
    pub predictions: u64,
    pub source_frame: u64,
    pub samples: Vec<f64>,
    pub ages: Vec<f64>,
    pub warmup: u64,
}

pub fn bind<const N: usize>(
    device: &w::Device,
    layout: &w::BindGroupLayout,
    resources: [Resource<'_>; N],
) -> w::BindGroup {
    let entries: [_; N] = std::array::from_fn(|i| w::BindGroupEntry {
        binding: i as u32,
        resource: resources[i].clone(),
    });
    device.create_bind_group(&w::BindGroupDescriptor {
        label: Some("SCI"),
        layout,
        entries: &entries,
    })
}

pub fn compute(
    device: &w::Device,
    source: &str,
    contract: ShaderContract,
    entry: &'static str,
) -> Result<w::ComputePipeline> {
    let shader = compile_glsl_str(source, &[], contract.compute_entry(entry, [8, 8, 1]))?;
    let layout = shader.contract.create_bind_group_layout(device, 0, None);
    Ok(create_compute_pipeline(
        device,
        entry,
        &layout,
        &shader.create_shader_module(device, None),
        entry,
    ))
}

pub fn image(device: &w::Device, format: w::TextureFormat) -> w::Texture {
    device.create_texture(&w::TextureDescriptor {
        label: Some("SCI field"),
        size: SIZE,
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format,
        usage: w::TextureUsages::TEXTURE_BINDING
            | w::TextureUsages::STORAGE_BINDING
            | w::TextureUsages::COPY_SRC
            | w::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

impl Method {
    /// Baked on a CPU or NPU. RGB varies along X/Y/Z; FP16 alpha is padding.
    pub fn table(
        device: &w::Device,
        queue: &w::Queue,
        path: &str,
        small: &w::Texture,
        light: &w::Texture,
    ) -> Result<Self> {
        const N: u32 = 16;
        let bytes = std::fs::read(path)?;
        ensure!(
            bytes.len() == 4 + (N * N * N * 8) as usize
                && bytes.starts_with(b"SCL1")
                && bytes[4..]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .all(|v| u16::from_le_bytes(*v) <= 0x3c00),
            "bad SCI response table"
        );
        let table = device.create_texture_with_data(
            queue,
            &w::TextureDescriptor {
                label: Some("SCI RGB response"),
                size: w::Extent3d {
                    width: N,
                    height: N,
                    depth_or_array_layers: N,
                },
                dimension: w::TextureDimension::D3,
                mip_level_count: 1,
                sample_count: 1,
                format: w::TextureFormat::Rgba16Float,
                usage: w::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            w::util::TextureDataOrder::LayerMajor,
            &bytes[4..],
        );
        let sampler = device.create_sampler(&w::SamplerDescriptor {
            mag_filter: w::FilterMode::Linear,
            min_filter: w::FilterMode::Linear,
            ..Default::default()
        });
        let cs = StageMask::COMPUTE;
        let pipeline = compute(
            device,
            include_str!("exposure/lut.glsl"),
            ShaderContract::new("SCI table")
                .texture_2d(0, 0, "source", cs, false)
                .texture_3d(0, 1, "response", cs, true)
                .sampler(0, 2, "trilinear", cs)
                .storage_texture_2d(
                    0,
                    3,
                    "dest",
                    cs,
                    StorageFormat::Rgba16Float,
                    StorageTextureAccess::WriteOnly,
                ),
            "sci_table",
        )?;
        let group = bind(
            device,
            &pipeline.get_bind_group_layout(0),
            [
                Resource::TextureView(&small.create_view(&Default::default())),
                Resource::TextureView(&table.create_view(&Default::default())),
                Resource::Sampler(&sampler),
                Resource::TextureView(&light.create_view(&Default::default())),
            ],
        );
        Ok(Self::Device {
            pipeline,
            layers: vec![group],
            lookup: true,
        })
    }

    pub fn new(
        device: &w::Device,
        queue: &w::Queue,
        source: &Source,
        small: &w::Texture,
        light: &w::Texture,
    ) -> Result<Self> {
        let path = match source {
            Source::Device(path) => path,
            Source::Table(path) => return Self::table(device, queue, path, small, light),
            Source::Stream { request, sync } => {
                return Ok(Self::Stream {
                    link: Link::new(device, request)?,
                    sync: *sync,
                });
            }
        };
        let cs = StageMask::COMPUTE;
        // 27 columns and a bias per 3x3 RGB convolution, all padded to vec4.
        const BYTES: usize = 28 * 16;
        let weights = std::fs::read(path)?;
        ensure!(
            weights.len() == 4 + 3 * BYTES && weights.starts_with(b"SCI1"),
            "bad SCI kernels"
        );
        let pipeline = compute(
            device,
            include_str!("exposure/conv.glsl"),
            ShaderContract::new("SCI convolution")
                .texture_2d(0, 0, "source", cs, false)
                .uniform(0, 1, "kernel", cs, Some(BYTES as u64))
                .storage_texture_2d(
                    0,
                    2,
                    "dest",
                    cs,
                    StorageFormat::Rgba16Float,
                    StorageTextureAccess::WriteOnly,
                ),
            "sci_conv",
        )?;
        let layout = pipeline.get_bind_group_layout(0);
        let first = image(device, w::TextureFormat::Rgba16Float);
        let sum = image(device, w::TextureFormat::Rgba16Float);
        let mut layers = Vec::with_capacity(3);
        for ((input, output), params) in [(small, &first), (&first, &sum), (&sum, light)]
            .into_iter()
            .zip(weights[4..].as_chunks::<BYTES>().0)
        {
            let kernel = device.create_buffer_init(&w::util::BufferInitDescriptor {
                label: Some("SCI weights"),
                contents: params,
                usage: w::BufferUsages::UNIFORM,
            });
            let src = input.create_view(&Default::default());
            let dst = output.create_view(&Default::default());
            layers.push(bind(
                device,
                &layout,
                [
                    Resource::TextureView(&src),
                    kernel.as_entire_binding(),
                    Resource::TextureView(&dst),
                ],
            ));
        }
        Ok(Self::Device {
            pipeline,
            layers,
            lookup: false,
        })
    }
}

impl Frame {
    pub fn new(
        device: &w::Device,
        pack: &w::ComputePipeline,
        composite: &w::RenderPipeline,
        small: &w::Texture,
        light: &w::Texture,
        format: w::TextureFormat,
        depth: &w::TextureView,
    ) -> Self {
        let size = depth.texture().size();
        let raw = format.remove_srgb_suffix();
        let frame = device.create_texture(&w::TextureDescriptor {
            label: Some("SCI before HUD"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format,
            usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::TEXTURE_BINDING,
            view_formats: &[raw],
        });
        let rgb = frame.create_view(&w::TextureViewDescriptor {
            format: Some(raw),
            ..Default::default()
        });
        let sampler = device.create_sampler(&w::SamplerDescriptor {
            mag_filter: w::FilterMode::Linear,
            min_filter: w::FilterMode::Linear,
            ..Default::default()
        });
        let warp = device.create_buffer(&w::BufferDescriptor {
            label: Some("SCI reprojection"),
            size: 64,
            mapped_at_creation: false,
            usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
        });
        let pack = bind(
            device,
            &pack.get_bind_group_layout(0),
            [
                Resource::TextureView(&rgb),
                Resource::Sampler(&sampler),
                Resource::TextureView(&small.create_view(&Default::default())),
            ],
        );
        let composite = bind(
            device,
            &composite.get_bind_group_layout(0),
            [
                Resource::TextureView(&rgb),
                Resource::Sampler(&sampler),
                Resource::TextureView(&light.create_view(&Default::default())),
                Resource::TextureView(depth),
                warp.as_entire_binding(),
            ],
        );
        Self {
            color: frame.create_view(&Default::default()),
            depth: depth.clone(),
            warp,
            pack,
            composite,
        }
    }
}

impl Effect {
    pub fn new(
        device: &w::Device,
        queue: &w::Queue,
        format: w::TextureFormat,
        depth: &w::TextureView,
        source: &Source,
        opts: &crate::Options,
    ) -> Result<Self> {
        ensure!(format.is_srgb(), "SCI needs an sRGB frame");
        let cs = StageMask::COMPUTE;
        let fs = StageMask::FRAGMENT;
        let pack = compute(
            device,
            include_str!("exposure/pack.glsl"),
            ShaderContract::new("SCI input")
                .texture_2d(0, 0, "frame_rgb", cs, true)
                .sampler(0, 1, "linear_sampler", cs)
                .storage_texture_2d(
                    0,
                    2,
                    "reduced",
                    cs,
                    StorageFormat::Rgba8Unorm,
                    StorageTextureAccess::WriteOnly,
                ),
            "sci_pack",
        )?;
        let shader = compile_glsl_str(
            include_str!("exposure/resolve.glsl"),
            &[],
            ShaderContract::new("SCI display")
                .texture_2d(0, 0, "frame_rgb", fs, false)
                .sampler(0, 1, "linear_sampler", fs)
                .texture_2d(0, 2, "light", fs, true)
                .texture_2d(0, 3, "depth_tex", fs, false)
                .uniform(0, 4, "warp", fs, Some(64))
                .vertex_entry("resolve_vs")
                .fragment_entry("resolve_fs"),
        )?;
        let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("SCI display"),
            bind_group_layouts: &[Some(
                &shader.contract.create_bind_group_layout(device, 0, None),
            )],
            immediate_size: 0,
        });
        let composite = create_resolve_pipeline(
            device,
            &layout,
            &shader.create_shader_module(device, None),
            format,
        );
        let small = image(device, w::TextureFormat::Rgba8Unorm);
        let light = image(device, w::TextureFormat::Rgba16Float);
        let method = Method::new(device, queue, source, &small, &light)?;
        let frame = Frame::new(device, &pack, &composite, &small, &light, format, depth);
        let cap = if opts.benchmark {
            opts.frames.unwrap_or(90).max(16) as usize
        } else {
            0
        };
        Ok(Self {
            enabled: true,
            method,
            pack,
            composite,
            small,
            light,
            frame,
            count: 0,
            predictions: 0,
            source_frame: 0,
            source_clip: Mat4::IDENTITY,
            pending_clip: Mat4::IDENTITY,
            samples: Vec::with_capacity(cap),
            ages: Vec::with_capacity(cap),
            warmup: u64::from(opts.warmup),
        })
    }

    pub fn prepare(&mut self, device: &w::Device, pipeline: &LightingPipeline) -> &w::TextureView {
        let depth = pipeline.depth_view();
        if depth != &self.frame.depth {
            self.frame = Frame::new(
                device,
                &self.pack,
                &self.composite,
                &self.small,
                &self.light,
                self.frame.color.texture().format(),
                depth,
            );
        }
        &self.frame.color
    }

    pub fn mode(&self) -> &'static str {
        match &self.method {
            Method::Device { lookup: true, .. } => "lut",
            Method::Device { .. } => "gpu",
            Method::Stream { sync: true, .. } => "sync",
            Method::Stream { .. } => "async",
        }
    }

    pub fn apply(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
        target: &w::TextureView,
        pipeline: &mut LightingPipeline,
    ) -> Result<()> {
        let clip = pipeline.frame_clip;
        let timers = &mut pipeline.renderer.timers;
        self.count += 1;
        if let Method::Stream { link, sync: false } = &mut self.method
            && link.receive(queue, &self.light, false)?
        {
            self.source_frame = link.submitted;
            self.source_clip = self.pending_clip;
            self.predictions += 1;
        }
        let ready = match &self.method {
            Method::Device { .. } => true,
            Method::Stream { link, .. } => link.idle.is_some(),
        };
        if ready {
            let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                label: Some("SCI input and optional GPU network"),
                timestamp_writes: timers.as_mut().and_then(|t| t.compute_writes(SLOT_POST)),
            });
            pass.set_pipeline(&self.pack);
            pass.set_bind_group(0, &self.frame.pack, &[]);
            pass.dispatch_workgroups(WIDTH.div_ceil(8), HEIGHT.div_ceil(8), 1);
            if let Method::Device {
                pipeline,
                layers,
                lookup,
            } = &self.method
            {
                pass.set_pipeline(pipeline);
                for group in layers {
                    pass.set_bind_group(0, group, &[]);
                    pass.dispatch_workgroups(WIDTH.div_ceil(8), HEIGHT.div_ceil(8), 1);
                }
                self.source_frame = self.count;
                self.predictions += u64::from(!*lookup);
            }
        }
        if let Method::Stream { link, sync } = &mut self.method
            && ready
        {
            self.pending_clip = clip;
            link.submit(encoder, &self.small, self.count);
            // Prime once. Only the sync control fences the producer every frame.
            if *sync || self.source_frame == 0 {
                let next = device.create_command_encoder(&Default::default());
                queue.submit([std::mem::replace(encoder, next).finish()]);
                device.poll(w::PollType::wait_indefinitely())?;
                ensure!(
                    link.receive(queue, &self.light, true)?,
                    "missing SCI prediction"
                );
                self.source_frame = link.submitted;
                self.predictions += 1;
            }
        }
        // Reproject *the last completed prediction*, not the last rendered frame.
        // Current depth is reverse Z in [0, 1]. No camera history for sync/GPU.
        if self.source_frame == self.count {
            self.source_clip = clip;
        }
        let warp = if self.source_clip == clip {
            Mat4::IDENTITY
        } else {
            self.source_clip * clip.inverse()
        };
        queue.write_buffer(
            &self.frame.warp,
            0,
            bytemuck::bytes_of(&warp.to_cols_array()),
        );
        if self.count > self.warmup && self.ages.len() < self.ages.capacity() {
            self.ages.push((self.count - self.source_frame) as f64);
        }
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("SCI highlights protected"),
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(w::Color::BLACK),
                    store: w::StoreOp::Store,
                },
            })],
            timestamp_writes: timers.as_mut().and_then(|t| t.render_writes(SLOT_POST)),
            ..Default::default()
        });
        pass.set_pipeline(&self.composite);
        pass.set_bind_group(0, &self.frame.composite, &[]);
        pass.draw(0..3, 0..1);
        Ok(())
    }

    pub fn report(&mut self) {
        let stats = |v: &mut [f64]| {
            (!v.is_empty()).then(|| {
                let timing = crate::bench::Stats::compute(v);
                json!({"p50":timing.p50,"p95":timing.p95,"samples":v.len()})
            })
        };
        let row = json!({"mode": self.mode(), "frames": self.count, "predictions": self.predictions,
            "age_frames": stats(&mut self.ages), "gpu_post_ms": stats(&mut self.samples)});
        println!("SCI: {row}");
    }
}
