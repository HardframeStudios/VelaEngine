//! HDR composition. Snapshot once, never sample the attachment being written.
#[cfg(feature = "caustics")]
use crate::photons::Photon;
use crate::{GpuLens, contracts};
use vela_shader::{LazyPipeline, LazyRender, PipelineSet};
use wgpu as w;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Frame {
    pub clip: [[f32; 4]; 4],
    pub unproject: [[f32; 4]; 4],
    pub sun: [f32; 4],
    pub energy: [f32; 4],
    pub sky: [f32; 4],
    pub ground: [f32; 4],
    pub config: [f32; 4],
}

/// Custom HDR background, rendered at reverse-Z far depth before refraction.
/// Use `pipeline` with `CompareFunction::Equal` and a four-vertex strip.
pub struct SkyPass {
    pub pipeline: w::RenderPipeline,
    pub group: w::BindGroup,
}

pub struct Inputs<'a> {
    pub color: &'a w::TextureView,
    pub depth: &'a w::TextureView,
    pub panorama: Option<&'a w::TextureView>,
    pub sky: Option<&'a SkyPass>,
    pub lenses: &'a [GpuLens],
    #[cfg(feature = "caustics")]
    pub photons: &'a [Photon],
}

pub struct Stream {
    pub layout: w::BindGroupLayout,
    pub data: w::Buffer,
    pub group: Option<w::BindGroup>,
}
impl Stream {
    pub fn new(device: &w::Device, layout: &w::BindGroupLayout) -> Self {
        Self {
            layout: layout.clone(),
            data: Self::allocate(device, 256),
            group: None,
        }
    }
    pub fn allocate(device: &w::Device, size: u64) -> w::Buffer {
        device.create_buffer(&w::BufferDescriptor {
            label: Some("optical instances"),
            size,
            usage: w::BufferUsages::COPY_DST | w::BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
    }
    pub fn upload(&mut self, device: &w::Device, queue: &w::Queue, bytes: &[u8]) {
        let size = bytes.len() as u64;
        if size > self.data.size() {
            self.data = Self::allocate(device, size.next_power_of_two());
            self.group = None;
        }
        if size != 0 {
            queue.write_buffer(&self.data, 0, bytes);
        }
    }
}

/// The passes of [`Renderer`], built when first drawn with. They depend on no size, so an
/// application can have them compiled before there is a frame.
#[derive(Clone)]
pub struct Pipelines {
    pub lens_layout: w::BindGroupLayout,
    /// Glass.
    pub surface: LazyRender,
    /// Glass that also writes its identity for temporal reprojection.
    #[cfg(feature = "motion")]
    pub motion_surface: LazyRender,
    pub sky: LazyRender,
    #[cfg(feature = "caustics")]
    pub photon_layout: w::BindGroupLayout,
    #[cfg(feature = "caustics")]
    pub splat: LazyRender,
}

impl Pipelines {
    pub fn new(device: &w::Device) -> Self {
        let lens_layout =
            contracts::optics().create_bind_group_layout(device, 0, Some("optical stream"));
        let shader =
            device.create_shader_module(w::include_wgsl!(concat!(env!("OUT_DIR"), "/optics.wgsl")));
        let lens = |vs, fs, compare| {
            let (layout, shader) = (lens_layout.clone(), shader.clone());
            LazyPipeline::new(device, move |device| {
                pipeline(device, &layout, &shader, vs, fs, Some(compare))
            })
        };
        #[cfg(feature = "caustics")]
        let photon_layout =
            contracts::photons().create_bind_group_layout(device, 0, Some("optical stream"));
        Self {
            surface: lens("lens_vs", "lens_fs", w::CompareFunction::Greater),
            #[cfg(feature = "motion")]
            motion_surface: lens("lens_vs", "lens_motion_fs", w::CompareFunction::Greater),
            sky: lens("sky_vs", "sky_fs", w::CompareFunction::Equal),
            #[cfg(feature = "caustics")]
            splat: {
                let layout = photon_layout.clone();
                LazyPipeline::new(device, move |device| {
                    let module = device.create_shader_module(w::include_wgsl!(concat!(
                        env!("OUT_DIR"),
                        "/photons.wgsl"
                    )));
                    pipeline(device, &layout, &module, "photon_vs", "photon_fs", None)
                })
            },
            #[cfg(feature = "caustics")]
            photon_layout,
            lens_layout,
        }
    }

    pub fn all(&self) -> PipelineSet {
        let mut set = PipelineSet::with_capacity(4);
        set.add(&self.surface).add(&self.sky);
        #[cfg(feature = "motion")]
        set.add(&self.motion_surface);
        #[cfg(feature = "caustics")]
        set.add(&self.splat);
        set
    }
}

pub struct Renderer {
    pub frame: w::Buffer,
    pub lenses: Stream,
    pub pipelines: Pipelines,
    pub snapshot: w::TextureView,
    pub panorama: Option<w::TextureView>,
    pub fallback: w::TextureView,
    pub sampler: w::Sampler,
    #[cfg(feature = "caustics")]
    pub photons: Stream,
    #[cfg(feature = "caustics")]
    pub depth: Option<w::TextureView>,
}

pub fn pipeline(
    device: &w::Device,
    layout: &w::BindGroupLayout,
    module: &w::ShaderModule,
    vs: &str,
    fs: &str,
    depth: Option<w::CompareFunction>,
) -> w::RenderPipeline {
    let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
        label: Some(fs),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    let add = w::BlendComponent {
        src_factor: w::BlendFactor::One,
        dst_factor: w::BlendFactor::One,
        operation: w::BlendOperation::Add,
    };
    let visibility = fs == "lens_motion_fs";
    device.create_render_pipeline(&w::RenderPipelineDescriptor {
        label: Some(fs),
        layout: Some(&layout),
        vertex: w::VertexState {
            module,
            entry_point: Some(vs),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(w::FragmentState {
            module,
            entry_point: Some(fs),
            compilation_options: Default::default(),
            targets: &[
                Some(w::ColorTargetState {
                    format: w::TextureFormat::Rgba16Float,
                    blend: depth.is_none().then_some(w::BlendState {
                        color: add,
                        alpha: add,
                    }),
                    write_mask: w::ColorWrites::ALL,
                }),
                Some(w::TextureFormat::Rg32Uint.into()),
            ][..1 + usize::from(visibility)],
        }),
        primitive: w::PrimitiveState {
            topology: w::PrimitiveTopology::TriangleStrip,
            ..Default::default()
        },
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
        depth_stencil: depth.map(|compare| w::DepthStencilState {
            format: w::TextureFormat::Depth32Float,
            depth_write_enabled: Some(compare == w::CompareFunction::Greater),
            depth_compare: Some(compare),
            stencil: Default::default(),
            bias: Default::default(),
        }),
    })
}

pub fn image(device: &w::Device, size: w::Extent3d) -> w::TextureView {
    image_mips(device, size, 1)
}

pub fn image_mips(device: &w::Device, size: w::Extent3d, mip_level_count: u32) -> w::TextureView {
    device
        .create_texture(&w::TextureDescriptor {
            label: Some("dielectric background"),
            size,
            mip_level_count: mip_level_count.max(1),
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: w::TextureFormat::Rgba16Float,
            usage: w::TextureUsages::COPY_DST | w::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

pub fn draw(
    encoder: &mut w::CommandEncoder,
    color: &w::TextureView,
    depth: Option<&w::TextureView>,
    pipeline: &w::RenderPipeline,
    group: &w::BindGroup,
    count: u32,
) {
    draw_targets(encoder, color, depth, None, pipeline, group, count);
}

pub fn draw_targets(
    encoder: &mut w::CommandEncoder,
    color: &w::TextureView,
    depth: Option<&w::TextureView>,
    visibility: Option<&w::TextureView>,
    pipeline: &w::RenderPipeline,
    group: &w::BindGroup,
    count: u32,
) {
    draw_targets_timed(
        encoder,
        (color, depth, visibility),
        pipeline,
        group,
        count,
        None,
    );
}

pub fn draw_targets_timed(
    encoder: &mut w::CommandEncoder,
    (color, depth, visibility): (
        &w::TextureView,
        Option<&w::TextureView>,
        Option<&w::TextureView>,
    ),
    pipeline: &w::RenderPipeline,
    group: &w::BindGroup,
    count: u32,
    timestamp_writes: Option<w::RenderPassTimestampWrites<'_>>,
) {
    let attachment = |view| w::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: w::Operations {
            load: w::LoadOp::Load,
            store: w::StoreOp::Store,
        },
    };
    let colors = [Some(attachment(color)), visibility.map(attachment)];
    let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
        label: Some("dielectric transport"),
        color_attachments: &colors[..1 + usize::from(visibility.is_some())],
        depth_stencil_attachment: depth.map(|view| w::RenderPassDepthStencilAttachment {
            view,
            depth_ops: Some(w::Operations {
                load: w::LoadOp::Load,
                store: w::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes,
        ..Default::default()
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.draw(0..4, 0..count);
}

impl Renderer {
    pub fn new(device: &w::Device, size: w::Extent3d) -> Self {
        Self::with_pipelines(device, size, Pipelines::new(device))
    }

    pub fn with_pipelines(device: &w::Device, size: w::Extent3d, pipelines: Pipelines) -> Self {
        Self {
            frame: device.create_buffer(&w::BufferDescriptor {
                label: Some("optics frame"),
                size: size_of::<Frame>() as u64,
                usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            lenses: Stream::new(device, &pipelines.lens_layout),
            #[cfg(feature = "caustics")]
            photons: Stream::new(device, &pipelines.photon_layout),
            pipelines,
            snapshot: image(device, size),
            fallback: image(device, w::Extent3d::default()),
            panorama: None,
            sampler: device.create_sampler(&w::SamplerDescriptor {
                mag_filter: w::FilterMode::Linear,
                min_filter: w::FilterMode::Linear,
                mipmap_filter: w::MipmapFilterMode::Linear,
                ..Default::default()
            }),
            #[cfg(feature = "caustics")]
            depth: None,
        }
    }
    pub fn encode(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
        frame: &Frame,
        input: Inputs<'_>,
    ) {
        self.encode_targets(device, queue, encoder, frame, input, None);
    }

    /// Optional RG32Uint visibility is modified only for depth-winning lens hits.
    pub fn encode_targets(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
        frame: &Frame,
        input: Inputs<'_>,
        visibility: Option<&w::TextureView>,
    ) {
        self.encode_targets_timed(device, queue, encoder, frame, (input, visibility, None));
    }

    /// Timed variant accepting optional GPU pass timestamp writes for lens rendering.
    pub fn encode_targets_timed(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
        frame: &Frame,
        (input, visibility, timestamp_writes): (
            Inputs<'_>,
            Option<&w::TextureView>,
            Option<w::RenderPassTimestampWrites<'_>>,
        ),
    ) {
        let src_tex = input.color.texture();
        let size = src_tex.size();
        let mips = src_tex.mip_level_count().max(1);
        if self.snapshot.texture().size() != size
            || self.snapshot.texture().mip_level_count() != mips
        {
            self.snapshot = image_mips(device, size, mips);
            self.lenses.group = None;
        }
        if self.panorama.as_ref() != input.panorama {
            self.panorama = input.panorama.cloned();
            self.lenses.group = None;
        }
        queue.write_buffer(&self.frame, 0, bytemuck::bytes_of(frame));
        self.lenses
            .upload(device, queue, bytemuck::cast_slice(input.lenses));
        let entry = |binding, resource| w::BindGroupEntry { binding, resource };
        let group = self.lenses.group.get_or_insert_with(|| {
            device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("dielectric lenses"),
                layout: &self.lenses.layout,
                entries: &[
                    entry(0, self.frame.as_entire_binding()),
                    entry(1, self.lenses.data.as_entire_binding()),
                    entry(
                        2,
                        w::BindingResource::TextureView(
                            self.panorama.as_ref().unwrap_or(&self.fallback),
                        ),
                    ),
                    entry(3, w::BindingResource::Sampler(&self.sampler)),
                    entry(4, w::BindingResource::TextureView(&self.snapshot)),
                ],
            })
        });
        if let Some(sky) = input.sky {
            draw(
                encoder,
                input.color,
                Some(input.depth),
                &sky.pipeline,
                &sky.group,
                1,
            );
        } else if input.panorama.is_some() {
            draw(
                encoder,
                input.color,
                Some(input.depth),
                &self.pipelines.sky,
                group,
                1,
            );
        }
        #[cfg(feature = "caustics")]
        if !input.photons.is_empty() {
            self.photons
                .upload(device, queue, bytemuck::cast_slice(input.photons));
            if self.depth.as_ref() != Some(input.depth) {
                self.depth = Some(input.depth.clone());
                self.photons.group = None;
            }
            let group = self.photons.group.get_or_insert_with(|| {
                device.create_bind_group(&w::BindGroupDescriptor {
                    label: Some("sun caustics"),
                    layout: &self.photons.layout,
                    entries: &[
                        entry(0, self.frame.as_entire_binding()),
                        entry(1, self.photons.data.as_entire_binding()),
                        entry(2, w::BindingResource::TextureView(input.depth)),
                    ],
                })
            });
            draw(
                encoder,
                input.color,
                None,
                &self.pipelines.splat,
                group,
                input.photons.len() as u32,
            );
        }
        if !input.lenses.is_empty() {
            let mut mw = size.width;
            let mut mh = size.height;
            for mip in 0..mips {
                let mut src = src_tex.as_image_copy();
                let mut dst = self.snapshot.texture().as_image_copy();
                src.mip_level = mip;
                dst.mip_level = mip;
                encoder.copy_texture_to_texture(
                    src,
                    dst,
                    w::Extent3d {
                        width: mw,
                        height: mh,
                        depth_or_array_layers: 1,
                    },
                );
                mw = (mw >> 1).max(1);
                mh = (mh >> 1).max(1);
            }
            #[cfg(feature = "motion")]
            let surface = if visibility.is_some() {
                &self.pipelines.motion_surface
            } else {
                &self.pipelines.surface
            };
            #[cfg(not(feature = "motion"))]
            let surface = &self.pipelines.surface;
            #[cfg(not(feature = "motion"))]
            assert!(
                visibility.is_none(),
                "visibility requires the motion feature"
            );
            draw_targets_timed(
                encoder,
                (input.color, Some(input.depth), visibility),
                surface,
                group,
                input.lenses.len() as u32,
                timestamp_writes,
            );
        }
    }
}
