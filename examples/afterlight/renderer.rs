use anyhow::Result;
use vela::{
    gpu::wgpu as w,
    hud::Hud,
    post::{self, PostFrame, PostInputs, PostProcessor, graph},
    prelude::*,
    shader::{StageMask, compile_glsl_str},
};

use super::{Look, Options};

// Long spirals need a finer tessellation than short secondary tracks.
const PRIMARY: u32 = 112;
const DEPTH: w::TextureFormat = w::TextureFormat::R16Float;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CameraData {
    clip: [[f32; 4]; 4],
    world: [[f32; 4]; 4],
    eye_time: [f32; 4],
    sensor: [f32; 4],
    event: [f32; 4],
}

struct Film {
    hdr: w::TextureView,
    depth: w::TextureView,
    raw: w::BindGroup,
    extent: [u32; 2],
}

impl Film {
    fn new(device: &w::Device, pipeline: &w::RenderPipeline, extent: [u32; 2]) -> Self {
        let hdr = graph::image(device, "afterlight radiance", extent, false);
        let depth = graph::image_with_format(device, "nearest ion", extent, false, DEPTH);
        let raw = device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("linear comparison"),
            layout: &pipeline.get_bind_group_layout(1),
            entries: &[w::BindGroupEntry {
                binding: 0,
                resource: w::BindingResource::TextureView(&hdr),
            }],
        });
        Self {
            hdr,
            depth,
            raw,
            extent,
        }
    }
}

/// Beam pulse radiance `age` seconds after a collision: a bright flash that
/// decays to a faint afterglow. Shared by the shader uniforms and the HUD.
pub fn pulse(age: f32) -> f32 {
    0.58 * (-0.38 * age).exp() + 4.8 * (-4.3 * age).exp() + 0.12
}

pub struct Renderer {
    pub device: w::Device,
    pub queue: w::Queue,
    pub post: PostProcessor,
    pub hud: Hud,
    uniform: w::Buffer,
    camera: w::BindGroup,
    plate: w::RenderPipeline,
    tracks: w::RenderPipeline,
    dust: w::RenderPipeline,
    comparison: w::RenderPipeline,
    negative: vela::shader::gpu_bridge::LazyRender,
    film: Film,
}

impl Renderer {
    pub fn new(
        adapter: &w::Adapter,
        format: w::TextureFormat,
        extent: [u32; 2],
        options: &Options,
    ) -> Result<Self> {
        let (device, queue) = pollster::block_on(vela::gpu::request_device(adapter))?;
        let bytes = size_of::<CameraData>() as u64;
        let contract = ShaderContract::new("afterlight")
            .uniform(0, 0, "f", StageMask::VERTEX_FRAGMENT, Some(bytes))
            .texture_2d(1, 0, "raw_tex", StageMask::FRAGMENT, false)
            .vertex_entry("plate_vs")
            .fragment_entry("plate_fs")
            .vertex_entry("track_vs")
            .fragment_entry("track_fs")
            .vertex_entry("dust_vs")
            .fragment_entry("dust_fs")
            .fragment_entry("raw_fs");
        let camera_layout = contract.create_bind_group_layout(&device, 0, Some("chamber camera"));
        let raw_layout = contract.create_bind_group_layout(&device, 1, Some("raw photograph"));
        let shader = compile_glsl_str(include_str!("chamber.glsl"), &[], contract)?
            .create_shader_module(&device, Some("afterlight"));
        let uniform = device.create_buffer(&w::BufferDescriptor {
            label: Some("chamber camera"),
            size: bytes,
            usage: w::BufferUsages::COPY_DST | w::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        let camera = device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("chamber camera"),
            layout: &camera_layout,
            entries: &[w::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            }],
        });
        let pipeline = |vs, fs, raw: bool| {
            let layouts = [Some(&camera_layout), Some(&raw_layout)];
            let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some(fs),
                bind_group_layouts: &layouts[..if raw { 2 } else { 1 }],
                immediate_size: 0,
            });
            // Integrate light from transparent paths, but keep the closest
            // reverse-Z sample for reprojection, shutter and water absorption.
            let target = |format, operation| {
                let component = w::BlendComponent {
                    src_factor: w::BlendFactor::One,
                    dst_factor: w::BlendFactor::One,
                    operation,
                };
                Some(w::ColorTargetState {
                    format,
                    blend: (vs != "plate_vs").then_some(w::BlendState {
                        color: component,
                        alpha: component,
                    }),
                    write_mask: w::ColorWrites::ALL,
                })
            };
            let targets = [
                target(
                    if raw { format } else { graph::HDR },
                    w::BlendOperation::Add,
                ),
                target(DEPTH, w::BlendOperation::Max),
            ];
            device.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some(fs),
                layout: Some(&layout),
                vertex: w::VertexState {
                    module: &shader,
                    entry_point: Some(vs),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(w::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &targets[..if raw { 1 } else { 2 }],
                }),
                primitive: w::PrimitiveState {
                    topology: w::PrimitiveTopology::TriangleStrip,
                    ..Default::default()
                },
                multisample: Default::default(),
                depth_stencil: None,
                multiview_mask: None,
                cache: None,
            })
        };
        let comparison = pipeline("plate_vs", "raw_fs", true);
        let film = Film::new(&device, &comparison, extent);
        let mut post = PostProcessor::new(&device, format, options.look.settings());
        // Prewarm the custom curve so a new collision never compiles shaders.
        let negative = post.pipelines.custom_tonemap(Look::NEGATIVE)?;
        if options.look == Look::Negative {
            post.pipelines.custom = Some(negative.clone());
        }
        let mut hud = Hud::with_depth_format(&device, format, None);
        hud.glyphs.reserve(1024);
        Ok(Self {
            plate: pipeline("plate_vs", "plate_fs", false),
            tracks: pipeline("track_vs", "track_fs", false),
            dust: pipeline("dust_vs", "dust_fs", false),
            post,
            hud,
            camera,
            comparison,
            negative,
            film,
            uniform,
            queue,
            device,
        })
    }

    pub fn select(&mut self, look: Look) {
        self.post.settings = look.settings();
        self.post.pipelines.custom = (look == Look::Negative).then(|| self.negative.clone());
    }

    pub fn draw(
        &mut self,
        target: &w::TextureView,
        list: &RenderList,
        vertex: Vec3,
        time: f32,
        dt: f32,
        opts: &Options,
    ) {
        let size = target.texture().size();
        let extent = [size.width, size.height];
        if self.film.extent != extent {
            self.film = Film::new(&self.device, &self.comparison, extent);
        }
        let jitter_uv = self.post.jitter_uv(extent);
        let view = Mat4::from(list.view);
        let clip = post::jitter_projection(list.projection, jitter_uv) * view;
        let age = time % 8.;
        let pulse = pulse(age);
        let camera = CameraData {
            clip: clip.to_cols_array_2d(),
            world: clip.inverse().to_cols_array_2d(),
            eye_time: list.eye.extend(time).to_array(),
            sensor: [size.width as f32, size.height as f32, opts.field, age],
            event: vertex.extend(pulse).to_array(),
        };
        self.queue
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(&camera));
        vela::audit::mark("cpu:prepare");
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let attachment = |view, load| {
            Some(w::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load,
                    store: w::StoreOp::Store,
                },
            })
        };
        {
            let clear = w::LoadOp::Clear(w::Color::TRANSPARENT);
            let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                label: Some("bubble chamber"),
                color_attachments: &[
                    attachment(&self.film.hdr, clear),
                    attachment(&self.film.depth, clear),
                ],
                ..Default::default()
            });
            pass.set_bind_group(0, &self.camera, &[]);
            pass.set_pipeline(&self.plate);
            pass.draw(0..3, 0..1);
            pass.set_pipeline(&self.tracks);
            pass.draw(0..514, 0..opts.tracks.min(PRIMARY));
            if opts.tracks > PRIMARY {
                pass.draw(0..130, PRIMARY..opts.tracks);
            }
            pass.set_pipeline(&self.dust);
            pass.draw(0..4, 0..16000);
        }
        self.post.encode(
            &self.queue,
            &mut encoder,
            PostInputs {
                color: &self.film.hdr,
                depth: &self.film.depth,
                target,
                velocity: None,
            },
            PostFrame {
                projection: list.projection,
                view,
                jitter_uv,
                delta_seconds: dt,
                sun_direction: (vertex - list.eye).normalize_or_zero(),
                sun_radiance: Vec3::new(1., 0.63, 0.28) * pulse,
                sun_radius: 0.009,
                ..Default::default()
            },
        );
        if opts.split || opts.hud {
            let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                label: Some("comparison + telemetry"),
                color_attachments: &[attachment(target, w::LoadOp::Load)],
                ..Default::default()
            });
            if opts.split && size.width > 1 {
                pass.set_pipeline(&self.comparison);
                pass.set_bind_group(0, &self.camera, &[]);
                pass.set_bind_group(1, &self.film.raw, &[]);
                pass.set_scissor_rect(0, 0, size.width / 2, size.height);
                pass.draw(0..3, 0..1);
                pass.set_scissor_rect(0, 0, size.width, size.height);
            }
            if opts.hud {
                self.hud
                    .draw_without_depth(&self.device, &self.queue, &mut pass);
            }
        }
        vela::audit::mark("cpu:record");
        let commands = encoder.finish();
        vela::audit::mark("wgpu:finish");
        self.queue.submit([commands]);
        vela::audit::mark("wgpu:submit");
    }
}
