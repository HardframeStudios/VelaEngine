//! Isolated crawler view: one instanced tube mesh for the colony and one
//! instanced box mesh for the containment floor and its obstacles. The shadow
//! and color passes share the same spine upload and precompiled shader.

use super::View;
use crate::{
    gpu::{self, wgpu as w},
    hud::Hud,
    physics::crawlers::{Colony, POINTS},
    scene::Transform,
    shader::{FAST_PIPELINE_OPTIONS, create_checked_shader_module},
    view::Camera,
};
use anyhow::{Result, ensure};
use glam::{Mat4, Vec3, Vec3A};

pub const MAP: u32 = 2048;
pub const SAMPLES: u32 = 4;
pub const DEPTH: w::TextureFormat = gpu::DEPTH_FORMAT;
pub const SIDES: u16 = 8;
/// Maximum number of obstacle boxes in the uniform array (`boxes` has two floor
/// slots plus two vectors per block).
pub const MAX_BLOCKS: usize = crate::shader_contracts::CRAWLERS_MAX_BLOCKS;
pub const INDICES: u32 = 6 * SIDES as u32 * (2 * (POINTS as u32 - 1) + 4);
pub type Uniform = [[f32; 4]; 13 + 2 * (MAX_BLOCKS + 1)];
pub type Spine = [[f32; 4]; 3];

pub const SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/crawlers.wgsl"));

const _: () = assert!(POINTS == 14, "crawlers.glsl indexes 14 beads per instance");
const _: () = assert!(
    MAX_BLOCKS == 32,
    "crawlers.glsl declares boxes[66] for 32 obstacle blocks"
);
const _: () = assert!(size_of::<Uniform>() == 1264);
const _: () = assert!(size_of::<Spine>() == 48);

/// A rotation-minimizing frame. Retain only the head across frames; transporting
/// the same basis down the whole chain prevents adjacent rings twisting apart.
#[derive(Clone, Copy, Debug)]
pub struct WormFrame {
    pub tangent: Vec3A,
    pub right: Vec3A,
}
impl WormFrame {
    pub fn transport(self, tangent: Vec3A) -> Self {
        // Shortest-arc rotation on a vector perpendicular to the old tangent.
        // At an exact reversal choose the old right as the half-turn axis.
        let denom = 1. + self.tangent.dot(tangent);
        let right = if denom > 1e-4 {
            self.right - (self.tangent + tangent) * (self.right.dot(tangent) / denom)
        } else {
            self.right
        };
        let right = (right - tangent * tangent.dot(right))
            .try_normalize()
            .unwrap_or_else(|| tangent.any_orthonormal_vector());
        Self { tangent, right }
    }
}

pub fn attachment(
    device: &w::Device,
    [width, height]: [u32; 2],
    format: w::TextureFormat,
    samples: u32,
) -> w::TextureView {
    device
        .create_texture(&w::TextureDescriptor {
            label: None,
            size: w::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            format,
            dimension: w::TextureDimension::D2,
            mip_level_count: 1,
            sample_count: samples,
            usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

pub struct Renderer {
    pub device: w::Device,
    pub queue: w::Queue,
    pub depth: w::TextureView,
    pub color: w::TextureView,
    pub shadow: w::TextureView,
    pub room: w::RenderPipeline,
    pub skin: w::RenderPipeline,
    pub room_depth: w::RenderPipeline,
    pub skin_depth: w::RenderPipeline,
    pub scene: w::BindGroup,
    pub lighting: w::BindGroup,
    pub indices: w::Buffer,
    pub frame: w::Buffer,
    pub beads: w::Buffer,
    pub spines: Vec<Spine>,
    pub frames: Vec<Option<WormFrame>>,
    pub blocks: u32,
    pub capacity: usize,
}
impl Renderer {
    pub fn new(
        adapter: &w::Adapter,
        format: w::TextureFormat,
        size: [u32; 2],
        count: usize,
    ) -> Result<Self> {
        ensure!(
            (1..=Colony::MAX_COUNT).contains(&count),
            "invalid crawler capacity"
        );
        let (device, queue) = pollster::block_on(gpu::request_device(adapter))?;
        let contract = crate::shader_contracts::crawlers_contract();
        let module = create_checked_shader_module(&device, Some("Crawlers"), SHADER);
        let scene_layout = contract.create_bind_group_layout(&device, 0, Some("crawlers scene"));
        let light_layout = contract.create_bind_group_layout(&device, 1, Some("crawlers light"));
        let pipeline = |vs: &'static str, fs: Option<&'static str>| {
            let groups = [Some(&scene_layout), Some(&light_layout)];
            let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some(vs),
                bind_group_layouts: &groups[..1 + usize::from(fs.is_some())],
                immediate_size: 0,
            });
            let targets = [Some(format.into())];
            device.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some(vs),
                layout: Some(&layout),
                vertex: w::VertexState {
                    module: &module,
                    entry_point: Some(vs),
                    buffers: &[],
                    compilation_options: FAST_PIPELINE_OPTIONS,
                },
                fragment: fs.map(|entry| w::FragmentState {
                    module: &module,
                    entry_point: Some(entry),
                    targets: &targets,
                    compilation_options: FAST_PIPELINE_OPTIONS,
                }),
                primitive: Default::default(),
                depth_stencil: Some(w::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(w::CompareFunction::Greater),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: w::MultisampleState {
                    count: if fs.is_some() { SAMPLES } else { 1 },
                    ..Default::default()
                },
                multiview_mask: None,
                cache: vela_shader::pipeline_cache!(&device),
            })
        };
        let room = pipeline("room_vs", Some("room_fs"));
        let skin = pipeline("skin_vs", Some("skin_fs"));
        let room_depth = pipeline("room_depth", None);
        let skin_depth = pipeline("skin_depth", None);
        let make = |size: usize, usage| {
            device.create_buffer(&w::BufferDescriptor {
                label: None,
                size: size as u64,
                usage: usage | w::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let indices = make(INDICES as usize * size_of::<u16>(), w::BufferUsages::INDEX);
        let mut mesh = Vec::with_capacity(INDICES as usize);
        for i in 0..INDICES as u16 / 6 {
            let next = i / SIDES * SIDES + (i + 1) % SIDES;
            mesh.extend_from_slice(&[i, next, i + SIDES, next, next + SIDES, i + SIDES]);
        }
        queue.write_buffer(&indices, 0, bytemuck::cast_slice(&mesh));
        let frame = make(size_of::<Uniform>(), w::BufferUsages::UNIFORM);
        let beads = make(
            size_of::<Spine>() * count.max(1) * POINTS,
            w::BufferUsages::STORAGE,
        );
        let scene = device.create_bind_group(&w::BindGroupDescriptor {
            label: None,
            layout: &scene_layout,
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: frame.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: beads.as_entire_binding(),
                },
            ],
        });
        let shadow = attachment(&device, [MAP, MAP], DEPTH, 1);
        let sampler = device.create_sampler(&w::SamplerDescriptor {
            compare: Some(w::CompareFunction::GreaterEqual),
            mag_filter: w::FilterMode::Linear,
            min_filter: w::FilterMode::Linear,
            ..Default::default()
        });
        let lighting = device.create_bind_group(&w::BindGroupDescriptor {
            label: None,
            layout: &light_layout,
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: w::BindingResource::TextureView(&shadow),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: w::BindingResource::Sampler(&sampler),
                },
            ],
        });
        let depth = attachment(&device, size, DEPTH, SAMPLES);
        let color = attachment(&device, size, format, SAMPLES);
        Ok(Self {
            device,
            queue,
            depth,
            color,
            shadow,
            room,
            skin,
            room_depth,
            skin_depth,
            scene,
            lighting,
            indices,
            frame,
            beads,
            spines: Vec::with_capacity(count * POINTS),
            frames: vec![None; count],
            blocks: 0,
            capacity: count,
        })
    }
    pub fn prepare(&mut self, view: &View, sim: &Colony, alpha: f32) -> Result<()> {
        ensure!(
            sim.worms.len() <= self.capacity,
            "crawler renderer capacity {} is smaller than colony {}",
            self.capacity,
            sim.worms.len()
        );
        let sun = Vec3::new(-0.62, 1., -0.45).normalize();
        let mut lamp = Transform {
            position: sun * 18.,
            ..Transform::IDENTITY
        };
        lamp.look_at(Vec3::ZERO, Vec3::Y);
        let light = Camera::orthographic(20., 0.1, 36.).projection_matrix(1.)?
            * Mat4::from(lamp.affine()).inverse();
        let clip = view.clip()?;
        let eye = view.pose().position;
        let mut frame: Uniform = [[0.; 4]; 13 + 2 * (MAX_BLOCKS + 1)];
        frame[..4].copy_from_slice(&clip.to_cols_array_2d());
        frame[4..8].copy_from_slice(&light.to_cols_array_2d());
        frame[8] = eye.extend(sim.time).to_array();
        frame[9] = sun.extend(1. / MAP as f32).to_array();
        frame[10] = sim
            .target
            .extend(f32::from(sim.manual.is_some()))
            .to_array();
        frame[11] = sim
            .blast
            .map_or([0., 0., 0., 2.], |(p, t)| p.extend(sim.time - t).to_array());
        frame[12] = [
            1. / view.size.x,
            1. / view.size.y,
            sim.settings.link,
            sim.settings.radius,
        ];
        // Slide the haze outward with the camera during blasts and wide shots.
        let haze_offset = (view.distance * view.pullback - View::DISTANCE).max(0.);
        frame[13] = [0., -0.1, 0., haze_offset];
        frame[14] = [36., 0.1, 36., 0.];
        for (block, slot) in sim
            .blocks
            .iter()
            .take(MAX_BLOCKS)
            .zip(frame[15..].as_chunks_mut::<2>().0)
        {
            slot[0] = [block.center.x, block.height * 0.5, block.center.y, 0.];
            slot[1] = [block.half.x, block.height * 0.5, block.half.y, 0.];
        }
        self.blocks = sim.blocks.len().min(MAX_BLOCKS) as u32;
        self.queue
            .write_buffer(&self.frame, 0, bytemuck::cast_slice(&frame));
        self.spines.clear();
        for (index, ((points, old), worm)) in sim
            .points
            .as_chunks::<POINTS>()
            .0
            .iter()
            .zip(sim.previous.as_chunks::<POINTS>().0)
            .zip(&sim.worms)
            .enumerate()
        {
            let chain: [Vec3A; POINTS] = std::array::from_fn(|i| old[i].lerp(points[i], alpha));
            let mut frame = self.frames[index].unwrap_or(WormFrame {
                tangent: worm.axis.cross(Vec3A::Y),
                right: worm.axis,
            });
            let mut segment = chain[1] - chain[0];
            let mut length = segment.length();
            for (i, p) in chain.iter().enumerate() {
                let next = chain.get(i + 1).map_or(segment, |q| *q - *p);
                let next_length = next.length();
                let tangent = (segment + next).normalize_or(frame.tangent);
                frame = frame.transport(tangent);
                if i == 0 {
                    self.frames[index] = Some(frame);
                }
                self.spines.push([
                    p.extend(worm.tint).to_array(),
                    tangent.extend(0.5 * (length + next_length)).to_array(),
                    frame.right.extend(worm.frequency * 0.1).to_array(),
                ]);
                segment = next;
                length = next_length;
            }
        }
        if !self.spines.is_empty() {
            self.queue
                .write_buffer(&self.beads, 0, bytemuck::cast_slice(&self.spines));
        }
        Ok(())
    }
    pub fn draw(&mut self, target: &w::TextureView, hud: &mut Hud) {
        let size = target.texture().size();
        if self.depth.texture().size() != size {
            let extent = [size.width, size.height];
            self.depth = attachment(&self.device, extent, DEPTH, SAMPLES);
            self.color = attachment(&self.device, extent, target.texture().format(), SAMPLES);
        }
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let attachments = [Some(w::RenderPassColorAttachment {
            view: &self.color,
            resolve_target: Some(target),
            depth_slice: None,
            ops: w::Operations {
                load: w::LoadOp::Clear(w::Color {
                    r: 0.023,
                    g: 0.038,
                    b: 0.052,
                    a: 1.,
                }),
                store: w::StoreOp::Discard,
            },
        })];
        for shadow in [true, false] {
            let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                color_attachments: if shadow { &[] } else { &attachments },
                depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                    view: if shadow { &self.shadow } else { &self.depth },
                    depth_ops: Some(w::Operations {
                        load: w::LoadOp::Clear(0.),
                        store: if shadow {
                            w::StoreOp::Store
                        } else {
                            w::StoreOp::Discard
                        },
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &self.scene, &[]);
            if !shadow {
                pass.set_bind_group(1, &self.lighting, &[]);
            }
            let room_start = u32::from(shadow);
            let room_end = 1 + self.blocks;
            if room_start < room_end {
                pass.set_pipeline(if shadow { &self.room_depth } else { &self.room });
                pass.draw(0..36, room_start..room_end);
            }
            let worms = (self.spines.len() / POINTS) as u32;
            if worms > 0 {
                pass.set_pipeline(if shadow { &self.skin_depth } else { &self.skin });
                pass.set_index_buffer(self.indices.slice(..), w::IndexFormat::Uint16);
                pass.draw_indexed(0..INDICES, 0, 0..worms);
            }
        }
        if !hud.glyphs.is_empty() {
            let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                color_attachments: &[Some(w::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: w::Operations {
                        load: w::LoadOp::Load,
                        store: w::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            hud.draw_without_depth(&self.device, &self.queue, &mut pass);
        }
        self.queue.submit([encoder.finish()]);
    }
}
