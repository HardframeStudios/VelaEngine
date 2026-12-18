use super::colony::{BATCH, Colony};
use anyhow::Result;
use std::sync::{
    Mutex, PoisonError,
    atomic::{AtomicUsize, Ordering},
};
use vela::{
    glam::{Quat, Vec2, Vec3, Vec3A},
    gpu::{self, wgpu as w},
    hud::Hud,
    shader::{ShaderContract, StageMask, compile_glsl_str},
    workers::parallel_for,
};

/// Screen position and heading, then species, gait phase, signed scale and coverage.
pub type Sprite = [[f32; 4]; 2];

pub struct View {
    pub rotation: Quat,
    pub zoom: f32,
    pub size: Vec2,
}
impl View {
    pub fn center(&self) -> Vec2 {
        self.size * Vec2::new(0.53, 0.5)
    }
    pub fn radius(&self) -> f32 {
        self.size.min_element() * 0.442 * self.zoom
    }
    pub fn surface(&self, cursor: Vec2) -> Option<Vec3A> {
        let uv = (cursor - self.center()) * Vec2::new(1., -1.) / self.radius();
        let z2 = 1. - uv.length_squared();
        (z2 >= 0.).then(|| (self.rotation * uv.extend(z2.sqrt())).into())
    }
    /// Unlike a near-parallel arc shortcut, keep sub-pixel rotations at 720x.
    pub fn align(&mut self, from: Vec3, to: Vec3) {
        let axis = from.cross(to);
        let w = 1. + from.dot(to);
        let turn = if w < 1e-5 {
            Quat::from_rotation_arc(from, to)
        } else {
            Quat::from_xyzw(axis.x, axis.y, axis.z, w).normalize()
        };
        self.rotation = (turn * self.rotation).normalize();
    }
    pub fn pick(&self, cursor: Vec2, colony: &mut Colony) -> Option<usize> {
        let front = Vec3A::from(self.rotation * Vec3::Z);
        let right = Vec3A::from(self.rotation * Vec3::X);
        let up = Vec3A::from(self.rotation * Vec3::Y);
        let cursor = (cursor - self.center()) * Vec2::new(1., -1.);
        let length = self.half_length(colony);
        let mut distance = f32::INFINITY;
        let mut found = None;
        for (id, b) in colony.beetles().enumerate() {
            let half = length * b.scale();
            if Self::coverage(half, b.position.dot(front)) == 0. {
                continue;
            }
            let xy = Vec2::new(b.position.dot(right), b.position.dot(up)) * self.radius();
            let d = xy.distance_squared(cursor);
            if d < distance && d < half.max(14.).powi(2) {
                distance = d;
                found = Some(id);
            }
        }
        found
    }
    pub fn half_length(&self, colony: &Colony) -> f32 {
        colony.body_radius * self.radius()
    }
    /// Fade unresolved shells and foreshortened silhouettes at the horizon.
    /// Picking and rendering use the same cutoff, independent of AI updates.
    pub fn coverage(half_pixels: f32, depth: f32) -> f32 {
        let t = ((half_pixels - 0.75) * 0.4).clamp(0., 1.);
        t * t * (3. - 2. * t) * (depth * 5.).clamp(0., 1.)
    }
    pub fn turn(&mut self, delta: Vec2) {
        let spin = Vec3::new(-delta.y, -delta.x, 0.) / self.radius();
        self.rotation = (self.rotation * Quat::from_scaled_axis(spin)).normalize();
    }
}

pub struct Renderer {
    pub device: w::Device,
    pub queue: w::Queue,
    planet: w::RenderPipeline,
    swarm: w::RenderPipeline,
    group: w::BindGroup,
    uniform: w::Buffer,
    buffer: w::Buffer,
    sprites: Vec<Sprite>,
    /// The visible beetles of each colony batch, culled on the worker pool.
    parts: Vec<Mutex<Vec<Sprite>>>,
}
impl Renderer {
    pub fn new(adapter: &w::Adapter, format: w::TextureFormat, count: usize) -> Result<Self> {
        let (device, queue) = pollster::block_on(gpu::request_device(adapter))?;
        let shader = compile_glsl_str(
            include_str!("elytra.glsl"),
            &[],
            ShaderContract::new("Elytra")
                .uniform(0, 0, "frame", StageMask::VERTEX_FRAGMENT, Some(64))
                .storage_ro(0, 1, "sprites", StageMask::VERTEX, Some(32))
                .vertex_entry("planet_vs")
                .fragment_entry("planet_fs")
                .vertex_entry("beetle_vs")
                .fragment_entry("beetle_fs"),
        )?;
        let layout = vela::shader::bind_group_layout_from_contract(
            &device,
            &shader.contract,
            0,
            Some("Elytra"),
        );
        let module = vela::shader::create_shader_module(&device, &shader, Some("Elytra"));
        let pipeline_layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |vs, fs, blend| {
            device.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some(fs),
                layout: Some(&pipeline_layout),
                vertex: w::VertexState {
                    module: &module,
                    entry_point: Some(vs),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(w::FragmentState {
                    module: &module,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(w::ColorTargetState {
                        format,
                        blend,
                        write_mask: w::ColorWrites::ALL,
                    })],
                }),
                primitive: w::PrimitiveState {
                    topology: w::PrimitiveTopology::TriangleStrip,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let planet = pipeline("planet_vs", "planet_fs", None);
        let swarm = pipeline(
            "beetle_vs",
            "beetle_fs",
            Some(w::BlendState::ALPHA_BLENDING),
        );
        let make = |size, usage| {
            device.create_buffer(&w::BufferDescriptor {
                label: None,
                size,
                usage: usage | w::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let uniform = make(64, w::BufferUsages::UNIFORM);
        let capacity = count + 31;
        let buffer = make(capacity as u64 * 32, w::BufferUsages::STORAGE);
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
                    resource: buffer.as_entire_binding(),
                },
            ],
        });
        Ok(Self {
            device,
            queue,
            planet,
            swarm,
            group,
            uniform,
            buffer,
            sprites: Vec::with_capacity(capacity),
            parts: (0..count.div_ceil(BATCH))
                .map(|_| Mutex::new(Vec::with_capacity(BATCH)))
                .collect(),
        })
    }
    /// Only rendering is culled. AI, path costs and pheromone traffic
    /// are independent of the camera, including during microscope tracking.
    pub fn prepare(&mut self, view: &View, colony: &mut Colony, follow: Option<usize>) -> usize {
        self.sprites.clear();
        let right = Vec3A::from(view.rotation * Vec3::X);
        let up = Vec3A::from(view.rotation * Vec3::Y);
        let front = Vec3A::from(view.rotation * Vec3::Z);
        let radius = view.radius();
        let center = view.center();
        let time = colony.seconds;
        let length = view.half_length(colony);
        let frame = [
            right.extend(radius).to_array(),
            up.extend(time).to_array(),
            front.extend(length).to_array(),
            [view.size.x, view.size.y, center.x, center.y],
        ];
        self.queue
            .write_buffer(&self.uniform, 0, bytemuck::cast_slice(&frame));
        let project = |p: Vec3A| Vec2::new(right.dot(p), up.dot(p));
        let limit = view.size * 0.5;
        let offset = center - view.size * 0.5;
        // One thread walking every 112-byte beetle cost as much as the whole AI tick.
        // Batches cull on the pool and join in population order: the same sprite list.
        let (follow_batch, follow_bug) =
            follow.map_or((usize::MAX, 0), |id| (id / BATCH, id % BATCH));
        let followed = AtomicUsize::new(usize::MAX);
        let (groups, parts) = (&colony.groups, &self.parts);
        parallel_for(groups.len().min(parts.len()), colony.workers, |g| {
            let batch = groups[g].read().unwrap_or_else(PoisonError::into_inner);
            let mut part = parts[g].lock().unwrap_or_else(PoisonError::into_inner);
            part.clear();
            for (id, b) in batch.bugs.iter().enumerate() {
                let z = front.dot(b.position);
                if z <= 0. {
                    continue;
                }
                let scale = b.scale();
                let half = length * scale;
                let coverage = View::coverage(half, z);
                if coverage == 0. {
                    continue;
                }
                let xy = project(b.position) * radius;
                if (xy + offset)
                    .abs()
                    .cmpgt(limit + Vec2::splat(2.2 * half))
                    .any()
                {
                    continue;
                }
                let dir = project(b.heading).normalize_or(Vec2::Y);
                if g == follow_batch && id == follow_bug {
                    followed.store(part.len(), Ordering::Relaxed);
                }
                part.push([
                    [xy.x, xy.y, dir.x, dir.y],
                    [
                        b.kind as u8 as f32 + (b.bias + 1.) * 0.20,
                        b.phase,
                        if b.cargo { scale } else { -scale },
                        coverage,
                    ],
                ]);
            }
        });
        let mut tracked = None;
        for (g, part) in self.parts.iter_mut().enumerate() {
            let part = part.get_mut().unwrap_or_else(PoisonError::into_inner);
            let local = followed.load(Ordering::Relaxed);
            if g == follow_batch && local != usize::MAX {
                tracked = Some(self.sprites.len() + local);
            }
            self.sprites.extend_from_slice(part);
        }
        let visible = self.sprites.len();
        for (kind, sites) in colony.map.sites.iter().enumerate() {
            // Keep only a user-placed beacon visible from orbit.
            let opacity = if kind == super::planet::LURE {
                1.
            } else {
                ((view.zoom - 2.) / 3.).clamp(0., 1.)
            };
            if opacity == 0. {
                continue;
            }
            for &i in sites {
                let p = colony.map.cells[i].p;
                if front.dot(p) > 0. {
                    let xy = project(p) * radius;
                    self.sprites.push([
                        [xy.x, xy.y, 0., 1.],
                        [6. + kind as f32, i as f32, 0., opacity],
                    ]);
                }
            }
        }
        if let Some(index) = tracked {
            // Draw the selected beetle above the crowd, including at a busy hive.
            let last = self.sprites.len() - 1;
            self.sprites.swap(index, last);
        }
        if !self.sprites.is_empty() {
            self.queue
                .write_buffer(&self.buffer, 0, bytemuck::cast_slice(&self.sprites));
        }
        visible
    }
    pub fn draw(&self, target: &w::TextureView, hud: &mut Hud) {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                color_attachments: &[Some(w::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: w::Operations {
                        load: w::LoadOp::Clear(w::Color::BLACK),
                        store: w::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_bind_group(0, &self.group, &[]);
            pass.set_pipeline(&self.planet);
            pass.draw(0..4, 0..1);
            pass.set_pipeline(&self.swarm);
            pass.draw(0..4, 0..self.sprites.len() as u32);
            hud.draw_without_depth(&self.device, &self.queue, &mut pass);
        }
        self.queue.submit([encoder.finish()]);
    }
}
