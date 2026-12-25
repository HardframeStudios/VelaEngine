//! Perspective screen-space free surface. Neighbour covariance elongates
//! kernels along jets and flattens them across sheets. A single instanced pass
//! accumulates nearest depth and optical path, independent of submission order.
use super::{DEPTH_FORMAT, effects::Stream};
use crate::shader::gpu_bridge::{LazyPipeline, LazyRender};
use crate::{fluid::Liquid, view::RenderList};
use glam::{Mat3A, Vec3, Vec3A};
use wgpu as w;

pub const SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/liquid.wgsl"));

#[derive(Clone, Copy)]
pub struct Moments {
    pub sum: Vec3A,
    pub weight: f32,
    pub square: Mat3A,
}
impl Moments {
    pub fn outer(d: Vec3A) -> Mat3A {
        Mat3A::from_cols(d * d.x, d * d.y, d * d.z)
    }
}

pub struct LiquidPass {
    pub sun: Vec3,
    pub absorption: Vec3,
    pub ior: f32,
    /// Exposure in seconds for disconnected spray, zero for a still image.
    pub shutter: f32,
    pub splat: Stream,
    pub composite: LazyRender,
    pub layer_layout: w::BindGroupLayout,
    pub group: w::BindGroup,
    pub scene: w::TextureView,
    pub front: w::TextureView,
    pub column: w::TextureView,
    pub moments: Vec<Moments>,
    pub instances: Vec<[[f32; 4]; 4]>,
    pub last_spacing: f32,
    pub layers_gen: u64,
}
impl LiquidPass {
    pub fn new(
        device: &w::Device,
        format: w::TextureFormat,
        size: w::Extent3d,
        capacity: u32,
    ) -> Option<Self> {
        let target = |operation| {
            let component = w::BlendComponent {
                src_factor: w::BlendFactor::One,
                dst_factor: w::BlendFactor::One,
                operation,
            };
            Some(w::ColorTargetState {
                format: w::TextureFormat::R16Float,
                blend: Some(w::BlendState {
                    color: component,
                    alpha: component,
                }),
                write_mask: w::ColorWrites::RED,
            })
        };
        let module = device.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("liquid"),
            source: w::ShaderSource::Wgsl(SHADER.into()),
        });
        let splat = Stream::with_module(
            device,
            &module,
            48,
            u64::from(capacity) * 64,
            &[
                target(w::BlendOperation::Min),
                target(w::BlendOperation::Add),
            ],
            false,
        )?;
        // The composite reads the layers, not the drops of binding 1.
        let mut bindings = crate::shader_contracts::liquid_contract().bind_group_layout_entries(0);
        bindings.retain(|entry| entry.binding != 1);
        let layer_layout = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label: Some("liquid layers"),
            entries: &bindings,
        });
        let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("liquid composite"),
            bind_group_layouts: &[Some(&layer_layout)],
            immediate_size: 0,
        });
        let composite = LazyPipeline::new(device, move |device| {
            device.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some("liquid composite"),
                layout: Some(&layout),
                vertex: w::VertexState {
                    module: &module,
                    entry_point: Some("screen"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(w::FragmentState {
                    module: &module,
                    entry_point: Some("resolve"),
                    targets: &[Some(format.into())],
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: Some(w::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(w::CompareFunction::Always),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                cache: vela_shader::pipeline_cache!(device),
                multiview_mask: None,
            })
        })
        .ahead();
        let (scene, front, column, group) =
            Self::targets(device, format, size, &splat.uniform, &layer_layout);
        Some(Self {
            sun: Vec3::new(-0.23, 0.94, -0.11).normalize(),
            absorption: Vec3::new(0.83, 0.29, 0.11),
            ior: 1.333,
            shutter: 0.,
            splat,
            composite,
            layer_layout,
            scene,
            front,
            column,
            group,
            moments: Vec::with_capacity(capacity as usize),
            instances: Vec::with_capacity(capacity as usize),
            last_spacing: 0.1,
            layers_gen: 1,
        })
    }
    pub fn targets(
        device: &w::Device,
        format: w::TextureFormat,
        size: w::Extent3d,
        uniform: &w::Buffer,
        layout: &w::BindGroupLayout,
    ) -> (w::TextureView, w::TextureView, w::TextureView, w::BindGroup) {
        let make = |format| {
            device
                .create_texture(&w::TextureDescriptor {
                    label: Some("liquid layer"),
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: w::TextureDimension::D2,
                    format,
                    usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let scene = make(format);
        let front = make(w::TextureFormat::R16Float);
        let column = make(w::TextureFormat::R16Float);
        let group = device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("liquid layers"),
            layout,
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 2,
                    resource: w::BindingResource::TextureView(&scene),
                },
                w::BindGroupEntry {
                    binding: 3,
                    resource: w::BindingResource::TextureView(&front),
                },
                w::BindGroupEntry {
                    binding: 4,
                    resource: w::BindingResource::TextureView(&column),
                },
            ],
        });
        (scene, front, column, group)
    }
    pub fn resize(&mut self, device: &w::Device, size: w::Extent3d) {
        if self.scene.texture().size() != size {
            (self.scene, self.front, self.column, self.group) = Self::targets(
                device,
                self.scene.texture().format(),
                size,
                &self.splat.uniform,
                &self.layer_layout,
            );
            self.layers_gen = self.layers_gen.wrapping_add(1);
        }
    }
    /// Call `liquid.refresh_neighbors()` after editing or compacting parcels.
    /// Returns false for an unsupported projection, exceeded parcel budget or
    /// out-of-range neighbour pair in a nonempty liquid.
    pub fn upload(&mut self, queue: &w::Queue, view: &RenderList, liquid: &Liquid) -> bool {
        self.upload_layers(queue, view, &[liquid])
    }
    /// Composite multiple resolutions of one material in the same depth and
    /// optical thickness pass. Fit normals at the coarsest active spacing.
    /// Empty layers contribute neither instances nor neighbour data.
    pub fn upload_layers(
        &mut self,
        queue: &w::Queue,
        view: &RenderList,
        layers: &[&Liquid],
    ) -> bool {
        self.instances.clear();
        let Some(first) = layers.first() else {
            return false;
        };
        let mut spacing = 0_f32;
        if view.parallel.is_some() {
            return false;
        }
        for layer in layers {
            if layer.parcels.is_empty() {
                continue;
            }
            spacing = spacing.max(layer.spacing);
            if !self.append(view, layer) {
                self.instances.clear();
                return false;
            }
        }
        if spacing == 0. {
            spacing = first.spacing;
        }
        self.last_spacing = spacing;
        let camera = view.view_matrix();
        let p = view.projection_matrix();
        let light = camera.transform_vector3(self.sun.normalize_or_zero());
        let frame = [
            [p.x_axis.x, p.y_axis.y, p.z_axis.z, p.w_axis.z],
            light.extend(spacing).to_array(),
            self.absorption.extend(self.ior).to_array(),
        ];
        queue.write_buffer(&self.splat.uniform, 0, bytemuck::cast_slice(&frame));
        queue.write_buffer(&self.splat.data, 0, bytemuck::cast_slice(&self.instances));
        true
    }
    pub fn append(&mut self, view: &RenderList, liquid: &Liquid) -> bool {
        let particles = &liquid.parcels;
        if (self.instances.len() + particles.len()) as u64 > self.splat.data.size() / 64 {
            return false;
        }
        self.moments.clear();
        self.moments.resize(
            particles.len(),
            Moments {
                sum: Vec3A::ZERO,
                weight: 1.,
                square: Mat3A::ZERO,
            },
        );
        let camera = view.view_matrix();
        for pair in &liquid.pairs {
            let (a, b) = (pair.a, pair.b);
            if a >= particles.len() || b >= particles.len() {
                return false;
            }
            let d = camera
                .transform_vector3a(Vec3A::from(particles[a].position - particles[b].position))
                / liquid.spacing;
            let w = (1. - 0.25 * d.length_squared()).max(0.).powi(2);
            let outer = Moments::outer(d) * w;
            for (i, delta) in [(a, -d), (b, d)] {
                let m = &mut self.moments[i];
                m.sum += delta * w;
                m.square += outer;
                m.weight += w;
            }
        }
        for (p, m) in particles.iter().zip(&self.moments) {
            let mean = m.sum / m.weight;
            let covariance = m.square * (1. / m.weight) - Moments::outer(mean);
            // Regularization bounds the aspect ratio even for a single line of
            // neighbours. Unit determinant preserves kernel volume under shear.
            let density = (m.weight - 1.).min(1.);
            let support = (0.62 + 0.46 * density.sqrt()) * liquid.spacing;
            // Match the second moment of a swept drop (sphere variance R²/5,
            // exposure variance L²/12). Avoid distorting continuous liquid.
            let travel = (camera.transform_vector3a(p.velocity.into())
                * (self.shutter * (1. - density) / support))
                .clamp_length_max(5.);
            let shape = Mat3A::IDENTITY + covariance * 12. + Moments::outer(travel) * (5. / 12.);
            let shape = shape * (support * support / shape.determinant().max(1e-6).cbrt());
            let inverse = shape.inverse();
            let center =
                camera.transform_point3a(p.position.into()) + mean * (0.55 * liquid.spacing);
            let extent = shape
                .x_axis
                .x
                .max(shape.y_axis.y)
                .max(shape.z_axis.z)
                .sqrt();
            // Compensate overlapping supports: integrated optical thickness
            // should be one rest volume per particle, not one kernel volume.
            let fill = (liquid.spacing / support).powi(3) * (0.75 / std::f32::consts::PI);
            self.instances.push([
                center.extend(extent).to_array(),
                inverse.x_axis.extend(fill).to_array(),
                inverse.y_axis.extend(0.).to_array(),
                inverse.z_axis.extend(0.).to_array(),
            ]);
        }
        true
    }
    /// Render opaque colour into `scene`, storing its reverse-Z depth first.
    pub fn accumulate(&self, encoder: &mut w::CommandEncoder, depth: &w::TextureView) {
        let layer = |view, r| {
            Some(w::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(w::Color {
                        r,
                        ..w::Color::BLACK
                    }),
                    store: w::StoreOp::Store,
                },
            })
        };
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("liquid accumulation"),
            color_attachments: &[layer(&self.front, 65504.), layer(&self.column, 0.)],
            depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: None,
                stencil_ops: None,
            }),
            ..Default::default()
        });
        self.splat.bind(&mut pass);
        pass.draw(0..6, 0..self.instances.len() as u32);
    }
    /// Full-screen resolve into a separate target, before drawing the HUD.
    pub fn draw(&self, pass: &mut w::RenderPass<'_>) {
        pass.set_pipeline(&self.composite);
        pass.set_bind_group(0, &self.group, &[]);
        pass.draw(0..3, 0..1);
    }
}
