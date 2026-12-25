//! Additive 3D debug gizmo / wireframe line overlay (`debug-draw` feature, also included in `devtools`).
//!
//! Renders depth-tested (reverse-Z `GreaterEqual`, read-only depth) and X-ray (`Always`) 3D lines,
//! capsules, oriented bounding boxes, spheres, joint cones, coordinate axes, and contact normals
//! with zero steady-state heap allocations and `ColorWrites::COLOR` so HDR alpha stays untouched.

use crate::{
    gpu::wgpu as w,
    shader::gpu_bridge::{LazyPipeline, LazyRender, PipelineSet},
};
use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec3};

pub const DEBUG_LINES_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/debug_lines.wgsl"));

/// Single 3D debug line vertex (`32` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct DebugLineVertex {
    pub position: [f32; 4],
    pub color: [f32; 4],
}

const _: () = assert!(size_of::<DebugLineVertex>() == 32);

/// Reusable GPU wireframe gizmo overlay with both depth-tested and X-ray batches.
pub struct DebugDraw {
    pub bgl: w::BindGroupLayout,
    pub uniform: w::Buffer,
    pub bg: w::BindGroup,
    pub depth_pipeline: LazyRender,
    pub xray_pipeline: LazyRender,
    pub xray_no_depth_pipeline: LazyRender,
    pub vertex_buffer: w::Buffer,
    pub vertex_capacity: usize,
    /// Depth-tested line vertices (pairs of endpoints).
    pub depth_vertices: Vec<DebugLineVertex>,
    /// X-ray line vertices rendered over geometry (pairs of endpoints).
    pub xray_vertices: Vec<DebugLineVertex>,
    /// When `true`, subsequent shape helpers emit into [`Self::xray_vertices`] instead of [`Self::depth_vertices`].
    pub xray: bool,
    pub uploaded_depth: u32,
    pub uploaded_xray: u32,
}

impl DebugDraw {
    /// Allocate pipelines and a reusable vertex buffer for `color_format` (e.g. `HDR_FORMAT` or swapchain format)
    /// and optional reverse-Z `depth_format` (defaults to `Depth32Float`).
    pub fn new(
        device: &w::Device,
        color_format: w::TextureFormat,
        depth_format: w::TextureFormat,
        initial_line_capacity: usize,
    ) -> Self {
        let vertex_capacity = (initial_line_capacity.max(64)) * 2;
        let bgl = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label: Some("vela debug_lines bgl"),
            entries: &[w::BindGroupLayoutEntry {
                binding: 0,
                visibility: w::ShaderStages::VERTEX,
                ty: w::BindingType::Buffer {
                    ty: w::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: w::BufferSize::new(64),
                },
                count: None,
            }],
        });
        let uniform = device.create_buffer(&w::BufferDescriptor {
            label: Some("vela debug_lines uniform"),
            size: 64,
            usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela debug_lines bg"),
            layout: &bgl,
            entries: &[w::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            }],
        });
        let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela debug_lines layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        // SAFETY: build-time validated GLSL 450 against `debug_lines_contract`.
        let module = unsafe {
            crate::shader::create_trusted_shader_module(
                device,
                Some("vela debug_lines"),
                DEBUG_LINES_SHADER,
            )
        };
        let make_pipeline = |label: &'static str, depth_stencil: Option<w::DepthStencilState>| {
            let (module, layout) = (module.clone(), layout.clone());
            LazyPipeline::new(device, move |device| {
                device.create_render_pipeline(&w::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&layout),
                    vertex: w::VertexState {
                        module: &module,
                        entry_point: Some("vs"),
                        buffers: &[Some(w::VertexBufferLayout {
                            array_stride: size_of::<DebugLineVertex>() as u64,
                            step_mode: w::VertexStepMode::Vertex,
                            attributes: &w::vertex_attr_array![0 => Float32x4, 1 => Float32x4],
                        })],
                        compilation_options: crate::shader::FAST_PIPELINE_OPTIONS,
                    },
                    fragment: Some(w::FragmentState {
                        module: &module,
                        entry_point: Some("fs"),
                        targets: &[Some(w::ColorTargetState {
                            format: color_format,
                            blend: Some(w::BlendState::ALPHA_BLENDING),
                            write_mask: w::ColorWrites::COLOR,
                        })],
                        compilation_options: crate::shader::FAST_PIPELINE_OPTIONS,
                    }),
                    primitive: w::PrimitiveState {
                        topology: w::PrimitiveTopology::LineList,
                        ..Default::default()
                    },
                    depth_stencil: depth_stencil.clone(),
                    multisample: w::MultisampleState::default(),
                    multiview_mask: None,
                    cache: vela_shader::pipeline_cache!(device),
                })
            })
            .ahead()
        };
        let depth_pipeline = make_pipeline(
            "vela debug_lines depth",
            Some(w::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(w::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
        );
        let xray_pipeline = make_pipeline(
            "vela debug_lines xray",
            Some(w::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(w::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
        );
        let xray_no_depth_pipeline = make_pipeline("vela debug_lines xray no_depth", None);
        let vertex_buffer = Self::create_vertex_buffer(device, vertex_capacity);
        Self {
            bgl,
            uniform,
            bg,
            depth_pipeline,
            xray_pipeline,
            xray_no_depth_pipeline,
            vertex_buffer,
            vertex_capacity,
            depth_vertices: Vec::with_capacity(vertex_capacity),
            xray_vertices: Vec::with_capacity(vertex_capacity / 2),
            xray: false,
            uploaded_depth: 0,
            uploaded_xray: 0,
        }
    }

    pub fn pipelines(&self) -> PipelineSet {
        let mut set = PipelineSet::with_capacity(3);
        set.add(&self.depth_pipeline)
            .add(&self.xray_pipeline)
            .add(&self.xray_no_depth_pipeline);
        set
    }

    pub fn create_vertex_buffer(device: &w::Device, vertex_capacity: usize) -> w::Buffer {
        device.create_buffer(&w::BufferDescriptor {
            label: Some("vela debug_lines vertices"),
            size: (vertex_capacity.max(2) * size_of::<DebugLineVertex>()) as u64,
            usage: w::BufferUsages::VERTEX | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Clear queued lines while retaining CPU and GPU capacities (zero steady-state allocation).
    pub fn clear(&mut self) {
        self.depth_vertices.clear();
        self.xray_vertices.clear();
        self.uploaded_depth = 0;
        self.uploaded_xray = 0;
    }

    /// Toggle whether subsequent gizmo calls write to the X-ray batch (`true`) or depth-tested batch (`false`).
    pub fn set_xray(&mut self, xray: bool) {
        self.xray = xray;
    }

    pub fn line_count(&self) -> usize {
        (self.depth_vertices.len() + self.xray_vertices.len()) / 2
    }

    #[inline]
    pub fn line(&mut self, a: Vec3, b: Vec3, color: [f32; 4]) {
        let dst = if self.xray {
            &mut self.xray_vertices
        } else {
            &mut self.depth_vertices
        };
        dst.push(DebugLineVertex {
            position: [a.x, a.y, a.z, 1.0],
            color,
        });
        dst.push(DebugLineVertex {
            position: [b.x, b.y, b.z, 1.0],
            color,
        });
    }

    pub fn ray(&mut self, origin: Vec3, dir: Vec3, length: f32, color: [f32; 4]) {
        self.line(origin, origin + dir * length, color);
    }

    /// Draw an RGB coordinate tripod (`X` red, `Y` green, `Z` blue).
    pub fn axes(&mut self, origin: Vec3, basis: Mat3, scale: f32) {
        self.line(
            origin,
            origin + basis.x_axis * scale,
            [1.0, 0.15, 0.15, 1.0],
        );
        self.line(
            origin,
            origin + basis.y_axis * scale,
            [0.15, 1.0, 0.15, 1.0],
        );
        self.line(origin, origin + basis.z_axis * scale, [0.2, 0.45, 1.0, 1.0]);
    }

    /// Draw the coordinate tripod of an affine/homogeneous transform matrix.
    pub fn transform(&mut self, world: Mat4, scale: f32) {
        let origin = world.w_axis.truncate();
        let basis = Mat3::from_mat4(world);
        self.axes(origin, basis, scale);
    }

    /// Draw a wireframe axis-aligned bounding box.
    pub fn aabb(&mut self, min: Vec3, max: Vec3, color: [f32; 4]) {
        let c = [
            Vec3::new(min.x, min.y, min.z),
            Vec3::new(max.x, min.y, min.z),
            Vec3::new(max.x, max.y, min.z),
            Vec3::new(min.x, max.y, min.z),
            Vec3::new(min.x, min.y, max.z),
            Vec3::new(max.x, min.y, max.z),
            Vec3::new(max.x, max.y, max.z),
            Vec3::new(min.x, max.y, max.z),
        ];
        const EDGES: [(usize, usize); 12] = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ];
        for (i, j) in EDGES {
            self.line(c[i], c[j], color);
        }
    }

    /// Draw a wireframe oriented bounding box (`axes` columns = unit local axes).
    pub fn obb(&mut self, center: Vec3, axes: Mat3, half_extents: Vec3, color: [f32; 4]) {
        let ex = axes.x_axis * half_extents.x;
        let ey = axes.y_axis * half_extents.y;
        let ez = axes.z_axis * half_extents.z;
        let c = [
            center - ex - ey - ez,
            center + ex - ey - ez,
            center + ex + ey - ez,
            center - ex + ey - ez,
            center - ex - ey + ez,
            center + ex - ey + ez,
            center + ex + ey + ez,
            center - ex + ey + ez,
        ];
        const EDGES: [(usize, usize); 12] = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ];
        for (i, j) in EDGES {
            self.line(c[i], c[j], color);
        }
    }

    /// Precomputed 16-segment unit-circle `(sin, cos)` table eliminating per-frame trig calls.
    pub const UNIT_RING_16: [(f32, f32); 17] = [
        (0.0, 1.0),
        (0.382_683_43, 0.923_879_5),
        (0.707_106_77, 0.707_106_77),
        (0.923_879_5, 0.382_683_43),
        (1.0, 0.0),
        (0.923_879_5, -0.382_683_43),
        (0.707_106_77, -0.707_106_77),
        (0.382_683_43, -0.923_879_5),
        (0.0, -1.0),
        (-0.382_683_43, -0.923_879_5),
        (-0.707_106_77, -0.707_106_77),
        (-0.923_879_5, -0.382_683_43),
        (-1.0, 0.0),
        (-0.923_879_5, 0.382_683_43),
        (-0.707_106_77, 0.707_106_77),
        (-0.382_683_43, 0.923_879_5),
        (0.0, 1.0),
    ];

    pub fn circle(&mut self, center: Vec3, u: Vec3, v: Vec3, radius: f32, color: [f32; 4]) {
        let mut prev = center + u * radius;
        for &(sa, ca) in &Self::UNIT_RING_16[1..] {
            let cur = center + (u * ca + v * sa) * radius;
            self.line(prev, cur, color);
            prev = cur;
        }
    }

    /// Draw a 3-ring wireframe sphere.
    pub fn sphere(&mut self, center: Vec3, radius: f32, color: [f32; 4]) {
        self.circle(center, Vec3::X, Vec3::Y, radius, color);
        self.circle(center, Vec3::X, Vec3::Z, radius, color);
        self.circle(center, Vec3::Y, Vec3::Z, radius, color);
    }

    /// Draw a wireframe oriented capsule between segment endpoints `a` and `b` with `radius`.
    pub fn capsule(&mut self, a: Vec3, b: Vec3, radius: f32, color: [f32; 4]) {
        let delta = b - a;
        let len = delta.length();
        if len <= 1e-5 {
            self.sphere(a, radius, color);
            return;
        }
        let axis = delta / len;
        let u = axis.any_orthonormal_vector();
        let v = axis.cross(u);
        self.circle(a, u, v, radius, color);
        self.circle(b, u, v, radius, color);
        for dir in [u, -u, v, -v] {
            self.line(a + dir * radius, b + dir * radius, color);
        }
        for ortho in [u, v] {
            let mut prev_a = a - ortho * radius;
            let mut prev_b = b - ortho * radius;
            for &(sa, ca) in &Self::UNIT_RING_16[1..=8] {
                let cur_a = a + (-ortho * ca - axis * sa) * radius;
                let cur_b = b + (-ortho * ca + axis * sa) * radius;
                self.line(prev_a, cur_a, color);
                self.line(prev_b, cur_b, color);
                prev_a = cur_a;
                prev_b = cur_b;
            }
        }
    }

    /// Draw a spherical joint swing-limit cone around `axis` with `half_angle` (up to `PI - 0.01`).
    pub fn joint_cone(
        &mut self,
        origin: Vec3,
        axis: Vec3,
        half_angle: f32,
        length: f32,
        color: [f32; 4],
    ) {
        let dir = axis.normalize_or(Vec3::Y);
        let u = dir.any_orthonormal_vector();
        let v = dir.cross(u);
        let clamped = half_angle.clamp(0.01, core::f32::consts::PI - 0.01);
        let (sa, ca) = clamped.sin_cos();
        let tip = origin + dir * (length * ca);
        let r = length * sa;
        self.circle(tip, u, v, r, color);
        for spoke in [u, -u, v, -v] {
            self.line(origin, tip + spoke * r, color);
        }
    }

    /// Draw a physics contact point cross and normal vector scaled by `normal_length`.
    pub fn contact(&mut self, point: Vec3, normal: Vec3, normal_length: f32, color: [f32; 4]) {
        let n = normal.normalize_or(Vec3::Y);
        let u = n.any_orthonormal_vector() * (normal_length * 0.2).max(0.02);
        let v = n.cross(u);
        self.line(point - u, point + u, color);
        self.line(point - v, point + v, color);
        self.line(point, point + n * normal_length, color);
    }

    /// Upload clip matrix and queued line vertices into GPU buffers (grows vertex buffer only on demand).
    pub fn upload(&mut self, device: &w::Device, queue: &w::Queue, clip: Mat4) {
        let total = self.depth_vertices.len() + self.xray_vertices.len();
        self.uploaded_depth = self.depth_vertices.len() as u32;
        self.uploaded_xray = self.xray_vertices.len() as u32;
        if total == 0 {
            return;
        }
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&clip.to_cols_array()));
        if total > self.vertex_capacity {
            let new_cap = total.next_power_of_two();
            self.vertex_buffer = Self::create_vertex_buffer(device, new_cap);
            self.vertex_capacity = new_cap;
        }
        let depth_bytes = (self.depth_vertices.len() * size_of::<DebugLineVertex>()) as u64;
        if !self.depth_vertices.is_empty() {
            queue.write_buffer(
                &self.vertex_buffer,
                0,
                bytemuck::cast_slice(&self.depth_vertices),
            );
        }
        if !self.xray_vertices.is_empty() {
            queue.write_buffer(
                &self.vertex_buffer,
                depth_bytes,
                bytemuck::cast_slice(&self.xray_vertices),
            );
        }
    }

    /// Draw depth-tested and X-ray lines inside an active render pass that has a matching depth attachment.
    pub fn draw_in_pass(&self, pass: &mut w::RenderPass<'_>) {
        if self.uploaded_depth == 0 && self.uploaded_xray == 0 {
            return;
        }
        pass.set_bind_group(0, &self.bg, &[]);
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        if self.uploaded_depth > 0 {
            pass.set_pipeline(&self.depth_pipeline);
            pass.draw(0..self.uploaded_depth, 0..1);
        }
        if self.uploaded_xray > 0 {
            pass.set_pipeline(&self.xray_pipeline);
            pass.draw(
                self.uploaded_depth..self.uploaded_depth + self.uploaded_xray,
                0..1,
            );
        }
    }

    /// Encode a standalone overlay render pass onto `color_view` with optional read-only `depth_view`.
    pub fn encode_overlay(
        &self,
        encoder: &mut w::CommandEncoder,
        color_view: &w::TextureView,
        depth_view: Option<&w::TextureView>,
    ) {
        if self.uploaded_depth == 0 && self.uploaded_xray == 0 {
            return;
        }
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("vela debug_lines overlay"),
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: color_view,
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load: w::LoadOp::Load,
                    store: w::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: depth_view.map(|view| w::RenderPassDepthStencilAttachment {
                view,
                depth_ops: None,
                stencil_ops: None,
            }),
            ..Default::default()
        });
        if depth_view.is_some() {
            self.draw_in_pass(&mut pass);
        } else {
            pass.set_pipeline(&self.xray_no_depth_pipeline);
            pass.set_bind_group(0, &self.bg, &[]);
            pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
            pass.draw(0..self.uploaded_depth + self.uploaded_xray, 0..1);
        }
    }
}
