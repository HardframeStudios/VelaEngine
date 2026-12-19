use super::asteroid::{Asteroid, ICE, PARCELS, SPACING};
use anyhow::{Context, Result};
use std::{
    f32::consts::{PI, TAU},
    ops::Range,
};
use vela::{
    fluid::LiquidSurface,
    gpu::{effects::Stream, wgpu as w},
    prelude::*,
    shader::{ShaderContract, StageMask, compile_glsl_str},
};

pub struct Cryosphere {
    pub stream: Stream,
    pub indices: w::Buffer,
    pub surface: Range<u32>,
    pub ice: Range<u32>,
    pub globule: Range<u32>,
    pub offset: u32,
    pub vertices: Vec<[f32; 4]>,
    pub instances: Vec<[f32; 4]>,
    pub shards: u32,
    pub mesh: LiquidSurface,
    pub mesh_indices: w::Buffer,
    pub mesh_base: u32,
}
impl Cryosphere {
    pub fn new(device: &w::Device, format: w::TextureFormat, body: &Asteroid) -> Result<Self> {
        use w::util::DeviceExt;
        let compiled = compile_glsl_str(
            include_str!("cryosphere.glsl"),
            &[],
            ShaderContract::new("cryosphere")
                .uniform(0, 0, "frame", StageMask::VERTEX_FRAGMENT, Some(96))
                .storage_ro(0, 1, "points", StageMask::VERTEX, Some(16))
                .vertex_entry("vertex")
                .fragment_entry("fragment"),
        )?;
        let count = body.mass.points.len();
        let mut vertices = Vec::with_capacity(12 * 8 + 10 * 7);
        let mut ids = Vec::with_capacity(body.mass.triangles.len() * 3 + 6 * (12 * 7 + 10 * 6));
        ids.extend_from_slice(body.mass.triangles.as_flattened());
        let surface = 0..ids.len() as u32;
        let mut sphere = |n: u32, m: u32, material: f32| {
            let start = ids.len() as u32;
            let base = (count + vertices.len()) as u32;
            for y in 0..=m {
                let (r, h) = (PI * y as f32 / m as f32).sin_cos();
                for x in 0..n {
                    let (s, c) = (TAU * x as f32 / n as f32).sin_cos();
                    vertices.push([r * c, h, r * s, material]);
                    if y < m {
                        let a = base + y * n + x;
                        let b = base + y * n + (x + 1) % n;
                        ids.extend_from_slice(&[a, b, a + n, b, b + n, a + n]);
                    }
                }
            }
            start..ids.len() as u32
        };
        let ice = sphere(12, 7, 1.);
        let globule = sphere(10, 6, 2.);
        let offset = count as u32;
        let mesh = LiquidSurface::new(32 * PARCELS, 8 * PARCELS, 10 * PARCELS);
        let mesh_indices = device.create_buffer(&w::BufferDescriptor {
            label: Some("liquid skin"),
            size: (mesh.triangles.capacity() * 12) as u64,
            usage: w::BufferUsages::INDEX | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let capacity = ICE + PARCELS + count * 2 + mesh.vertices.capacity() * 2;
        let stream = Stream::new(
            device,
            format,
            compiled.wgsl,
            96,
            ((vertices.len() + capacity) * 16) as u64,
            None,
        )
        .context("cryosphere stream")?;

        let indices = device.create_buffer_init(&w::util::BufferInitDescriptor {
            label: Some("droplet"),
            contents: bytemuck::cast_slice(&ids),
            usage: w::BufferUsages::INDEX,
        });
        Ok(Self {
            stream,
            indices,
            surface,
            ice,
            globule,
            offset,
            vertices,
            instances: Vec::with_capacity(capacity + 12 * 8 + 10 * 7),
            shards: 0,
            mesh,
            mesh_indices,
            mesh_base: 0,
        })
    }
    pub fn upload(&mut self, queue: &w::Queue, view: &RenderList, body: &Asteroid, time: f32) {
        self.instances.clear();
        for ((p, n), node) in body
            .mass
            .points
            .iter()
            .zip(&body.mass.normals)
            .zip(&body.mass.nodes)
        {
            self.instances
                .push((*p + body.mass.center).extend(0.).to_array());
            self.instances.push(n.extend(node.speed).to_array());
        }
        self.instances.extend_from_slice(&self.vertices);
        let base = self.instances.len();
        for p in &body.fx.emitters[0].pool.live {
            let u = (p.id.wrapping_mul(7919) % 101) as f32 * 0.01;
            let radius = if p.lifetime > 10. {
                0.026 + 0.23 * u.powi(8)
            } else {
                (0.025 + u * 0.076) * (1. - p.phase())
            };
            self.instances.push(p.position.extend(radius).to_array());
        }
        self.shards = (self.instances.len() - base) as u32;
        self.mesh_base = self.instances.len() as u32;
        if self.mesh.rebuild(&body.liquid) {
            for v in &self.mesh.vertices {
                self.instances.push(v.position.extend(2.).to_array());
                self.instances.push(v.normal.extend(0.).to_array());
            }
            if !self.mesh.triangles.is_empty() {
                queue.write_buffer(
                    &self.mesh_indices,
                    0,
                    bytemuck::cast_slice(&self.mesh.triangles),
                );
            }
        } else {
            // Widely separated spray can exceed the surface budget.
            for p in &body.liquid.parcels {
                self.instances
                    .push(p.position.extend(SPACING * 0.78).to_array());
            }
        }
        let [a, b, c, d] = view.view_projection().to_cols_array_2d();
        let frame = [
            a,
            b,
            c,
            d,
            view.eye().extend(time).to_array(),
            [self.offset as f32, base as f32, self.mesh_base as f32, 0.],
        ];
        queue.write_buffer(&self.stream.uniform, 0, bytemuck::cast_slice(&frame));
        queue.write_buffer(&self.stream.data, 0, bytemuck::cast_slice(&self.instances));
    }
    pub fn draw(&self, pass: &mut w::RenderPass<'_>) {
        self.stream.bind(pass);
        pass.set_index_buffer(self.indices.slice(..), w::IndexFormat::Uint32);
        pass.draw_indexed(self.surface.clone(), 0, 0..1);
        pass.draw_indexed(self.ice.clone(), 0, 0..self.shards);
        if !self.mesh.triangles.is_empty() {
            pass.set_index_buffer(self.mesh_indices.slice(..), w::IndexFormat::Uint32);
            pass.draw_indexed(
                0..self.mesh.triangles.len() as u32 * 3,
                (self.offset + self.vertices.len() as u32) as i32,
                0..1,
            );
        } else if self.instances.len() > self.mesh_base as usize {
            let end = self.shards + self.instances.len() as u32 - self.mesh_base;
            pass.draw_indexed(self.globule.clone(), 0, self.shards..end);
        }
    }
}
