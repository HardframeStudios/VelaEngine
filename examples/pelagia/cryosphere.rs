use super::{
    asteroid::{Asteroid, ICE},
    barrage::{LIGHTS, RACK, ROCKS},
    cells::{MAX_INDICES, MAX_PIECES, MAX_VERTICES},
};
use anyhow::{Context, Result};
use std::{f32::consts::TAU, ops::Range};
use vela::{
    gpu::{effects::Stream, wgpu as w},
    prelude::*,
    shader::{ShaderContract, StageMask, compile_glsl_str},
};

pub struct Cryosphere {
    pub stream: Stream,
    pub indices: w::Buffer,
    pub fractured: w::Buffer,
    pub cut_count: u32,
    pub count: i32,
    pub surface: Range<u32>,
    pub ice: Range<u32>,
    pub missile: Range<u32>,
    pub vertices: Vec<[f32; 4]>,
    pub instances: Vec<[f32; 4]>,
    pub shards: u32,
    pub bodies: u32,
}
impl Cryosphere {
    pub fn new(device: &w::Device, format: w::TextureFormat, body: &Asteroid) -> Result<Self> {
        use w::util::DeviceExt;
        let compiled = compile_glsl_str(
            include_str!("cryosphere.glsl"),
            &[],
            ShaderContract::new("cryosphere")
                .uniform(0, 0, "frame", StageMask::VERTEX_FRAGMENT, Some(192))
                .storage_ro(0, 1, "points", StageMask::VERTEX, Some(16))
                .vertex_entry("vertex")
                .fragment_entry("fragment"),
        )?;
        let count = body.mass.points.len();
        let mut vertices = Vec::with_capacity(128);
        let mut ids = Vec::with_capacity(body.mass.triangles.len() * 3 + 600);
        ids.extend_from_slice(body.mass.triangles.as_flattened());
        let surface = 0..ids.len() as u32;
        let mut hull = |n: u32, rings: &[(f32, f32)]| {
            let start = ids.len() as u32;
            for (row, &(z, r)) in rings.iter().enumerate() {
                let base = vertices.len() as u32;
                for i in 0..n {
                    let (s, c) = (TAU * i as f32 / n as f32).sin_cos();
                    vertices.push([r * c, r * s, z, 0.]);
                    if row > 0 {
                        let a = base + i;
                        let b = base + (i + 1) % n;
                        ids.extend_from_slice(&[a - n, b - n, a, b - n, b, a]);
                    }
                }
            }
            start..ids.len() as u32
        };
        let ice = hull(5, &[(-1., 0.), (-0.62, 0.94), (0.46, 0.86), (0.74, 0.)]);
        let mut missile = hull(
            12,
            &[
                (-1.08, 0.),
                (-1.08, 0.097),
                (-0.87, 0.114),
                (-0.29, 0.114),
                (-0.12, 0.07),
                (0., 0.),
            ],
        );
        for i in 0..4 {
            let (s, c) = (TAU * i as f32 / 4.).sin_cos();
            for (z, r) in [(-0.64, 0.086), (-1.06, 0.264), (-1.01, 0.086)] {
                ids.push(vertices.len() as u32);
                vertices.push([r * c, r * s, z, 1.]);
            }
        }
        missile.end = ids.len() as u32;
        let capacity = vertices.len() + 2 * (count + ICE + ROCKS + RACK + MAX_PIECES);
        let stream = Stream::new(
            device,
            format,
            compiled.wgsl,
            192,
            ((capacity + MAX_VERTICES * 2) * 16) as u64,
            None,
        )
        .context("cryosphere stream")?;
        let indices = device.create_buffer_init(&w::util::BufferInitDescriptor {
            label: Some("cryosphere"),
            contents: bytemuck::cast_slice(&ids),
            usage: w::BufferUsages::INDEX,
        });
        let fractured = device.create_buffer(&w::BufferDescriptor {
            label: Some("cut faces"),
            size: (MAX_INDICES * 4) as u64,
            usage: w::BufferUsages::INDEX | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Self {
            fractured,
            cut_count: 0,
            count: count as i32,
            stream,
            indices,
            surface,
            ice,
            missile,
            vertices,
            instances: Vec::with_capacity(capacity),
            shards: 0,
            bodies: 0,
        })
    }
    pub fn upload(&mut self, queue: &w::Queue, view: &RenderList, body: &Asteroid, time: f32) {
        self.instances.clear();
        let f = &body.fracture;
        let mut offset = 0;
        if f.broken() {
            if self.cut_count == 0 {
                queue.write_buffer(&self.fractured, 0, bytemuck::cast_slice(&f.indices));
                queue.write_buffer(&self.stream.data, 0, bytemuck::cast_slice(&f.vertices));
                self.cut_count = f.indices.len() as u32;
            }
            self.count = f.vertices.len() as i32;
            offset = 2 * f.vertices.len();
        } else {
            self.cut_count = 0;
            self.count = body.mass.points.len() as i32;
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
        }
        self.instances.extend_from_slice(&self.vertices);
        let base = offset + self.instances.len();
        for i in [0, 2] {
            for p in &body.fx.emitters[i].pool.live {
                let u = (p.id.wrapping_mul(7919) % 101) as f32 * 0.01;
                let seed = (p.id % 1021) as f32 * 2.399963;
                let (radius, spin) = if p.lifetime > 10. {
                    (0.028 + 0.26 * u.powi(8), time * (0.24 + 0.57 * u))
                } else {
                    let size = if i == 2 {
                        0.058 + 0.19 * u.powi(3)
                    } else {
                        0.027 + 0.114 * u.powi(2)
                    };
                    (
                        size * ((1. - p.phase()) * 5.).min(1.),
                        p.age * (3.2 + 13. * (1. - u)),
                    )
                };
                self.instances.push(p.position.extend(radius).to_array());
                self.instances
                    .push([seed, spin, u, if i == 2 { 2. } else { 1. }]);
            }
        }
        self.shards = ((offset + self.instances.len() - base) / 2) as u32;
        for m in body.barrage.flight.iter().filter(|m| m.age >= 0.) {
            self.instances.push(m.nose.extend(1.).to_array());
            self.instances
                .push(m.velocity.normalize_or_zero().extend(3.).to_array());
        }
        self.bodies = ((offset + self.instances.len() - base) / 2) as u32;
        let mut frame = [[0.; 4]; 8 + LIGHTS];
        if f.broken() {
            frame[6][3] = (offset + self.instances.len()) as f32;
            for b in &f.pieces {
                self.instances
                    .push((b.center - b.rotation * b.pivot).extend(0.).to_array());
                self.instances.push(b.rotation.to_array());
            }
        } else if let Some(d) = f.drives.first() {
            frame[6] = d.entry.extend(0.).to_array();
            frame[7] = d.position.extend(1.).to_array();
        }
        frame[..4].copy_from_slice(&view.view_projection().to_cols_array_2d());
        frame[4] = view.eye().extend(time).to_array();
        frame[5] = [
            self.count as f32,
            base as f32,
            f.glow,
            if f.broken() { 0. } else { 1. - f.integrity() },
        ];
        for (row, light) in frame[8..].iter_mut().zip(body.barrage.flashes) {
            *row = light.to_array();
        }
        queue.write_buffer(&self.stream.uniform, 0, bytemuck::cast_slice(&frame));
        queue.write_buffer(
            &self.stream.data,
            (offset * 16) as u64,
            bytemuck::cast_slice(&self.instances),
        );
    }
    pub fn draw(&self, pass: &mut w::RenderPass<'_>) {
        self.stream.bind(pass);
        pass.set_index_buffer(self.indices.slice(..), w::IndexFormat::Uint32);
        if self.cut_count > 0 {
            pass.set_index_buffer(self.fractured.slice(..), w::IndexFormat::Uint32);
            pass.draw_indexed(0..self.cut_count, 0, 0..1);
            pass.set_index_buffer(self.indices.slice(..), w::IndexFormat::Uint32);
        } else {
            pass.draw_indexed(self.surface.clone(), 0, 0..1);
        }
        pass.draw_indexed(self.ice.clone(), self.count, 0..self.shards);
        pass.draw_indexed(self.missile.clone(), self.count, self.shards..self.bodies);
    }
}
