use super::{
    asteroid::Asteroid,
    barrage::{LIGHTS, RACK},
};
use anyhow::{Context, Result};
use std::{f32::consts::TAU, ops::Range};
use vela::{
    gpu::{effects::Stream, wgpu as w},
    prelude::*,
    shader::{ShaderContract, StageMask, compile_glsl_str},
};

const DROPS: usize = 460;
pub struct Surface {
    pub stream: Stream,
    pub indices: w::Buffer,
    pub dispersed: bool,
    pub count: i32,
    pub surface: Range<u32>,
    pub drops: Range<u32>,
    pub missile: Range<u32>,
    pub vertices: Vec<[f32; 4]>,
    pub instances: Vec<[f32; 4]>,

    pub bodies: u32,
}
impl Surface {
    pub fn new(device: &w::Device, format: w::TextureFormat, body: &Asteroid) -> Result<Self> {
        use w::util::DeviceExt;
        let compiled = compile_glsl_str(
            include_str!("surface.glsl"),
            &[],
            ShaderContract::new("surface")
                .uniform(0, 0, "frame", StageMask::VERTEX_FRAGMENT, Some(192))
                .storage_ro(0, 1, "points", StageMask::VERTEX, Some(16))
                .vertex_entry("vertex")
                .fragment_entry("fragment"),
        )?;
        let count = body.mass.points.len();
        let mut vertices = Vec::with_capacity(256);
        let mut ids = Vec::with_capacity(body.mass.triangles.len() * 3 + 1400);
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
        let rings: [(f32, f32); 10] = std::array::from_fn(|i| {
            let (s, c) = (i as f32 * TAU / 18.).sin_cos();
            (-c, s)
        });
        let drops = hull(16, &rings);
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
        let capacity = vertices.len() + 2 * (count + DROPS + RACK);
        let stream = Stream::new(
            device,
            format,
            compiled.wgsl,
            192,
            (capacity * 16) as u64,
            None,
        )
        .context("surface stream")?;
        let indices = device.create_buffer_init(&w::util::BufferInitDescriptor {
            label: Some("surface"),
            contents: bytemuck::cast_slice(&ids),
            usage: w::BufferUsages::INDEX,
        });
        Ok(Self {
            dispersed: false,
            count: count as i32,
            stream,
            indices,
            surface,
            drops,
            missile,
            vertices,
            instances: Vec::with_capacity(capacity),
            bodies: 0,
        })
    }
    pub fn upload(&mut self, queue: &w::Queue, view: &RenderList, body: &Asteroid, time: f32) {
        self.instances.clear();
        let f = &body.cavity;
        self.dispersed = f.open();
        self.count = if self.dispersed {
            0
        } else {
            body.mass.points.len() as i32
        };
        if !self.dispersed {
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
        let base = self.instances.len();
        // Sub-resolution beads in the surrounding wake. These are visual
        // tracers, separate from the simulated impact and cavity parcels.
        for i in 0..DROPS {
            let seed = i as f32 * 2.399963;
            let u = ((i * 7919) % 463) as f32 / 463.;
            let (s, c) = seed.sin_cos();
            let a = (i as f32 * 0.7548777).fract();
            let x = ((a * 22. + time * (0.23 + 0.54 * u)) % 22.) - 9.;
            let radius = 3.9 + ((i * 97) % 211) as f32 * 0.018;
            let p = Vec3::new(x, s * radius + 0.13 * x, c * radius * 1.18);
            self.instances
                .push(p.extend(0.019 + 0.18 * u.powi(7)).to_array());
            self.instances.push([seed, time * (0.4 + u), u, 1.]);
        }
        for m in body.barrage.flight.iter().filter(|m| m.age >= 0.) {
            self.instances.push(m.nose.extend(1.).to_array());
            self.instances
                .push(m.velocity.normalize_or_zero().extend(3.).to_array());
        }
        self.bodies = ((self.instances.len() - base) / 2) as u32;
        let mut frame = [[0.; 4]; 8 + LIGHTS];
        if let Some(d) = f.drives.first() {
            frame[7] = d.position.extend(1.).to_array();
        }
        frame[..4].copy_from_slice(&view.view_projection().to_cols_array_2d());
        frame[4] = view.eye().extend(time).to_array();
        frame[5] = [self.count as f32, base as f32, body.mass.scale, 0.];
        frame[6] = body.mass.center.extend(0.).to_array();
        for (row, light) in frame[8..].iter_mut().zip(body.barrage.flashes) {
            *row = light.to_array();
        }
        queue.write_buffer(&self.stream.uniform, 0, bytemuck::cast_slice(&frame));
        queue.write_buffer(&self.stream.data, 0, bytemuck::cast_slice(&self.instances));
    }
    pub fn draw(&self, pass: &mut w::RenderPass<'_>) {
        self.stream.bind(pass);
        pass.set_index_buffer(self.indices.slice(..), w::IndexFormat::Uint32);
        if !self.dispersed {
            pass.draw_indexed(self.surface.clone(), 0, 0..1);
        }
        pass.draw_indexed(self.drops.clone(), self.count, 0..DROPS as u32);
        pass.draw_indexed(self.missile.clone(), self.count, DROPS as u32..self.bodies);
    }
}
