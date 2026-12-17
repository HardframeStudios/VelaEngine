//! Distant-observer Schwarzschild trajectories. Spherical symmetry reduces
//! every null ray to its own plane. Tabulate inverse radius vs. polar angle
//! once, rather than marching every screen pixel on every frame.
use super::cosmos::{FOV, PIVOT, hash};
use anyhow::Result;
use std::f32::consts::PI;
use vela::{
    glam::Mat3,
    gpu::wgpu as w,
    optics::gpu::{SkyPass, pipeline},
    prelude::*,
};

pub const DUST: u32 = 96_000;
pub const MASS_SOLAR: f32 = 100_000_000.;
pub const HAWKING_K: f32 = 6.17e-8 / MASS_SOLAR;
const RAYS: usize = 2048;
const STEPS: usize = 512;
const CRITICAL: f32 = 2.598_076;

/// Units: Schwarzschild radius = 1. u'' = 3u²/2 - u, u(0)=0, u'(0)=1/b.
/// Concentrate the impact parameters quadratically around the photon orbit.
/// RG packs u as two UNORM bytes; BA similarly packs the escape angle.
fn trajectories() -> Vec<[u8; 4]> {
    let mut map = vec![[0; 4]; RAYS * STEPS];
    let h = 3. * PI / (STEPS - 1) as f32;
    let acceleration = |u: f32| u * (1.5 * u - 1.);
    for i in 0..RAYS {
        let x = i as f32 / (RAYS - 1) as f32 * 6. - CRITICAL.sqrt();
        let impact = CRITICAL + x * x.abs();
        let (mut u, mut v) = (0., impact.max(0.001).recip());
        let mut escape = 0.;
        for step in 1..STEPS {
            // Fourth-order Runge-Kutta. Stop at the horizon or at infinity.
            let a = acceleration(u);
            let v2 = v + 0.5 * h * a;
            let a2 = acceleration(u + 0.5 * h * v);
            let v3 = v + 0.5 * h * a2;
            let a3 = acceleration(u + 0.5 * h * v2);
            let v4 = v + h * a3;
            let a4 = acceleration(u + h * v3);
            let du = h / 6. * (v + 2. * (v2 + v3) + v4);
            v += h / 6. * (a + 2. * (a2 + a3) + a4);
            u += du;
            if u <= 0. {
                escape = (step as f32 - u / du) / (STEPS - 1) as f32;
                break;
            }
            if u >= 1. {
                // Hold captured rays at the horizon; interpolating back to
                // u=0 would invent a second disk inside the black shadow.
                for row in map[step * RAYS..].as_chunks_mut::<RAYS>().0 {
                    row[i][..2].fill(255);
                }
                break;
            }
            let bytes = ((u * 65535.).round() as u16).to_be_bytes();
            map[step * RAYS + i][..2].copy_from_slice(&bytes);
        }
        map[i][2..].copy_from_slice(&((escape * 65535.).round() as u16).to_be_bytes());
    }
    map
}

/// One repeating density map in log-radius / azimuth. Differential rotation
/// advects the 96k bright knots without streaming vertex buffers every frame.
fn plasma() -> Vec<u8> {
    let mut pixels: Vec<u8> = (0..1024 * 1024).map(|i| (hash(i) * 160.) as u8).collect();
    for i in 0..DUST {
        let at = (hash(i ^ 0xa67bc231) * (pixels.len() - 1) as f32) as usize;
        pixels[at] = 255;
    }
    pixels
}

fn upload(
    device: &w::Device,
    queue: &w::Queue,
    format: w::TextureFormat,
    width: u32,
    height: u32,
    bytes: &[u8],
) -> w::TextureView {
    let size = w::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&w::TextureDescriptor {
        label: Some("Geodesic / plasma table"),
        size,
        format,
        dimension: w::TextureDimension::D2,
        mip_level_count: 1,
        sample_count: 1,
        usage: w::TextureUsages::TEXTURE_BINDING | w::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        texture.as_image_copy(),
        bytes,
        w::TexelCopyBufferLayout {
            bytes_per_row: Some(bytes.len() as u32 / height),
            ..Default::default()
        },
        size,
    );
    texture.create_view(&Default::default())
}

pub struct Horizon {
    pub uniform: w::Buffer,
    pub hawking: bool,
}
impl Horizon {
    pub fn new(
        device: &w::Device,
        queue: &w::Queue,
        sky: &w::TextureView,
    ) -> Result<(Self, SkyPass)> {
        let shader = super::sky_shader::compile()?;
        let layout = shader
            .contract
            .create_bind_group_layout(device, 0, Some("horizon"));
        let module = shader.create_shader_module(device, Some("Schwarzschild sky"));
        let pipeline = pipeline(
            device,
            &layout,
            &module,
            "sky_vs",
            "sky_fs",
            Some(w::CompareFunction::Equal),
        );
        let uniform = device.create_buffer(&w::BufferDescriptor {
            label: Some("Observer"),
            size: 112,
            usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rays = upload(
            device,
            queue,
            w::TextureFormat::Rgba8Unorm,
            RAYS as u32,
            STEPS as u32,
            bytemuck::cast_slice(&trajectories()),
        );
        let plasma = upload(
            device,
            queue,
            w::TextureFormat::R8Unorm,
            1024,
            1024,
            &plasma(),
        );
        let sampler = device.create_sampler(&w::SamplerDescriptor {
            address_mode_u: w::AddressMode::Repeat,
            address_mode_v: w::AddressMode::Repeat,
            min_filter: w::FilterMode::Linear,
            mag_filter: w::FilterMode::Linear,
            ..Default::default()
        });
        let entry = |binding, resource| w::BindGroupEntry { binding, resource };
        let group = device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("Observer"),
            layout: &layout,
            entries: &[
                entry(0, uniform.as_entire_binding()),
                entry(1, w::BindingResource::TextureView(sky)),
                entry(2, w::BindingResource::TextureView(&rays)),
                entry(3, w::BindingResource::TextureView(&plasma)),
                entry(4, w::BindingResource::Sampler(&sampler)),
            ],
        });
        Ok((
            Self {
                uniform,
                hawking: true,
            },
            SkyPass { pipeline, group },
        ))
    }

    pub fn update(
        &self,
        queue: &w::Queue,
        camera: &Transform,
        size: w::Extent3d,
        time: f32,
        sky_only: bool,
    ) {
        let eye = camera.rotation.inverse();
        let normal = Vec3::new(-0.135, 1., -0.095).normalize();
        // Inclined secondary active nucleus; orbital period is compressed to 28 s.
        let (s, c) = (0.74 + time * (2. * PI / 28.)).sin_cos();
        let companion = eye * Vec3::new(c, 0.58 * s, 0.814_616_5 * s) * 10.6;
        let half_height = (FOV.to_radians() * 0.5).tan();
        let scale =
            camera.position.distance(PIVOT) * half_height / if sky_only { 0.39 } else { 0.342 };
        let [mut x, mut y, mut z] = Mat3::from_quat(camera.rotation)
            .to_cols_array_2d()
            .map(|v| Vec3::from(v).extend(0.).to_array());
        x[3] = if sky_only { 0. } else { 1.06 };
        y[3] = companion.truncate().length().atan2(companion.z);
        z[3] = y[3].sin();
        let frame = [
            x,
            y,
            z,
            (eye * normal).extend(time).to_array(),
            companion
                .extend(if self.hawking { HAWKING_K } else { 0. })
                .to_array(),
            (eye * Vec3::new(0.29, 1., 0.19).normalize())
                .extend(scale)
                .to_array(),
            [size.width as f32, size.height as f32, half_height, CRITICAL],
        ];
        queue.write_buffer(&self.uniform, 0, bytemuck::cast_slice(&frame));
    }
}
