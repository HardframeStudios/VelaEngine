//! Synthetic rig: analytic scene -> jittered HDR + depth -> the real PostProcessor -> f32 readback.
use anyhow::{Context, Result, ensure};
use vela::{
    gpu::wgpu as w,
    post::{contracts::post_contract, *},
    prelude::*,
    shader::compile_glsl_str,
};

pub struct Rig {
    pub device: w::Device,
    pub queue: w::Queue,
    pub name: String,
}

pub fn half_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    if v.is_nan() {
        return 0x7e00;
    }
    let a = v.abs();
    if a >= 65520. {
        return sign | 0x7c00;
    }
    if a < 6.103_515_6e-5 {
        return sign | (a * 16_777_216.).round_ties_even() as u16;
    }
    let e = ((b >> 23) & 0xff) as i32 - 112;
    let m = b & 0x7f_ffff;
    let base = ((e as u32) << 10) | (m >> 13);
    let rest = m & 0x1fff;
    let up = u32::from(rest > 0x1000 || (rest == 0x1000 && base & 1 == 1));
    sign | (base + up) as u16
}

pub fn half_value(h: u16) -> f32 {
    let sign = if h & 0x8000 == 0 { 1. } else { -1. };
    let (e, m) = (i32::from(h >> 10 & 31), f32::from(h & 1023));
    sign * match e {
        0 => m * 2f32.powi(-24),
        31 if m == 0. => f32::INFINITY,
        31 => f32::NAN,
        _ => (1. + m / 1024.) * 2f32.powi(e - 15),
    }
}

impl Rig {
    pub fn new() -> Result<Self> {
        let mut descriptor = vela::gpu::instance_descriptor();
        if std::env::var_os("AUDIT_VULKAN").is_some() {
            descriptor.backends = w::Backends::VULKAN;
        }
        let instance = w::Instance::new(descriptor);
        let adapter = pollster::block_on(instance.request_adapter(&w::RequestAdapterOptions {
            power_preference: w::PowerPreference::HighPerformance,
            ..Default::default()
        }))?;
        // lavapipe rejects the engine descriptor; the standalone post crate needs no features.
        let (device, queue) = match pollster::block_on(vela::gpu::request_device(&adapter)) {
            Ok(pair) => pair,
            Err(e) => {
                eprintln!("request_device: {e}; using the default descriptor");
                let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
                pollster::block_on(adapter.request_device(&Default::default()))?
            }
        };
        let info = adapter.get_info();
        Ok(Self {
            device,
            queue,
            name: format!("{} ({:?})", info.name, info.backend),
        })
    }

    pub fn texture(&self, format: w::TextureFormat, [width, height]: [u32; 2]) -> w::Texture {
        self.device.create_texture(&w::TextureDescriptor {
            label: Some("audit"),
            size: w::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format,
            usage: w::TextureUsages::RENDER_ATTACHMENT
                | w::TextureUsages::COPY_SRC
                | w::TextureUsages::COPY_DST
                | w::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
    }

    pub fn write(&self, texture: &w::Texture, bytes: &[u8], stride: u32) {
        self.queue.write_texture(
            texture.as_image_copy(),
            bytes,
            w::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride * texture.width()),
                rows_per_image: None,
            },
            texture.size(),
        );
    }

    /// Rgba32Float readback.
    pub fn read(&self, texture: &w::Texture) -> Result<Vec<[f32; 4]>> {
        ensure!(texture.format() == w::TextureFormat::Rgba32Float);
        let row = (texture.width() * 16).next_multiple_of(256);
        let buffer = self.device.create_buffer(&w::BufferDescriptor {
            label: None,
            size: u64::from(row) * u64::from(texture.height()),
            usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            w::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: w::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            texture.size(),
        );
        self.queue.submit([encoder.finish()]);
        buffer.slice(..).map_async(w::MapMode::Read, |_| {});
        self.device.poll(w::PollType::wait_indefinitely())?;
        let bytes = buffer.slice(..).get_mapped_range()?;
        let mut out = Vec::with_capacity((texture.width() * texture.height()) as usize);
        for line in bytes.chunks_exact(row as usize) {
            for px in line[..texture.width() as usize * 16].as_chunks::<16>().0 {
                out.push(bytemuck::pod_read_unaligned(px));
            }
        }
        Ok(out)
    }

    /// Rgba16Float readback (the LightingPipeline target in these PoCs).
    pub fn read_half(&self, texture: &w::Texture) -> Result<Vec<Vec3>> {
        ensure!(texture.format() == w::TextureFormat::Rgba16Float);
        let row = (texture.width() * 8).next_multiple_of(256);
        let buffer = self.device.create_buffer(&w::BufferDescriptor {
            label: None,
            size: u64::from(row) * u64::from(texture.height()),
            usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            w::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: w::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            texture.size(),
        );
        self.queue.submit([encoder.finish()]);
        buffer.slice(..).map_async(w::MapMode::Read, |_| {});
        self.device.poll(w::PollType::wait_indefinitely())?;
        let bytes = buffer.slice(..).get_mapped_range()?;
        let mut out = Vec::with_capacity((texture.width() * texture.height()) as usize);
        for line in bytes.chunks_exact(row as usize) {
            for px in line[..texture.width() as usize * 8].as_chunks::<8>().0 {
                let h: [u16; 4] = bytemuck::pod_read_unaligned(px);
                out.push(Vec3::new(
                    half_value(h[0]),
                    half_value(h[1]),
                    half_value(h[2]),
                ));
            }
        }
        Ok(out)
    }

    /// Recompile the temporal resolve with textual edits. Every anchor must exist.
    pub fn resolve_variant(
        &self,
        post: &PostProcessor,
        edits: &[(&str, &str)],
    ) -> Result<w::RenderPipeline> {
        let mut temporal =
            include_str!("../../crates/vela-post/src/shaders/temporal.glsl").to_owned();
        for (from, to) in edits {
            ensure!(temporal.matches(from).count() == 1, "anchor: {from}");
            temporal = temporal.replace(from, to);
        }
        let source = include_str!("../../crates/vela-post/src/shaders/post.glsl")
            .replace("#version 450", "#version 450\n#define VELA_UPSCALE 1");
        let mut contract = post_contract();
        contract.entry_points.clear();
        let contract = contract
            .vertex_entry("fullscreen_vs")
            .fragment_entry("taa_fs");
        let module = compile_glsl_str(
            &source,
            &[
                (
                    "fullscreen.glsl",
                    include_str!("../../crates/vela-post/src/shaders/fullscreen.glsl"),
                ),
                (
                    "frame.glsl",
                    include_str!("../../crates/vela-post/src/shaders/frame.glsl"),
                ),
                (
                    "meter.glsl",
                    include_str!("../../crates/vela-post/src/shaders/meter.glsl"),
                ),
                (
                    "composite.glsl",
                    include_str!("../../crates/vela-post/src/shaders/composite.glsl"),
                ),
                ("temporal.glsl", &temporal),
            ],
            contract,
        )?
        .create_shader_module(&self.device, Some("variant"));
        Ok(graph::fullscreen(
            &self.device,
            &post.pipelines.render_layout,
            &module,
            "taa_fs",
            graph::HDR,
        ))
    }

    /// A composite which only copies the resolved image (no unsharp filter).
    pub fn copy_composite(&self, post: &PostProcessor) -> Result<w::RenderPipeline> {
        let mut contract = post_contract();
        contract.entry_points.clear();
        let contract = contract
            .vertex_entry("fullscreen_vs")
            .fragment_entry("copy_fs");
        let source = r#"#version 450
#include "fullscreen.glsl"
#ifdef STAGE_FRAGMENT
#include "frame.glsl"
void main() { o_color = texelFetch(source_tex,ivec2(gl_FragCoord.xy),0); }
#endif"#;
        let module = compile_glsl_str(
            source,
            &[
                (
                    "fullscreen.glsl",
                    include_str!("../../crates/vela-post/src/shaders/fullscreen.glsl"),
                ),
                (
                    "frame.glsl",
                    include_str!("../../crates/vela-post/src/shaders/frame.glsl"),
                ),
            ],
            contract,
        )?
        .create_shader_module(&self.device, Some("copy"));
        Ok(graph::fullscreen(
            &self.device,
            &post.pipelines.render_layout,
            &module,
            "copy_fs",
            w::TextureFormat::Rgba32Float,
        ))
    }
}

/// One view: input textures at render size, f32 output at display size.
pub struct View<'a> {
    pub rig: &'a Rig,
    pub post: PostProcessor,
    pub color: w::Texture,
    pub depth: w::Texture,
    pub out: w::Texture,
}

impl<'a> View<'a> {
    pub fn new(rig: &'a Rig, render: [u32; 2], display: [u32; 2], settings: PostSettings) -> Self {
        Self {
            rig,
            post: PostProcessor::new(&rig.device, w::TextureFormat::Rgba32Float, settings),
            color: rig.texture(w::TextureFormat::Rgba16Float, render),
            depth: rig.texture(w::TextureFormat::R32Float, render),
            out: rig.texture(w::TextureFormat::Rgba32Float, display),
        }
    }

    pub fn upload(&self, color: &[Vec3], depth: &[f32]) {
        let mut half = Vec::with_capacity(color.len());
        half.extend(color.iter().map(|c| [c.x, c.y, c.z, 1.].map(half_bits)));
        self.rig.write(&self.color, bytemuck::cast_slice(&half), 8);
        self.rig.write(&self.depth, bytemuck::cast_slice(depth), 4);
    }

    pub fn encode(&mut self, frame: PostFrame) {
        let mut encoder = self.rig.device.create_command_encoder(&Default::default());
        let [color, depth, target] =
            [&self.color, &self.depth, &self.out].map(|t| t.create_view(&Default::default()));
        self.post.encode(
            &self.rig.queue,
            &mut encoder,
            PostInputs {
                color: &color,
                depth: &depth,
                velocity: None,
                target: &target,
            },
            frame,
        );
        self.rig.queue.submit([encoder.finish()]);
    }

    pub fn read(&self) -> Result<Vec<[f32; 4]>> {
        self.rig.read(&self.out)
    }
}

pub fn halton(mut i: u32, base: u32) -> f32 {
    let (mut f, mut r) = (1., 0.);
    while i > 0 {
        f /= base as f32;
        r += f * (i % base) as f32;
        i /= base;
    }
    r
}

/// Display-pixel box reference and jittered raster of one analytic scene.
pub struct Camera2 {
    pub projection: Mat4,
    pub eye: Vec3,
}

pub trait Field: Fn(Vec3, Vec3) -> (Vec3, f32) + Sync {}
impl<T: Fn(Vec3, Vec3) -> (Vec3, f32) + Sync> Field for T {}

impl Camera2 {
    pub fn view(&self) -> Mat4 {
        Mat4::from_translation(-self.eye)
    }
    /// uv is unjittered. Returns radiance and reverse-Z device depth (0 = sky).
    pub fn sample(&self, world: &impl Field, uv: Vec2) -> (Vec3, f32) {
        let ndc = uv * Vec2::new(2., -2.) + Vec2::new(-1., 1.);
        let p = self.projection;
        let ray = Vec3::new(ndc.x / p.x_axis.x, ndc.y / p.y_axis.y, -1.);
        let (c, d) = world(self.eye, ray);
        if !d.is_finite() {
            return (c, 0.);
        }
        (c, (p.w_axis.z - p.z_axis.z * d) / d)
    }
    pub fn raster(
        &self,
        world: &impl Field,
        [w, h]: [u32; 2],
        jitter_uv: Vec2,
    ) -> (Vec<Vec3>, Vec<f32>) {
        let size = Vec2::new(w as f32, h as f32);
        let mut out = (
            Vec::with_capacity((w * h) as usize),
            Vec::with_capacity((w * h) as usize),
        );
        for y in 0..h {
            for x in 0..w {
                let uv = (Vec2::new(x as f32, y as f32) + 0.5) / size - jitter_uv;
                let (c, z) = self.sample(world, uv);
                out.0.push(c);
                out.1.push(z);
            }
        }
        out
    }
    pub fn reference(&self, world: &impl Field, [w, h]: [u32; 2], n: u32) -> Vec<Vec3> {
        let size = Vec2::new(w as f32, h as f32);
        let mut out = vec![Vec3::ZERO; (w * h) as usize];
        std::thread::scope(|scope| {
            for (band, rows) in out.chunks_mut((w * h.div_ceil(8)) as usize).enumerate() {
                scope.spawn(move || {
                    for (i, px) in rows.iter_mut().enumerate() {
                        let x = i as u32 % w;
                        let y = i as u32 / w + band as u32 * h.div_ceil(8);
                        for s in 0..n * n {
                            let o = (Vec2::new((s % n) as f32, (s / n) as f32) + 0.5) / n as f32;
                            *px += self
                                .sample(world, (Vec2::new(x as f32, y as f32) + o) / size)
                                .0;
                        }
                        *px /= (n * n) as f32;
                    }
                });
            }
        });
        out
    }
}

pub fn rgb(v: &[[f32; 4]]) -> Vec<Vec3> {
    let mut out = Vec::with_capacity(v.len());
    out.extend(v.iter().map(|c| Vec3::new(c[0], c[1], c[2])));
    out
}

pub fn psnr(a: &[Vec3], b: &[Vec3], mask: impl Fn(usize) -> bool) -> f32 {
    let (mut sum, mut n) = (0f64, 0u32);
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if mask(i) {
            let d = x.clamp(Vec3::ZERO, Vec3::ONE) - y.clamp(Vec3::ZERO, Vec3::ONE);
            sum += f64::from(d.length_squared() / 3.);
            n += 1;
        }
    }
    (-10. * (sum / f64::from(n.max(1))).max(1e-12).log10()) as f32
}

pub fn projection(near: f32, far: f32) -> Result<Mat4> {
    Camera::perspective(60., near, far)
        .projection_matrix(1.)
        .context("projection")
}
