//! A single instanced draw for native-pass overlays. Coordinates in physical
//! pixels from the top left, colors in linear RGBA8. No texture or font uploads.
#[cfg(all(feature = "software", feature = "ui"))]
pub mod software;
use crate::{
    gpu::{DEPTH_FORMAT, wgpu as w},
    shader::{FAST_PIPELINE_OPTIONS, create_trusted_shader_module},
};
use font8x8::legacy::BASIC_LEGACY;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Glyph {
    /// Origin and size in normalized device coordinates.
    /// With `ui-kit`, a negative encoded width tags a panel instead of a glyph.
    pub rect: [f32; 4],
    pub color: [u8; 4],
    /// Eight rows of eight bits, least significant bit leftmost.
    pub rows: [u32; 2],
}

pub struct Hud {
    pub pipeline: w::RenderPipeline,
    pub pipeline_no_depth: w::RenderPipeline,
    pub buffer: Option<w::Buffer>,
    pub glyphs: Vec<Glyph>,
    /// NDC size of one physical pixel; Y is negative.
    pub pixel: [f32; 2],
}
#[cfg(feature = "ui")]
impl crate::ui::Painter for Hud {
    fn rect(&mut self, rect: [f32; 4], color: [u8; 4]) {
        Hud::rect(self, rect, color);
    }
    fn text(&mut self, origin: [f32; 2], scale: f32, color: [u8; 4], label: &str) {
        Hud::text(self, origin, scale, color, label);
    }
    #[cfg(feature = "ui-kit")]
    fn panel(&mut self, [x, y, w, h]: crate::ui::Rect, paint: crate::ui::kit::Paint) {
        if w <= 0. || h <= 0. || (paint.top[3] == 0 && paint.bottom[3] == 0) {
            return;
        }
        // Reuse the mask words for 12.4 fixed-point radius/stroke and a
        // second color. All glyphs and panels stay in the same ordered draw.
        let fixed = |v: f32| u32::from((v * 16.).round() as u16);
        let [dx, dy] = self.pixel;
        self.glyphs.push(Glyph {
            rect: [x * dx - 1., y * dy + 1., -w * dx, h * dy],
            color: paint.top,
            rows: [
                fixed(paint.radius) | (fixed(paint.stroke).max(u32::from(paint.stroke > 0.)) << 16),
                u32::from_le_bytes(paint.bottom),
            ],
        });
    }
}
impl Hud {
    pub fn new(device: &w::Device, format: w::TextureFormat) -> Self {
        Self::with_depth_format(device, format, Some(DEPTH_FORMAT))
    }

    /// Construct a HUD overlay targeting `format` with an optional depth attachment format.
    /// Both `pipeline` (for `depth_format`) and `pipeline_no_depth` (for color-only passes)
    /// are available on the returned [`Hud`].
    pub fn with_depth_format(
        device: &w::Device,
        format: w::TextureFormat,
        depth_format: Option<w::TextureFormat>,
    ) -> Self {
        let source = include_str!(concat!(env!("OUT_DIR"), "/hud.wgsl"));
        // SAFETY: Build-time Naga-validated `hud.glsl` matching `hud_contract()`.
        let module = unsafe { create_trusted_shader_module(device, Some("vela hud"), source) };
        let make = |depth: Option<w::TextureFormat>| {
            device.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some("vela hud"),
                layout: None,
                vertex: w::VertexState {
                    module: &module,
                    entry_point: Some("vertex"),
                    compilation_options: FAST_PIPELINE_OPTIONS,
                    buffers: &[Some(w::VertexBufferLayout {
                        array_stride: size_of::<Glyph>() as u64,
                        step_mode: w::VertexStepMode::Instance,
                        attributes: &w::vertex_attr_array![0=>Float32x4,1=>Unorm8x4,2=>Uint32x2],
                    })],
                },
                fragment: Some(w::FragmentState {
                    module: &module,
                    entry_point: Some("fragment"),
                    compilation_options: FAST_PIPELINE_OPTIONS,
                    targets: &[Some(w::ColorTargetState {
                        format,
                        blend: Some(w::BlendState::ALPHA_BLENDING),
                        write_mask: w::ColorWrites::ALL,
                    })],
                }),
                primitive: w::PrimitiveState {
                    topology: w::PrimitiveTopology::TriangleStrip,
                    ..Default::default()
                },
                depth_stencil: depth.map(|df| w::DepthStencilState {
                    format: df,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(w::CompareFunction::Always),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: vela_shader::pipeline_cache!(device),
            })
        };
        let pipeline_no_depth = make(None);
        let pipeline = match depth_format {
            Some(df) => make(Some(df)),
            None => pipeline_no_depth.clone(),
        };
        Self {
            pipeline,
            pipeline_no_depth,
            buffer: None,
            glyphs: Vec::with_capacity(256),
            pixel: [0.; 2],
        }
    }
    pub fn begin(&mut self, width: u32, height: u32) {
        self.glyphs.clear();
        self.pixel = [2. / width.max(1) as f32, -2. / height.max(1) as f32];
    }
    pub fn push(&mut self, [x, y, w, h]: [f32; 4], color: [u8; 4], rows: [u32; 2]) {
        #[cfg(feature = "ui-kit")]
        let (x, w, rows) = if w < 0. {
            (x + w, -w, rows.map(|bits| bits.reverse_bits().swap_bytes()))
        } else {
            (x, w, rows)
        };
        let [dx, dy] = self.pixel;
        self.glyphs.push(Glyph {
            rect: [x * dx - 1., y * dy + 1., w * dx, h * dy],
            color,
            rows,
        });
    }
    pub fn rect(&mut self, rect: [f32; 4], color: [u8; 4]) {
        self.push(rect, color, [u32::MAX; 2]);
    }
    /// ASCII bitmap text. `scale` is the pixel size per font texel.
    pub fn text(&mut self, origin: [f32; 2], scale: f32, color: [u8; 4], text: &str) {
        let [mut x, mut y] = origin;
        let side = scale * 8.;
        for c in text.chars() {
            if c == '\n' {
                x = origin[0];
                y += scale * 11.;
                continue;
            }
            if c != ' ' {
                let [r0, r1, r2, r3, r4, r5, r6, r7] = *BASIC_LEGACY
                    .get(c as usize)
                    .unwrap_or(&BASIC_LEGACY[b'?' as usize]);
                self.push(
                    [x, y, side, side],
                    color,
                    [
                        u32::from_le_bytes([r0, r1, r2, r3]),
                        u32::from_le_bytes([r4, r5, r6, r7]),
                    ],
                );
            }
            x += side;
        }
    }
    /// Upload and append to a Vela color pass matching this HUD's configured depth format.
    pub fn draw(&mut self, device: &w::Device, queue: &w::Queue, pass: &mut w::RenderPass<'_>) {
        self.draw_with_pipeline(device, queue, pass, true);
    }

    /// Upload and append to a color-only render pass without any depth attachment.
    pub fn draw_without_depth(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        pass: &mut w::RenderPass<'_>,
    ) {
        self.draw_with_pipeline(device, queue, pass, false);
    }

    pub fn draw_with_pipeline(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        pass: &mut w::RenderPass<'_>,
        with_depth: bool,
    ) {
        if self.glyphs.is_empty() {
            return;
        }
        let bytes = bytemuck::cast_slice(&self.glyphs);
        let len = bytes.len() as u64;
        if self.buffer.as_ref().is_none_or(|b| b.size() < len) {
            self.buffer = Some(device.create_buffer(&w::BufferDescriptor {
                label: Some("vela glyphs"),
                size: len.next_power_of_two(),
                usage: w::BufferUsages::VERTEX | w::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let Some(buffer) = &self.buffer else {
            return;
        };
        queue.write_buffer(buffer, 0, bytes);
        pass.set_pipeline(if with_depth {
            &self.pipeline
        } else {
            &self.pipeline_no_depth
        });
        pass.set_vertex_buffer(0, buffer.slice(..));
        pass.draw(0..4, 0..self.glyphs.len() as u32);
    }

    /// Encode a load-preserving color-only HUD overlay pass over `target`.
    pub fn render_overlay(
        &mut self,
        encoder: &mut w::CommandEncoder,
        device: &w::Device,
        queue: &w::Queue,
        target: &w::TextureView,
    ) {
        if self.glyphs.is_empty() {
            return;
        }
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("vela hud overlay"),
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load: w::LoadOp::Load,
                    store: w::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        self.draw_without_depth(device, queue, &mut pass);
    }
}
