//! A single instanced draw for native-pass overlays. Coordinates in physical
//! pixels from the top left, colors in linear RGBA8. No texture or font uploads
//! unless `hud-images` is enabled and textures are registered.
pub mod polyline;
#[cfg(all(feature = "software", feature = "ui"))]
pub mod software;
use crate::{
    gpu::{DEPTH_FORMAT, wgpu as w},
    shader::{
        FAST_PIPELINE_OPTIONS, create_trusted_shader_module,
        gpu_bridge::{LazyPipeline, LazyRender, PipelineSet},
    },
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

/// Instanced textured quad uploaded by [`Hud::image`] under `feature = "hud-images"`.
#[cfg(feature = "hud-images")]
pub const HUD_IMAGE_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/hud_image.wgsl"));

#[cfg(feature = "hud-images")]
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct HudImageQuad {
    /// Origin and size in normalized device coordinates.
    pub rect: [f32; 4],
    /// Normalized UV origin and extent `[u0, v0, du, dv]`.
    pub uv: [f32; 4],
    /// Linear RGBA8 multiplier tint.
    pub tint: [u8; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HudBatchKind {
    Glyphs {
        start: u32,
        end: u32,
    },
    #[cfg(feature = "hud-images")]
    Images {
        texture: u32,
        start: u32,
        end: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HudBatch {
    pub clip: Option<[u32; 4]>,
    pub kind: HudBatchKind,
}

#[cfg(feature = "hud-images")]
pub struct HudImages {
    pub format: w::TextureFormat,
    pub depth_format: Option<w::TextureFormat>,
    pub pipeline: Option<LazyRender>,
    pub pipeline_no_depth: Option<LazyRender>,
    pub bind_group_layout: Option<w::BindGroupLayout>,
    pub default_sampler: Option<w::Sampler>,
    pub textures: Vec<Option<w::BindGroup>>,
    pub quads: Vec<HudImageQuad>,
    pub buffer: Option<w::Buffer>,
}

#[cfg(feature = "hud-images")]
impl HudImages {
    pub fn new(format: w::TextureFormat, depth_format: Option<w::TextureFormat>) -> Self {
        Self {
            format,
            depth_format,
            pipeline: None,
            pipeline_no_depth: None,
            bind_group_layout: None,
            default_sampler: None,
            textures: Vec::new(),
            quads: Vec::new(),
            buffer: None,
        }
    }

    pub fn ensure_layout(&mut self, device: &w::Device) {
        if self.bind_group_layout.is_none() {
            self.bind_group_layout = Some(device.create_bind_group_layout(
                &w::BindGroupLayoutDescriptor {
                    label: Some("vela hud image layout"),
                    entries: &[
                        w::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: w::ShaderStages::FRAGMENT,
                            ty: w::BindingType::Texture {
                                sample_type: w::TextureSampleType::Float { filterable: true },
                                view_dimension: w::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: None,
                        },
                        w::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: w::ShaderStages::FRAGMENT,
                            ty: w::BindingType::Sampler(w::SamplerBindingType::Filtering),
                            count: None,
                        },
                    ],
                },
            ));
        }
        if self.default_sampler.is_none() {
            self.default_sampler = Some(device.create_sampler(&w::SamplerDescriptor {
                label: Some("vela hud image sampler"),
                mag_filter: w::FilterMode::Linear,
                min_filter: w::FilterMode::Linear,
                mipmap_filter: w::MipmapFilterMode::Linear,
                ..Default::default()
            }));
        }
    }

    pub fn ensure_pipelines(&mut self, device: &w::Device) {
        if self.pipeline.is_some() && self.pipeline_no_depth.is_some() {
            return;
        }
        self.ensure_layout(device);
        let Some(bgl) = &self.bind_group_layout else {
            return;
        };
        let pipeline_layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela hud image pipeline layout"),
            bind_group_layouts: &[Some(bgl)],
            immediate_size: 0,
        });
        let source = HUD_IMAGE_SHADER;
        // SAFETY: Build-time Naga-validated `hud_image.glsl` matching `hud_image_contract()`.
        let module =
            unsafe { create_trusted_shader_module(device, Some("vela hud image"), source) };
        let make = |depth: Option<w::TextureFormat>| {
            let (module, layout, format) = (module.clone(), pipeline_layout.clone(), self.format);
            LazyPipeline::new(device, move |device| {
                device.create_render_pipeline(&w::RenderPipelineDescriptor {
                    label: Some("vela hud image"),
                    layout: Some(&layout),
                    vertex: w::VertexState {
                        module: &module,
                        entry_point: Some("vertex"),
                        compilation_options: FAST_PIPELINE_OPTIONS,
                        buffers: &[Some(w::VertexBufferLayout {
                            array_stride: size_of::<HudImageQuad>() as u64,
                            step_mode: w::VertexStepMode::Instance,
                            attributes: &w::vertex_attr_array![
                                0 => Float32x4,
                                1 => Float32x4,
                                2 => Unorm8x4
                            ],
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
            })
            .ahead()
        };
        let no_depth = make(None);
        let with_depth = match self.depth_format {
            Some(df) => make(Some(df)),
            None => no_depth.clone(),
        };
        self.pipeline = Some(with_depth);
        self.pipeline_no_depth = Some(no_depth);
    }

    pub fn make_bind_group(
        &mut self,
        device: &w::Device,
        view: &w::TextureView,
        sampler: Option<&w::Sampler>,
    ) -> Option<w::BindGroup> {
        // With the image come the pipelines that draw it, in time for `Hud::pipelines`.
        self.ensure_pipelines(device);
        let layout = self.bind_group_layout.as_ref()?;
        let sampler = sampler.or(self.default_sampler.as_ref())?;
        Some(device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela hud image texture"),
            layout,
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: w::BindingResource::TextureView(view),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: w::BindingResource::Sampler(sampler),
                },
            ],
        }))
    }
}

pub struct Hud {
    pub pipeline: LazyRender,
    pub pipeline_no_depth: LazyRender,
    pub buffer: Option<w::Buffer>,
    pub glyphs: Vec<Glyph>,
    /// NDC size of one physical pixel; Y is negative.
    pub pixel: [f32; 2],
    /// Physical viewport `[width, height]` passed to [`Hud::begin`].
    pub viewport: [u32; 2],
    /// Active clamped physical scissor rectangle `[x, y, w, h]`, or `None` when unclipped.
    pub clip: Option<[u32; 4]>,
    /// True when the active clip rect clamped to an empty area (draws are dropped cleanly).
    pub clip_empty: bool,
    /// Ordered draw batches; remains empty on the fast unclipped glyph-only path.
    pub batches: Vec<HudBatch>,
    #[cfg(feature = "hud-images")]
    pub images: HudImages,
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
        if self.clip_empty || w <= 0. || h <= 0. || (paint.top[3] == 0 && paint.bottom[3] == 0) {
            return;
        }
        // Reuse the mask words for 12.4 fixed-point radius/stroke and a
        // second color. All glyphs and panels stay in the same ordered draw.
        let fixed = |v: f32| u32::from((v * 16.).round() as u16);
        let [dx, dy] = self.pixel;
        let idx = self.glyphs.len();
        self.glyphs.push(Glyph {
            rect: [x * dx - 1., y * dy + 1., -w * dx, h * dy],
            color: paint.top,
            rows: [
                fixed(paint.radius) | (fixed(paint.stroke).max(u32::from(paint.stroke > 0.)) << 16),
                u32::from_le_bytes(paint.bottom),
            ],
        });
        self.record_glyph(idx);
    }
    fn set_clip(&mut self, rect: Option<crate::ui::Rect>) {
        Hud::set_clip(self, rect);
    }
    #[cfg(feature = "hud-images")]
    fn image(
        &mut self,
        rect: crate::ui::Rect,
        texture: crate::ui::TextureId,
        uv: crate::ui::Rect,
        tint: crate::ui::Color,
    ) {
        Hud::image(self, rect, texture.0, uv, tint);
    }
    fn polyline(&mut self, points: &[crate::ui::Point], thickness: f32, color: crate::ui::Color) {
        Hud::polyline(self, points, thickness, color);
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
            let module = module.clone();
            LazyPipeline::new(device, move |device| {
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
            })
            .ahead()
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
            viewport: [0, 0],
            clip: None,
            clip_empty: false,
            batches: Vec::new(),
            #[cfg(feature = "hud-images")]
            images: HudImages::new(format, depth_format),
        }
    }

    /// What drawing needs, images included once one is registered. In a browser, compile
    /// them before the first frame.
    pub fn pipelines(&self) -> PipelineSet {
        let mut set = PipelineSet::with_capacity(4);
        set.add(&self.pipeline).add(&self.pipeline_no_depth);
        #[cfg(feature = "hud-images")]
        for lazy in [&self.images.pipeline, &self.images.pipeline_no_depth]
            .into_iter()
            .flatten()
        {
            set.add(lazy);
        }
        set
    }

    pub fn begin(&mut self, width: u32, height: u32) {
        self.glyphs.clear();
        self.batches.clear();
        self.clip = None;
        self.clip_empty = false;
        self.viewport = [width, height];
        self.pixel = [2. / width.max(1) as f32, -2. / height.max(1) as f32];
        #[cfg(feature = "hud-images")]
        self.images.quads.clear();
    }

    /// Constrain subsequent draws to physical pixel rectangle `[x, y, w, h]`,
    /// clamped to the viewport passed to [`Hud::begin`]. Pass `None` to clear.
    #[inline]
    pub fn set_clip(&mut self, rect: Option<[f32; 4]>) {
        let Some([x, y, w, h]) = rect else {
            self.clip = None;
            self.clip_empty = false;
            return;
        };
        let [vw, vh] = self.viewport;
        if vw == 0
            || vh == 0
            || !x.is_finite()
            || !y.is_finite()
            || !w.is_finite()
            || !h.is_finite()
        {
            self.clip = None;
            self.clip_empty = true;
            return;
        }
        let x0 = x.floor().clamp(0., vw as f32) as u32;
        let y0 = y.floor().clamp(0., vh as f32) as u32;
        let x1 = (x + w.max(0.)).ceil().clamp(0., vw as f32) as u32;
        let y1 = (y + h.max(0.)).ceil().clamp(0., vh as f32) as u32;
        if x1 <= x0 || y1 <= y0 {
            self.clip = None;
            self.clip_empty = true;
        } else {
            self.clip = Some([x0, y0, x1 - x0, y1 - y0]);
            self.clip_empty = false;
        }
    }

    #[inline(always)]
    fn record_glyph(&mut self, index: usize) {
        if self.clip.is_none() && self.batches.is_empty() {
            return;
        }
        self.record_glyph_slow(index);
    }

    #[cold]
    fn record_glyph_slow(&mut self, index: usize) {
        if self.batches.is_empty() && index > 0 {
            self.batches.push(HudBatch {
                clip: None,
                kind: HudBatchKind::Glyphs {
                    start: 0,
                    end: index as u32,
                },
            });
        }
        let idx = index as u32;
        if let Some(HudBatch {
            clip,
            kind: HudBatchKind::Glyphs { end, .. },
        }) = self.batches.last_mut()
            && *clip == self.clip
            && *end == idx
        {
            *end = idx + 1;
            return;
        }
        self.batches.push(HudBatch {
            clip: self.clip,
            kind: HudBatchKind::Glyphs {
                start: idx,
                end: idx + 1,
            },
        });
    }

    pub fn record_glyph_range(&mut self, start: usize, end: usize) {
        if start >= end || (self.clip.is_none() && self.batches.is_empty()) {
            return;
        }
        if self.batches.is_empty() && start > 0 {
            self.batches.push(HudBatch {
                clip: None,
                kind: HudBatchKind::Glyphs {
                    start: 0,
                    end: start as u32,
                },
            });
        }
        let s = start as u32;
        let e = end as u32;
        if let Some(HudBatch {
            clip,
            kind: HudBatchKind::Glyphs { end: batch_end, .. },
        }) = self.batches.last_mut()
            && *clip == self.clip
            && *batch_end == s
        {
            *batch_end = e;
            return;
        }
        self.batches.push(HudBatch {
            clip: self.clip,
            kind: HudBatchKind::Glyphs { start: s, end: e },
        });
    }

    pub fn push(&mut self, [x, y, w, h]: [f32; 4], color: [u8; 4], rows: [u32; 2]) {
        if self.clip_empty || w == 0. || h == 0. {
            return;
        }
        let (y, h) = if h < 0. { (y + h, -h) } else { (y, h) };
        #[cfg(feature = "ui-kit")]
        let (x, w, rows) = if w < 0. {
            (x + w, -w, rows.map(|bits| bits.reverse_bits().swap_bytes()))
        } else {
            (x, w, rows)
        };
        let [dx, dy] = self.pixel;
        let idx = self.glyphs.len();
        self.glyphs.push(Glyph {
            rect: [x * dx - 1., y * dy + 1., w * dx, h * dy],
            color,
            rows,
        });
        self.record_glyph(idx);
    }

    pub fn rect(&mut self, rect: [f32; 4], color: [u8; 4]) {
        self.push(rect, color, [u32::MAX; 2]);
    }

    /// Single antialiased round-capped line segment in physical pixels, batched into the
    /// primary HUD draw with active hardware scissor clipping.
    pub fn line(&mut self, a: [f32; 2], b: [f32; 2], thickness: f32, color: [u8; 4]) {
        self.polyline(&[a, b], thickness, color);
    }

    /// Clipped, batched, analytically antialiased polyline with physical pixel `thickness`.
    /// Encodes oriented round-capped capsule segments directly into [`Self::glyphs`] using
    /// SIMD 4-segment packing (NEON / SSE2) with zero extra GPU pipelines or draw breaks.
    pub fn polyline(&mut self, points: &[[f32; 2]], thickness: f32, color: [u8; 4]) {
        if self.clip_empty
            || points.len() < 2
            || !thickness.is_finite()
            || thickness <= 0.
            || color[3] == 0
        {
            return;
        }
        let start = self.glyphs.len();
        polyline::pack_polyline_segments(
            &mut self.glyphs,
            points,
            self.pixel,
            self.viewport,
            thickness,
            color,
        );
        self.record_glyph_range(start, self.glyphs.len());
    }

    /// ASCII bitmap text. `scale` is the pixel size per font texel.
    pub fn text(&mut self, origin: [f32; 2], scale: f32, color: [u8; 4], text: &str) {
        if self.clip_empty {
            return;
        }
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

    /// Register a 2D texture view for [`Hud::image`] draws. Reuses freed slots.
    #[cfg(feature = "hud-images")]
    pub fn register_texture(
        &mut self,
        device: &w::Device,
        view: &w::TextureView,
        sampler: Option<&w::Sampler>,
    ) -> u32 {
        let Some(bg) = self.images.make_bind_group(device, view, sampler) else {
            return u32::MAX;
        };
        if let Some((slot, entry)) = self
            .images
            .textures
            .iter_mut()
            .enumerate()
            .find(|(_, entry)| entry.is_none())
        {
            *entry = Some(bg);
            return slot as u32;
        }
        let slot = self.images.textures.len() as u32;
        self.images.textures.push(Some(bg));
        slot
    }

    /// Register a texture view and wrap its slot as a [`crate::ui::TextureId`].
    #[cfg(all(feature = "hud-images", feature = "ui"))]
    pub fn register_ui_texture(
        &mut self,
        device: &w::Device,
        view: &w::TextureView,
        sampler: Option<&w::Sampler>,
    ) -> crate::ui::TextureId {
        crate::ui::TextureId(self.register_texture(device, view, sampler))
    }

    /// Rebind an existing texture slot (for example after recreating an offscreen sheet).
    #[cfg(feature = "hud-images")]
    pub fn update_texture(
        &mut self,
        device: &w::Device,
        id: u32,
        view: &w::TextureView,
        sampler: Option<&w::Sampler>,
    ) -> bool {
        let idx = id as usize;
        if idx >= self.images.textures.len() {
            return false;
        }
        let Some(bg) = self.images.make_bind_group(device, view, sampler) else {
            return false;
        };
        self.images.textures[idx] = Some(bg);
        true
    }

    /// Release a registered texture slot so its handle can be reused.
    #[cfg(feature = "hud-images")]
    pub fn unregister_texture(&mut self, id: u32) {
        if let Some(slot) = self.images.textures.get_mut(id as usize) {
            *slot = None;
        }
    }

    /// Queue a textured quad in physical pixels using atlas UV rect `[u0, v0, du, dv]`.
    #[cfg(feature = "hud-images")]
    pub fn image(&mut self, [x, y, w, h]: [f32; 4], texture: u32, uv: [f32; 4], tint: [u8; 4]) {
        if self.clip_empty || w <= 0. || h <= 0. || tint[3] == 0 {
            return;
        }
        if self.batches.is_empty() && !self.glyphs.is_empty() {
            self.batches.push(HudBatch {
                clip: None,
                kind: HudBatchKind::Glyphs {
                    start: 0,
                    end: self.glyphs.len() as u32,
                },
            });
        }
        let [dx, dy] = self.pixel;
        let idx = self.images.quads.len() as u32;
        self.images.quads.push(HudImageQuad {
            rect: [x * dx - 1., y * dy + 1., w * dx, h * dy],
            uv,
            tint,
        });
        if let Some(HudBatch {
            clip,
            kind:
                HudBatchKind::Images {
                    texture: prev_tex,
                    end,
                    ..
                },
        }) = self.batches.last_mut()
            && *clip == self.clip
            && *prev_tex == texture
            && *end == idx
        {
            *end = idx + 1;
            return;
        }
        self.batches.push(HudBatch {
            clip: self.clip,
            kind: HudBatchKind::Images {
                texture,
                start: idx,
                end: idx + 1,
            },
        });
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        #[cfg(feature = "hud-images")]
        if !self.images.quads.is_empty() {
            return false;
        }
        self.glyphs.is_empty()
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
        if self.is_empty() {
            return;
        }
        if !self.glyphs.is_empty() {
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
            if let Some(buffer) = &self.buffer {
                queue.write_buffer(buffer, 0, bytes);
            }
        }
        if self.batches.is_empty() {
            let Some(buffer) = &self.buffer else {
                return;
            };
            pass.set_pipeline(if with_depth {
                &self.pipeline
            } else {
                &self.pipeline_no_depth
            });
            pass.set_vertex_buffer(0, buffer.slice(..));
            pass.draw(0..4, 0..self.glyphs.len() as u32);
            return;
        }

        #[cfg(feature = "hud-images")]
        if !self.images.quads.is_empty() {
            self.images.ensure_pipelines(device);
            let bytes = bytemuck::cast_slice(&self.images.quads);
            let len = bytes.len() as u64;
            if self.images.buffer.as_ref().is_none_or(|b| b.size() < len) {
                self.images.buffer = Some(device.create_buffer(&w::BufferDescriptor {
                    label: Some("vela hud images"),
                    size: len.next_power_of_two(),
                    usage: w::BufferUsages::VERTEX | w::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
            }
            if let Some(buffer) = &self.images.buffer {
                queue.write_buffer(buffer, 0, bytes);
            }
        }

        let mut active_clip: Option<[u32; 4]> = None;
        let mut active_mode: u8 = 0; // 1 = glyphs, 2 = images
        let [vw, vh] = self.viewport;
        for batch in &self.batches {
            if batch.clip != active_clip {
                match batch.clip {
                    Some([x, y, w, h]) => pass.set_scissor_rect(x, y, w, h),
                    None if vw > 0 && vh > 0 => pass.set_scissor_rect(0, 0, vw, vh),
                    None => {}
                }
                active_clip = batch.clip;
            }
            match batch.kind {
                HudBatchKind::Glyphs { start, end } => {
                    let Some(buffer) = &self.buffer else {
                        continue;
                    };
                    if active_mode != 1 {
                        pass.set_pipeline(if with_depth {
                            &self.pipeline
                        } else {
                            &self.pipeline_no_depth
                        });
                        pass.set_vertex_buffer(0, buffer.slice(..));
                        active_mode = 1;
                    }
                    pass.draw(0..4, start..end);
                }
                #[cfg(feature = "hud-images")]
                HudBatchKind::Images {
                    texture,
                    start,
                    end,
                } => {
                    let Some(Some(bg)) = self.images.textures.get(texture as usize) else {
                        continue;
                    };
                    let Some(buffer) = &self.images.buffer else {
                        continue;
                    };
                    let pipeline = if with_depth {
                        self.images.pipeline.as_ref()
                    } else {
                        self.images.pipeline_no_depth.as_ref()
                    };
                    let Some(pipeline) = pipeline else {
                        continue;
                    };
                    if active_mode != 2 {
                        pass.set_pipeline(pipeline);
                        pass.set_vertex_buffer(0, buffer.slice(..));
                        active_mode = 2;
                    }
                    pass.set_bind_group(0, bg, &[]);
                    pass.draw(0..4, start..end);
                }
            }
        }
        if active_clip.is_some() && vw > 0 && vh > 0 {
            pass.set_scissor_rect(0, 0, vw, vh);
        }
    }

    /// Encode a load-preserving color-only HUD overlay pass over `target`.
    pub fn render_overlay(
        &mut self,
        encoder: &mut w::CommandEncoder,
        device: &w::Device,
        queue: &w::Queue,
        target: &w::TextureView,
    ) {
        if self.is_empty() {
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
