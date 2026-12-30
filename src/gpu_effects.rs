//! Single-pass reverse-Z effects. Upload once before submitting a draw; no
//! readback or per-particle draw calls. Both paths accept linear HDR targets.
use crate::shader::gpu_bridge::{LazyPipeline, LazyRender};
#[cfg(any(feature = "gpu-water", feature = "particle-sprites"))]
use crate::view::RenderList;
use wgpu as w;

#[cfg(feature = "particle-sprites")]
pub const SPRITES_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/sprites.wgsl"));
#[cfg(feature = "gpu-water")]
pub const WATER_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/water.wgsl"));

pub struct Stream {
    pub pipeline: LazyRender,
    pub group: w::BindGroup,
    pub uniform: w::Buffer,
    pub data: w::Buffer,
}
impl Stream {
    pub fn new(
        device: &w::Device,
        format: w::TextureFormat,
        source: impl Into<std::borrow::Cow<'static, str>>,
        uniform_size: u64,
        bytes: u64,
        blend: Option<w::BlendState>,
    ) -> Option<Self> {
        Self::with_targets(
            device,
            source,
            uniform_size,
            bytes,
            &[Some(w::ColorTargetState {
                format,
                blend,
                write_mask: w::ColorWrites::ALL,
            })],
            blend.is_none(),
        )
    }
    pub fn with_targets(
        device: &w::Device,
        source: impl Into<std::borrow::Cow<'static, str>>,
        uniform_size: u64,
        bytes: u64,
        targets: &[Option<w::ColorTargetState>],
        write_depth: bool,
    ) -> Option<Self> {
        let module = device.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("effect"),
            source: w::ShaderSource::Wgsl(source.into()),
        });
        Self::with_module(device, &module, uniform_size, bytes, targets, write_depth)
    }
    pub fn with_module(
        device: &w::Device,
        module: &w::ShaderModule,
        uniform_size: u64,
        bytes: u64,
        targets: &[Option<w::ColorTargetState>],
        write_depth: bool,
    ) -> Option<Self> {
        Self::with_module_entry(
            device,
            module,
            "fragment",
            uniform_size,
            bytes,
            targets,
            write_depth,
        )
    }
    /// The shader sees `uniform` at binding 0 of group 0 and `data`, read-only, at binding 1.
    pub fn with_module_entry(
        device: &w::Device,
        module: &w::ShaderModule,
        fragment_entry: &str,
        uniform_size: u64,
        bytes: u64,
        targets: &[Option<w::ColorTargetState>],
        write_depth: bool,
    ) -> Option<Self> {
        if bytes == 0
            || bytes
                > device
                    .limits()
                    .max_storage_buffer_binding_size
                    .min(device.limits().max_buffer_size)
        {
            return None;
        }
        let entry = |binding, ty| w::BindGroupLayoutEntry {
            binding,
            visibility: w::ShaderStages::VERTEX_FRAGMENT,
            ty: w::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bindings = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label: Some("effect"),
            entries: &[
                entry(0, w::BufferBindingType::Uniform),
                entry(1, w::BufferBindingType::Storage { read_only: true }),
            ],
        });
        let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("effect"),
            bind_group_layouts: &[Some(&bindings)],
            immediate_size: 0,
        });
        let (module, targets) = (module.clone(), targets.to_vec());
        let fragment_entry = fragment_entry.to_owned();
        let pipeline = LazyPipeline::new(device, move |device| {
            device.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some("effect"),
                layout: Some(&layout),
                vertex: w::VertexState {
                    module: &module,
                    entry_point: Some("vertex"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(w::FragmentState {
                    module: &module,
                    entry_point: Some(&fragment_entry),
                    targets: &targets,
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: Some(w::DepthStencilState {
                    format: super::DEPTH_FORMAT,
                    depth_write_enabled: Some(write_depth),
                    depth_compare: Some(w::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                cache: vela_shader::pipeline_cache!(device),
                multiview_mask: None,
            })
        })
        .ahead();
        let make = |size, usage| {
            device.create_buffer(&w::BufferDescriptor {
                label: None,
                size,
                usage: usage | w::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let uniform = make(uniform_size, w::BufferUsages::UNIFORM);
        let data = make(bytes, w::BufferUsages::STORAGE);
        let group = device.create_bind_group(&w::BindGroupDescriptor {
            label: None,
            layout: &bindings,
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: data.as_entire_binding(),
                },
            ],
        });
        Some(Self {
            pipeline,
            group,
            uniform,
            data,
        })
    }
    pub fn bind(&self, pass: &mut w::RenderPass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
    }
}

/// Blending and shading mode for [`Sprites`].
#[cfg(feature = "particle-sprites")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpriteMode {
    /// Additive soft Gaussian glow (`One + One`), ideal for sparks, embers, and fire.
    #[default]
    AdditiveGlow,
    /// Alpha-blended lit teardrop droplets (`SrcAlpha / OneMinusSrcAlpha`, `ColorWrites::COLOR`
    /// to preserve `hdr_view` alpha for `mip-blur`), ideal for blood, ichor, oil, mud, and debris.
    AlphaLit,
    /// [`Self::AlphaLit`], and multiplies the alpha of the target by the light that gets through:
    /// for a scene color in linear HDR that TAA resolves. Set `PostProcessor::transparent` for
    /// each frame that draws any.
    AlphaLitMask,
}

/// Optional world-space spotlight or point light (e.g. handheld flashlight) evaluated alongside
/// [`SpriteLight`]'s directional light in [`SpriteMode::AlphaLit`]. `range <= 0.0` disables it.
#[cfg(feature = "particle-sprites")]
#[derive(Clone, Copy, Debug)]
pub struct SpriteSpot {
    pub position: glam::Vec3,
    pub direction: glam::Vec3,
    pub color: glam::Vec3,
    pub intensity: f32,
    pub range: f32,
    pub cos_inner: f32,
    pub cos_outer: f32,
}

#[cfg(feature = "particle-sprites")]
impl Default for SpriteSpot {
    fn default() -> Self {
        Self {
            position: glam::Vec3::ZERO,
            direction: glam::Vec3::NEG_Z,
            color: glam::Vec3::ONE,
            intensity: 0.0,
            range: 0.0,
            cos_inner: 0.92,
            cos_outer: 0.75,
        }
    }
}

#[cfg(all(feature = "particle-sprites", any(feature = "csm", feature = "hdr")))]
impl From<crate::lighting::HdrExtraSpot> for SpriteSpot {
    fn from(s: crate::lighting::HdrExtraSpot) -> Self {
        Self {
            position: glam::Vec3::from_array(s.position),
            direction: glam::Vec3::from_array(s.direction),
            color: glam::Vec3::from_array(s.color),
            intensity: 1.0,
            range: s.range,
            cos_inner: s.cos_inner,
            cos_outer: s.cos_outer,
        }
    }
}

/// Directional + optional local spotlight wet-highlight lighting used when [`SpriteMode::AlphaLit`] is active.
#[cfg(feature = "particle-sprites")]
#[derive(Clone, Copy, Debug)]
pub struct SpriteLight {
    /// View-space light direction (normalized on upload).
    pub direction: glam::Vec3,
    /// Direct light radiance color.
    pub color: glam::Vec3,
    /// Ambient fill radiance.
    pub ambient: glam::Vec3,
    /// Wet Blinn-Phong specular strength.
    pub specular_strength: f32,
    /// Wet Blinn-Phong specular exponent.
    pub specular_power: f32,
    /// Optional world-space flashlight/spotlight evaluated simultaneously with directional light.
    pub spot: SpriteSpot,
}

#[cfg(feature = "particle-sprites")]
impl Default for SpriteLight {
    fn default() -> Self {
        Self {
            direction: glam::Vec3::new(0.35, 0.78, 0.52),
            color: glam::Vec3::splat(1.0),
            ambient: glam::Vec3::splat(0.22),
            specular_strength: 0.75,
            specular_power: 48.0,
            spot: SpriteSpot::default(),
        }
    }
}

#[cfg(feature = "particle-sprites")]
pub struct Sprites {
    pub stream: Stream,
    pub mode: SpriteMode,
    pub light: SpriteLight,
    pub instances: Vec<[[f32; 4]; 3]>,
}
#[cfg(feature = "particle-sprites")]
impl Sprites {
    pub fn new(device: &w::Device, format: w::TextureFormat, capacity: u32) -> Option<Self> {
        Self::new_with_mode(device, format, capacity, SpriteMode::AdditiveGlow)
    }

    pub fn new_alpha_lit(
        device: &w::Device,
        format: w::TextureFormat,
        capacity: u32,
    ) -> Option<Self> {
        Self::new_with_mode(device, format, capacity, SpriteMode::AlphaLit)
    }

    pub fn new_with_mode(
        device: &w::Device,
        format: w::TextureFormat,
        capacity: u32,
        mode: SpriteMode,
    ) -> Option<Self> {
        let (blend, entry, write_mask) = match mode {
            SpriteMode::AdditiveGlow => (
                w::BlendState {
                    color: w::BlendComponent {
                        src_factor: w::BlendFactor::One,
                        dst_factor: w::BlendFactor::One,
                        operation: w::BlendOperation::Add,
                    },
                    alpha: w::BlendComponent {
                        src_factor: w::BlendFactor::Zero,
                        dst_factor: w::BlendFactor::One,
                        operation: w::BlendOperation::Add,
                    },
                },
                "fragment",
                w::ColorWrites::ALL,
            ),
            SpriteMode::AlphaLit => (
                w::BlendState::ALPHA_BLENDING,
                "fragment_alpha_lit",
                w::ColorWrites::COLOR,
            ),
            SpriteMode::AlphaLitMask => (
                w::BlendState {
                    color: w::BlendState::ALPHA_BLENDING.color,
                    alpha: w::BlendComponent {
                        src_factor: w::BlendFactor::Zero,
                        dst_factor: w::BlendFactor::OneMinusSrcAlpha,
                        operation: w::BlendOperation::Add,
                    },
                },
                "fragment_alpha_lit",
                w::ColorWrites::ALL,
            ),
        };
        let module = device.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("sprites"),
            source: w::ShaderSource::Wgsl(SPRITES_SHADER.into()),
        });
        let stream = Stream::with_module_entry(
            device,
            &module,
            entry,
            240,
            u64::from(capacity) * 48,
            &[Some(w::ColorTargetState {
                format,
                blend: Some(blend),
                write_mask,
            })],
            false,
        )?;
        Some(Self {
            stream,
            mode,
            light: SpriteLight::default(),
            instances: Vec::with_capacity(capacity as usize),
        })
    }

    /// Clear `instances` once per frame; append as many styled pools as fit.
    /// Scales radius by `Particle::size` and velocity streak shutter by `Particle::length`.
    pub fn append(
        &mut self,
        rows: &[crate::particles::Particle],
        style: crate::particles::Style,
    ) -> usize {
        let n = rows
            .len()
            .min(((self.stream.data.size() / 48) as usize).saturating_sub(self.instances.len()));
        self.instances.extend(rows[..n].iter().map(|p| {
            let (color, radius) = style.sample(p.phase());
            [
                p.position.extend(radius * p.size).to_array(),
                p.velocity.extend(style.shutter * p.length).to_array(),
                color.to_array(),
            ]
        }));
        n
    }

    pub fn upload(&self, queue: &w::Queue, view: &RenderList) {
        let [a, b, c, d] = view.view_projection().to_cols_array_2d();
        let vm = view.view_matrix();
        let [va, vb, vc, vd] = glam::Mat4::from(vm).to_cols_array_2d();
        let p = view.projection_matrix();
        let ldir = self.light.direction.normalize_or(glam::Vec3::Y);
        let sp = self.light.spot;
        let (spot_pos, spot_dir, spot_col) = if sp.range > 0.0 && sp.intensity > 0.0 {
            let vp = vm.transform_point3(sp.position);
            let vdir = vm
                .transform_vector3(sp.direction)
                .normalize_or(glam::Vec3::NEG_Z);
            (
                [vp.x, vp.y, vp.z, sp.range.recip()],
                [vdir.x, vdir.y, vdir.z, sp.cos_outer],
                [
                    sp.color.x * sp.intensity,
                    sp.color.y * sp.intensity,
                    sp.color.z * sp.intensity,
                    sp.cos_inner,
                ],
            )
        } else {
            ([0.; 4], [0., 0., -1., 1.], [0.; 4])
        };
        let frame = [
            a,
            b,
            c,
            d,
            va,
            vb,
            vc,
            vd,
            [p.x_axis.x, p.y_axis.y, 0., 0.],
            [ldir.x, ldir.y, ldir.z, self.light.specular_strength],
            [
                self.light.color.x,
                self.light.color.y,
                self.light.color.z,
                self.light.specular_power,
            ],
            [
                self.light.ambient.x,
                self.light.ambient.y,
                self.light.ambient.z,
                0.,
            ],
            spot_pos,
            spot_dir,
            spot_col,
        ];
        queue.write_buffer(&self.stream.uniform, 0, bytemuck::cast_slice(&frame));
        queue.write_buffer(&self.stream.data, 0, bytemuck::cast_slice(&self.instances));
    }
    pub fn draw(&self, pass: &mut w::RenderPass<'_>) {
        self.stream.bind(pass);
        pass.draw(0..6, 0..self.instances.len() as u32);
    }
}

/// The fine ripples, caustics and ruler of [`WaterPatch`] repeat after this many metres on every
/// axis: a whole number, and 1130 turns to within a millimetre.
#[cfg(feature = "gpu-water")]
pub const WATER_PATTERN_PERIOD: f64 = 7100.;

#[cfg(feature = "gpu-water")]
pub struct WaterPatch {
    pub stream: Stream,
    pub indices: w::Buffer,
    pub top_indices: u32,
    pub size: [u32; 2],
    pub origin: glam::Vec2,
    pub spacing: f32,
    /// Row-major [vertical displacement, vertical speed, dye, foam].
    pub cells: Vec<[f32; 4]>,
    pub sun: glam::Vec3,
    pub grid: f32,
    pub sides: bool,
    /// Where the zero of the scene lies in the fine ripples, caustics and ruler.
    pub pattern: [f64; 3],
}
#[cfg(feature = "gpu-water")]
impl WaterPatch {
    pub fn new(
        device: &w::Device,
        format: w::TextureFormat,
        [width, height]: [u32; 2],
        spacing: f32,
    ) -> Option<Self> {
        use w::util::DeviceExt;
        let n = width.checked_mul(height)?;
        if width.min(height) < 2 || !spacing.is_finite() || spacing <= 0. {
            return None;
        }
        let count = 6 * (u64::from(width + 1) * u64::from(height + 1) - 4);
        if count > u64::from(u32::MAX) || count * 4 > device.limits().max_buffer_size {
            return None;
        }
        let stream = Stream::new(device, format, WATER_SHADER, 432, u64::from(n) * 16, None)?;
        let mut ids = Vec::with_capacity(count as usize);
        for y in 0..height - 1 {
            for x in 0..width - 1 {
                let i = y * width + x;
                ids.extend_from_slice(&[i, i + width, i + 1, i + 1, i + width, i + width + 1]);
            }
        }
        let top_indices = ids.len() as u32;
        let mut skirt =
            |a, b| ids.extend_from_slice(&[a + n, b + n, a + 2 * n, b + n, b + 2 * n, a + 2 * n]);
        for x in 0..width - 1 {
            skirt(x, x + 1);
            skirt(n - width + x, n - width + x + 1);
        }
        for i in (0..n - width).step_by(width as usize) {
            skirt(i, i + width);
            skirt(i + width - 1, i + 2 * width - 1);
        }
        let indices = device.create_buffer_init(&w::util::BufferInitDescriptor {
            label: Some("water patch"),
            contents: bytemuck::cast_slice(&ids),
            usage: w::BufferUsages::INDEX,
        });
        Some(Self {
            stream,
            indices,
            top_indices,
            size: [width, height],
            origin: glam::Vec2::ZERO,
            spacing,
            cells: vec![[0.; 4]; n as usize],
            sun: glam::Vec3::new(-0.68, 0.46, -0.58).normalize(),
            grid: 0.,
            sides: false,
            pattern: [0.; 3],
        })
    }
    /// Move the patch by `by` together with its fine pattern: the same patch in new
    /// coordinates. Move the waves with [`crate::water::Water::shift_origin`].
    pub fn shift_origin(&mut self, by: glam::Vec3) {
        self.origin += glam::Vec2::new(by.x, by.z);
        for (pattern, by) in self.pattern.iter_mut().zip(by.to_array()) {
            *pattern -= f64::from(by);
        }
    }
    /// Set `dynamic` to false for purely analytic waves or a static cell map.
    pub fn upload(
        &self,
        queue: &w::Queue,
        view: &RenderList,
        water: &crate::water::Water,
        time: f32,
        dynamic: bool,
    ) {
        let mut frame = [[0.; 4]; 27];
        frame[..4].copy_from_slice(&view.view_projection().to_cols_array_2d());
        frame[4] = view
            .parallel()
            .unwrap_or_else(|| view.eye())
            .extend(time)
            .to_array();
        frame[5] = [self.origin.x, self.origin.y, self.spacing, water.level];
        frame[6] = [
            self.size[0] as f32,
            self.size[1] as f32,
            water.depth,
            water.waves.len().min(8) as f32,
        ];
        frame[7] = water.scatter.extend(water.roughness).to_array();
        frame[8] = water.absorption.extend(self.grid).to_array();
        frame[9] = self
            .sun
            .extend(f32::from(view.parallel().is_some()))
            .to_array();
        for (to, p) in frame[26].iter_mut().zip(self.pattern) {
            *to = (p - (p / WATER_PATTERN_PERIOD).round() * WATER_PATTERN_PERIOD) as f32;
        }
        for (pair, w) in frame[10..26]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(&water.waves)
        {
            pair[0] = [w.direction.x, w.direction.y, w.k, w.amplitude];
            pair[1] = [
                w.horizontal,
                w.phase - time * (w.omega + w.k * w.direction.dot(water.current)),
                0.,
                0.,
            ];
        }
        queue.write_buffer(&self.stream.uniform, 0, bytemuck::cast_slice(&frame));
        if dynamic {
            queue.write_buffer(&self.stream.data, 0, bytemuck::cast_slice(&self.cells));
        }
    }
    pub fn draw(&self, pass: &mut w::RenderPass<'_>) {
        self.stream.bind(pass);
        pass.set_index_buffer(self.indices.slice(..), w::IndexFormat::Uint32);
        let count = if self.sides {
            (self.indices.size() / 4) as u32
        } else {
            self.top_indices
        };
        pass.draw_indexed(0..count, 0, 0..1);
    }
}
