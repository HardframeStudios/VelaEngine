//! A persistent height strip mesh and an optional grain stream. Each surface
//! sample is four bytes on the wire. A compute pass caches a normal, ambient
//! visibility and sun visibility in four more bytes on the GPU. Moving the
//! camera does not invalidate the cache, even for dynamic piles.
use crate::{
    sand::{Chart, GranularMaterial, Grid, MATERIALS, Mixture, Patch, StaticSand, Topology},
    view::{RenderList, normalized_frustum_planes},
};
use glam::{Vec2, Vec3, Vec3Swizzles};
use std::ops::Range;
use wgpu as w;

pub const SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/sand.wgsl"));
/// Limit longitude amplification in both the horizon kernel and its
/// invalidation footprint where meridians converge at the poles.
pub const MIN_EAST_PITCH: f32 = 0.015;

/// Lower the rim of a moving sector under its parent, in metres. The centre
/// can move continuously, independently of integral shifts of the grid.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SectorSkirt {
    pub center: Vec2,
    pub inner: f32,
    pub outer: f32,
    pub depth: f32,
    /// Uniform lowering while the whole level enters or leaves view.
    pub sink: f32,
}
impl SectorSkirt {
    pub fn displacement(self, p: Vec2) -> f32 {
        if self.depth == 0. {
            return self.sink;
        }
        let t = ((p.distance(self.center) - self.inner) / (self.outer - self.inner)).clamp(0., 1.);
        self.sink + self.depth * t * t * (3. - 2. * t)
    }
    pub fn valid(self) -> bool {
        self.center.is_finite()
            && self.inner >= 0.
            && self.outer.is_finite()
            && self.depth >= 0.
            && self.sink >= 0.
            && (self.sink + self.depth).is_finite()
            && (self.depth == 0. || self.outer > self.inner)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SandStyle {
    /// Use the same palette as the solver. All distances are metres.
    pub mixture: Mixture,
    pub ambient: Vec3,
    /// Direction towards the key light. Changing it invalidates the cached horizon.
    pub sun: Vec3,
    pub intensity: f32,
    pub exposure: f32,
    pub glint: f32,
    pub shadow_radius: u32,
    /// Visual magnification of the diameter distribution. Mass is unaffected.
    pub grain_scale: f32,
    /// Minimum projected radius of an airborne grain in pixels.
    pub pixel_radius: f32,
    /// World-space direction and strength of wind-formed surface ripples.
    /// A zero pitch disables the procedural fine detail entirely.
    pub wind: Vec3,
    pub ripple_pitch: f32,
    /// Bias in octaves for procedural surface detail. +1 filters as if
    /// the pixel footprint were twice as wide. No effect on the solver.
    pub mip_bias: f32,
    /// Maximum projected spacing of a decimated globe in pixels. Zero
    /// preserves the original topology. Plates and local grids are exact.
    pub cell_pixels: f32,
    pub skirt: SectorSkirt,
    /// Optional cutaway walls down to this elevation in metres.
    pub base: Option<f32>,
    /// Set to a positive vertical interval in metres for a contour survey.
    pub contours: f32,
}
impl Default for SandStyle {
    fn default() -> Self {
        Self {
            mixture: Mixture::default(),
            ambient: Vec3::new(0.185, 0.254, 0.44),
            sun: Vec3::new(-0.77, 0.27, -0.625),
            intensity: 3.7,
            exposure: 1.,
            glint: 1.,
            shadow_radius: 96,
            grain_scale: 1.,
            pixel_radius: 0.53,
            wind: Vec3::X,
            ripple_pitch: 0.,
            mip_bias: 0.,
            cell_pixels: 1.875,
            skirt: SectorSkirt::default(),
            base: None,
            contours: 0.,
        }
    }
}

/// A persistent seed keeps the same sub-grains attached to a flying parcel.
/// For a splash, `motion` is (direction.x, age in seconds, direction.z).
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct GrainPacket {
    pub center: [f32; 3],
    pub pigment: u32,
    pub motion: [f32; 3],
    pub seed: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Spray {
    pub copies: u32,
    pub run: f32,
    pub lifetime: f32,
    pub bounce: f32,
    pub dispersion: f32,
    /// Exposure in seconds for airborne motion streaks. Zero keeps the
    /// sampled grains circular, regardless of their velocity.
    pub shutter: f32,
}
impl Default for Spray {
    fn default() -> Self {
        Self {
            copies: 12,
            run: 0.032,
            lifetime: 0.23,
            bounce: 0.009,
            dispersion: 0.003,
            shutter: 0.,
        }
    }
}

pub struct SandFrame<'a> {
    pub view: &'a RenderList,
    pub viewport: [u32; 2],
    /// Pass `DynamicSand::take_dirty()` or `Patch::default()` if unchanged.
    pub dirty: Patch,
    /// In-flight packets first, followed by the rolling/splash packets.
    pub packets: &'a [GrainPacket],
    pub flying: usize,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Work {
    pub surface_bytes: usize,
    pub packet_bytes: usize,
    pub bake_rows: u32,
    pub bake_cells: usize,
    pub surface_vertices: u32,
    pub grains: u32,
}

impl std::ops::AddAssign for Work {
    fn add_assign(&mut self, rhs: Self) {
        self.surface_bytes += rhs.surface_bytes;
        self.packet_bytes += rhs.packet_bytes;
        self.bake_rows += rhs.bake_rows;
        self.bake_cells += rhs.bake_cells;
        self.surface_vertices += rhs.surface_vertices;
        self.grains += rhs.grains;
    }
}

/// Enlarge the edit by the footprint of normal, cavity and horizon probes.
/// On a plate only receivers down-light need a new shadow. On the globe
/// longitude converges towards the poles, and receivers can cross the seam.
pub fn receivers(grid: Grid, dirty: &Patch, sun: Vec3, reach: u32) -> Patch {
    if dirty.is_empty() {
        return Patch::default();
    }
    let [width, height] = grid.size;
    let expand = |span: &Range<u32>, limit: u32, towards: f32| {
        let before = (towards.ceil() as u32).max(4);
        let after = ((-towards).ceil() as u32).max(4);
        span.start.saturating_sub(before)..(span.end + after).min(limit)
    };
    if let Some(r) = grid.radius() {
        let reach = reach.max(4);
        let z = dirty.z.start.saturating_sub(reach)..(dirty.z.end + reach).min(height);
        let lat = |row: u32| (grid.origin.y + row as f32 * grid.spacing).abs() / r;
        let east = lat(z.start).max(lat(z.end - 1)).cos().max(MIN_EAST_PITCH);
        let halo = (reach as f32 / east).ceil() as u32;
        let x = if grid.topology == Topology::Globe
            && (dirty.x.start < halo || dirty.x.end + halo > width)
        {
            0..width
        } else {
            dirty.x.start.saturating_sub(halo)..(dirty.x.end + halo).min(width)
        };
        Patch { x, z }
    } else {
        let offset = sun * (reach as f32 / sun.x.hypot(sun.z).max(0.001));
        Patch {
            x: expand(&dirty.x, width, offset.x),
            z: expand(&dirty.z, height, offset.z),
        }
    }
}

/// One power-of-two spacing for the whole globe, including the seam. During
/// the last part of an octave, odd vertices collapse onto even neighbours.
/// At the switch the two strip meshes have identical triangles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReliefLod {
    pub stride: u32,
    pub morph: f32,
}
impl Default for ReliefLod {
    fn default() -> Self {
        Self {
            stride: 1,
            morph: 0.,
        }
    }
}
impl ReliefLod {
    pub const MORPH_START: f32 = 1.6;
    pub fn select(rows: u32, pitch_pixels: f32, limit: f32) -> Self {
        let mut lod = Self::default();
        if !(limit > 0. && pitch_pixels > 0.) {
            return lod;
        }
        let ratio = limit / pitch_pixels;
        // Keep at least four parallels, and never skip a seam on odd atlases.
        while rows / lod.stride >= 8 && rows.is_multiple_of(2 * lod.stride) {
            let scale = ratio / lod.stride as f32;
            if scale < 2. {
                let t = ((scale - Self::MORPH_START) / (2. - Self::MORPH_START)).clamp(0., 1.);
                lod.morph = t * t * (3. - 2. * t);
                break;
            }
            lod.stride *= 2;
        }
        lod
    }
}

/// A conservative horizon and frustum test for blocks of strips. Bounds
/// only expand on edits. No per-vertex CPU work when orbiting or zooming.
pub struct Globe {
    pub heights: [i32; 2],
    pub lod: ReliefLod,
    /// Visible quad columns × strip instances. Adjacent tiles share a draw.
    pub strips: Vec<Patch>,
}
impl Globe {
    pub const SECTORS: u32 = 32;
    pub const LOCAL_SECTORS: u32 = 12;
    pub fn new() -> Self {
        let n = Self::SECTORS as usize;
        Self {
            heights: [i32::MAX, i32::MIN],
            lod: ReliefLod::default(),
            strips: Vec::with_capacity(n * (n / 2 + 1)),
        }
    }
    pub fn update(
        &mut self,
        view: &RenderList,
        sand: &StaticSand,
        dirty: &Patch,
        viewport: [u32; 2],
        style: &SandStyle,
    ) -> u32 {
        let grid = sand.grid;
        let [w, h] = grid.size;
        let Some(r) = grid.radius() else {
            return 0;
        };
        if dirty.len() == sand.cells.len() {
            self.heights = [i32::MAX, i32::MIN];
        }
        if !dirty.is_empty() {
            let mut lo = self.heights[0];
            let mut hi = self.heights[1];
            for row in dirty.z.clone() {
                let start = (row * w + dirty.x.start) as usize;
                for &packed in &sand.cells[start..start + dirty.x.len()] {
                    lo = lo.min(packed);
                    hi = hi.max(packed);
                }
            }
            self.heights = [lo, hi];
        }
        let [low, high] = self
            .heights
            .map(|p| r + grid.datum() + (p >> 8) as f32 * grid.quantum());
        self.strips.clear();
        // Only a complete globe has a duplicate seam and two polar strips.
        let closed = grid.topology == Topology::Globe;
        let low = if closed {
            low
        } else {
            low - style.skirt.depth - style.skirt.sink
        };
        let cell_pixels = style.cell_pixels;
        let eye = view.eye();
        let distance = eye.length();
        let p = view.projection_matrix();
        self.lod = if closed && cell_pixels > 0. && p.w_axis.w == 0. && distance > high && low > 0.
        {
            let focal = (p.x_axis.x.abs() * viewport[0] as f32)
                .max(p.y_axis.y.abs() * viewport[1] as f32)
                * 0.5;
            let pixels = focal * grid.spacing * (high / r) / (distance - high);
            ReliefLod::select(h, pixels, cell_pixels)
        } else {
            ReliefLod::default()
        };
        let stride = self.lod.stride;
        let spacing = grid.spacing * stride as f32;
        let (columns, rows, bands) = if closed {
            (w / stride, h / stride + 1, Self::SECTORS)
        } else {
            (w - 1, h - 1, Self::LOCAL_SECTORS)
        };
        let step = columns.max(rows).div_ceil(bands);
        let diagonal = spacing / r * std::f32::consts::SQRT_2;
        let margin = if self.lod.morph > 0. { diagonal } else { 0. };
        // Chords dip below their vertices. Shrink the occluding sphere
        // by a whole cell diagonal and allow the full height of the relief.
        let inner = low * (diagonal + margin).cos();
        if inner <= 0. || low <= 0. {
            self.strips.push(Patch::full([columns, rows]));
            return 2 * (columns + 1) * rows;
        }
        let axis = eye.normalize_or_zero();
        let half = step as f32 * diagonal * 0.5 + margin;
        let horizon = if !closed || distance <= inner || p.w_axis.w != 0. {
            f32::NEG_INFINITY
        } else {
            let limit = (inner / distance).acos() + (inner / high).acos() + half;
            limit.min(std::f32::consts::PI).cos()
        };
        let planes = normalized_frustum_planes(view.view_projection());
        let reach = high * half + (high - low) * 0.5;
        let mut vertices = 0;
        for row in (0..rows).step_by(step as usize) {
            let end = (row + step).min(rows);
            let mut start = None;
            let z = (row + end) as f32 * 0.5 - f32::from(closed);
            for x in (0..columns).step_by(step as usize) {
                let right = (x + step).min(columns);
                let mid = Vec2::new((x + right) as f32 * 0.5, z);
                let dir = grid.world(grid.origin + mid * spacing, 0.) / r;
                let center = (dir * ((high + low) * 0.5)).extend(1.);
                let visible =
                    axis.dot(dir) >= horizon && planes.iter().all(|p| p.dot(center) >= -reach);
                if visible && start.is_none() {
                    start = Some(x);
                }
                if (!visible || right == columns)
                    && let Some(left) = start.take()
                {
                    let stop = if visible { right } else { x };
                    vertices += 2 * (stop - left + 1) * (end - row);
                    self.strips.push(Patch {
                        x: left..stop,
                        z: row..end,
                    });
                }
            }
        }
        vertices
    }
}
impl Default for Globe {
    fn default() -> Self {
        Self::new()
    }
}

pub struct SandPass {
    pub style: SandStyle,
    pub spray: Spray,
    pub grid: Grid,
    pub frame: w::Buffer,
    pub cells: w::Texture,
    pub globe: Option<Globe>,
    pub facets: w::Buffer,
    pub packets: w::Buffer,
    pub surface: w::RenderPipeline,
    pub grains: Option<w::RenderPipeline>,
    pub render_group: w::BindGroup,
    pub bake: w::ComputePipeline,
    pub bake_group: w::BindGroup,
    pub cached_light: Option<(Vec3, u32)>,
    pub work: Work,
}

impl SandPass {
    /// Set `capacity` to zero for a surface-only pass: no grain pipeline or
    /// stream allocation beyond the single minimum-size binding.
    pub fn new(
        device: &w::Device,
        format: w::TextureFormat,
        grid: Grid,
        capacity: usize,
    ) -> Option<Self> {
        let stream = u64::try_from(capacity.max(1))
            .ok()?
            .checked_mul(size_of::<GrainPacket>() as u64)?;
        let limits = device.limits();
        if stream
            > limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size)
        {
            return None;
        }
        let packets = device.create_buffer(&w::BufferDescriptor {
            label: Some("sand packets"),
            size: stream,
            usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let module = device.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("sand"),
            source: w::ShaderSource::Wgsl(SHADER.into()),
        });
        let bindings = crate::shader_contracts::sand_contract().bind_group_layout_entries(0);
        // The cache is writable only in the compute layout.
        let bind = |label, stages| {
            let entries: Vec<_> = bindings
                .iter()
                .filter(|e| e.visibility.intersects(stages))
                .copied()
                .collect();
            let group_layout = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &entries,
            });
            device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(&group_layout)],
                immediate_size: 0,
            })
        };
        let bake_layout = bind("sand bake", w::ShaderStages::COMPUTE);
        let bake = device.create_compute_pipeline(&w::ComputePipelineDescriptor {
            label: Some("sand bake"),
            layout: Some(&bake_layout),
            module: &module,
            entry_point: Some("bake"),
            compilation_options: Default::default(),
            cache: vela_shader::pipeline_cache!(device),
        });
        let layout = bind("sand draw", w::ShaderStages::VERTEX_FRAGMENT);
        let pipeline = |vs, fs, topology| {
            device.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some(vs),
                layout: Some(&layout),
                vertex: w::VertexState {
                    module: &module,
                    entry_point: Some(vs),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(w::FragmentState {
                    module: &module,
                    entry_point: Some(fs),
                    targets: &[Some(format.into())],
                    compilation_options: Default::default(),
                }),
                primitive: w::PrimitiveState {
                    topology,
                    ..Default::default()
                },
                depth_stencil: Some(w::DepthStencilState {
                    format: super::DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(w::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                cache: vela_shader::pipeline_cache!(device),
                multiview_mask: None,
            })
        };
        let surface = pipeline(
            "surface_vs",
            "surface_fs",
            w::PrimitiveTopology::TriangleStrip,
        );
        let grains = (capacity > 0)
            .then(|| pipeline("grain_vs", "grain_fs", w::PrimitiveTopology::TriangleList));
        Self::allocate(device, grid, surface, grains, bake, packets)
    }

    /// A second field with independent geometry and lighting, sharing
    /// compiled pipelines and the packet buffer. At most one field in
    /// such a group may carry a non-empty stream per submission.
    pub fn layer(&self, device: &w::Device, grid: Grid) -> Option<Self> {
        let mut layer = Self::allocate(
            device,
            grid,
            self.surface.clone(),
            self.grains.clone(),
            self.bake.clone(),
            self.packets.clone(),
        )?;
        layer.style = self.style;
        layer.spray = self.spray;
        Some(layer)
    }

    pub fn allocate(
        device: &w::Device,
        grid: Grid,
        surface: w::RenderPipeline,
        grains: Option<w::RenderPipeline>,
        bake: w::ComputePipeline,
        packets: w::Buffer,
    ) -> Option<Self> {
        let bytes = u64::try_from(grid.len_checked()?).ok()? * 4;
        let limits = device.limits();
        if bytes
            > limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size)
            || grid.size.into_iter().any(|n| {
                n > limits.max_texture_dimension_2d
                    || n.div_ceil(8) > limits.max_compute_workgroups_per_dimension
            })
        {
            return None;
        }
        let buffer = |label, size, usage| {
            device.create_buffer(&w::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let frame = buffer(
            "sand frame",
            crate::shader_contracts::SAND_FRAME_BYTES,
            w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
        );
        let cells = device.create_texture(&w::TextureDescriptor {
            label: Some("sand heights"),
            size: w::Extent3d {
                width: grid.size[0],
                height: grid.size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: w::TextureFormat::R32Uint,
            usage: w::TextureUsages::TEXTURE_BINDING | w::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let surface_map = cells.create_view(&Default::default());
        let facets = buffer("sand light cache", bytes, w::BufferUsages::STORAGE);
        let resources = [
            frame.as_entire_binding(),
            w::BindingResource::TextureView(&surface_map),
            packets.as_entire_binding(),
            facets.as_entire_binding(),
            facets.as_entire_binding(),
        ];
        let bindings = crate::shader_contracts::sand_contract().bind_group_layout_entries(0);
        let bind = |label, layout: &w::BindGroupLayout, stages| {
            let entries = bindings
                .iter()
                .filter(|e| e.visibility.intersects(stages))
                .map(|e| w::BindGroupEntry {
                    binding: e.binding,
                    resource: resources[e.binding as usize].clone(),
                })
                .collect::<Vec<_>>();
            device.create_bind_group(&w::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &entries,
            })
        };
        let render_group = bind(
            "sand draw",
            &surface.get_bind_group_layout(0),
            w::ShaderStages::VERTEX_FRAGMENT,
        );
        let bake_group = bind(
            "sand bake",
            &bake.get_bind_group_layout(0),
            w::ShaderStages::COMPUTE,
        );
        Some(Self {
            style: SandStyle::default(),
            spray: Spray::default(),
            grid,
            frame,
            cells,
            globe: grid.radius().map(|_| Globe::new()),
            facets,
            packets,
            surface,
            grains,
            render_group,
            bake,
            bake_group,
            cached_light: None,
            work: Work::default(),
        })
    }

    /// Upload and optionally relight changed samples before the render pass.
    /// Returns `None` on a grid, range or stream capacity mismatch. The first
    /// call uploads the entire surface; invalidate `cached_light` to replace it.
    pub fn prepare(
        &mut self,
        queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
        sand: &StaticSand,
        input: SandFrame<'_>,
    ) -> Option<Work> {
        let SandFrame {
            view,
            viewport,
            dirty,
            packets,
            flying,
        } = input;
        let packet_bytes = size_of_val(packets);
        let filter = self.style.mip_bias.exp2();
        if self.grid != sand.grid
            || sand.cells.len() != self.grid.len_checked()?
            || !dirty.valid(self.grid.size)
            || viewport.contains(&0)
            || flying > packets.len()
            || self.spray.copies > u32::MAX / 3
            || packet_bytes as u64 > self.packets.size()
            || (!packets.is_empty() && self.grains.is_none())
            || !self
                .style
                .mixture
                .materials
                .into_iter()
                .all(GranularMaterial::valid)
            || !(self.style.grain_scale.is_finite() && self.style.grain_scale > 0.)
            || !(self.style.ripple_pitch.is_finite() && self.style.ripple_pitch >= 0.)
            || !filter.is_normal()
            || !(self.style.cell_pixels.is_finite() && self.style.cell_pixels >= 0.)
            || !self.style.skirt.valid()
            || !self.style.wind.is_finite()
            || !self.style.sun.is_finite()
            || !(self.spray.lifetime.is_finite() && self.spray.lifetime > 0.)
            || !(self.spray.shutter.is_finite() && self.spray.shutter >= 0.)
        {
            return None;
        }
        let grains = u32::try_from(packets.len())
            .ok()?
            .checked_mul(self.spray.copies)?;
        let style = self.style;
        let grid = self.grid;
        let [w, h] = grid.size;
        let dirty = if self.cached_light.is_some() {
            dirty
        } else {
            Patch::full(grid.size)
        };
        let surface_bytes = dirty.len() * 4;
        // Rotate the view and light once per chart, not every vertex or
        // fragment. Culling already uses world-space centres from Grid.
        let mut clip = view.view_projection();
        let mut eye = view.eye();
        let mut wind = style.wind;
        let mut sun = style.sun.try_normalize().unwrap_or(Vec3::Y);
        if grid.chart() == Chart::Polar {
            (clip.x_axis, clip.y_axis, clip.z_axis) = (clip.y_axis, clip.z_axis, clip.x_axis);
            eye = eye.yzx();
            wind = wind.yzx();
            sun = sun.yzx();
        }
        let radius = style.shadow_radius.min(w.max(h));
        let key = (sun, radius);
        let bake = if self.cached_light != Some(key) {
            Patch::full(grid.size)
        } else {
            receivers(grid, &dirty, sun, radius)
        };
        self.cached_light = Some(key);
        let surface_vertices = if let Some(globe) = &mut self.globe {
            globe.update(view, sand, &dirty, viewport, &style)
        } else if self.grid.topology == Topology::Globe {
            2 * (w + 1) * (h + 1)
        } else {
            2 * w * (h - 1)
                + if style.base.is_some() && grid.topology == Topology::Plate {
                    8 * w.max(h)
                } else {
                    0
                }
        };
        let lod = self.globe.as_ref().map(|g| g.lod).unwrap_or_default();
        let skirt = style.skirt;
        let [stride, morph] = if matches!(grid.topology, Topology::Sector { .. }) {
            [skirt.depth, skirt.sink]
        } else {
            [lod.stride as f32, lod.morph]
        };
        let clip = clip.to_cols_array_2d();
        let p = view.projection_matrix();
        let values = [
            clip[0],
            clip[1],
            clip[2],
            clip[3],
            [grid.origin.x, grid.origin.y, grid.spacing, grid.quantum()],
            [
                w as f32,
                h as f32,
                if grid.topology == Topology::Plate {
                    style.base.unwrap_or_default()
                } else {
                    grid.datum()
                },
                style.contours,
            ],
            eye.extend(style.exposure).to_array(),
            sun.extend(style.intensity).to_array(),
            [
                filter,
                style.pixel_radius,
                style.glint,
                match grid.topology {
                    Topology::Sector { .. } => -grid.radius()?,
                    _ => grid.radius().unwrap_or_default(),
                },
            ],
            [
                p.x_axis.x,
                p.y_axis.y,
                2. / viewport[0] as f32,
                2. / viewport[1] as f32,
            ],
            [
                MIN_EAST_PITCH,
                flying as f32,
                bake.x.start as f32,
                bake.z.start as f32,
            ],
            style.ambient.extend(radius as f32).to_array(),
            [
                self.spray.run,
                self.spray.lifetime,
                self.spray.bounce,
                self.spray.dispersion,
            ],
            wind.extend(self.spray.shutter * 0.5).to_array(),
            [
                stride,
                morph,
                if style.ripple_pitch > 0. {
                    style.ripple_pitch / 960.
                } else {
                    grid.spacing * 0.22
                },
                if style.ripple_pitch > 0. {
                    style.ripple_pitch.recip()
                } else {
                    0.
                },
            ],
            [skirt.center.x, skirt.center.y, skirt.inner, skirt.outer],
        ];
        let mut uniforms = [[0.; 4]; crate::shader_contracts::SAND_FRAME_BYTES as usize / 16];
        let (camera, palette) = uniforms.split_at_mut(values.len());
        camera.copy_from_slice(&values);
        let (minerals, grades) = palette.split_at_mut(MATERIALS);
        for (index, m) in style.mixture.materials.into_iter().enumerate() {
            minerals[index] = m.albedo.extend(m.glint).to_array();
            let [lo, hi] = m.diameter.map(|d| d * style.grain_scale);
            grades[index] = [lo, hi, m.cohesion, m.mean_diameter() * style.grain_scale];
        }
        queue.write_buffer(&self.frame, 0, bytemuck::cast_slice(&uniforms));
        if !dirty.is_empty() {
            let x = dirty.x.start;
            let y = dirty.z.start;
            let start = (y * w + x) as usize;
            let end = ((dirty.z.end - 1) * w + dirty.x.end) as usize;
            queue.write_texture(
                w::TexelCopyTextureInfo {
                    texture: &self.cells,
                    mip_level: 0,
                    origin: w::Origin3d { x, y, z: 0 },
                    aspect: w::TextureAspect::All,
                },
                bytemuck::cast_slice(&sand.cells[start..end]),
                w::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: None,
                },
                w::Extent3d {
                    width: dirty.x.len() as u32,
                    height: dirty.z.len() as u32,
                    depth_or_array_layers: 1,
                },
            );
        }
        if !packets.is_empty() {
            queue.write_buffer(&self.packets, 0, bytemuck::cast_slice(packets));
        }
        let bake_rows = bake.z.len() as u32;
        if !bake.is_empty() {
            let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                label: Some("sand horizon"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.bake);
            pass.set_bind_group(0, &self.bake_group, &[]);
            pass.dispatch_workgroups((bake.x.len() as u32).div_ceil(8), bake_rows.div_ceil(8), 1);
        }
        self.work = Work {
            surface_bytes,
            packet_bytes,
            bake_rows,
            bake_cells: bake.len(),
            surface_vertices,
            grains,
        };
        Some(self.work)
    }
    pub fn draw(&self, pass: &mut w::RenderPass<'_>) {
        let [w, h] = self.grid.size;
        pass.set_bind_group(0, &self.render_group, &[]);
        pass.set_pipeline(&self.surface);
        if let Some(globe) = &self.globe {
            for area in &globe.strips {
                pass.draw(2 * area.x.start..2 * (area.x.end + 1), area.z.clone());
            }
        } else if self.grid.topology == Topology::Globe {
            // Reuse column zero to close the seam. One strip caps each pole.
            pass.draw(0..(w + 1) * 2, 0..h + 1);
        } else {
            pass.draw(0..w * 2, 0..h - 1);
            if self.style.base.is_some() && self.grid.topology == Topology::Plate {
                pass.draw(0..w.max(h) * 2, h - 1..h + 3);
            }
        }
        if self.work.grains != 0
            && let Some(pipeline) = &self.grains
        {
            pass.set_pipeline(pipeline);
            let count = (self.work.packet_bytes / size_of::<GrainPacket>()) as u32;
            pass.draw(0..3 * (self.work.grains / count), 0..count);
        }
    }
}
