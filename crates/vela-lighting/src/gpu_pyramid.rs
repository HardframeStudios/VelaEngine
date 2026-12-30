//! Depth pyramid (hierarchical Z) for occlusion tests against the previous frame.
use crate::gpu_prewarm::lazy_compute;
use glam::Mat4;
use vela_shader::{LazyCompute, Retired};
use wgpu as w;

pub const DEPTH_PYRAMID_SHADER: &str =
    include_str!(concat!(env!("OUT_DIR"), "/depth_pyramid.wgsl"));
pub const PYRAMID_FORMAT: w::TextureFormat = w::TextureFormat::R32Float;

/// Size of the level below one of `size`: half, rounded down, at least one texel.
pub fn halved(size: [u32; 2]) -> [u32; 2] {
    size.map(|n| (n / 2).max(1))
}

/// The pipeline of a [`DepthPyramid`]. Those of one renderer share it.
#[derive(Clone)]
pub struct PyramidPipeline {
    pub pipeline: LazyCompute,
    pub layout: w::BindGroupLayout,
}

/// An `R32Float` mip chain over a reverse-Z depth texture. Level 0 is half the
/// size of the depth; every texel holds the farthest (smallest) depth of the
/// texels it covers, so a box whose nearest depth is smaller than the texel
/// over its screen footprint is hidden.
pub struct DepthPyramid {
    pub pipeline: LazyCompute,
    pub layout: w::BindGroupLayout,
    pub texture: Option<w::Texture>,
    /// Full mip-chain view across all levels for shared HZB sampling (e.g. volumetrics).
    pub full_view: Option<w::TextureView>,
    /// One view per level.
    pub levels: Vec<w::TextureView>,
    /// Bind groups reducing level `i` into level `i + 1`.
    pub groups: Vec<w::BindGroup>,
    /// Cached level-0 bind group keyed by `ScreenTargets::generation` (0 allocations per steady frame).
    pub cached_first: Option<(u64, w::BindGroup)>,
    /// Generation bumped whenever the pyramid texture is recreated.
    pub texture_generation: u64,
    /// Size of the depth texture the levels were made for.
    pub source: [u32; 2],
    /// View-projection, view matrix, and projection constants of the depth the pyramid was last built from.
    pub clip: Mat4,
    pub view: Mat4,
    pub proj_info: [f32; 4],
    pub near_ortho: [f32; 4],
    /// Whether the pyramid has been built since the levels were made.
    pub valid: bool,
    /// Takes what others replace, see [`crate::gpu::LitRenderer::free_replaced`].
    pub retired: Retired,
}
impl PyramidPipeline {
    pub fn new(device: &w::Device) -> Self {
        // SAFETY: Build-time Naga-validated GLSL shader matching crate::contracts::depth_pyramid_contract().
        let module = unsafe {
            crate::gpu_layouts::create_trusted_shader_module(
                device,
                Some("vela-lighting depth pyramid"),
                DEPTH_PYRAMID_SHADER,
            )
        };
        let layout = crate::contracts::depth_pyramid_contract().create_bind_group_layout(
            device,
            0,
            Some("vela-lighting depth pyramid"),
        );
        let pipeline_layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting depth pyramid"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = lazy_compute(
            device,
            "vela-lighting depth pyramid",
            &pipeline_layout,
            &module,
            "reduce",
        );
        Self { pipeline, layout }
    }
}

impl DepthPyramid {
    pub fn new(device: &w::Device) -> Self {
        Self::with_pipeline(PyramidPipeline::new(device))
    }

    pub fn with_pipeline(PyramidPipeline { pipeline, layout }: PyramidPipeline) -> Self {
        Self {
            pipeline,
            layout,
            texture: None,
            full_view: None,
            levels: Vec::with_capacity(16),
            groups: Vec::with_capacity(16),
            cached_first: None,
            texture_generation: vela_shader::first_generation(),
            source: [0; 2],
            clip: Mat4::IDENTITY,
            view: Mat4::IDENTITY,
            proj_info: [1.0, 1.0, 0.0, 0.1],
            near_ortho: [0.1, 0.0, 0.0, 0.0],
            valid: false,
            retired: Retired::default(),
        }
    }
    /// Hand the texture over to [`Self::retired`].
    pub fn retire(&self) {
        if let Some(texture) = &self.texture {
            self.retired.retire_after_next(texture);
        }
    }
    /// Size of a level. Level 0 is half the source.
    pub fn level_size(&self, level: usize) -> [u32; 2] {
        (0..=level).fold(self.source, |size, _| halved(size))
    }
    pub fn group(
        &self,
        device: &w::Device,
        src: &w::TextureView,
        dst: &w::TextureView,
    ) -> w::BindGroup {
        device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela-lighting depth pyramid"),
            layout: &self.layout,
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: w::BindingResource::TextureView(src),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: w::BindingResource::TextureView(dst),
                },
            ],
        })
    }
    /// Drop the pyramid texture and cached views/bind groups when no longer needed.
    pub fn clear(&mut self) {
        self.texture = None;
        self.full_view = None;
        self.levels.clear();
        self.groups.clear();
        self.cached_first = None;
        self.source = [0; 2];
        self.valid = false;
        self.texture_generation = self.texture_generation.wrapping_add(1);
    }

    /// Make the levels for a depth texture of `source` texels, down to one texel.
    pub fn resize(&mut self, device: &w::Device, source: [u32; 2]) {
        let size = halved(source);
        let count = 32 - size[0].max(size[1]).leading_zeros();
        let texture = device.create_texture(&w::TextureDescriptor {
            label: Some("vela-lighting depth pyramid"),
            size: w::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: count,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: PYRAMID_FORMAT,
            usage: w::TextureUsages::STORAGE_BINDING
                | w::TextureUsages::TEXTURE_BINDING
                | w::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        self.levels = (0..count)
            .map(|level| {
                texture.create_view(&w::TextureViewDescriptor {
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        self.groups = self
            .levels
            .windows(2)
            .map(|pair| self.group(device, &pair[0], &pair[1]))
            .collect();
        self.full_view = Some(texture.create_view(&w::TextureViewDescriptor::default()));
        if let Some(old) = self.texture.replace(texture) {
            self.retired.retire_after_next(&old);
        }
        self.cached_first = None;
        self.texture_generation = self.texture_generation.wrapping_add(1);
        self.source = source;
        self.valid = false;
    }
    /// Record the camera view & projection parameters paired with the latest pyramid depth.
    pub fn set_camera_params(&mut self, view: Mat4, proj: Mat4, near: f32, is_ortho: bool) {
        self.view = view;
        self.proj_info = [proj.x_axis.x, proj.y_axis.y, proj.z_axis.z, proj.w_axis.z];
        self.near_ortho = [near, if is_ortho { 1.0 } else { 0.0 }, 0.0, 0.0];
    }
    /// Reduce `depth` (reverse-Z, `source` texels, drawn with `clip`) into every level.
    pub fn build(
        &mut self,
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        (depth, source): (&w::TextureView, [u32; 2]),
        clip: Mat4,
    ) {
        self.build_timed(device, encoder, (depth, source), clip, None);
    }
    /// Reduce `depth` into every level with optional GPU timestamp writes.
    pub fn build_timed(
        &mut self,
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        (depth, source): (&w::TextureView, [u32; 2]),
        clip: Mat4,
        timestamp_writes: Option<w::ComputePassTimestampWrites<'_>>,
    ) {
        self.build_cached_timed(device, encoder, (depth, source, 0), clip, timestamp_writes);
    }
    /// Reduce `depth` into every level, caching the mip-0 bind group when `source_gen != 0`.
    pub fn build_cached_timed(
        &mut self,
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        (depth, source, source_gen): (&w::TextureView, [u32; 2], u64),
        clip: Mat4,
        timestamp_writes: Option<w::ComputePassTimestampWrites<'_>>,
    ) {
        self.build_levels_timed(
            device,
            encoder,
            (depth, source, source_gen),
            clip,
            usize::MAX,
            timestamp_writes,
        );
    }
    /// Reduce just the requested prefix for consumers such as half-res shafts.
    /// A partial chain must not be used for hierarchical occlusion.
    pub fn build_levels_timed(
        &mut self,
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        source: (&w::TextureView, [u32; 2], u64),
        clip: Mat4,
        level_count: usize,
        timestamp_writes: Option<w::ComputePassTimestampWrites<'_>>,
    ) {
        if source.1.contains(&0) || level_count == 0 {
            return;
        }
        let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
            label: Some("vela-lighting depth pyramid"),
            timestamp_writes,
        });
        self.build_levels_in(device, &mut pass, source, clip, level_count);
    }
    /// [`Self::build_levels_timed`] inside a compute pass the caller goes on to
    /// use: every dispatch is its own usage scope, so the consumers of the
    /// pyramid can follow in the same pass.
    pub fn build_levels_in(
        &mut self,
        device: &w::Device,
        pass: &mut w::ComputePass<'_>,
        (depth, source, source_gen): (&w::TextureView, [u32; 2], u64),
        clip: Mat4,
        level_count: usize,
    ) {
        if source.contains(&0) || level_count == 0 {
            return;
        }
        if self.source != source || self.texture.is_none() {
            self.resize(device, source);
        }
        let Some(first_level) = self.levels.first() else {
            return;
        };
        let ephemeral;
        let first: &w::BindGroup = if source_gen != 0 {
            let need_rebuild = self
                .cached_first
                .as_ref()
                .is_none_or(|(g, _)| *g != source_gen);
            if need_rebuild {
                let bg = self.group(device, depth, first_level);
                self.cached_first = Some((source_gen, bg));
            }
            if let Some((_, bg)) = self.cached_first.as_ref() {
                bg
            } else {
                ephemeral = self.group(device, depth, first_level);
                &ephemeral
            }
        } else {
            ephemeral = self.group(device, depth, first_level);
            &ephemeral
        };
        pass.set_pipeline(&self.pipeline);
        for (level, group) in std::iter::once(first)
            .chain(&self.groups)
            .take(level_count)
            .enumerate()
        {
            let [width, height] = self.level_size(level);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }
        self.clip = clip;
        self.valid = level_count >= self.levels.len();
    }
}
