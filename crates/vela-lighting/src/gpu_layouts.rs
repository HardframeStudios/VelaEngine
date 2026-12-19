//! Shader sources, GPU uniform/draw layouts, bind-group builders, and pipeline factories.
#[cfg(feature = "clustered-lights")]
use crate::cluster::GpuLocalLight;
#[cfg(feature = "csm")]
use crate::csm::CascadeSet;
#[cfg(any(feature = "gtao", feature = "contact-shadows"))]
use crate::gpu_targets::AO_FORMAT;
use crate::gpu_targets::DEPTH_FORMAT;
#[cfg(feature = "hdr")]
use crate::gpu_targets::VIS_FORMAT;
use crate::volumetric_layouts::{GpuFogVolume, tex2d_entry, tex3d_entry, uniform_entry};
use crate::{CameraSliceInput, LightingSettings, SunLight};
use glam::Vec3;
use std::ops::Range;
use wgpu as w;
pub const FORWARD_LIT_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/forward_lit.wgsl"));
#[cfg(feature = "csm")]
pub const SHADOW_DEPTH_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/shadow_depth.wgsl"));
#[cfg(feature = "hdr")]
pub const PREPASS_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/prepass.wgsl"));
#[cfg(feature = "hdr")]
pub const TONEMAP_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/tonemap.wgsl"));
#[cfg(feature = "gtao")]
pub const GTAO_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/gtao.wgsl"));
#[cfg(feature = "contact-shadows")]
pub const CONTACT_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/contact_shadows.wgsl"));
#[cfg(feature = "clustered-lights")]
pub const LIGHT_GRID_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/light_grid.wgsl"));
pub const VERTEX_STRIDE: u64 = 24;
/// Size of one record of the instance storage buffer (`Instance` in the mesh shaders).
pub const INSTANCE_STRIDE: u64 = 80;
pub const VERTEX_ATTRIBUTES: [w::VertexAttribute; 2] =
    w::vertex_attr_array![0 => Float32x3, 1 => Float32x3];
/// Per-instance vertex stream: the row of the instance in the instance storage buffer.
pub const ROW_ATTRIBUTES: [w::VertexAttribute; 1] = w::vertex_attr_array![2 => Uint32];
/// One indexed instanced mesh draw out of the shared geometry buffers.
#[derive(Clone, Debug)]
pub struct IndexedDraw {
    pub first_index: u32,
    pub index_count: u32,
    pub base_vertex: i32,
    /// Range in the row stream of the pass.
    pub instances: Range<u32>,
    /// Shadow batches with partial coverage follow the opaque draws.
    pub lod_masked: bool,
}

/// Caller-owned buffers shared by every mesh pass of a frame: pooled geometry
/// and the bind group (see [`create_instances_bgl`]) of the instance storage buffer.
#[derive(Clone, Copy)]
pub struct MeshBuffers<'a> {
    pub vertices: &'a w::Buffer,
    pub indices: &'a w::Buffer,
    #[cfg(feature = "materials")]
    pub resolve_instances: &'a w::BindGroup,
    pub instances: &'a w::BindGroup,
}

/// Caller-owned GPU stream for one view or shadow cascade pass.
#[derive(Clone, Copy)]
pub struct MeshStreamRef<'a> {
    pub buffers: Option<MeshBuffers<'a>>,
    /// One `u32` instance row per drawn instance.
    pub rows: Option<&'a w::Buffer>,
    pub draws: &'a [IndexedDraw],
    /// More draws as tightly packed `DrawIndexedIndirectArgs` and their number:
    /// index ranges of the shared buffers for single instances (clusters).
    pub indirect: Option<(&'a w::Buffer, u32)>,
    /// The draws of `indirect` with their world boxes, for [`crate::gpu::Occlusion`].
    pub candidates: Option<crate::gpu_occlusion::Candidates<'a>>,
}

impl<'a> MeshStreamRef<'a> {
    pub const EMPTY: Self = Self {
        buffers: None,
        rows: None,
        draws: &[],
        indirect: None,
        candidates: None,
    };

    pub fn is_empty(&self) -> bool {
        self.buffers.is_none()
            || self.rows.is_none()
            || (self.draws.is_empty() && self.indirect.is_none())
    }
}

/// Shadow caster streams for all cascades for one frame.
pub struct ShadowPassInputs<'a> {
    pub cascade_count: usize,
    pub caching_active: bool,
    pub rebuild_static_mask: u8,
    pub composite_clean_mask: u8,
    pub hit_mask: u8,
    /// Bit `i` is 1 when cascade `i` should re-render movable casters into `active_layer_views[i]`.
    pub movable_update_mask: u8,
    /// Half-open [left, top, right, bottom] on non-static passes only.
    pub receiver_rects: [Option<[u32; 4]>; 4],
    pub static_streams: [MeshStreamRef<'a>; 4],
    pub movable_streams: [MeshStreamRef<'a>; 4],
    pub combined_streams: [MeshStreamRef<'a>; 4],
}

impl Default for ShadowPassInputs<'_> {
    fn default() -> Self {
        Self {
            cascade_count: 0,
            caching_active: false,
            rebuild_static_mask: 0,
            composite_clean_mask: 0,
            hit_mask: 0,
            movable_update_mask: 0x0F,
            receiver_rects: [None; 4],
            static_streams: [MeshStreamRef::EMPTY; 4],
            movable_streams: [MeshStreamRef::EMPTY; 4],
            combined_streams: [MeshStreamRef::EMPTY; 4],
        }
    }
}

/// Per-frame uniform & scene inputs passed into [`crate::gpu::LitRenderer::upload_frame`].
pub struct FrameInputs<'a> {
    pub camera: CameraSliceInput,
    pub sun: SunLight,
    pub settings: LightingSettings,
    pub clear_color: Vec3,
    pub width: u32,
    pub height: u32,
    /// Ratio between jittered raster and display widths (one at native size).
    pub texture_gradient_scale: f32,
    pub cache_hit_mask: u8,
    pub movable_cascade_mask: u8,
    pub fog_volumes: &'a [GpuFogVolume],
    pub fog_volume_tiles: &'a [u32],
    pub fog_volume_tile_dims: [u32; 3],
    #[cfg(feature = "csm")]
    pub cascades: Option<&'a CascadeSet>,
    #[cfg(feature = "clustered-lights")]
    pub local_lights: &'a [GpuLocalLight],
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LitFrameUniform {
    pub clip: [[f32; 4]; 4],
    pub inv_clip_rel: [[f32; 4]; 4],
    /// Static page (or uncached combined map) projections.
    pub cascade_vp: [[[f32; 4]; 4]; 4],
    /// Independent, unpadded active-layer projections (also used by volume shadows).
    pub movable_vp: [[[f32; 4]; 4]; 4],
    pub movable_texel: [f32; 4],
    pub movable_depth_bias: [f32; 4],
    pub cascade_end: [f32; 4],
    pub cascade_fade_plane: [f32; 4],
    pub cascade_fade_inv: [f32; 4],
    pub cascade_texel: [f32; 4],
    pub cascade_depth_bias: [f32; 4],
    pub view_z_row: [f32; 4],
    pub eye: [f32; 4],
    pub parallel: [f32; 4],
    pub sun: [f32; 4],
    pub radiance: [f32; 4],
    pub sky: [f32; 4],
    pub ground: [f32; 4],
    pub shadow_tuning: [f32; 4],
    pub viewport: [f32; 4],
    pub z_params: [f32; 4],
    pub grid_dims: [u32; 4],
    pub flags: [u32; 4],
    pub environment: [f32; 4],
    #[cfg(feature = "mip-blur")]
    pub mip_blur: [f32; 4],
    #[cfg(feature = "sunset-clouds")]
    pub sunset: [f32; 4],
    #[cfg(feature = "ssr")]
    pub ssr: [f32; 4],
    #[cfg(feature = "ssr")]
    pub ssr_range: [f32; 4],
    #[cfg(feature = "transmission-shadows")]
    pub shadows: crate::gpu::OpticalShadows,
}
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ShadowViewUniform {
    pub clip: [[f32; 4]; 4],
    pub origin: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PrepassUniform {
    pub clip: [[f32; 4]; 4],
    pub eye: [f32; 4],
    pub parallel: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ResolveUniform {
    pub exposure: f32,
    pub debug_view: u32,
    pub stage_mask: u32,
    pub edge_aa: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GtaoUniform {
    pub view_rot_x: [f32; 4],
    pub view_rot_y: [f32; 4],
    pub view_rot_z: [f32; 4],
    pub inv_view_x: [f32; 4],
    pub inv_view_y: [f32; 4],
    pub inv_view_z: [f32; 4],
    pub proj_params: [f32; 4],
    pub viewport: [f32; 4],
    pub tuning: [f32; 4],
    pub counts: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ContactUniform {
    pub view_proj: [[f32; 4]; 4],
    pub proj: [[f32; 4]; 4],
    pub inv_view: [[f32; 4]; 4],
    pub proj_params: [f32; 4],
    pub viewport: [f32; 4],
    pub sun_dir: [f32; 4],
    pub params: [f32; 4],
    pub intensities: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GridUniform {
    pub view_rot_x: [f32; 4],
    pub view_rot_y: [f32; 4],
    pub view_rot_z: [f32; 4],
    pub proj_params: [f32; 4],
    pub viewport: [f32; 4],
    pub z_params: [f32; 4],
    pub grid_dims: [u32; 4],
    pub counts: [u32; 4],
}

pub struct LitBindInputs<'a> {
    #[cfg(feature = "ibl")]
    pub environment: &'a crate::gpu_ibl::Environment,
    pub device: &'a w::Device,
    pub layout: &'a w::BindGroupLayout,
    pub uniform: &'a w::Buffer,
    pub shadow_array: &'a w::TextureView,
    pub static_shadow_array: &'a w::TextureView,
    pub shadow_sampler: &'a w::Sampler,
    pub gtao_view: &'a w::TextureView,
    pub contact_view: &'a w::TextureView,
    pub linear_sampler: &'a w::Sampler,
    pub lights: &'a w::Buffer,
    pub headers: &'a w::Buffer,
    pub indices: &'a w::Buffer,
    pub fog_uniform: &'a w::Buffer,
    pub lfv_instances: &'a w::Buffer,
    pub lfv_tiles: &'a w::Buffer,
    pub froxel_lut: &'a w::TextureView,
    pub god_rays_view: &'a w::TextureView,
    pub half_depth_view: &'a w::TextureView,
}

pub fn build_lit_bg(i: LitBindInputs<'_>) -> w::BindGroup {
    i.device.create_bind_group(&w::BindGroupDescriptor {
        label: Some("vela-lighting lit bg"),
        layout: i.layout,
        entries: &[
            #[cfg(feature = "ibl")]
            w::BindGroupEntry {
                binding: 18,
                resource: w::BindingResource::TextureView(&i.environment.cube),
            },
            #[cfg(feature = "ibl")]
            w::BindGroupEntry {
                binding: 19,
                resource: i.environment.uniform.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 0,
                resource: i.uniform.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 1,
                resource: w::BindingResource::TextureView(i.shadow_array),
            },
            w::BindGroupEntry {
                binding: 2,
                resource: w::BindingResource::Sampler(i.shadow_sampler),
            },
            w::BindGroupEntry {
                binding: 3,
                resource: w::BindingResource::TextureView(i.gtao_view),
            },
            w::BindGroupEntry {
                binding: 4,
                resource: w::BindingResource::TextureView(i.contact_view),
            },
            w::BindGroupEntry {
                binding: 5,
                resource: w::BindingResource::Sampler(i.linear_sampler),
            },
            w::BindGroupEntry {
                binding: 6,
                resource: i.lights.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 7,
                resource: i.headers.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 8,
                resource: i.indices.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 9,
                resource: w::BindingResource::TextureView(i.static_shadow_array),
            },
            w::BindGroupEntry {
                binding: 16,
                resource: w::BindingResource::TextureView(i.shadow_array),
            },
            w::BindGroupEntry {
                binding: 17,
                resource: w::BindingResource::TextureView(i.static_shadow_array),
            },
            w::BindGroupEntry {
                binding: 10,
                resource: i.fog_uniform.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 11,
                resource: i.lfv_instances.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 12,
                resource: i.lfv_tiles.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 13,
                resource: w::BindingResource::TextureView(i.froxel_lut),
            },
            w::BindGroupEntry {
                binding: 14,
                resource: w::BindingResource::TextureView(i.god_rays_view),
            },
            w::BindGroupEntry {
                binding: 15,
                resource: w::BindingResource::TextureView(i.half_depth_view),
            },
        ],
    })
}

pub fn uniform_buffer(device: &w::Device, label: &str, size: u64) -> w::Buffer {
    device.create_buffer(&w::BufferDescriptor {
        label: Some(label),
        size: size.next_multiple_of(16),
        usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

#[cfg(feature = "clustered-lights")]
pub fn storage_buffer(device: &w::Device, label: &str, size: u64) -> w::Buffer {
    device.create_buffer(&w::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// High-performance pipeline compilation options disabling redundant workgroup zero-initialization.
pub const FAST_PIPELINE_OPTIONS: w::PipelineCompilationOptions<'static> =
    w::PipelineCompilationOptions {
        constants: &[],
        zero_initialize_workgroup_memory: false,
    };

pub fn shader_module(device: &w::Device, label: &str, source: &str) -> w::ShaderModule {
    device.create_shader_module(w::ShaderModuleDescriptor {
        label: Some(label),
        source: w::ShaderSource::Wgsl(source.into()),
    })
}

/// # Safety
/// The caller must guarantee `source` was validated at build time against its contract, all
/// storage/texture indices are explicitly bounds-checked, and all loops terminate.
pub unsafe fn create_trusted_shader_module(
    device: &w::Device,
    label: Option<&str>,
    source: &str,
) -> w::ShaderModule {
    // SAFETY: Caller upholds all `wgpu::ShaderRuntimeChecks::unchecked()` invariants above.
    unsafe {
        device.create_shader_module_trusted(
            w::ShaderModuleDescriptor {
                label,
                source: w::ShaderSource::Wgsl(source.into()),
            },
            w::ShaderRuntimeChecks::unchecked(),
        )
    }
}

pub fn mesh_vertex_buffers() -> [Option<w::VertexBufferLayout<'static>>; 2] {
    [
        Some(w::VertexBufferLayout {
            array_stride: VERTEX_STRIDE,
            step_mode: w::VertexStepMode::Vertex,
            attributes: &VERTEX_ATTRIBUTES,
        }),
        Some(w::VertexBufferLayout {
            array_stride: 4,
            step_mode: w::VertexStepMode::Instance,
            attributes: &ROW_ATTRIBUTES,
        }),
    ]
}

/// Group 1 of every mesh pipeline: the read-only instance storage buffer.
pub fn create_instances_bgl(device: &w::Device) -> w::BindGroupLayout {
    device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
        label: Some("vela-lighting instances bgl"),
        entries: &[w::BindGroupLayoutEntry {
            binding: 0,
            visibility: w::ShaderStages::VERTEX_FRAGMENT,
            ty: w::BindingType::Buffer {
                ty: w::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: w::BufferSize::new(INSTANCE_STRIDE),
            },
            count: None,
        }],
    })
}

pub fn create_lit_bgl(device: &w::Device) -> w::BindGroupLayout {
    let blocker_array = |binding| w::BindGroupLayoutEntry {
        binding,
        visibility: w::ShaderStages::FRAGMENT,
        ty: w::BindingType::Texture {
            sample_type: w::TextureSampleType::Float { filterable: false },
            view_dimension: w::TextureViewDimension::D2Array,
            multisampled: false,
        },
        count: None,
    };
    let ro_storage = |binding| w::BindGroupLayoutEntry {
        binding,
        visibility: w::ShaderStages::FRAGMENT,
        ty: w::BindingType::Buffer {
            ty: w::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
        label: Some("vela-lighting lit bgl"),
        entries: &[
            w::BindGroupLayoutEntry {
                binding: 0,
                visibility: w::ShaderStages::VERTEX_FRAGMENT,
                ty: w::BindingType::Buffer {
                    ty: w::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            w::BindGroupLayoutEntry {
                binding: 1,
                visibility: w::ShaderStages::FRAGMENT,
                ty: w::BindingType::Texture {
                    sample_type: w::TextureSampleType::Depth,
                    view_dimension: w::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            w::BindGroupLayoutEntry {
                binding: 2,
                visibility: w::ShaderStages::FRAGMENT,
                ty: w::BindingType::Sampler(w::SamplerBindingType::Comparison),
                count: None,
            },
            w::BindGroupLayoutEntry {
                binding: 3,
                visibility: w::ShaderStages::FRAGMENT,
                ty: w::BindingType::Texture {
                    sample_type: w::TextureSampleType::Float { filterable: true },
                    view_dimension: w::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            w::BindGroupLayoutEntry {
                binding: 4,
                visibility: w::ShaderStages::FRAGMENT,
                ty: w::BindingType::Texture {
                    sample_type: w::TextureSampleType::Float { filterable: true },
                    view_dimension: w::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            w::BindGroupLayoutEntry {
                binding: 5,
                visibility: w::ShaderStages::FRAGMENT,
                ty: w::BindingType::Sampler(w::SamplerBindingType::Filtering),
                count: None,
            },
            ro_storage(6),
            ro_storage(7),
            ro_storage(8),
            w::BindGroupLayoutEntry {
                binding: 9,
                visibility: w::ShaderStages::FRAGMENT,
                ty: w::BindingType::Texture {
                    sample_type: w::TextureSampleType::Depth,
                    view_dimension: w::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            uniform_entry(10, w::ShaderStages::FRAGMENT),
            ro_storage(11),
            ro_storage(12),
            tex3d_entry(13, w::ShaderStages::FRAGMENT, true),
            tex2d_entry(14, w::ShaderStages::FRAGMENT, true),
            tex2d_entry(15, w::ShaderStages::FRAGMENT, false),
            blocker_array(16),
            blocker_array(17),
            #[cfg(feature = "ibl")]
            w::BindGroupLayoutEntry {
                binding: 18,
                visibility: w::ShaderStages::FRAGMENT,
                ty: w::BindingType::Texture {
                    sample_type: w::TextureSampleType::Float { filterable: true },
                    view_dimension: w::TextureViewDimension::Cube,
                    multisampled: false,
                },
                count: None,
            },
            #[cfg(feature = "ibl")]
            uniform_entry(19, w::ShaderStages::FRAGMENT),
        ],
    })
}

pub fn create_lit_pipeline(
    device: &w::Device,
    layout: &w::PipelineLayout,
    shader: &w::ShaderModule,
    format: w::TextureFormat,
    depth_write: bool,
    depth_compare: w::CompareFunction,
    blend: Option<w::BlendState>,
) -> w::RenderPipeline {
    let buffers = mesh_vertex_buffers();
    device.create_render_pipeline(&w::RenderPipelineDescriptor {
        label: Some("vela-lighting forward_lit"),
        layout: Some(layout),
        vertex: w::VertexState {
            module: shader,
            entry_point: Some("vertex"),
            compilation_options: FAST_PIPELINE_OPTIONS,
            buffers: &buffers,
        },
        primitive: Default::default(),
        depth_stencil: Some(w::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(depth_write),
            depth_compare: Some(depth_compare),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(w::FragmentState {
            module: shader,
            entry_point: Some("fragment"),
            compilation_options: FAST_PIPELINE_OPTIONS,
            targets: &[Some(w::ColorTargetState {
                format,
                blend,
                write_mask: w::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: vela_shader::pipeline_cache!(device),
    })
}

#[cfg(feature = "csm")]
pub fn create_shadow_pipeline(
    device: &w::Device,
    layout: &w::PipelineLayout,
    shader: &w::ShaderModule,
) -> w::RenderPipeline {
    shadow_depth_pipeline(device, layout, shader, cfg!(feature = "materials"))
}

#[cfg(feature = "csm")]
pub fn shadow_coverage(shader: &w::ShaderModule) -> w::FragmentState<'_> {
    w::FragmentState {
        module: shader,
        entry_point: Some("coverage_fs"),
        compilation_options: FAST_PIPELINE_OPTIONS,
        targets: &[],
    }
}

#[cfg(feature = "csm")]
pub fn shadow_depth_pipeline(
    device: &w::Device,
    layout: &w::PipelineLayout,
    shader: &w::ShaderModule,
    masked: bool,
) -> w::RenderPipeline {
    let buffers = mesh_vertex_buffers();
    device.create_render_pipeline(&w::RenderPipelineDescriptor {
        label: Some("vela-lighting shadow depth"),
        layout: Some(layout),
        vertex: w::VertexState {
            module: shader,
            entry_point: Some(if masked { "depth_masked" } else { "depth" }),
            compilation_options: FAST_PIPELINE_OPTIONS,
            buffers: &buffers,
        },
        primitive: Default::default(),
        depth_stencil: Some(w::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(w::CompareFunction::Greater),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: masked.then(|| shadow_coverage(shader)),
        multiview_mask: None,
        cache: vela_shader::pipeline_cache!(device),
    })
}

#[cfg(feature = "hdr")]
pub fn create_prepass_pipeline(
    device: &w::Device,
    layout: &w::PipelineLayout,
    shader: &w::ShaderModule,
) -> w::RenderPipeline {
    let buffers = mesh_vertex_buffers();
    device.create_render_pipeline(&w::RenderPipelineDescriptor {
        label: Some("vela-lighting prepass"),
        layout: Some(layout),
        vertex: w::VertexState {
            module: shader,
            entry_point: Some("prepass_vs"),
            compilation_options: FAST_PIPELINE_OPTIONS,
            buffers: &buffers,
        },
        primitive: Default::default(),
        depth_stencil: Some(w::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(w::CompareFunction::Greater),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(w::FragmentState {
            module: shader,
            entry_point: Some("prepass_fs"),
            compilation_options: FAST_PIPELINE_OPTIONS,
            targets: &[
                Some(VIS_FORMAT.into()),
                #[cfg(feature = "materials")]
                Some(crate::gpu_targets::SURFACE_FORMAT.into()),
            ],
        }),
        multiview_mask: None,
        cache: vela_shader::pipeline_cache!(device),
    })
}

#[cfg(feature = "hdr")]
pub fn create_resolve_bgl(device: &w::Device) -> w::BindGroupLayout {
    let tex = |binding| w::BindGroupLayoutEntry {
        binding,
        visibility: w::ShaderStages::FRAGMENT,
        ty: w::BindingType::Texture {
            sample_type: w::TextureSampleType::Float { filterable: true },
            view_dimension: w::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
        label: Some("vela-lighting resolve bgl"),
        entries: &[
            w::BindGroupLayoutEntry {
                binding: 0,
                visibility: w::ShaderStages::FRAGMENT,
                ty: w::BindingType::Buffer {
                    ty: w::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            tex(1),
            tex(2),
            tex(3),
            w::BindGroupLayoutEntry {
                binding: 4,
                visibility: w::ShaderStages::FRAGMENT,
                ty: w::BindingType::Sampler(w::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    })
}

#[cfg(feature = "hdr")]
pub fn build_resolve_bg(
    device: &w::Device,
    layout: &w::BindGroupLayout,
    uniform: &w::Buffer,
    hdr: &w::TextureView,
    gtao: &w::TextureView,
    contact: &w::TextureView,
    sampler: &w::Sampler,
) -> w::BindGroup {
    device.create_bind_group(&w::BindGroupDescriptor {
        label: Some("vela-lighting resolve bg"),
        layout,
        entries: &[
            w::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 1,
                resource: w::BindingResource::TextureView(hdr),
            },
            w::BindGroupEntry {
                binding: 2,
                resource: w::BindingResource::TextureView(gtao),
            },
            w::BindGroupEntry {
                binding: 3,
                resource: w::BindingResource::TextureView(contact),
            },
            w::BindGroupEntry {
                binding: 4,
                resource: w::BindingResource::Sampler(sampler),
            },
        ],
    })
}

#[cfg(feature = "hdr")]
pub fn create_resolve_pipeline(
    device: &w::Device,
    layout: &w::PipelineLayout,
    shader: &w::ShaderModule,
    format: w::TextureFormat,
) -> w::RenderPipeline {
    device.create_render_pipeline(&w::RenderPipelineDescriptor {
        label: Some("vela-lighting tonemap"),
        layout: Some(layout),
        vertex: w::VertexState {
            module: shader,
            entry_point: Some("resolve_vs"),
            compilation_options: FAST_PIPELINE_OPTIONS,
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(w::FragmentState {
            module: shader,
            entry_point: Some("resolve_fs"),
            compilation_options: FAST_PIPELINE_OPTIONS,
            targets: &[Some(format.into())],
        }),
        multiview_mask: None,
        cache: vela_shader::pipeline_cache!(device),
    })
}

#[cfg(any(feature = "gtao", feature = "contact-shadows"))]
pub fn create_gtao_bgl(device: &w::Device, with_raw_input: bool) -> w::BindGroupLayout {
    let mut entries = vec![
        w::BindGroupLayoutEntry {
            binding: 0,
            visibility: w::ShaderStages::COMPUTE,
            ty: w::BindingType::Buffer {
                ty: w::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        w::BindGroupLayoutEntry {
            binding: 1,
            visibility: w::ShaderStages::COMPUTE,
            ty: w::BindingType::Texture {
                sample_type: w::TextureSampleType::Float { filterable: false },
                view_dimension: w::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        w::BindGroupLayoutEntry {
            binding: 2,
            visibility: w::ShaderStages::COMPUTE,
            ty: w::BindingType::Texture {
                sample_type: w::TextureSampleType::Uint,
                view_dimension: w::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        w::BindGroupLayoutEntry {
            binding: 3,
            visibility: w::ShaderStages::COMPUTE,
            ty: w::BindingType::StorageTexture {
                access: w::StorageTextureAccess::WriteOnly,
                format: AO_FORMAT,
                view_dimension: w::TextureViewDimension::D2,
            },
            count: None,
        },
    ];
    if with_raw_input {
        entries.push(w::BindGroupLayoutEntry {
            binding: 4,
            visibility: w::ShaderStages::COMPUTE,
            ty: w::BindingType::Texture {
                sample_type: w::TextureSampleType::Float { filterable: false },
                view_dimension: w::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        });
    }
    device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
        label: Some("vela-lighting screen compute bgl"),
        entries: &entries,
    })
}

#[cfg(any(feature = "gtao", feature = "contact-shadows"))]
pub fn build_ao_bg(
    device: &w::Device,
    layout: &w::BindGroupLayout,
    uniform: &w::Buffer,
    depth: &w::TextureView,
    normal: &w::TextureView,
    out_view: &w::TextureView,
    raw_in: Option<&w::TextureView>,
) -> w::BindGroup {
    let mut entries = vec![
        w::BindGroupEntry {
            binding: 0,
            resource: uniform.as_entire_binding(),
        },
        w::BindGroupEntry {
            binding: 1,
            resource: w::BindingResource::TextureView(depth),
        },
        w::BindGroupEntry {
            binding: 2,
            resource: w::BindingResource::TextureView(normal),
        },
        w::BindGroupEntry {
            binding: 3,
            resource: w::BindingResource::TextureView(out_view),
        },
    ];
    if let Some(raw) = raw_in {
        entries.push(w::BindGroupEntry {
            binding: 4,
            resource: w::BindingResource::TextureView(raw),
        });
    }
    device.create_bind_group(&w::BindGroupDescriptor {
        label: Some("vela-lighting screen compute bg"),
        layout,
        entries: &entries,
    })
}

#[cfg(feature = "clustered-lights")]
pub fn create_grid_bgl(device: &w::Device) -> w::BindGroupLayout {
    let storage = |binding, read_only| w::BindGroupLayoutEntry {
        binding,
        visibility: w::ShaderStages::COMPUTE,
        ty: w::BindingType::Buffer {
            ty: w::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
        label: Some("vela-lighting light grid bgl"),
        entries: &[
            w::BindGroupLayoutEntry {
                binding: 0,
                visibility: w::ShaderStages::COMPUTE,
                ty: w::BindingType::Buffer {
                    ty: w::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            storage(1, true),
            storage(2, false),
            storage(3, false),
            storage(4, false),
        ],
    })
}

#[cfg(feature = "clustered-lights")]
pub fn build_grid_bg(
    device: &w::Device,
    layout: &w::BindGroupLayout,
    uniform: &w::Buffer,
    lights: &w::Buffer,
    headers: &w::Buffer,
    indices: &w::Buffer,
    allocator: &w::Buffer,
) -> w::BindGroup {
    device.create_bind_group(&w::BindGroupDescriptor {
        label: Some("vela-lighting light grid bg"),
        layout,
        entries: &[
            w::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 1,
                resource: lights.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 2,
                resource: headers.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 3,
                resource: indices.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 4,
                resource: allocator.as_entire_binding(),
            },
        ],
    })
}

#[cfg(any(
    feature = "gtao",
    feature = "contact-shadows",
    feature = "clustered-lights"
))]
pub fn create_compute_pipeline(
    device: &w::Device,
    label: &str,
    bgl: &w::BindGroupLayout,
    shader: &w::ShaderModule,
    entry: &str,
) -> w::ComputePipeline {
    let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&w::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: shader,
        entry_point: Some(entry),
        compilation_options: FAST_PIPELINE_OPTIONS,
        cache: vela_shader::pipeline_cache!(device),
    })
}
