//! GPU volumetric & fog pipeline resources (`VolumetricGpuState`), dynamic-resolution 3D
//! froxel ping-pong textures, half-resolution god-ray compute targets, and pass encoding.

#[cfg(feature = "volumetric-fog")]
use crate::gpu_timers::{SLOT_FROXEL_FOG, SLOT_GOD_RAYS};
use crate::{
    STAGE_CLUSTERED_LIGHTS, STAGE_CSM, STAGE_FROXEL_FOG, STAGE_GOD_RAYS, STAGE_SHADOW_CACHE,
    STAGE_VOLUMETRICS,
    gpu::LitRenderer,
    gpu_layouts::{FrameInputs, LitFrameUniform, uniform_buffer},
    gpu_pyramid::{DepthPyramid, halved},
    volumetric::PrecomputedPhase,
    volumetric_layouts::{
        FogUniformInput, GpuFogUniform, GpuFogVolume, GpuFroxelUniform, GpuGodRayUniform,
        compute_prev_clip_rel, create_froxel_integrate_bgl, create_froxel_scatter_bgl,
        create_god_rays_bgl, froxel_jitter,
    },
};
use glam::Mat4;
use std::num::NonZeroU32;
#[cfg(feature = "volumetric-fog")]
use vela_shader::LazyCompute;
use wgpu as w;

#[cfg(feature = "volumetric-fog")]
pub const GOD_RAYS_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/god_rays.wgsl"));
#[cfg(feature = "volumetric-fog")]
pub const FROXEL_SCATTER_SHADER: &str =
    include_str!(concat!(env!("OUT_DIR"), "/froxel_scatter.wgsl"));
#[cfg(feature = "volumetric-fog")]
pub const FROXEL_INTEGRATE_SHADER: &str =
    include_str!(concat!(env!("OUT_DIR"), "/froxel_integrate.wgsl"));

pub const VOL_FORMAT: w::TextureFormat = w::TextureFormat::Rgba16Float;

/// Create a 1x1x1 dummy `Rgba16Float` 3D texture view so `@group(0)` bindings are always valid.
pub fn create_dummy_3d_tex(device: &w::Device) -> (w::Texture, w::TextureView) {
    create_froxel_tex(device, "vela-lighting dummy 3d", [1, 1, 1])
}

/// Create a 2D `Rgba16Float` texture (`TEXTURE_BINDING | STORAGE_BINDING`) for half-res god-rays.
pub fn create_god_rays_tex(
    device: &w::Device,
    width: u32,
    height: u32,
) -> (w::Texture, w::TextureView) {
    let tex = device.create_texture(&w::TextureDescriptor {
        label: Some("vela-lighting god rays"),
        size: w::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format: VOL_FORMAT,
        usage: w::TextureUsages::TEXTURE_BINDING | w::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&w::TextureViewDescriptor::default());
    (tex, view)
}

/// Create a 1x1 `R32Float` dummy depth view for inactive volumetric bindings.
pub fn create_dummy_r32_tex(device: &w::Device) -> (w::Texture, w::TextureView) {
    let tex = device.create_texture(&w::TextureDescriptor {
        label: Some("vela-lighting dummy half depth"),
        size: w::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format: w::TextureFormat::R32Float,
        usage: w::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&w::TextureViewDescriptor::default());
    (tex, view)
}

/// Create a 3D `Rgba16Float` froxel volume (`TEXTURE_BINDING | STORAGE_BINDING`).
pub fn create_froxel_tex(
    device: &w::Device,
    label: &str,
    dims: [u32; 3],
) -> (w::Texture, w::TextureView) {
    let tex = device.create_texture(&w::TextureDescriptor {
        label: Some(label),
        size: w::Extent3d {
            width: dims[0].max(1),
            height: dims[1].max(1),
            depth_or_array_layers: dims[2].max(1),
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D3,
        format: VOL_FORMAT,
        usage: w::TextureUsages::TEXTURE_BINDING | w::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&w::TextureViewDescriptor {
        dimension: Some(w::TextureViewDimension::D3),
        ..Default::default()
    });
    (tex, view)
}

pub fn create_vol_storage_buf(device: &w::Device, label: &str, bytes: u64) -> w::Buffer {
    device.create_buffer(&w::BufferDescriptor {
        label: Some(label),
        size: bytes.max(16),
        usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Only reuse a compatible grid. Reprojection handles small motions; a cut,
/// projection change, or change to the volume model starts a fresh sequence.
pub struct FroxelHistoryKey {
    pub camera: crate::CameraSliceInput,
    pub fog: crate::volumetric::FogSettings,
    pub grid: crate::volumetric::FroxelFogConfig,
    pub stages: u32,
    pub sun: crate::SunLight,
    pub volume_count: usize,
    /// What the heights of the fog may be off by after a shift of the origin, else zero.
    pub height_slack: f32,
    /// How far the sun may be off after a shift of the origin, in radians, else zero.
    pub sun_slack: f32,
}

impl FroxelHistoryKey {
    pub fn compatible(&self, next: &Self) -> bool {
        self.stages == next.stages
            && self.grid == next.grid
            && self.same_fog(&next.fog)
            && self.volume_count == next.volume_count
            && self.same_sun(next.sun.direction)
            && self.sun.radiance == next.sun.radiance
            && self.sun.sky == next.sun.sky
            && self.sun.ground == next.sun.ground
            && self.camera.projection == next.camera.projection
            && self.camera.forward.dot(next.camera.forward) > 0.95
            && self.camera.up.dot(next.camera.up) > 0.95
            && self.camera.eye.distance(next.camera.eye) < self.grid.max_distance.max(1.0) * 0.05
    }
}

/// GPU volumetric & fog resources owned by [`LitRenderer`].
/// Zero allocations per steady frame; 3D/half-res textures are only allocated when active.
pub struct VolumetricGpuState {
    pub fog_ubo: w::Buffer,
    pub god_ray_ubo: w::Buffer,
    pub froxel_ubo: w::Buffer,
    pub lfv_instances: w::Buffer,
    pub lfv_instances_cap: u32,
    pub lfv_tiles: w::Buffer,
    pub lfv_tiles_cap: u32,
    pub dummy_3d_tex: w::Texture,
    pub dummy_3d_view: w::TextureView,
    pub dummy_2d_tex: w::Texture,
    pub dummy_2d_view: w::TextureView,
    pub dummy_r32_tex: w::Texture,
    pub dummy_r32_view: w::TextureView,
    pub god_rays_tex: Option<w::Texture>,
    pub god_rays_view: Option<w::TextureView>,
    pub god_rays_size: [u32; 2],
    pub scatter_current: Option<w::TextureView>,
    pub history_key: Option<FroxelHistoryKey>,
    /// Projection of the next frame without its temporal jitter, taken by
    /// [`LitRenderer::upload_volumetrics`]. `None`: the camera's own. Without it a jittered
    /// projection looks like another camera and no froxel history survives a frame.
    pub history_projection: Option<Mat4>,
    pub scatter_history: Option<[w::Texture; 2]>,
    pub scatter_views: Option<[w::TextureView; 2]>,
    pub integrated_tex: Option<w::Texture>,
    pub integrated_view: Option<w::TextureView>,
    pub froxel_alloc: [u32; 3],
    pub froxel_active_dims: [u32; 4],
    pub ping: usize,
    pub vol_pyramid: DepthPyramid,
    pub vol_pyramid_full_view: Option<w::TextureView>,
    pub prev_clip: Mat4,
    pub history_valid: bool,
    /// Scene id and origin whose coordinates `prev_clip` and `history_key` are in.
    pub history_origin: Option<(NonZeroU32, [f64; 3])>,
    pub god_rays_bgl: w::BindGroupLayout,
    pub froxel_scatter_bgl: w::BindGroupLayout,
    pub froxel_integrate_bgl: w::BindGroupLayout,
    #[cfg(feature = "volumetric-fog")]
    pub god_rays_pipeline: LazyCompute,
    #[cfg(feature = "volumetric-fog")]
    pub froxel_scatter_pipeline: LazyCompute,
    #[cfg(feature = "volumetric-fog")]
    pub froxel_integrate_pipeline: LazyCompute,
    pub god_rays_bg: Option<w::BindGroup>,
    pub froxel_scatter_bgs: Option<[w::BindGroup; 2]>,
    pub froxel_integrate_bgs: Option<[w::BindGroup; 2]>,
    pub active_vol_mask: u32,
    pub last_lfv_count: u32,
    pub last_lfv_tiles_dims: [u32; 4],
    pub keep_frames: u32,
    pub god_rays_idle_frames: u32,
    pub froxel_idle_frames: u32,
}

impl VolumetricGpuState {
    pub fn new(device: &w::Device) -> Self {
        let fog_ubo = uniform_buffer(
            device,
            "vela-lighting fog uniform",
            size_of::<GpuFogUniform>() as u64,
        );
        let god_ray_ubo = uniform_buffer(
            device,
            "vela-lighting god rays uniform",
            size_of::<GpuGodRayUniform>() as u64,
        );
        let froxel_ubo = uniform_buffer(
            device,
            "vela-lighting froxel uniform",
            size_of::<GpuFroxelUniform>() as u64,
        );
        let lfv_instances_cap = 32u32;
        let lfv_instances = create_vol_storage_buf(
            device,
            "vela-lighting lfv instances",
            u64::from(lfv_instances_cap) * size_of::<GpuFogVolume>() as u64,
        );
        let lfv_tiles_cap = 4096u32;
        let lfv_tiles = create_vol_storage_buf(
            device,
            "vela-lighting lfv tiles",
            u64::from(lfv_tiles_cap) * 4,
        );
        let (dummy_3d_tex, dummy_3d_view) = create_dummy_3d_tex(device);
        let (dummy_2d_tex, dummy_2d_view) = create_god_rays_tex(device, 1, 1);
        let (dummy_r32_tex, dummy_r32_view) = create_dummy_r32_tex(device);
        let god_rays_bgl = create_god_rays_bgl(device);
        let froxel_scatter_bgl = create_froxel_scatter_bgl(device);
        let froxel_integrate_bgl = create_froxel_integrate_bgl(device);

        #[cfg(feature = "volumetric-fog")]
        let (god_rays_pipeline, froxel_scatter_pipeline, froxel_integrate_pipeline) = {
            // SAFETY: Build-time Naga-validated GLSL shaders matching crate::contracts::* contracts.
            let gr_mod = unsafe {
                crate::gpu_layouts::create_trusted_shader_module(
                    device,
                    Some("vela-lighting god_rays"),
                    GOD_RAYS_SHADER,
                )
            };
            let gr_pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some("vela-lighting god rays pl"),
                bind_group_layouts: &[Some(&god_rays_bgl)],
                immediate_size: 0,
            });
            let god_rays_pipeline = crate::gpu_prewarm::lazy_compute(
                device,
                "vela-lighting god rays cs",
                &gr_pl,
                &gr_mod,
                "god_rays_cs",
            );

            // SAFETY: Build-time Naga-validated GLSL shader matching froxel_scatter_contract().
            let fs_mod = unsafe {
                crate::gpu_layouts::create_trusted_shader_module(
                    device,
                    Some("vela-lighting froxel_scatter"),
                    FROXEL_SCATTER_SHADER,
                )
            };
            let fs_pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some("vela-lighting froxel scatter pl"),
                bind_group_layouts: &[Some(&froxel_scatter_bgl)],
                immediate_size: 0,
            });
            let froxel_scatter_pipeline = crate::gpu_prewarm::lazy_compute(
                device,
                "vela-lighting froxel scatter cs",
                &fs_pl,
                &fs_mod,
                "froxel_scatter_cs",
            );

            // SAFETY: Build-time Naga-validated GLSL shader matching froxel_integrate_contract().
            let fi_mod = unsafe {
                crate::gpu_layouts::create_trusted_shader_module(
                    device,
                    Some("vela-lighting froxel_integrate"),
                    FROXEL_INTEGRATE_SHADER,
                )
            };
            let fi_pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some("vela-lighting froxel integrate pl"),
                bind_group_layouts: &[Some(&froxel_integrate_bgl)],
                immediate_size: 0,
            });
            let froxel_integrate_pipeline = crate::gpu_prewarm::lazy_compute(
                device,
                "vela-lighting froxel integrate cs",
                &fi_pl,
                &fi_mod,
                "froxel_integrate_cs",
            );

            (
                god_rays_pipeline,
                froxel_scatter_pipeline,
                froxel_integrate_pipeline,
            )
        };

        Self {
            fog_ubo,
            god_ray_ubo,
            froxel_ubo,
            lfv_instances,
            lfv_instances_cap,
            lfv_tiles,
            lfv_tiles_cap,
            dummy_3d_tex,
            dummy_3d_view,
            dummy_2d_tex,
            dummy_2d_view,
            dummy_r32_tex,
            dummy_r32_view,
            god_rays_tex: None,
            god_rays_view: None,
            god_rays_size: [0, 0],
            scatter_current: None,
            history_key: None,
            history_projection: None,
            scatter_history: None,
            scatter_views: None,
            integrated_tex: None,
            integrated_view: None,
            froxel_alloc: [1, 1, 1],
            froxel_active_dims: [1, 1, 1, 4],
            ping: 0,
            vol_pyramid: DepthPyramid::new(device),
            vol_pyramid_full_view: None,
            prev_clip: Mat4::IDENTITY,
            history_valid: false,
            history_origin: None,
            god_rays_bgl,
            froxel_scatter_bgl,
            froxel_integrate_bgl,
            #[cfg(feature = "volumetric-fog")]
            god_rays_pipeline,
            #[cfg(feature = "volumetric-fog")]
            froxel_scatter_pipeline,
            #[cfg(feature = "volumetric-fog")]
            froxel_integrate_pipeline,
            god_rays_bg: None,
            froxel_scatter_bgs: None,
            froxel_integrate_bgs: None,
            active_vol_mask: 0,
            last_lfv_count: 0,
            last_lfv_tiles_dims: [1, 1, 5, 0],
            keep_frames: crate::gpu_targets::IDLE_KEEP_FRAMES,
            god_rays_idle_frames: 0,
            froxel_idle_frames: 0,
        }
    }

    pub fn froxel_lut_view(&self) -> &w::TextureView {
        self.integrated_view.as_ref().unwrap_or(&self.dummy_3d_view)
    }

    pub fn god_rays_view(&self) -> &w::TextureView {
        self.god_rays_view.as_ref().unwrap_or(&self.dummy_2d_view)
    }

    pub fn half_depth_view(&self) -> &w::TextureView {
        self.vol_pyramid
            .levels
            .first()
            .unwrap_or(&self.dummy_r32_view)
    }

    /// Ensure volumetric buffers/textures cover current frame dimensions (dynamic-resolution safe).
    /// Returns `true` if any texture/buffer was reallocated and bind groups must be rebuilt.
    pub fn ensure_resources(
        &mut self,
        device: &w::Device,
        inputs: &FrameInputs<'_>,
        active_mask: u32,
        shared_pyramid: bool,
    ) -> bool {
        let mut dirty = false;
        let vol_mask = active_mask & STAGE_VOLUMETRICS;
        self.active_vol_mask = vol_mask;

        let need_lfv = (inputs.fog_volumes.len() as u32).max(1);
        if need_lfv > self.lfv_instances_cap {
            self.lfv_instances_cap = need_lfv.next_power_of_two();
            self.lfv_instances = create_vol_storage_buf(
                device,
                "vela-lighting lfv instances",
                u64::from(self.lfv_instances_cap) * size_of::<GpuFogVolume>() as u64,
            );
            dirty = true;
        }
        let need_tiles = (inputs.fog_volume_tiles.len() as u32).max(1);
        if need_tiles > self.lfv_tiles_cap {
            self.lfv_tiles_cap = need_tiles.next_power_of_two();
            self.lfv_tiles = create_vol_storage_buf(
                device,
                "vela-lighting lfv tiles",
                u64::from(self.lfv_tiles_cap) * 4,
            );
            dirty = true;
        }

        let need_pyramid = !shared_pyramid && (vol_mask & (STAGE_GOD_RAYS | STAGE_FROXEL_FOG)) != 0;
        if need_pyramid {
            let extent = [inputs.width.max(1), inputs.height.max(1)];
            if self.vol_pyramid.source != extent || self.vol_pyramid.texture.is_none() {
                self.history_valid = false;
                self.vol_pyramid.resize(device, extent);
                self.vol_pyramid_full_view = self.vol_pyramid.full_view.clone();
                dirty = true;
            }
        }

        if (vol_mask & STAGE_GOD_RAYS) != 0 {
            self.god_rays_idle_frames = 0;
            let h = halved([inputs.width.max(1), inputs.height.max(1)]);
            if self.god_rays_size != h || self.god_rays_tex.is_none() {
                let (tex, view) = create_god_rays_tex(device, h[0], h[1]);
                self.god_rays_tex = Some(tex);
                self.god_rays_view = Some(view);
                self.god_rays_size = h;
                dirty = true;
            }
        } else if self.god_rays_tex.is_some() {
            self.god_rays_idle_frames = self.god_rays_idle_frames.saturating_add(1);
            if self.god_rays_idle_frames > self.keep_frames {
                (self.god_rays_tex, self.god_rays_view, self.god_rays_bg) = (None, None, None);
                self.god_rays_size = [0, 0];
                dirty = true;
            }
        }

        if (vol_mask & STAGE_FROXEL_FOG) != 0 {
            self.froxel_idle_frames = 0;
            let dims = inputs
                .settings
                .froxel_fog
                .grid_dims(inputs.width, inputs.height);
            self.froxel_active_dims = dims;
            // Normalized coordinates address the entire texture on all three axes.
            let alloc = [dims[0], dims[1], dims[2]];
            if self.integrated_tex.is_none() || self.froxel_alloc != alloc {
                let (_, current) =
                    create_froxel_tex(device, "vela-lighting current scatter", alloc);
                self.scatter_current = Some(current);
                let (h0, v0) = create_froxel_tex(device, "vela-lighting froxel hist 0", alloc);
                let (h1, v1) = create_froxel_tex(device, "vela-lighting froxel hist 1", alloc);
                let (it, iv) = create_froxel_tex(device, "vela-lighting froxel integrated", alloc);
                self.scatter_history = Some([h0, h1]);
                self.scatter_views = Some([v0, v1]);
                self.integrated_tex = Some(it);
                self.integrated_view = Some(iv);
                self.froxel_alloc = alloc;
                self.history_valid = false;
                dirty = true;
            }
        } else {
            self.history_valid = false;
            if self.integrated_tex.is_some() {
                self.froxel_idle_frames = self.froxel_idle_frames.saturating_add(1);
                if self.froxel_idle_frames > self.keep_frames {
                    self.scatter_current = None;
                    (self.scatter_history, self.scatter_views) = (None, None);
                    (self.integrated_tex, self.integrated_view) = (None, None);
                    (self.froxel_scatter_bgs, self.froxel_integrate_bgs) = (None, None);
                    self.history_key = None;
                    self.froxel_alloc = [1, 1, 1];
                    dirty = true;
                }
            }
        }
        if !need_pyramid
            && !shared_pyramid
            && self.god_rays_tex.is_none()
            && self.integrated_tex.is_none()
            && self.vol_pyramid.texture.is_some()
        {
            self.vol_pyramid.clear();
            self.vol_pyramid_full_view = None;
            dirty = true;
        }
        dirty
    }
}

impl LitRenderer {
    /// Rebuild volumetric compute bind groups whenever screen targets, shadows, lights, or volumetric buffers change.
    pub fn rebuild_volumetric_bind_groups(&mut self) {
        #[cfg(feature = "clustered-lights")]
        let (lb, hb, ib) = (&self.lights_buffer, &self.cell_headers, &self.cell_indices);
        #[cfg(not(feature = "clustered-lights"))]
        let (lb, hb, ib) = (
            &self.fallback.dummy_lights,
            &self.fallback.dummy_headers,
            &self.fallback.dummy_indices,
        );

        let occ_half = self
            .occlusion
            .as_ref()
            .and_then(|o| o.pyramid.levels.first());
        let half_depth = occ_half.unwrap_or_else(|| self.volumetric.half_depth_view());
        if let Some(gr_out) = self.volumetric.god_rays_view.as_ref() {
            self.volumetric.god_rays_bg =
                Some(self.device.create_bind_group(&w::BindGroupDescriptor {
                    label: Some("vela-lighting god rays bg"),
                    layout: &self.volumetric.god_rays_bgl,
                    entries: &[
                        w::BindGroupEntry {
                            binding: 0,
                            resource: self.volumetric.god_ray_ubo.as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 1,
                            resource: w::BindingResource::TextureView(
                                &self.shadow_targets.array_view,
                            ),
                        },
                        w::BindGroupEntry {
                            binding: 3,
                            resource: w::BindingResource::Sampler(&self.shadow_sampler),
                        },
                        w::BindGroupEntry {
                            binding: 4,
                            resource: w::BindingResource::TextureView(half_depth),
                        },
                        w::BindGroupEntry {
                            binding: 5,
                            resource: lb.as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 6,
                            resource: hb.as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 7,
                            resource: ib.as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 8,
                            resource: w::BindingResource::TextureView(gr_out),
                        },
                        #[cfg(feature = "local-shadows")]
                        w::BindGroupEntry {
                            binding: 9,
                            resource: w::BindingResource::TextureView(
                                &self.local_shadows.array_view,
                            ),
                        },
                        #[cfg(feature = "local-shadows")]
                        w::BindGroupEntry {
                            binding: 10,
                            resource: self.local_shadows.uniform.as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 13,
                            resource: self.volumetric.fog_ubo.as_entire_binding(),
                        },
                    ],
                }));
        }

        let hiz_full = self
            .occlusion
            .as_ref()
            .and_then(|o| o.pyramid.full_view.as_ref())
            .or(self.volumetric.vol_pyramid_full_view.as_ref())
            .unwrap_or(&self.volumetric.dummy_r32_view);
        if let (Some(current), Some(sv), Some(iv)) = (
            self.volumetric.scatter_current.as_ref(),
            self.volumetric.scatter_views.as_ref(),
            self.volumetric.integrated_view.as_ref(),
        ) {
            let scatter = {
                self.device.create_bind_group(&w::BindGroupDescriptor {
                    label: Some("vela-lighting froxel scatter bg"),
                    layout: &self.volumetric.froxel_scatter_bgl,
                    entries: &[
                        w::BindGroupEntry {
                            binding: 0,
                            resource: self.volumetric.froxel_ubo.as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 1,
                            resource: w::BindingResource::TextureView(
                                &self.shadow_targets.array_view,
                            ),
                        },
                        w::BindGroupEntry {
                            binding: 3,
                            resource: w::BindingResource::Sampler(&self.shadow_sampler),
                        },
                        w::BindGroupEntry {
                            binding: 4,
                            resource: w::BindingResource::TextureView(hiz_full),
                        },
                        #[cfg(feature = "local-shadows")]
                        w::BindGroupEntry {
                            binding: 5,
                            resource: w::BindingResource::TextureView(
                                &self.local_shadows.array_view,
                            ),
                        },
                        #[cfg(feature = "local-shadows")]
                        w::BindGroupEntry {
                            binding: 6,
                            resource: self.local_shadows.uniform.as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 7,
                            resource: lb.as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 8,
                            resource: hb.as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 9,
                            resource: ib.as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 10,
                            resource: self.volumetric.lfv_instances.as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 11,
                            resource: self.volumetric.lfv_tiles.as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 12,
                            resource: w::BindingResource::TextureView(current),
                        },
                        w::BindGroupEntry {
                            binding: 13,
                            resource: self.volumetric.fog_ubo.as_entire_binding(),
                        },
                    ],
                })
            };
            let make_integ = |out_idx: usize| {
                self.device.create_bind_group(&w::BindGroupDescriptor {
                    label: Some("vela-lighting froxel integrate bg"),
                    layout: &self.volumetric.froxel_integrate_bgl,
                    entries: &[
                        w::BindGroupEntry {
                            binding: 0,
                            resource: self.volumetric.froxel_ubo.as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 1,
                            resource: w::BindingResource::TextureView(current),
                        },
                        w::BindGroupEntry {
                            binding: 2,
                            resource: w::BindingResource::TextureView(iv),
                        },
                        w::BindGroupEntry {
                            binding: 3,
                            resource: w::BindingResource::TextureView(&sv[out_idx ^ 1]),
                        },
                        w::BindGroupEntry {
                            binding: 4,
                            resource: w::BindingResource::Sampler(&self.linear_sampler),
                        },
                        w::BindGroupEntry {
                            binding: 5,
                            resource: w::BindingResource::TextureView(&sv[out_idx]),
                        },
                    ],
                })
            };
            self.volumetric.froxel_scatter_bgs = Some([scatter.clone(), scatter]);
            self.volumetric.froxel_integrate_bgs = Some([make_integ(0), make_integ(1)]);
        }
    }

    /// Upload all volumetric uniforms and tile-culled Local Fog Volumes for the current frame.
    pub fn upload_volumetrics(
        &mut self,
        queue: &w::Queue,
        inputs: &FrameInputs<'_>,
        lit: &LitFrameUniform,
        clip: Mat4,
    ) {
        let vol_mask = self.active_stages & STAGE_VOLUMETRICS;
        let s = &inputs.settings;
        let cam = &inputs.camera;
        let history_projection = self.volumetric.history_projection.take();
        let froxel_dims = s.froxel_fog.grid_dims(inputs.width, inputs.height);
        self.volumetric.froxel_active_dims = froxel_dims;

        if !inputs.fog_volumes.is_empty() {
            queue.write_buffer(
                &self.volumetric.lfv_instances,
                0,
                bytemuck::cast_slice(inputs.fog_volumes),
            );
        }
        if !inputs.fog_volume_tiles.is_empty() {
            queue.write_buffer(
                &self.volumetric.lfv_tiles,
                0,
                bytemuck::cast_slice(inputs.fog_volume_tiles),
            );
        }
        self.volumetric.last_lfv_count = inputs.fog_volumes.len() as u32;
        self.volumetric.last_lfv_tiles_dims = [
            inputs.fog_volume_tile_dims[0].max(1),
            inputs.fog_volume_tile_dims[1].max(1),
            inputs.fog_volume_tile_dims[2].clamp(4, 6),
            self.volumetric.last_lfv_count,
        ];

        let fog_u = GpuFogUniform::build(&FogUniformInput {
            fog: s.fog,
            god_rays: s.god_rays,
            froxel: s.froxel_fog,
            eye_y: cam.eye.y,
            clear_linear: inputs.clear_color,
            viewport: [inputs.width.max(1), inputs.height.max(1)],
            froxel_dims,
            froxel_alloc: [
                self.volumetric.froxel_alloc[0].max(1),
                self.volumetric.froxel_alloc[1].max(1),
            ],
            lfv_dims: self.volumetric.last_lfv_tiles_dims,
            active_vol_mask: vol_mask,
            frame_index: self.frame_index,
            camera_near: cam.near,
            camera_far: cam.far,
            orthographic: cam.orthographic,
        });
        queue.write_buffer(&self.volumetric.fog_ubo, 0, bytemuck::bytes_of(&fog_u));

        let phase = PrecomputedPhase::from_model(s.fog.phase);
        // A disabled light grid can still have last frame's cell headers.
        let light_grid_dims = if self.active_stages & STAGE_CLUSTERED_LIGHTS != 0 {
            lit.grid_dims
        } else {
            [0, 0, 1, 0]
        };
        let cascades = if self.active_stages & STAGE_CSM != 0 {
            lit.flags[1]
        } else {
            0
        };
        // Cached and newly rebuilt static layers are equally valid. The active
        // array holds only movers while caching, all casters otherwise.
        let shadow_layers = if self.active_stages & STAGE_SHADOW_CACHE != 0 {
            0xf | (u32::from(inputs.movable_cascade_mask & 0xf) << 4)
        } else {
            0xf0
        };
        if (vol_mask & STAGE_GOD_RAYS) != 0 {
            let h = halved([inputs.width.max(1), inputs.height.max(1)]);
            let hw = h[0] as f32;
            let hh = h[1] as f32;
            let phase_index = if self.temporal_jitter {
                self.frame_index & 63
            } else {
                0
            };
            let gr_u = GpuGodRayUniform {
                inv_clip_rel: lit.inv_clip_rel,
                cascade_vp: lit.cascade_vp,
                movable_vp: lit.movable_vp,
                cascade_end: lit.cascade_end,
                view_z_row: lit.view_z_row,
                eye_and_max: [
                    cam.eye.x,
                    cam.eye.y,
                    cam.eye.z,
                    s.god_rays.max_distance.max(1.0),
                ],
                sun_dir_g: [lit.sun[0], lit.sun[1], lit.sun[2], phase.mode as f32],
                sun_rad_ext: [
                    lit.radiance[0],
                    lit.radiance[1],
                    lit.radiance[2],
                    s.god_rays.extinction.max(0.0),
                ],
                half_viewport: [hw, hh, 1.0 / hw, 1.0 / hh],
                light_z_params: [
                    lit.z_params[0],
                    lit.z_params[1],
                    lit.z_params[2],
                    lit.sun[3],
                ],
                light_grid_dims,
                counts_and_flags: [
                    s.god_rays.steps.clamp(4, 64),
                    s.god_rays.local_light_steps.min(16),
                    cascades,
                    shadow_layers | (phase_index << 8),
                ],
                phase_a: fog_u.sun_phase_a,
                phase_b: fog_u.sun_phase_b,
                camera_depth: [
                    cam.near.max(1e-4),
                    cam.far.max(cam.near + 1.0),
                    if cam.orthographic { 1.0 } else { 0.0 },
                    s.god_rays.intensity.max(0.0),
                ],
            };
            queue.write_buffer(&self.volumetric.god_ray_ubo, 0, bytemuck::bytes_of(&gr_u));
        }

        if (vol_mask & STAGE_FROXEL_FOG) != 0 {
            let jitter = froxel_jitter(self.frame_index);
            let pyramid = self
                .occlusion
                .as_ref()
                .map_or(&self.volumetric.vol_pyramid, |o| &o.pyramid);
            let hiz_mip = (froxel_dims[3].saturating_sub(1))
                .min(pyramid.levels.len().saturating_sub(1) as u32);
            let key = FroxelHistoryKey {
                camera: crate::CameraSliceInput {
                    projection: history_projection.unwrap_or(cam.projection),
                    ..*cam
                },
                fog: s.fog,
                grid: s.froxel_fog,
                stages: self.active_stages,
                sun: inputs.sun,
                volume_count: inputs.fog_volumes.len(),
                height_slack: 0.,
                sun_slack: 0.,
            };
            let hist_flag = u32::from(
                self.volumetric.history_valid
                    && s.froxel_fog.history_weight > 0.0
                    && self
                        .volumetric
                        .history_key
                        .as_ref()
                        .is_some_and(|prev| prev.compatible(&key)),
            );
            // Only a completed integration dispatch can validate this frame's history.
            self.volumetric.history_valid = false;
            self.volumetric.history_key = Some(key);
            let fx_u = GpuFroxelUniform {
                inv_clip_rel: lit.inv_clip_rel,
                prev_clip_rel: compute_prev_clip_rel(self.volumetric.prev_clip, cam.eye),
                cascade_vp: lit.cascade_vp,
                movable_vp: lit.movable_vp,
                cascade_end: lit.cascade_end,
                view_z_row: lit.view_z_row,
                eye_and_near: [cam.eye.x, cam.eye.y, cam.eye.z, cam.near.max(1e-4)],
                sun_dir_max: [
                    lit.sun[0],
                    lit.sun[1],
                    lit.sun[2],
                    s.froxel_fog.max_distance.max(1.0),
                ],
                sun_rad_hist: [
                    lit.radiance[0],
                    lit.radiance[1],
                    lit.radiance[2],
                    s.froxel_fog.history_weight.clamp(0.0, 0.96),
                ],
                sky_ambient: [lit.sky[0], lit.sky[1], lit.sky[2], phase.mode as f32],
                ground_ambient: [lit.ground[0], lit.ground[1], lit.ground[2], 0.0],
                froxel_z_params: fog_u.froxel_z_params,
                light_z_params: lit.z_params,
                jitter_and_ms: [
                    inputs.width.max(1) as f32,
                    inputs.height.max(1) as f32,
                    jitter.z,
                    s.froxel_fog.multi_scatter_attenuation.clamp(0.1, 0.95),
                ],
                ms_params: [
                    s.froxel_fog.multi_scatter_contribution.clamp(0.0, 0.95),
                    s.froxel_fog.multi_scatter_eccentricity.clamp(0.1, 0.95),
                    hiz_mip as f32,
                    1.0 / froxel_dims[2].max(1) as f32,
                ],
                layer0: fog_u.layer0,
                layer1: fog_u.layer1,
                inscatter_and_sun: [
                    s.fog.inscatter_color.x,
                    s.fog.inscatter_color.y,
                    s.fog.inscatter_color.z,
                    s.fog.sun_inscatter_intensity.max(0.0),
                ],
                phase_a: fog_u.sun_phase_a,
                phase_b: fog_u.sun_phase_b,
                froxel_dims,
                light_grid_dims,
                lfv_dims: self.volumetric.last_lfv_tiles_dims,
                flags: [
                    vol_mask,
                    cascades,
                    shadow_layers,
                    s.froxel_fog.multi_scatter_octaves.clamp(1, 4)
                        | (hist_flag << 8)
                        | ((self.frame_index & 255) << 16),
                ],
                camera_depth: [
                    cam.near.max(1e-4),
                    cam.far.max(cam.near + 1.0),
                    if cam.orthographic { 1.0 } else { 0.0 },
                    0.0,
                ],
            };
            queue.write_buffer(&self.volumetric.froxel_ubo, 0, bytemuck::bytes_of(&fx_u));
            self.volumetric.prev_clip = clip;
        } else {
            self.volumetric.history_valid = false;
        }
    }

    /// Encode volumetric compute passes (`DepthPyramid` reduction, half-res God-Rays, and 3D Froxels).
    /// Zero-cost no-op when `STAGE_GOD_RAYS | STAGE_FROXEL_FOG` are disabled.
    #[cfg(feature = "volumetric-fog")]
    pub fn encode_volumetrics(&mut self, encoder: &mut w::CommandEncoder) {
        let vol_mask = self.active_stages & (STAGE_GOD_RAYS | STAGE_FROXEL_FOG);
        if vol_mask == 0 {
            return;
        }

        // Late visibility draws can change depth after occlusion. Reduce the
        // final depth only as far as the active volume passes sample it, in
        // the pass of its first reader: each dispatch is its own usage scope.
        let source = (
            &self.screen.depth_view,
            [self.screen.width.max(1), self.screen.height.max(1)],
            self.screen.generation,
        );
        let clip = self.frame_cam.clip;
        let froxels = (vol_mask & STAGE_FROXEL_FOG) != 0;
        let mut pyramid_levels = if froxels {
            self.volumetric.froxel_active_dims[3] as usize
        } else {
            1
        };

        if froxels {
            let ping = self.volumetric.ping & 1;
            let [nx, ny, nz, _] = self.volumetric.froxel_active_dims;
            let ts = self
                .timers
                .as_mut()
                .and_then(|t| t.compute_writes(SLOT_FROXEL_FOG));
            let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                label: Some("vela-lighting froxel fog"),
                timestamp_writes: ts,
            });
            let volumetric = &mut self.volumetric;
            let pyr = self
                .occlusion
                .as_mut()
                .map_or(&mut volumetric.vol_pyramid, |o| &mut o.pyramid);
            pyr.build_levels_in(
                &self.device,
                &mut pass,
                source,
                clip,
                std::mem::take(&mut pyramid_levels),
            );
            if let (Some(sbgs), Some(ibgs)) = (
                volumetric.froxel_scatter_bgs.as_ref(),
                volumetric.froxel_integrate_bgs.as_ref(),
            ) {
                pass.set_pipeline(&volumetric.froxel_scatter_pipeline);
                pass.set_bind_group(0, &sbgs[ping], &[]);
                pass.dispatch_workgroups(nx.div_ceil(4), ny.div_ceil(4), nz.div_ceil(4));
                pass.set_pipeline(&volumetric.froxel_integrate_pipeline);
                pass.set_bind_group(0, &ibgs[ping], &[]);
                pass.dispatch_workgroups(nx.div_ceil(8), ny.div_ceil(8), 1);
                volumetric.ping ^= 1;
                volumetric.history_valid = true;
            }
        }

        if (vol_mask & STAGE_GOD_RAYS) != 0 {
            let wx = self.volumetric.god_rays_size[0].div_ceil(8).max(1);
            let wy = self.volumetric.god_rays_size[1].div_ceil(8).max(1);
            let ts = self
                .timers
                .as_mut()
                .and_then(|t| t.compute_writes(SLOT_GOD_RAYS));
            let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                label: Some("vela-lighting god rays"),
                timestamp_writes: ts,
            });
            let volumetric = &mut self.volumetric;
            let pyr = self
                .occlusion
                .as_mut()
                .map_or(&mut volumetric.vol_pyramid, |o| &mut o.pyramid);
            pyr.build_levels_in(&self.device, &mut pass, source, clip, pyramid_levels);
            if let Some(bg) = volumetric.god_rays_bg.as_ref() {
                pass.set_pipeline(&volumetric.god_rays_pipeline);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(wx, wy, 1);
            }
        }
    }
}
