//! Reusable linear-HDR indoor/outdoor water pass integrated with [`crate::LitRenderer`].
//!
//! Snapshots `ScreenTargets::hdr_texture` (using a 2-slot dual-camera ring so bodycam + PiP
//! cameras never reallocate or rebuild bind groups per frame), reads reverse-Z `depth_view`,
//! evaluates sliding bilinear `Ripples` patches with edge fade, up to 4 finite-depth Gerstner
//! waves with far-field TAA distance fade, Beer-Lambert absorption/scatter, shoreline meniscus,
//! depth-safe refraction, configurable SSR, off-screen ceiling-bounce fallback, optional extra
//! spotlight, `STAGE_HEIGHT_FOG`, and full Group 0 clustered/area/local lights.

use crate::{
    HdrExtraSpot,
    gpu_targets::{DEPTH_FORMAT, HDR_FORMAT, ScreenTargets},
};
use bytemuck::{Pod, Zeroable};
use vela_shader::{LazyPipeline, LazyRender};
use wgpu as w;

pub const WATER_HDR_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/water_hdr.wgsl"));

/// One finite-depth / Gerstner surface wave matching `vela_water::Wave`.
#[derive(Clone, Copy, Debug, Default)]
pub struct HdrWaterWave {
    /// Horizontal wave propagation unit direction `[dx, dz]`.
    pub direction: [f32; 2],
    /// Wavenumber `2*pi / wavelength`.
    pub k: f32,
    /// Vertical wave amplitude in meters.
    pub amplitude: f32,
    /// Angular frequency `omega` in rad/s.
    pub omega: f32,
    /// Initial phase offset in radians.
    pub phase: f32,
}

/// Tunable parameters for [`HdrWaterPass`]. Defaults suit a dimly lit indoor flooded basement
/// without glowing sky/cyan rim artifacts when scene lighting is off.
#[derive(Clone, Copy, Debug)]
pub struct HdrWaterConfig {
    /// World-space `[min_x, min_z]` corner of the water plane.
    pub origin: [f32; 2],
    /// World-space `[size_x, size_z]` extent of the water plane.
    pub size: [f32; 2],
    /// World-space surface elevation (`Y`).
    pub water_y: f32,
    /// Animation time in seconds for waves and capillary micro-ripples.
    pub time: f32,
    /// Capillary micro-wave amplitude added atop any active Gerstner waves (`0` disables micro-ripples).
    pub wave_amp: f32,
    /// Capillary micro-wave spatial frequency (combines additively with [`Self::waves`]).
    pub wave_freq: f32,
    /// Optional finite-depth / Gerstner wave stack (`0..=4` active via `wave_count`).
    pub waves: [HdrWaterWave; 4],
    /// Where the zero of the scene lies in the capillary micro-waves, `[x, z]`. Follows the
    /// origin of the scene, see [`Self::shift_origin`].
    pub wave_origin: [f64; 2],
    /// Number of active entries in [`Self::waves`] (`0..=4`; combines additively with capillary micro-waves).
    pub wave_count: u32,
    /// Camera distance where analytic wave normals begin fading out against far-field TAA shimmer.
    pub wave_fade_start: f32,
    /// Camera distance where analytic wave normals reach zero (`<= wave_fade_start` disables fade).
    pub wave_fade_end: f32,
    /// Beer-Lambert extinction coefficients `(sigma_r, sigma_g, sigma_b)` per meter.
    pub absorption: [f32; 3],
    /// Water surface roughness (`0.0..1.0`).
    pub roughness: f32,
    /// Deep volume in-scatter albedo (modulated by actual scene light; stays dark at zero light).
    pub scatter: [f32; 3],
    /// Screen-space refraction UV offset scale.
    pub refraction_strength: f32,
    /// Screen-space reflection blend strength (`0` disables SSR).
    pub ssr_strength: f32,
    /// Maximum world distance for SSR ray march.
    pub ssr_distance: f32,
    /// Depth slab thickness tolerance for SSR hits.
    pub ssr_thickness: f32,
    /// Maximum DDA steps for SSR (`1..=64`).
    pub ssr_steps: u32,
    /// Viewport edge fade width for SSR hits (`0.06` default).
    pub ssr_edge_fade: f32,
    /// Normalized ray-distance fraction where SSR begins fading (`0.65` default).
    pub ssr_dist_fade_start: f32,
    /// Maximum surface roughness before SSR fades completely to zero (`0.85` default).
    pub ssr_max_roughness: f32,
    /// Off-screen / ceiling-bounce ambient reflection radiance fallback (default `[0; 3]`).
    pub ambient_reflect_rgb: [f32; 3],
    /// Upward-weighted indoor ceiling-bounce multiplier added to `ambient_reflect_rgb` when SSR misses (`0.0` = isotropic).
    pub ceiling_bounce: f32,
    /// Skip the full-resolution HDR snapshot copy and water draw when the basin AABB is outside the camera frustum.
    /// Checked automatically by `LightingPipeline::draw_water_hdr` (direct `encode` callers can test `basin_bounds()`).
    pub cull_frustum: bool,
    /// Shoreline depth fade distance in meters (`0` disables shoreline softening/meniscus).
    pub shore_fade_m: f32,
    /// Shoreline meniscus darkening factor when `shore_fade_m > 0` (`0.0..=1.0`).
    pub shore_meniscus_darken: f32,
    /// World-space `[origin_x, origin_z]` of a sliding `Ripples` patch (`ripple_spacing > 0`).
    pub ripple_origin: [f32; 2],
    /// Cell spacing in meters of the sliding `Ripples` patch (`<= 0.0` maps ripples across the full quad).
    pub ripple_spacing: f32,
    /// Edge fade width in cells around the sliding `Ripples` patch border.
    pub ripple_edge_fade_cells: f32,
    /// Multiplier applied to uploaded `R32Float` ripple heights.
    pub ripple_scale: f32,
    /// Normal slope strength for `R32Float` ripples.
    pub ripple_normal_strength: f32,
    /// Index of refraction (water ≈ `1.333`).
    pub ior: f32,
    /// Specular reflectance multiplier.
    pub specular_boost: f32,
    /// Optional extra spotlight for custom deferred flashlight projectors.
    pub extra_spot: HdrExtraSpot,
    /// Camera depth parameters `[near, far, is_ortho_flag]` for SSR & depth linearization.
    pub near_far_ortho: [f32; 3],
}

impl Default for HdrWaterConfig {
    fn default() -> Self {
        Self {
            origin: [-4., -4.],
            size: [8., 8.],
            water_y: 0.,
            time: 0.,
            wave_amp: 0.008,
            wave_freq: 2.6,
            waves: [HdrWaterWave::default(); 4],
            wave_origin: [0.; 2],
            wave_count: 0,
            wave_fade_start: 25.,
            wave_fade_end: 90.,
            absorption: [0.42, 0.28, 0.22],
            roughness: 0.04,
            scatter: [0.05, 0.07, 0.06],
            refraction_strength: 0.035,
            ssr_strength: 0.85,
            ssr_distance: 24.,
            ssr_thickness: 0.25,
            ssr_steps: 24,
            ssr_edge_fade: 0.06,
            ssr_dist_fade_start: 0.65,
            ssr_max_roughness: 0.85,
            ambient_reflect_rgb: [0., 0., 0.],
            ceiling_bounce: 0.,
            cull_frustum: true,
            shore_fade_m: 0.,
            shore_meniscus_darken: 0.15,
            ripple_origin: [0., 0.],
            ripple_spacing: 0.,
            ripple_edge_fade_cells: 4.,
            ripple_scale: 1.,
            ripple_normal_strength: 1.6,
            ior: 1.333,
            specular_boost: 1.,
            extra_spot: HdrExtraSpot::default(),
            near_far_ortho: [0.05, 100., 0.],
        }
    }
}

/// Directions of the capillary micro-waves and their frequencies relative to
/// [`HdrWaterConfig::wave_freq`], as `water_hdr.glsl` has them.
pub const CAPILLARY_WAVES: [([f64; 2], f64); 3] = [
    ([1., 0.37], 1.),
    ([-0.53, 0.85], 1.47),
    ([0.29, -0.96], 2.13),
];

impl HdrWaterConfig {
    /// Move the water by `by` together with its waves, ripples and extra spotlight: the same
    /// water in new coordinates. After `Scene::rebase_origin` that is the old origin less the
    /// new one.
    pub fn shift_origin(&mut self, by: glam::Vec3) {
        for corner in [&mut self.origin, &mut self.ripple_origin] {
            corner[0] += by.x;
            corner[1] += by.z;
        }
        self.water_y += by.y;
        let spot = glam::Vec3::from(self.extra_spot.position) + by;
        self.extra_spot.position = spot.to_array();
        let [x, _, z] = by.to_array().map(f64::from);
        self.wave_origin[0] -= x;
        self.wave_origin[1] -= z;
        for wave in &mut self.waves {
            let [dx, dz] = wave.direction.map(f64::from);
            let phase = f64::from(wave.phase) - f64::from(wave.k) * (x * dx + z * dz);
            wave.phase = phase.rem_euclid(std::f64::consts::TAU) as f32;
        }
    }

    /// Phases of the capillary micro-waves at the zero of the scene.
    pub fn capillary_phases(&self) -> [f32; 3] {
        let [x, z] = self.wave_origin;
        CAPILLARY_WAVES.map(|([dx, dz], scale)| {
            let phase = (x * dx + z * dz) * scale * f64::from(self.wave_freq);
            phase.rem_euclid(std::f64::consts::TAU) as f32
        })
    }

    /// Conservative world-space `[min, max]` AABB of the water surface (padded vertically for
    /// Gerstner wave and ripple displacement) suitable for frustum culling before HDR snapshot copy.
    #[inline]
    pub fn basin_bounds(&self) -> [glam::Vec3; 2] {
        let mut y_pad = self.wave_amp.abs() + self.ripple_scale.abs() * 0.1 + 0.05;
        let wc = (self.wave_count as usize).min(4);
        for w in &self.waves[..wc] {
            y_pad += w.amplitude.abs();
        }
        let min = glam::Vec3::new(
            self.origin[0].min(self.origin[0] + self.size[0]),
            self.water_y - y_pad,
            self.origin[1].min(self.origin[1] + self.size[1]),
        );
        let max = glam::Vec3::new(
            self.origin[0].max(self.origin[0] + self.size[0]),
            self.water_y + y_pad,
            self.origin[1].max(self.origin[1] + self.size[1]),
        );
        [min, max]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct WaterHdrUniform {
    pub origin_size: [f32; 4],
    pub height_params: [f32; 4],
    pub absorption: [f32; 4],
    pub scatter: [f32; 4],
    pub reflection: [f32; 4],
    pub ripple_params: [f32; 4],
    pub depth_params: [f32; 4],
    pub ripple_rect: [f32; 4],
    pub optical_knobs: [f32; 4],
    pub ambient_ssr: [f32; 4],
    pub wave_meta: [f32; 4],
    pub waves_a: [[f32; 4]; 4],
    pub waves_b: [[f32; 4]; 4],
    pub extra_spot_pos: [f32; 4],
    pub extra_spot_dir: [f32; 4],
    pub extra_spot_col: [f32; 4],
}

const _: () = assert!(size_of::<WaterHdrUniform>() == 352);

/// Cached per-camera snapshot texture & bind group slot (2-slot ring prevents dual-camera thrashing).
pub struct WaterCameraSlot {
    pub width: u32,
    pub height: u32,
    pub key: (u64, u64, u64),
    pub hdr_copy: w::Texture,
    pub hdr_copy_view: w::TextureView,
    pub bg: w::BindGroup,
}

/// Reusable linear-HDR indoor/outdoor water pass for `LightingPipeline` `effects` hooks.
pub struct HdrWaterPass {
    pub bgl: w::BindGroupLayout,
    pub pipeline: LazyRender,
    pub uniform: w::Buffer,
    pub sampler: w::Sampler,
    pub ripples_tex: w::Texture,
    pub ripples_view: w::TextureView,
    pub has_ripples: bool,
    pub ripples_gen: u64,
    pub slots: [Option<WaterCameraSlot>; 2],
    pub next_slot: usize,
}

impl HdrWaterPass {
    pub fn new(device: &w::Device, lit_bgl: &w::BindGroupLayout) -> Self {
        let bgl = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label: Some("vela-lighting water_hdr bgl"),
            entries: &[
                w::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: w::ShaderStages::VERTEX_FRAGMENT,
                    ty: w::BindingType::Buffer {
                        ty: w::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: w::BufferSize::new(size_of::<WaterHdrUniform>() as u64),
                    },
                    count: None,
                },
                w::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: w::ShaderStages::FRAGMENT,
                    ty: w::BindingType::Texture {
                        sample_type: w::TextureSampleType::Float { filterable: true },
                        view_dimension: w::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                w::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: w::ShaderStages::FRAGMENT,
                    ty: w::BindingType::Texture {
                        sample_type: w::TextureSampleType::Float { filterable: false },
                        view_dimension: w::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                w::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: w::ShaderStages::FRAGMENT,
                    ty: w::BindingType::Texture {
                        sample_type: w::TextureSampleType::Float { filterable: false },
                        view_dimension: w::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                w::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: w::ShaderStages::FRAGMENT,
                    ty: w::BindingType::Sampler(w::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting water_hdr layout"),
            bind_group_layouts: &[Some(lit_bgl), Some(&bgl)],
            immediate_size: 0,
        });
        // SAFETY: build-time validated GLSL 450 against `water_hdr_contract`.
        let module = unsafe {
            crate::gpu_layouts::create_trusted_shader_module(
                device,
                Some("vela-lighting water_hdr"),
                WATER_HDR_SHADER,
            )
        };
        let pipeline = LazyPipeline::slow(device, move |device| {
            device.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some("vela-lighting water_hdr pipeline"),
                layout: Some(&layout),
                vertex: w::VertexState {
                    module: &module,
                    entry_point: Some("water_hdr_vs"),
                    buffers: &[],
                    compilation_options: crate::gpu_layouts::FAST_PIPELINE_OPTIONS,
                },
                fragment: Some(w::FragmentState {
                    module: &module,
                    entry_point: Some("water_hdr_fs"),
                    targets: &[Some(w::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: None,
                        write_mask: w::ColorWrites::COLOR,
                    })],
                    compilation_options: crate::gpu_layouts::FAST_PIPELINE_OPTIONS,
                }),
                primitive: w::PrimitiveState {
                    topology: w::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(w::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(w::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: w::MultisampleState::default(),
                multiview_mask: None,
                cache: vela_shader::pipeline_cache!(device),
            })
        })
        .ahead();
        let uniform = device.create_buffer(&w::BufferDescriptor {
            label: Some("vela-lighting water_hdr uniform"),
            size: size_of::<WaterHdrUniform>() as u64,
            usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&w::SamplerDescriptor {
            label: Some("vela-lighting water_hdr sampler"),
            mag_filter: w::FilterMode::Linear,
            min_filter: w::FilterMode::Linear,
            mipmap_filter: w::MipmapFilterMode::Nearest,
            address_mode_u: w::AddressMode::ClampToEdge,
            address_mode_v: w::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let ripples_tex = Self::create_ripples_tex(device, 1, 1);
        let ripples_view = ripples_tex.create_view(&Default::default());
        Self {
            bgl,
            pipeline,
            uniform,
            sampler,
            ripples_tex,
            ripples_view,
            has_ripples: false,
            ripples_gen: 1,
            slots: [None, None],
            next_slot: 0,
        }
    }

    pub fn create_hdr_copy(device: &w::Device, w: u32, h: u32) -> w::Texture {
        device.create_texture(&w::TextureDescriptor {
            label: Some("vela-lighting water_hdr snapshot"),
            size: w::Extent3d {
                width: w.max(1),
                height: h.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: w::TextureUsages::COPY_DST | w::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
    }

    pub fn create_ripples_tex(device: &w::Device, w: u32, h: u32) -> w::Texture {
        device.create_texture(&w::TextureDescriptor {
            label: Some("vela-lighting water_hdr ripples"),
            size: w::Extent3d {
                width: w.max(1),
                height: h.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: w::TextureFormat::R32Float,
            usage: w::TextureUsages::COPY_DST | w::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
    }

    /// Share an external `R32Float` ripple heightfield texture view (e.g. uploaded once on a primary
    /// `HdrWaterPass` and shared into a secondary camera pass without duplicate uploads).
    pub fn set_shared_ripples(&mut self, view: w::TextureView, generation: u64) {
        self.ripples_view = view;
        self.has_ripples = true;
        self.ripples_gen = generation;
    }

    /// Upload a contiguous row-major `width * height` `f32` ripple elevation field
    /// (for example produced by `vela_water::Ripples::pack_interior`).
    pub fn upload_ripples(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        width: u32,
        height: u32,
        heights: &[f32],
    ) {
        let total = width as usize * height as usize;
        if width == 0 || height == 0 || heights.len() < total {
            return;
        }
        if self.ripples_tex.width() != width || self.ripples_tex.height() != height {
            self.ripples_tex = Self::create_ripples_tex(device, width, height);
            self.ripples_view = self.ripples_tex.create_view(&Default::default());
            self.ripples_gen = self.ripples_gen.wrapping_add(1);
        }
        queue.write_texture(
            w::TexelCopyTextureInfo {
                texture: &self.ripples_tex,
                mip_level: 0,
                origin: w::Origin3d::ZERO,
                aspect: w::TextureAspect::All,
            },
            bytemuck::cast_slice(&heights[..total]),
            w::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            w::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.has_ripples = true;
    }

    pub fn clear_ripples(&mut self) {
        self.has_ripples = false;
    }

    pub fn build_bind_group(
        &self,
        device: &w::Device,
        hdr_copy_view: &w::TextureView,
        depth_view: &w::TextureView,
    ) -> w::BindGroup {
        device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela-lighting water_hdr bg"),
            layout: &self.bgl,
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: w::BindingResource::TextureView(hdr_copy_view),
                },
                w::BindGroupEntry {
                    binding: 2,
                    resource: w::BindingResource::TextureView(depth_view),
                },
                w::BindGroupEntry {
                    binding: 3,
                    resource: w::BindingResource::TextureView(&self.ripples_view),
                },
                w::BindGroupEntry {
                    binding: 4,
                    resource: w::BindingResource::Sampler(&self.sampler),
                },
            ],
        })
    }

    /// Snapshot `screen.hdr_texture` into a cached per-camera slot and draw the water surface.
    /// Uses a 2-slot cache so rendering both a main camera and a PiP scope camera in the same
    /// frame performs zero texture reallocations and zero bind-group rebuilds.
    pub fn encode(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
        lit_bg: &w::BindGroup,
        screen: &ScreenTargets,
        config: HdrWaterConfig,
    ) {
        let w = screen.hdr_texture.width().max(1);
        let h = screen.hdr_texture.height().max(1);
        let key = (screen.generation, screen.hdr_generation, self.ripples_gen);

        let slot_idx = if let Some(idx) = self.slots.iter().position(|s| {
            s.as_ref()
                .is_some_and(|slot| slot.key == key && slot.width == w && slot.height == h)
        }) {
            idx
        } else if let Some(idx) = self.slots.iter().position(Option::is_none) {
            let hdr_copy = Self::create_hdr_copy(device, w, h);
            let hdr_copy_view = hdr_copy.create_view(&Default::default());
            let bg = self.build_bind_group(device, &hdr_copy_view, &screen.depth_view);
            self.slots[idx] = Some(WaterCameraSlot {
                width: w,
                height: h,
                key,
                hdr_copy,
                hdr_copy_view,
                bg,
            });
            idx
        } else {
            let idx = self.next_slot;
            self.next_slot = (self.next_slot + 1) & 1;
            let same_size = self.slots[idx]
                .as_ref()
                .is_some_and(|slot| slot.width == w && slot.height == h);
            if same_size {
                if let Some(mut slot) = self.slots[idx].take() {
                    slot.bg =
                        self.build_bind_group(device, &slot.hdr_copy_view, &screen.depth_view);
                    slot.key = key;
                    self.slots[idx] = Some(slot);
                }
            } else {
                if let Some(old) = &self.slots[idx] {
                    screen.retired.retire_after_next(&old.hdr_copy);
                }
                let hdr_copy = Self::create_hdr_copy(device, w, h);
                let hdr_copy_view = hdr_copy.create_view(&Default::default());
                let bg = self.build_bind_group(device, &hdr_copy_view, &screen.depth_view);
                self.slots[idx] = Some(WaterCameraSlot {
                    width: w,
                    height: h,
                    key,
                    hdr_copy,
                    hdr_copy_view,
                    bg,
                });
            }
            idx
        };

        let Some(slot) = self.slots[slot_idx].as_ref() else {
            return;
        };

        let mut waves_a = [[0.0f32; 4]; 4];
        let mut waves_b = [[0.0f32; 4]; 4];
        let wcount = config.wave_count.min(4) as usize;
        for i in 0..wcount {
            let wave = config.waves[i];
            waves_a[i] = [wave.direction[0], wave.direction[1], wave.k, wave.amplitude];
            waves_b[i] = [wave.omega, wave.phase, 0.0, 0.0];
        }
        for (wave, phase) in waves_b.iter_mut().zip(config.capillary_phases()) {
            wave[2] = phase;
        }
        let [spot_pos, spot_dir, spot_col] = config.extra_spot.pack();
        let u = WaterHdrUniform {
            origin_size: [
                config.origin[0],
                config.origin[1],
                config.size[0],
                config.size[1],
            ],
            height_params: [
                config.water_y,
                config.time,
                config.wave_amp,
                config.wave_freq,
            ],
            absorption: [
                config.absorption[0],
                config.absorption[1],
                config.absorption[2],
                config.roughness,
            ],
            scatter: [
                config.scatter[0],
                config.scatter[1],
                config.scatter[2],
                config.refraction_strength,
            ],
            reflection: [
                config.ssr_strength,
                config.ssr_distance,
                config.ssr_thickness,
                config.ssr_steps.clamp(1, 64) as f32,
            ],
            ripple_params: [
                config.ripple_scale,
                config.ripple_normal_strength,
                if self.has_ripples { 1. } else { 0. },
                config.ior,
            ],
            depth_params: [
                config.near_far_ortho[0],
                config.near_far_ortho[1],
                config.near_far_ortho[2],
                config.specular_boost,
            ],
            ripple_rect: [
                config.ripple_origin[0],
                config.ripple_origin[1],
                config.ripple_spacing,
                config.ripple_edge_fade_cells,
            ],
            optical_knobs: [
                config.shore_fade_m,
                config.shore_meniscus_darken,
                config.ssr_edge_fade,
                config.ssr_dist_fade_start,
            ],
            ambient_ssr: [
                config.ambient_reflect_rgb[0],
                config.ambient_reflect_rgb[1],
                config.ambient_reflect_rgb[2],
                config.ssr_max_roughness,
            ],
            wave_meta: [
                wcount as f32,
                config.wave_fade_start,
                config.wave_fade_end,
                config.ceiling_bounce.max(0.0),
            ],
            waves_a,
            waves_b,
            extra_spot_pos: spot_pos,
            extra_spot_dir: spot_dir,
            extra_spot_col: spot_col,
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));

        encoder.copy_texture_to_texture(
            w::TexelCopyTextureInfo {
                texture: &screen.hdr_texture,
                mip_level: 0,
                origin: w::Origin3d::ZERO,
                aspect: w::TextureAspect::All,
            },
            w::TexelCopyTextureInfo {
                texture: &slot.hdr_copy,
                mip_level: 0,
                origin: w::Origin3d::ZERO,
                aspect: w::TextureAspect::All,
            },
            w::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );

        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("vela-lighting water_hdr"),
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &screen.hdr_view,
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load: w::LoadOp::Load,
                    store: w::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                view: &screen.depth_view,
                depth_ops: None,
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, lit_bg, &[]);
        pass.set_bind_group(1, &slot.bg, &[]);
        pass.draw(0..6, 0..1);
    }
}
