//! GPU uniform buffers, packed Local Fog Volume structs, and bind-group layout builders
//! for Vela's five volumetric & fog implementations.

use crate::simd_fog_cull::ExtractedFogVolume;
use crate::volumetric::{FogSettings, FroxelFogConfig, GodRayConfig, PrecomputedPhase};
use glam::{Mat4, Vec3, Vec4};
use wgpu as w;

/// Shared 256-byte std140 medium parameters for `forward_lit.glsl`, `god_rays.glsl`
/// and `froxel_scatter.glsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuFogUniform {
    /// `(density, height, falloff, collapsed_cam_density)` for layer 0.
    pub layer0: [f32; 4],
    /// `(density, height, falloff, collapsed_cam_density)` for layer 1.
    pub layer1: [f32; 4],
    /// `(albedo.rgb, curve_mode as f32)` for layer 0.
    pub layer0_albedo: [f32; 4],
    /// `(albedo.rgb, sky_dissolve)` for layer 1.
    pub layer1_albedo: [f32; 4],
    /// `(inscatter_color.rgb, min_transmittance = 1 - max_opacity)`.
    pub inscatter_params: [f32; 4],
    /// `(start_distance, cutoff_distance, sky_max_distance, sun_inscatter_start)`.
    pub distance_params: [f32; 4],
    /// `(sun_inscatter_intensity, g1, g2, alpha)`.
    pub sun_phase_a: [f32; 4],
    /// `(weight, norm_draine, froxel_max_distance, god_ray_max_distance)`.
    pub sun_phase_b: [f32; 4],
    /// `(clear_linear.rgb, max_observer_height)`.
    pub clear_and_observer: [f32; 4],
    /// `(B, O, S, inv_slices)` matching [`crate::volumetric::compute_froxel_z_params`].
    pub froxel_z_params: [f32; 4],
    /// `(uv_max_x, uv_max_y, inv_alloc_x, inv_alloc_y)` for clamped froxel filtering.
    pub froxel_uv_clamp: [f32; 4],
    /// `(nx, ny, nz, tile_shift)`.
    pub froxel_dims: [u32; 4],
    /// `(tiles_x, tiles_y, lfv_tile_shift, lfv_count)`.
    pub lfv_dims: [u32; 4],
    /// `(active_vol_mask, phase_mode, tricubic_flag, frame_index)`.
    pub vol_flags: [u32; 4],
    /// `(god_ray_intensity, depth_sigma, half_w, half_h)`.
    pub god_ray_params: [f32; 4],
    /// `(camera_near, camera_far, is_ortho_f32, standalone_shaft_extinction)` for JBU.
    pub camera_depth: [f32; 4],
}

const _: () = assert!(size_of::<GpuFogUniform>() == 256);

/// 112-byte (`7 * vec4`) std430 Local Fog Volume payload with lossless float/uint fields.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuFogVolume {
    pub inv_row_x: [f32; 4],
    pub inv_row_y: [f32; 4],
    pub inv_row_z: [f32; 4],
    pub density_params: [f32; 4],
    pub albedo_phase: [f32; 4],
    pub emissive_scale: [f32; 4],
    /// `(shape_u32, voxelize_u32, start_distance_bits, 0)`.
    pub meta: [u32; 4],
}

const _: () = assert!(size_of::<GpuFogVolume>() == 112);

impl GpuFogVolume {
    pub fn from_extracted(ext: &ExtractedFogVolume) -> Self {
        let m = ext.inv_world.matrix3;
        let t = ext.inv_world.translation;
        Self {
            inv_row_x: [m.x_axis.x, m.y_axis.x, m.z_axis.x, t.x],
            inv_row_y: [m.x_axis.y, m.y_axis.y, m.z_axis.y, t.y],
            inv_row_z: [m.x_axis.z, m.y_axis.z, m.z_axis.z, t.z],
            density_params: [
                ext.volume.radial_density.max(0.0),
                ext.volume.height_density.max(0.0),
                ext.volume.height_falloff.max(0.0),
                ext.volume.height_offset,
            ],
            albedo_phase: [
                ext.volume.albedo.x,
                ext.volume.albedo.y,
                ext.volume.albedo.z,
                ext.volume.phase_g.clamp(-0.95, 0.95),
            ],
            emissive_scale: [
                ext.volume.emissive.x,
                ext.volume.emissive.y,
                ext.volume.emissive.z,
                ext.uniform_scale.max(1e-4),
            ],
            meta: [
                ext.volume.shape as u32,
                u32::from(ext.volume.voxelize_into_froxels),
                ext.volume.start_distance.max(0.0).to_bits(),
                0,
            ],
        }
    }
}

/// 768-byte std140 uniform for `god_rays.glsl` (half-res pre-split CSM + bounded local light shafts).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuGodRayUniform {
    pub inv_clip_rel: [[f32; 4]; 4],
    pub cascade_vp: [[[f32; 4]; 4]; 4],
    pub movable_vp: [[[f32; 4]; 4]; 4],
    pub cascade_end: [f32; 4],
    pub view_z_row: [f32; 4],
    pub eye_and_max: [f32; 4],
    pub sun_dir_g: [f32; 4],
    pub sun_rad_ext: [f32; 4],
    pub half_viewport: [f32; 4],
    /// XYZ: light grid depth transform. W: solar angular radius in radians.
    pub light_z_params: [f32; 4],
    pub light_grid_dims: [u32; 4],
    pub counts_and_flags: [u32; 4],
    pub phase_a: [f32; 4],
    pub phase_b: [f32; 4],
    pub camera_depth: [f32; 4],
}

const _: () = assert!(size_of::<GpuGodRayUniform>() == 768);

/// 976-byte std140 uniform for `froxel_scatter.glsl` and `froxel_integrate.glsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuFroxelUniform {
    pub inv_clip_rel: [[f32; 4]; 4],
    pub prev_clip_rel: [[f32; 4]; 4],
    pub cascade_vp: [[[f32; 4]; 4]; 4],
    pub movable_vp: [[[f32; 4]; 4]; 4],
    pub cascade_end: [f32; 4],
    pub view_z_row: [f32; 4],
    pub eye_and_near: [f32; 4],
    pub sun_dir_max: [f32; 4],
    pub sun_rad_hist: [f32; 4],
    pub sky_ambient: [f32; 4],
    pub ground_ambient: [f32; 4],
    pub froxel_z_params: [f32; 4],
    pub light_z_params: [f32; 4],
    /// `(viewport width, viewport height, temporal z jitter, octave attenuation)`.
    pub jitter_and_ms: [f32; 4],
    pub ms_params: [f32; 4],
    pub layer0: [f32; 4],
    pub layer1: [f32; 4],
    pub inscatter_and_sun: [f32; 4],
    pub phase_a: [f32; 4],
    pub phase_b: [f32; 4],
    pub froxel_dims: [u32; 4],
    pub light_grid_dims: [u32; 4],
    pub lfv_dims: [u32; 4],
    pub flags: [u32; 4],
    pub camera_depth: [f32; 4],
}

const _: () = assert!(size_of::<GpuFroxelUniform>() == 976);

/// Bundled parameters for building [`GpuFogUniform`] without exceeding Clippy's 7-arg limit.
pub struct FogUniformInput {
    pub fog: FogSettings,
    pub god_rays: GodRayConfig,
    pub froxel: FroxelFogConfig,
    pub eye_y: f32,
    pub clear_linear: Vec3,
    pub viewport: [u32; 2],
    pub froxel_dims: [u32; 4],
    pub froxel_alloc: [u32; 2],
    pub lfv_dims: [u32; 4],
    pub active_vol_mask: u32,
    pub frame_index: u32,
    pub camera_near: f32,
    pub camera_far: f32,
    pub orthographic: bool,
}

impl GpuFogUniform {
    pub fn build(inp: &FogUniformInput) -> Self {
        let (collapsed, max_obs_y) = inp.fog.collapsed_origin_densities(inp.eye_y);
        let phase = PrecomputedPhase::from_model(inp.fog.phase);
        let z_params = inp.froxel.z_params();
        let alloc_x = inp.froxel_alloc[0].max(1) as f32;
        let alloc_y = inp.froxel_alloc[1].max(1) as f32;
        let view_x = inp.froxel_dims[0].max(1) as f32;
        let view_y = inp.froxel_dims[1].max(1) as f32;
        let uv_max_x = ((view_x - 0.5) / alloc_x).clamp(0.0, 1.0);
        let uv_max_y = ((view_y - 0.5) / alloc_y).clamp(0.0, 1.0);
        // Match the actual depth mip and shaft texture, including odd window sizes.
        let [half_w, half_h] = crate::gpu_pyramid::halved(inp.viewport).map(|n| n as f32);

        Self {
            layer0: [
                inp.fog.layers[0].density.max(0.0),
                inp.fog.layers[0].height,
                inp.fog.layers[0].falloff.max(0.0),
                collapsed[0],
            ],
            layer1: [
                inp.fog.layers[1].density.max(0.0),
                inp.fog.layers[1].height,
                inp.fog.layers[1].falloff.max(0.0),
                collapsed[1],
            ],
            layer0_albedo: [
                inp.fog.layers[0].albedo.x,
                inp.fog.layers[0].albedo.y,
                inp.fog.layers[0].albedo.z,
                (inp.fog.curve as u32) as f32,
            ],
            layer1_albedo: [
                inp.fog.layers[1].albedo.x,
                inp.fog.layers[1].albedo.y,
                inp.fog.layers[1].albedo.z,
                inp.fog.sky_dissolve.clamp(0.0, 1.0),
            ],
            inscatter_params: [
                inp.fog.inscatter_color.x,
                inp.fog.inscatter_color.y,
                inp.fog.inscatter_color.z,
                1.0 - inp.fog.max_opacity.clamp(0.0, 1.0),
            ],
            distance_params: [
                inp.fog.start_distance.max(0.0),
                inp.fog.cutoff_distance.max(0.0),
                inp.fog.sky_max_distance.max(1.0),
                inp.fog.sun_inscatter_start.max(0.0),
            ],
            sun_phase_a: [
                inp.fog.sun_inscatter_intensity.max(0.0),
                phase.g1,
                phase.g2,
                phase.alpha,
            ],
            sun_phase_b: [
                phase.weight,
                phase.norm_draine,
                inp.froxel.max_distance.max(1.0),
                inp.god_rays.max_distance.max(1.0),
            ],
            clear_and_observer: [
                inp.clear_linear.x,
                inp.clear_linear.y,
                inp.clear_linear.z,
                max_obs_y,
            ],
            froxel_z_params: z_params.to_array(),
            froxel_uv_clamp: [uv_max_x, uv_max_y, 1.0 / alloc_x, 1.0 / alloc_y],
            froxel_dims: inp.froxel_dims,
            lfv_dims: inp.lfv_dims,
            vol_flags: [
                inp.active_vol_mask,
                phase.mode,
                u32::from(inp.froxel.tricubic_upsample),
                inp.frame_index,
            ],
            god_ray_params: [
                inp.god_rays.intensity.max(0.0),
                inp.god_rays.depth_sigma.max(1e-4),
                half_w,
                half_h,
            ],
            camera_depth: [
                inp.camera_near.max(1e-4),
                inp.camera_far.max(inp.camera_near + 1.0),
                if inp.orthographic { 1.0 } else { 0.0 },
                inp.god_rays.extinction.max(0.0),
            ],
        }
    }
}

/// Bind-group layout for `god_rays.glsl` (`god_rays_cs`).
pub fn create_god_rays_bgl(device: &w::Device) -> w::BindGroupLayout {
    let cs = w::ShaderStages::COMPUTE;
    device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
        label: Some("vela-lighting god rays bgl"),
        entries: &[
            uniform_entry(0, cs),
            depth_array_entry(1, cs),
            depth_array_entry(2, cs),
            cmp_sampler_entry(3, cs),
            tex2d_entry(4, cs, false),
            storage_ro_entry(5, cs),
            storage_ro_entry(6, cs),
            storage_ro_entry(7, cs),
            storage_tex2d_entry(8, cs, w::TextureFormat::Rgba16Float),
            #[cfg(feature = "local-shadows")]
            depth_array_entry(9, cs),
            #[cfg(feature = "local-shadows")]
            uniform_entry(10, cs),
            uniform_entry(13, cs),
        ],
    })
}

/// Bind-group layout for `froxel_scatter.glsl` (`froxel_scatter_cs`).
pub fn create_froxel_scatter_bgl(device: &w::Device) -> w::BindGroupLayout {
    let cs = w::ShaderStages::COMPUTE;
    device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
        label: Some("vela-lighting froxel scatter bgl"),
        entries: &[
            uniform_entry(0, cs),
            depth_array_entry(1, cs),
            depth_array_entry(2, cs),
            cmp_sampler_entry(3, cs),
            tex2d_entry(4, cs, false),
            #[cfg(feature = "local-shadows")]
            depth_array_entry(5, cs),
            #[cfg(feature = "local-shadows")]
            uniform_entry(6, cs),
            storage_ro_entry(7, cs),
            storage_ro_entry(8, cs),
            storage_ro_entry(9, cs),
            storage_ro_entry(10, cs),
            storage_ro_entry(11, cs),
            storage_tex3d_entry(12, cs, w::TextureFormat::Rgba16Float),
            uniform_entry(13, cs),
        ],
    })
}

/// Bind-group layout for `froxel_integrate.glsl` (`froxel_integrate_cs` — separate to prevent
/// `TEXTURE_BINDING` / `STORAGE_BINDING` usage aliasing in `wgpu`).
pub fn create_froxel_integrate_bgl(device: &w::Device) -> w::BindGroupLayout {
    let cs = w::ShaderStages::COMPUTE;
    device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
        label: Some("vela-lighting froxel integrate bgl"),
        entries: &[
            uniform_entry(0, cs),
            tex3d_entry(1, cs, false),
            storage_tex3d_entry(2, cs, w::TextureFormat::Rgba16Float),
            tex3d_entry(3, cs, true),
            sampler_entry(4, cs),
            storage_tex3d_entry(5, cs, w::TextureFormat::Rgba16Float),
        ],
    })
}

#[inline]
pub fn uniform_entry(binding: u32, visibility: w::ShaderStages) -> w::BindGroupLayoutEntry {
    w::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: w::BindingType::Buffer {
            ty: w::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[inline]
pub fn storage_ro_entry(binding: u32, visibility: w::ShaderStages) -> w::BindGroupLayoutEntry {
    w::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: w::BindingType::Buffer {
            ty: w::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[inline]
pub fn depth_array_entry(binding: u32, visibility: w::ShaderStages) -> w::BindGroupLayoutEntry {
    w::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: w::BindingType::Texture {
            sample_type: w::TextureSampleType::Depth,
            view_dimension: w::TextureViewDimension::D2Array,
            multisampled: false,
        },
        count: None,
    }
}

#[inline]
pub fn tex2d_entry(
    binding: u32,
    visibility: w::ShaderStages,
    filterable: bool,
) -> w::BindGroupLayoutEntry {
    w::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: w::BindingType::Texture {
            sample_type: w::TextureSampleType::Float { filterable },
            view_dimension: w::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

#[inline]
pub fn tex3d_entry(
    binding: u32,
    visibility: w::ShaderStages,
    filterable: bool,
) -> w::BindGroupLayoutEntry {
    w::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: w::BindingType::Texture {
            sample_type: w::TextureSampleType::Float { filterable },
            view_dimension: w::TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    }
}

#[inline]
pub fn storage_tex2d_entry(
    binding: u32,
    visibility: w::ShaderStages,
    format: w::TextureFormat,
) -> w::BindGroupLayoutEntry {
    w::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: w::BindingType::StorageTexture {
            access: w::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: w::TextureViewDimension::D2,
        },
        count: None,
    }
}

#[inline]
pub fn storage_tex3d_entry(
    binding: u32,
    visibility: w::ShaderStages,
    format: w::TextureFormat,
) -> w::BindGroupLayoutEntry {
    w::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: w::BindingType::StorageTexture {
            access: w::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: w::TextureViewDimension::D3,
        },
        count: None,
    }
}

#[inline]
pub fn sampler_entry(binding: u32, visibility: w::ShaderStages) -> w::BindGroupLayoutEntry {
    w::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: w::BindingType::Sampler(w::SamplerBindingType::Filtering),
        count: None,
    }
}

#[inline]
pub fn cmp_sampler_entry(binding: u32, visibility: w::ShaderStages) -> w::BindGroupLayoutEntry {
    w::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: w::BindingType::Sampler(w::SamplerBindingType::Comparison),
        count: None,
    }
}

/// Compute `prev_clip_rel` centered at current `eye` for jitter-free temporal reprojection in
/// large worlds: `prev_proj * prev_view_rel_shifted` where `p_rel = p_world - eye`.
#[inline]
pub fn compute_prev_clip_rel(prev_clip: Mat4, current_eye: Vec3) -> [[f32; 4]; 4] {
    let shift = Mat4::from_translation(current_eye);
    (prev_clip * shift).to_cols_array_2d()
}

/// Halton low-discrepancy sequence value in `[0, 1)` for base `base` (`2, 3, 5`).
#[inline]
pub fn halton(mut index: u32, base: u32) -> f32 {
    let mut f = 1.0f32;
    let mut r = 0.0f32;
    let inv_b = 1.0 / (base.max(2) as f32);
    while index > 0 {
        f *= inv_b;
        r += f * (index % base) as f32;
        index /= base;
    }
    r
}

/// Compute 3D Halton temporal jitter `(hx, hy, hz)` for frame `frame_index`.
#[inline]
pub fn froxel_jitter(frame_index: u32) -> Vec4 {
    let idx = (frame_index & 1023) + 1;
    Vec4::new(halton(idx, 2), halton(idx, 3), halton(idx, 5), 0.0)
}
