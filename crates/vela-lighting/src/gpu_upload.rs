//! Per-frame uniform and light-buffer uploads for [`crate::gpu::LitRenderer`].

#[cfg(feature = "clustered-lights")]
use crate::STAGE_CLUSTERED_LIGHTS;
#[cfg(feature = "csm")]
use crate::STAGE_CSM;
#[cfg(feature = "shadow-cache")]
use crate::STAGE_SHADOW_CACHE;
#[cfg(feature = "contact-shadows")]
use crate::gpu_layouts::ContactUniform;
#[cfg(feature = "clustered-lights")]
use crate::gpu_layouts::GridUniform;
#[cfg(feature = "gtao")]
use crate::gpu_layouts::GtaoUniform;
#[cfg(feature = "csm")]
use crate::gpu_layouts::ShadowViewUniform;
#[cfg(feature = "hdr")]
use crate::gpu_layouts::{PrepassUniform, ResolveUniform};
use crate::{
    LightingSettings, STAGE_BENT_NORMAL, STAGE_CONTACT_SHADOWS, STAGE_GTAO, STAGE_HDR,
    gpu::LitRenderer,
    gpu_layouts::{FrameInputs, LitFrameUniform},
};
use glam::{Mat4, Vec3};
use wgpu as w;

/// Compute `(proj * view_rel).inverse()` in `f64` where `view_rel * (p - eye, 1) == view * (p, 1)`.
pub fn inv_clip_rel_f64(proj: Mat4, view: Mat4, eye: Vec3) -> Mat4 {
    let p = proj.to_cols_array().map(f64::from);
    let mut v = view.to_cols_array().map(f64::from);
    let (ex, ey, ez) = (f64::from(eye.x), f64::from(eye.y), f64::from(eye.z));
    for r in 0..4 {
        v[12 + r] += v[r] * ex + v[4 + r] * ey + v[8 + r] * ez;
    }
    let mut m = [0.0_f64; 16];
    for c in 0..4 {
        for r in 0..4 {
            m[c * 4 + r] = p[r] * v[c * 4]
                + p[4 + r] * v[c * 4 + 1]
                + p[8 + r] * v[c * 4 + 2]
                + p[12 + r] * v[c * 4 + 3];
        }
    }
    // Gauss-Jordan 4x4 inversion in f64 with partial pivoting (runs once per frame).
    let mut aug = [[0.0_f64; 8]; 4];
    for r in 0..4 {
        for c in 0..4 {
            aug[r][c] = m[c * 4 + r];
        }
        aug[r][4 + r] = 1.0;
    }
    for col in 0..4 {
        let mut pivot = col;
        let mut best = aug[col][col].abs();
        for (r, row) in aug.iter().enumerate().skip(col + 1) {
            let val = row[col].abs();
            if val > best {
                best = val;
                pivot = r;
            }
        }
        if best <= 1e-30 {
            return Mat4::IDENTITY;
        }
        if pivot != col {
            aug.swap(col, pivot);
        }
        let inv_p = 1.0 / aug[col][col];
        for entry in aug[col].iter_mut().skip(col) {
            *entry *= inv_p;
        }
        for r in 0..4 {
            if r != col {
                let f = aug[r][col];
                if f != 0.0 {
                    for j in col..8 {
                        aug[r][j] -= f * aug[col][j];
                    }
                }
            }
        }
    }
    let mut out = [0.0_f32; 16];
    for c in 0..4 {
        for r in 0..4 {
            out[c * 4 + r] = aug[r][4 + c] as f32;
        }
    }
    Mat4::from_cols_array(&out)
}

impl LitRenderer {
    /// Upload all per-frame uniforms and local light buffers to the GPU queue.
    pub fn upload_frame(&mut self, queue: &w::Queue, inputs: &FrameInputs<'_>) {
        self.ensure_targets(inputs);
        self.frame_index = self.frame_index.wrapping_add(1);
        #[cfg(any(feature = "gtao", feature = "contact-shadows"))]
        let phase = if self.temporal_jitter {
            self.frame_index & 7
        } else {
            0
        };

        let s = &inputs.settings;
        #[cfg(feature = "hdr")]
        let hdr_cfg_on = s.hdr.enabled;
        #[cfg(not(feature = "hdr"))]
        let hdr_cfg_on = false;
        self.render_method = s.render_method;
        self.render_config = s.render_config;
        let hdr_on = cfg!(feature = "hdr")
            && hdr_cfg_on
            && s.stage_enabled(STAGE_HDR)
            && s.render_method.uses_hdr_pipeline();
        let mut mask = s.stages & LightingSettings::compiled_stage_mask();
        if !hdr_on {
            // The forward fallback doesn't encode depth-based volume passes
            // or resolve the sky. Never composite textures from the last HDR frame.
            mask &= !(STAGE_HDR
                | STAGE_GTAO
                | STAGE_BENT_NORMAL
                | STAGE_CONTACT_SHADOWS
                | crate::STAGE_VOLUMETRICS);
        }
        #[cfg(feature = "render-forward-plus")]
        if s.render_method == crate::RenderMethod::ForwardPlus {
            // Depth-only Z-prepass writes no visibility/normal G-buffer for screen-space
            // GTAO or contact shadows. Clear their stage bits so `forward_lit.glsl` skips
            // sampling them (avoiding stale buffers and out-of-bounds `texelFetch` on 1x1
            // fallback views). Also invalidate any prior Hi-Z pyramid when two-phase late
            // culling cannot run (4x MSAA or disabled depth prepass).
            mask &= !(STAGE_GTAO | STAGE_BENT_NORMAL | STAGE_CONTACT_SHADOWS);
            let fp = s.render_config.forward_plus;
            if (fp.msaa_samples >= 4 || !fp.depth_prepass)
                && let Some(occ) = &mut self.occlusion
            {
                occ.pyramid.valid = false;
            }
        }
        #[cfg(any(feature = "csm", feature = "contact-shadows"))]
        let sun_active = inputs.sun.radiance.max_element() > 1e-6;
        #[cfg(feature = "csm")]
        let sun_debug = matches!(
            s.debug_view,
            crate::DebugView::Cascades | crate::DebugView::CacheStatus
        );
        #[cfg(feature = "csm")]
        if inputs.cascades.is_none() || (!sun_active && !sun_debug) {
            mask &= !STAGE_CSM;
        }
        #[cfg(feature = "shadow-cache")]
        if !s.cache.enabled || (mask & STAGE_CSM) == 0 {
            mask &= !STAGE_SHADOW_CACHE;
        }
        #[cfg(feature = "gtao")]
        if !s.gtao.enabled {
            mask &= !(STAGE_GTAO | STAGE_BENT_NORMAL);
        } else if !s.gtao.bent_normals {
            mask &= !STAGE_BENT_NORMAL;
        }
        #[cfg(feature = "contact-shadows")]
        if !s.contact.enabled || (!sun_active && s.debug_view != crate::DebugView::ContactShadows) {
            mask &= !STAGE_CONTACT_SHADOWS;
        }
        #[cfg(feature = "clustered-lights")]
        if !s.light_grid.enabled || inputs.local_lights.is_empty() {
            mask &= !STAGE_CLUSTERED_LIGHTS;
        }
        self.active_stages = mask;

        #[cfg(feature = "hdr")]
        let exposure = (s.exposure * s.hdr.exposure).max(0.01);
        #[cfg(not(feature = "hdr"))]
        let exposure = s.exposure.max(0.01);

        let cam = &inputs.camera;
        let view_mat = Mat4::from(cam.view);
        let clip = cam.projection * view_mat;
        let inv_clip_rel = inv_clip_rel_f64(cam.projection, view_mat, cam.eye);
        #[cfg(feature = "hdr")]
        {
            self.vis_resolve.last_exposure = exposure;
            self.vis_resolve.linear_output = hdr_on && s.hdr.linear_output;
            self.vis_resolve.edge_aa = hdr_on
                && !s.hdr.linear_output
                && s.hdr.edge_aa
                && s.debug_view == crate::DebugView::Lit;
        }
        let inv_fx = 1.0 / cam.projection.x_axis.x.abs().max(1e-6);
        let inv_fy = 1.0 / cam.projection.y_axis.y.abs().max(1e-6);
        let _ = inv_fy;
        let sun_dir = inputs.sun.direction.try_normalize().unwrap_or(Vec3::Y);
        let w = inputs.width.max(1) as f32;
        let h = inputs.height.max(1) as f32;
        // Preserve the projection-kind test (w > 0) while passing separate X/Y
        // display-grid texture footprint scales without enlarging the frame ABI.
        let scale_x = inputs.texture_gradient_scale[0].clamp(0.125, 1.0);
        let scale_y = inputs.texture_gradient_scale[1].clamp(0.125, 1.0);
        let parallel_vec = if cam.orthographic {
            (-cam.forward).extend(scale_x).to_array()
        } else {
            [0., 0., 0., -scale_x]
        };

        let lit = LitFrameUniform {
            #[cfg(feature = "sunset-clouds")]
            sunset: s
                .fog
                .sunset
                .map_or([0.; 4], crate::SunsetClouds::parameters),
            #[cfg(feature = "mip-blur")]
            mip_blur: s
                .hdr
                .mip_blur
                .filter(|_| self.vis_resolve.mips.is_some() && !self.vis_resolve.linear_output)
                .map_or([0., 0., 0., 1.], crate::MipBlur::parameters),
            #[cfg(feature = "transmission-shadows")]
            shadows: self.optical_shadows,
            #[cfg(feature = "ssr")]
            ssr: [
                s.ssr.distance,
                s.ssr.thickness,
                s.ssr.max_roughness.min(1.),
                if hdr_on && mask & crate::STAGE_SSR != 0 && s.debug_view == crate::DebugView::Lit {
                    s.ssr.strength.clamp(0., 1.)
                } else {
                    0.
                },
            ],
            #[cfg(feature = "ssr")]
            ssr_range: [cam.near, cam.far, s.ssr.steps.clamp(1, 64) as f32, 0.],
            environment: [
                s.fog_density,
                s.surface_grain,
                s.fog.sky_fade_start,
                s.fog.sun_angular_radius,
            ],
            clip: clip.to_cols_array_2d(),
            inv_clip_rel: inv_clip_rel.to_cols_array_2d(),
            cascade_vp: [Mat4::IDENTITY.to_cols_array_2d(); 4],
            movable_vp: [Mat4::IDENTITY.to_cols_array_2d(); 4],
            movable_texel: [0.01; 4],
            movable_depth_bias: [0.0001; 4],
            cascade_end: [f32::MAX; 4],
            cascade_fade_plane: [f32::MAX; 4],
            cascade_fade_inv: [0.0; 4],
            cascade_texel: [0.01; 4],
            cascade_depth_bias: [0.0001; 4],
            view_z_row: (-view_mat.row(2)).to_array(),
            eye: cam.eye.extend(exposure).to_array(),
            parallel: parallel_vec,
            sun: sun_dir
                .extend(inputs.sun.angular_radius(s.fog.sun_angular_radius))
                .to_array(),
            radiance: inputs
                .sun
                .radiance
                .extend(1.0 / self.shadow_targets.size.max(1) as f32)
                .to_array(),
            sky: inputs.sun.sky.extend(0.003).to_array(),
            ground: inputs.sun.ground.extend(1.25).to_array(),
            shadow_tuning: [0.0, 0.0, inv_fx, self.shadow_targets.size.max(1) as f32],
            viewport: [w, h, 1.0 / w, 1.0 / h],
            z_params: [1.0, 1.0, 4.0, scale_y],
            grid_dims: [0, 0, 1, 5],
            flags: [
                mask,
                0,
                s.debug_view.as_u32(),
                u32::from(inputs.cache_hit_mask) | (u32::from(inputs.movable_cascade_mask) << 8),
            ],
        };
        #[cfg(any(feature = "hdr", feature = "csm", feature = "clustered-lights"))]
        let mut lit = lit;
        // Upper flags.w bits are resolve options, not part of the stage mask.
        #[cfg(feature = "hdr")]
        {
            #[cfg(feature = "mip-blur")]
            let distance_blur = self.vis_resolve.mips.is_some() && !self.vis_resolve.linear_output;
            #[cfg(not(feature = "mip-blur"))]
            let distance_blur = false;
            #[cfg(feature = "clustered-lights")]
            let n_lights = inputs.local_lights.len() as u32;
            #[cfg(not(feature = "clustered-lights"))]
            let n_lights = 0u32;
            #[cfg(feature = "render-hybrid")]
            let method_hdr = if s.render_method == crate::RenderMethod::Hybrid {
                let uses = crate::gpu_hybrid::hybrid_uses_compute_resolve(
                    s,
                    inputs.width,
                    inputs.height,
                    n_lights,
                    self.discrete_gpu,
                );
                self.hybrid_compute_resolve = uses;
                uses
            } else {
                self.hybrid_compute_resolve = false;
                s.render_method.needs_hdr_scratch()
            };
            #[cfg(not(feature = "render-hybrid"))]
            let method_hdr = {
                let _ = n_lights;
                s.render_method.needs_hdr_scratch()
            };
            let raw_hdr_output = self.vis_resolve.linear_output
                || (hdr_on && method_hdr && !self.vis_resolve.edge_aa && !distance_blur);
            if raw_hdr_output {
                lit.flags[3] |= 1 << 16;
            }
        }

        #[cfg(feature = "csm")]
        if let Some(cascades) = inputs.cascades {
            let count = cascades.count.min(4);
            lit.flags[1] = count as u32;
            lit.sky[3] = s.csm.normal_bias;
            lit.ground[3] = s.csm.texel_normal_bias;
            lit.shadow_tuning[0] = lit.sun[3].tan();
            lit.shadow_tuning[1] = cascades.filter_radius_world(&s.csm);
            let stride = self.shadow_stride as usize;
            let caching = mask & crate::STAGE_SHADOW_CACHE != 0;
            let total_bytes = (count + if caching { 4 } else { 0 }) * stride;
            let mut shadow_pack = [0u8; 8 * 256];
            let pack_contiguous = total_bytes <= shadow_pack.len();
            for i in 0..count {
                let sl = &cascades.slices[i];
                let live = &cascades.movable_slices[i];
                let bias = |slice: &crate::csm::CascadeSlice| {
                    let inv_span = slice.view_projection.row(2).truncate().length();
                    (s.csm.receiver_depth_bias * slice.texel_size * inv_span).max(1e-6)
                };
                lit.cascade_vp[i] = sl.view_projection.to_cols_array_2d();
                lit.cascade_end[i] = sl.split_far;
                lit.cascade_fade_plane[i] = sl.fade_plane;
                lit.cascade_fade_inv[i] = if sl.fade_length > 1e-4 {
                    1.0 / sl.fade_length
                } else {
                    0.0
                };
                lit.cascade_texel[i] = sl.texel_size;
                lit.cascade_depth_bias[i] = bias(sl);
                lit.movable_vp[i] = live.view_projection.to_cols_array_2d();
                lit.movable_texel[i] = live.texel_size;
                lit.movable_depth_bias[i] = bias(live);
                for (slot, slice) in [(i, live), (4 + i, sl)] {
                    if slot >= 4 && !caching {
                        break;
                    }
                    let sv = ShadowViewUniform {
                        clip: slice.view_projection.to_cols_array_2d(),
                        origin: slice.texel_origin(),
                    };
                    let bytes = bytemuck::bytes_of(&sv);
                    let off = slot * stride;
                    if pack_contiguous {
                        shadow_pack[off..off + bytes.len()].copy_from_slice(bytes);
                    } else {
                        queue.write_buffer(&self.shadow_uniform, off as u64, bytes);
                    }
                }
            }
            if pack_contiguous && total_bytes > 0 {
                queue.write_buffer(&self.shadow_uniform, 0, &shadow_pack[..total_bytes]);
            }
        }

        #[cfg(feature = "clustered-lights")]
        {
            let dims = s.light_grid.grid_dims(inputs.width, inputs.height);
            let zp = s.light_grid.z_params_for_camera(cam.near, cam.far);
            lit.z_params = [zp.x, zp.y, zp.z, scale_y];
            lit.grid_dims = [
                dims[0],
                dims[1],
                dims[2],
                s.light_grid.pixel_size_shift.clamp(4, 6),
            ];
            self.active_grid_dims = dims;
            let lights = &inputs.local_lights
                [..inputs.local_lights.len().min(self.lights_capacity as usize)];
            self.active_local_lights = lights.len() as u32;
            if mask & STAGE_CLUSTERED_LIGHTS == 0 {
                // Volume shaders use the grid dimensions as their enable flag.
                lit.grid_dims = [0; 4];
            } else {
                let bytes: &[u8] = bytemuck::cast_slice(lights);
                // Unlike a digest this short-circuits on moving lights, with no
                // collision risk, serial multiply chain or u64 alignment requirement.
                if bytes != bytemuck::cast_slice::<_, u8>(&self.uploaded_lights) {
                    queue.write_buffer(&self.lights_buffer, 0, bytes);
                    self.uploaded_lights.clear();
                    self.uploaded_lights.extend_from_slice(lights);
                }
            }
            // An off-centre parallel lens translates the grid's origin.
            let mut view_x = view_mat.row(0);
            let mut view_y = view_mat.row(1);
            if cam.orthographic {
                view_x.w += cam.projection.w_axis.x * inv_fx;
                view_y.w += cam.projection.w_axis.y * inv_fy;
            }
            let gu = GridUniform {
                view_rot_x: view_x.to_array(),
                view_rot_y: view_y.to_array(),
                view_rot_z: view_mat.row(2).to_array(),
                proj_params: [inv_fx, inv_fy, cam.near, cam.far],
                viewport: [w, h, 1.0 / w, 1.0 / h],
                z_params: [zp.x, zp.y, zp.z, if cam.orthographic { 1.0 } else { 0.0 }],
                grid_dims: lit.grid_dims,
                counts: [
                    self.active_local_lights,
                    (s.light_grid.max_lights_per_cell)
                        .clamp(1, crate::cluster::MAX_LIGHTS_PER_CELL),
                    self.indices_capacity.min(self.grid_demand.wanted(
                        s.light_grid.max_culled_entries,
                        s.light_grid.max_grown_entries,
                    )),
                    0,
                ],
            };
            queue.write_buffer(&self.grid_uniform, 0, bytemuck::bytes_of(&gu));
        }

        queue.write_buffer(&self.lit_uniform, 0, bytemuck::bytes_of(&lit));
        self.upload_volumetrics(queue, inputs, &lit, clip);

        #[cfg(feature = "hdr")]
        if hdr_on {
            let pu = PrepassUniform {
                clip: clip.to_cols_array_2d(),
                eye: cam.eye.extend(s.debug_view.as_u32() as f32).to_array(),
                parallel: parallel_vec,
                grad_scale: [scale_x, scale_y, 0.0, 0.0],
            };
            queue.write_buffer(&self.prepass_uniform, 0, bytemuck::bytes_of(&pu));
            let edge_aa = u32::from(self.vis_resolve.edge_aa);
            #[cfg(any(feature = "hdr-transparency", feature = "transmission"))]
            let edge_aa =
                if s.hdr.linear_output && s.hdr.edge_aa && s.debug_view == crate::DebugView::Lit {
                    2
                } else {
                    edge_aa
                };
            #[cfg(feature = "mip-blur")]
            // Rough transmission also allocates mips, but its linear HDR
            // output still needs the final exposure and tone map.
            let edge_aa = edge_aa
                | (u32::from(self.vis_resolve.mips.is_some() && !self.vis_resolve.linear_output)
                    << 2);
            let ru = ResolveUniform {
                exposure,
                debug_view: s.debug_view.as_u32(),
                stage_mask: mask,
                edge_aa,
            };
            queue.write_buffer(&self.resolve_uniform, 0, bytemuck::bytes_of(&ru));
        }

        #[cfg(feature = "gtao")]
        if (mask & STAGE_GTAO) != 0 {
            let inv_view = Mat4::from(cam.view.inverse());
            let gu = GtaoUniform {
                view_rot_x: view_mat.row(0).to_array(),
                view_rot_y: view_mat.row(1).to_array(),
                view_rot_z: view_mat.row(2).to_array(),
                inv_view_x: inv_view.row(0).to_array(),
                inv_view_y: inv_view.row(1).to_array(),
                inv_view_z: inv_view.row(2).to_array(),
                proj_params: [inv_fx, inv_fy, cam.near, cam.far],
                viewport: [
                    w,
                    h,
                    self.screen.gtao_width as f32,
                    self.screen.gtao_height as f32,
                ],
                tuning: [
                    s.gtao.max_screen_fraction,
                    s.gtao.thickness_fraction,
                    s.gtao.reject_power,
                    if cam.orthographic { 1.0 } else { 0.0 },
                ],
                counts: [
                    s.gtao.slice_count.clamp(1, 8),
                    s.gtao.steps_per_slice.clamp(1, 12),
                    self.gtao_downsample,
                    phase,
                ],
            };
            queue.write_buffer(&self.gtao_uniform, 0, bytemuck::bytes_of(&gu));
        }

        #[cfg(feature = "contact-shadows")]
        if (mask & STAGE_CONTACT_SHADOWS) != 0 {
            let inv_view = Mat4::from(cam.view.inverse());
            let cu = ContactUniform {
                view_proj: clip.to_cols_array_2d(),
                proj: cam.projection.to_cols_array_2d(),
                inv_view: inv_view.to_cols_array_2d(),
                proj_params: [inv_fx, inv_fy, cam.near, cam.far],
                viewport: [w, h, 1.0 / w, 1.0 / h],
                sun_dir: sun_dir
                    .extend(if cam.orthographic { 1.0 } else { 0.0 })
                    .to_array(),
                params: [
                    s.contact.ray_length,
                    if s.contact.world_space_length {
                        1.0
                    } else {
                        0.0
                    },
                    s.contact.compare_tolerance_scale,
                    phase as f32,
                ],
                intensities: [
                    s.contact.casting_intensity,
                    s.contact.non_casting_intensity,
                    s.contact.num_steps.clamp(1, 24) as f32,
                    0.0,
                ],
            };
            queue.write_buffer(&self.contact_uniform, 0, bytemuck::bytes_of(&cu));
        }
    }
}
