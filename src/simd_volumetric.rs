//! Multithreaded 16x16-tile SIMD software volumetric & fog renderer for [`crate::software::Canvas`]
//! plus CPU scalar-vs-SIMD micro-benchmark routines covering all 5 volumetric implementations.

use crate::{
    lighting::{
        CameraSliceInput, DebugView, FogSettings, LightingSettings, STAGE_FROXEL_FOG,
        STAGE_GOD_RAYS, STAGE_HEIGHT_FOG, STAGE_LOCAL_FOG, SceneLightingExtractor, SunLight,
        VolumetricExtractState, camera_slice_from_view,
        simd_fog::{
            HeightFogPaths, LocalFogRayQuad, ShaftRay, SimdHeightFogCtx, SimdRayPacket,
            SoftwareFogLighting, VolumetricSimdIsa, eval_height_fog_batch_scalar,
            eval_height_fog_batch_simd, eval_height_fog_paths, eval_local_fog_segment_x4,
            fast_erf_slice, fast_exp_x4, fast_exp2_slice, volume_ray,
        },
        simd_fog_cull::{ExtractedFogVolume, FogVolumeTileCuller, SoftwareFroxelGrid},
        sun_from_light,
        volumetric::{LocalFogVolume, erf_scalar, hg_phase_scalar},
    },
    scene::Scene,
    software::{Canvas, ShadowMap, srgb, tonemap},
    view::{Camera, Light, RenderList},
    workers::parallel_workers,
};
use glam::{Affine3A, Mat4, Vec3, Vec4};
use std::hint::black_box;
use vela_time::Instant;

pub mod frame;
#[cfg(feature = "mip-blur")]
pub mod mip_blur;
#[cfg(feature = "sunset-clouds")]
pub mod sunset;

/// Reusable scene extraction and linear radiance for [`Canvas::render_volumetric`].
pub struct SoftwareVolumetricScratch {
    pub extractor: SceneLightingExtractor,
    pub froxel_grid: SoftwareFroxelGrid,
    pub hdr: Vec<Vec3>,
    #[cfg(feature = "mip-blur")]
    pub mips: mip_blur::Pyramid,
    #[cfg(feature = "clustered-lights")]
    pub lights: Vec<(Vec3, Vec3, crate::lighting::LocalLight)>,
}

// Keep the existing public culler, volume and weather-zone accessors.
impl std::ops::Deref for SoftwareVolumetricScratch {
    type Target = VolumetricExtractState;
    fn deref(&self) -> &Self::Target {
        &self.extractor.volumetrics
    }
}

impl std::ops::DerefMut for SoftwareVolumetricScratch {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.extractor.volumetrics
    }
}

impl Default for SoftwareVolumetricScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl SoftwareVolumetricScratch {
    pub fn new() -> Self {
        Self {
            extractor: SceneLightingExtractor::new(),
            froxel_grid: SoftwareFroxelGrid::new(),
            hdr: Vec::with_capacity(0),
            #[cfg(feature = "mip-blur")]
            mips: mip_blur::Pyramid::default(),
            #[cfg(feature = "clustered-lights")]
            lights: Vec::with_capacity(32),
        }
    }
}

/// Decode packed sRGB bytes using the piecewise sRGB transfer function.
#[inline]
pub fn srgb_to_linear(rgb: [u8; 3]) -> Vec3 {
    let dec = |c: u8| -> f32 {
        let s = f32::from(c) * (1.0 / 255.0);
        if s <= 0.040_45 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    Vec3::new(dec(rgb[0]), dec(rgb[1]), dec(rgb[2]))
}

/// Unsafe wrapper enabling disjoint parallel row-band writes to `Canvas::pixels` across workers.
pub struct PixelSlicePtr {
    pub ptr: *mut u8,
    pub len: usize,
}

// SAFETY: Parallel workers write strictly disjoint pixel tile ranges `[y0..y1) * stride`.
unsafe impl Sync for PixelSlicePtr {}

impl PixelSlicePtr {
    #[inline]
    pub fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr
    }
}

/// Apply Vela's 5 volumetric & fog implementations on CPU across `Canvas` using 16x16 tiles,
/// `workers::parallel_workers`, and explicit hardware SIMD (`NEON` / `AVX2+FMA` / `SSE2`).
pub fn apply_volumetric_fog_simd(
    canvas: &mut Canvas,
    scene: &Scene,
    list: &RenderList,
    light: Light,
    settings: &LightingSettings,
    shadow: Option<&ShadowMap>,
    scratch: &mut SoftwareVolumetricScratch,
) {
    // Compatibility entry point for callers supplying an already rasterised sRGB
    // canvas. Canvas::render_volumetric bypasses this import and retains full HDR.
    scratch.prepare(scene, list, settings, canvas.width(), canvas.height());
    scratch.hdr.clear();
    scratch.hdr.extend(
        canvas
            .pixels
            .as_chunks::<3>()
            .0
            .iter()
            .copied()
            .map(srgb_to_linear),
    );
    resolve_volumetric_hdr(canvas, list, light, settings, shadow, scratch);
}

/// Composite the prepared linear `scratch.hdr` through the participating media and tonemap once.
pub fn resolve_volumetric_hdr(
    canvas: &mut Canvas,
    list: &RenderList,
    light: Light,
    settings: &LightingSettings,
    shadow: Option<&ShadowMap>,
    scratch: &mut SoftwareVolumetricScratch,
) {
    let w = canvas.width() as usize;
    let h = canvas.height() as usize;
    let Some(texels) = w.checked_mul(h) else {
        return;
    };
    if texels == 0
        || texels != canvas.depth.values.len()
        || texels != scratch.hdr.len()
        || texels.checked_mul(3) != Some(canvas.pixels.len())
    {
        return;
    }
    let frame = &scratch.extractor.volumetrics;
    let settings = frame.effective_settings(*settings);
    let stages = settings.stages;
    let cam = camera_slice_from_view(list);
    let sun = sun_from_light(light, 1.0);
    let eff_fog = settings.fog;
    let mut lighting = SoftwareFogLighting::new(&sun, &eff_fog);
    let sun = lighting.sun;
    let visibility = |p| {
        shadow.map_or(1.0, |sm| {
            sm.visibility_oriented(p, sun.direction, sun.direction)
        })
    };
    if shadow.is_some() {
        lighting.visibility = Some(&visibility);
    }
    lighting.volumes = &frame.volumes;
    #[cfg(feature = "clustered-lights")]
    {
        lighting.lights = &scratch.lights;
    }
    let froxel_on = stages & STAGE_FROXEL_FOG != 0;
    if froxel_on {
        scratch
            .froxel_grid
            .scatter_lit(&cam, &lighting, &settings.froxel_fog, w as u32, h as u32);
        scratch.froxel_grid.integrate_simd();
    }
    let froxel_end = if froxel_on {
        settings.froxel_fog.max_distance.max(1.0)
    } else {
        0.0
    };
    let shared_fog = stages & STAGE_HEIGHT_FOG != 0;
    let god_cfg = settings.god_rays;
    let shafts = (stages & STAGE_GOD_RAYS) != 0 && god_cfg.intensity > 0.0;
    let mut height_ctx = SimdHeightFogCtx::new(
        eff_fog,
        cam.eye.y,
        sun.direction,
        sun.radiance,
        sun.sky,
        0.0,
    );
    height_ctx.ground_color = sun.ground;
    if shafts {
        height_ctx.shaft_end = god_cfg.max_distance.max(1.0);
    }
    #[cfg(feature = "aerial-perspective")]
    let aerial = shared_fog && eff_fog.curve == crate::lighting::FogFalloffCurve::Aerial;
    #[cfg(feature = "sunset-clouds")]
    let deck = eff_fog
        .sunset
        .map(crate::lighting::SunsetClouds::parameters)
        .filter(|p| p[3] > 0. && eff_fog.sun_angular_radius > 0.);
    let sky_distance = eff_fog.sky_max_distance.max(1.0);
    let sky_fade = eff_fog.sky_fade_start > 0.0 && sky_distance > eff_fog.sky_fade_start;
    #[cfg(feature = "hdr")]
    let exposure = (settings.exposure * settings.hdr.exposure).max(0.01);
    #[cfg(not(feature = "hdr"))]
    let exposure = settings.exposure.max(0.01);
    let hdr = &scratch.hdr;
    #[cfg(feature = "mip-blur")]
    let blur = settings
        .hdr
        .mip_blur
        .filter(|_| {
            settings.hdr.enabled
                && !settings.hdr.linear_output
                && settings.stage_enabled(crate::lighting::STAGE_HDR)
                && settings.debug_view == DebugView::Lit
                && w.min(h) >= 4
        })
        .map(crate::lighting::MipBlur::parameters)
        .filter(|p| p[1] > 0.)
        .map(|params| {
            scratch.mips.base.resize(texels, Vec4::ZERO);
            (params, mip_blur::TileWriter(scratch.mips.base.as_mut_ptr()))
        });
    let view_rel = Mat4::from(cam.view) * Mat4::from_translation(cam.eye);
    let inv_clip_rel = (cam.projection * view_rel).inverse();
    let depth_values = &canvas.depth.values;
    let pixels_ptr = PixelSlicePtr {
        ptr: canvas.pixels.as_mut_ptr(),
        len: canvas.pixels.len(),
    };
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let tile_rows = h.div_ceil(16);
    let culler_ref = &frame.culler;
    let volumes_ref = &frame.volumes;
    let froxel_ref = &scratch.froxel_grid;
    let work = |tr_start: usize, tr_end: usize| {
        let mut dir_x = [0.0f32; 256];
        let mut dir_y = [0.0f32; 256];
        let mut dir_z = [0.0f32; 256];
        let mut dists = [0.0f32; 256];
        let mut origins = [Vec3::ZERO; 256];
        let mut handoff = [0.0; 256];
        let mut fade = [0.0; 256];
        let mut shaft_radiance = [Vec3::ZERO; 256];
        let mut view_zs = [0.0f32; 256];
        let mut inscatter = [[0.0f32; 3]; 256];
        let mut trans = [1.0f32; 256];
        let mut tile_vols = Vec::with_capacity(volumes_ref.len());

        for tr in tr_start..tr_end {
            let y0 = tr * 16;
            let y1 = (y0 + 16).min(h);
            for tc in 0..w.div_ceil(16) {
                let x0 = tc * 16;
                let x1 = (x0 + 16).min(w);
                let mut count = 0usize;
                tile_vols.clear();

                for y in y0..y1 {
                    let v_uv = (y as f32 + 0.5) * inv_h;
                    let ndc_y = 1.0 - v_uv * 2.0;
                    let row_off = y * w;
                    for x in x0..x1 {
                        let u_uv = (x as f32 + 0.5) * inv_w;
                        let ndc_x = u_uv * 2.0 - 1.0;
                        let z_ndc = depth_values[row_off + x];
                        let h_far = inv_clip_rel * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
                        let wf = if h_far.w.abs() < 1e-18 {
                            if h_far.w < 0.0 { -1e-18 } else { 1e-18 }
                        } else {
                            h_far.w
                        };
                        let (origin, rd) = volume_ray(&cam, h_far.truncate() / wf);
                        let ray_d = if z_ndc > 1e-7 {
                            let hh = inv_clip_rel * Vec4::new(ndc_x, ndc_y, z_ndc, 1.0);
                            let wh = if hh.w.abs() < 1e-18 { 1e-18 } else { hh.w };
                            (hh.truncate() / wh - (origin - cam.eye)).length()
                        } else {
                            sky_distance
                        };
                        let rate = cam.forward.dot(rd).clamp(1e-5, 1.0);
                        origins[count] = origin;
                        handoff[count] = froxel_end / rate;
                        fade[count] = if sky_fade {
                            frame::smoothstep(eff_fog.sky_fade_start, sky_distance, ray_d)
                        } else {
                            0.0
                        };
                        let ray_d = if sky_fade {
                            ray_d.min(sky_distance)
                        } else {
                            ray_d
                        };
                        dir_x[count] = rd.x;
                        dir_y[count] = rd.y;
                        dir_z[count] = rd.z;
                        dists[count] = ray_d;
                        view_zs[count] = rate * ray_d;
                        if shafts {
                            let start = if shared_fog {
                                handoff[count].max(eff_fog.start_distance)
                            } else {
                                handoff[count]
                            };
                            let jitter = (52.982_918
                                * (0.067_110_56 * (x / 2) as f32 + 0.005_837_15 * (y / 2) as f32)
                                    .fract())
                            .fract();
                            let shaft = ShaftRay {
                                origin,
                                dir: rd,
                                start,
                                end: ray_d,
                                jitter,
                                shared_fog,
                            };
                            let (l, t) = shaft.integrate_with_observer(
                                &lighting,
                                &god_cfg,
                                &height_ctx.phase,
                                height_ctx.max_observer_y,
                            );
                            shaft_radiance[count] = l;
                            if !shared_fog {
                                inscatter[count] = l.to_array();
                                trans[count] = t;
                            }
                        }
                        count += 1;
                    }
                }

                // 1. Dual-layer analytic height fog.
                if shared_fog {
                    let pkt = SimdRayPacket {
                        dir_x: &dir_x[..count],
                        dir_y: &dir_y[..count],
                        dir_z: &dir_z[..count],
                        dist: &dists[..count],
                    };
                    eval_height_fog_paths::<true>(
                        &height_ctx,
                        &pkt,
                        &HeightFogPaths {
                            origins: &origins[..count],
                            exclude: &handoff[..count],
                            visibility: lighting.visibility,
                            shafts: &shaft_radiance[..count],
                        },
                        &mut inscatter[..count],
                        &mut trans[..count],
                    );
                } else if !shafts {
                    inscatter[..count].fill([0.0; 3]);
                    trans[..count].fill(1.0);
                }

                // 2. Closed-form analytical Local Fog Volumes in 4-wide SIMD over culled tile list.
                if (stages & STAGE_LOCAL_FOG) != 0 && !volumes_ref.is_empty() {
                    let ltx = (x0 as u32) >> culler_ref.tile_shift;
                    let lty = (y0 as u32) >> culler_ref.tile_shift;
                    culler_ref.decode_tile_indices(ltx, lty, &mut tile_vols);
                    for &vi in &tile_vols {
                        let ext = &volumes_ref[vi];
                        let mut k = 0usize;
                        while k < count {
                            let rem = (count - k).min(4);
                            // Tile arrays are padded to 256 lanes; the last quad only writes `rem` outputs.
                            let quad = LocalFogRayQuad {
                                origin: origins[k],
                                dir_x: std::array::from_fn(|j| dir_x[k + j]),
                                dir_y: std::array::from_fn(|j| dir_y[k + j]),
                                dir_z: std::array::from_fn(|j| dir_z[k + j]),
                                max_t: std::array::from_fn(|j| dists[k + j]),
                            };
                            let min_t = if ext.volume.voxelize_into_froxels {
                                std::array::from_fn(|j| handoff[k + j])
                            } else {
                                [0.0; 4]
                            };
                            let (taus, midpoints) = eval_local_fog_segment_x4(
                                &ext.volume,
                                &ext.inv_world,
                                &quad,
                                std::array::from_fn(|j| origins[k + j]),
                                min_t,
                            );
                            let tvs = fast_exp_x4(taus.map(|t| -t));
                            for lane in 0..rem {
                                let idx = k + lane;
                                if taus[lane] > 1e-5 {
                                    let tv = tvs[lane];
                                    let cov = 1.0 - tv;
                                    let ray = Vec3::new(dir_x[idx], dir_y[idx], dir_z[idx]);
                                    let p = origins[idx] + ray * midpoints[lane];
                                    let ph = hg_phase_scalar(
                                        ray.dot(sun.direction),
                                        ext.volume.phase_g.clamp(-0.95, 0.95),
                                    );
                                    let beam = if shared_fog || froxel_on {
                                        lighting.sun_transmission(p)
                                    } else {
                                        lighting.visible(p)
                                    };
                                    let lit = (sun.radiance * (ph * beam) + sun.sky * 0.55)
                                        * ext.volume.albedo
                                        + ext.volume.emissive;
                                    inscatter[idx] = [
                                        inscatter[idx][0] * tv + lit.x * cov,
                                        inscatter[idx][1] * tv + lit.y * cov,
                                        inscatter[idx][2] * tv + lit.z * cov,
                                    ];
                                    trans[idx] *= tv;
                                }
                            }
                            k += rem;
                        }
                    }
                }

                // The near grid attenuates the entire far field. Tone map only after this step.
                let mut k = 0usize;
                for y in y0..y1 {
                    let v_uv = (y as f32 + 0.5) * inv_h;
                    let row_off = y * w;
                    for x in x0..x1 {
                        let u_uv = (x as f32 + 0.5) * inv_w;
                        let mut acc_l = Vec3::from(inscatter[k]);
                        let mut acc_t = trans[k];

                        let rd = Vec3::new(dir_x[k], dir_y[k], dir_z[k]);
                        if froxel_on {
                            let (fl, ft) = froxel_ref.sample_filtered(
                                u_uv,
                                v_uv,
                                view_zs[k].min(froxel_end),
                                settings.froxel_fog.tricubic_upsample,
                            );
                            acc_l = fl + acc_l * ft;
                            acc_t *= ft;
                        }
                        let idx = row_off + x;
                        let is_sky = depth_values[idx] <= 1e-7;
                        let mut base = hdr[idx];
                        #[cfg(feature = "aerial-perspective")]
                        if aerial && !is_sky {
                            let luma = base.dot(Vec3::new(0.2126, 0.7152, 0.0722));
                            base = Vec3::splat(luma).lerp(base, acc_t);
                        }
                        if is_sky || fade[k] > 0.0 {
                            let radius = eff_fog.sun_angular_radius;
                            let background =
                                || frame::sky_radiance(frame.clear_color, sun, rd, radius);
                            #[cfg(feature = "sunset-clouds")]
                            let sky =
                                deck.map_or_else(background, |p| sunset::sky(sun, rd, radius, p));
                            #[cfg(not(feature = "sunset-clouds"))]
                            let sky = background();
                            if is_sky {
                                base += sky - frame.clear_color;
                            } else {
                                base = base.lerp(sky, fade[k]);
                            }
                        }
                        let composed = base * acc_t + acc_l;
                        let result = match settings.debug_view {
                            DebugView::FogTransmittance => Vec3::splat(acc_t),
                            DebugView::VolumetricInscatter => acc_l,
                            DebugView::LocalFogTiles => {
                                let t = (tile_vols.len() as f32 / 8.0).min(1.0);
                                let heat = (Vec3::splat(1.5)
                                    - (Vec3::splat(4.0 * t) - Vec3::new(3.0, 2.0, 1.0)).abs())
                                .clamp(Vec3::ZERO, Vec3::ONE);
                                match (is_sky, tile_vols.is_empty()) {
                                    (true, true) => Vec3::splat(0.05),
                                    (true, false) => heat,
                                    (false, true) => composed * 0.25,
                                    (false, false) => (composed * 0.35).lerp(heat * 1.35, 0.75),
                                }
                            }
                            _ => composed,
                        };
                        let color = tonemap(result * exposure);
                        #[cfg(feature = "mip-blur")]
                        if let Some(([start, inv_span, limit, _], writer)) = &blur {
                            let lod = if is_sky {
                                0.
                            } else {
                                frame::smoothstep(0., 1., (view_zs[k] - start) * inv_span) * limit
                            };
                            // SAFETY: workers own disjoint tile rows; the base
                            // level has texels entries and is not resized until join.
                            unsafe { writer.write(idx, color.extend(lod)) };
                            k += 1;
                            continue;
                        }
                        let out_rgb = srgb(color);
                        // SAFETY: the target has exactly 3*w*h bytes (checked above), and worker row bands are disjoint.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                out_rgb.as_ptr(),
                                pixels_ptr.as_mut_ptr().add(3 * idx),
                                3,
                            );
                        }
                        k += 1;
                    }
                }
            }
        }
    };

    let worker_count = crate::workers::cpu_count().min(tile_rows.max(1));
    if tile_rows >= 8 && worker_count > 1 {
        let rows_per_worker = tile_rows.div_ceil(worker_count);
        parallel_workers(worker_count, |wid| {
            let r0 = (wid * rows_per_worker).min(tile_rows);
            let r1 = (r0 + rows_per_worker).min(tile_rows);
            if r0 < r1 {
                work(r0, r1);
            }
        });
    } else {
        work(0, tile_rows);
    }
    #[cfg(feature = "mip-blur")]
    if blur.is_some() {
        scratch.mips.resolve(&mut canvas.pixels, w, h);
    }
}

/// Measured CPU scalar-vs-SIMD volumetric micro-benchmark results.
#[derive(Clone, Debug)]
pub struct VolumetricSimdBench {
    pub isa: &'static str,
    pub transcendentals_scalar_ms: f64,
    pub transcendentals_simd_ms: f64,
    pub transcendentals_speedup: f64,
    pub height_fog_scalar_ms: f64,
    pub height_fog_simd_ms: f64,
    pub height_fog_speedup: f64,
    pub height_tiles_scalar_ms: f64,
    pub height_tiles_simd_ms: f64,
    pub height_tiles_speedup: f64,
    pub lfv_cull_scalar_ms: f64,
    pub lfv_cull_simd_ms: f64,
    pub lfv_cull_speedup: f64,
    pub lfv_dedup_hits: u32,
    pub lfv_4k_scalar_ms: f64,
    pub lfv_4k_simd_ms: f64,
    pub lfv_4k_speedup: f64,
    pub froxel_integrate_scalar_ms: f64,
    pub froxel_integrate_simd_ms: f64,
    pub froxel_integrate_speedup: f64,
}

/// Run repeatable scalar-vs-SIMD micro-benchmarks for transcendentals, dual-layer height+Mie fog,
/// three-stage `Z -> Y -> X` local fog volume tile culling, and 3D froxel integration.
pub fn run_volumetric_simd_benchmarks() -> VolumetricSimdBench {
    let isa = VolumetricSimdIsa::active().label();

    // 1. 1,048,576 floats: exp2 + erf (scalar vs explicit NEON/AVX2 SIMD).
    let n_tr = 1_048_576usize;
    let mut src = Vec::with_capacity(n_tr);
    for i in 0..n_tr {
        src.push(-6.0 + (i as f32) * (12.0 / n_tr as f32));
    }
    let mut dst_s = vec![0.0f32; n_tr];
    let mut dst_v = vec![0.0f32; n_tr];
    let mut tmp = vec![0.0f32; n_tr];
    // Best of five for each side: the first pass over a fresh buffer also
    // measures its page faults, and one preempted run must not decide.
    let best_of = |run: &mut dyn FnMut()| {
        (0..5)
            .map(|_| {
                let start = Instant::now();
                run();
                start.elapsed().as_secs_f64() * 1000.0
            })
            .fold(f64::INFINITY, f64::min)
    };
    let tr_scalar_ms = best_of(&mut || {
        for (out, &x) in dst_s.iter_mut().zip(&src) {
            *out = x.exp2() + erf_scalar(x);
        }
        black_box(&dst_s);
    });
    let tr_simd_ms = best_of(&mut || {
        fast_exp2_slice(&src, &mut tmp);
        fast_erf_slice(&src, &mut dst_v);
        for (out, &e) in dst_v.iter_mut().zip(&tmp) {
            *out += e;
        }
        black_box(&dst_v);
    });

    // 2. 1280x720 (921,600 rays) dual-layer height fog + Jendersie & d'Eon (2023) Mie phase.
    let n_rays = 1280 * 720;
    let mut dx = Vec::with_capacity(n_rays);
    let mut dy = Vec::with_capacity(n_rays);
    let mut dz = Vec::with_capacity(n_rays);
    let mut dist = Vec::with_capacity(n_rays);
    for i in 0..n_rays {
        let f = (i & 1023) as f32 * (1.0 / 1024.0);
        let d = Vec3::new(f - 0.5, (f * 3.1).sin() * 0.4, -1.0).normalize();
        dx.push(d.x);
        dy.push(d.y);
        dz.push(d.z);
        dist.push(15.0 + f * 320.0);
    }
    let fog = FogSettings::dual_layer_valley(0.018, 2.0, 0.09, 14.0);
    let ctx = SimdHeightFogCtx::new(
        fog,
        8.0,
        Vec3::new(0.45, 0.65, -0.6).normalize(),
        Vec3::new(4.0, 3.5, 3.0),
        Vec3::new(0.32, 0.46, 0.72),
        0.0,
    );
    let pkt = SimdRayPacket {
        dir_x: &dx,
        dir_y: &dy,
        dir_z: &dz,
        dist: &dist,
    };
    let mut out_l = vec![[0.0f32; 3]; n_rays];
    let mut out_t = vec![1.0f32; n_rays];
    let hf_scalar_ms = best_of(&mut || {
        eval_height_fog_batch_scalar(&ctx, &pkt, &mut out_l, &mut out_t);
        black_box((&out_l, &out_t));
    });
    let hf_simd_ms = best_of(&mut || {
        eval_height_fog_batch_simd(&ctx, &pkt, &mut out_l, &mut out_t);
        black_box((&out_l, &out_t));
    });

    // Unlike the flat batch, the software renderer supplies all three per-ray
    // streams and reuses one tile of scratch. Keep setup out of both timings.
    const TILE: usize = 16 * 16;
    let origins = [Vec3::Y * ctx.eye_y; TILE];
    let exclude: [f32; TILE] = std::array::from_fn(|i| 2.0 / -dz[i]);
    let shafts: [Vec3; TILE] = std::array::from_fn(|i| ctx.sun_radiance * (0.1 * dy[i]));
    let paths = HeightFogPaths {
        origins: &origins,
        exclude: &exclude,
        visibility: None,
        shafts: &shafts,
    };
    let tiles: [SimdRayPacket<'_>; 64] = std::array::from_fn(|i| {
        let range = i * TILE..(i + 1) * TILE;
        SimdRayPacket {
            dir_x: &dx[range.clone()],
            dir_y: &dy[range.clone()],
            dir_z: &dz[range.clone()],
            dist: &dist[range],
        }
    });
    let mut time_tiles = |simd: bool| {
        let l = &mut out_l[..TILE];
        let t = &mut out_t[..TILE];
        best_of(&mut || {
            for tile in &tiles {
                if simd {
                    eval_height_fog_paths::<true>(&ctx, tile, &paths, l, t);
                } else {
                    eval_height_fog_paths::<false>(&ctx, tile, &paths, l, t);
                }
                black_box((&*l, &*t));
            }
        })
    };
    let tiles_scalar_ms = time_tiles(false);
    let tiles_simd_ms = time_tiles(true);

    // 3. Cull 256 local fog volumes across 1280x720 (40x23 tiles) in 20 iterations.
    let proj = Camera::perspective(55.0, 0.1, 400.0)
        .projection_matrix(16.0 / 9.0)
        .unwrap_or(Mat4::IDENTITY);
    let cam =
        CameraSliceInput::from_matrices(Affine3A::IDENTITY, proj, Vec3::ZERO, 0.1, 400.0, false);
    let mut vols = Vec::with_capacity(256);
    for i in 0..256usize {
        let fx = ((i % 16) as f32 - 7.5) * 14.0;
        let fy = (((i / 16) % 4) as f32 - 1.5) * 8.0;
        let fz = -18.0 - (i as f32) * 1.1;
        let xf = Affine3A::from_scale_rotation_translation(
            Vec3::splat(7.5 + (i % 5) as f32),
            glam::Quat::IDENTITY,
            Vec3::new(fx, fy, fz),
        );
        vols.push(ExtractedFogVolume::from_transform(
            LocalFogVolume::sphere_gaussian(0.08, Vec3::ONE),
            xf,
            Vec3::ZERO,
            i as u16,
        ));
    }
    vols.sort_unstable_by_key(|v| v.sort_key);
    let mut culler_s = FogVolumeTileCuller::new();
    let mut culler_v = FogVolumeTileCuller::new();
    let mut time_cull = |width, height, shift, iters: u32| {
        culler_s.cull_tiles_scalar(&cam, width, height, shift, &vols);
        let start = Instant::now();
        for _ in 0..iters {
            culler_s.cull_tiles_scalar(&cam, width, height, shift, &vols);
        }
        black_box(&culler_s.packed_tiles);
        let scalar_ms = start.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
        culler_v.cull_tiles_simd(&cam, width, height, shift, &vols);
        let start = Instant::now();
        for _ in 0..iters {
            culler_v.cull_tiles_simd(&cam, width, height, shift, &vols);
        }
        black_box(&culler_v.packed_tiles);
        let simd_ms = start.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
        (scalar_ms, simd_ms, culler_v.dedup_hits)
    };
    let (cull_scalar_ms, cull_simd_ms, lfv_dedup_hits) = time_cull(1280, 720, 5, 20);
    // 240 x 135 tiles: both dimensions exceed the old 128-tile SIMD limit.
    let (lfv_4k_scalar_ms, lfv_4k_simd_ms, _) = time_cull(3840, 2160, 4, 5);

    // 4. Software 3D Froxel Integration (80x45x64 = 230,400 froxels, 10 iters).
    let mut grid = SoftwareFroxelGrid::new();
    grid.scatter_from_settings(
        &cam,
        &SunLight::default(),
        &fog,
        &crate::lighting::FroxelFogConfig::default(),
        1280,
        720,
    );
    let f_iters = 10u32;
    grid.integrate_scalar();
    let t6 = Instant::now();
    for _ in 0..f_iters {
        grid.integrate_scalar();
    }
    black_box(&grid.integ_t);
    let fx_scalar_ms = t6.elapsed().as_secs_f64() * 1000.0 / f64::from(f_iters);

    grid.integrate_simd();
    let t7 = Instant::now();
    for _ in 0..f_iters {
        grid.integrate_simd();
    }
    black_box(&grid.integ_t);
    let fx_simd_ms = t7.elapsed().as_secs_f64() * 1000.0 / f64::from(f_iters);

    VolumetricSimdBench {
        isa,
        transcendentals_scalar_ms: tr_scalar_ms,
        transcendentals_simd_ms: tr_simd_ms,
        transcendentals_speedup: tr_scalar_ms / tr_simd_ms.max(1e-9),
        height_fog_scalar_ms: hf_scalar_ms,
        height_fog_simd_ms: hf_simd_ms,
        height_fog_speedup: hf_scalar_ms / hf_simd_ms.max(1e-9),
        height_tiles_scalar_ms: tiles_scalar_ms,
        height_tiles_simd_ms: tiles_simd_ms,
        height_tiles_speedup: tiles_scalar_ms / tiles_simd_ms.max(1e-9),
        lfv_cull_scalar_ms: cull_scalar_ms,
        lfv_cull_simd_ms: cull_simd_ms,
        lfv_cull_speedup: cull_scalar_ms / cull_simd_ms.max(1e-9),
        lfv_dedup_hits,
        lfv_4k_scalar_ms,
        lfv_4k_simd_ms,
        lfv_4k_speedup: lfv_4k_scalar_ms / lfv_4k_simd_ms.max(1e-9),
        froxel_integrate_scalar_ms: fx_scalar_ms,
        froxel_integrate_simd_ms: fx_simd_ms,
        froxel_integrate_speedup: fx_scalar_ms / fx_simd_ms.max(1e-9),
    }
}
