//! Multithreaded 16x16-tile SIMD software volumetric & fog renderer for [`crate::software::Canvas`]
//! plus CPU scalar-vs-SIMD micro-benchmark routines covering all 5 volumetric implementations.

use crate::{
    lighting::{
        CameraSliceInput, FogSettings, LightingSettings, STAGE_FROXEL_FOG, STAGE_GOD_RAYS,
        STAGE_HEIGHT_FOG, STAGE_LOCAL_FOG, SunLight,
        simd_fog::{
            LocalFogRayQuad, SimdHeightFogCtx, SimdRayPacket, VolumetricSimdIsa,
            eval_height_fog_batch_scalar, eval_height_fog_batch_simd, eval_local_fog_x4_simd,
            fast_erf_slice, fast_exp_x4, fast_exp2_slice,
        },
        simd_fog_cull::{ExtractedFogVolume, FogVolumeTileCuller, SoftwareFroxelGrid},
        volumetric::{LocalFogVolume, WeatherZone, erf_scalar, hg_phase_scalar},
    },
    scene::Scene,
    software::{Canvas, ShadowMap, srgb},
    view::{Camera, Light, RenderList},
    workers::parallel_workers,
};
use glam::{Affine3A, Mat4, Vec3, Vec4};
use std::{hint::black_box, time::Instant};

/// Reusable tile scratch and SIMD CPU froxel state for [`Canvas::render_volumetric`].
pub struct SoftwareVolumetricScratch {
    pub culler: FogVolumeTileCuller,
    pub froxel_grid: SoftwareFroxelGrid,
    pub volumes: Vec<ExtractedFogVolume>,
    pub weather_zones: Vec<(Affine3A, WeatherZone)>,
}

impl Default for SoftwareVolumetricScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl SoftwareVolumetricScratch {
    pub fn new() -> Self {
        Self {
            culler: FogVolumeTileCuller::new(),
            froxel_grid: SoftwareFroxelGrid::new(),
            volumes: Vec::with_capacity(256),
            weather_zones: Vec::with_capacity(16),
        }
    }
}

/// Convert packed sRGB byte triple back to approximate display-linear RGB (`x^2.2`).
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
    let w = canvas.width() as usize;
    let h = canvas.height() as usize;
    if w == 0 || h == 0 {
        return;
    }
    let stages = settings.stages;
    let cam = CameraSliceInput::from_matrices(
        list.view_matrix(),
        list.projection_matrix(),
        list.eye(),
        list.near,
        list.far,
        list.parallel().is_some(),
    );
    let sun = SunLight {
        direction: light.direction.normalize_or_zero(),
        radiance: light.radiance,
        sky: light.sky,
        ground: light.ground,
        source_radius: 1.0,
    };

    // Blend spatial WeatherZones.
    scratch.weather_zones.clear();
    if let Some(zones) = scene.components.get::<WeatherZone>() {
        for (&id, &zone) in zones.ids.iter().zip(&zones.values) {
            if let Some(&xf) = scene.slot_visible_world(id) {
                scratch.weather_zones.push((xf, zone));
            }
        }
    }
    let (eff_fog, eff_god_intensity) = if !scratch.weather_zones.is_empty() {
        WeatherZone::blend_zones(
            cam.eye,
            &settings.fog,
            settings.god_rays.intensity,
            &scratch.weather_zones,
        )
    } else {
        (settings.fog, settings.god_rays.intensity)
    };

    // Extract & SIMD-tile-cull LocalFogVolumes.
    scratch.volumes.clear();
    if (stages & STAGE_LOCAL_FOG) != 0
        && let Some(vols) = scene.components.get::<LocalFogVolume>()
    {
        for (&id, &vol) in vols.ids.iter().zip(&vols.values) {
            if let Some(&xf) = scene.slot_visible_world(id) {
                let idx = scratch.volumes.len().min(u16::MAX as usize) as u16;
                scratch
                    .volumes
                    .push(ExtractedFogVolume::from_transform(vol, xf, cam.eye, idx));
            }
        }
        scratch.volumes.sort_unstable_by_key(|v| v.sort_key);
        scratch
            .culler
            .cull_tiles_simd(&cam, w as u32, h as u32, 5, &scratch.volumes);
    }

    // Populate and SIMD-integrate CPU 3D Froxel Grid when STAGE_FROXEL_FOG is active.
    let froxel_on = (stages & STAGE_FROXEL_FOG) != 0;
    if froxel_on {
        scratch.froxel_grid.scatter_from_settings(
            &cam,
            &sun,
            &eff_fog,
            &settings.froxel_fog,
            w as u32,
            h as u32,
        );
        scratch.froxel_grid.integrate_simd();
    }

    let exclude_dist = if froxel_on {
        settings.froxel_fog.max_distance
    } else {
        0.0
    };
    let height_ctx = SimdHeightFogCtx::new(
        eff_fog,
        cam.eye.y,
        sun.direction,
        sun.radiance,
        sun.sky,
        exclude_dist,
    );

    let view_rel = Mat4::from(cam.view) * Mat4::from_translation(cam.eye);
    let inv_clip_rel = (cam.projection * view_rel).inverse();
    let view_z_row = -Mat4::from(cam.view).row(2).truncate();
    let depth_values = &canvas.depth.values;
    let pixels_ptr = PixelSlicePtr {
        ptr: canvas.pixels.as_mut_ptr(),
        len: canvas.pixels.len(),
    };
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let tile_rows = h.div_ceil(16);
    let culler_ref = &scratch.culler;
    let volumes_ref = &scratch.volumes;
    let froxel_ref = &scratch.froxel_grid;
    let god_cfg = settings.god_rays;

    let work = |tr_start: usize, tr_end: usize| {
        let mut dir_x = [0.0f32; 256];
        let mut dir_y = [0.0f32; 256];
        let mut dir_z = [0.0f32; 256];
        let mut dists = [0.0f32; 256];
        let mut view_zs = [0.0f32; 256];
        let mut inscatter = [[0.0f32; 3]; 256];
        let mut trans = [1.0f32; 256];
        let mut tile_vols = Vec::with_capacity(32);

        for tr in tr_start..tr_end {
            let y0 = tr * 16;
            let y1 = (y0 + 16).min(h);
            for tc in 0..w.div_ceil(16) {
                let x0 = tc * 16;
                let x1 = (x0 + 16).min(w);
                let mut count = 0usize;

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
                        let rd = (h_far.truncate() / wf).normalize_or_zero();
                        let ray_d = if z_ndc > 1e-7 {
                            let hh = inv_clip_rel * Vec4::new(ndc_x, ndc_y, z_ndc, 1.0);
                            let wh = if hh.w.abs() < 1e-18 { 1e-18 } else { hh.w };
                            (hh.truncate() / wh).length()
                        } else {
                            eff_fog.sky_max_distance
                        };
                        dir_x[count] = rd.x;
                        dir_y[count] = rd.y;
                        dir_z[count] = rd.z;
                        dists[count] = ray_d;
                        view_zs[count] = (view_z_row.dot(rd) * ray_d).max(0.0);
                        count += 1;
                    }
                }

                // 1. Dual-layer analytic height fog in 4-wide SIMD.
                if (stages & STAGE_HEIGHT_FOG) != 0 {
                    let pkt = SimdRayPacket {
                        dir_x: &dir_x[..count],
                        dir_y: &dir_y[..count],
                        dir_z: &dir_z[..count],
                        dist: &dists[..count],
                    };
                    eval_height_fog_batch_simd(
                        &height_ctx,
                        &pkt,
                        &mut inscatter[..count],
                        &mut trans[..count],
                    );
                } else {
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
                            let mut qx = [dir_x[k]; 4];
                            let mut qy = [dir_y[k]; 4];
                            let mut qz = [dir_z[k]; 4];
                            let mut qt = [dists[k]; 4];
                            let lanes = k..k + rem;
                            qx[..rem].copy_from_slice(&dir_x[lanes.clone()]);
                            qy[..rem].copy_from_slice(&dir_y[lanes.clone()]);
                            qz[..rem].copy_from_slice(&dir_z[lanes.clone()]);
                            qt[..rem].copy_from_slice(&dists[lanes]);
                            let quad = LocalFogRayQuad {
                                origin: cam.eye,
                                dir_x: qx,
                                dir_y: qy,
                                dir_z: qz,
                                max_t: qt,
                            };
                            let taus = eval_local_fog_x4_simd(
                                &ext.volume,
                                &ext.inv_world,
                                ext.uniform_scale,
                                &quad,
                            );
                            let tvs = fast_exp_x4([-taus[0], -taus[1], -taus[2], -taus[3]]);
                            for lane in 0..rem {
                                let idx = k + lane;
                                if taus[lane] > 1e-5 {
                                    let tv = tvs[lane];
                                    let cov = 1.0 - tv;
                                    let mu = qx[lane] * sun.direction.x
                                        + qy[lane] * sun.direction.y
                                        + qz[lane] * sun.direction.z;
                                    let ph = hg_phase_scalar(mu, ext.volume.phase_g);
                                    let lit = (sun.radiance * ph + sun.sky * 0.55)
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

                // 3. Shadow-map raymarched God-Rays + 4. Software Froxel Grid + linear composite.
                let mut k = 0usize;
                for y in y0..y1 {
                    let v_uv = (y as f32 + 0.5) * inv_h;
                    let row_off = y * w;
                    for x in x0..x1 {
                        let u_uv = (x as f32 + 0.5) * inv_w;
                        let mut acc_l = Vec3::from(inscatter[k]);
                        let mut acc_t = trans[k];

                        if (stages & STAGE_GOD_RAYS) != 0 && eff_god_intensity > 0.0 {
                            let rd = Vec3::new(dir_x[k], dir_y[k], dir_z[k]);
                            let reach = dists[k].min(god_cfg.max_distance);
                            let steps = god_cfg.steps.clamp(4, 24);
                            let dt = reach / steps as f32;
                            let jitter = (((x * 73 + y * 151) & 15) as f32 + 0.5) * (1.0 / 16.0);
                            let ext_g = god_cfg.extinction.max(1e-4);
                            let mut lit_sum = 0.0f32;
                            let mut beam_t = 1.0f32;
                            for s_idx in 0..steps {
                                let t_cur = (s_idx as f32 + jitter) * dt;
                                let p_w = cam.eye + rd * t_cur;
                                let vis = shadow.map_or(1.0, |sm| {
                                    sm.visibility_oriented(p_w, sun.direction, sun.direction)
                                });
                                lit_sum += beam_t * vis * dt;
                                beam_t *= (-ext_g * dt).exp();
                            }
                            let mu = rd.dot(sun.direction);
                            let ph = height_ctx.phase.evaluate_scalar(mu);
                            acc_l += sun.radiance * (lit_sum * ext_g * ph * eff_god_intensity);
                        }

                        if froxel_on {
                            let (fl, ft) = froxel_ref.sample_trilinear(
                                u_uv,
                                v_uv,
                                view_zs[k].min(settings.froxel_fog.max_distance),
                            );
                            acc_l = fl + acc_l * ft;
                            acc_t *= ft;
                        }

                        let px_byte = (row_off + x) * 3;
                        // SAFETY: `(row_off + x) * 3 + 2 < pixels_ptr.len`, and each worker owns disjoint `y` rows.
                        unsafe {
                            let base_p = pixels_ptr.as_mut_ptr().add(px_byte);
                            let orig = srgb_to_linear([*base_p, *base_p.add(1), *base_p.add(2)]);
                            let composed = orig * acc_t + acc_l;
                            let out_rgb = srgb(composed);
                            *base_p = out_rgb[0];
                            *base_p.add(1) = out_rgb[1];
                            *base_p.add(2) = out_rgb[2];
                        }
                        k += 1;
                    }
                }
            }
        }
    };

    let worker_count = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(tile_rows.max(1));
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
    pub lfv_cull_scalar_ms: f64,
    pub lfv_cull_simd_ms: f64,
    pub lfv_cull_speedup: f64,
    pub lfv_dedup_hits: u32,
    pub froxel_integrate_scalar_ms: f64,
    pub froxel_integrate_simd_ms: f64,
    pub froxel_integrate_speedup: f64,
}

/// Run repeatable scalar-vs-SIMD micro-benchmarks for transcendentals, dual-layer height+Mie fog,
/// Filament-style 3-stage `Z->Y->X` LFV tile culling, and Hillaire 3D froxel integration.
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
    let t0 = Instant::now();
    for i in 0..n_tr {
        dst_s[i] = src[i].exp2() + erf_scalar(src[i]);
    }
    black_box(&dst_s);
    let tr_scalar_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut tmp = vec![0.0f32; n_tr];
    let t1 = Instant::now();
    fast_exp2_slice(&src, &mut tmp);
    fast_erf_slice(&src, &mut dst_v);
    for i in 0..n_tr {
        dst_v[i] += tmp[i];
    }
    black_box(&dst_v);
    let tr_simd_ms = t1.elapsed().as_secs_f64() * 1000.0;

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
    let t2 = Instant::now();
    eval_height_fog_batch_scalar(&ctx, &pkt, &mut out_l, &mut out_t);
    black_box((&out_l, &out_t));
    let hf_scalar_ms = t2.elapsed().as_secs_f64() * 1000.0;

    let t3 = Instant::now();
    eval_height_fog_batch_simd(&ctx, &pkt, &mut out_l, &mut out_t);
    black_box((&out_l, &out_t));
    let hf_simd_ms = t3.elapsed().as_secs_f64() * 1000.0;

    // 3. 256 Local Fog Volumes across 1280x720 (40x23 tiles) Filament 3-stage Z->Y->X culling (20 iters).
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
    let iters = 20u32;
    let t4 = Instant::now();
    for _ in 0..iters {
        culler_s.cull_tiles_scalar(&cam, 1280, 720, 5, &vols);
    }
    black_box(&culler_s.packed_tiles);
    let cull_scalar_ms = t4.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

    let t5 = Instant::now();
    for _ in 0..iters {
        culler_v.cull_tiles_simd(&cam, 1280, 720, 5, &vols);
    }
    black_box(&culler_v.packed_tiles);
    let cull_simd_ms = t5.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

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
    let t6 = Instant::now();
    for _ in 0..f_iters {
        grid.integrate_scalar();
    }
    black_box(&grid.integ_t);
    let fx_scalar_ms = t6.elapsed().as_secs_f64() * 1000.0 / f64::from(f_iters);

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
        lfv_cull_scalar_ms: cull_scalar_ms,
        lfv_cull_simd_ms: cull_simd_ms,
        lfv_cull_speedup: cull_scalar_ms / cull_simd_ms.max(1e-9),
        lfv_dedup_hits: culler_v.dedup_hits,
        froxel_integrate_scalar_ms: fx_scalar_ms,
        froxel_integrate_simd_ms: fx_simd_ms,
        froxel_integrate_speedup: fx_scalar_ms / fx_simd_ms.max(1e-9),
    }
}
