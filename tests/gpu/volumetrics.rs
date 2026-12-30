//! Fast automated mathematical, SIMD parity, closed-form integral, and GPU/software render
//! verification contracts for Vela's 5 volumetric & fog implementations.
#![cfg(feature = "lighting")]

use anyhow::Result;
use std::f32::consts::PI;
use vela::{
    lighting::{
        CameraSliceInput, FogSettings, FroxelFogConfig, LocalFogVolume, PhaseModel,
        PrecomputedPhase, SunLight,
        simd_fog::{
            LocalFogRayQuad, SimdHeightFogCtx, SimdRayPacket, eval_height_fog_batch_scalar,
            eval_height_fog_batch_simd, eval_local_fog_x4_simd, eval_phase_simd_x4, fast_erf_x4,
            fast_exp_x4, fast_exp2_x4, fast_log2_x4, fast_rsqrt_x4, phi1_neg_x4,
        },
        simd_fog_cull::{ExtractedFogVolume, FogVolumeTileCuller, SoftwareFroxelGrid},
        volumetric::{
            erf_scalar, eval_local_fog_optical_depth_scalar, froxel_depth_from_slice,
            froxel_slice_from_depth, phi1_neg_scalar,
        },
    },
    prelude::*,
};

#[test]
fn phi1_removable_singularity_continuity_and_f64_accuracy() {
    let samples = [
        -12.0f32, -2.5, -0.1, -1e-2, -9.9e-3, -1e-4, -1e-7, -1e-9, 0.0, 1e-9, 1e-7, 1e-4, 9.9e-3,
        1e-2, 0.1, 2.5, 12.0,
    ];
    for &u in &samples {
        let approx = phi1_neg_scalar(u);
        assert!(approx.is_finite(), "phi1({u}) must be finite");
        let ud = f64::from(u);
        let exact = if ud.abs() < 1e-8 {
            1.0 - 0.5 * ud + ud * ud / 6.0
        } else {
            (1.0 - (-ud).exp()) / ud
        } as f32;
        let rel = (approx - exact).abs() / exact.abs().max(1.0);
        assert!(
            rel < 1e-5,
            "phi1({u}): got {approx}, expected {exact} (rel err {rel})"
        );
    }
    // Check 4-wide SIMD lane parity around the singularity boundary.
    let quad = [-1e-6, 0.0, 9.5e-3, 1.5];
    let simd = phi1_neg_x4(quad);
    for i in 0..4 {
        let s = phi1_neg_scalar(quad[i]);
        assert!(
            (simd[i] - s).abs() < 1e-5,
            "phi1_neg_x4[{i}] mismatch: simd={} scalar={}",
            simd[i],
            s
        );
    }
}

#[test]
fn jendersie_deon_mie_and_all_phase_functions_normalize_to_one() {
    let models = [
        PhaseModel::Isotropic,
        PhaseModel::Rayleigh,
        PhaseModel::Schlick { g: 0.65 },
        PhaseModel::HenyeyGreenstein { g: 0.72 },
        PhaseModel::CornetteShanks { g: 0.60 },
        PhaseModel::DualLobeHg {
            g_forward: 0.78,
            g_backward: 0.35,
            weight_back: 0.25,
        },
        PhaseModel::JendersieDeonMie {
            droplet_diameter_um: 2.0,
        },
        PhaseModel::JendersieDeonMie {
            droplet_diameter_um: 4.5,
        },
        PhaseModel::JendersieDeonMie {
            droplet_diameter_um: 8.0,
        },
        PhaseModel::JendersieDeonMie {
            droplet_diameter_um: 15.0,
        },
        PhaseModel::JendersieDeonMie {
            droplet_diameter_um: 30.0,
        },
        PhaseModel::JendersieDeonMie {
            droplet_diameter_um: 48.0,
        },
    ];
    // Forward Mie lobes reach g = 0.99, a peak ~1e-4 wide in mu: a uniform 4096-step grid
    // misses up to 18 % of it. Midpoint rule in s with mu = 1 - 2 s^4 packs samples at mu = 1.
    let steps = 4096usize;
    let ds = 1.0 / steps as f64;
    for model in models {
        let pre = PrecomputedPhase::from_model(model);
        let mut integral = 0.0f64;
        for i in 0..steps {
            let s = (i as f64 + 0.5) * ds;
            let mu = 1.0 - 2.0 * s.powi(4);
            let p = pre.evaluate_scalar(mu as f32);
            assert!(
                p.is_finite() && p >= 0.0,
                "negative/NaN phase for {model:?}"
            );
            integral += f64::from(p) * 8.0 * s.powi(3) * ds;
        }
        let sphere_norm = 2.0 * f64::from(PI) * integral;
        assert!(
            (sphere_norm - 1.0).abs() < 1e-3,
            "phase {model:?} integral = {sphere_norm}, expected ~1.0"
        );

        // Verify SIMD 4-wide evaluation matches scalar.
        let mus = [-0.85, -0.1, 0.45, 0.92];
        let simd_vals = eval_phase_simd_x4(&pre, mus);
        for k in 0..4 {
            let sc = pre.evaluate_scalar(mus[k]);
            let rel = (simd_vals[k] - sc).abs() / sc.max(1e-4);
            assert!(
                rel < 1e-3,
                "SIMD phase mismatch for {model:?} at mu={}: simd={} scalar={}",
                mus[k],
                simd_vals[k],
                sc
            );
        }
    }
}

#[test]
fn closed_form_local_fog_volumes_match_riemann_raymarch() {
    let origin = Vec3::new(-3.2, 0.4, 8.5);
    let dir = (Vec3::new(0.6, -0.15, -0.5) - origin).normalize();
    let max_t = 25.0f32;
    let world = Affine3A::from_scale_rotation_translation(
        Vec3::splat(4.0),
        Quat::from_rotation_y(0.35),
        Vec3::new(0.2, 0.0, -0.4),
    );
    let inv_world = world.inverse();
    let steps = 2048usize;
    let dt = max_t / steps as f32;

    // 1. Quadratic sphere (radial only so point density integrates cleanly without coverage blend).
    let quad_vol = LocalFogVolume::sphere_quadratic(0.18, Vec3::ONE);
    let closed_quad =
        eval_local_fog_optical_depth_scalar(&quad_vol, &inv_world, 4.0, origin, dir, max_t);
    let mut riemann_quad = 0.0f64;
    for i in 0..steps {
        let p = origin + dir * ((i as f32 + 0.5) * dt);
        let u = inv_world.transform_point3(p);
        let r2 = u.length_squared();
        if r2 < 1.0 {
            riemann_quad += f64::from(0.75 * quad_vol.radial_density * (1.0 - r2)) * f64::from(dt);
        }
    }
    assert!(
        (f64::from(closed_quad) - riemann_quad).abs() < 5e-3,
        "SphereQuadratic closed={closed_quad} riemann={riemann_quad}"
    );

    // 2. Gaussian erf sphere.
    let gauss_vol = LocalFogVolume::sphere_gaussian(0.22, Vec3::ONE);
    let closed_gauss =
        eval_local_fog_optical_depth_scalar(&gauss_vol, &inv_world, 4.0, origin, dir, max_t);
    let mut riemann_gauss = 0.0f64;
    for i in 0..steps {
        let p = origin + dir * ((i as f32 + 0.5) * dt);
        let u = inv_world.transform_point3(p);
        let r2 = u.length_squared();
        if r2 < 1.0 {
            riemann_gauss +=
                f64::from(gauss_vol.radial_density * (-r2 * 9.0).exp()) * f64::from(dt);
        }
    }
    assert!(
        (f64::from(closed_gauss) - riemann_gauss).abs() < 5e-3,
        "SphereGaussian closed={closed_gauss} riemann={riemann_gauss}"
    );

    // 3. Oriented Box exponential height.
    let box_vol = LocalFogVolume::box_height(0.15, 1.3, Vec3::ONE);
    let closed_box =
        eval_local_fog_optical_depth_scalar(&box_vol, &inv_world, 4.0, origin, dir, max_t);
    let mut riemann_box = 0.0f64;
    for i in 0..steps {
        let p = origin + dir * ((i as f32 + 0.5) * dt);
        let u = inv_world.transform_point3(p);
        if u.x.abs() <= 1.0 && u.y.abs() <= 1.0 && u.z.abs() <= 1.0 {
            let d = box_vol.height_density
                * (-box_vol.height_falloff * (u.y - box_vol.height_offset)).exp();
            riemann_box += f64::from(d) * f64::from(dt);
        }
    }
    assert!(
        (f64::from(closed_box) - riemann_box).abs() < 8e-3,
        "OrientedBox closed={closed_box} riemann={riemann_box}"
    );

    // Verify 4-ray SIMD local fog kernel matches scalar across all 3 shapes.
    let ray_quad = LocalFogRayQuad {
        origin,
        dir_x: [dir.x; 4],
        dir_y: [dir.y; 4],
        dir_z: [dir.z; 4],
        max_t: [max_t; 4],
    };
    for (vol, expected) in [
        (quad_vol, closed_quad),
        (gauss_vol, closed_gauss),
        (box_vol, closed_box),
    ] {
        let simd = eval_local_fog_x4_simd(&vol, &inv_world, 4.0, &ray_quad);
        for (lane, got) in simd.into_iter().enumerate() {
            assert!(
                (got - expected).abs() < 1e-4,
                "SIMD LFV {:?} lane {lane}: got {got} expected {expected}",
                vol.shape,
            );
        }
    }
}

#[test]
fn froxel_packets_preserve_each_column_across_depth_planes() {
    let cfg = FroxelFogConfig::default();
    for cols in [1, 4, 7, 8, 9, 15, 16, 23] {
        let mut grid = SoftwareFroxelGrid::new();
        grid.resize(cols, 1, 7, cfg.z_params());
        for (i, scale) in grid.col_inv_cos.iter_mut().enumerate() {
            *scale = 1. + i as f32 * 0.02;
        }
        for (i, extinction) in grid.extinction.iter_mut().enumerate() {
            *extinction = [0., 1e-5, 0.1, 1., 5.][i % 5];
            grid.scatter_r[i] = 0.31;
            grid.scatter_g[i] = (i % 7) as f32 * 0.025;
            grid.scatter_b[i] = 0.002 * i as f32;
        }
        grid.integrate_scalar();
        let reference =
            [&grid.integ_r, &grid.integ_g, &grid.integ_b, &grid.integ_t].map(Clone::clone);
        grid.integrate_simd();
        for (plane, expected) in [&grid.integ_r, &grid.integ_g, &grid.integ_b, &grid.integ_t]
            .into_iter()
            .zip(reference)
        {
            for (&got, want) in plane.iter().zip(expected) {
                assert!(
                    (got - want).abs() < 1e-5 * want.max(1.),
                    "{cols} columns: {got} vs {want}"
                );
            }
        }
    }
}

#[test]
fn simd_transcendentals_height_fog_culler_and_froxel_parity() -> Result<()> {
    // 1. Transcendentals accuracy.
    let xs = [-10.5f32, -0.73, 0.0, 4.25];
    let e2 = fast_exp2_x4(xs);
    let ex = fast_exp_x4(xs);
    let er = fast_erf_x4([-2.1, -0.35, 0.0, 1.45]);
    let lg = fast_log2_x4([0.25, 1.0, 3.7, 64.0]);
    let rs = fast_rsqrt_x4([0.25, 1.0, 2.0, 16.0]);
    for i in 0..4 {
        let ref_e2 = xs[i].exp2();
        assert!((e2[i] - ref_e2).abs() / ref_e2.max(1e-6) < 1e-4);
        let ref_ex = xs[i].exp();
        assert!((ex[i] - ref_ex).abs() / ref_ex.max(1e-6) < 1e-5);
        let ref_er = erf_scalar([-2.1, -0.35, 0.0, 1.45][i]);
        assert!((er[i] - ref_er).abs() < 1e-5);
        let ref_lg = [0.25f32, 1.0, 3.7, 64.0][i].log2();
        assert!((lg[i] - ref_lg).abs() < 1e-4);
        let ref_rs = 1.0 / [0.25f32, 1.0, 2.0, 16.0][i].sqrt();
        assert!((rs[i] - ref_rs).abs() / ref_rs < 1e-5);
    }

    // 2. Dual-layer height fog SIMD vs scalar parity.
    let fog = FogSettings::dual_layer_valley(0.02, 2.0, 0.1, 14.0);
    let ctx = SimdHeightFogCtx::new(
        fog,
        5.0,
        Vec3::new(0.5, 0.6, -0.6).normalize(),
        Vec3::new(4.0, 3.5, 3.0),
        Vec3::new(0.3, 0.45, 0.7),
        0.0,
    );
    let n = 67usize;
    let mut dx = Vec::with_capacity(n);
    let mut dy = Vec::with_capacity(n);
    let mut dz = Vec::with_capacity(n);
    let mut dist = Vec::with_capacity(n);
    for i in 0..n {
        let d = Vec3::new((i as f32 * 0.17).sin(), (i as f32 * 0.23).cos() * 0.3, -1.0).normalize();
        dx.push(d.x);
        dy.push(d.y);
        dz.push(d.z);
        dist.push(2.0 + i as f32 * 4.5);
    }
    let pkt = SimdRayPacket {
        dir_x: &dx,
        dir_y: &dy,
        dir_z: &dz,
        dist: &dist,
    };
    let mut l_s = vec![[0.0; 3]; n];
    let mut t_s = vec![1.0; n];
    let mut l_v = vec![[0.0; 3]; n];
    let mut t_v = vec![1.0; n];
    eval_height_fog_batch_scalar(&ctx, &pkt, &mut l_s, &mut t_s);
    eval_height_fog_batch_simd(&ctx, &pkt, &mut l_v, &mut t_v);
    for i in 0..n {
        assert!(
            (t_s[i] - t_v[i]).abs() < 1e-4,
            "transmittance mismatch at {i}"
        );
        for c in 0..3 {
            assert!(
                (l_s[i][c] - l_v[i][c]).abs() < 1e-3,
                "inscatter mismatch at {i}[{c}]"
            );
        }
    }

    // 3. Check bit-exact parity between SIMD and scalar Z -> Y -> X tile culling.
    use vela::lighting::simd_fog_cull::{eval_plane_dots_simd, find_convex_x_span_simd};
    // A small plane offset must survive cancellation in the dot product in
    // both the four-wide loop and its scalar tail.
    let planes = [Vec4::new(1.0, 0.0, -1.0, 0.5); 5];
    let mut distances = [0.0; 5];
    eval_plane_dots_simd(&planes, Vec3::splat(16_777_216.0), &mut distances);
    assert_eq!(distances, [0.5; 5]);
    for width in [0, 3, 16, 17, 63, 64, 65, 127, 129] {
        for center in [-5., 0., 7., 63.5, 64., 128., 150.] {
            let planes: Vec<_> = (0..=width).map(|i| center - i as f32).collect();
            let mut hits = planes
                .windows(2)
                .enumerate()
                .filter_map(|(i, p)| (p[0] >= -1. && p[1] <= 1.).then_some(i));
            let expected = hits.next().map_or((width, 0), |first| {
                (first, hits.next_back().unwrap_or(first) + 1)
            });
            assert_eq!(find_convex_x_span_simd(&planes, 1.), expected);
        }
    }
    let proj = Camera::perspective(55.0, 0.1, 400.0).projection_matrix(16.0 / 9.0)?;
    let cam =
        CameraSliceInput::from_matrices(Affine3A::IDENTITY, proj, Vec3::ZERO, 0.1, 400.0, false);
    let mut vols = Vec::with_capacity(48);
    for i in 0..48usize {
        let xf = Affine3A::from_scale_rotation_translation(
            Vec3::splat(5.0),
            Quat::IDENTITY,
            Vec3::new(
                ((i % 8) as f32 - 3.5) * 9.0,
                ((i / 8) as f32 - 2.5) * 4.0,
                -20.0 - i as f32 * 2.0,
            ),
        );
        vols.push(ExtractedFogVolume::from_transform(
            LocalFogVolume::sphere_quadratic(0.1, Vec3::ONE),
            xf,
            Vec3::ZERO,
            i as u16,
        ));
    }
    vols.sort_unstable_by_key(|v| v.sort_key);
    let mut cs = FogVolumeTileCuller::new();
    let mut cv = FogVolumeTileCuller::new();
    // Grow each dimension past 128 tiles independently, then shrink both.
    for (width, height, shift) in [
        (4096, 360, 5),
        (4097, 360, 5),
        (640, 4097, 5),
        (3840, 2160, 4),
        (640, 360, 5),
    ] {
        cs.cull_tiles_scalar(&cam, width, height, shift, &vols);
        cv.cull_tiles_simd(&cam, width, height, shift, &vols);
        assert_eq!(
            cs.tile_masks, cv.tile_masks,
            "tile masks at {width}x{height}"
        );
        assert_eq!(
            cs.packed_tiles, cv.packed_tiles,
            "packed tiles at {width}x{height}"
        );
        assert_eq!(cs.dedup_hits, cv.dedup_hits, "dedup at {width}x{height}");
    }
    assert!(
        cv.dedup_hits > 0,
        "expected 2D horizontal/vertical deduplication hits"
    );

    // 4. Seamless Froxel [0..D_froxel] + Analytic ExcludeDistance [D_froxel..D_far] conservation!
    let mut homo = FogSettings::from_koschmieder_visibility(200.0, Vec3::new(0.4, 0.5, 0.6));
    homo.start_distance = 0.0;
    homo.sun_inscatter_intensity = 0.0;
    homo.sky_dissolve = 0.0;
    let fcfg = FroxelFogConfig {
        max_distance: 80.0,
        z_slices: 64,
        ..Default::default()
    };
    let mut grid = SoftwareFroxelGrid::new();
    grid.scatter_from_settings(&cam, &SunLight::default(), &homo, &fcfg, 320, 180);
    grid.integrate_simd();
    let zp = fcfg.z_params();
    let slice_check = froxel_slice_from_depth(zp, 40.0);
    assert!((froxel_depth_from_slice(zp, slice_check) - 40.0).abs() < 1e-3);
    let (_, t_near) = grid.sample_trilinear(0.5, 0.5, fcfg.max_distance);
    let far_ctx = SimdHeightFogCtx::new(
        homo,
        0.0,
        Vec3::Y,
        Vec3::ZERO,
        Vec3::ZERO,
        fcfg.max_distance,
    );
    let far_pkt = SimdRayPacket {
        dir_x: &[0.0],
        dir_y: &[0.0],
        dir_z: &[-1.0],
        dist: &[200.0],
    };
    let mut fl = [[0.0; 3]; 1];
    let mut ft = [1.0; 1];
    eval_height_fog_batch_scalar(&far_ctx, &far_pkt, &mut fl, &mut ft);
    let composed_t = t_near * ft[0];
    let exact_t = (-homo.layers[0].density * 200.0).exp();
    assert!(
        (composed_t - exact_t).abs() < 0.03,
        "handoff transmittance {composed_t} vs exact {exact_t} (t_near={t_near}, t_far={})",
        ft[0]
    );
    Ok(())
}

#[test]
#[cfg(any(
    feature = "software",
    all(feature = "gpu", not(target_arch = "wasm32"))
))]
fn weather_zone_and_software_gpu_volumetric_smoke() -> Result<()> {
    use vela::lighting::{
        LightingSettings, STAGE_ALL_WITH_VOLUMETRICS, WeatherZone, WeatherZoneShape,
    };
    let mut scene = Scene::new();
    scene.background = Vec3::new(0.12, 0.22, 0.38);
    let cam = scene
        .add("cam")
        .at(0.0, 3.0, 14.0)
        .look_at(Vec3::new(0.0, 2.0, -10.0))
        .with(Camera::perspective(55.0, 0.2, 300.0))
        .id();
    scene
        .add("sun")
        .at(20.0, 18.0, 15.0)
        .with(DirectionalLight::new(Vec3::ONE, 4.0));
    scene.add("floor").at(0.0, -0.5, -10.0).with(
        Mesh::new(
            Geometry::box_geometry(60.0, 1.0, 60.0)?,
            Vec3::new(0.3, 0.35, 0.28),
        )
        .as_static(),
    );
    scene.add("pillar").at(0.0, 3.0, -6.0).with(Mesh::new(
        Geometry::box_geometry(2.0, 6.0, 2.0)?,
        Vec3::new(0.6, 0.55, 0.5),
    ));
    scene
        .add("mist")
        .at(0.0, 2.0, -2.0)
        .scale(Vec3::splat(6.0))
        .with(LocalFogVolume::sphere_gaussian(
            0.14,
            Vec3::new(0.85, 0.9, 1.0),
        ));
    scene.add("zone").at(0.0, 3.0, 12.0).with(WeatherZone {
        shape: WeatherZoneShape::Sphere { radius: 15.0 },
        weight: 1.0,
        density_override: Some(0.04),
        color_override: Some(Vec3::new(0.35, 0.5, 0.65)),
        droplet_um_override: Some(18.0),
        god_ray_intensity_override: Some(1.2),
    });
    scene.update_world();

    let settings = LightingSettings {
        stages: STAGE_ALL_WITH_VOLUMETRICS,
        fog: FogSettings::dual_layer_valley(0.015, 1.0, 0.1, 10.0),
        ..LightingSettings::default()
    };

    // Software SIMD volumetric smoke test.
    #[cfg(feature = "software")]
    {
        let mut canvas = Canvas::new(160, 90)?;
        let mut scratch = vela::simd_volumetric::SoftwareVolumetricScratch::new();
        canvas.render_volumetric(&mut scene, cam, &settings, None, &mut scratch)?;
        let non_zero = canvas.pixels().iter().filter(|&&b| b > 0).count();
        assert!(
            non_zero > 1000,
            "software volumetric render produced blank image"
        );
    }

    // GPU wgpu volumetric smoke test (gracefully skips if no adapter is available).
    #[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
    {
        use vela::lighting::{STAGE_FROXEL_FOG, STAGE_GOD_RAYS, STAGE_HEIGHT_FOG, STAGE_LOCAL_FOG};
        if let Some(lease) = crate::support::lease() {
            let (device, queue, _pipelines) = lease.open()?;
            let format = vela::gpu::wgpu::TextureFormat::Rgba8UnormSrgb;
            // Resize across a workgroup boundary; the shaft pass must
            // use the rounded-down depth mip, not the ceil-sized AO grid.
            let tex = crate::support::target(&device, format, [163, 93]);
            let view = tex.create_view(&vela::gpu::wgpu::TextureViewDescriptor::default());
            let mut pipe =
                vela::lighting::LightingPipeline::new(&device, &queue, format, 160, 90, 512);
            for stages in [
                STAGE_HEIGHT_FOG,
                STAGE_HEIGHT_FOG | STAGE_GOD_RAYS,
                STAGE_HEIGHT_FOG | STAGE_LOCAL_FOG,
                STAGE_HEIGHT_FOG | STAGE_LOCAL_FOG | STAGE_FROXEL_FOG,
                STAGE_ALL_WITH_VOLUMETRICS,
            ] {
                pipe.settings = settings;
                pipe.settings.stages = vela::lighting::STAGE_ALL | stages;
                pipe.settings.fog.sky_fade_start = 100.;
                pipe.settings.fog.sun_angular_radius = 0.02;
                let filter = stages & STAGE_GOD_RAYS != 0;
                pipe.settings.hdr.edge_aa = filter;
                pipe.render(&queue, &mut scene, cam, &view)?;
                assert_eq!(pipe.renderer.vis_resolve.edge_aa, filter);
                if stages & STAGE_GOD_RAYS != 0 {
                    let rays = pipe.renderer.screen.fog.god_rays.as_ref();
                    assert_eq!(rays.map(|rays| rays.size), Some([81, 46]));
                }
            }
            device.poll(vela::gpu::wgpu::PollType::wait_indefinitely())?;
            assert!(pipe.extractor.telemetry.visible_fog_volumes >= 1);
            assert!(pipe.extractor.telemetry.active_froxels > 0);
            pipe.settings.set_stage(vela::lighting::STAGE_HDR, false);
            pipe.render(&queue, &mut scene, cam, &view)?;
            assert!(!pipe.renderer.vis_resolve.edge_aa);
            assert_eq!(
                pipe.renderer.active_stages & vela::lighting::STAGE_VOLUMETRICS,
                0
            );
        }
    }
    Ok(())
}

#[test]
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
fn height_fog_packs_curve_and_sky_dissolve() {
    use vela::lighting::{
        FogFalloffCurve, GodRayConfig,
        volumetric_layouts::{FogUniformInput, GpuFogUniform},
    };
    let mut fog = FogSettings::dual_layer_valley(0.02, 1.5, 0.1, 12.0);
    fog.curve = FogFalloffCurve::Gaussian;
    fog.sky_dissolve = 0.4;
    let uniform = GpuFogUniform::build(&FogUniformInput {
        fog,
        froxel: FroxelFogConfig::default(),
        god_rays: GodRayConfig::default(),
        eye_y: 2.0,
        clear_linear: Vec3::ZERO,
        froxel_dims: [16, 9, 32, 4],
        froxel_alloc: [16, 9],
        lfv_dims: [1, 1, 5, 0],
        active_vol_mask: 0,
        frame_index: 0,
        viewport: [160, 90],
        camera_near: 0.1,
        camera_far: 200.0,
        orthographic: false,
    });
    assert_eq!(size_of::<GpuFogUniform>(), 240);
    assert_eq!(
        std::mem::offset_of!(GpuFogUniform, curve_and_sky_dissolve),
        32
    );
    assert_eq!(std::mem::offset_of!(GpuFogUniform, inscatter_params), 48);
    assert_eq!(uniform.curve_and_sky_dissolve, [1.0, 0.4, 0.0, 0.0]);
}
