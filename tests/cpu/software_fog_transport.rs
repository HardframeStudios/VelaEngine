//! Optical depth, shadow and resolve regressions independent of GPU availability.
#![cfg(all(feature = "lighting", feature = "software"))]

use anyhow::Result;
use vela::{
    lighting::{
        CameraSliceInput, LightingSettings, STAGE_GOD_RAYS, STAGE_HEIGHT_FOG, SunLight,
        simd_fog::{
            HeightFogPaths, LocalFogRayQuad, ShaftRay, SimdHeightFogCtx, SimdRayPacket,
            SoftwareFogLighting, eval_height_fog_paths, eval_local_fog_clipped_x4,
        },
        simd_fog_cull::{ExtractedFogVolume, SoftwareFroxelGrid},
        volumetric::{INV_FOUR_PI, eval_local_fog_optical_depth_scalar, froxel_depth_from_slice},
    },
    prelude::*,
    simd_volumetric::SoftwareVolumetricScratch,
    software::{srgb, tonemap},
};

#[cfg(feature = "sunset-clouds")]
#[test]
fn sunset_clouds_preserve_the_horizon_and_filter_the_disk() {
    use vela::{lighting::SunsetClouds, simd_volumetric::sunset};
    for seeds in [[0, 1, 2, 3], [u32::MAX, 1 << 31, 1597334677, 3812015801]] {
        assert_eq!(sunset::hash_x4(seeds), sunset::hash_scalar(seeds));
    }
    let mut deck = SunsetClouds {
        offset: Vec2::new(4.3, 1.7),
        coverage: 0.,
    };
    let sun = SunLight {
        direction: Vec3::new(0., 0.4, -1.).normalize(),
        ..Default::default()
    };
    let sample = |ray, deck: SunsetClouds| sunset::sky(sun, ray, 0.014, deck.parameters());
    let disk = sample(sun.direction, deck);
    let horizon = sample(Vec3::NEG_Z, deck);
    assert!(horizon.x > horizon.y && horizon.y > horizon.z);
    deck.coverage = 1.;
    assert_eq!(sample(Vec3::NEG_Z, deck), horizon);
    assert!(sample(sun.direction, deck).length() < disk.length() * 0.01);
    deck.offset.x = f32::NAN;
    assert_eq!(deck.parameters(), [0.; 4]);
}

#[cfg(feature = "mip-blur")]
#[test]
fn weighted_mips_reject_near_color_and_fold_odd_edges() {
    use vela::{lighting::MipBlur, simd_volumetric::mip_blur::Pyramid};
    let config = MipBlur {
        start: 5.,
        end: 15.,
        max_lod: 8.,
    };
    assert_eq!(config.parameters(), [5., 0.1, 2., 0.]);
    for end in [0., 5., f32::NAN, f32::INFINITY] {
        assert_eq!(MipBlur { end, ..config }.parameters(), [0.; 4]);
    }
    let mut mips = Pyramid::default();
    for (w, h) in [(9, 5), (7, 7), (4, 4)] {
        mips.base = (0..w * h)
            .map(|i| {
                if i % w == 1 {
                    Vec4::X
                } else {
                    Vec4::new(0., (i % 2) as f32, 0., 2.)
                }
            })
            .collect();
        mips.base[w * h - 1] = Vec4::new(0., 0., 1., 1.5);
        let mut pixels = vec![0; 3 * w * h];
        mips.resolve(&mut pixels, w, h);
        assert_eq!(&pixels[3..6], &[255, 0, 0]);
        assert!(pixels[0] == 0 && pixels[1] > 0 && pixels[1] < 255);
        assert!(pixels[3 * w * h - 1] > 0);
        assert!(mips.quarter.iter().all(|p| p.x == 0.));
    }
}

#[cfg(feature = "aerial-perspective")]
#[test]
fn aerial_curve_preserves_contrast_without_a_flat_cutoff() {
    let mut fog = FogSettings {
        curve: FogFalloffCurve::Aerial,
        start_distance: 3.,
        max_opacity: 0.75,
        ..Default::default()
    };
    fog.layers[0].density = 0.1;
    let ctx = SimdHeightFogCtx::new(fog, 0., Vec3::Y, Vec3::ZERO, Vec3::ZERO, 0.);
    let rays = SimdRayPacket {
        dir_x: &[0.; 5],
        dir_y: &[0.; 5],
        dir_z: &[-1.; 5],
        dist: &[2., 13., 23., 43., 1000.],
    };
    let mut t = [0.; 5];
    eval_height_fog_paths::<true>(
        &ctx,
        &rays,
        &HeightFogPaths::default(),
        &mut [[0.; 3]; 5],
        &mut t,
    );
    for (actual, tau) in t.into_iter().zip([0_f32, 1., 2., 4., 99.7]) {
        assert!((actual - (0.25 + 0.75 * (-tau).exp())).abs() < 1e-5);
    }
}

#[test]
fn ellipsoid_optical_depth_is_additive_and_clipped_per_lane() {
    let vol = LocalFogVolume {
        radial_density: 0.3,
        height_density: 0.2,
        height_falloff: 0.0,
        ..Default::default()
    };
    let inv = Affine3A::from_scale(Vec3::new(0.5, 0.25, 1.0));
    let origin = -3.0 * Vec3::X;
    let depth = eval_local_fog_optical_depth_scalar(&vol, &inv, 4.0, origin, Vec3::X, 8.0);
    // Integral of 0.75*(1-x²) over the diameter is one; height density covers four metres.
    assert!((depth - 1.4).abs() < 1e-5);
    let q = LocalFogRayQuad {
        origin,
        dir_x: [1.0; 4],
        dir_y: [0.0; 4],
        dir_z: [0.0; 4],
        max_t: [8.0; 4],
    };
    let result = eval_local_fog_clipped_x4(&vol, &inv, &q, [0.0, 3.0, 5.0, 8.0]);
    for (got, want) in result.into_iter().zip([1.4, 0.7, 0.0, 0.0]) {
        assert!((got - want).abs() < 1e-5);
    }
    let bad = Affine3A::from_scale(Vec3::splat(f32::NAN));
    assert_eq!(
        eval_local_fog_optical_depth_scalar(&vol, &bad, 0.0, origin, Vec3::X, 8.0),
        0.0
    );
    assert_eq!(
        eval_local_fog_clipped_x4(&vol, &bad, &q, [0.0; 4]),
        [0.0; 4]
    );
    let collapsed =
        ExtractedFogVolume::from_transform(vol, Affine3A::from_scale(Vec3::ZERO), origin, 0);
    assert!(collapsed.inv_world.is_finite());
    assert_eq!(collapsed.bounding_radius, 0.0);
}

#[test]
pub fn altitude_survives_rebases_and_the_sky_ray_stays_finite() -> Result<()> {
    use vela::lighting::VolumetricExtractState;

    let mut scene = Scene::new();
    let mut settings = LightingSettings {
        stages: STAGE_HEIGHT_FOG,
        ..Default::default()
    };
    settings.fog.layers[0].height = 16.;
    settings.fog.layers[1].height = -1.;
    let projection = Camera::perspective(55., 0.1, 100.).projection_matrix(1.)?;
    let mut state = VolumetricExtractState::new();
    for y in [0., 16., -16., 0.] {
        scene.rebase_origin([0., y, 0.], 1.);
        let eye = Vec3::Y * (16. - y as f32);
        let camera = CameraSliceInput::from_matrices(
            Affine3A::from_translation(-eye),
            projection,
            eye,
            0.1,
            100.,
            false,
        );
        state.extract(&scene, &camera, &settings, 16, 16);
        let layers = state.effective_fog.layers;
        assert_eq!(eye.y - layers[0].height, 0.);
        assert_eq!(eye.y - layers[1].height, 17.);
    }
    for (distance, expected) in [
        (f32::NAN, 1.),
        (f32::NEG_INFINITY, 1.),
        (600., 600.),
        (f32::MAX, 1e9),
        (f32::INFINITY, 1e9),
    ] {
        settings.fog.sky_max_distance = distance;
        assert_eq!(settings.fog.sky_distance(), expected);
    }
    Ok(())
}

#[test]
fn integrated_edges_and_shadowed_octaves_survive_resize() -> Result<()> {
    let proj = Camera::perspective(55.0, 0.1, 100.0).projection_matrix(1.0)?;
    let cam =
        CameraSliceInput::from_matrices(Affine3A::IDENTITY, proj, Vec3::ZERO, 0.1, 100.0, false);
    let sun = SunLight {
        direction: Vec3::Y,
        radiance: Vec3::ONE,
        sky: Vec3::ZERO,
        ground: Vec3::ZERO,
        ..Default::default()
    };
    let fog = FogSettings {
        layers: [
            HeightFogLayer {
                density: 0.1,
                falloff: 0.2,
                ..Default::default()
            },
            HeightFogLayer::default(),
        ],
        phase: PhaseModel::Isotropic,
        inscatter_color: Vec3::ZERO,
        sun_inscatter_intensity: 1.0,
        ..Default::default()
    };
    let cfg = FroxelFogConfig {
        max_distance: 10.0,
        z_slices: 16,
        ..Default::default()
    };
    let mut grid = SoftwareFroxelGrid::new();
    let mut lighting = SoftwareFogLighting::new(&sun, &fog);
    lighting.visibility = Some(&|_| 0.0);
    grid.scatter_lit(&cam, &lighting, &cfg, 48, 48);
    grid.integrate_simd();
    assert_eq!(grid.sample_trilinear(0.5, 0.5, 10.0).0, Vec3::ZERO);
    lighting.visibility = Some(&|_| 0.25);
    grid.scatter_lit(&cam, &lighting, &cfg, 16, 16);
    grid.integrate_simd();
    assert_eq!(grid.sample_trilinear(0.5, 0.5, 0.0), (Vec3::ZERO, 1.0));
    let beam = 0.25 * (-0.5_f32).exp();
    for edge in [1.0, 5.0, 16.0] {
        let depth = froxel_depth_from_slice(cfg.z_params(), edge);
        let (l, t) = grid.sample_trilinear(0.5, 0.5, depth);
        assert!((t - (-0.1 * depth).exp()).abs() < 1e-5);
        assert!((l.x - (1.0 - t) * INV_FOUR_PI * (beam + 0.5 * beam.sqrt())).abs() < 1e-5);
    }
    Ok(())
}

#[test]
fn shafts_replace_analytic_sun_without_repeating_extinction() {
    let sun = SunLight {
        direction: Vec3::Y,
        radiance: Vec3::ONE,
        ..Default::default()
    };
    let fog = FogSettings {
        layers: [
            HeightFogLayer {
                density: 0.1,
                falloff: 0.2,
                ..Default::default()
            },
            HeightFogLayer::default(),
        ],
        phase: PhaseModel::Isotropic,
        inscatter_color: Vec3::ZERO,
        sun_inscatter_intensity: 1.0,
        sun_inscatter_start: 0.0,
        ..Default::default()
    };
    let light = SoftwareFogLighting::new(&sun, &fog);
    let mut ctx = SimdHeightFogCtx::new(fog, 0.0, sun.direction, sun.radiance, Vec3::ZERO, 0.0);
    ctx.shaft_end = 12.0;
    let cfg = GodRayConfig {
        max_distance: 12.0,
        steps: 64,
        intensity: 1.0,
        ..Default::default()
    };
    let ray = ShaftRay {
        origin: Vec3::ZERO,
        dir: Vec3::NEG_Z,
        start: 5.0,
        end: 20.0,
        jitter: 0.5,
        shared_fog: true,
    };
    let (source, _) = ray.integrate(&light, &cfg, &ctx.phase);
    let pkt = SimdRayPacket {
        dir_x: &[0.0; 5],
        dir_y: &[0.0; 5],
        dir_z: &[-1.0; 5],
        dist: &[20.0; 5],
    };
    let paths = HeightFogPaths {
        exclude: &[5.0; 5],
        shafts: &[source; 5],
        ..Default::default()
    };
    let mut l = [[0.0; 3]; 5];
    let mut t = [0.0; 5];
    eval_height_fog_paths::<true>(&ctx, &pkt, &paths, &mut l, &mut t);
    let expected = (-1.5_f32).exp();
    for i in 0..5 {
        assert!((t[i] - expected).abs() < 1e-5);
        assert!((l[i][0] - (1.0 - expected) * INV_FOUR_PI * (-0.5_f32).exp()).abs() < 1e-5);
    }
}

#[test]
fn standalone_shafts_attenuate_hdr_before_tonemap() -> Result<()> {
    let mut scene = Scene::new();
    scene.background = Vec3::splat(4.0);
    let camera = scene
        .add("eye")
        .with(Camera::perspective(55.0, 0.1, 100.0))
        .id();
    let mut settings = LightingSettings {
        stages: STAGE_GOD_RAYS,
        god_rays: GodRayConfig {
            extinction: 0.2,
            max_distance: 10.0,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut canvas = Canvas::new(1, 1)?;
    let mut scratch = SoftwareVolumetricScratch::new();
    canvas.render_volumetric(&mut scene, camera, &settings, None, &mut scratch)?;
    let expected = srgb(tonemap(scene.background * (-2.0_f32).exp()));
    assert_eq!(canvas.pixels(), &expected);
    settings.stages |= STAGE_HEIGHT_FOG;
    canvas.render_volumetric(&mut scene, camera, &settings, None, &mut scratch)?;
    assert_eq!(canvas.pixels(), &srgb(tonemap(scene.background)));
    Ok(())
}

#[test]
fn voxelized_box_crossing_handoff_is_counted_once() -> Result<()> {
    use vela::lighting::{DebugView, STAGE_FROXEL_FOG, STAGE_LOCAL_FOG};
    let mut scene = Scene::new();
    let camera = scene
        .add("eye")
        .with(Camera::perspective(55.0, 0.1, 100.0))
        .id();
    scene
        .add("box")
        .at(0.0, 0.0, -10.0)
        .scale(Vec3::splat(10.0))
        .with(LocalFogVolume::box_height(0.05, 0.0, Vec3::ONE));
    let settings = LightingSettings {
        stages: STAGE_LOCAL_FOG | STAGE_FROXEL_FOG,
        debug_view: DebugView::FogTransmittance,
        froxel_fog: FroxelFogConfig {
            max_distance: 10.0,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut canvas = Canvas::new(1, 1)?;
    let mut scratch = SoftwareVolumetricScratch::new();
    canvas.render_volumetric(&mut scene, camera, &settings, None, &mut scratch)?;
    let (_, near_t) = scratch.froxel_grid.sample_trilinear(0.5, 0.5, 10.0);
    assert!((near_t - (-0.5_f32).exp()).abs() < 1e-5);
    assert_eq!(
        canvas.pixels(),
        &srgb(tonemap(Vec3::splat((-1.0_f32).exp())))
    );
    Ok(())
}

#[test]
fn height_fog_simd_matches_scalar_across_tails_masks_and_visibility() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    for (curve, cutoff, sun_dir, falloff) in [
        (
            FogFalloffCurve::Exponential,
            60.0,
            Vec3::new(0.4, 0.7, -0.5),
            0.11,
        ),
        (
            FogFalloffCurve::Gaussian,
            60.0,
            Vec3::new(0.4, 0.7, -0.5),
            0.11,
        ),
        (
            FogFalloffCurve::Linear,
            80.0,
            Vec3::new(0.4, 0.7, -0.5),
            0.11,
        ),
        (
            FogFalloffCurve::Exponential,
            60.0,
            Vec3::new(0.0, -0.5, 0.0),
            0.11,
        ),
        (
            FogFalloffCurve::Exponential,
            60.0,
            Vec3::new(0.4, 0.7, -0.5),
            0.0,
        ),
    ] {
        let mut fog = FogSettings::dual_layer_valley(0.015, 2.0, 0.11, 12.0);
        fog.curve = curve;
        fog.cutoff_distance = cutoff;
        fog.layers[0].falloff = falloff;
        let mut ctx = SimdHeightFogCtx::new(
            fog,
            6.0,
            sun_dir,
            Vec3::new(4.0, 3.0, 2.0),
            Vec3::new(0.3, 0.5, 0.8),
            0.0,
        );
        ctx.shaft_end = 5.0;
        // At 32 rays even the shortest optional stream (shafts) fills an AVX2 packet.
        for n in (1..=17usize).chain([32, 33]) {
            let mut dx = Vec::with_capacity(n);
            let mut dy = Vec::with_capacity(n);
            let mut dz = Vec::with_capacity(n);
            let mut dist = Vec::with_capacity(n);
            for i in 0..n {
                let f = i as f32 / 17.0;
                let d =
                    Vec3::new(f - 0.45, (f * 5.7).sin() * 0.7, -1.0 + f * 0.2).normalize_or_zero();
                dx.push(d.x);
                dy.push(d.y);
                dz.push(d.z);
                dist.push(if i % 5 == 0 {
                    15.0
                } else if i % 5 == 1 {
                    80.0
                } else {
                    5.0 + f * 70.0
                });
            }
            let rays = SimdRayPacket {
                dir_x: &dx,
                dir_y: &dy,
                dir_z: &dz,
                dist: &dist,
            };
            let origins: Vec<Vec3> = (0..n / 2 + 1)
                .map(|i| Vec3::new(i as f32 * 0.3, 4.0 + i as f32 * 0.25, -(i as f32) * 0.2))
                .collect();
            let exclude: Vec<f32> = (0..(n / 3).max(1))
                .map(|i| if i % 4 == 0 { 14.0 } else { 2.0 + i as f32 })
                .collect();
            let shafts: Vec<Vec3> = (0..(n / 4).max(1))
                .map(|i| Vec3::new(i as f32 * 0.1, 0.2, -(i as f32) * 0.05))
                .collect();
            let calls = AtomicUsize::new(0);
            let visibility = |p: Vec3| {
                calls.fetch_add(1, Ordering::Relaxed);
                (0.5 + 0.4 * (p.x * 0.7 + p.y * 0.4 + p.z * 0.2).sin()).clamp(0.0, 1.0)
            };
            let paths = HeightFogPaths {
                origins: &origins,
                exclude: &exclude,
                visibility: Some(&visibility),
                shafts: &shafts,
            };
            let mut simd_l = vec![[0.0f32; 3]; n];
            let mut simd_t = vec![1.0f32; n];
            let mut scalar_l = vec![[0.0f32; 3]; n];
            let mut scalar_t = vec![1.0f32; n];
            eval_height_fog_paths::<true>(&ctx, &rays, &paths, &mut simd_l, &mut simd_t);
            let simd_calls = calls.swap(0, Ordering::Relaxed);
            eval_height_fog_paths::<false>(&ctx, &rays, &paths, &mut scalar_l, &mut scalar_t);
            let scalar_calls = calls.swap(0, Ordering::Relaxed);
            assert_eq!(simd_calls, scalar_calls, "n={n} curve={curve:?}");
            for i in 0..n {
                assert!(
                    (simd_t[i] - scalar_t[i]).abs() <= 2e-5,
                    "n={n} i={i} curve={curve:?} transmittance {} vs {}",
                    simd_t[i],
                    scalar_t[i]
                );
                for c in 0..3 {
                    let want = scalar_l[i][c];
                    assert!(
                        (simd_l[i][c] - want).abs() <= 2e-5 * (1.0 + want.abs()),
                        "n={n} i={i} c={c} curve={curve:?} inscatter {} vs {want}",
                        simd_l[i][c]
                    );
                }
            }
        }
    }
}

#[test]
fn height_fog_infinite_ray_with_dark_sun_stays_finite() {
    let mut fog = FogSettings::dual_layer_valley(0.015, 2.0, 0.11, 12.0);
    fog.cutoff_distance = 0.0;
    let ctx = SimdHeightFogCtx::new(
        fog,
        6.0,
        Vec3::new(0.0, -0.5, 0.0),
        Vec3::new(4.0, 3.0, 2.0),
        Vec3::new(0.3, 0.5, 0.8),
        0.0,
    );
    let dx = [0.0f32; 9];
    let dy = [-0.2f32; 9];
    let dz = [-0.98f32; 9];
    let dist = [f32::INFINITY; 9];
    let rays = SimdRayPacket {
        dir_x: &dx,
        dir_y: &dy,
        dir_z: &dz,
        dist: &dist,
    };
    let vis = |_p: Vec3| 0.75f32;
    for visibility in [None, Some(&vis as &(dyn Fn(Vec3) -> f32 + Sync))] {
        let paths = HeightFogPaths {
            visibility,
            ..Default::default()
        };
        let mut simd_l = [[0.0f32; 3]; 9];
        let mut simd_t = [1.0f32; 9];
        let mut scalar_l = [[0.0f32; 3]; 9];
        let mut scalar_t = [1.0f32; 9];
        eval_height_fog_paths::<true>(&ctx, &rays, &paths, &mut simd_l, &mut simd_t);
        eval_height_fog_paths::<false>(&ctx, &rays, &paths, &mut scalar_l, &mut scalar_t);
        for i in 0..9 {
            assert!(simd_t[i].is_finite(), "transmittance NaN at {i}");
            assert!((simd_t[i] - scalar_t[i]).abs() <= 1e-5);
            for c in 0..3 {
                assert!(simd_l[i][c].is_finite(), "inscatter NaN at {i}[{c}]");
                assert!((simd_l[i][c] - scalar_l[i][c]).abs() <= 1e-5);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        use vela::lighting::simd_fog_cull::integrate_plane_avx2;
        let inv_cos = [1.0f32; 16];
        let short = [0.5f32; 4];
        let src = [1.0f32; 8];
        let mut dst = [[0.0f32; 8]; 4];
        let [dr, dg, db, dt] = dst.each_mut();
        // A non-empty `prev` shorter than one AVX2 packet must integrate 0 packets,
        // never misinterpret the plane as plane 0 or panic out of bounds.
        let done = unsafe {
            integrate_plane_avx2(
                0.5,
                &inv_cos,
                [&short; 4],
                [&src; 4],
                [dr.as_mut_slice(), dg, db, dt],
            )
        };
        assert_eq!(done, 0);
        assert_eq!(dst, [[0.0f32; 8]; 4]);
    }
}
