#[path = "../../examples/garden_sim/budget.rs"]
pub mod budget;

use anyhow::Result;
use std::time::Duration;
use vela::{
    lighting::{
        CameraSliceInput, FogSettings, FroxelFogConfig, GpuLocalLight, HeightFogLayer,
        LocalFogVolume, LocalLight, NeuralLighting, PassTimings, STAGE_HEIGHT_FOG, SunLight,
        glam::{Affine3A, Mat4, Vec3},
        gpu::GpuFogUniform,
        neural::{
            Medium, Sample,
            field::{Frame, Grid, INPUT_FIELDS, Sampler, incident},
            transport::{MODEL, Recovery},
        },
        simd_fog_cull::ExtractedFogVolume,
    },
    onnx::{CPU_PROVIDER, Endpoint, Runtime, Target, half::f16},
    prelude::Camera,
};

pub fn frame(grid: Grid) -> Result<Frame> {
    Ok(Frame {
        scene: None,
        camera: CameraSliceInput::from_matrices(
            Affine3A::IDENTITY,
            Camera::perspective(60., 0.1, 100.).projection_matrix(1.)?,
            Vec3::ZERO,
            0.1,
            100.,
            false,
        ),
        fog: FogSettings {
            inscatter_color: Vec3::ZERO,
            sun_inscatter_start: 0.,
            ..Default::default()
        },
        grid: grid.resample(FroxelFogConfig {
            max_distance: 32.,
            ..Default::default()
        }),
        sun: SunLight {
            direction: Vec3::Y,
            radiance: Vec3::ZERO,
            sky: Vec3::ZERO,
            ground: Vec3::ZERO,
            source_radius: 0.,
        },
        lights: 0,
        volumes: 0,
        time: Duration::ZERO,
        stages: STAGE_HEIGHT_FOG,
    })
}

#[test]
fn arbitrary_grids_validate_the_tensor_contract_and_camera_history() -> Result<()> {
    let grid = Grid::from_shapes(&[1, 288, 5, 9], &[1, 64, 5, 9])?;
    assert_eq!(grid.cells(), 720);
    for bad in [
        &[1, 288, 9, 5],
        &[1, 287, 5, 9],
        &[1, 288, 0, 9],
        &[1, 288, i64::MAX, 9],
    ] {
        assert!(Grid::from_shapes(bad, &[1, 64, 5, 9]).is_err());
    }
    let old = frame(grid)?;
    let options = NeuralLighting::default();
    assert!(old.accepts(&old, &options));
    let mut new = old;
    new.camera.eye.z += options.max_translation + 1.;
    assert!(!new.accepts(&old, &options));
    new = old;
    new.camera.forward = Vec3::X;
    assert!(!new.accepts(&old, &options));
    new = old;
    new.lights += 1;
    assert!(new.accepts(&old, &options));
    new.volumes += 1;
    assert!(new.accepts(&old, &options));
    assert!(old.accepts(&new, &options));
    new.scene = std::num::NonZeroU32::new(1);
    assert!(!new.accepts(&old, &options));
    new = old;
    new.stages = 0;
    assert!(!new.accepts(&old, &options));
    new = old;
    new.grid.max_distance *= 2.;
    assert!(!new.accepts(&old, &options));
    new = old;
    new.camera.projection.x_axis.x *= 2.;
    assert!(!new.accepts(&old, &options));
    new = old;
    new.camera.orthographic = true;
    assert!(!new.accepts(&old, &options));
    new = old;
    new.sun.radiance = Vec3::ONE;
    assert!(!new.accepts(&old, &options));
    new = old;
    new.time = options.max_age;
    assert!(new.accepts(&old, &options));
    assert!(!old.accepts(&new, &options));
    new.time = options.max_age + Duration::from_millis(1);
    assert!(!new.accepts(&old, &options));
    Ok(())
}

#[test]
fn fast_pan_stays_native_until_the_camera_slows_or_stops() -> Result<()> {
    let mut view = frame(Grid::from_shapes(&[1, 288, 5, 9], &[1, 64, 5, 9])?)?;
    let options = NeuralLighting::default();
    let worker = Duration::from_millis(12);
    let mut gate = Recovery::new(&view);
    for i in 1..=120 {
        view.time = Duration::from_millis(i * 16);
        view.camera.forward =
            Mat4::from_rotation_y((i as f32 * 3.).to_radians()).transform_vector3(Vec3::NEG_Z);
        assert!(!gate.ready(&view, &options, worker));
    }
    view.time += Duration::from_millis(16);
    assert!(gate.ready(&view, &options, worker));

    let mut gate = Recovery::new(&view);
    view.camera.eye.x += 0.1;
    view.time += Duration::from_millis(30);
    assert!(!gate.ready(&view, &options, worker));
    view.time += Duration::from_millis(50);
    assert!(gate.ready(&view, &options, worker));
    // A slower worker needs a longer stable interval even with uncapped submissions.
    let uncapped = NeuralLighting {
        update_hz: 0,
        ..options
    };
    assert!(!gate.ready(&view, &uncapped, Duration::from_millis(55)));
    view.time += Duration::from_millis(30);
    assert!(gate.ready(&view, &uncapped, Duration::from_millis(55)));
    Ok(())
}

#[test]
fn delayed_volume_tracks_the_same_world_point_in_both_projections() -> Result<()> {
    let eye = Vec3::new(11., 4., -5.);
    let now_eye = eye + Vec3::new(0.3, -0.15, 0.1);
    let point = Vec3::new(12., 5., -12.);
    for (camera, ortho) in [
        (Camera::perspective(60., 0.1, 100.), false),
        (Camera::orthographic(8., 0.1, 100.), true),
    ] {
        let projection = camera.projection_matrix(1.7)?;
        let old = CameraSliceInput::from_matrices(
            Affine3A::from_rotation_y(-0.18) * Affine3A::from_translation(-eye),
            projection,
            eye,
            0.1,
            100.,
            ortho,
        );
        let now = CameraSliceInput::from_matrices(
            Affine3A::from_rotation_y(-0.07) * Affine3A::from_translation(-now_eye),
            projection,
            now_eye,
            0.1,
            100.,
            ortho,
        );
        let fog = GpuFogUniform {
            vol_flags: [0, 0, 1, 0],
            ..Default::default()
        };
        assert_eq!(fog.with_volume_camera(None, &now).vol_flags[2], 1);
        assert_eq!(fog.with_volume_camera(Some(&now), &now).vol_flags[2], 1);
        let packed = fog.with_volume_camera(Some(&old), &now);
        assert_eq!(packed.vol_flags[2], 3);
        let projected =
            Mat4::from_cols_array_2d(&packed.froxel_from_eye) * (point - now_eye).extend(1.);
        let mut expected = projection * Mat4::from(old.view) * point.extend(1.);
        expected.z = (point - eye).dot(old.forward);
        assert!(
            projected.abs_diff_eq(expected, 1e-5),
            "{projected} != {expected}"
        );
    }
    Ok(())
}

#[test]
fn garden_budget_only_counts_fresh_samples_from_the_active_resolution() {
    let mut budget = budget::Budget::default();
    let display = [2940, 1674];
    let mut timing = PassTimings {
        active_ms: Some(40.),
        extent: display,
        ..Default::default()
    };
    for _ in 0..30 {
        budget.update(display, 720, &timing);
    }
    assert_eq!(budget.extent(display), display);
    for i in 1..=16 {
        timing.sample_seq = i;
        timing.reallocated = true;
        budget.update(display, 720, &timing);
    }
    assert_eq!(budget.extent(display), display);
    timing.reallocated = false;
    for i in 17..=60 {
        timing.sample_seq = i;
        budget.update(display, 720, &timing);
    }
    // After one change all remaining samples belong to the old extent.
    assert_eq!(budget.controller.resize_count, 1);
    for i in 61..=100 {
        timing.sample_seq = i;
        timing.extent = budget.extent(display);
        budget.update(display, 720, &timing);
    }
    assert_eq!(budget.extent(display), [1470, 837]);
    let small = [1280, 720];
    timing.extent = small;
    for i in 101..=140 {
        timing.sample_seq = i;
        budget.update(small, 720, &timing);
    }
    assert_eq!(budget.extent(small), small);
    budget.update(display, 720, &PassTimings::default());
    assert_eq!(budget.extent(display), display);
}

#[test]
fn point_spot_and_one_sided_rect_do_not_require_a_sun() {
    let sample = Sample {
        position: Vec3::ZERO,
        ray: Vec3::NEG_Z,
        time: Duration::ZERO,
    };
    let p = Vec3::Y * 2.;
    let point = LocalLight::point(Vec3::X, 4.).pack_gpu(p, Vec3::Y, Affine3A::IDENTITY);
    let spot = |dir| LocalLight::spot(Vec3::Y, 4., 0.2, 0.3).pack_gpu(p, dir, Affine3A::IDENTITY);
    let rect = |dir| GpuLocalLight::pack_rect_area(p, dir, Vec3::X, Vec3::Z, 1., 1., 4.);
    let (rgb, path) = incident(
        &[point, spot(Vec3::NEG_Y), rect(Vec3::NEG_Y)],
        sample,
        1.,
        0.,
    );
    assert!(rgb.min_element() > 0. && (path - 2.).abs() < 1e-5);
    assert_eq!(
        incident(&[spot(Vec3::X), rect(Vec3::Y)], sample, 1., 0.).0,
        Vec3::ZERO
    );
    let far = Sample {
        position: Vec3::Y * 8.,
        ..sample
    };
    assert_eq!(incident(&[point], far, 1., 0.).0, Vec3::ZERO);
}

#[test]
fn moving_media_and_procedural_light_use_world_space() -> Result<()> {
    let grid = Grid {
        width: 3,
        height: 3,
        depth: 16,
    };
    let mut frame = frame(grid)?;
    let n = grid.cells();
    let mut sampler = Sampler::new(grid);
    let options = NeuralLighting::default();
    let plume = |volume, scale| {
        ExtractedFogVolume::from_transform(
            volume,
            Affine3A::from_scale_rotation_translation(
                scale,
                glam::Quat::IDENTITY,
                Vec3::new(0., 0., -4.),
            ),
            Vec3::ZERO,
            0,
        )
    };
    let smoke = plume(LocalFogVolume::smoke(0.5), Vec3::splat(3.));
    let steam = plume(LocalFogVolume::steam(0.5), Vec3::splat(3.));
    sampler.fill(&frame, &[], &[smoke], &options);
    let densest = sampler.input[..n]
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i);
    assert!(sampler.input[densest] > f16::ZERO);
    let dark = sampler.input[n + densest];
    sampler.fill(&frame, &[], &[steam], &options);
    assert!(sampler.input[n + densest] > dark);
    let collapsed = plume(LocalFogVolume::steam(0.5), Vec3::ZERO);
    let analytic = ExtractedFogVolume {
        volume: LocalFogVolume {
            voxelize_into_froxels: false,
            ..steam.volume
        },
        ..steam
    };
    sampler.fill(&frame, &[], &[collapsed, analytic], &options);
    assert!(sampler.input.iter().all(|v| *v == f16::ZERO));
    frame.camera.orthographic = true;
    frame.camera.projection = Camera::orthographic(6., 0.1, 100.).projection_matrix(1.)?;
    frame.sun.radiance = Vec3::ONE;
    let field = options.with_field(|s| Medium {
        density: if s.position.x > 0. { 0.04 } else { 0. },
        illumination: Vec3::X,
        emission: Vec3::Y,
        sun_visibility: 0.,
        ..Default::default()
    });
    sampler.fill(&frame, &[], &[], &field);
    assert_eq!(sampler.input[0], f16::ZERO);
    assert!(sampler.input[2] > f16::ZERO);
    assert_eq!(sampler.input[7 * n + 2], f16::ONE);
    assert_eq!(sampler.input[5 * n + 2], f16::ONE);
    assert_eq!(sampler.input[14 * n + 2], f16::ZERO);
    frame.fog.layers[0].density = 0.1;
    sampler.fill(&frame, &[], &[], &NeuralLighting::default());
    assert!(sampler.input[14 * n] > f16::ZERO);
    frame.stages = 0;
    sampler.fill(&frame, &[], &[], &NeuralLighting::default());
    assert!(sampler.input.iter().all(|v| *v == f16::ZERO));
    Ok(())
}

#[test]
fn embedded_graph_integrates_every_prefix_and_rejects_wrong_devices() -> Result<()> {
    if std::env::var_os("ORT_DYLIB_PATH").is_none() {
        eprintln!("set ORT_DYLIB_PATH to exercise the native ONNX Runtime");
        return Ok(());
    }
    let rt = Runtime::shared()?;
    let absent = Endpoint {
        kind: "NPU".into(),
        provider: "NonexistentEP".into(),
        vendor: String::new(),
        id: 0,
    };
    assert!(rt.from_bytes(MODEL, Target::Exact(absent)).is_err());
    assert!(rt.from_bytes(MODEL, Target::Cpu)?.fixed::<f32>().is_err());
    let mut worker = rt.from_bytes(MODEL, Target::Cpu)?.worker::<f16>()?;
    assert_eq!(worker.endpoint.provider, CPU_PROVIDER);
    let grid = Grid::from_shapes(&worker.input_shape, &worker.output_shape)?;
    let n = grid.cells();
    assert!(worker.try_submit(5, |input| {
        input[..n].fill(f16::from_f32(0.025));
        input[n..4 * n].fill(f16::ONE);
        input[4 * n..5 * n].fill(f16::from_f32(0.5));
        input[11 * n..12 * n].fill(f16::ONE);
        input[13 * n..14 * n].fill(f16::from_f32(0.4));
        input[16 * n..17 * n].fill(f16::ONE);
        input[17 * n..].fill(f16::from_f32(1.2));
    })?);
    let result = worker.wait()?;
    assert_eq!(result.tick, 5);
    for z in 0..grid.depth {
        let i = z * grid.width * grid.height;
        let t = (-0.025 * (z + 1) as f32).exp();
        let reference = [
            0.5 * (1. - t),
            (-0.4f32).exp() * (1. - t),
            (-1.2f32).exp() * (1. - t),
            t,
        ];
        for (channel, expected) in reference.into_iter().enumerate() {
            let got = result.output[i + channel * n].to_f32();
            assert!(
                (got - expected).abs() < 0.004,
                "slice {z}, channel {channel}: {got} vs {expected}"
            );
        }
    }
    Ok(())
}

pub fn test_frame(grid: Grid, eye: Vec3, aspect: f32) -> Result<Frame> {
    Ok(Frame {
        scene: None,
        camera: CameraSliceInput::from_matrices(
            Affine3A::from_translation(-eye),
            Camera::perspective(60., 0.1, 1000.).projection_matrix(aspect)?,
            eye,
            0.1,
            1000.,
            false,
        ),
        fog: FogSettings {
            layers: [
                HeightFogLayer {
                    density: 0.02,
                    height: 1.,
                    falloff: 0.08,
                    albedo: Vec3::ONE,
                },
                HeightFogLayer::default(),
            ],
            inscatter_color: Vec3::new(0.42, 0.54, 0.72),
            sun_inscatter_intensity: 0.8,
            sun_inscatter_start: 0.,
            ..Default::default()
        },
        grid: grid.resample(FroxelFogConfig {
            max_distance: 160.,
            ..Default::default()
        }),
        sun: SunLight::default(),
        lights: 0,
        volumes: 0,
        time: Duration::ZERO,
        stages: STAGE_HEIGHT_FOG,
    })
}

#[test]
fn high_altitude_subnormal_height_fog_produces_zero_nans_or_infs() -> Result<()> {
    let grid = Grid {
        width: 80,
        height: 45,
        depth: 64,
    };
    assert_eq!(INPUT_FIELDS * grid.cells(), 4_147_200);
    let mut frame = test_frame(grid, Vec3::new(0., 5000., 0.), 16. / 9.)?;
    frame.fog.layers[0] = HeightFogLayer {
        density: 1e-4,
        height: 0.,
        falloff: 0.08,
        albedo: Vec3::ONE,
    };

    let mut sampler = Sampler::new(grid);
    let options = NeuralLighting::default();
    sampler.fill(&frame, &[], &[], &options);

    assert_eq!(sampler.input.len(), 4_147_200);
    let non_finite = sampler.input.iter().filter(|v| !v.is_finite()).count();
    assert_eq!(
        non_finite, 0,
        "high-altitude subnormal height fog produced {non_finite} NaN/Inf FP16 inputs"
    );

    // Ground-level low-density fog must still produce positive finite optical depth.
    let mut ground = test_frame(grid, Vec3::ZERO, 16. / 9.)?;
    ground.fog.layers[0] = frame.fog.layers[0];
    sampler.fill(&ground, &[], &[], &options);
    assert!(sampler.input.iter().all(|v| v.is_finite()));
    assert!(sampler.input[..grid.cells()].iter().any(|v| *v > f16::ZERO));

    // Poisoned procedural field values must never leak NaN or Inf into the tensor.
    let small = Grid {
        width: 4,
        height: 4,
        depth: 16,
    };
    let mut small_sampler = Sampler::new(small);
    let small_frame = test_frame(small, Vec3::ZERO, 1.)?;
    let poisoned = options.with_field(|_| Medium {
        density: 0.05,
        albedo: Vec3::new(f32::NAN, f32::INFINITY, f32::NEG_INFINITY),
        emission: Vec3::new(f32::NAN, f32::INFINITY, 1.),
        phase_g: f32::NAN,
        illumination: Vec3::new(f32::INFINITY, f32::NAN, -1.),
        sun_visibility: f32::NAN,
    });
    small_sampler.fill(&small_frame, &[], &[], &poisoned);
    assert!(small_sampler.input.iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn frame_accepts_rejects_abrupt_lighting_and_fog_changes_but_allows_small_drift() -> Result<()> {
    let grid = Grid {
        width: 8,
        height: 8,
        depth: 16,
    };
    let base = test_frame(grid, Vec3::ZERO, 1.)?;
    let options = NeuralLighting::default();
    assert!(base.accepts(&base, &options));

    // Small camera motion + gentle sun/fog drift stays accepted.
    let mut drifted = base;
    drifted.time = Duration::from_millis(33);
    drifted.camera.eye += Vec3::new(0.4, 0.1, -0.3);
    let gentle_rot = Mat4::from_rotation_y(2_f32.to_radians());
    drifted.camera.forward = gentle_rot
        .transform_vector3(base.camera.forward)
        .normalize();
    drifted.sun.direction = gentle_rot.transform_vector3(base.sun.direction).normalize();
    drifted.sun.radiance = base.sun.radiance * 1.03;
    drifted.fog.inscatter_color += Vec3::splat(0.01);
    drifted.fog.layers[0].density = 0.021;
    drifted.fog.layers[0].height = 1.2;
    assert!(drifted.accepts(&base, &options));

    // Abrupt sun-direction flip is rejected.
    let mut sun_flip = base;
    sun_flip.sun.direction = -base.sun.direction;
    assert!(!sun_flip.accepts(&base, &options));

    // Sun rotation exceeding max_rotation_radians is rejected.
    let mut sun_jump = base;
    sun_jump.sun.direction = Mat4::from_rotation_y(30_f32.to_radians())
        .transform_vector3(base.sun.direction)
        .normalize();
    assert!(!sun_jump.accepts(&base, &options));

    // Sun color and intensity jumps are rejected.
    let mut sun_color = base;
    sun_color.sun.radiance = Vec3::new(4.2, 0.4, 0.2);
    assert!(!sun_color.accepts(&base, &options));

    let mut sun_intensity = base;
    sun_intensity.sun.radiance = base.sun.radiance * 2.;
    assert!(!sun_intensity.accepts(&base, &options));

    let mut sky_change = base;
    sky_change.sun.sky = Vec3::new(0.9, 0.1, 0.1);
    assert!(!sky_change.accepts(&base, &options));

    // Fog inscatter color and layer density/albedo/height/falloff changes are rejected.
    let mut fog_tint = base;
    fog_tint.fog.inscatter_color = Vec3::new(0.9, 0.2, 0.1);
    assert!(!fog_tint.accepts(&base, &options));

    let mut fog_density = base;
    fog_density.fog.layers[0].density = 0.06;
    assert!(!fog_density.accepts(&base, &options));

    let mut fog_off = base;
    fog_off.fog.layers[0].density = 0.;
    assert!(!fog_off.accepts(&base, &options));

    let mut second_layer_on = base;
    second_layer_on.fog.layers[1].density = 0.01;
    assert!(!second_layer_on.accepts(&base, &options));

    let mut fog_albedo = base;
    fog_albedo.fog.layers[0].albedo = Vec3::new(0.2, 0.4, 0.8);
    assert!(!fog_albedo.accepts(&base, &options));

    let mut fog_height = base;
    fog_height.fog.layers[0].height = 8.;
    assert!(!fog_height.accepts(&base, &options));

    let mut fog_falloff = base;
    fog_falloff.fog.layers[0].falloff = 0.4;
    assert!(!fog_falloff.accepts(&base, &options));

    // When sun is off, changing sun direction alone does not spuriously reject.
    let mut dark = base;
    dark.sun.radiance = Vec3::ZERO;
    let mut dark_rotated = dark;
    dark_rotated.sun.direction = -dark.sun.direction;
    assert!(dark_rotated.accepts(&dark, &options));
    Ok(())
}
