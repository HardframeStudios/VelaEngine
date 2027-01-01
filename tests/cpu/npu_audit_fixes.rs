#[cfg(all(feature = "onnx", not(target_arch = "wasm32")))]
pub mod onnx_fixes {
    use anyhow::{Result, bail};
    use std::{
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        },
        thread,
        time::Duration,
    };
    use vela::onnx::{
        CPU_PROVIDER, Endpoint, Target, WEBGPU_PROVIDER, Worker, gpu_priority, matching_endpoints,
    };

    pub struct DropFlag(pub Arc<AtomicBool>);

    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    #[test]
    fn gpu_priority_orders_native_providers_before_webgpu() {
        let cpu = Endpoint {
            provider: CPU_PROVIDER.into(),
            vendor: "Apple".into(),
            kind: "CPU".into(),
            id: 0,
        };
        let webgpu = Endpoint {
            provider: WEBGPU_PROVIDER.into(),
            vendor: "Apple".into(),
            kind: "GPU".into(),
            id: 0,
        };
        let coreml_gpu = Endpoint {
            provider: "CoreMLExecutionProvider".into(),
            vendor: "Apple".into(),
            kind: "GPU".into(),
            id: 1,
        };
        let coreml_npu = Endpoint {
            provider: "CoreMLExecutionProvider".into(),
            vendor: "Apple".into(),
            kind: "NPU".into(),
            id: 2,
        };

        assert!(gpu_priority(&coreml_gpu) < gpu_priority(&webgpu));
        for native in [
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
            "ROCMExecutionProvider",
            "OpenVINOExecutionProvider",
        ] {
            let endpoint = Endpoint {
                provider: native.into(),
                vendor: "Vendor".into(),
                kind: "GPU".into(),
                id: 0,
            };
            assert!(
                gpu_priority(&endpoint) < gpu_priority(&webgpu),
                "{native} should outrank {WEBGPU_PROVIDER}"
            );
        }

        // ORT 1.32.0 on macOS arm64 enumerates WebGPU before CoreML GPU.
        let devices = [
            cpu.clone(),
            webgpu.clone(),
            coreml_gpu.clone(),
            coreml_npu.clone(),
        ];
        assert_eq!(
            matching_endpoints(&devices, &Target::Gpu),
            vec![&coreml_gpu, &webgpu]
        );
        // Explicit Target::Exact must remain untouched so callers can still pick WebGPU.
        assert_eq!(
            matching_endpoints(&devices, &Target::Exact(webgpu.clone())),
            vec![&webgpu]
        );
        assert_eq!(
            matching_endpoints(&devices, &Target::Npu),
            vec![&coreml_npu]
        );
        assert_eq!(matching_endpoints(&devices, &Target::Cpu), vec![&cpu]);

        // Relative order among native GPU providers stays preserved ahead of WebGPU.
        let cuda = Endpoint {
            provider: "CUDAExecutionProvider".into(),
            vendor: "NVIDIA".into(),
            kind: "GPU".into(),
            id: 0,
        };
        let multi = [webgpu.clone(), cuda.clone(), coreml_gpu.clone()];
        assert_eq!(
            matching_endpoints(&multi, &Target::Gpu),
            vec![&cuda, &coreml_gpu, &webgpu]
        );
    }

    #[test]
    fn worker_drop_joins_thread_before_returning() -> Result<()> {
        let session_dropped = Arc::new(AtomicBool::new(false));
        let job_finished = Arc::new(AtomicBool::new(false));
        let guard = DropFlag(Arc::clone(&session_dropped));
        let finished = Arc::clone(&job_finished);

        let mut worker = Worker::spawn(0i32, move |slot| {
            let _owned = &guard;
            thread::sleep(Duration::from_millis(25));
            *slot += 1;
            finished.store(true, Ordering::Release);
            Ok(())
        })?;
        assert!(worker.try_submit(|slot| *slot = 41)?);
        drop(worker);

        assert!(
            job_finished.load(Ordering::Acquire),
            "Drop returned before in-flight worker job finished"
        );
        assert!(
            session_dropped.load(Ordering::Acquire),
            "Drop returned before worker thread exited and dropped its session"
        );
        Ok(())
    }

    #[test]
    fn worker_try_submit_errors_after_worker_failure() -> Result<()> {
        // Path 1: failure observed via wait().
        let mut worker = Worker::spawn(0i32, |slot| {
            anyhow::ensure!(*slot >= 0, "forced failure");
            Ok(())
        })?;
        assert!(worker.try_submit(|slot| *slot = -1)?);
        assert!(worker.wait().is_err());
        assert!(worker.stopped);
        let mut fill_called = false;
        assert!(worker.try_submit(|_| fill_called = true).is_err());
        assert!(!fill_called);
        assert!(worker.poll().is_err());
        assert!(worker.wait().is_err());

        // Path 2: failure observed via poll().
        let mut worker = Worker::spawn(0i32, |slot| {
            anyhow::ensure!(*slot >= 0, "forced poll failure");
            Ok(())
        })?;
        assert!(worker.try_submit(|slot| *slot = -1)?);
        let mut observed_err = false;
        for _ in 0..500 {
            match worker.poll() {
                Ok(None) => thread::sleep(Duration::from_millis(2)),
                Ok(Some(_)) => bail!("expected worker failure, got Ok"),
                Err(_) => {
                    observed_err = true;
                    break;
                }
            }
        }
        assert!(observed_err, "worker failure was not observed via poll()");
        assert!(worker.stopped);
        assert!(worker.try_submit(|slot| *slot = 1).is_err());

        // Path 3: closed sender immediately marks worker stopped.
        let mut worker = Worker::spawn(0i32, |_| Ok(()))?;
        worker.send = None;
        assert!(worker.try_submit(|slot| *slot = 1).is_err());
        assert!(worker.stopped);
        Ok(())
    }
}

#[cfg(all(feature = "npu", not(target_arch = "wasm32")))]
pub mod neural_fixes {
    use anyhow::Result;
    use std::time::Duration;
    use vela::{
        lighting::{
            CameraSliceInput, FogSettings, FroxelFogConfig, HeightFogLayer, NeuralLighting,
            STAGE_HEIGHT_FOG, SunLight,
            glam::{Affine3A, Mat4, Vec3},
            neural::{
                Medium,
                field::{Frame, Grid, INPUT_FIELDS, Sampler},
            },
        },
        onnx::half::f16,
        prelude::Camera,
    };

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
    fn frame_accepts_rejects_abrupt_lighting_and_fog_changes_but_allows_small_drift() -> Result<()>
    {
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
}
