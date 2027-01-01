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

#[test]
fn one_in_flight_skips_busy_ticks_and_reuses_the_slot() -> Result<()> {
    let mut worker = Worker::spawn([0i32; 2], |slot| {
        anyhow::ensure!(slot[0] >= 0, "prediction failed");
        slot[1] += slot[0];
        Ok(())
    })?;
    assert!(worker.wait().is_err());
    assert!(worker.try_submit(|slot| slot[0] = 7)?);
    assert!(!worker.try_submit(|_| panic!("busy slot was overwritten"))?);
    assert_eq!(worker.wait()?, &[7, 7]);
    assert!(worker.poll()?.is_none());
    assert!(worker.try_submit(|slot| slot[0] = 3)?);
    assert_eq!(worker.wait()?, &[3, 10]);
    assert!(worker.try_submit(|slot| slot[0] = -1)?);
    assert!(worker.wait().is_err());
    Ok(())
}

#[test]
fn discovery_never_turns_an_unknown_target_into_auto() -> Result<()> {
    assert_eq!(Target::default(), Target::Auto);
    assert_eq!("npu".parse::<Target>()?, Target::Npu);
    assert_eq!("cpu".parse::<Target>()?, Target::Cpu);
    assert_eq!("gpu".parse::<Target>()?, Target::Gpu);
    assert!("numpy".parse::<Target>().is_err());
    assert!(vela::onnx::Runtime::open("/nonexistent/vela-missing-ort").is_err());
    Ok(())
}
