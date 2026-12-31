use anyhow::Result;
use vela::onnx::{Target, Worker};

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
