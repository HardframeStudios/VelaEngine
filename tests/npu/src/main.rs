use anyhow::Result;
use std::{env, path::PathBuf, process::ExitCode};

fn main() -> Result<ExitCode> {
    let mut args = env::args_os().skip(1);
    if let Some(path) = args.next().map(PathBuf::from).filter(|p| p.is_file()) {
        return vela_npu::replay(path, args.next());
    }
    vela_npu::cli::run()?;
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use anyhow::Result;
    use clap::Parser;
    use std::{env, path::Path, process::Command, time::Duration};
    use vela_npu::cli::{
        self, Cli, probe,
        runtime::{Download, example_download},
    };
    use vela_onnx::{Endpoint, Target};

    #[test]
    fn automatic_examples_never_fetch_a_cpu_only_archive() {
        for platform in ["linux-x64", "linux-aarch64", "win-x64", "win-arm64"] {
            for target in [Target::Auto, Target::Npu, Target::Gpu] {
                assert!(!example_download(&target, false).available(platform));
            }
            assert!(Download::for_target(&Target::Cpu).available(platform));
        }
        assert!(!Download::LocalOnly.available("osx-arm64"));
        assert_eq!(
            example_download(&Target::Auto, false),
            Download::NeuralEngine
        );
        assert_eq!(example_download(&Target::Npu, true), Download::Inference);
    }

    #[test]
    fn validate_before_provisioning() -> Result<()> {
        let parse = |args: &str| {
            Cli::try_parse_from(std::iter::once("vela-npu").chain(args.split_ascii_whitespace()))
        };
        for args in [
            "--out out garden --prepare-only",
            "garden --out out --prepare-only",
        ] {
            let cli = parse(args)?;
            cli::validate_cli(&cli)?;
            assert_eq!(cli.out.as_deref(), Some(Path::new("out")));
        }
        for args in [
            "garden --prepare-only",
            "sci --model sci.onnx --prepare-only",
            "--target cpu --ep Typo devices",
            "--target cpu --option Key=1 garden",
            "--option Key=1 devices",
        ] {
            assert!(cli::validate_cli(&parse(args)?).is_err(), "{args}");
        }
        for args in [
            "--timeout 0 devices",
            "--plugin Name= garden",
            "--option =1 garden",
        ] {
            assert!(parse(args).is_err(), "{args}");
        }
        let plugin = (
            "Custom".to_owned(),
            env::current_exe()?.display().to_string(),
        );
        cli::resolve_plugins(std::slice::from_ref(&plugin))?;
        assert!(cli::resolve_plugins(&[plugin.clone(), plugin]).is_err());
        Ok(())
    }

    #[test]
    fn explicit_provider_and_options_prevent_cpu_fallback() -> Result<()> {
        let npu = Endpoint {
            provider: "CoreML".into(),
            vendor: "test".into(),
            kind: "NPU".into(),
            id: 0,
        };
        let devices = || vec![npu.clone()];
        let auto = |ep, options| probe::candidates(devices(), Target::Auto, ep, options);
        assert!(auto(None, vec![])?.iter().any(|s| s.endpoint.is_none()));
        assert!(auto(Some("Typo"), vec![]).is_err());
        assert!(probe::candidates(vec![], Target::Auto, Some("CoreML"), vec![]).is_err());
        let options = vec![("Key".into(), "1".into())];
        for choices in [auto(Some("CoreML"), vec![])?, auto(None, options)?] {
            assert_eq!(choices.len(), 1);
            assert_eq!(choices[0].endpoint.as_ref(), Some(&npu));
        }
        assert!(probe::filter_devices(devices(), Target::Gpu, Some("CoreML"), &[]).is_err());
        assert!(probe::filter_devices(devices(), Target::Npu, Some("Typo"), &[]).is_err());
        Ok(())
    }

    #[test]
    fn reject_invalid_probe_output() -> Result<()> {
        use probe::Mode;
        use vela_npu::{provider::Selection, weather::protocol::Layout};
        assert!(probe::parse_inventory(b"not json").is_err());
        let check = |mode, bytes: &[u8]| {
            probe::validate_response(
                mode,
                &Selection::default(),
                bytes,
                "",
                Path::new("probe.log"),
            )
        };
        check(Mode::Sci, b"SCI1")?;
        assert!(check(Mode::Sci, b"NOPE").is_err());
        assert!(check(Mode::Weather(Layout::new(2, 256)?), b"").is_err());
        Ok(())
    }

    #[test]
    fn probe_timeout() -> Result<()> {
        const CHILD: &str = "VELA_NPU_PROBE_CHILD";
        if env::var_os(CHILD).is_some() {
            std::thread::park_timeout(Duration::from_secs(5));
            return Ok(());
        }
        let mut child = Command::new(env::current_exe()?);
        child
            .env(CHILD, "1")
            .args(["--exact", "tests::probe_timeout"]);
        let result = probe::execute(&mut child, b"", Duration::from_millis(25))?;
        assert!(result.timed_out && !result.status.success());
        Ok(())
    }

    #[test]
    fn coreml_residency_rejects_partial_cpu_fallback_and_accepts_full_ane() -> Result<()> {
        use probe::{CoreMlPlan, Mode};
        use std::fmt::Write as _;
        use vela_npu::{provider::Selection, weather::protocol};

        let make_graph = |ane: usize, gpu: usize, cpu: usize, elided: usize| -> Result<String> {
            let mut text = String::with_capacity((ane + gpu + cpu + elided) * 112 + 64);
            writeln!(text, "Vela Core ML graph: test.onnx")?;
            writeln!(text, "profile function : main")?;
            for _ in 0..ane {
                writeln!(
                    text,
                    "Operation: ios18.conv, Device Usage: <MLNeuralEngineComputeDevice: 0x1>, Estimated Cost: 0.01"
                )?;
            }
            for _ in 0..gpu {
                writeln!(
                    text,
                    "Operation: ios18.conv, Device Usage: <MLGPUComputeDevice: 0x2> Apple M3, Estimated Cost: 0.01"
                )?;
            }
            for _ in 0..cpu {
                writeln!(
                    text,
                    "Operation: ios18.conv, Device Usage: <MLCPUComputeDevice: 0x3>, Estimated Cost: 0.01"
                )?;
            }
            for _ in 0..elided {
                writeln!(
                    text,
                    "Operation: ios18.sub, Device Usage: (null), Estimated Cost: 0.000000"
                )?;
            }
            Ok(text)
        };

        let npu_selection = Selection {
            endpoint: Some(Endpoint {
                provider: "CoreMLExecutionProvider".into(),
                vendor: "Apple".into(),
                kind: "NPU".into(),
                id: 0,
            }),
            ..Default::default()
        };
        let gpu_selection = Selection {
            endpoint: Some(Endpoint {
                provider: "CoreMLExecutionProvider".into(),
                vendor: "Apple".into(),
                kind: "GPU".into(),
                id: 1,
            }),
            ..Default::default()
        };
        let log = Path::new("probe.log");

        // 100% ANE (including zero-cost elided ops seen on real M3 graphs) passes.
        let full_ane = make_graph(180, 0, 0, 5)?;
        let parsed = CoreMlPlan::parse(&full_ane);
        assert_eq!(parsed.ane_ops, 180);
        assert_eq!(parsed.cpu_ops, 0);
        assert_eq!(parsed.elided_ops, 5);
        probe::validate_response(Mode::Sci, &npu_selection, b"SCI1", &full_ane, log)?;

        // 1 ANE op + 179 CPU ops must be rejected (formerly false-positived via `.contains`).
        let partial_fallback = make_graph(1, 0, 179, 0)?;
        assert!(
            probe::validate_response(Mode::Sci, &npu_selection, b"SCI1", &partial_fallback, log)
                .is_err()
        );
        // 100% CPU, 100% GPU, and all-elided plans must also be rejected for NPU.
        for bad in [
            make_graph(0, 0, 180, 0)?,
            make_graph(0, 180, 0, 0)?,
            make_graph(0, 0, 0, 5)?,
            String::new(),
        ] {
            assert!(
                probe::validate_response(Mode::Sci, &npu_selection, b"SCI1", &bad, log).is_err()
            );
        }

        // CoreML GPU requires GPU ops and rejects ANE-only or CPU-fallback plans.
        let full_gpu = make_graph(0, 89, 0, 0)?;
        probe::validate_response(Mode::Sci, &gpu_selection, b"SCI1", &full_gpu, log)?;
        assert!(
            probe::validate_response(Mode::Sci, &gpu_selection, b"SCI1", &full_ane, log).is_err()
        );
        assert!(
            probe::validate_response(
                Mode::Sci,
                &gpu_selection,
                b"SCI1",
                &make_graph(0, 88, 1, 0)?,
                log
            )
            .is_err()
        );

        // Multi-graph plan fails if the second graph falls back to CPU.
        let multi_good = format!("{}{}", make_graph(7, 0, 0, 0)?, make_graph(143, 0, 0, 5)?);
        probe::check_coreml_plans(&multi_good, protocol::NPU, 2, log)?;
        let multi_bad = format!("{}{}", make_graph(7, 0, 0, 0)?, make_graph(1, 0, 179, 0)?);
        assert!(probe::check_coreml_plans(&multi_bad, protocol::NPU, 2, log).is_err());
        Ok(())
    }

    #[test]
    fn weather_pack_rejects_non_finite_values() -> Result<()> {
        use half::f16;
        use vela_npu::weather::pack;

        let side = 2;
        let pixels = side * side;
        let mut values = vec![f16::ZERO; 4 * pixels];
        values[..pixels].fill(f16::from_f32(0.0));
        values[pixels..2 * pixels].fill(f16::from_f32(0.5));
        values[2 * pixels..3 * pixels].fill(f16::from_f32(1.0));
        values[3 * pixels..4 * pixels].fill(f16::from_f32(0.25));
        let mut rgba = vec![0u8; 4 * pixels];
        let mut rows = vec![0.0f32; 4 * side];
        pack(&values, &mut rgba, &mut rows, side)?;
        assert_eq!(&rgba[..4], &[0, 128, 255, 64]);

        for bad in [f16::NAN, f16::INFINITY, f16::NEG_INFINITY] {
            for idx in [0, pixels + 1, 2 * pixels + 2, 4 * pixels - 1] {
                let mut poisoned = values.clone();
                poisoned[idx] = bad;
                assert!(
                    pack(&poisoned, &mut rgba, &mut rows, side).is_err(),
                    "accepted non-finite {bad:?} at index {idx}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn gpu_candidates_prioritize_native_providers_over_webgpu() -> Result<()> {
        let webgpu = Endpoint {
            provider: vela_onnx::WEBGPU_PROVIDER.into(),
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
        let ordered = probe::candidates(
            vec![webgpu.clone(), coreml_gpu.clone()],
            Target::Gpu,
            None,
            vec![],
        )?;
        assert_eq!(ordered.len(), 2);
        assert_eq!(ordered[0].endpoint.as_ref(), Some(&coreml_gpu));
        assert_eq!(ordered[1].endpoint.as_ref(), Some(&webgpu));

        let explicit = probe::candidates(
            vec![webgpu.clone(), coreml_gpu],
            Target::Gpu,
            Some(vela_onnx::WEBGPU_PROVIDER),
            vec![],
        )?;
        assert_eq!(explicit.len(), 1);
        assert_eq!(explicit[0].endpoint.as_ref(), Some(&webgpu));
        Ok(())
    }
}
