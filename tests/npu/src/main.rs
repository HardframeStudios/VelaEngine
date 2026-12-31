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
}
