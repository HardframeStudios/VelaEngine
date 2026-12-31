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
    use vela_npu::cli::runtime::Download;
    use vela_onnx::Target;

    #[test]
    fn automatic_examples_never_fetch_a_cpu_only_archive() {
        for platform in ["linux-x64", "linux-aarch64", "win-x64", "win-arm64"] {
            for target in [Target::Auto, Target::Npu, Target::Gpu] {
                assert!(!Download::for_target(&target).available(platform));
            }
            assert!(Download::for_target(&Target::Cpu).available(platform));
        }
        assert!(!Download::LocalOnly.available("osx-arm64"));
        assert_eq!(Download::for_target(&Target::Auto), Download::NeuralEngine);
    }
}
