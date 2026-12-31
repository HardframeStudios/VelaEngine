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
