//! Host-only shader compilation. GPU builds need the GLSL compiler, not a second
//! copy of wgpu. Software and contract-only builds need neither on the host.
pub use vela_shader::*;

/// Compile the shader matching the contract name and track its transitive includes.
pub fn emit(contract: ShaderContract, defines: &[(bool, &str)]) -> Result<(), String> {
    let file = contract.name.clone();
    emit_from(&file, contract, defines)
}

/// A variant may read a different GLSL file, but always writes `<contract>.wgsl`.
pub fn emit_from(
    file: &str,
    contract: ShaderContract,
    defines: &[(bool, &str)],
) -> Result<(), String> {
    let path = format!("src/shaders/{file}.glsl");
    let mut source = preprocess_file(&path).map_err(|err| format!("{path}: {err}"))?;
    source.define_enabled(defines);
    let compiled =
        glsl::compile_preprocessed(source, contract).map_err(|err| format!("{path}: {err}"))?;
    compiled.emit_rerun_if_changed();
    let name = &compiled.contract.name;
    compiled
        .write_to_out_dir(name)
        .map_err(|err| format!("WGSL ({name}): {err}"))?;
    Ok(())
}
