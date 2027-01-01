#[cfg(feature = "gpu")]
extern crate vela_shader_build as vela_shader;

#[cfg(not(feature = "gpu"))]
fn main() {}

#[cfg(feature = "gpu")]
#[path = "src/contract.rs"]
pub mod contract;
#[cfg(feature = "gpu")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-changed=src/contract.rs");
    vela_shader::emit(contract::particles(), &[])?;
    Ok(())
}
