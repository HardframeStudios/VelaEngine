//! What the shaders of a crate need beyond plain WebGPU, known before there is a device.
//!
//! A build script compiles its shaders with [`ShaderNeeds`], which collects it. The crate
//! includes the table that it writes:
//!
//! ```text
//! pub const SHADER_NEEDS: &[ShaderNeed] = include!(concat!(env!("OUT_DIR"), "/shader_needs.rs"));
//! ```

use crate::features::ShaderFeatures;
#[cfg(feature = "glsl")]
use crate::{
    contract::{CompiledShader, ShaderContract},
    error::ShaderError,
    glsl::{PreprocessedGlsl, compile_with_needs},
};
#[cfg(feature = "glsl")]
use std::{fmt::Write as _, path::Path};

/// A shader that not every device can run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShaderNeed {
    pub shader: &'static str,
    pub needs: ShaderFeatures,
    /// The Cargo features of the engine that the need comes from.
    pub cargo_features: &'static [&'static str],
}

/// [`ShaderNeed`]s on their way from a build script into a crate.
#[cfg(feature = "glsl")]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ShaderNeeds {
    /// Rust source: one [`ShaderNeed`] a line.
    pub rows: String,
}

#[cfg(feature = "glsl")]
impl ShaderNeeds {
    /// Compile `source` and add what the shader needs of [`ShaderFeatures::DEFAULT`].
    /// `cargo_features` names the Cargo features behind one such need. Without any it is an
    /// error: whoever reads that a device lacks something has to learn what to turn off.
    pub fn compile<'a>(
        &mut self,
        source: PreprocessedGlsl,
        contract: ShaderContract,
        cargo_features: impl Fn(ShaderFeatures) -> &'a [&'a str],
    ) -> Result<CompiledShader, ShaderError> {
        let (compiled, needs) = compile_with_needs(source, contract, ShaderFeatures::DEFAULT)?;
        for need in needs.iter() {
            let features = cargo_features(need);
            if features.is_empty() {
                return Err(ShaderError::ContractMismatch(format!(
                    "shader `{}` needs {need}: name the Cargo feature that brings it in build.rs",
                    compiled.contract.name
                )));
            }
            // Writing to a string cannot fail.
            let _ = writeln!(
                self.rows,
                "    vela_shader::ShaderNeed {{ shader: {:?}, needs: \
                 vela_shader::ShaderFeatures::{need}, cargo_features: &{features:?} }},",
                compiled.contract.name,
            );
        }
        Ok(compiled)
    }

    /// Write `shader_needs.rs` into `OUT_DIR`.
    pub fn write_to_out_dir(&self) -> Result<(), ShaderError> {
        let io = |path: &Path, message: String| ShaderError::Io {
            path: path.display().to_string(),
            message,
        };
        let dir = std::env::var("OUT_DIR")
            .map_err(|error| io(Path::new("OUT_DIR"), error.to_string()))?;
        let path = Path::new(&dir).join("shader_needs.rs");
        std::fs::write(&path, format!("&[\n{}]\n", self.rows))
            .map_err(|error| io(&path, error.to_string()))
    }
}
