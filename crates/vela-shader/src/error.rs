//! Error types for GLSL/TSL shader compilation and contract verification.

use std::fmt;

/// Error returned when preprocessing, parsing, linking, generating, or validating a shader.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShaderError {
    /// Reading a shader file or writing a build artifact failed.
    Io { path: String, message: String },
    /// A `#include` cycle was encountered.
    IncludeCycle(String),
    /// A `#include` target could not be found.
    MissingInclude(String),
    /// GLSL parsing failed for an entry point.
    GlslParse { entry: String, errors: String },
    /// Linking multiple entry-point IR modules failed.
    IrLink(String),
    /// Naga module validation failed.
    Validation(String),
    /// Emitting WGSL text from Naga IR failed.
    WgslWrite(String),
    /// A compiled shader violated its declared [`crate::contract::ShaderContract`].
    ContractMismatch(String),
    /// Constructing or emitting a TSL shader graph failed.
    Tsl(String),
}

impl fmt::Display for ShaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, message } => write!(f, "shader I/O error ({path}): {message}"),
            Self::IncludeCycle(path) => write!(f, "shader #include cycle detected: {path}"),
            Self::MissingInclude(path) => write!(f, "shader #include not found: {path}"),
            Self::GlslParse { entry, errors } => {
                write!(f, "GLSL parse error in entry `{entry}`:\n{errors}")
            }
            Self::IrLink(msg) => write!(f, "shader IR link error: {msg}"),
            Self::Validation(msg) => write!(f, "shader validation error: {msg}"),
            Self::WgslWrite(msg) => write!(f, "WGSL write error: {msg}"),
            Self::ContractMismatch(msg) => write!(f, "shader contract mismatch: {msg}"),
            Self::Tsl(msg) => write!(f, "TSL shader error: {msg}"),
        }
    }
}

impl std::error::Error for ShaderError {}
