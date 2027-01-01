//! ONNX Runtime is loaded on first use, never at link or game startup. The device
//! types are available on the web too, but only native targets can run sessions.
pub use anyhow;
#[cfg(not(target_arch = "wasm32"))]
pub use {half, ort};
#[cfg(not(target_arch = "wasm32"))]
pub mod runtime;
#[cfg(not(target_arch = "wasm32"))]
pub use runtime::*;
#[cfg(not(target_arch = "wasm32"))]
pub mod worker;
#[cfg(not(target_arch = "wasm32"))]
pub use worker::*;

/// Provider **and** hardware identity. The same provider can expose several devices.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub struct Endpoint {
    pub provider: String,
    pub vendor: String,
    pub kind: String,
    pub id: u32,
}

/// `Auto` tries NPU endpoints, then the explicit CPU provider. It never requests
/// a GPU. Neural lighting instead keeps the native renderer if no NPU accepts it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Target {
    #[default]
    Auto,
    Npu,
    Cpu,
    Gpu,
    Exact(Endpoint),
}

impl std::str::FromStr for Target {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> anyhow::Result<Self> {
        match value {
            "auto" => Ok(Self::Auto),
            "npu" => Ok(Self::Npu),
            "cpu" => Ok(Self::Cpu),
            "gpu" => Ok(Self::Gpu),
            _ => anyhow::bail!("expected auto, npu, cpu or gpu, got {value}"),
        }
    }
}
